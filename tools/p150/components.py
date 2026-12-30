"""Independent host references and explicit layout utilities. No remote code."""

from __future__ import annotations

from hashlib import sha256

import numpy as np
import torch
import torch.nn.functional as F


def seeded(tag, *sizes):
    seed = int.from_bytes(sha256(tag.encode()).digest()[:8], "little")
    q = np.random.default_rng(seed).integers(-128, 129, size=sizes, dtype=np.int16)
    return torch.from_numpy(q).double() / 128


def rms(x, weight, epsilon):
    return F.rms_norm(x, (x.shape[-1],), weight, eps=epsilon)


def conv_reference(x, w):
    width, k = w.shape
    out = F.conv1d(F.pad(x.T[None], (k - 1, 0)), w[:, None], groups=width)
    return out.squeeze(0).T.contiguous()


def angles(length, width, count, theta, offset=0):
    freq = theta ** (-torch.arange(0, width, 2, dtype=torch.double) / width)
    freq[count:] = 0
    phase = torch.arange(offset, offset + length)[:, None] * freq
    return phase.cos(), phase.sin()


def apply_rope(x, width, count, theta, offset=0):
    c, s = angles(x.shape[-2], width, count, theta, offset)
    a, b = x[..., :width].chunk(2, -1)
    return torch.cat((a * c - b * s, b * c + a * s, x[..., width:]), -1)


def group_delta(q, k, v, decay, beta, state=None):
    length, heads = beta.shape
    d = q.shape[-1]
    q, k = [vec / torch.sqrt((vec**2).sum(-1, keepdim=True) + 1e-6) for vec in (q, k)]
    v = v.reshape(length, heads, -1)
    if state is None:
        state = v.new_zeros((heads, d, v.shape[-1]))
    outputs = []
    for i in range(length):
        state = state * decay[i].exp()[:, None, None]
        innovation = (v[i] - torch.einsum("hkv,k->hv", state, k[i])) * beta[i, :, None]
        state = state + torch.outer(k[i], innovation.reshape(-1)).reshape(d, heads, -1).transpose(
            0, 1
        )
        outputs.append(torch.einsum("hkv,k->hv", state, q[i]) * d**-0.5)
    return torch.stack(outputs), state


def triolet(w):
    h = rms(w["t_emb"], w["t_norm"], 1e-5)
    b, c, x = [F.linear(h, w["t_" + k]) for k in "bcx"]
    weight = w["t_conv"][:64, 0]
    v = b * x
    out = conv_reference(v, weight)
    a, s = depthwise_step(v[:11], weight, None)
    d, t = depthwise_step(v[11:31], weight, s)
    e, u = depthwise_step(v[31:], weight, t)
    torch.testing.assert_close(torch.cat([a, d, e]), out, rtol=1e-10, atol=1e-11)
    return dict(norm=h, projection=torch.cat((b, c, x), 1), depthwise=out, gated=c * out, state=u)


def dr(w):
    h = rms(w["d_emb"], 1 + w["d_norm"], 1e-6)
    q, k, v, z, a, b = [F.linear(h, w["d_" + s]) for s in "qkvzab"]
    coeff = w["d_conv"][
        torch.cat((torch.arange(128), torch.arange(2048, 2176), torch.arange(4096, 4352))), 0
    ]
    y = F.silu(conv_reference(torch.cat((q, k, v), dim=1), coeff))
    q, k, v = y.split([128, 128, 256], dim=-1)
    decay = -w["d_decay"].exp() * F.softplus(a + w["d_dt"])
    beta = b.sigmoid()
    args = (q, k, v, decay[:, :2], beta[:, :2])
    recurrent, state = group_delta(*args)
    first, s = group_delta(*(t[:11] for t in args))
    second, t = group_delta(*(v[11:31] for v in args), s)
    last, final = group_delta(*(v[-1:] for v in args), t)
    torch.testing.assert_close(state, final)
    torch.testing.assert_close(torch.cat((first, second, last)), recurrent)
    gate = rms(recurrent, w["d_rms"], 1e-6) * F.silu(z.reshape(32, 2, 128))
    return dict(
        norm=h,
        filtered=y,
        decay=decay,
        beta=beta,
        z=z,
        recurrent=recurrent,
        state=state,
        gated=gate,
    )


def head(w, is_dr):
    name = "df_" if is_dr else "ts_"
    x = seeded(name, 32, 2560 if is_dr else 2048)
    v = F.linear(x, w[name + "v"])
    q = F.linear(x, w[name + "q"])
    k = F.linear(x, w[name + "k"])
    if is_dr:
        q, gate = q.chunk(2, -1)
        spec = (64, 32, 1e7)
    else:
        gate = F.linear(x, w[name + "gate"])[:, :1]
        spec = (128, 64, 1e4)
    q, k = [
        apply_rope(rms(z, w[name + s + "n"] + int(is_dr), 1e-6 if is_dr else 1e-5), *spec)
        for z, s in zip((q, k), "qk")
    ]
    out = F.scaled_dot_product_attention(
        q[None, None], k[None, None], v[None, None], is_causal=True
    )[0, 0]
    return dict(q=q, k=k, context=out, gated=out * gate.sigmoid()), x


def depthwise_step(x, w, state):
    width, k = w.shape
    if state is None:
        state = x.new_zeros((k - 1, width))
    history = torch.cat([state, x])
    y = sum(history[i : i + len(x)] * w[:, i] for i in range(k))
    return y, history[-(k - 1) :].clone()
