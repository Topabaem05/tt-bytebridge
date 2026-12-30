"""Triolet first convolution channels and sliding-window boundaries."""

import torch
import torch.nn.functional as F

from .components import seeded, triolet
from .probe_common import depthwise, linear, norm, put, take


def convolution(dev, w):
    t = dev.tt
    ref = triolet(w)
    h = norm(dev, put(dev, w["t_emb"]), w["t_norm"], 1e-5)
    bc = linear(dev, h, torch.cat([w["t_" + s] for s in "bcx"]))
    b, c, x = bc[:, :64], bc[:, 64:128], bc[:, 128:]
    u = t.mul(b, x)
    filtered = depthwise(dev, u, w["t_conv"][:64, 0])
    out = t.mul(c, filtered)
    y = dict(
        norm=take(dev, h),
        projection=take(dev, bc),
        depthwise=take(dev, filtered),
        gated=take(dev, out),
        state=take(dev, u)[-6:],
    )
    return ref, y, {"input_rows_32_to_63": w["t_emb"].shape == (32, 2048)}


def window(dev, w):
    t = dev.tt
    ref, y, checks = {}, {}, {}
    q = seeded("boundary-q", 32, 128)
    k = seeded("boundary-k", 288, 128)
    v = seeded("boundary-v", 288, 128)
    x = dev.product(put(dev, q), dev.weights(k.T.float()))
    rows = torch.arange(254, 286)
    cols = torch.arange(288)
    allowed = (cols[None, :] <= rows[:, None]) & (cols[None, :] > rows[:, None] - 256)
    m = put(dev, torch.where(allowed, 0.0, -1e9))
    prob = t.softmax(
        t.add(t.mul(x, 128**-0.5), m),
        dim=-1,
        numeric_stable=True,
        compute_kernel_config=dev.compute,
    )
    ans = take(dev, dev.product(prob, dev.weights(v.float())))
    p = take(dev, prob)
    for j in range(3):
        n = 255 + j
        a = max(0, n - 256)
        tgt = F.scaled_dot_product_attention(
            q[j : j + 1][None, None], k[a:n][None, None], v[a:n][None, None]
        )
        ref["prefix_" + str(n)] = tgt[0, 0, 0]
        y["prefix_" + str(n)] = ans[j]
        checks[f"window_{n}"] = bool(
            (p[j, :a] == 0).all() and (p[j, n:] == 0).all() and (p[j, a:n] > 0).all()
        )
    return ref, y, checks
