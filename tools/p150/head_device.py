"""One complete projected head per checkpoint, through the output gate."""

import torch
import torch.nn.functional as F

from .components import angles, head
from .probe_common import linear, norm, put, take


def rotate(dev, x, spec, d):
    width, pairs, theta = spec
    c, s = angles(32, width, pairs, theta)
    half = width // 2
    t = dev.tt
    a, b = x[:, :half], x[:, half:width]
    c, s = put(dev, c), put(dev, s)
    pre = t.sub(t.mul(a, c), t.mul(b, s))
    post = t.add(t.mul(a, s), t.mul(b, c))
    return t.concat([pre, post] + ([x[:, width:]] if d > width else []), dim=-1)


def attention(dev, w, is_dr):
    ref, h = head(w, is_dr)
    t = dev.tt
    name = "df_" if is_dr else "ts_"
    src = put(dev, h)
    d = 256 if is_dr else 128
    qkv = linear(dev, src, torch.cat([w[name + s] for s in "qkv"]))
    q = qkv[:, :d]
    n = 2 * d if is_dr else d
    k, v = qkv[:, n : n + d], qkv[:, n + d :]
    if is_dr:
        gate = t.sigmoid(qkv[:, d:n])
        spec = (64, 32, 1e7)
    else:
        gate = t.sigmoid(linear(dev, src, F.pad(w[name + "gate"], (0, 0, 0, 16)))[:, :1])
        spec = (128, 64, 1e4)
    q, k = [
        rotate(dev, norm(dev, y, w[name + s + "n"] + int(is_dr), 1e-6 if is_dr else 1e-5), spec, d)
        for y, s in zip((q, k), "qk")
    ]
    logits = dev.product(q, dev.split(t.transpose(k, -1, -2)), exact_terms=True)
    scores = t.add(t.mul(logits, d**-0.5), put(dev, torch.full((32, 32), -1e9).triu(1)))
    p = t.softmax(scores, dim=-1, numeric_stable=True, compute_kernel_config=dev.compute)
    ctx = dev.product(p, dev.split(v), exact_terms=True)
    y = t.mul(ctx, gate)
    out = dict(q=take(dev, q), k=take(dev, k), context=take(dev, ctx), gated=take(dev, y))
    return ref, out, dict(no_future=bool((take(dev, p).triu(1) == 0).all()))
