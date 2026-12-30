"""One-token decode with explicit valid lanes and device-local probability normalization."""

import torch
import torch.nn.functional as F

from .components import angles, seeded
from .probe_common import put, take
from .streaming import dimensions, reference, row_masks

TRACES = []


def run(dev, w, dr):
    start, cap, d, base, spec, eps = dimensions(dr)
    h = seeded("live-cache-" + base, start + 4, w[base + "q"].shape[1])
    ref, flags = reference(w, dr, h)
    t = dev.tt
    rot, pairs, theta = spec
    weights = [w[base + s] for s in "qkv"]
    if not dr:
        weights.append(F.pad(w["ts_gate"], (0, 0, 0, 16)))
    weights = dev.weights(torch.cat(weights).T.float())
    gamma = {s: put(dev, (w[base + s + "n"] + int(dr))[None]) for s in "qk"}

    def project(source, offset, prefill):
        n = source.shape[0]
        src = F.pad(source, (0, 0, 0, (cap if prefill else 32) - n))
        result = dev.product(put(dev, src), weights)
        if not prefill:
            result = result[:1, :]
        width = 2 * d if dr else d
        key, value = result[:, width : width + d], result[:, width + d : width + 2 * d]
        c, s = [put(dev, m) for m in angles(result.shape[0], rot, pairs, theta, offset)]

        def normalize_rotate(x, which):
            power = t.mul(t.sum(t.mul(x, x), dim=-1, keepdim=True), 1 / d)
            inv = t.rsqrt(t.add(power, eps), fast_and_approximate_mode=False)
            x = t.mul(t.mul(x, inv), gamma[which])
            a, b = x[:, : rot // 2], x[:, rot // 2 : rot]
            out = [t.sub(t.mul(a, c), t.mul(b, s)), t.add(t.mul(a, s), t.mul(b, c))]
            if rot < d:
                out.append(x[:, rot:])
            return t.concat(out, dim=-1)

        key = normalize_rotate(key, "k")
        if prefill:
            return key, value
        gate = result[:, d : 2 * d] if dr else result[:, 3 * d : 3 * d + 1]
        return key, value, normalize_rotate(result[:, :d], "q"), t.sigmoid(gate)

    k, v = project(h[:start], 0, True)
    # Keep sentinel values in unwritten slots. A masking error changes the answer.
    pad = put(dev, (torch.arange(cap) >= start).float()[:, None])
    k, v = t.add(k, t.mul(pad, 0.5)), t.add(v, t.mul(pad, -0.75))
    initial = dev.counts["downloads"]
    keep = {}
    probs = []
    raw = []
    for pos in range(start, start + 4):
        ki, vi, q, gate = project(h[pos : pos + 1], pos, False)
        masks = row_masks(pos, cap, dr)
        old, new, m = [put(dev, row) for row in masks]
        valid = put(dev, (masks[-1] == 0).float())
        k = t.add(t.mul(k, old), t.mul(ki, new))
        v = t.add(t.mul(v, old), t.mul(vi, new))
        if not all("DEVICE" in str(x.storage_type()).upper() for x in (k, v)):
            raise ValueError("Cache left the accelerator")
        scores = dev.product(q, dev.split(t.transpose(k, -1, -2)), exact_terms=True)
        scores = t.add(t.mul(scores, d**-0.5), m)
        prob = t.softmax(scores, dim=-1, numeric_stable=True, compute_kernel_config=dev.compute)
        raw.append(prob)
        masked = t.mul(prob, valid)
        total = t.sum(masked, dim=-1, keepdim=True)
        inv = t.rsqrt(total, fast_and_approximate_mode=False)
        prob = t.mul(masked, t.mul(inv, inv))
        y = dev.product(prob, dev.split(v), exact_terms=True)
        keep[f"context_{pos + 1}"] = y
        keep[f"gated_{pos + 1}"] = t.mul(y, gate)
        probs.append(prob)
    flags["resident"] = initial == dev.counts["downloads"] == 0
    out = {name: take(dev, z) for name, z in keep.items()}
    out.update(cache_k=take(dev, k), cache_v=take(dev, v))
    for n, z in enumerate(probs, start + 1):
        p = take(dev, z)
        before = take(dev, raw[n - start - 1])

        def diag(u):
            return dict(
                total=u.double().sum().item(),
                total_fp32=u.sum().item(),
                masked_nonzero=int(torch.count_nonzero(u[:, n:])),
                passed=bool((u[:, n:] == 0).all() and abs(u.sum().item() - 1) < 0.001),
            )

        info = dict(model="dr" if dr else "triolet", position=n, before=diag(before), after=diag(p))
        TRACES.append(info)
        flags[f"masked_{n}"] = info["after"]["passed"]
        flags[f"nonnegative_{n}"] = bool((p >= 0).all())
    return ref, out, flags
