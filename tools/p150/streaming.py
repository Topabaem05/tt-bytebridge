"""Full-prefix, FP64 reference for four independent cache writes."""

import torch
import torch.nn.functional as F

from .components import apply_rope, rms


def dimensions(dr):
    if dr:
        return 30, 64, 256, "df_", (64, 32, 1e7), 1e-6
    return 254, 256, 128, "ts_", (128, 64, 1e4), 1e-5


def row_masks(pos, cap, dr):
    if type(pos) != int or pos < 0 or cap < 1 or (dr and pos >= cap):
        raise ValueError("Invalid position")
    slot = pos % cap
    order = torch.arange(cap)
    active = (order == slot).float()[:, None]
    return 1.0 - active, active, torch.where(order <= pos, 0.0, -1e9)[None, :]


def reference(w, dr, h):
    start, cap, d, base, spec, eps = dimensions(dr)
    q, k, v = [F.linear(h, w[base + s]) for s in "qkv"]
    if dr:
        q, gate = q.chunk(2, -1)
    else:
        gate = F.linear(h, w["ts_gate"])[:, :1]
    q, k = [rms(a, w[base + s + "n"] + int(dr), eps) for a, s in zip((q, k), "qk")]
    rq, rk = [apply_rope(a, *spec) for a in (q, k)]
    out, flags = {}, {}
    for pos in range(start, start + 4):
        n = pos + 1
        first = 0 if dr else max(0, n - cap)

        def attend(query):
            return F.scaled_dot_product_attention(
                query[None, None], rk[None, None, first:n], v[None, None, first:n]
            )[0, 0]

        y = attend(rq[pos:n])
        out[f"context_{n}"] = y
        out[f"gated_{n}"] = y * gate[pos:n].sigmoid()
        flags[f"not_reset_{n}"] = not torch.allclose(y, v[pos:n])
        flags[f"absolute_phase_{n}"] = not torch.allclose(y, attend(q[pos:n]))
    n = start + 4

    def cache(x, fill):
        if n > cap:
            # The newest entries displace the oldest slots in the ring.
            return torch.cat((x[cap:n], x[n - cap : cap]))
        return F.pad(x, (0, 0, 0, cap - n), value=fill)

    out["cache_k"] = cache(rk, 0.5)
    out["cache_v"] = cache(v, -0.75)
    return out, flags
