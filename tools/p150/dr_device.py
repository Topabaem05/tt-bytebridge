"""Real first-layer DR-Tulu2 slices. A single key head serves two value heads."""

import torch

from .components import dr
from .probe_common import depthwise, linear, norm, put, take


def run(dev, w):
    ref = dr(w)
    t = dev.tt
    h = norm(dev, put(dev, w["d_emb"]), 1 + w["d_norm"], 1e-6)
    packed = linear(dev, h, torch.cat([w["d_" + tag] for tag in "qkvzab"]))
    coeff = w["d_conv"][
        torch.cat((torch.arange(128), torch.arange(2048, 2176), torch.arange(4096, 4352))), 0
    ]
    filtered = t.silu(depthwise(dev, packed[:, :512], coeff))
    z = packed[:, 512:768]
    a, b = packed[:, 768:800], packed[:, 800:]
    beta = t.sigmoid(b)
    decay = t.mul(
        t.neg(t.exp(put(dev, w["d_decay"][None]))), t.softplus(t.add(a, put(dev, w["d_dt"][None])))
    )
    result = dict(
        norm=take(dev, h),
        filtered=take(dev, filtered),
        z=take(dev, z),
        beta=take(dev, beta),
        decay=take(dev, decay),
    )
    print("front end complete", flush=True)

    def l2(x):
        n = t.sum(t.mul(x, x), dim=-1, keepdim=True)
        return t.mul(x, t.rsqrt(t.add(n, 1e-6), fast_and_approximate_mode=False))

    q = t.mul(l2(filtered[:, :128]), 128**-0.5)
    k = l2(filtered[:, 128:256])
    v = filtered[:, 256:]

    def groups(x, n):
        return t.permute(t.reshape(x, (1, 32, 2, n)), (0, 2, 1, 3))

    qg, kg = groups(t.concat([q, q], dim=-1), 128), groups(t.concat([k, k], dim=-1), 128)
    vg, zg = groups(v, 128), groups(z, 128)
    gain = groups(beta[:, :2], 1)
    fade = groups(t.exp(decay[:, :2]), 1)
    gamma = put(dev, w["d_rms"][None, None, None])

    def initial():
        return put(dev, torch.zeros((1, 2, 128, 128)))

    def step(i, state):
        def select(x):
            return x[:, :, i : i + 1, :]

        qcol = t.transpose(select(qg), -1, -2)
        kcol = t.transpose(select(kg), -1, -2)
        base = t.mul(state, select(fade))
        guess = t.sum(t.mul(base, kcol), dim=-2, keepdim=True)
        update = t.mul(t.sub(select(vg), guess), select(gain))
        new = t.add(base, t.mul(kcol, update))
        y = t.sum(t.mul(new, qcol), dim=-2, keepdim=True)
        n = t.mul(t.sum(t.mul(y, y), dim=-1, keepdim=True), 1 / 128)
        inv = t.rsqrt(t.add(n, 1e-6), fast_and_approximate_mode=False)
        gated = t.mul(t.mul(t.mul(y, inv), gamma), t.silu(select(zg)))
        return new, y, gated

    state = initial()
    core, outputs = [], []
    for start, end in [(0, 11), (11, 31), (31, 32)]:
        for i in range(start, end):
            state, y, gated = step(i, state)
            core.append(take(dev, y)[0, :, 0])
            outputs.append(take(dev, gated)[0, :, 0])
        print("step", end, flush=True)
    result.update(
        state=take(dev, state)[0], recurrent=torch.stack(core), gated=torch.stack(outputs)
    )
    reset = take(dev, step(0, initial())[1])[0, :, 0]
    fresh = take(dev, step(31, initial())[1])[0, :, 0]
    return (
        ref,
        result,
        dict(
            reset_equal=torch.equal(reset, core[0]),
            continuation_distinct=not torch.equal(fresh, core[-1]),
        ),
    )
