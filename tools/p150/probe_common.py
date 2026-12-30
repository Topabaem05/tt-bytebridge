"""Device probes with explicit reference, storage and provenance checks."""

import torch

from .gate import fingerprint, vector_metrics


def metric(ref, val):
    if isinstance(val, torch.Tensor):
        val = val.detach().numpy()
    if isinstance(ref, torch.Tensor):
        ref = ref.detach().numpy()
    return dict(
        shape=list(ref.shape),
        reference_sha256=fingerprint(ref),
        output_sha256=fingerprint(val),
        **vector_metrics(ref, val),
    )


def take(dev, x):
    return torch.from_numpy(dev.take(x))


def put(dev, x):
    return dev.put(x.float())


def linear(dev, x, matrix):
    return dev.product(x, dev.weights(matrix.T.float()))


def norm(dev, x, weight, epsilon):
    t = dev.tt
    var = t.mul(t.sum(t.mul(x, x), dim=-1, keepdim=True), 1.0 / len(weight))
    inv = t.rsqrt(t.add(var, epsilon), fast_and_approximate_mode=False)
    return t.mul(t.mul(x, inv), put(dev, weight[None]))


def depthwise(dev, x, coeff):
    """Keep history on-device. Static shift matrices implement a causal 32-row tile."""
    t = dev.tt
    if x.shape[0] != 32:
        raise ValueError("One time tile required")
    acc = None
    for lag in range(coeff.shape[1]):
        if lag:
            pick = torch.eye(32 - lag)
            pick = torch.nn.functional.pad(pick, (0, lag, lag, 0))
            shifted = None
            d = dev.put(pick.bfloat16(), bf16=True)
            for item in dev.split(x):
                r = t.matmul(d, item, dtype=t.float32, compute_kernel_config=dev.compute)
                dev.counts["matmuls"] += 1
                shifted = r if shifted is None else t.add(shifted, r)
        else:
            shifted = x
        term = t.mul(shifted, put(dev, coeff[:, -1 - lag][None]))
        acc = term if acc is None else t.add(acc, term)
    return acc
