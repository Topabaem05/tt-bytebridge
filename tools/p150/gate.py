"""Independent output checks using double precision accumulation."""

from hashlib import sha256

import numpy as np


def fingerprint(x):
    return sha256(np.ascontiguousarray(x, dtype="<f4").tobytes()).hexdigest()


def vector_metrics(ref, out):
    a, b = (np.asarray(x, dtype="d") for x in (ref, out))
    if a.shape != b.shape or a.size == 0 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Invalid shape or nonfinite data")
    a, b = a.ravel(), b.ravel()
    err = float(np.max(np.abs(a - b)))
    if a.std() < 1e-6 or np.mean(a * a) < 1e-12:
        return dict(passed=err <= 1e-5, max_abs=err, rel_l2=None, pcc=None)
    rel = float(np.linalg.norm(a - b) / np.linalg.norm(a))
    x, y = a - a.mean(), b - b.mean()
    pcc = float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y))) if y.any() else 0.0
    return dict(passed=rel <= 0.01 and pcc >= 0.999, max_abs=err, rel_l2=rel, pcc=pcc)


def compare(ref, out):
    if ref.shape != out.shape or ref.ndim < 2 or not len(ref):
        raise ValueError("Expected nonempty aligned rows")
    metrics = [vector_metrics(a, b) for a, b in zip(ref, out)]
    failed = [i for i, r in enumerate(metrics) if not r["passed"]]
    return dict(
        passed=not failed,
        rows=len(metrics),
        failed_rows=failed,
        max_abs=max(r["max_abs"] for r in metrics),
        max_rel_l2=max((r["rel_l2"] for r in metrics if r["rel_l2"] is not None), default=None),
        min_pcc=min((r["pcc"] for r in metrics if r["pcc"] is not None), default=None),
        absolute_only=sum(r["rel_l2"] is None for r in metrics),
        reference_sha256=fingerprint(ref),
        output_sha256=fingerprint(out),
    )
