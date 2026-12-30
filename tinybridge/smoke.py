"""Self-contained device checks with an optional complete, pinned Llama decoder."""

import os
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path

import numpy as np

from .cuda import ADD, compile_cuda
from .device import Device, runtime_version
from .hf import MAX_CONFIG, bind, compile_hf, cpu_logits, small_file
from .program import Program, cpu, require


def compare(ref, value):
    a, b = np.asarray(ref, "d"), np.asarray(value, "d")
    require(
        a.size and a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(),
        "Bad result",
    )
    err = float(np.max(np.abs(a - b)))
    rel, pcc, passed = None, None, err <= 1e-5
    if a.std() > 1e-6:
        rel = float(np.linalg.norm(a - b) / np.linalg.norm(a))
        pcc = float(np.corrcoef(a.ravel(), b.ravel())[0, 1]) if b.std() else 0.0
        passed = rel <= 0.01 and pcc >= 0.999
    return {
        "max_abs": err,
        "relative_l2": rel,
        "pearson": pcc,
        "passed": passed,
        "shape": list(a.shape),
        "sha256": sha256(np.ascontiguousarray(value, dtype="<f4").tobytes()).hexdigest(),
    }


def probes():
    rng = np.random.default_rng(417)

    def x(*shape):
        return rng.integers(-64, 65, size=shape, dtype=np.int16).astype("f") / 64

    for i, shape in enumerate(((1,), (17,), (32,), (7, 33), (32, 32), (33, 65))):
        for op in (b"+", b"-", b"*"):
            code = compile_cuda(ADD.replace(b"+y", op + b"y"))
            yield f"elementwise_{i}_{op.decode()}", code, x(*shape), x(*shape)
    for i, (m, k, n) in enumerate(((1, 7, 3), (32, 32, 32), (33, 63, 35))):
        yield f"matmul_{i}", b"@", x(m, k), x(k, n)
    layers = [(x(35, 64) / 8, x(64)), (x(64, 7) / 8, x(7))]
    for op in b"ERS":
        p = Program(bytes([op]) + b"A", (35,), layers)
        yield "affine_" + chr(op), p, x(35), None


def exercise(backend, device_id, model=None):
    report = {
        "backend": backend,
        "checks": {},
        "numpy": np.__version__,
        "hardware_requested": backend == "hardware",
    }
    if model:
        code = compile_hf(small_file(Path(model) / "config.json", MAX_CONFIG))
        source = bind(model, code)
    with nullcontext() if backend == "cpu" else Device(backend, device_id) as dev:
        if dev is not None:
            report.update(
                arch=dev.arch,
                ttnn=runtime_version(),
                torch=str(dev.torch.__version__),
                throw_exception_on_fallback=bool(dev.tt.CONFIG.throw_exception_on_fallback),
            )
            if backend == "hardware":
                report.update(physical_nodes=dev.nodes, logical_devices=dev.logical_devices)
            if backend == "sim":
                report["simulator_sha256"] = sha256(
                    Path(os.environ["TT_METAL_SIMULATOR"]).read_bytes()
                ).hexdigest()
        for name, p, x, y in probes():
            expected = cpu(p, x, y)
            fn = cpu if dev is None else dev.run
            actual = fn(p, x, y)
            row = compare(expected, actual)
            row["repeat_equal"] = np.array_equal(actual, fn(p, x, y))
            row["passed"] &= row["repeat_equal"]
            if name.startswith("elementwise"):
                row["passed"] &= row["max_abs"] == 0
            report["checks"][name] = row
        if model:
            if dev is not None:
                from .p150 import TinyDecoder

                decoder = TinyDecoder(dev.handle, model, source, code=code)
            seq = source["demo_ids"].copy()
            generated = []
            for i, target in enumerate(source["expected"][:4]):
                expected = cpu_logits(model, source, code, seq)
                actual = decoder(seq) if dev else cpu_logits(model, source, code, seq)
                row = compare(expected, actual)
                token = int(np.argmax(actual[-1]))
                row["top1_matches"] = int(np.count_nonzero(actual.argmax(1) == expected.argmax(1)))
                row["passed"] &= token == target == int(np.argmax(expected[-1]))
                if i == 0:
                    repeat = decoder(seq) if dev else cpu_logits(model, source, code, seq)
                    row["repeat_equal"] = np.array_equal(repeat, actual)
                    row["passed"] &= row["repeat_equal"]
                generated.append(token)
                seq.append(token)
                report["checks"][f"decoder_{i}"] = row
            report.update(
                model=source["source"],
                revision=source["sha"],
                program=code.decode(),
                generated_ids=generated,
            )
    report["passed"] = all(row["passed"] for row in report["checks"].values())
    return report
