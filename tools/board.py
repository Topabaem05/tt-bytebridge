"""Run or review a small, offline Blackhole acceptance test."""

import argparse
import json
import math
import os
import re
import sys
import tempfile
import zipfile
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path

MODEL = "Convergent-ch/Alpina-Micro-2.0-15K"
REV = "1234545c21895218c0023a4096d00add2f230dac"
DATA = ("model/config.json", "model/model.safetensors")
MODULES = (
    "__init__.py",
    "models.json",
    "cuda.py",
    "device.py",
    "hf.py",
    "local_model.py",
    "p150.py",
    "program.py",
    "smoke.py",
)
PAYLOAD = (*DATA, *("tinybridge/" + name for name in MODULES))
SIGNALS = ("TT_METAL_SIMULATOR", "TT_METAL_SLOW_DISPATCH_MODE", "TT_METAL_DISABLE_SFPLOADMACRO")


def check(value, reason):
    if not value:
        raise ValueError(reason)


def unpack(path, root):
    # Only write known leaf names to a fresh temporary directory.
    with zipfile.ZipFile(path) as z:
        names = set(PAYLOAD) | {"LICENSE", "NOTICE", "__main__.py"}
        check(set(z.namelist()) == names and len(z.namelist()) == len(names), "Bad archive")
        for name in PAYLOAD:
            check(0 < z.getinfo(name).file_size <= 65536, "Invalid member size")
            dest = root / name
            dest.parent.mkdir(exist_ok=True)
            with dest.open("xb") as f:
                f.write(z.read(name))


def expected_shapes():
    arrays = [[1], [17], [32], [7, 33], [32, 32], [33, 65]]
    shapes = {f"elementwise_{i}_{op}": shape for i, shape in enumerate(arrays) for op in "+-*"}
    shapes.update({f"matmul_{i}": s for i, s in enumerate([[1, 3], [32, 32], [33, 35]])})
    shapes.update({f"affine_{k}": [7] for k in "ERS"})
    shapes.update({f"decoder_{i}": [24 + i, 128] for i in range(4)})
    return shapes


def validate(d, backend, digest):
    check(backend in ("sim", "hardware", "cpu") and d["backend"] == backend, "Wrong backend")
    check(d["archive_sha256"] == digest, "Report and archive differ")
    check(type(d["device_id"]) is int and 0 <= d["device_id"] < 256, "Device ID")
    check(d["hardware_requested"] is (backend == "hardware"), "Inconsistent hardware flag")
    if backend == "sim":
        check(re.fullmatch("[a-f0-9]{64}", d["simulator_sha256"]), "Simulator hash required")
    else:
        check("simulator_sha256" not in d, "Unexpected simulator")
    if backend != "cpu":
        check(d["arch"] == "Arch.BLACKHOLE" and d["ttnn"] and d["torch"], "Blackhole required")
        check(d["throw_exception_on_fallback"] is True, "Automatic fallback must be disabled")
    else:
        check("arch" not in d and "ttnn" not in d, "Unexpected accelerator fields")
    check(d["model"] == MODEL and d["revision"] == REV and d["program"] == "ILO", "Model mismatch")
    check(d["generated_ids"] == [49, 8, 73, 85], "Unexpected greedy output")
    shapes = expected_shapes()
    check(set(d["checks"]) == set(shapes), "Missing or extra checks")
    for name, shape in shapes.items():
        row = d["checks"][name]
        check(row["shape"] == shape and row["passed"] is True, name)
        check(re.fullmatch("[a-f0-9]{64}", row["sha256"]), name)
        check(math.isfinite(row["max_abs"]) and row["max_abs"] >= 0, name)
        if name.startswith("elementwise"):
            check(row["max_abs"] == 0, name)
        else:
            check(0 <= row["relative_l2"] <= 0.01 and 0.999 <= row["pearson"] <= 1.000001, name)
        if name.startswith("decoder"):
            check(row["top1_matches"] == shape[0], name)
        if name not in ("decoder_1", "decoder_2", "decoder_3"):
            check(row["repeat_equal"] is True, name)
    check(d["passed"] is True, "Run failed")


def execute(opt, root, digest):
    sys.path.insert(0, str(root))
    from tinybridge.device import has_hardware, validate_backend

    if opt.mode == "info":
        summary = {
            "python": sys.version.split()[0],
            "archive_sha256": digest,
            "torch_available": find_spec("torch") is not None,
            "ttnn_available": find_spec("ttnn") is not None,
            "device_access": has_hardware(opt.device),
            "simulator_settings_present": any(key in os.environ for key in SIGNALS),
            "device_opened": False,
        }
        print(json.dumps(summary, indent=2))
        return
    if opt.mode == "hardware":
        check(not any(k in os.environ for k in SIGNALS), "Unset simulator variables first")
    if opt.mode != "cpu":
        validate_backend(opt.mode, opt.device, os.environ)
    target = opt.report or Path(
        {"cpu": "cpu.json", "sim": "sim.json", "hardware": "board.json"}[opt.mode]
    )
    check(not target.exists() and not target.is_symlink(), "Choose a new --report file")
    from tinybridge.smoke import exercise

    data = exercise(opt.mode, opt.device, root / "model")
    data.update(archive_sha256=digest, device_id=opt.device)
    try:
        validate(data, opt.mode, digest)
    except (ValueError, KeyError, TypeError):
        data["passed"] = False
        raise
    finally:
        serialized = json.dumps(data, indent=2, sort_keys=True, allow_nan=False)
        with target.open("x") as f:
            f.write(serialized + "\n")
    print(f"PASS {opt.mode} · 28 checks · 102 prefix decisions · {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for choice in ("info", "cpu", "sim", "hardware"):
        p = sub.add_parser(choice)
        p.add_argument("--device", type=int, default=0)
        if choice != "info":
            p.add_argument("--report", type=Path)
    review = sub.add_parser("verify")
    review.add_argument("file", type=Path)
    review.add_argument("--expect", required=True, choices=["cpu", "sim", "hardware"])
    opt = parser.parse_args()
    path = Path(sys.argv[0])
    check(path.stat().st_size <= 256 * 1024, "Unexpected archive size")
    digest = sha256(path.read_bytes()).hexdigest()
    if opt.mode == "verify":
        with opt.file.open("rb") as f:
            raw = f.read(65537)
        check(len(raw) <= 65536, "Report too large")
        validate(json.loads(raw), opt.expect, digest)
        print(f"Valid {opt.expect} report for this archive. No device was opened.")
        return
    check(0 <= opt.device < 256, "Invalid device ID")
    with tempfile.TemporaryDirectory(prefix="ttb-") as tmp:
        root = Path(tmp)
        unpack(path, root)
        execute(opt, root, digest)


if __name__ == "__main__":
    try:
        main()
    except (
        KeyError,
        TypeError,
        ValueError,
        RuntimeError,
        ImportError,
        OSError,
        zipfile.BadZipFile,
    ) as error:
        sys.exit(f"Board check failed. {error}")
