import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import compile_cuda, compile_onnx, pack, run, unpack
from .hf import MAX_CONFIG, catalog, compile_hf, generate, open_files, small_file
from .program import MAX_BYTES, MAX_OPS, require


def backend(cli, *, required=False):
    cli.add_argument(
        "--backend", choices=["cpu", "sim", "hardware"], required=required, default="cpu"
    )
    cli.add_argument("--device", type=int, default=0)


def main():
    cli = argparse.ArgumentParser(prog="tb")
    sub = cli.add_subparsers(dest="cmd", required=True)
    sub.add_parser("c", help="Lower a supported CUDA kernel from stdin")
    onnx = sub.add_parser("o", help="Lower a small ONNX MLP from stdin")
    onnx.add_argument("--params", type=Path, help="Write external parameters to a new file")
    speech = sub.add_parser("a", help="Compile a three-byte Fun-ASR-Nano stage schedule")
    speech.add_argument(
        "--gguf", type=Path, help="Read the pinned local GGUF metadata instead of stdin JSON"
    )
    sub.add_parser("s", help="Compile a hybrid layer schedule from a JSON configuration")
    sub.add_parser("h", help="Lower a pinned Hugging Face config from stdin")
    fetch = sub.add_parser(
        "fetch", help="Explicitly download the two pinned files for one small model"
    )
    fetch.add_argument("name", choices=sorted(catalog()))
    fetch.add_argument("root", type=Path)
    runner = sub.add_parser("r", help="Execute a program from stdin")
    runner.add_argument("--x", help="JSON vector or matrix")
    runner.add_argument("--y", help="Second JSON input")
    runner.add_argument("--params", type=Path, help="External affine weights")
    runner.add_argument("--model", type=Path, help="Local pinned text model folder")
    runner.add_argument("--ids", help="Comma-separated token IDs")
    runner.add_argument("--steps", type=int, default=1)
    backend(runner)
    smoke = sub.add_parser("check", help="Run deterministic parity tests on the chosen backend")
    smoke.add_argument("--model", type=Path, help="Also run a complete local text decoder")
    smoke.add_argument("--report", type=Path, help="Write a new JSON report file")
    backend(smoke, required=True)
    opt = cli.parse_args()
    if opt.cmd == "c":
        code = compile_cuda(sys.stdin.buffer.read(4097))
    elif opt.cmd == "o":
        p = compile_onnx(sys.stdin.buffer.read(MAX_BYTES + 1))
        if opt.params:
            with opt.params.open("xb") as stream:
                stream.write(pack(p))
        code = p.code
    elif opt.cmd == "a":
        from .audio import MAX_CONFIG_BYTES, compile_audio, compile_gguf

        if opt.gguf is None:
            code = compile_audio(sys.stdin.buffer.read(MAX_CONFIG_BYTES + 1))
        else:
            code = compile_gguf(opt.gguf)
    elif opt.cmd == "s":
        from .schedule import MAX_CONFIG_BYTES, compile_schedule

        code = compile_schedule(sys.stdin.buffer.read(MAX_CONFIG_BYTES + 1))
    elif opt.cmd == "h":
        code = compile_hf(sys.stdin.buffer.read(MAX_CONFIG + 1))
    elif opt.cmd == "fetch":
        info = open_files(opt.name, opt.root)
        print(json.dumps({"source": info["source"], "revision": info["sha"]}))
        return
    elif opt.cmd == "check":
        from .smoke import exercise

        result = exercise(opt.backend, opt.device, opt.model)
        data = json.dumps(result, sort_keys=True, indent=2, allow_nan=False)
        if opt.report:
            with opt.report.open("x") as stream:
                stream.write(data + "\n")
        print(data)
        raise SystemExit(0 if result["passed"] else 1)
    else:
        code = sys.stdin.buffer.read(MAX_OPS + 1)
        if opt.model is not None:
            require(opt.x is opt.y is opt.params is None, "Use --ids for a text program")
            ids = [int(s) for s in opt.ids.split(",")] if opt.ids is not None else None
            result = generate(
                opt.model, code, ids=ids, steps=opt.steps, backend=opt.backend, device_id=opt.device
            )
        else:
            require(
                opt.x is not None and opt.ids is None and opt.steps == 1,
                "Expected --x for array input",
            )
            p = unpack(code, small_file(opt.params, MAX_BYTES)) if opt.params else code
            x = np.asarray(json.loads(opt.x), dtype="<f4")
            y = np.asarray(json.loads(opt.y), dtype="<f4") if opt.y is not None else None
            result = run(p, x, y, backend=opt.backend, device_id=opt.device).tolist()
        print(json.dumps({"backend": opt.backend, "result": result}, allow_nan=False))
        return
    sys.stdout.buffer.write(code)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ImportError, ValueError, RuntimeError, OverflowError, TypeError) as exc:
        sys.exit(f"tb: {exc}")
