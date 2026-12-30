"""Describe the bytes used in the documented examples. Run with the ONNX extra."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def compile_bytes(mode, source, *args):
    return subprocess.run(
        [sys.executable, "-B", "-m", "tinybridge", mode, *args],
        cwd=ROOT,
        input=source,
        capture_output=True,
        check=True,
    ).stdout


def main():
    source = (ROOT / "examples/add.cu").read_bytes()
    program = compile_bytes("c", source)
    catalog = json.loads((ROOT / "tinybridge/models.json").read_bytes())
    hybrid = {}
    for key, report in json.loads((ROOT / "docs/hybrid-port.json").read_bytes()).items():
        data = json.dumps(report["schedule_input"]).encode()
        code = compile_bytes("s", data)
        if code.hex() != report["program_hex"]:
            raise RuntimeError("Compiled schedule disagrees with the published program")
        hybrid[key] = {
            "config_bytes": report["configuration_bytes"],
            "program_bytes": len(code),
            "program_hex": code.hex(),
        }
    with tempfile.TemporaryDirectory() as tmp:
        onnx = Path(tmp) / "model.onnx"
        params = Path(tmp) / "model.tbw"
        subprocess.run([sys.executable, ROOT / "examples/make_mlp.py", onnx], check=True)
        model_code = compile_bytes("o", onnx.read_bytes(), "--params", str(params))
        raw = {
            "command_ascii_without_redirection": {
                cmd: len(cmd.encode("ascii")) for cmd in ("tb c", "tb o", "tb h", "tb s")
            },
            "hybrid_schedules": hybrid,
            "cuda": {
                "source": len(source),
                "program": program.decode("ascii"),
                "program_bytes": len(program),
            },
            "synthetic_onnx": {
                "file": onnx.stat().st_size,
                "program": model_code.decode("ascii"),
                "program_bytes": len(model_code),
                "packed_parameters": params.stat().st_size,
            },
            "text": {
                name: {
                    "program_bytes": meta["layers"] + 2,
                    "config": meta["files"]["config.json"]["bytes"],
                    "weights": meta["files"]["model.safetensors"]["bytes"],
                }
                for name, meta in catalog.items()
            },
            "tinybridge_python_sources": sum(
                p.stat().st_size for p in (ROOT / "tinybridge").glob("*.py")
            ),
            "pin_catalog": (ROOT / "tinybridge/models.json").stat().st_size,
            "external": ["Python", "NumPy", "PyTorch", "ONNX", "TT-NN", "device kernels"],
        }
    text = json.dumps(raw, sort_keys=True, indent=2) + "\n"
    (ROOT / "docs/sizes.json").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
