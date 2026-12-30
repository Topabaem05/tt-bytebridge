"""Build a reproducible zipapp from the two already pinned Alpina files."""

import argparse
import io
import json
import zipfile
from hashlib import sha256
from pathlib import Path

if __package__:
    from .board import DATA, MODEL, MODULES, REV, check
else:
    from board import DATA, MODEL, MODULES, REV, check

BASE = Path(__file__).resolve().parents[1]


def build(model, dest):
    entry = json.loads((BASE / "tinybridge/models.json").read_bytes())["alpina-micro-2.0-15k"]
    check((entry["source"], entry["sha"]) == (MODEL, REV), "Wrong catalog entry")
    files = {}
    for member in DATA:
        src = model / Path(member).name
        spec = entry["files"][src.name]
        check(
            src.is_file() and not src.is_symlink() and src.stat().st_size == spec["bytes"],
            "Missing or wrong file " + src.name,
        )
        data = src.read_bytes()
        check(sha256(data).hexdigest() == spec["sha256"], "Digest mismatch " + src.name)
        files[member] = data
    for name in MODULES:
        files["tinybridge/" + name] = (BASE / "tinybridge" / name).read_bytes()
    files["__main__.py"] = (BASE / "tools/board.py").read_bytes()
    files["LICENSE"] = (BASE / "LICENSE").read_bytes()
    files["NOTICE"] = (
        "TT ByteBridge offline board check, Apache License 2.0\n"
        "Includes TT-NN decoder code adapted from earlier Haverbex simulator ports.\n"
        f"Original config and SafeTensors checkpoint by Convergent, {MODEL}, unmodified.\n"
        f"https://huggingface.co/{MODEL}/tree/{REV}\n"
        "The model is distributed under the Apache License 2.0. See LICENSE.\n"
        "The other catalog entries contain only metadata. No TT-NN, simulator or driver is bundled.\n"
    ).encode()
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as z:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    archive = stream.getvalue()
    check(len(archive) <= 256 * 1024, "Unexpected zipapp size")
    with dest.open("xb") as f:
        f.write(archive)
    print(len(archive), sha256(archive).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    build(args.model, args.dest)
