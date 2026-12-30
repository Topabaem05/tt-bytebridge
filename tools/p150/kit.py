"""Shared, offline checks for the private projection archive and its receipts."""

import json
import math
import re
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

PIN_SHA = "e05bc224fad280f50ea30e269f31fa61bb2f31286243162a7999f4f71dd46575"
TRIAL_SHA = "108a0b2581e0fbb9933e6463fe38f972710c8abaee30a0757aaa8946d64be4b8"
PIN_FILE = "tools/p150/pins.json"
TRIAL_FILE = "docs/p150-rows.json"
WEIGHT_BYTES = 12_328_128
MAX_READ = 4 * 1024**2
RUNTIME = ["__init__", "program", "cuda", "device"]
MODULES = [
    "__init__",
    "kit",
    "runner",
    "review",
    "components",
    "triolet_device",
    "dr_device",
    "head_device",
    "probe_common",
    "gate",
    "streaming",
    "stream_renorm",
]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def validate_pins(data):
    check(digest(data) == PIN_SHA, "Unexpected pin table")
    spec = json.loads(data)
    total = 0
    for tag, r in spec["rows"].items():
        n = r["size"]
        check(0 < n <= MAX_READ and 0 <= r["offset"] <= r["total"] - n, tag)
        check(n == math.prod(r["shape"]) * {"BF16": 2, "F32": 4}[r["dtype"]], tag)
        check(re.fullmatch(r"[a-z_]+", tag), "Invalid tag")
        total += n
    check(total == WEIGHT_BYTES and len(spec["rows"]) == 29, "Unexpected sample volume")
    return spec


def files(spec):
    for name, item in spec["terms"].items():
        yield "terms/Triolet-" + name, item
    for tag, item in spec["rows"].items():
        yield "data/" + tag + ".bin", item


def payload(spec):
    scripts = {f"tools/p150/{m}.py" for m in MODULES} | {f"tinybridge/{m}.py" for m in RUNTIME}
    return (
        scripts
        | {f for f, _ in files(spec)}
        | {"LICENSE", "NOTICE", PIN_FILE, TRIAL_FILE, "tools/__init__.py", "__main__.py"}
    )


def validate_bytes(content, item):
    check(len(content) == item["size"] and digest(content) == item["sha256"], "Source mismatch")
    return content


def verify_zip(path):
    path = Path(path)
    check(path.stat().st_size <= 16 * 1024**2, "Oversize archive")
    with ZipFile(path) as z:
        names = set(z.namelist())
        check(len(names) == len(z.namelist()) <= 60, "Duplicate or unexpected entries")
        check(sum(i.file_size for i in z.infolist()) < 16 * 1024**2, "Oversize payload")
        spec = validate_pins(z.read(PIN_FILE))
        check(names == payload(spec) | {"digests.json"}, "Unexpected contents")
        manifest = json.loads(z.read("digests.json"))
        check(set(manifest) == payload(spec), "Inventory mismatch")
        for f, expected in manifest.items():
            check(digest(z.read(f)) == expected, "Corrupt file " + f)
        for name, row in files(spec):
            validate_bytes(z.read(name), row)
        trial = z.read(TRIAL_FILE)
        check(digest(trial) == TRIAL_SHA, "Unexpected reference")
        return spec, json.loads(trial), digest(path.read_bytes())
