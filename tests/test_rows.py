"""Projection kit checks. No network, checkpoint or hardware dependency."""

import json
import tempfile
import unittest
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from tools.p150.__main__ import build, read_response
from tools.p150.kit import PIN_FILE, TRIAL_FILE, TRIAL_SHA, WEIGHT_BYTES, digest, validate_pins
from tools.p150.review import review

BASE = Path(__file__).resolve().parents[1]


class Reply(BytesIO):
    def __init__(self, data=b"abcd", code=206, span="bytes 2-5/12"):
        super().__init__(data)
        self.status = code
        self.headers = {"Content-Range": span}


class Rows(unittest.TestCase):
    def test_exact_slice_only(self):
        row = dict(offset=2, size=4, total=12, sha256=digest(b"abcd"))
        self.assertEqual(read_response(Reply(), row), b"abcd")
        for bad in [
            Reply(code=200),
            Reply(span=None),
            Reply(span="bytes 3-6/12"),
            Reply(b"abc"),
            Reply(b"abcde"),
            Reply(b"abcd" * 10),
            Reply(b"dbca"),
        ]:
            with self.assertRaises(ValueError):
                read_response(bad, row)
        for h, v in [("Content-Encoding", "gzip"), ("Content-Length", "12")]:
            bad = Reply()
            bad.headers[h] = v
            with self.assertRaises(ValueError):
                read_response(bad, row)
            self.assertEqual(bad.tell(), 0)

    def test_no_overwrite_or_implicit_download(self):
        table = (BASE / PIN_FILE).read_bytes()
        spec = validate_pins(table)
        with self.assertRaises(ValueError):
            validate_pins(table + b" ")
        self.assertEqual(sum(r["size"] for r in spec["rows"].values()), WEIGHT_BYTES)
        with tempfile.TemporaryDirectory() as folder, patch("tools.p150.__main__.fetch") as remote:
            d = Path(folder)
            dest = d / "a.pyz"
            with self.assertRaises(ValueError):
                build(spec, dest, d)
            self.assertFalse(dest.exists())
            dest.write_bytes(b"old data")
            with self.assertRaises(ValueError):
                build(spec, dest, None)
            self.assertEqual(dest.read_bytes(), b"old data")
            remote.assert_not_called()

    def test_kit_rehearsals(self):
        trial = json.loads((BASE / TRIAL_FILE).read_bytes())
        sig = "6f36125e1a7cfd22325074c4a022d28abc598f896db3b4757b208ae2bfdddd1b"
        for backend in ("sim", "cpu"):
            report = json.loads((BASE / f"docs/p150-kit-{backend}.json").read_bytes())
            self.assertIs(report["passed"], True)
            review(report, trial, backend, sig)
            with self.assertRaises(ValueError):
                review(report, trial, "hardware", sig)
            if backend == "sim":
                for key, row in report["matrices"].items():
                    for fmt, data in row["formats"].items():
                        prior = trial["projections"]["matrices"][key]["formats"][fmt]
                        self.assertEqual(data["output_sha256"], prior["output_sha256"])

    def test_physical_record(self):
        raw = (BASE / TRIAL_FILE).read_bytes()
        self.assertEqual(digest(raw), TRIAL_SHA)
        trial = json.loads(raw)
        old = trial["initial_triolet_stream"]
        self.assertIs(old["passed"], False)
        self.assertIs(old["checks"]["masked_255"], False)
        self.assertIs(old["checks"]["masked_257"], False)
        self.assertIs(trial["initial_dr_stream"]["passed"], True)
        base = trial["projections"]
        report = dict(
            base,
            archive_sha256="a" * 64,
            components=trial["components"],
            probabilities=trial["probabilities"],
            physical_nodes=base["opened"]["character_devices"],
            simulator_mapped=base["opened"]["simulator_mapping"],
        )
        for key, part in report["components"].items():
            self.assertTrue(part["passed"] and part["part"] == key)
            self.assertFalse(part["checkpoint_forward"])
        review(report, trial, "hardware", "a" * 64)
        for mode in ["sim", "cpu"]:
            with self.assertRaises(ValueError):
                review(report, trial, mode, "a" * 64)
        for path, value in [
            (("components", "dr-delta", "checks", "reset_equal"), False),
            (("components", "triolet-stream", "checks", "resident"), False),
            (("components", "triolet-head", "metrics", "gated", "rel_l2"), 0.013),
            (("probabilities", 1, "after", "masked_nonzero"), 1),
            (("probabilities", 3, "after", "total_fp32"), 0.95),
            (("matrices", "dr-head", "formats", "bfloat8_b", "failed_rows"), [19]),
            (("matrices", "triolet-conv", "source_sha256"), "b" * 64),
            (("checkpoint_forward",), True),
            (("simulator_mapped",), True),
            (("throw_exception_on_fallback",), False),
            (("physical_nodes",), []),
        ]:
            obj = deepcopy(report)
            row = obj
            for name in path[:-1]:
                row = row[name]
            row[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                review(obj, trial, "hardware", "a" * 64)
