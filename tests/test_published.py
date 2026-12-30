"""Check release evidence without downloading a checkpoint or opening an accelerator."""

import json
import math
from pathlib import Path
import re
import unittest

from tools.board import validate

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
CATALOG = json.loads((ROOT / "tinybridge/models.json").read_bytes())
VOCAB = {
    "alpina-micro-2.0-15k": 128,
    "loomnano-100k": 19,
    "quasar-3.2-256k": 2048,
    "quasar-3.2-461k": 2048,
    "slm-tavenel-story-935k": 1024,
    "quasar-3.5-100k": 320,
}


class Reports(unittest.TestCase):
    def test_packaged_runs(self):
        for backend, digest in [
            ("hardware", "28750561e3c9026e6411b3ab2eb7ce894dfc5578ac797f4ff60fb6e7a70e0774"),
            ("sim", "7f4b436cdd5b2f2cd4dcabf38b391f42954f2b5ce6a5d34de93866214d482376"),
        ]:
            with self.subTest(backend=backend):
                report = json.loads((DOCS / f"board-{backend}.json").read_bytes())
                validate(report, backend, digest)
                self.assertEqual(report["device_id"], 0)
                if backend == "hardware":
                    self.assertEqual(report["physical_nodes"], [4])
                    self.assertEqual(report["logical_devices"], 1)
                else:
                    self.assertNotIn("physical_nodes", report)

    def test_six_models_on_both_backends(self):
        for backend in ("hardware", "sim"):
            rows = json.loads((DOCS / f"text-{backend}.json").read_bytes())
            models = {item["model"]: item for item in rows}
            self.assertEqual(len(rows), len(CATALOG))
            self.assertEqual(set(models), {m["source"] for m in CATALOG.values()})
            total = tokens = 0
            for name, spec in CATALOG.items():
                with self.subTest(model=name, backend=backend):
                    record = models[spec["source"]]
                    self.assertEqual(record["revision"], spec["sha"])
                    self.assertEqual(record["backend"], backend)
                    self.assertEqual(record["program"], "I" + "L" * spec["layers"] + "O")
                    self.assertEqual(record["generated_ids"], spec["expected"][:4])
                    self.assertEqual(record["arch"], "Arch.BLACKHOLE")
                    self.assertIs(record["throw_exception_on_fallback"], True)
                    self.assertIs(record["passed"], True)
                    self.assertIs(record["hardware_requested"], backend == "hardware")
                    if backend == "hardware":
                        self.assertNotIn("simulator_sha256", record)
                        self.assertEqual(record["logical_devices"], 1)
                        self.assertEqual(record["physical_nodes"], [4])
                    else:
                        self.assertTrue(re.fullmatch("[a-f0-9]{64}", record["simulator_sha256"]))
                    for i in range(4):
                        row = record["checks"][f"decoder_{i}"]
                        length = len(spec["demo_ids"]) + i
                        self.assertEqual(row["shape"], [length, VOCAB[name]])
                        self.assertEqual(row["top1_matches"], length)
                        self.assertIs(row["passed"], True)
                        self.assertTrue(math.isfinite(row["max_abs"]))
                        self.assertTrue(0 <= row["relative_l2"] <= 0.01)
                        self.assertTrue(0.999 <= row["pearson"] <= 1.000001)
                        if i == 0:
                            self.assertIs(row["repeat_equal"], True)
                        total += length
                        tokens += 1
            self.assertEqual((total, tokens), (308, 24))

    def test_source_sizes(self):
        counts = json.loads((DOCS / "sizes.json").read_bytes())
        size = sum(p.stat().st_size for p in (ROOT / "tinybridge").glob("*.py"))
        self.assertEqual(size, counts["tinybridge_python_sources"])
        for name, model in CATALOG.items():
            self.assertEqual(model["layers"] + 2, counts["text"][name]["program_bytes"])
