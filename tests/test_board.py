import json
import tempfile
import unittest
import zipfile
from copy import deepcopy
from io import BytesIO
from pathlib import Path

from tools import board
from tools.pack_board import build

BASE = Path(__file__).resolve().parents[1]


class BoardTests(unittest.TestCase):
    def setUp(self):
        self.r = json.loads((BASE / "docs/blackhole-sim.json").read_text())
        self.r.update(archive_sha256="a" * 64, device_id=0)
        self.check = lambda v, b="sim": board.validate(v, b, "a" * 64)

    def test_simulation_is_not_hardware(self):
        self.check(self.r)
        for backend in ("hardware", "cpu", "typo"):
            with self.assertRaises(ValueError):
                self.check(self.r, backend)
        changed = dict(self.r, backend="hardware", hardware_requested=True)
        with self.assertRaises(ValueError):
            self.check(changed, "hardware")
        with self.assertRaises(ValueError):
            board.validate(self.r, "sim", "b" * 64)

    def test_bad_result(self):
        for key, value in [
            ("throw_exception_on_fallback", False),
            ("program", "ILLLO"),
            ("generated_ids", [49, 8, 73, 84]),
            ("device_id", True),
            ("arch", "Arch.WORMHOLE"),
            ("revision", "b" * 40),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.check(dict(self.r, **{key: value}))
        for name, key, value in [
            ("affine_R", "shape", [1]),
            ("elementwise_1_*", "max_abs", 1e-8),
            ("decoder_3", "top1_matches", 26),
            ("matmul_1", "relative_l2", 0.02),
            ("matmul_0", "pearson", 0.1),
            ("affine_S", "max_abs", float("nan")),
            ("decoder_0", "repeat_equal", False),
            ("matmul_0", "sha256", "?"),
        ]:
            d = deepcopy(self.r)
            d["checks"][name][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.check(d)
        self.r["checks"].pop("decoder_0")
        with self.assertRaises(ValueError):
            self.check(self.r)

    def test_rejects_random_weights(self):
        with tempfile.TemporaryDirectory() as home:
            root = Path(home)
            for fn in ("config.json", "model.safetensors"):
                (root / fn).write_bytes(b"bad")
            dest = root / "bundle.pyz"
            with self.assertRaises(ValueError):
                build(root, dest)
            self.assertFalse(dest.exists())

    def test_extraction_forbids_unknown_entries(self):
        with tempfile.TemporaryDirectory() as home:
            f = BytesIO()
            with zipfile.ZipFile(f, "w") as zf:
                zf.writestr("payload/../bad", b"bad")
            f.seek(0)
            with self.assertRaises(ValueError):
                board.unpack(f, Path(home))
            self.assertFalse(list(Path(home).iterdir()))
