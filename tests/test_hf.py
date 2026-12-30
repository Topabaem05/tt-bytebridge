import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from tinybridge.hf import bind, catalog, compile_hf, decode, open_files


class PinnedText(unittest.TestCase):
    def test_catalog(self):
        self.assertGreaterEqual(len(catalog()), 5)
        for item in catalog().values():
            self.assertLessEqual(item["files"]["model.safetensors"]["bytes"], 2097152)
            self.assertEqual(len(item["sha"]), 40)
        for bad in (b"{}", b"[]", b"a" * 32000):
            with self.assertRaises(ValueError):
                compile_hf(bad)

    def test_decoder_order(self):
        code = b"ILLLO"
        self.assertEqual(decode(code, 3), (0, 1, 2))
        for bad in [b"ILLLO?", b"LLL", b"ILLLOO", b"IOL", b"ILLO", b"", b"IOLLO"]:
            with self.assertRaises(ValueError):
                decode(bad, 3)

    def test_metadata_and_tamper(self):
        cfg = b'{"num_hidden_layers":2}'
        w = b"test stub"
        data = {"config.json": cfg, "model.safetensors": w}
        fixture = {
            "stub": {
                "source": "test/model",
                "sha": "f" * 40,
                "layers": 2,
                "files": {
                    k: {"bytes": len(v), "sha256": sha256(v).hexdigest()} for k, v in data.items()
                },
            }
        }
        with (
            patch("tinybridge.hf.catalog", return_value=fixture),
            tempfile.TemporaryDirectory() as folder,
        ):
            root = Path(folder)
            for k, v in data.items():
                (root / k).write_bytes(v)
            self.assertEqual(b"ILLO", compile_hf(cfg))
            self.assertEqual("test/model", bind(root, b"ILLO")["source"])
            with self.assertRaises(ValueError):
                bind(root, b"ILO")
            (root / "model.safetensors").write_bytes(w[::-1])
            with self.assertRaises(ValueError):
                bind(root, b"ILLO")
            with self.assertRaises(ValueError):
                open_files("not-a-model", root)
