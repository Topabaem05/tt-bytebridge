import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tinybridge.device import tile, validate_backend


class Guard(unittest.TestCase):
    def test_mode_is_explicit(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "libttsim_bh.so"
            p.touch()
            cfg = {"TT_METAL_SIMULATOR": str(p), "TT_METAL_SLOW_DISPATCH_MODE": "1"}
            self.assertEqual("sim", validate_backend("sim", 0, cfg))
            for env, mode, index in [
                (cfg, "hardware", 0),
                ({}, "sim", 0),
                (cfg, "cpu", 0),
                (cfg, "sim", -1),
                (cfg, "sim", True),
                (dict(cfg, TT_METAL_SLOW_DISPATCH_MODE="0"), "sim", 0),
                (dict(cfg, TT_METAL_SIMULATOR=""), "sim", 0),
            ]:
                with self.assertRaises(ValueError):
                    validate_backend(mode, index, env)
            with (
                patch("tinybridge.device.has_hardware", return_value=False),
                self.assertRaises(ValueError),
            ):
                validate_backend("hardware", 0, {})
            with patch("tinybridge.device.has_hardware", return_value=True):
                self.assertEqual("hardware", validate_backend("hardware", 0, {}))
                with self.assertRaises(ValueError):
                    validate_backend("hardware", 0, {"TT_METAL_SIMULATOR": "a"})
        self.assertEqual([32, 32, 64, 128], [tile(n) for n in (1, 32, 33, 127)])
