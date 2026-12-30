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

    def test_single_assigned_node_may_have_nonzero_minor(self):
        from tinybridge.device import has_hardware

        with tempfile.TemporaryDirectory() as tmp:
            vendor = Path(tmp) / "vendor"
            vendor.write_text("0x1e52\n")
            with (
                patch("tinybridge.device.accessible_nodes", return_value=[4]) as nodes,
                patch("tinybridge.device.Path.glob", return_value=[vendor]),
            ):
                self.assertTrue(has_hardware(0))
                self.assertFalse(has_hardware(1))
                nodes.return_value = [3, 4]
                self.assertFalse(has_hardware(0))
                self.assertTrue(has_hardware(4))
                vendor.write_text("0x0000\n")
                self.assertFalse(has_hardware(4))
                nodes.return_value = []
                self.assertFalse(has_hardware(0))

    def test_device_count_must_confirm_single_assignment(self):
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        from tinybridge.device import Device

        config = SimpleNamespace(throw_exception_on_fallback=False)
        tt = MagicMock(CONFIG=config)
        with (
            patch.dict("sys.modules", {"ttnn": tt, "torch": MagicMock()}),
            patch("tinybridge.device.has_hardware", return_value=True),
            patch("tinybridge.device.accessible_nodes", return_value=[4]),
            patch("tinybridge.device.Path.read_text", return_value="") as maps,
            patch.dict("os.environ", {}, clear=True),
        ):
            for n in (0, 2):
                tt.get_num_devices.return_value = n
                with self.assertRaises(ValueError), Device("hardware"):
                    self.fail("Unexpected device")
                self.assertFalse(config.throw_exception_on_fallback)
            tt.open_device.assert_not_called()
            tt.get_num_devices.return_value = 1
            with Device("hardware") as device:
                self.assertTrue(config.throw_exception_on_fallback)
                self.assertEqual(device.nodes, [4])
            tt.open_device.assert_called_once_with(device_id=0)
            self.assertFalse(config.throw_exception_on_fallback)
            maps.return_value = "/lib/libttsim_bh.so"
            with self.assertRaises(ValueError), Device("hardware"):
                self.fail("Simulation mistaken for hardware")
            self.assertFalse(config.throw_exception_on_fallback)
            self.assertEqual(tt.close_device.call_count, 2)
