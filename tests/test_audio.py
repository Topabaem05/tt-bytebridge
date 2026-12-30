"""All schedule tests run offline. The mock file tests contain no recorded speech or weights."""

import hashlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tinybridge import audio

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = (ROOT / "examples/fun-asr.json").read_bytes()
GOOD = bytes.fromhex("32 25 70")


class SpeechTests(unittest.TestCase):
    def test_stage_order(self):
        self.assertEqual(audio.compile_audio(EXAMPLE), GOOD)
        self.assertEqual(audio.expand_audio(GOOD), (50, 20, 2, 28))
        for i in range(4):
            for n in range(1, 64):
                t = [1, 2, 3, 4]
                t[i] = n
                self.assertEqual(audio.expand_audio(audio.encode_audio(tuple(t))), tuple(t))
        for t in [(0, 2, 3, 4), (1, 2, 3, 64), (1, 2, 3, 4.0), (True, 2, 3, 4), (1, 2, 3)]:
            with self.assertRaises(ValueError):
                audio.encode_audio(t)
        for code in [b"", b"\x01", b"\x01\0\0", GOOD + b"x", bytearray(GOOD)]:
            with self.assertRaises(ValueError):
                audio.expand_audio(code)

    def test_reject_bad_config(self):
        for raw in (
            b"{}",
            b"[]",
            EXAMPLE + b" " * 65536,
            b"\xff",
            b'{"x":NaN}',
            b"[" * 1200 + b"]" * 1200,
            b'{"model_type":"fun_asr_nano",' + EXAMPLE[1:],
        ):
            with self.assertRaises(ValueError):
                audio.compile_audio(raw)
        for part, k, val in [
            (None, "model_type", "qwen3"),
            (None, "encoder_config", {}),
            (None, "text_config", []),
            ("encoder_config", "encoder_layers", 50.0),
            ("encoder_config", "num_timestamp_prediction_blocks", False),
            ("text_config", "layer_types", ["full_attention"] * 27),
            ("text_config", "num_hidden_layers", 10000000),
        ]:
            obj = json.loads(EXAMPLE)
            (obj[part] if part else obj)[k] = val
            with self.assertRaises(ValueError):
                audio.compile_audio(json.dumps(obj).encode())

    def test_local_reads(self):
        # Exercise actual descriptor seeking against a miniature stand-in.
        prefix = b"TEST"
        pos = 19
        size = pos + len(EXAMPLE) + 100

        def h(b):
            return hashlib.sha256(b).hexdigest()

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "dummy"
            with (
                patch.object(audio, "EXPORTS", {size: (4, h(prefix), pos)}),
                patch.object(audio, "CONFIG_SIZE", len(EXAMPLE)),
                patch.object(audio, "CONFIG_DIGEST", h(EXAMPLE)),
            ):
                path.write_bytes(prefix.ljust(pos, b"!") + EXAMPLE + b"x" * 100)
                self.assertEqual(audio.compile_gguf(path), GOOD)
                # Neither payload nor filename is a credential for model verification.
                path.write_bytes(path.read_bytes()[:-1] + b"!")
                self.assertEqual(audio.compile_gguf(path), GOOD)
                original = path.read_bytes()
                for offset in (0, pos, pos + len(EXAMPLE) - 1):
                    buf = bytearray(original)
                    buf[offset] ^= 1
                    path.write_bytes(buf)
                    with self.assertRaises(ValueError):
                        audio.compile_gguf(path)
            with self.assertRaises(ValueError):
                audio.compile_gguf(path)
            with self.assertRaises(ValueError):
                audio.compile_gguf(path.parent)
        for n in audio.EXPORTS:
            with self.assertRaises(ValueError):
                audio._read_schedule(io.BytesIO(b"GGUF"), n)

    def test_cli_and_counts(self):
        fixture = json.loads((ROOT / "docs/sizes.json").read_bytes())["audio_schedules"][
            "fun_asr_nano_2512"
        ]
        self.assertEqual(
            sorted(fixture["metadata_bytes"].values()),
            sorted(v[0] + audio.CONFIG_SIZE for v in audio.EXPORTS.values()),
        )
        self.assertEqual(fixture["program_hex"], GOOD.hex())
        self.assertEqual(fixture["program_bytes"], len(GOOD))
        self.assertEqual(fixture["stages"], list(audio.expand_audio(GOOD)))
        cmd = [sys.executable, "-B", "-m", "tinybridge", "a"]
        p = subprocess.run(cmd, input=EXAMPLE, capture_output=True, check=True)
        self.assertEqual(p.stdout, GOOD)
        self.assertEqual(p.stderr, b"")
        for args, src in [([], b"{}"), (["--gguf", "examples/fun-asr.json"], EXAMPLE)]:
            p = subprocess.run(cmd + args, input=src, capture_output=True, check=False)
            self.assertTrue(p.returncode)
            self.assertFalse(p.stdout)
            self.assertIn(b"tb:", p.stderr)


if __name__ == "__main__":
    unittest.main()
