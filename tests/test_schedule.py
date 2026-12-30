import itertools
import json
import random
import subprocess
import sys
import unittest

from tinybridge.schedule import OPS, bind, compile_schedule, encode, expand

C, F, S, D = OPS
TRI = [C] + ([C, F, C, S] * 6)[:23]
DR = [D, D, D, F] * 8


def document(layers, nested=False):
    c = {"layer_types": layers, "num_hidden_layers": len(layers)}
    return json.dumps({"text_config": c} if nested else c).encode()


class Schedules(unittest.TestCase):
    def test_known_vectors(self):
        for layers, code in ((TRI, "180d21"), (DR, "20fc07")):
            for nested in [True, False]:
                data = document(layers, nested)
                result = compile_schedule(data)
                self.assertEqual(result.hex(), code)
                self.assertEqual(expand(result), tuple(layers))
                self.assertEqual(bind(result, data), tuple(layers))
                other = DR if layers == TRI else TRI
                with self.assertRaises(ValueError):
                    bind(result, document(other))
                for i in range(len(result) * 8):
                    corrupted = (int.from_bytes(result, "little") ^ (1 << i)).to_bytes(3, "little")
                    with self.assertRaises(ValueError):
                        bind(corrupted, data)

    def test_all_short_and_random_long(self):
        seen = set()
        for n in range(1, 8):
            for layers in itertools.product(OPS, repeat=n):
                code = encode(layers)
                self.assertNotIn(code, seen)
                seen.add(code)
                self.assertEqual(expand(code), layers)
        self.assertEqual(len(seen), 21844)
        rng = random.Random(43)
        for n in range(8, 256):
            for layers in [rng.choices(OPS, k=n), [F] * n, ([D, F, F] * n)[:n]]:
                code = encode(layers)
                self.assertEqual(expand(code), tuple(layers))
                self.assertLessEqual(len(code), 66)
                with self.assertRaises(ValueError):
                    expand(code + b"\0")
                with self.assertRaises(ValueError):
                    expand(code[:-1])

    def test_malformed(self):
        bad = [
            b"",
            b"{}",
            b"null",
            b"\xff",
            b'{"text_config": null}',
            b"[" * 9000 + b"]" * 9000,
            b'{"layer_types":["conv"],"num_hidden_layers":true}',
            b'{"layer_types":["conv"],"num_hidden_layers":2}',
            b'{"layer_types":["conv"],"num_hidden_layers":1,"num_hidden_layers":1}',
            b'{"layer_types":["conv"],"num_hidden_layers":1,"bad":NaN}',
            document(["unknown"]),
            document([{"key": 1}]),
            document([C] * 256),
            document([]),
            b" " * 65537,
        ]
        for data in bad:
            with self.assertRaises(ValueError):
                compile_schedule(data)
        for code in [b"", b"\0", b"\0\0", b"\1\x80", b"\0\1\0", b"\0" * 67, b"\1\3\0", b"\1\0\0"]:
            with self.assertRaises(ValueError):
                expand(code)

    def test_cli(self):
        for layers in [TRI, DR]:
            p = subprocess.run(
                [sys.executable, "-B", "-m", "tinybridge", "s"],
                input=document(layers),
                capture_output=True,
                check=True,
            )
            self.assertEqual(p.stdout, encode(layers))
            self.assertFalse(p.stderr)


class PublishedSchedules(unittest.TestCase):
    def test_pinned_port_vectors(self):
        from hashlib import sha256
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        compressed = json.loads((root / "docs/hybrid-port.json").read_bytes())
        sizes = json.loads((root / "docs/sizes.json").read_bytes())["hybrid_schedules"]
        self.assertEqual(set(compressed), {"triolet", "dr"})
        for name, v in compressed.items():
            cfg = json.dumps(v["schedule_input"]).encode()
            code = compile_schedule(cfg)
            self.assertEqual(
                v["implementation_sha256"],
                sha256((root / "tinybridge/schedule.py").read_bytes()).hexdigest(),
            )
            self.assertEqual(code.hex(), v["program_hex"])
            self.assertEqual(len(code), sizes[name]["program_bytes"])
            self.assertEqual(v["configuration_bytes"], sizes[name]["config_bytes"])
            self.assertEqual(code.hex(), sizes[name]["program_hex"])
            self.assertEqual(len(v["evidence_sha256"]), 6)
            self.assertTrue(all(len(h) == 64 for h in v["evidence_sha256"].values()))
