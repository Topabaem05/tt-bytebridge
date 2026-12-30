import json
import subprocess
import sys
import unittest

import numpy as np

from tinybridge.smoke import compare, exercise, probes


def cli(args, data=b""):
    return subprocess.run(
        [sys.executable, "-B", "-m", "tinybridge"] + args,
        capture_output=True,
        check=False,
        input=data,
    )


class Commands(unittest.TestCase):
    def test_interpreter(self):
        proc = cli(["r", "--x", "[1,2]", "--y", "[4,3]"], b"+")
        self.assertEqual(0, proc.returncode, proc.stderr)
        self.assertEqual([5.0, 5.0], json.loads(proc.stdout)["result"])
        self.assertNotEqual(0, cli(["r", "--x", "[0]", "--y", "[0]"], b"?").returncode)
        self.assertNotEqual(0, cli(["h"], b"{}").returncode)

    def test_smoke(self):
        self.assertGreaterEqual(len(list(probes())), 8)
        self.assertTrue(exercise("cpu", 0)["passed"])
        a = np.array([1, 2, 3], "f")
        self.assertTrue(compare(a, a)["passed"])
        self.assertFalse(compare(a, a + 1)["passed"])
        self.assertFalse(compare(a, a[::-1])["passed"])
        with self.assertRaises(ValueError):
            compare(a, a[:2])
        with self.assertRaises(ValueError):
            compare(a, a * np.nan)
        self.assertNotEqual(0, cli(["check"]).returncode)
