import pathlib
import subprocess
import sys
import unittest

import numpy as np

from tinybridge import compile_cuda, run
from tinybridge.program import Program, pack, unpack

SRC = b'extern "C" __global__ void add(const float*x,const float*y,float*z,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)z[i]=x[i]+y[i];}'


class Core(unittest.TestCase):
    def test_lower_one_instruction(self):
        self.assertEqual(137, len(SRC))
        for op, fn in [(b"+", np.add), (b"-", np.subtract), (b"*", np.multiply)]:
            src = SRC.replace(b"+y", op + b"y")
            code = compile_cuda(src)
            self.assertEqual(op, code)
            a = np.arange(17, dtype=np.float32)
            np.testing.assert_array_equal(run(code, a, a[::-1]), fn(a, a[::-1]))
        self.assertEqual(b"+", compile_cuda(SRC.replace(b"i<n", b" i < n ")))
        self.assertEqual(
            SRC, (pathlib.Path(__file__).parents[1] / "examples" / "add.cu").read_bytes()
        )

    def test_unsupported_cuda(self):
        for src in (
            SRC + b";",
            SRC[:-1],
            SRC * 2,
            SRC.replace(b"+y", b"/y"),
            SRC.replace(b"x[i]", b"x[i-1]"),
            SRC.replace(b"int i", b"inti"),
            SRC.replace(b"i<n", b"i<=n"),
            SRC.replace(b"blockIdx.x", b"blockIdx.y"),
            SRC.replace(b"add(", b"while("),
            b"x" * 4097,
            b"\xff",
            SRC.replace(b"x,", b"y,"),
        ):
            with self.assertRaises(ValueError):
                compile_cuda(src)

    def test_inputs(self):
        x = np.ones((5, 7), np.float32)
        for args in [
            (b"+", x),
            (b"+", x, x[:1]),
            (b"", x),
            (b"?", x),
            (b"++", x, x),
            (b"A", x),
            (b"-", x, x.astype("float64")),
            (b"*", x, x * np.inf),
            (b"+", x[:0], x[:0]),
        ]:
            with self.assertRaises(ValueError):
                run(*args)
        w = np.arange(21, dtype=np.float32).reshape(7, 3)
        np.testing.assert_array_equal(run(b"@", x, w), x @ w)
        with self.assertRaises(ValueError):
            run(b"@", w, x)
        with self.assertRaises(ValueError):
            run(b"+", x, x, backend="gpu")

    def test_format_round_trip(self):
        p = Program(b"ER", (3,), [(np.eye(3, dtype="f"), np.ones(3, "f"))] * 2)
        data = pack(p)
        clone = unpack(p.code, data)
        np.testing.assert_array_equal(run(clone, np.zeros(3, "f")), np.full(3, 2))
        self.assertEqual(data, pack(clone))
        for bad in (b"", data[:-1], data + b" ", data[1:], data[:-1] + bytes([data[-1] ^ 1])):
            with self.assertRaises(ValueError):
                unpack(p.code, bad)
        for code in (b"EE", b"ER?", b"ER" * 100):
            with self.assertRaises(ValueError):
                unpack(code, data)
        with self.assertRaises(ValueError):
            run(p, np.ones((1, 3), "f"))
        with self.assertRaises(ValueError):
            pack(Program(b"A", (3,), [(np.eye(2, dtype="f"), np.ones(2, "f"))]))

    def test_cli(self):
        cmd = [sys.executable, "-B", "-m", "tinybridge", "c"]
        result = subprocess.run(cmd, input=SRC, capture_output=True, check=True)
        self.assertEqual(b"+", result.stdout)
        bad = subprocess.run(cmd, input=SRC + b" ", capture_output=True, check=False)
        self.assertEqual(0, bad.returncode)
        bad = subprocess.run(cmd, input=SRC + b"[", capture_output=True, check=False)
        self.assertNotEqual(0, bad.returncode)
        self.assertEqual(b"", bad.stdout)
