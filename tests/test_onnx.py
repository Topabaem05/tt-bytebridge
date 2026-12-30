import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from tinybridge import compile_onnx, pack, run, unpack


def graph(rank=1, act="Elu", gemm=False):
    shape = [3] if rank == 1 else [2, 3]
    weight = np.arange(12, dtype=np.float32).reshape(3, 4) / 5
    bias = np.array([-1, 2, -3, 4], np.float32)
    params = [
        numpy_helper.from_array(weight.T.copy() if gemm else weight, "w"),
        numpy_helper.from_array(bias, "b"),
    ]
    dense = (
        [helper.make_node("Gemm", ["x", "w", "b"], ["z"], transB=1)]
        if gemm
        else [
            helper.make_node("MatMul", ["x", "w"], ["h"]),
            helper.make_node("Add", ["b", "h"], ["z"]),
        ]
    )
    dense += [helper.make_node(act, ["z"], ["y"])]
    model = helper.make_model(
        helper.make_graph(
            dense,
            "tiny",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, shape[:-1] + [4])],
            params,
        ),
        opset_imports=[helper.make_opsetid("", 13)],
        ir_version=8,
    )
    return model


class Frontend(unittest.TestCase):
    def test_parity(self):
        for rank, act, gemm, code in [
            (1, "Elu", False, b"E"),
            (2, "Relu", True, b"R"),
            (2, "Sigmoid", False, b"S"),
        ]:
            buf = graph(rank, act, gemm).SerializeToString()
            p = compile_onnx(buf)
            self.assertEqual(code, p.code)
            x = np.arange(3 * rank, dtype=np.float32).reshape(p.shape) - 1.5
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            ref = ort.InferenceSession(buf, opts, providers=["CPUExecutionProvider"]).run(
                None, {"x": x}
            )[0]
            np.testing.assert_allclose(ref, run(unpack(code, pack(p)), x), rtol=2e-6, atol=1e-6)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "p.tbw"
            opts = [sys.executable, "-B", "-m", "tinybridge", "o", "--params", str(path)]
            raw = graph().SerializeToString()
            res = subprocess.run(opts, input=raw, capture_output=True, check=True)
            self.assertEqual(b"E", res.stdout)
            self.assertEqual(pack(compile_onnx(raw)), path.read_bytes())
            self.assertNotEqual(
                0, subprocess.run(opts, input=raw, capture_output=True, check=False).returncode
            )
            self.assertEqual(pack(compile_onnx(raw)), path.read_bytes())

    def test_rejections(self):
        cases = [graph(act="Tanh")]
        for i in range(9):
            m = graph()
            g = m.graph
            if i == 0:
                g.initializer[0].data_location = TensorProto.EXTERNAL
                g.initializer[0].external_data.add(key="location", value="DO_NOT_READ")
            if i == 1:
                g.node[-1].domain = "custom"
            if i == 2:
                g.node[-1].attribute.append(helper.make_attribute("alpha", 0.1))
            if i == 3:
                g.node[-1].input[0] = "h"
            if i == 4:
                g.input[0].type.tensor_type.shape.dim[0].dim_param = "free"
            if i == 5:
                g.initializer[0].raw_data = np.full(12, np.nan, "f").tobytes()
            if i == 6:
                g.output[0].type.tensor_type.shape.dim[0].dim_value = 2
            if i == 7:
                g.initializer[0].dims[0] = 2**49
            if i == 8:
                g.initializer[0].name = g.initializer[1].name
            cases.append(m)
        for m in cases:
            with self.assertRaises(ValueError):
                compile_onnx(m.SerializeToString())
        for data in [b"", b"q" * 10, b"a" * (8 * 1024**2 + 1)]:
            with self.assertRaises(ValueError):
                compile_onnx(data)
