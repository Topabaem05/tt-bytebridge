"""Write a synthetic three-layer ONNX example to a fresh file."""

import sys
from pathlib import Path

import numpy as np
from onnx import TensorProto, checker, helper, numpy_helper

rng = np.random.default_rng(67)
ops, params = [], []
last = "x"
for i, (n, m) in enumerate([(3, 32), (32, 16), (16, 2)]):
    w, b = f"w{i}", f"b{i}"
    params.extend(
        [
            numpy_helper.from_array(rng.normal(0, 0.2, (n, m)).astype("f"), w),
            numpy_helper.from_array(rng.normal(0, 0.01, m).astype("f"), b),
        ]
    )
    output = "y" if i == 2 else f"z{i}"
    ops.append(helper.make_node("MatMul", [last, w], [f"m{i}"]))
    ops.append(helper.make_node("Add", [f"m{i}", b], [output]))
    if i < 2:
        last = f"a{i}"
        ops.append(helper.make_node("Elu", [output], [last]))
graph = helper.make_graph(
    ops,
    "small",
    [helper.make_tensor_value_info("x", TensorProto.FLOAT, [3])],
    [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])],
    params,
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
checker.check_model(model)
with Path(sys.argv[1]).open("xb") as f:
    f.write(model.SerializeToString())
