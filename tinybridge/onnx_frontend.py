"""Strict ONNX dataflow recognizer. Never resolves external parameter files."""

import math
from pathlib import Path

import numpy as np
import onnx
from google.protobuf.message import DecodeError
from onnx import TensorProto

from .program import MAX_BYTES, MAX_OPS, MAX_WIDTH, Program, check_program, require, valid_shape


def shape_of(value):
    tp = value.type.tensor_type
    require(tp.elem_type == TensorProto.FLOAT, "Only float32 input/output")
    shape = tuple(dim.dim_value for dim in tp.shape.dim)
    valid_shape(shape)
    return shape


def array(t):
    require(
        t.data_type == TensorProto.FLOAT
        and not t.external_data
        and t.data_location == TensorProto.DEFAULT
        and not t.HasField("segment"),
        "Only embedded float32 tensors",
    )
    shape = tuple(t.dims)
    require(1 <= len(shape) <= 2 and all(1 <= n <= MAX_WIDTH for n in shape), "Invalid initializer")
    n = math.prod(shape)
    require(
        4 * n <= MAX_BYTES and len(t.raw_data) == 4 * n and not t.float_data,
        "Expected raw float32 data",
    )
    return np.frombuffer(t.raw_data, dtype="<f4").reshape(shape)


def attrs(node, defaults):
    out = defaults.copy()
    present = set()
    for item in node.attribute:
        require(
            item.name in defaults and item.name not in present and not item.ref_attr_name,
            "Unknown or duplicate attribute",
        )
        present.add(item.name)
        expected = (
            onnx.AttributeProto.INT
            if isinstance(defaults[item.name], int)
            else onnx.AttributeProto.FLOAT
        )
        require(item.type == expected, "Wrong attribute type")
        out[item.name] = item.i if expected == onnx.AttributeProto.INT else item.f
    return out


def lower(source):
    if isinstance(source, (str, Path)):
        with Path(source).open("rb") as stream:
            source = stream.read(MAX_BYTES + 1)
    require(
        isinstance(source, bytes) and 0 < len(source) <= MAX_BYTES, "Expected a small ONNX file"
    )
    try:
        model = onnx.load_model_from_string(source)
    except DecodeError as exc:
        raise ValueError("Invalid ONNX protobuf") from exc
    require(
        len(model.opset_import) == 1
        and model.opset_import[0].domain == ""
        and 13 <= model.opset_import[0].version <= 23,
        "Expected one standard ONNX opset (13-23)",
    )
    graph = model.graph
    require(
        not model.functions
        and not model.training_info
        and not graph.sparse_initializer
        and len(graph.input) == len(graph.output) == 1,
        "Only one dense input and output",
    )
    shape = shape_of(graph.input[0])
    declared = shape_of(graph.output[0])
    inputs = {t.name: array(t) for t in graph.initializer}
    require(
        len(inputs) == len(graph.initializer) and len(inputs) <= 2 * MAX_OPS,
        "Unexpected initializers",
    )
    nodes = graph.node
    require(1 <= len(nodes) <= 3 * MAX_OPS, "Bad chain length")
    for n in nodes:
        require(
            n.domain == ""
            and n.op_type in ("Gemm", "MatMul", "Add", "Elu", "Relu", "Sigmoid")
            and len(n.output) == 1
            and n.output[0],
            "Unsupported node",
        )
        require(
            all(
                a.type in (onnx.AttributeProto.INT, onnx.AttributeProto.FLOAT) for a in n.attribute
            ),
            "Expected scalar attributes",
        )
    try:
        onnx.checker.check_model(model)
    except onnx.checker.ValidationError as exc:
        raise ValueError("Invalid ONNX graph") from exc

    cursor, code, layers, i = graph.input[0].name, bytearray(), [], 0
    while i < len(nodes):
        n = nodes[i]
        require(n.input and n.input[0] == cursor, "Expected a sequential graph")
        if n.op_type == "Gemm":
            a = attrs(n, {"alpha": 1.0, "beta": 1.0, "transA": 0, "transB": 0})
            require(
                len(shape) == 2
                and len(n.input) == 3
                and a["alpha"] == a["beta"] == 1.0
                and a["transA"] == 0
                and a["transB"] in (0, 1),
                "Unsupported Gemm",
            )
            transposed = a["transB"]
            weight, bias = n.input[1:]
            cursor = n.output[0]
            i += 1
        else:
            require(
                n.op_type == "MatMul"
                and len(n.input) == 2
                and not n.attribute
                and i + 1 < len(nodes),
                "Expected MatMul then Add",
            )
            add = nodes[i + 1]
            require(
                add.op_type == "Add"
                and len(add.input) == 2
                and n.output[0] in add.input
                and not add.attribute,
                "Expected bias add",
            )
            transposed = False
            weight = n.input[1]
            bias = add.input[1] if add.input[0] == n.output[0] else add.input[0]
            cursor = add.output[0]
            i += 2
        require(
            weight != bias and weight in inputs and bias in inputs,
            "Each layer needs private constants",
        )
        w, b = inputs.pop(weight), inputs.pop(bias)
        layers.append((w.T if transposed else w, b))
        op = b"A"
        if i < len(nodes) and nodes[i].op_type in ("Elu", "Relu", "Sigmoid"):
            act = nodes[i]
            require(list(act.input) == [cursor], "Activation has an unexpected input")
            if act.op_type == "Elu":
                require(attrs(act, {"alpha": 1.0})["alpha"] == 1.0, "Expected unit ELU alpha")
            else:
                require(not act.attribute, "Unexpected activation attributes")
            op = {"Relu": b"R", "Elu": b"E", "Sigmoid": b"S"}[act.op_type]
            cursor = act.output[0]
            i += 1
        code.extend(op)
    require(not inputs and cursor == graph.output[0].name, "Disconnected weights or output")
    program = Program(bytes(code), shape, layers)
    width = check_program(program)
    require(declared == shape[:-1] + (width,), "Output shape mismatch")
    return program
