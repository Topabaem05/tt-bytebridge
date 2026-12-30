"""The tiny instruction stream and a separate, bounded parameter file."""

import struct
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

MAX_BYTES = 8 * 1024**2
MAX_OPS = 32
MAX_WIDTH = 4096
MAX_ROWS = 128
MAGIC = b"TBW1"
HEADER = struct.Struct("<4sII")
SHAPE = struct.Struct("<II")


def require(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True)
class Program:
    code: bytes
    shape: tuple[int, ...]
    layers: list[tuple[np.ndarray, np.ndarray]]


def valid_shape(shape):
    require(isinstance(shape, tuple) and 1 <= len(shape) <= 2, "Expected vector or matrix")
    require(all(type(i) is int and i > 0 for i in shape), "Expected fixed positive dimensions")
    require(len(shape) == 1 or shape[0] <= MAX_ROWS, "Too many rows")
    require(shape[-1] <= MAX_WIDTH, "Input is too wide")


def check_input(value, shape):
    require(
        isinstance(value, np.ndarray) and value.dtype == np.dtype("<f4"), "Expected float32 array"
    )
    require(value.shape == shape, f"Expected shape {shape}, got {value.shape}")
    require(np.isfinite(value).all(), "Nonfinite value")


def check_program(p):
    require(isinstance(p, Program), "Expected a compiled program")
    require(
        isinstance(p.code, bytes) and 1 <= len(p.code) == len(p.layers) <= MAX_OPS, "Layer count"
    )
    require(all(c in b"AERS" for c in p.code), "Unknown affine instruction")
    valid_shape(p.shape)
    width = p.shape[-1]
    size = HEADER.size + 32
    for w, b in p.layers:
        require(
            isinstance(w, np.ndarray) and w.ndim == 2 and 1 <= w.shape[1] <= MAX_WIDTH,
            "Weight width",
        )
        out = w.shape[1]
        size += SHAPE.size + 4 * (width + 1) * out
        require(size <= MAX_BYTES, "Parameters exceed limit")
        check_input(w, (width, out))
        check_input(b, (out,))
        width = out
    return width


def pack(p):
    check_program(p)
    rows = p.shape[0] if len(p.shape) == 2 else 0
    buf = bytearray(HEADER.pack(MAGIC, rows, p.shape[-1]))
    for w, b in p.layers:
        buf.extend(SHAPE.pack(*w.shape))
        buf.extend(w.tobytes(order="C"))
        buf.extend(b.tobytes(order="C"))
    return bytes(buf) + sha256(p.code + buf).digest()


def unpack(code, data):
    require(isinstance(code, bytes) and 1 <= len(code) <= MAX_OPS, "Invalid program length")
    require(
        isinstance(data, bytes) and HEADER.size + 32 <= len(data) <= MAX_BYTES, "Parameter size"
    )
    raw = data[:-32]
    require(sha256(code + raw).digest() == data[-32:], "Program or parameter digest mismatch")
    magic, rows, width = HEADER.unpack_from(raw)
    require(magic == MAGIC, "Unknown parameter format")
    shape = (rows, width) if rows else (width,)
    valid_shape(shape)
    layers = []
    pos = HEADER.size
    for _ in code:
        require(pos + SHAPE.size <= len(raw), "Missing dimensions")
        n, m = SHAPE.unpack_from(raw, pos)
        pos += SHAPE.size
        require(n == width and 1 <= m <= MAX_WIDTH, "Incompatible affine dimensions")
        end = pos + 4 * (n + 1) * m
        require(end <= len(raw), "Truncated parameters")
        w = np.frombuffer(raw, dtype="<f4", offset=pos, count=n * m).reshape(n, m)
        b = np.frombuffer(raw, dtype="<f4", offset=pos + 4 * n * m, count=m)
        layers.append((w, b))
        width, pos = m, end
    require(pos == len(raw), "Trailing parameters")
    p = Program(code, shape, layers)
    check_program(p)
    return p


def check_binary(code, x, y):
    require(isinstance(code, bytes) and code in (b"+", b"-", b"*", b"@"), "Unknown binary program")
    require(isinstance(x, np.ndarray) and isinstance(y, np.ndarray), "Two input arrays required")
    valid_shape(x.shape)
    check_input(x, x.shape)
    if code == b"@":
        require(
            x.ndim == y.ndim == 2 and y.nbytes <= MAX_BYTES and 1 <= y.shape[1] <= MAX_WIDTH,
            "Bounded rank-two matrix required",
        )
        check_input(y, (x.shape[1], y.shape[1]))
    else:
        check_input(y, x.shape)


def activate(op, z):
    if op == ord("E"):
        return np.maximum(z, 0) + np.expm1(np.minimum(z, 0))
    if op == ord("R"):
        return np.maximum(z, 0)
    if op == ord("S"):
        return np.exp(-np.logaddexp(0, -z))
    return z


def cpu(p, x, y=None):
    if isinstance(p, Program):
        check_program(p)
        check_input(x, p.shape)
        require(y is None, "Affine graphs require one input")
        for op, (w, b) in zip(p.code, p.layers):
            x = activate(op, x @ w + b)
        out = x
    else:
        check_binary(p, x, y)
        out = {b"+": np.add, b"-": np.subtract, b"*": np.multiply, b"@": np.matmul}[p](x, y)
    require(np.isfinite(out).all(), "Nonfinite result")
    return out
