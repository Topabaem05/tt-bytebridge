"""Small, explicit tensor programs for CPU and Tenstorrent."""

from pathlib import Path

from .cuda import compile_cuda
from .program import Program, cpu, pack, require, unpack


def compile_onnx(source):
    from .onnx_frontend import lower

    return lower(source)


def run(program, x, y=None, *, backend="cpu", device_id=0):
    """The default is CPU. A requested device never falls back to CPU."""
    if isinstance(program, (str, Path)):
        require(str(program).endswith(".onnx"), "A path must name a local .onnx graph")
        program = compile_onnx(program)
    if backend == "cpu":
        return cpu(program, x, y)
    require(backend in ("sim", "hardware"), "Invalid backend")
    from .device import Device

    with Device(backend, device_id) as dev:
        return dev.run(program, x, y)


__all__ = ["Program", "compile_cuda", "compile_onnx", "pack", "run", "unpack"]
