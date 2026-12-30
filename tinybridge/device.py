"""TT-NN execution with explicit simulator and physical-device modes."""

import os
from collections import Counter
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from subprocess import SubprocessError, check_output

import numpy as np

from .program import Program, check_binary, check_input, check_program, require


def tile(n):
    return (n + 31) // 32 * 32


def runtime_version():
    """The managed IDE builds TT-NN from a tt-metal checkout without wheel metadata."""
    try:
        return version("ttnn")
    except PackageNotFoundError:
        import ttnn

        source = Path(ttnn.__file__).resolve()
        for root in source.parents:
            if (root / ".git").exists() and (root / "tt_metal").is_dir():
                try:
                    rev = check_output(
                        ["git", "-C", str(root), "describe", "--tags", "--always"],
                        timeout=4,
                        text=True,
                    ).strip()
                    if rev:
                        return "source:" + rev
                except (OSError, SubprocessError):
                    pass
                break
        return "source:" + str(getattr(ttnn, "__version__", "unknown"))


def accessible_nodes():
    return sorted(
        int(p.name)
        for p in Path("/dev/tenstorrent").glob("[0-9]*")
        if p.name.isdigit() and p.is_char_device() and os.access(p, os.R_OK | os.W_OK)
    )


def has_hardware(index):
    nodes = accessible_nodes()
    if index not in nodes and not (index == 0 and len(nodes) == 1):
        return False
    for vendor in Path("/sys/bus/pci/devices").glob("*/vendor"):
        try:
            if vendor.read_text().strip().lower() == "0x1e52":
                return True
        except OSError:
            continue
    return False


def validate_backend(mode, index, env):
    require(type(index) is int and 0 <= index < 256, "Invalid device ID")
    require(mode in ("sim", "hardware"), "Explicit sim or hardware mode required")
    simulator = env.get("TT_METAL_SIMULATOR")
    if mode == "sim":
        require(
            simulator and Path(simulator).name == "libttsim_bh.so" and Path(simulator).is_file(),
            "Set TT_METAL_SIMULATOR to a local libttsim_bh.so",
        )
        require(
            env.get("TT_METAL_SLOW_DISPATCH_MODE") == "1", "The simulator requires slow dispatch"
        )
    else:
        require("TT_METAL_SIMULATOR" not in env, "Unset TT_METAL_SIMULATOR for physical execution")
        require(
            has_hardware(index),
            "Expected an accessible TT character device and a visible PCI vendor",
        )
    return mode


class Device:
    def __init__(self, mode, device_id=0):
        self.mode, self.index = mode, device_id
        self.handle = None
        self.counts = Counter()

    def __enter__(self):
        require(self.handle is None, "Device already open")
        validate_backend(self.mode, self.index, os.environ)
        import torch
        import ttnn

        self.torch, self.tt = torch, ttnn
        self.old_fallback = ttnn.CONFIG.throw_exception_on_fallback
        ttnn.CONFIG.throw_exception_on_fallback = True
        try:
            require(
                ttnn.CONFIG.throw_exception_on_fallback, "Automatic fallback is disabled by design"
            )
            if self.mode == "hardware":
                self.nodes = accessible_nodes()
                self.logical_devices = ttnn.get_num_devices()
                require(self.index < self.logical_devices, "Missing logical device")
                if self.index not in self.nodes:
                    require(
                        self.index == 0 and len(self.nodes) == self.logical_devices == 1,
                        "Ambiguous assignment of a physical node",
                    )
            self.handle = ttnn.open_device(device_id=self.index)
            if self.mode == "hardware":
                require(
                    "libttsim" not in Path("/proc/self/maps").read_text().lower(),
                    "Simulator mapped into the hardware process",
                )
            self.arch = str(self.handle.arch())
            if self.mode == "sim":
                require("BLACKHOLE" in self.arch.upper(), "Expected the Blackhole simulator")
            self.compute = ttnn.init_device_compute_kernel_config(
                self.handle.arch(),
                math_fidelity=ttnn.MathFidelity.HiFi4,
                math_approx_mode=False,
                fp32_dest_acc_en=True,
                packer_l1_acc=True,
            )
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *_):
        try:
            if self.handle is not None:
                self.tt.close_device(self.handle)
        finally:
            self.handle = None
            self.tt.CONFIG.throw_exception_on_fallback = self.old_fallback

    def put(self, x, *, bf16=False):
        tt = self.tt
        require(
            self.handle is not None and tt.CONFIG.throw_exception_on_fallback, "Inactive device"
        )
        if isinstance(x, np.ndarray):
            x = self.torch.tensor(x, dtype=self.torch.float32)
        self.counts["uploads"] += 1
        return tt.from_torch(
            x.contiguous(),
            device=self.handle,
            layout=tt.TILE_LAYOUT,
            dtype=tt.bfloat16 if bf16 else tt.float32,
        )

    def take(self, x):
        require("DEVICE" in str(x.storage_type()).upper(), "Unexpected host output")
        self.counts["downloads"] += 1
        return self.tt.to_torch(x).float().numpy().copy()

    def split(self, x):
        tt = self.tt
        hi = tt.typecast(x, tt.bfloat16)
        lo = tt.sub(x, tt.typecast(hi, tt.float32))
        return hi, tt.typecast(lo, tt.bfloat16)

    def weights(self, w):
        """Pack immutable weights once. BF16 sources have no second term."""
        if isinstance(w, np.ndarray):
            w = self.torch.tensor(w, dtype=self.torch.float32)
        hi = w.bfloat16()
        terms = [self.put(hi, bf16=True)]
        if not self.torch.equal(w.float(), hi.float()):
            terms.append(self.put((w.float() - hi.float()).bfloat16(), bf16=True))
        return terms

    def product(self, x, weights, *, exact_terms=False):
        """Use three BF16 products for FP32 sources, optionally include the low-low term."""
        tt = self.tt
        terms = []
        for i, a in enumerate(self.split(x)):
            for j, b in enumerate(weights):
                if i == j == 1 and not exact_terms:
                    continue
                terms.append(tt.matmul(a, b, dtype=tt.float32, compute_kernel_config=self.compute))
                self.counts["matmuls"] += 1
        result = terms.pop()
        for t in reversed(terms):
            result = tt.add(t, result)
        return result

    def prepare(self, p, *, exact_terms=False):
        return Prepared(self, p, exact_terms)

    def run(self, p, x, y=None):
        if isinstance(p, Program):
            require(y is None, "Affine graphs require one input")
            return self.prepare(p)(x)
        check_binary(p, x, y)
        tt = self.tt
        if p == b"@":
            m, k = x.shape
            n = y.shape[1]
            a = self.put(np.pad(x, ((0, tile(m) - m), (0, tile(k) - k))))
            b = self.weights(np.pad(y, ((0, tile(k) - k), (0, tile(n) - n))))
            out = self.take(self.product(a, b))[:m, :n].copy()
        else:
            a, b = (self.put(v.reshape(-1, v.shape[-1])) for v in (x, y))
            op = {b"+": tt.add, b"-": tt.sub, b"*": tt.mul}[p]
            out = self.take(op(a, b)).reshape(x.shape)
        require(np.isfinite(out).all(), "Nonfinite device output")
        return out


class Prepared:
    """Resident parameter tensors. Only inputs and final outputs cross per inference."""

    def __init__(self, dev, program, exact_terms):
        self.width = check_program(program)
        self.dev, self.program, self.exact_terms = dev, program, exact_terms
        self.layers = []
        for op, (w, b) in zip(program.code, program.layers):
            n, m = w.shape
            matrix = np.pad(w, ((0, tile(n) - n), (0, tile(m) - m)))
            bias = np.pad(b, (0, tile(m) - m))[None]
            self.layers.append((op, dev.weights(matrix), dev.put(bias)))

    def __call__(self, x):
        check_input(x, self.program.shape)
        return self.batch(x.reshape(-1, x.shape[-1])).reshape(x.shape[:-1] + (self.width,))

    def batch(self, x):
        """Pack independent input vectors along the tile's height."""
        require(
            isinstance(x, np.ndarray) and x.ndim == 2 and 1 <= x.shape[0] <= 128,
            "Expected one to 128 independent rows",
        )
        rows, n = x.shape
        check_input(x, (rows, self.program.shape[-1]))
        dev, tt = self.dev, self.dev.tt
        v = dev.put(np.pad(x, ((0, tile(rows) - rows), (0, tile(n) - n))))
        for op, w, b in self.layers:
            v = tt.add(dev.product(v, w, exact_terms=self.exact_terms), b)
            if op == ord("E"):
                v = tt.elu(v, alpha=1.0)
            elif op == ord("R"):
                v = tt.relu(v)
            elif op == ord("S"):
                v = tt.sigmoid(v)
            dev.counts["affine_layers"] += 1
        result = dev.take(v)[:rows, : self.width].copy()
        require(np.isfinite(result).all(), "Nonfinite device result")
        return result
