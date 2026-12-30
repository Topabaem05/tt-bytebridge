"""Offline reproduction for 29 pinned rows. No complete checkpoint or host provisioning."""

import argparse
import json
import os
import sys
from pathlib import Path
from zipfile import ZipFile

from .kit import check, verify_zip
from .review import review


def tensors(archive, spec):
    import torch

    check(sys.byteorder == "little", "Little-endian host required")
    values = {}
    with ZipFile(archive) as z:
        for tag, info in spec["rows"].items():
            dtype = {"BF16": torch.bfloat16, "F32": torch.float32}[info["dtype"]]
            raw = bytearray(z.read("data/" + tag + ".bin"))
            x = torch.frombuffer(raw, dtype=dtype).reshape(info["shape"]).double()
            check(torch.isfinite(x).all(), tag)
            values[tag] = x
    return values


def cases(w):
    import torch

    from .components import rms, seeded

    def packed(prefix, names):
        return torch.cat([w[prefix + s] for s in names]).T.contiguous()

    yield "triolet-conv", rms(w["t_emb"], w["t_norm"], 1e-5), packed("t_", "bcx")
    yield "triolet-head", seeded("ts_", 32, 2048), packed("ts_", "qkv")
    yield "dr-delta", rms(w["d_emb"], w["d_norm"] + 1, 1e-6), packed("d_", "qkv")
    yield "dr-head", seeded("df_", 32, 2560), packed("df_", "qkv")


def cpu_matrix(x, w):
    """Each column block is one ordinary ByteBridge @ operation within the 8 MiB limit."""
    import numpy as np

    from tinybridge.program import MAX_BYTES, cpu

    width = MAX_BYTES // (4 * w.shape[0])
    parts = [
        cpu(b"@", x.float().numpy(), part.contiguous().float().numpy())
        for part in w.split(width, dim=1)
    ]
    return np.concatenate(parts, axis=1), len(parts)


def project(dev, x, w):
    import torch

    from .gate import compare, fingerprint

    expected = x @ w
    row = dict(
        kn=list(w.shape), input_sha256=fingerprint(x), source_sha256=fingerprint(w), formats={}
    )
    if dev is None:
        first, n = cpu_matrix(x, w)
        second, _ = cpu_matrix(x, w)
        r = compare(expected.numpy(), first)
        r.update(repeat_equal=bool((first == second).all()), opcode="@", invocations=n)
        row["formats"]["fp32"] = r
        return row
    t = dev.tt
    value = dev.put(x.float())
    for fmt, bytes_per_tile in [("bfloat16", 2048), ("bfloat8_b", 1088)]:
        host = t.from_torch(w.float().contiguous(), dtype=getattr(t, fmt), layout=t.TILE_LAYOUT)
        decoded = fingerprint(t.to_torch(host).float().numpy())
        weight = t.to_device(host, dev.handle)
        check("DEVICE" in str(weight.storage_type()).upper(), "Expected a device tensor")
        outputs = []
        counts = []
        for _ in range(2):
            before = dev.counts.copy()
            outputs.append(torch.from_numpy(dev.take(dev.product(value, [weight]))).double())
            counts.append(dict(dev.counts - before))
        r = compare(expected.numpy(), outputs[0].numpy())
        r.update(
            repeat_equal=torch.equal(*outputs),
            decoded_fp32_sha256=decoded,
            tile_payload_bytes=w.numel() // 1024 * bytes_per_tile,
            calls=counts,
        )
        row["formats"][fmt] = r
    return row


def component(dev, fn, w):
    import torch

    from .probe_common import metric

    dev.counts.clear()
    ref, out, controls = fn(dev, w)
    counts = dict(dev.counts)
    dev.counts.clear()
    _, again, flags = fn(dev, w)
    check(ref.keys() == out.keys() == again.keys(), "Mismatched outputs")
    controls["counts_repeat_equal"] = counts == dict(dev.counts)
    controls["extra_checks_repeat_passed"] = all(flags.values())
    results = {}
    for tag, expected in ref.items():
        item = metric(expected, out[tag])
        item["repeat_equal"] = bool(torch.equal(out[tag], again[tag]))
        results[tag] = item
    return dict(checks=controls, metrics=results, calls=counts)


def run_device(dev, w, report):
    from tinybridge.device import runtime_version

    from . import dr_device, head_device, stream_renorm, triolet_device

    check(dev.arch == "Arch.BLACKHOLE", "Expected Blackhole")
    grid = dev.handle.compute_with_storage_grid_size()
    report.update(
        arch=dev.arch,
        ttnn=runtime_version(),
        device_id=dev.index,
        grid=[grid.x, grid.y],
        throw_exception_on_fallback=bool(dev.tt.CONFIG.throw_exception_on_fallback),
    )
    if dev.mode == "hardware":
        report.update(
            physical_nodes=dev.nodes, logical_devices=dev.logical_devices, simulator_mapped=False
        )
    else:
        from hashlib import sha256

        with Path(os.environ["TT_METAL_SIMULATOR"]).open("rb") as stream:
            h = sha256()
            for block in iter(lambda: stream.read(1024**2), b""):
                h.update(block)
            report["simulator_sha256"] = h.hexdigest()
    for name, x, matrix in cases(w):
        report["matrices"][name] = project(dev, x, matrix)
        print("Projections", name, flush=True)
    stream_renorm.TRACES.clear()
    for name, fn in [
        ("triolet-conv", triolet_device.convolution),
        ("triolet-window", triolet_device.window),
        ("dr-delta", dr_device.run),
        ("triolet-head", lambda d, x: head_device.attention(d, x, False)),
        ("dr-head", lambda d, x: head_device.attention(d, x, True)),
        ("dr-stream", lambda d, x: stream_renorm.run(d, x, True)),
        ("triolet-stream", lambda d, x: stream_renorm.run(d, x, False)),
    ]:
        print("Checking", name, flush=True)
        report["components"][name] = component(dev, fn, w)
    report["probabilities"] = list(stream_renorm.TRACES)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    sub.add_parser("info")
    for name in ["cpu", "hardware", "sim"]:
        q = sub.add_parser(name)
        q.add_argument("--report", type=Path, required=True)
        if name != "cpu":
            q.add_argument("--device", type=int, default=0)
    q = sub.add_parser("verify")
    q.add_argument("path", type=Path)
    q.add_argument("--expect", choices=["cpu", "hardware", "sim"], required=True)
    opt = p.parse_args()
    archive = Path(sys.argv[0])
    spec, trial, sig = verify_zip(archive)
    if opt.mode == "info":
        print("29 fixed ranges, four projections, component checks only. SHA256", sig)
        return
    if opt.mode == "verify":
        check(opt.path.stat().st_size <= 256 * 1024, "Oversize report")
        data = json.loads(opt.path.read_bytes())
        check(data["passed"] is True, "Run did not pass")
        review(data, trial, opt.expect, sig)
        print("Verified", opt.expect, "report for this archive. No device was opened.")
        return
    check(not opt.report.exists() and not opt.report.is_symlink(), "Use a new report path")
    if opt.mode != "cpu":
        from tinybridge.device import validate_backend

        validate_backend(opt.mode, opt.device, os.environ)
    import torch

    torch.set_num_threads(1)
    w = tensors(archive, spec)
    report = dict(
        backend=opt.mode,
        archive_sha256=sig,
        checkpoint_forward=False,
        passed=False,
        matrices={},
        components={},
        probabilities=[],
        torch=str(torch.__version__),
    )
    try:
        if opt.mode == "cpu":
            for name, x, matrix in cases(w):
                report["matrices"][name] = project(None, x, matrix)
        else:
            from tinybridge.device import Device

            with Device(opt.mode, opt.device) as dev:
                run_device(dev, w, report)
        review(report, trial, opt.mode, sig)
        report["passed"] = True
    finally:
        with opt.report.open("x") as out:
            json.dump(report, out, allow_nan=False, sort_keys=True, indent=2)
            out.write("\n")
    print("PASS", opt.mode, "4 projection matrices,", len(report["components"]), "component checks")
