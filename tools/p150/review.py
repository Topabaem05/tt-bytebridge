"""Recompute coverage, mode and numerical gates without opening a device."""

import math
import re

from .kit import check


def good_hash(h):
    return isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h)


def numbers(row, rel, pcc):
    check(row["passed"] is True and row["repeat_equal"] is True, "Non-repeatable test")
    check(0 <= row[rel] <= 0.01 and 0.999 <= row[pcc] <= 1.000001, "Numerical limit")
    check(
        0 <= row["max_abs"] and math.isfinite(row["max_abs"]) and good_hash(row["output_sha256"]),
        "Invalid output",
    )


def review_projections(mats, baseline, cpu):
    check(set(mats) == set(baseline) and len(mats) == 4, "Projection coverage")
    for name, m in mats.items():
        ref = baseline[name]
        check(all(m[f] == ref[f] for f in ["kn", "source_sha256", "input_sha256"]), name)
        fmt = m["formats"]
        check(set(fmt) == ({"fp32"} if cpu else {"bfloat16", "bfloat8_b"}), "Formats")
        for f, row in fmt.items():
            numbers(row, "max_rel_l2", "min_pcc")
            check(
                row["rows"] == 32 and row["failed_rows"] == [] and row["absolute_only"] == 0, name
            )
            check(
                row["reference_sha256"] == ref["formats"]["bfloat16"]["reference_sha256"],
                "FP64 reference",
            )
            if cpu:
                check(
                    row["opcode"] == "@" and row["invocations"] == (2 if name == "dr-head" else 1),
                    "CPU plan",
                )
            else:
                known = ref["formats"][f]
                check(
                    row["calls"] == [{"matmuls": 2, "downloads": 1}] * 2,
                    "Unexpected device transfers",
                )
                check(
                    row["tile_payload_bytes"] == known["tile_payload_bytes"]
                    and row["decoded_fp32_sha256"] == known["decoded_fp32_sha256"],
                    "Packing changed",
                )


def review_components(parts, baseline, probs):
    check(set(parts) == set(baseline) and len(parts) == 7, "Component coverage")
    for name, component in parts.items():
        ref = baseline[name]
        controls = component["checks"]
        rows = component["metrics"]
        check(
            controls.keys() == ref["checks"].keys() and all(v is True for v in controls.values()),
            name,
        )
        check(
            rows.keys() == ref["metrics"].keys() and component["calls"] == ref["calls"],
            "Execution coverage",
        )
        for k, row in rows.items():
            target = ref["metrics"][k]
            numbers(row, "rel_l2", "pcc")
            check(
                row["shape"] == target["shape"]
                and row["reference_sha256"] == target["reference_sha256"],
                "Reference changed " + name + " " + k,
            )
    check(len(probs) == 16, "Missing probability checks")
    for tag, start in [("triolet", 255), ("dr", 31)]:
        data = [p for p in probs if p["model"] == tag]
        check(
            [p["position"] for p in data] == list(range(start, start + 4)) * 2
            and data[:4] == data[4:],
            "Repeated positions",
        )
        for item in data:
            for key in ("before", "after"):
                d = item[key]
                check(
                    math.isfinite(d["total"]) and math.isfinite(d["total_fp32"]), "Nonfinite mass"
                )
                ok = d["masked_nonzero"] == 0 and abs(1 - d["total_fp32"]) < 0.001
                check(d["passed"] is ok, "Inconsistent mask flag")
                if key == "after":
                    check(ok and abs(1 - d["total"]) < 0.001, "Mask or normalization failed")


def review(report, trial, mode, sha):
    check(mode in ("cpu", "sim", "hardware") and report["backend"] == mode, "Wrong backend")
    check(report["archive_sha256"] == sha and good_hash(sha), "Wrong archive")
    check(report["checkpoint_forward"] is False, "Invalid scope")
    review_projections(report["matrices"], trial["projections"]["matrices"], mode == "cpu")
    if mode == "cpu":
        check(
            not report["components"]
            and not report["probabilities"]
            and not {"arch", "physical_nodes", "simulator_sha256", "ttnn"}.intersection(report),
            "CPU scope",
        )
        return
    check(
        report["arch"] == "Arch.BLACKHOLE"
        and report["ttnn"]
        and report["throw_exception_on_fallback"] is True,
        "Device identity or fallback",
    )
    index = report["device_id"]
    check(type(index) is int and 0 <= index < 256, "Invalid device")
    if mode == "sim":
        check(
            good_hash(report["simulator_sha256"]) and "physical_nodes" not in report,
            "Simulation identity",
        )
    else:
        nodes = report["physical_nodes"]
        total = report["logical_devices"]
        check(
            "simulator_sha256" not in report
            and report["simulator_mapped"] is False
            and 0 <= index < total
            and (index in nodes or (index == 0 and len(nodes) == total == 1)),
            "Hardware identity",
        )
    review_components(report["components"], trial["components"], report["probabilities"])
