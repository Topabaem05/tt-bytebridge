"""Compare four greedy steps of each supplied local model against pinned CPU tokens."""

import argparse
import json
from pathlib import Path

from tinybridge.smoke import exercise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", required=True, choices=["cpu", "sim", "hardware"])
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("models", nargs="+", type=Path)
    args = parser.parse_args()
    reports = []
    with args.report.open("x") as f:
        for model in args.models:
            item = exercise(args.backend, args.device, model)
            reports.append(item)
            print(item["model"], item["program"], item["passed"], item["generated_ids"], flush=True)
        json.dump(reports, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    raise SystemExit(0 if all(r["passed"] for r in reports) else 1)


if __name__ == "__main__":
    main()
