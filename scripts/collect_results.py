"""Aggregate per-run metrics.json files into a paper-ready summary table.

Walks ``<root>/<config>_seed<seed>/eval_test/metrics.json`` (and baseline dirs
like ``<root>/baseline_svm/eval_test/metrics.json``), groups runs by their
config name with the ``_seed<n>`` suffix stripped, and reports mean +/- std
across seeds for the headline metrics. Single-seed runs report the value with
std 0. The output CSV maps directly onto Tables III-IV of the paper.

Usage:
    python scripts/collect_results.py --root outputs --out outputs/summary.csv
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

SEED_SUFFIX = re.compile(r"_seed\d+$")
METRICS = ["macro_f1", "weighted_f1", "top1_accuracy", "top3_accuracy", "mcc"]
TAXO = ["coarse_macro_f1", "coarse_top1_accuracy", "in_group_error_rate"]


def config_name(run_dir_name: str) -> str:
    return SEED_SUFFIX.sub("", run_dir_name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("outputs"))
    ap.add_argument("--out",  type=Path, default=Path("outputs/summary.csv"))
    ap.add_argument("--split", default="test")
    args = ap.parse_args()

    grouped: dict[str, list[dict]] = defaultdict(list)
    for mfile in sorted(args.root.glob(f"*/eval_{args.split}/metrics.json")):
        run_dir = mfile.parent.parent.name
        with open(mfile) as f:
            grouped[config_name(run_dir)].append(json.load(f))

    if not grouped:
        print(f"[!] No metrics.json found under {args.root}/*/eval_{args.split}/")
        return

    cols = ["config", "n_seeds"] + METRICS + TAXO
    lines = [",".join(cols)]
    print(f"{'config':32s} {'seeds':>5s}  " +
          "  ".join(f"{m:>12s}" for m in METRICS))
    for cfg in sorted(grouped):
        runs = grouped[cfg]
        row = [cfg, str(len(runs))]
        pretty = []
        for m in METRICS + TAXO:
            vals = [r["taxonomy"][m] if m in TAXO else r[m]
                    for r in runs if (m in TAXO and "taxonomy" in r) or m in r]
            if vals:
                mean, std = float(np.mean(vals)), float(np.std(vals))
                row.append(f"{mean:.4f}+/-{std:.4f}")
                if m in METRICS:
                    pretty.append(f"{100*mean:6.2f}+/-{100*std:4.2f}")
            else:
                row.append("")
                if m in METRICS:
                    pretty.append(f"{'n/a':>12s}")
        lines.append(",".join(row))
        print(f"{cfg:32s} {len(runs):>5d}  " + "  ".join(pretty))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    print(f"\n[+] Summary written to {args.out}")


if __name__ == "__main__":
    main()
