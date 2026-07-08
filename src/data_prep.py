"""Build the Top-K CWE classification dataset from MegaVul.

Steps:
  1. Load raw MegaVul JSON (auto-detects common field-name variants).
  2. Keep only functions whose CWE list intersects MITRE Top-25.
       - Multi-CWE functions: take the FIRST (most-specific / primary) CWE.
  3. Drop CWE classes with < `min_samples` rows after the previous step.
  4. Sort by `commit_date` ascending and split 80/10/10 chronologically.
  5. Persist three parquet shards + `label_map.json` + `stats.json`.

Example:
    python -m src.data_prep \
        --raw_path data/raw/megavul.json \
        --out_dir  data/processed \
        --min_samples 100 \
        --top25_only
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
from loguru import logger

from src.cwe_top25 import TOP25_CWE_2023, TOP25_SET
from src.utils import save_json, setup_logger

# Match a CWE-id with or without the prefix and with arbitrary case.
# Examples that all become 'CWE-787': 'CWE-787', 'cwe-787', 'CWE787', '787'.
_CWE_RE = re.compile(r"^\s*(?:CWE[-_ ]?)?(\d+)\s*$", re.IGNORECASE)

# ----- Tolerant field-name resolution ---------------------------------------
FIELD_ALIASES: dict[str, list[str]] = {
    "cwe":   ["cwe_ids", "cwe", "CWE", "cwe_id", "cwes"],
    "code":  ["func_before", "vulnerable_function", "function", "code", "func"],
    "date":  ["commit_date", "fix_date", "date", "commit_time", "publish_date"],
    "cve":   ["cve_id", "cve", "CVE", "vuln_id"],
    "commit":["commit_id", "commit_sha", "commit", "sha"],
    "lang":  ["language", "lang"],
}


def _pick(record: dict[str, Any], key: str) -> Any:
    for alias in FIELD_ALIASES[key]:
        if alias in record:
            return record[alias]
    return None


def _normalise_cwe(raw: Any) -> list[str]:
    """Return a list of canonical 'CWE-N' strings (may be empty).

    Accepts the strings MegaVul mirrors are known to use:
        'CWE-787', 'cwe-787', 'CWE787', 'CWE 787', '787'.
    Anything that does not match the regex is silently dropped.
    """
    if raw is None:
        return []
    if isinstance(raw, str):
        raw = [raw]
    out: list[str] = []
    for item in raw:
        if item is None:
            continue
        m = _CWE_RE.match(str(item))
        if m:
            out.append(f"CWE-{int(m.group(1))}")
    return out


def load_raw(raw_path: Path) -> pd.DataFrame:
    logger.info(f"Loading raw MegaVul from {raw_path}")
    with open(raw_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        # Some mirrors wrap rows under a top-level key.
        for k in ("data", "records", "samples"):
            if k in data and isinstance(data[k], list):
                data = data[k]
                break

    rows = []
    for r in data:
        cwes = _normalise_cwe(_pick(r, "cwe"))
        code = _pick(r, "code")
        date = _pick(r, "date")
        if not cwes or not code or not date:
            continue
        rows.append({
            "cve_id":      _pick(r, "cve") or "",
            "commit_id":   _pick(r, "commit") or "",
            "commit_date": pd.to_datetime(date, errors="coerce", utc=True),
            "language":    (_pick(r, "lang") or "").lower(),
            "cwes":        cwes,
            "primary_cwe": cwes[0],
            "code":        code,
        })
    df = pd.DataFrame(rows).dropna(subset=["commit_date"])
    logger.info(f"Loaded {len(df):,} rows with all required fields")
    return df


def filter_topk(
    df: pd.DataFrame, min_samples: int = 100, top25_only: bool = True
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Keep classes meeting frequency threshold; return df + label map."""
    if top25_only:
        df = df[df["primary_cwe"].isin(TOP25_SET)].copy()
        logger.info(f"After Top-25 filter: {len(df):,} rows")

    counts = Counter(df["primary_cwe"])
    keep_classes = sorted(
        [c for c, n in counts.items() if n >= min_samples],
        key=lambda c: TOP25_CWE_2023.index(c) if c in TOP25_SET else 999,
    )
    df = df[df["primary_cwe"].isin(keep_classes)].copy()
    logger.info(
        f"After min_samples={min_samples}: {len(df):,} rows across "
        f"{len(keep_classes)} classes -> {keep_classes}"
    )

    label_map = {c: i for i, c in enumerate(keep_classes)}
    df["label"] = df["primary_cwe"].map(label_map)
    return df, label_map


def chronological_split(
    df: pd.DataFrame, train: float = 0.8, val: float = 0.1
) -> dict[str, pd.DataFrame]:
    """Sort by commit_date and slice in time order (80/10/10 default)."""
    assert 0 < train < 1 and 0 < val < 1 and train + val < 1
    df = df.sort_values("commit_date", kind="stable").reset_index(drop=True)
    n = len(df)
    i_train = int(n * train)
    i_val = int(n * (train + val))
    return {
        "train": df.iloc[:i_train].copy(),
        "val":   df.iloc[i_train:i_val].copy(),
        "test":  df.iloc[i_val:].copy(),
    }


def per_class_counts(df: pd.DataFrame, label_map: dict[str, int]) -> dict[str, int]:
    counts = Counter(df["primary_cwe"])
    # Preserve class ordering from the label map.
    return {cwe: int(counts.get(cwe, 0)) for cwe in label_map}


def build_stats(splits: dict[str, pd.DataFrame], label_map: dict[str, int]) -> dict:
    stats: dict[str, Any] = {"num_classes": len(label_map)}
    for name, sub in splits.items():
        stats[name] = {
            "n": len(sub),
            "date_min": str(sub["commit_date"].min()),
            "date_max": str(sub["commit_date"].max()),
            "per_class": per_class_counts(sub, label_map),
        }
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_path",   required=True, type=Path)
    ap.add_argument("--out_dir",    required=True, type=Path)
    ap.add_argument("--min_samples", type=int, default=100)
    ap.add_argument("--top25_only",  action="store_true")
    ap.add_argument("--train_frac",  type=float, default=0.8)
    ap.add_argument("--val_frac",    type=float, default=0.1)
    args = ap.parse_args()

    setup_logger(args.out_dir, name="data_prep")

    df = load_raw(args.raw_path)
    df, label_map = filter_topk(df, args.min_samples, args.top25_only)
    splits = chronological_split(df, args.train_frac, args.val_frac)
    stats = build_stats(splits, label_map)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, sub in splits.items():
        # Parquet keeps dtypes (date, list-of-strings) faithfully.
        sub.to_parquet(args.out_dir / f"{name}.parquet", index=False)
        logger.info(f"{name}: {len(sub):,} rows -> {name}.parquet")

    save_json(label_map, args.out_dir / "label_map.json")
    save_json(stats,     args.out_dir / "stats.json")
    logger.info("Preprocessing done.")


if __name__ == "__main__":
    main()
