"""Tests for src.data_prep chronological split + filter logic."""
import json
from pathlib import Path

import pandas as pd
import pytest

from src.data_prep import (
    chronological_split,
    filter_topk,
    load_raw,
    per_class_counts,
)
from src.cwe_top25 import TOP25_CWE_2023


@pytest.fixture
def synthetic_df():
    # 100 rows across 4 CWEs (3 are Top-25, 1 is not)
    dates = pd.date_range("2018-01-01", periods=100, freq="D", tz="UTC")
    rows = []
    for i, d in enumerate(dates):
        cwe = ["CWE-787", "CWE-787", "CWE-125", "CWE-119", "CWE-1234"][i % 5]
        rows.append({
            "cve_id": f"CVE-2024-{i}",
            "commit_id": f"abc{i}",
            "commit_date": d,
            "language": "c",
            "cwes": [cwe],
            "primary_cwe": cwe,
            "code": f"void f{i}() {{ /* {cwe} */ }}",
        })
    return pd.DataFrame(rows)


def test_filter_topk_drops_non_top25(synthetic_df):
    df, label_map = filter_topk(synthetic_df, min_samples=1, top25_only=True)
    assert "CWE-1234" not in label_map
    assert all(c in TOP25_CWE_2023 for c in label_map)


def test_filter_topk_min_samples(synthetic_df):
    # CWE-119 has 20 rows; min_samples=25 should drop it.
    df, label_map = filter_topk(synthetic_df, min_samples=25, top25_only=True)
    assert "CWE-119" not in label_map
    assert "CWE-787" in label_map  # has 40 rows


def test_chronological_split_is_in_time_order(synthetic_df):
    df, _ = filter_topk(synthetic_df, min_samples=1, top25_only=True)
    splits = chronological_split(df, train=0.8, val=0.1)
    # Every train date <= every val date <= every test date.
    assert splits["train"]["commit_date"].max() <= splits["val"]["commit_date"].min()
    assert splits["val"]["commit_date"].max() <= splits["test"]["commit_date"].min()


def test_chronological_split_sizes(synthetic_df):
    df, _ = filter_topk(synthetic_df, min_samples=1, top25_only=True)
    splits = chronological_split(df, train=0.8, val=0.1)
    n = len(df)
    assert len(splits["train"]) == int(n * 0.8)
    assert len(splits["val"])   == int(n * 0.9) - int(n * 0.8)
    assert len(splits["test"])  == n - int(n * 0.9)


def test_per_class_counts(synthetic_df):
    df, label_map = filter_topk(synthetic_df, min_samples=1, top25_only=True)
    counts = per_class_counts(df, label_map)
    assert set(counts) == set(label_map)
    assert sum(counts.values()) == len(df)


def test_load_raw_with_minimal_json(tmp_path):
    path = tmp_path / "mini.json"
    rec = [{
        "cve_id": "CVE-2024-1",
        "commit_id": "abc",
        "commit_date": "2020-05-01",
        "language": "c",
        "cwe_ids": ["CWE-787"],
        "func_before": "void f() {}",
    }]
    path.write_text(json.dumps(rec))
    df = load_raw(path)
    assert len(df) == 1
    assert df.iloc[0]["primary_cwe"] == "CWE-787"


def test_cwe_normalisation_handles_variants(tmp_path):
    """Common label-format variants should all canonicalise to 'CWE-787'."""
    from src.data_prep import _normalise_cwe
    for variant in ["CWE-787", "cwe-787", "CWE787", "CWE 787", "787",
                    "cwe_787", "  CWE-787  "]:
        assert _normalise_cwe([variant]) == ["CWE-787"], f"failed on {variant!r}"

    # Garbage inputs are silently dropped, not crashed.
    assert _normalise_cwe([None, "", "NOT-A-CWE", "CWE-"]) == []
    # Multiple CWE strings are all preserved in order.
    assert _normalise_cwe(["CWE-787", "CWE-125"]) == ["CWE-787", "CWE-125"]
