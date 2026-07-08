"""Tests for src.cwe_hierarchy (the taxonomy / coarse-group layer).

Pure-Python logic; no model downloads. Verifies that every Top-25 CWE has a
coarse parent, that the coarse label map and fine->coarse index are consistent
with a given fine label map, and that the sibling matrix correctly identifies
same-parent CWE pairs.
"""
from __future__ import annotations

from src.cwe_top25 import TOP25_CWE_2023
from src.cwe_hierarchy import (
    COARSE_GROUP_ORDER,
    CWE_TO_COARSE,
    build_coarse_label_map,
    coarse_of,
    fine_to_coarse_index,
    num_coarse_groups,
    sibling_indicator,
)


def test_every_top25_cwe_has_a_coarse_group():
    for cwe in TOP25_CWE_2023:
        assert cwe in CWE_TO_COARSE, f"{cwe} missing from CWE_TO_COARSE"
        assert CWE_TO_COARSE[cwe] in COARSE_GROUP_ORDER


def test_coarse_of_fallback():
    assert coarse_of("CWE-9999") == "other"
    assert coarse_of("CWE-787") == "memory_safety"


# A realistic K=12 label map (the set the paper expects to retain).
EXPECTED_12 = ["CWE-787", "CWE-125", "CWE-416", "CWE-119", "CWE-476",
               "CWE-20", "CWE-190", "CWE-362", "CWE-78", "CWE-77",
               "CWE-862", "CWE-269"]
LABEL_MAP_12 = {c: i for i, c in enumerate(EXPECTED_12)}


def test_coarse_label_map_for_expected_twelve():
    cmap = build_coarse_label_map(LABEL_MAP_12)
    # The 12 expected classes span exactly 6 coarse groups.
    assert set(cmap) == {"memory_safety", "numeric_errors", "injection",
                         "input_validation", "access_control", "concurrency"}
    assert num_coarse_groups(LABEL_MAP_12) == 6
    # Ids are dense 0..M-1 and follow the canonical group order.
    assert sorted(cmap.values()) == list(range(6))
    ordered = [g for g, _ in sorted(cmap.items(), key=lambda kv: kv[1])]
    assert ordered == [g for g in COARSE_GROUP_ORDER if g in cmap]


def test_fine_to_coarse_index_is_consistent():
    cmap = build_coarse_label_map(LABEL_MAP_12)
    f2c = fine_to_coarse_index(LABEL_MAP_12, cmap)
    assert len(f2c) == len(LABEL_MAP_12)
    # CWE-787 (memory) and CWE-78 (injection) must land in different groups;
    # CWE-787 and CWE-125 (both memory) must share one.
    assert f2c[LABEL_MAP_12["CWE-787"]] == cmap["memory_safety"]
    assert f2c[LABEL_MAP_12["CWE-78"]] == cmap["injection"]
    assert f2c[LABEL_MAP_12["CWE-787"]] == f2c[LABEL_MAP_12["CWE-125"]]
    assert f2c[LABEL_MAP_12["CWE-787"]] != f2c[LABEL_MAP_12["CWE-78"]]


def test_sibling_indicator_matches_groups():
    sib = sibling_indicator(LABEL_MAP_12)              # exclude self
    i787, i125 = LABEL_MAP_12["CWE-787"], LABEL_MAP_12["CWE-125"]
    i78, i77 = LABEL_MAP_12["CWE-78"], LABEL_MAP_12["CWE-77"]
    i190 = LABEL_MAP_12["CWE-190"]
    assert sib[i787][i125] == 1 and sib[i125][i787] == 1   # both memory
    assert sib[i78][i77] == 1                              # both injection
    assert sib[i787][i78] == 0                             # different groups
    assert sib[i787][i787] == 0                            # self excluded
    # CWE-190 is the only numeric_errors class -> it has no sibling.
    assert sum(sib[i190]) == 0


def test_sibling_indicator_include_self():
    sib = sibling_indicator(LABEL_MAP_12, include_self=True)
    i190 = LABEL_MAP_12["CWE-190"]
    assert sib[i190][i190] == 1   # with self, the lone class is its own member
