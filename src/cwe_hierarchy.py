"""CWE taxonomy (coarse-group) layer for taxonomy-aware learning.

This module turns the flat K-class CWE label space into a two-level hierarchy:
each fine-grained CWE is mapped to a *coarse parent group*. The grouping is
anchored on MITRE's CWE-1000 ("Research Concepts") abstraction view, collapsed
to a small set of pillars that are meaningful for security triage:

    memory_safety     -- improper memory/buffer operations        (CWE-118 region)
    numeric_errors    -- incorrect calculation / integer issues    (CWE-682)
    injection         -- improper neutralisation / injection       (CWE-707)
    input_validation  -- improper input validation / path handling (CWE-20 region)
    access_control    -- authn / authz / privilege / credentials   (CWE-284)
    concurrency       -- improper synchronisation / race           (CWE-662)

The mapping is intentionally pragmatic (a few CWEs sit at the boundary between
pillars, e.g. CWE-352 CSRF and CWE-434 unrestricted upload). It is therefore
**released alongside the code** so reviewers can inspect and contest it; the
manuscript flags this as a construct-validity threat. The mapping covers all 25
MITRE Top-25 (2023) CWEs so it stays correct for any K that survives the
``data_prep`` frequency filter (the exact retained set comes from
``label_map.json``; nothing here assumes a particular K).

The two taxonomy-aware mechanisms studied in the paper consume this layer:

  * M1 (multi-task coarse head): an auxiliary classifier over the M coarse
    groups, trained jointly with the fine head. Uses ``build_coarse_label_map``
    and ``fine_to_coarse_index``.
  * M2 (hierarchy-aware soft labels): mis-predicting a *sibling* (same coarse
    parent) is penalised less than mis-predicting across groups. Uses
    ``sibling_indicator`` to spread a little label mass over siblings.
"""
from __future__ import annotations

from typing import Mapping, Sequence

# Canonical pillar ordering -- keeps the coarse label ids stable and readable.
COARSE_GROUP_ORDER = [
    "memory_safety",
    "numeric_errors",
    "injection",
    "input_validation",
    "access_control",
    "concurrency",
]

# Full mapping for every MITRE Top-25 (2023) CWE. Anything not present here
# (should not happen for a Top-25-filtered label space) falls back to "other".
CWE_TO_COARSE: dict[str, str] = {
    # --- Memory & buffer safety (CWE-118 / CWE-119 region) ------------------
    "CWE-787": "memory_safety",   # Out-of-bounds Write
    "CWE-125": "memory_safety",   # Out-of-bounds Read
    "CWE-119": "memory_safety",   # Improper Restriction of Memory Buffer Ops
    "CWE-416": "memory_safety",   # Use After Free
    "CWE-476": "memory_safety",   # NULL Pointer Dereference
    # --- Numeric errors (CWE-682 Incorrect Calculation) --------------------
    "CWE-190": "numeric_errors",  # Integer Overflow or Wraparound
    # --- Improper neutralisation / injection (CWE-707) ---------------------
    "CWE-77":  "injection",       # Command Injection
    "CWE-78":  "injection",       # OS Command Injection
    "CWE-79":  "injection",       # Cross-site Scripting
    "CWE-89":  "injection",       # SQL Injection
    "CWE-94":  "injection",       # Code Injection
    "CWE-502": "injection",       # Deserialization of Untrusted Data
    "CWE-918": "injection",       # Server-Side Request Forgery
    # --- Improper input validation / path handling (CWE-20 region) ---------
    "CWE-20":  "input_validation",  # Improper Input Validation
    "CWE-22":  "input_validation",  # Path Traversal
    "CWE-434": "input_validation",  # Unrestricted Upload of Dangerous File Type
    # --- Access control / authn / authz / privilege (CWE-284) --------------
    "CWE-862": "access_control",  # Missing Authorization
    "CWE-863": "access_control",  # Incorrect Authorization
    "CWE-287": "access_control",  # Improper Authentication
    "CWE-306": "access_control",  # Missing Authentication for Critical Function
    "CWE-269": "access_control",  # Improper Privilege Management
    "CWE-276": "access_control",  # Incorrect Default Permissions
    "CWE-798": "access_control",  # Use of Hard-coded Credentials
    "CWE-352": "access_control",  # Cross-Site Request Forgery
    # --- Concurrency (CWE-662 Improper Synchronization) --------------------
    "CWE-362": "concurrency",     # Race Condition
}

FALLBACK_GROUP = "other"


def coarse_of(cwe_id: str) -> str:
    """Return the coarse parent group for a single CWE id."""
    return CWE_TO_COARSE.get(cwe_id, FALLBACK_GROUP)


def _ordered_unique_groups(groups: Sequence[str]) -> list[str]:
    """Unique groups, ordered by ``COARSE_GROUP_ORDER`` then first appearance."""
    present = set(groups)
    ordered = [g for g in COARSE_GROUP_ORDER if g in present]
    # Append any out-of-vocabulary groups (e.g. 'other') in first-seen order.
    for g in groups:
        if g not in COARSE_GROUP_ORDER and g not in ordered:
            ordered.append(g)
    return ordered


def build_coarse_label_map(label_map: Mapping[str, int]) -> dict[str, int]:
    """Build {coarse_group -> coarse_id} for the coarse groups actually present.

    ``label_map`` is the fine {cwe -> fine_id} mapping from ``label_map.json``.
    Only the coarse groups that some retained CWE maps to are kept, so the
    auxiliary head has exactly M outputs with M <= len(COARSE_GROUP_ORDER).
    """
    groups = [coarse_of(cwe) for cwe in label_map]
    ordered = _ordered_unique_groups(groups)
    return {g: i for i, g in enumerate(ordered)}


def fine_to_coarse_index(
    label_map: Mapping[str, int],
    coarse_label_map: Mapping[str, int] | None = None,
) -> list[int]:
    """Return a list ``idx`` with ``idx[fine_id] = coarse_id``.

    Ordered by the fine label id (0..K-1), so it can be turned directly into a
    ``torch.LongTensor`` and used to gather coarse targets from fine targets.
    """
    if coarse_label_map is None:
        coarse_label_map = build_coarse_label_map(label_map)
    inv_fine = {v: k for k, v in label_map.items()}
    K = len(label_map)
    out: list[int] = []
    for fine_id in range(K):
        cwe = inv_fine[fine_id]
        out.append(coarse_label_map[coarse_of(cwe)])
    return out


def sibling_indicator(
    label_map: Mapping[str, int],
    include_self: bool = False,
) -> list[list[int]]:
    """K x K 0/1 matrix; entry (i, j) is 1 iff fine classes i and j share a
    coarse parent.

    With ``include_self=False`` the diagonal is 0, which is what the
    hierarchy-aware soft-label loss wants: the true class is handled separately
    and only its *siblings* receive the smoothed mass.
    """
    f2c = fine_to_coarse_index(label_map)
    K = len(f2c)
    mat = [[0] * K for _ in range(K)]
    for i in range(K):
        for j in range(K):
            if f2c[i] == f2c[j] and (include_self or i != j):
                mat[i][j] = 1
    return mat


def num_coarse_groups(label_map: Mapping[str, int]) -> int:
    """Number of coarse groups M present in the retained fine label space."""
    return len(build_coarse_label_map(label_map))
