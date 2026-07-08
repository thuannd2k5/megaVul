"""Samplers for handling class imbalance through oversampling.

We deliberately keep this minimal: a single utility that wraps PyTorch's
`WeightedRandomSampler` with `1/n_c` per-class weights, which corresponds to
the standard 'random oversampling' baseline used throughout the imbalance
literature (Buda et al., 2018).
"""
from __future__ import annotations

from typing import Sequence

import torch
from torch.utils.data import WeightedRandomSampler


def build_weighted_sampler(
    labels: Sequence[int],
    class_counts: Sequence[int] | None = None,
    num_samples: int | None = None,
    replacement: bool = True,
) -> WeightedRandomSampler:
    """Build a WeightedRandomSampler whose per-sample probabilities are
    inversely proportional to the class frequency."""
    labels_t = torch.as_tensor(list(labels), dtype=torch.long)
    if class_counts is None:
        class_counts = torch.bincount(labels_t).tolist()
    counts_t = torch.tensor(class_counts, dtype=torch.float)
    class_weights = 1.0 / counts_t.clamp(min=1.0)
    sample_weights = class_weights[labels_t]
    n = num_samples if num_samples is not None else len(labels_t)
    return WeightedRandomSampler(sample_weights, num_samples=n, replacement=replacement)
