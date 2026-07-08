"""Tests for src.models pooling logic.

These tests exercise the two pooling strategies directly with hand-built
tensors, so they run without downloading any HuggingFace checkpoint:
  * cls_pool         -- position-0 pooling for RoBERTa-family encoders
  * masked_mean_pool -- masked mean over token states for the T5 (CodeT5) encoder
They also verify that the model registry recognises CodeT5 and routes it to the
encoder-decoder branch.
"""
from __future__ import annotations

import pytest
import torch

from src.models import (
    SUPPORTED_MODELS,
    ENCODER_DECODER_MODELS,
    cls_pool,
    masked_mean_pool,
)


def test_registry_includes_codet5():
    assert SUPPORTED_MODELS["codet5"] == "Salesforce/codet5-base"
    # CodeT5 must be flagged as encoder-decoder (mean pooling, encoder-only load).
    assert "codet5" in ENCODER_DECODER_MODELS
    # RoBERTa-family models must NOT be flagged as encoder-decoder.
    for m in ("codebert", "unixcoder", "graphcodebert"):
        assert m not in ENCODER_DECODER_MODELS


def test_cls_pool_takes_position_zero():
    # (B=2, L=3, H=4): position 0 of each sequence should be returned verbatim.
    h = torch.arange(2 * 3 * 4, dtype=torch.float).reshape(2, 3, 4)
    pooled = cls_pool(h)
    assert pooled.shape == (2, 4)
    assert torch.allclose(pooled, h[:, 0, :])


def test_masked_mean_pool_excludes_padding():
    # seq0: 3 real tokens (1,2,3) then pad; seq1: 2 real tokens (4,6) then 2 pad.
    h = torch.tensor([
        [[1., 1., 1.], [2., 2., 2.], [3., 3., 3.], [9., 9., 9.]],
        [[4., 4., 4.], [6., 6., 6.], [0., 0., 0.], [0., 0., 0.]],
    ])
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])
    pooled = masked_mean_pool(h, mask)
    assert pooled.shape == (2, 3)
    assert torch.allclose(pooled[0], torch.tensor([2., 2., 2.]))   # mean(1,2,3)
    assert torch.allclose(pooled[1], torch.tensor([5., 5., 5.]))   # mean(4,6)


def test_masked_mean_pool_all_padding_is_finite():
    # A fully padded row must not divide by zero (clamp guards the denominator).
    h = torch.randn(1, 5, 8)
    mask = torch.zeros(1, 5, dtype=torch.long)
    pooled = masked_mean_pool(h, mask)
    assert pooled.shape == (1, 8)
    assert torch.isfinite(pooled).all()
    assert torch.allclose(pooled, torch.zeros(1, 8))


def test_masked_mean_matches_plain_mean_when_no_padding():
    h = torch.randn(3, 7, 5)
    mask = torch.ones(3, 7, dtype=torch.long)
    pooled = masked_mean_pool(h, mask)
    assert torch.allclose(pooled, h.mean(dim=1), atol=1e-6)
