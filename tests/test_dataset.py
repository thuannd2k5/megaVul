"""Tests for src.dataset (CWEFunctionDataset + collate).

These tests avoid downloading a real HuggingFace tokenizer by substituting a
tiny fake tokenizer that mimics the parts of the tokenizer API the dataset
relies on: it is callable, accepts ``max_length`` / ``padding`` / ``truncation``
/ ``return_tensors="pt"``, and returns a mapping with ``input_ids`` and
``attention_mask`` tensors of shape ``(1, max_length)`` (the leading batch dim
that ``CWEFunctionDataset.__getitem__`` squeezes away).
"""
from __future__ import annotations

import pandas as pd
import pytest
import torch

from src.dataset import CWEFunctionDataset, collate


class FakeTokenizer:
    """Deterministic stand-in for a HuggingFace fast tokenizer.

    Encoding is intentionally trivial: each character maps to a token id, the
    sequence is padded/truncated to ``max_length`` with id ``0``, and the
    attention mask marks the real (non-pad) positions. This is enough to verify
    the dataset's tensor shapes, dtypes and padding contract.
    """

    pad_token_id = 0

    def __call__(self, text, max_length=512, padding="max_length",
                 truncation=True, return_tensors="pt"):
        assert return_tensors == "pt"
        ids = [ord(c) % 1000 + 1 for c in text][:max_length]  # +1 keeps 0 for pad
        attn = [1] * len(ids)
        if padding == "max_length":
            pad = max_length - len(ids)
            ids = ids + [self.pad_token_id] * pad
            attn = attn + [0] * pad
        input_ids = torch.tensor(ids, dtype=torch.long).unsqueeze(0)
        attention_mask = torch.tensor(attn, dtype=torch.long).unsqueeze(0)
        return {"input_ids": input_ids, "attention_mask": attention_mask}


@pytest.fixture
def parquet_path(tmp_path):
    df = pd.DataFrame({
        "code": [
            "int main() { return 0; }",
            "void f(char *p) { *p = 0; }",
            "",                     # empty string
            None,                   # missing value -> dataset must coerce to ""
        ],
        "label": [0, 1, 2, 0],
    })
    path = tmp_path / "mini.parquet"
    df.to_parquet(path, index=False)
    return path


def test_len_matches_rows(parquet_path):
    ds = CWEFunctionDataset(parquet_path, FakeTokenizer(), max_length=32)
    assert len(ds) == 4


def test_getitem_shapes_and_dtypes(parquet_path):
    max_length = 32
    ds = CWEFunctionDataset(parquet_path, FakeTokenizer(), max_length=max_length)
    item = ds[0]
    assert set(item) == {"input_ids", "attention_mask", "label"}
    # The leading batch dimension returned by the tokenizer must be squeezed.
    assert item["input_ids"].shape == (max_length,)
    assert item["attention_mask"].shape == (max_length,)
    assert item["input_ids"].dtype == torch.long
    assert item["label"].dtype == torch.long
    assert item["label"].item() == 0


def test_padding_mask_consistent(parquet_path):
    max_length = 32
    ds = CWEFunctionDataset(parquet_path, FakeTokenizer(), max_length=max_length)
    item = ds[0]
    # Wherever the mask is 0, the token id must be the pad id (0).
    pad_positions = item["attention_mask"] == 0
    assert torch.all(item["input_ids"][pad_positions] == 0)
    # At least one real token is present for a non-empty function.
    assert item["attention_mask"].sum() > 0


def test_non_string_code_is_coerced(parquet_path):
    ds = CWEFunctionDataset(parquet_path, FakeTokenizer(), max_length=16)
    # Row 3 has code=None; __getitem__ must not raise and the mask is all-pad.
    item = ds[3]
    assert item["input_ids"].shape == (16,)
    assert item["attention_mask"].sum().item() == 0
    assert item["label"].item() == 0


def test_collate_stacks_batch(parquet_path):
    max_length = 16
    ds = CWEFunctionDataset(parquet_path, FakeTokenizer(), max_length=max_length)
    batch = collate([ds[0], ds[1], ds[2]])
    assert batch["input_ids"].shape == (3, max_length)
    assert batch["attention_mask"].shape == (3, max_length)
    assert batch["label"].shape == (3,)
    assert batch["label"].tolist() == [0, 1, 2]


def test_custom_field_names(tmp_path):
    df = pd.DataFrame({"src": ["a", "bb"], "y": [1, 0]})
    path = tmp_path / "custom.parquet"
    df.to_parquet(path, index=False)
    ds = CWEFunctionDataset(path, FakeTokenizer(), max_length=8,
                            code_field="src", label_field="y")
    assert len(ds) == 2
    assert ds[1]["label"].item() == 0
