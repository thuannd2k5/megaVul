"""PyTorch dataset for fine-tuning encoders on function-level CWE labels."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset


class CWEFunctionDataset(Dataset):
    """One row per (function, primary_cwe) pair.

    Loads a parquet produced by `src.data_prep` and tokenises lazily inside
    `__getitem__` so memory stays low even for hundreds of thousands of rows.
    """

    def __init__(
        self,
        parquet_path: str | Path,
        tokenizer,
        max_length: int = 512,
        code_field: str = "code",
        label_field: str = "label",
    ):
        self.df = pd.read_parquet(parquet_path)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.code_field = code_field
        self.label_field = label_field

        # Materialise as plain Python lists -- pandas indexing in __getitem__
        # is a documented bottleneck for DataLoader workers.
        self.codes = self.df[code_field].tolist()
        self.labels = self.df[label_field].astype(int).tolist()

    def __len__(self) -> int:
        return len(self.codes)

    def __getitem__(self, idx: int) -> dict:
        code = self.codes[idx]
        if not isinstance(code, str):
            # A missing function round-trips out of parquet as None or float
            # NaN depending on the pandas/pyarrow version; treat any non-string
            # as an empty function rather than the literal "nan"/"None".
            code = ""
        enc = self.tokenizer(
            code,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label":          torch.tensor(self.labels[idx], dtype=torch.long),
        }


def collate(batch):
    """Stack pre-padded tensors. Kept as a separate function so it can be
    passed to a DataLoader spawned in multi-worker mode."""
    return {
        "input_ids":      torch.stack([b["input_ids"]      for b in batch]),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
        "label":          torch.stack([b["label"]          for b in batch]),
    }
