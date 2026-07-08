# Obtaining MegaVul

This repository does **not** redistribute MegaVul. You must obtain it directly from its authors.

## Option 1: Official release (recommended)

MegaVul is released by Ni et al. (MSR 2024) at:

> https://github.com/Icyrockton/MegaVul

The official release ships as a JSON file (`megavul.json`) containing function-level records with fields including:

| field                  | description                                  |
|------------------------|----------------------------------------------|
| `cve_id`               | CVE identifier                               |
| `cwe_ids`              | list of CWE identifiers (may be multi-label) |
| `commit_id`            | git commit SHA                               |
| `commit_message`       | commit message                               |
| `commit_date`          | ISO date the fix was committed               |
| `func_before`          | vulnerable function source code              |
| `func_after`           | patched function source code                 |
| `file_path`            | path within the project                      |
| `language`             | source language (`c` / `cpp`)                |
| `cvss_v3_base_score`   | CVSS v3 score (when available)               |

Place the file at:

```
data/raw/megavul.json
```

## Option 2: Mirror

If the upstream release moves, search HuggingFace for community mirrors:

```bash
huggingface-cli download megavul-mirror/megavul --repo-type dataset \
    --local-dir data/raw
```

## Field name flexibility

Our preprocessing script (`src/data_prep.py`) auto-detects common field-name variants
(`cwe`/`cwe_ids`/`CWE`, `commit_date`/`fix_date`/`date`, `func_before`/`vulnerable_function`, etc.).
If your copy uses a different schema, edit `FIELD_ALIASES` at the top of `data_prep.py`.

## After preprocessing you should see

```
data/processed/
├── train.parquet     # ~80% (chronologically earliest)
├── val.parquet       # ~10%
├── test.parquet      # ~10% (chronologically latest)
├── label_map.json    # {cwe_id_str -> int} - the K classes kept
└── stats.json        # per-split per-class counts; useful for paper tables
```
