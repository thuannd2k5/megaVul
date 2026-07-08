"""Re-plot a saved confusion matrix without re-running evaluation.

``src/evaluate.py`` already writes ``confusion_matrix.npy`` (raw counts) and
``confusion_matrix.png`` into each ``<out_dir>/eval_<split>/`` directory. This
helper lets you regenerate (or restyle) the heatmap from those saved counts --
e.g. to export a high-resolution PDF for the paper -- without paying for a full
forward pass over the test split again.

Examples
--------
Re-plot from an eval directory, taking the label order from the dataset's
``label_map.json``::

    python scripts/plot_confusion.py \
        --eval-dir outputs/unixcoder_cbfocal/eval_test \
        --label-map data/processed/label_map.json \
        --out outputs/unixcoder_cbfocal/eval_test/confusion_matrix.pdf

If ``--label-map`` is omitted the classes are simply labelled ``0..K-1``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

# Reuse the exact plotting routine used at evaluation time so the figure in
# the paper and the figure produced here are byte-for-byte consistent in style.
from src.evaluate import plot_confusion


def _load_labels(label_map_path: Path | None, k: int) -> list[str]:
    """Return class names ordered by their integer index.

    ``label_map.json`` maps ``"CWE-787" -> 0``; we invert it so that position
    ``i`` in the returned list is the class with index ``i`` (the same order the
    rows/columns of the confusion matrix use).
    """
    if label_map_path is None:
        return [str(i) for i in range(k)]
    with open(label_map_path, "r", encoding="utf-8") as fh:
        label_map: dict[str, int] = json.load(fh)
    if len(label_map) != k:
        raise ValueError(
            f"label_map has {len(label_map)} entries but the confusion matrix "
            f"is {k}x{k}; are they from the same run?"
        )
    inv = {idx: name for name, idx in label_map.items()}
    return [inv[i] for i in range(k)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--eval-dir", type=Path,
        help="Directory containing confusion_matrix.npy (e.g. "
             "outputs/<config>/eval_test).",
    )
    group.add_argument(
        "--matrix", type=Path,
        help="Path to a confusion_matrix.npy file directly.",
    )
    ap.add_argument(
        "--label-map", type=Path, default=None,
        help="Path to label_map.json (CWE -> index). Optional.",
    )
    ap.add_argument(
        "--out", type=Path, default=None,
        help="Output image path. Defaults to confusion_matrix.pdf next to the "
             "input matrix.",
    )
    args = ap.parse_args()

    matrix_path = args.matrix if args.matrix is not None \
        else args.eval_dir / "confusion_matrix.npy"
    if not matrix_path.exists():
        raise FileNotFoundError(
            f"{matrix_path} not found. Run src/evaluate.py first to produce it."
        )

    cm = np.load(matrix_path)
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
        raise ValueError(f"Expected a square matrix, got shape {cm.shape}.")
    k = cm.shape[0]

    labels = _load_labels(args.label_map, k)
    out_path = args.out if args.out is not None \
        else matrix_path.with_suffix(".pdf")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    plot_confusion(cm, labels, out_path)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
