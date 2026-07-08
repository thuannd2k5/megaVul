"""Evaluate a checkpoint on the test split and save publication-ready outputs.

Outputs (under <out_dir>/eval_<split>/):
  * metrics.json           -- fine macro/weighted F1, top-1/top-3, MCC, AND
                              coarse-group metrics + taxonomy error breakdown
  * per_class.csv          -- precision/recall/F1 + support per CWE
  * confusion_matrix.png   -- row-normalised heatmap (fine classes)
  * confusion_matrix.npy   -- raw counts (fine classes)
  * predictions.parquet    -- gold + pred + top-3 (for error analysis)

The coarse-group metrics and the in-group vs cross-group confusion split
directly support the taxonomy-aware research questions: a good taxonomy-aware
model should turn cross-group mistakes into (cheaper) in-group ones and lift
coarse accuracy even when fine accuracy is hard.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from loguru import logger
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.cwe_hierarchy import build_coarse_label_map, fine_to_coarse_index
from src.dataset import CWEFunctionDataset, collate
from src.models import CWEClassifier, get_tokenizer
from src.utils import load_json, load_yaml, save_json, setup_logger


def top_k_accuracy(logits: torch.Tensor, y: torch.Tensor, k: int = 3) -> float:
    k = min(k, logits.shape[1])
    topk = logits.topk(k, dim=-1).indices  # (N, k)
    return (topk == y.unsqueeze(1)).any(dim=1).float().mean().item()


@torch.no_grad()
def gather_predictions(model, loader, device):
    model.eval()
    all_logits, all_y = [], []
    for batch in tqdm(loader, desc="predict"):
        logits = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
        )
        all_logits.append(logits.cpu())
        all_y.append(batch["label"])
    return torch.cat(all_logits, 0), torch.cat(all_y, 0)


def taxonomy_breakdown(y, preds, fine_to_coarse, coarse_names):
    """Coarse-group metrics + in-group/cross-group error split.

    Returns a dict with coarse macro-F1, coarse top-1 accuracy, and -- among
    the FINE mis-classifications -- the share whose predicted class shares the
    true class's coarse parent (in-group) vs lands in a different group
    (cross-group). In-group errors are the 'cheap' confusions the taxonomy is
    meant to tolerate.
    """
    f2c = np.asarray(fine_to_coarse)
    y_c = f2c[y.numpy()]
    p_c = f2c[preds.numpy()]
    wrong = preds.numpy() != y.numpy()
    n_wrong = int(wrong.sum())
    in_group = int(((y_c == p_c) & wrong).sum())   # wrong fine, same coarse
    cross_group = n_wrong - in_group
    return {
        "coarse_num_groups": len(coarse_names),
        "coarse_macro_f1": f1_score(y_c, p_c, average="macro", zero_division=0),
        "coarse_top1_accuracy": float((y_c == p_c).mean()),
        "n_errors": n_wrong,
        "in_group_errors": in_group,
        "cross_group_errors": cross_group,
        "in_group_error_rate": (in_group / n_wrong) if n_wrong else 0.0,
    }


def plot_confusion(cm: np.ndarray, labels: list[str], out_path: Path) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    # Row-normalise -- emphasises *recall* per class. Provide an explicit
    # zero-filled `out` so rows with zero support stay 0.0.
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros(cm.shape, dtype=float),
                        where=row_sums > 0)
    fig, ax = plt.subplots(figsize=(max(6, 0.5 * len(labels) + 4),
                                    max(5, 0.45 * len(labels) + 3)))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax,
                cbar_kws={"label": "Recall (row-normalised)"})
    ax.set_xlabel("Predicted CWE")
    ax.set_ylabel("True CWE")
    ax.set_title("Confusion matrix (row-normalised)")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--ckpt",   required=True, type=Path)
    ap.add_argument("--split",  default="test", choices=["val", "test"])
    ap.add_argument("--out_dir", type=Path, default=None,
                    help="Override cfg['out_dir'] (used for per-seed runs).")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    base_out = Path(args.out_dir) if args.out_dir is not None else Path(cfg["out_dir"])
    out_dir = base_out / f"eval_{args.split}"
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_logger(out_dir, name="eval")

    data_dir = Path(cfg["data_dir"])
    label_map: dict[str, int] = load_json(data_dir / "label_map.json")
    inv_label = {v: k for k, v in label_map.items()}
    K = len(label_map)
    class_names = [inv_label[i] for i in range(K)]

    # Coarse structures for taxonomy metrics (independent of how the model was
    # trained -- we can always score coarse accuracy from fine predictions).
    coarse_label_map = build_coarse_label_map(label_map)
    f2c = fine_to_coarse_index(label_map, coarse_label_map)
    coarse_names = [g for g, _ in sorted(coarse_label_map.items(), key=lambda kv: kv[1])]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = get_tokenizer(cfg["model"])
    num_coarse = len(coarse_label_map) if bool(cfg.get("mtl", False)) else None
    model = CWEClassifier(cfg["model"], num_classes=K,
                          dropout=cfg.get("dropout", 0.1),
                          num_coarse=num_coarse).to(device)
    # weights_only=False because the checkpoint dict carries config + label maps.
    state = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    val_f1 = state.get("val_macro_f1")
    val_f1_str = f"{val_f1:.4f}" if isinstance(val_f1, (int, float)) else "n/a"
    logger.info(f"Loaded ckpt from {args.ckpt} (epoch={state.get('epoch')}, "
                f"seed={state.get('seed')}, val_macro_f1={val_f1_str})")

    ds = CWEFunctionDataset(data_dir / f"{args.split}.parquet", tokenizer,
                            max_length=cfg.get("max_length", 512))
    loader = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=False,
                        collate_fn=collate, num_workers=cfg.get("num_workers", 2))

    logits, y = gather_predictions(model, loader, device)
    preds = logits.argmax(dim=-1)

    # ---- metrics ----------------------------------------------------------
    metrics = {
        "n":             int(y.numel()),
        "num_classes":   K,
        "seed":          state.get("seed"),
        "macro_f1":      f1_score(y, preds, average="macro", zero_division=0),
        "weighted_f1":   f1_score(y, preds, average="weighted", zero_division=0),
        "top1_accuracy": (preds == y).float().mean().item(),
        "top3_accuracy": top_k_accuracy(logits, y, k=3),
        "mcc":           matthews_corrcoef(y, preds),
    }
    metrics["taxonomy"] = taxonomy_breakdown(y, preds, f2c, coarse_names)
    logger.info(metrics)
    save_json(metrics, out_dir / "metrics.json")

    # ---- per-class report --------------------------------------------------
    report = classification_report(
        y, preds, labels=list(range(K)), target_names=class_names,
        output_dict=True, zero_division=0,
    )
    rows = []
    for cwe in class_names:
        r = report[cwe]
        rows.append({"cwe": cwe, "coarse": coarse_names[f2c[label_map[cwe]]],
                     "precision": r["precision"], "recall": r["recall"],
                     "f1": r["f1-score"], "support": int(r["support"])})
    pd.DataFrame(rows).to_csv(out_dir / "per_class.csv", index=False)

    # ---- confusion matrix --------------------------------------------------
    cm = confusion_matrix(y, preds, labels=list(range(K)))
    np.save(out_dir / "confusion_matrix.npy", cm)
    plot_confusion(cm, class_names, out_dir / "confusion_matrix.png")

    # ---- predictions (for error analysis in the paper) ---------------------
    top3 = logits.topk(min(3, K), dim=-1).indices.numpy()
    out_df = pd.DataFrame({
        "y_true":    [class_names[i] for i in y.tolist()],
        "y_pred":    [class_names[i] for i in preds.tolist()],
        "top3_pred": [",".join(class_names[i] for i in row) for row in top3],
    })
    out_df.to_parquet(out_dir / "predictions.parquet", index=False)
    logger.info(f"All outputs written to {out_dir}")


if __name__ == "__main__":
    main()
