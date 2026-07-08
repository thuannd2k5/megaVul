"""Non-pretrained baselines for K-class CWE classification.

Reviewers of an empirical SE paper expect at least one external point of
comparison, not only an internal encoder x loss grid. We provide two
*non-pretrained* baselines that consume the exact same chronological splits and
emit the exact same ``metrics.json`` schema as ``src.evaluate`` (fine
macro/weighted-F1, top-1/top-3, MCC, plus the coarse-group taxonomy breakdown),
so their numbers drop straight into the main results table.

  * svm    (default): TF-IDF over character n-grams + LinearSVC. A strong,
                      cheap, fully reproducible classical baseline. CPU-only,
                      a few minutes. top-k uses the SVM decision function.
  * bilstm (optional): a small word-level BiLSTM trained from scratch (no
                      pre-training). A non-pretrained *neural* reference point.

Examples:
    python -m src.baselines --data_dir data/processed \
        --out_dir outputs/baseline_svm --model svm
    python -m src.baselines --data_dir data/processed \
        --out_dir outputs/baseline_bilstm --model bilstm --epochs 10
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from loguru import logger
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
)
from sklearn.svm import LinearSVC

from src.cwe_hierarchy import build_coarse_label_map, fine_to_coarse_index
from src.evaluate import plot_confusion, taxonomy_breakdown
from src.utils import load_json, save_json, set_seed, setup_logger


def _topk_from_scores(scores: np.ndarray, y: np.ndarray, k: int = 3) -> float:
    k = min(k, scores.shape[1])
    topk = np.argsort(-scores, axis=1)[:, :k]
    return float(np.any(topk == y[:, None], axis=1).mean())


def _save_outputs(out_dir, y, preds, scores, class_names, f2c, coarse_names,
                  label_map, seed):
    out_dir.mkdir(parents=True, exist_ok=True)
    K = len(class_names)
    metrics = {
        "n":             int(len(y)),
        "num_classes":   K,
        "seed":          seed,
        "macro_f1":      f1_score(y, preds, average="macro", zero_division=0),
        "weighted_f1":   f1_score(y, preds, average="weighted", zero_division=0),
        "top1_accuracy": float((preds == y).mean()),
        "top3_accuracy": _topk_from_scores(scores, y, k=3),
        "mcc":           matthews_corrcoef(y, preds),
    }
    metrics["taxonomy"] = taxonomy_breakdown(
        torch.as_tensor(y), torch.as_tensor(preds), f2c, coarse_names)
    save_json(metrics, out_dir / "metrics.json")
    logger.info(metrics)

    report = classification_report(y, preds, labels=list(range(K)),
                                   target_names=class_names, output_dict=True,
                                   zero_division=0)
    rows = []
    for cwe in class_names:
        r = report[cwe]
        rows.append({"cwe": cwe, "coarse": coarse_names[f2c[label_map[cwe]]],
                     "precision": r["precision"], "recall": r["recall"],
                     "f1": r["f1-score"], "support": int(r["support"])})
    pd.DataFrame(rows).to_csv(out_dir / "per_class.csv", index=False)

    cm = confusion_matrix(y, preds, labels=list(range(K)))
    np.save(out_dir / "confusion_matrix.npy", cm)
    plot_confusion(cm, class_names, out_dir / "confusion_matrix.png")
    return metrics


# ----------------------------- SVM baseline --------------------------------
def run_svm(train_df, test_df, K, seed):
    """TF-IDF (char n-grams) + LinearSVC. Returns (preds, decision_scores)."""
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                          min_df=3, max_features=50000, sublinear_tf=True)
    Xtr = vec.fit_transform(train_df["code"].fillna("").astype(str))
    Xte = vec.transform(test_df["code"].fillna("").astype(str))
    clf = LinearSVC(C=1.0, class_weight="balanced", random_state=seed)
    clf.fit(Xtr, train_df["label"].to_numpy())
    scores = clf.decision_function(Xte)
    if scores.ndim == 1:  # binary edge case -> expand to 2 columns
        scores = np.stack([-scores, scores], axis=1)
    # Map LinearSVC class order back to 0..K-1 dense columns.
    full = np.full((scores.shape[0], K), -1e9, dtype=float)
    for col, cls in enumerate(clf.classes_):
        full[:, int(cls)] = scores[:, col]
    preds = full.argmax(axis=1)
    return preds, full


# --------------------------- BiLSTM baseline -------------------------------
_TOK_RE = re.compile(r"[A-Za-z_]\w+|\d+|[^\sA-Za-z0-9_]")


def _tokenize(code: str) -> list[str]:
    return _TOK_RE.findall(code or "")


def _build_vocab(codes, max_vocab=30000):
    from collections import Counter
    c = Counter()
    for code in codes:
        c.update(_tokenize(str(code)))
    itos = ["<pad>", "<unk>"] + [w for w, _ in c.most_common(max_vocab)]
    stoi = {w: i for i, w in enumerate(itos)}
    return stoi


def _encode_codes(codes, stoi, max_len=400):
    out = []
    for code in codes:
        ids = [stoi.get(t, 1) for t in _tokenize(str(code))][:max_len]
        ids = ids + [0] * (max_len - len(ids))
        out.append(ids)
    return torch.tensor(out, dtype=torch.long)


class _BiLSTM(torch.nn.Module):
    def __init__(self, vocab, num_classes, emb=128, hid=256):
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, emb, padding_idx=0)
        self.lstm = torch.nn.LSTM(emb, hid, batch_first=True, bidirectional=True)
        self.head = torch.nn.Linear(2 * hid, num_classes)

    def forward(self, x):
        mask = (x != 0).unsqueeze(-1).float()
        h, _ = self.lstm(self.emb(x))
        pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-9)  # masked mean
        return self.head(pooled)


def run_bilstm(train_df, test_df, K, seed, epochs=10, batch_size=64, max_len=400):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stoi = _build_vocab(train_df["code"].tolist())
    Xtr = _encode_codes(train_df["code"].tolist(), stoi, max_len)
    Xte = _encode_codes(test_df["code"].tolist(), stoi, max_len)
    ytr = torch.tensor(train_df["label"].to_numpy(), dtype=torch.long)

    model = _BiLSTM(len(stoi), K).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    # Inverse-frequency class weights keep the rare CWEs from being ignored.
    counts = np.bincount(ytr.numpy(), minlength=K).astype(float)
    w = torch.tensor((counts.sum() / np.clip(counts, 1, None)), dtype=torch.float)
    w = (w / w.mean()).to(device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=w)

    n = Xtr.shape[0]
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n)
        total = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = Xtr[idx].to(device), ytr[idx].to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item()
        logger.info(f"[bilstm] epoch {ep}: loss={total / max(1, n // batch_size):.4f}")

    model.eval()
    scores = []
    with torch.no_grad():
        for i in range(0, Xte.shape[0], batch_size):
            xb = Xte[i:i + batch_size].to(device)
            scores.append(model(xb).cpu().numpy())
    scores = np.concatenate(scores, 0)
    return scores.argmax(axis=1), scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, type=Path)
    ap.add_argument("--out_dir",  required=True, type=Path)
    ap.add_argument("--model", choices=["svm", "bilstm"], default="svm")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--seed",  type=int, default=42)
    ap.add_argument("--epochs", type=int, default=10, help="bilstm only")
    args = ap.parse_args()

    eval_dir = args.out_dir / f"eval_{args.split}"
    setup_logger(eval_dir, name="baseline")
    set_seed(args.seed)

    label_map: dict[str, int] = load_json(args.data_dir / "label_map.json")
    inv = {v: k for k, v in label_map.items()}
    K = len(label_map)
    class_names = [inv[i] for i in range(K)]
    coarse_label_map = build_coarse_label_map(label_map)
    f2c = fine_to_coarse_index(label_map, coarse_label_map)
    coarse_names = [g for g, _ in sorted(coarse_label_map.items(), key=lambda kv: kv[1])]

    train_df = pd.read_parquet(args.data_dir / "train.parquet")
    test_df = pd.read_parquet(args.data_dir / f"{args.split}.parquet")
    y = test_df["label"].to_numpy()

    logger.info(f"Baseline={args.model}  K={K}  train={len(train_df)}  "
                f"{args.split}={len(test_df)}")
    if args.model == "svm":
        preds, scores = run_svm(train_df, test_df, K, args.seed)
    else:
        preds, scores = run_bilstm(train_df, test_df, K, args.seed, epochs=args.epochs)

    _save_outputs(eval_dir, y, preds, scores, class_names, f2c, coarse_names,
                  label_map, args.seed)
    logger.info(f"Baseline outputs written to {eval_dir}")


if __name__ == "__main__":
    main()
