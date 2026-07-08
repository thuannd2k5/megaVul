"""Fine-tune a code encoder for K-class CWE classification.

Reads a YAML config (see configs/) describing model, loss, optimisation and
data paths. Logs per-epoch macro-F1 on the validation split and saves the
checkpoint with the highest val macro-F1.

Beyond the flat baselines, two taxonomy-aware mechanisms are supported via
config flags (the paper's methodological contribution):

  * mtl  (M1): adds an auxiliary coarse-group head; the total objective is
               ``L_fine + mtl_lambda * L_coarse``.
  * hier (M2): replaces the flat fine loss with a hierarchy-aware soft-label
               loss (sibling smoothing). Stacks on top of the CB-Focal recipe.

Both reduce to the flat baseline when their flag is off, so ablations isolate
exactly one factor at a time. ``grad_accum_steps`` lets a 24 GB GPU keep the
effective batch size of the paper when a model+config does not fit at batch 16.
"""
from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path

import torch
from loguru import logger
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm

from src.cwe_hierarchy import (
    build_coarse_label_map,
    fine_to_coarse_index,
    sibling_indicator,
)
from src.dataset import CWEFunctionDataset, collate
from src.losses import build_hier_loss, build_loss, to_coarse_targets
from src.models import CWEClassifier, get_tokenizer
from src.samplers import build_weighted_sampler
from src.utils import load_json, load_yaml, save_json, set_seed, setup_logger
from sklearn.metrics import f1_score


# -------------------------- one epoch --------------------------------------
def train_one_epoch(
    model, loader, fine_loss_fn, coarse_loss_fn, fine_to_coarse, mtl_lambda,
    optimizer, scheduler, device, scaler, accum_steps=1,
):
    model.train()
    running, n_batches = 0.0, 0
    optimizer.zero_grad(set_to_none=True)
    n = len(loader)
    pbar = tqdm(loader, desc="train", leave=False)
    for step, batch in enumerate(pbar):
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attn      = batch["attention_mask"].to(device, non_blocking=True)
        labels    = batch["label"].to(device, non_blocking=True)
        # Mixed-precision is cheap insurance on modern GPUs.
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            if coarse_loss_fn is not None:
                fine_logits, coarse_logits = model.forward_both(
                    input_ids=input_ids, attention_mask=attn)
                coarse_labels = to_coarse_targets(labels, fine_to_coarse)
                loss = (fine_loss_fn(fine_logits, labels)
                        + mtl_lambda * coarse_loss_fn(coarse_logits, coarse_labels))
            else:
                logits = model(input_ids=input_ids, attention_mask=attn)
                loss = fine_loss_fn(logits, labels)
        # Scale for gradient accumulation so the effective batch matches accum*B.
        loss_to_back = loss / accum_steps
        if scaler is not None:
            scaler.scale(loss_to_back).backward()
        else:
            loss_to_back.backward()

        is_update = ((step + 1) % accum_steps == 0) or (step + 1 == n)
        if is_update:
            if scaler is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        running += loss.item()
        n_batches += 1
        pbar.set_postfix(loss=f"{loss.item():.4f}")
    return running / max(1, n_batches)


@torch.no_grad()
def evaluate_macro_f1(model, loader, device):
    """Validation macro-F1 on the FINE head (model selection metric)."""
    model.eval()
    preds, gold = [], []
    for batch in tqdm(loader, desc="val", leave=False):
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attn      = batch["attention_mask"].to(device, non_blocking=True)
        logits = model(input_ids=input_ids, attention_mask=attn)
        preds.extend(logits.argmax(dim=-1).cpu().tolist())
        gold.extend(batch["label"].tolist())
    return f1_score(gold, preds, average="macro", zero_division=0)


# -------------------------- main -------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--seed",   type=int, default=42)
    ap.add_argument("--out_dir", type=Path, default=None,
                    help="Override cfg['out_dir'] (used for per-seed runs).")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    out_dir = Path(args.out_dir) if args.out_dir is not None else Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_logger(out_dir, name="train")
    set_seed(args.seed)
    cfg["_seed"] = args.seed
    logger.info(f"Config:\n{cfg}")

    data_dir = Path(cfg["data_dir"])
    label_map: dict[str, int] = load_json(data_dir / "label_map.json")
    num_classes = len(label_map)
    logger.info(f"Num (fine) classes: {num_classes}")

    # ----- Taxonomy-aware structures (only when needed) --------------------
    use_mtl  = bool(cfg.get("mtl", False))
    use_hier = bool(cfg.get("hier", False))
    coarse_label_map = build_coarse_label_map(label_map)
    f2c = fine_to_coarse_index(label_map, coarse_label_map)
    num_coarse = len(coarse_label_map)
    if use_mtl:
        logger.info(f"MTL on: {num_coarse} coarse groups -> {coarse_label_map}")
    if use_hier:
        logger.info(f"Hierarchy-aware soft labels on (smoothing="
                    f"{cfg.get('hier_smoothing', 0.1)})")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = get_tokenizer(cfg["model"])
    model = CWEClassifier(
        cfg["model"], num_classes=num_classes, dropout=cfg.get("dropout", 0.1),
        num_coarse=(num_coarse if use_mtl else None),
    ).to(device)

    # ----- Datasets / loaders ----------------------------------------------
    tr_ds = CWEFunctionDataset(data_dir / "train.parquet", tokenizer,
                               max_length=cfg.get("max_length", 512))
    va_ds = CWEFunctionDataset(data_dir / "val.parquet",   tokenizer,
                               max_length=cfg.get("max_length", 512))

    counts = Counter(tr_ds.labels)
    class_counts = [counts.get(i, 0) for i in range(num_classes)]
    logger.info(f"Train per-class counts: {class_counts}")

    sampler = None
    if cfg.get("oversample", False):
        sampler = build_weighted_sampler(tr_ds.labels, class_counts)
        logger.info("Using WeightedRandomSampler for oversampling")

    tr_loader = DataLoader(
        tr_ds, batch_size=cfg["batch_size"], shuffle=(sampler is None),
        sampler=sampler, collate_fn=collate,
        num_workers=cfg.get("num_workers", 2), pin_memory=True,
    )
    va_loader = DataLoader(
        va_ds, batch_size=cfg["batch_size"], shuffle=False, collate_fn=collate,
        num_workers=cfg.get("num_workers", 2), pin_memory=True,
    )

    # ----- Losses ----------------------------------------------------------
    if use_hier:
        sib = sibling_indicator(label_map)  # K x K 0/1
        fine_loss_fn = build_hier_loss(
            sib, class_counts=class_counts, base=cfg["loss"],
            smoothing=cfg.get("hier_smoothing", 0.1),
            gamma=cfg.get("gamma", 2.0), beta=cfg.get("beta", 0.9999),
            device=device,
        ).to(device)
    else:
        fine_loss_fn = build_loss(
            cfg["loss"], class_counts=class_counts,
            gamma=cfg.get("gamma", 2.0), beta=cfg.get("beta", 0.9999),
            device=device,
        ).to(device)

    coarse_loss_fn = None
    f2c_tensor = None
    if use_mtl:
        # Coarse groups are far more balanced than fine CWEs; plain CE keeps the
        # auxiliary signal simple and avoids double-counting the imbalance fix.
        coarse_loss_fn = torch.nn.CrossEntropyLoss().to(device)
        f2c_tensor = torch.tensor(f2c, dtype=torch.long, device=device)
    mtl_lambda = float(cfg.get("mtl_lambda", 0.3))

    # ----- Optimiser / scheduler (accumulation-aware) ----------------------
    accum = max(1, int(cfg.get("grad_accum_steps", 1)))
    if accum > 1:
        logger.info(f"Gradient accumulation: {accum} steps "
                    f"(effective batch = {accum * cfg['batch_size']})")
    optimizer = AdamW(model.parameters(), lr=cfg["lr"],
                      weight_decay=cfg.get("weight_decay", 0.01))
    steps_per_epoch = math.ceil(len(tr_loader) / accum)
    total_steps = steps_per_epoch * cfg["epochs"]
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    # ----- Train -----------------------------------------------------------
    best_f1, patience_left = -1.0, cfg.get("early_stop_patience", 3)
    history = []
    for epoch in range(1, cfg["epochs"] + 1):
        tr_loss = train_one_epoch(
            model, tr_loader, fine_loss_fn, coarse_loss_fn, f2c_tensor,
            mtl_lambda, optimizer, scheduler, device, scaler, accum_steps=accum)
        val_f1 = evaluate_macro_f1(model, va_loader, device)
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_macro_f1": val_f1})
        logger.info(f"epoch={epoch}  train_loss={tr_loss:.4f}  val_macro_f1={val_f1:.4f}")
        if val_f1 > best_f1:
            best_f1 = val_f1
            patience_left = cfg.get("early_stop_patience", 3)
            torch.save({"model": model.state_dict(), "cfg": cfg,
                        "label_map": label_map,
                        "coarse_label_map": coarse_label_map,
                        "fine_to_coarse": f2c,
                        "epoch": epoch, "seed": args.seed, "val_macro_f1": val_f1},
                       out_dir / "best.pt")
            logger.info(f"  -> new best, checkpoint saved (val macro-F1={val_f1:.4f})")
        else:
            patience_left -= 1
            if patience_left <= 0:
                logger.info("Early stopping triggered.")
                break

    save_json({"best_val_macro_f1": best_f1, "seed": args.seed, "history": history},
              out_dir / "train_history.json")
    logger.info(f"Done. Best val macro-F1: {best_f1:.4f}")


if __name__ == "__main__":
    main()
