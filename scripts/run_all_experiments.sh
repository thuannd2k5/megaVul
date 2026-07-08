#!/usr/bin/env bash
# Full experiment grid for the Top-K-CWE taxonomy-aware study.
#
# Phased so a complete single-seed results table is available early, then the
# extra seeds and the taxonomy-aware contribution fill in. Tuned for ONE
# NVIDIA RTX 3090 (24 GB): batch 16 + fp16 fits the RoBERTa-family encoders and
# CodeT5; if a config OOMs, set grad_accum_steps: 2 and batch_size: 8 in its
# YAML (same effective batch).
#
# Per-seed outputs land in outputs/<config>_seed<seed>/ ; evaluation writes
# outputs/<config>_seed<seed>/eval_test/metrics.json. Use
# scripts/collect_results.py to aggregate mean +/- std across seeds.

set -euo pipefail
cd "$(dirname "$0")/.."

# Strongest encoder for the taxonomy-aware phase. Set to the encoder that wins
# Phase A/B on validation macro-F1 (default: unixcoder; switch to codet5 if it
# is stronger on your run).
ENCODER="${ENCODER:-unixcoder}"
SEEDS=(42 1 7)

if [[ ! -f data/processed/train.parquet ]]; then
    echo "[!] data/processed/train.parquet not found."
    echo "    Run: python -m src.data_prep --raw_path data/raw/megavul.json \\"
    echo "                                 --out_dir  data/processed \\"
    echo "                                 --min_samples 100 --top25_only"
    exit 1
fi

run_one () {            # $1 = config name (without .yaml), $2 = seed
    local cfg="$1" seed="$2" out="outputs/$1_seed$2"
    echo "============================================================"
    echo "[+] $cfg  (seed=$seed)  ->  $out"
    echo "============================================================"
    python -m src.train    --config "configs/${cfg}.yaml" --seed "$seed" --out_dir "$out"
    python -m src.evaluate --config "configs/${cfg}.yaml" --ckpt "$out/best.pt" \
                           --split test --out_dir "$out"
}

# ----- Phase A: imbalance core, single seed (pick the strongest encoder) ----
for c in codebert_ce codebert_focal unixcoder_ce unixcoder_focal codet5_ce codet5_focal; do
    run_one "$c" 42
done

# ----- Phase B: main candidates (CB-Focal + oversample), 3 seeds -------------
for c in unixcoder_cbfocal codet5_cbfocal; do
    for s in "${SEEDS[@]}"; do run_one "$c" "$s"; done
done

# ----- Phase C: taxonomy-aware contribution on $ENCODER, 3 seeds -------------
for c in "${ENCODER}_cbfocal_mtl" "${ENCODER}_cbfocal_hier" "${ENCODER}_cbfocal_mtl_hier"; do
    for s in "${SEEDS[@]}"; do run_one "$c" "$s"; done
done

# ----- Phase D: external baselines ------------------------------------------
python -m src.baselines --data_dir data/processed \
    --out_dir outputs/baseline_svm --model svm --seed 42
# Optional non-pretrained neural baseline (uncomment to include):
# python -m src.baselines --data_dir data/processed \
#     --out_dir outputs/baseline_bilstm --model bilstm --epochs 10 --seed 42

echo "[+] All experiments finished. Aggregate with:"
echo "    python scripts/collect_results.py --root outputs --out outputs/summary.csv"
