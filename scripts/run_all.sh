#!/usr/bin/env bash
set -euo pipefail

# Train all three models and evaluate targeted FGSM at six SNR levels.
# Override any variable from the shell, e.g. EPOCHS=250 bash scripts/run_all.sh

source configs/cifar10_default.env

python -m vdp_cifar10.train \
  --model-type regular \
  --run-name regular_cnn \
  --data-dir "$DATA_DIR" \
  --out-dir "$OUT_DIR" \
  --download \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  --lr "$LR_REGULAR"

python -m vdp_cifar10.train \
  --model-type vdp_full \
  --run-name vdp_full_cnn \
  --data-dir "$DATA_DIR" \
  --out-dir "$OUT_DIR" \
  --download \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  --lr "$LR_VDP" \
  --nll-weight 0.01 \
  --kl-weight 1.0

python -m vdp_cifar10.train \
  --model-type vdp_head \
  --run-name vdp_head_only_cnn \
  --data-dir "$DATA_DIR" \
  --out-dir "$OUT_DIR" \
  --download \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  --lr "$LR_VDP" \
  --nll-weight 0.01 \
  --kl-weight 1.0

python -m vdp_cifar10.eval_attack_snr \
  --data-dir "$DATA_DIR" \
  --out-csv "$RESULTS_DIR/fgsm_snr_results.csv" \
  --batch-size "$BATCH_SIZE" \
  --targeted \
  --target-class "$TARGET_CLASS" \
  --snr-db $SNR_LEVELS \
  --checkpoints \
    regular="$OUT_DIR/regular_cnn/checkpoints/best.pt" \
    vdp_full="$OUT_DIR/vdp_full_cnn/checkpoints/best.pt" \
    vdp_head="$OUT_DIR/vdp_head_only_cnn/checkpoints/best.pt"

python -m vdp_cifar10.plot_results \
  --csv "$RESULTS_DIR/fgsm_snr_results.csv" \
  --out-dir "$RESULTS_DIR/plots"
