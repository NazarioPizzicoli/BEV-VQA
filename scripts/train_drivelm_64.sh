#!/usr/bin/env bash
set -e

echo "========================================================================"
echo "  TRAINING SOTA DRIVELM: 64 TOKENS (8x8 ISOTROPIC GRID)"
echo "========================================================================"

WORKSPACE_DIR="${WORKSPACE_DIR:-/home/nazario.pizzicoli/workspace}"
DATA_DIR="${DATA_DIR:-/home/nazario.pizzicoli/data}"

TRAIN_JSON="${DATA_DIR}/vqa_datasets/unified/drivelm_train.json"
VAL_JSON="${DATA_DIR}/vqa_datasets/unified/drivelm_val.json"
BEV_DIR="${DATA_DIR}/dataset/bev_features"

python scripts/train_sota_drivelm_v2.py \
  --train-json "${TRAIN_JSON}" \
  --val-json "${VAL_JSON}" \
  --bev-dir "${BEV_DIR}" \
  --arch-type multiscale_peak \
  --pos-embed-type 2d_polar_metric \
  --spatial-shape 8 8 \
  --num-tokens 64 \
  --batch-size 4 \
  --grad-accum 4 \
  --output-dir checkpoints/sota_drivelm_64tokens \
  --report-path outputs/sota_drivelm_64tokens_report.json
