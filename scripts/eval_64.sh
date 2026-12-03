#!/usr/bin/env bash
set -e

echo "========================================================================"
echo "  EVALUATION SOTA NUSCENES-QA: 64 TOKENS (8x8 ISOTROPIC GRID)"
echo "========================================================================"

python scripts/evaluate_nuscenes_qa.py \
  --checkpoint checkpoints/sota_nuscenes_64tokens/best_model \
  --arch-type multiscale_peak \
  --pos-embed-type 2d_polar_metric \
  --spatial-shape 8 8 \
  --num-tokens 64 \
  --balanced-samples-per-cat 20 \
  --report-path outputs/nuscenes_qa_64tokens_eval_report.json
