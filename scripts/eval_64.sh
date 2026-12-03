#!/usr/bin/env bash
set -e

echo "========================================================================"
echo "  EVALUATION SOTA NUSCENES-QA: 64 TOKENS (8x8 ISOTROPIC GRID)"
echo "========================================================================"

python scripts/evaluate_nuscenes_qa.py \
  --checkpoint checkpoints/sota_nuscenes_64tokens/best_model \
  --report-path outputs/nuscenes_qa_64tokens_fullval_report.json
