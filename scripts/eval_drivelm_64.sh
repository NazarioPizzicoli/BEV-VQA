#!/usr/bin/env bash
set -e
          
echo "========================================================================"
echo "  EVALUATION SOTA DRIVELM: 64 TOKENS (8x8 ISOTROPIC GRID)"
echo "========================================================================"
    
python scripts/evaluate_drivelm_nlg.py --checkpoint checkpoints/sota_drivelm_64tokens/best_model --num-samples 200 --report-path outputs/drivelm_64tokens_eval_report.json
