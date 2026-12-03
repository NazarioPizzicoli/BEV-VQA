#!/usr/bin/env bash
set -e
          
echo "========================================================================"
echo "  EVALUATION SOTA DRIVELM: 64 TOKENS (8x8 ISOTROPIC GRID)"
echo "========================================================================"
    
python scripts/evaluate_drivelm_nlg.py --checkpoint checkpoints/sota_drivelm_64tokens/best_model --arch-type multiscale_peak --pos-embed-type 2d_polar_metric --spatial-shape 8 8 --num-tokens 64 --num-samples 200 --report-path outputs/drivelm_64tokens_eval_report.json
