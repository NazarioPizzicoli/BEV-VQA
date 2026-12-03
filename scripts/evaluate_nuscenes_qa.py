#!/usr/bin/env python3
"""NuScenes-QA evaluation: full split, exact match, real / shuffled / blind BEV.

The model architecture is read from <checkpoint>/config.json. Old checkpoints without
it can be fixed with scripts/migrate_legacy_checkpoints.py.

Example:
    python scripts/evaluate_nuscenes_qa.py --checkpoint checkpoints/sota_nuscenes_64tokens/best_model
    python scripts/evaluate_nuscenes_qa.py --checkpoint <dir> --subset-per-cat 20 --modes real shuffle   # quick check
"""

import argparse
import logging

from bev_vqa.evaluation.nuscenes_qa import BEV_MODES, evaluate_nuscenes_qa
from bev_vqa.utils.io import get_default_paths

_PATHS = get_default_paths()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint dir with config.json, projector.pt, lora_adapters/")
    parser.add_argument("--nuscenes-val-json", type=str, default=_PATHS["nuscenes_qa_val"])
    parser.add_argument("--bev-dir", type=str, default=_PATHS["bev_dir"])
    parser.add_argument("--llm-path", type=str, default=None, help="Override the LLM location stored in config.json")
    parser.add_argument("--modes", nargs="+", default=list(BEV_MODES), choices=BEV_MODES)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=None,
                        help="Default: 16 for answer-only models, 320 for chain-of-thought models (from config.json)")
    parser.add_argument("--spatial-scenes", type=str, default=_PATHS["spatial_scenes"],
                        help="GT scene table, to score the scene blocks of chain-of-thought models")
    parser.add_argument("--subset-per-cat", type=int, default=0, help="0 = all questions; >0 = quick seeded subset")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report-path", type=str, default="outputs/nuscenes_qa_eval_report.json")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    evaluate_nuscenes_qa(args)


if __name__ == "__main__":
    main()
