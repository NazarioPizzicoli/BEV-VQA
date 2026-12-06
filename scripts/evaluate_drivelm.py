#!/usr/bin/env python3
"""DriveLM-nuScenes (ego-frame tags) evaluation: real / shuffle / blind BEV.

    python scripts/evaluate_drivelm.py --checkpoint checkpoints/<run>/best_model \
        --report-path outputs/drivelm/<run>.json
    python scripts/judge_drivelm.py --report-path outputs/drivelm/<run>.json   # LLM judge afterwards
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bev_vqa.evaluation.drivelm import evaluate_drivelm  # noqa: E402
from bev_vqa.evaluation.nuscenes_qa import BEV_MODES  # noqa: E402
from bev_vqa.utils.io import get_default_paths  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
_PATHS = get_default_paths()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--drivelm-json", default=_PATHS["drivelm_ego_val"])
    p.add_argument("--bev-dir", default=_PATHS["bev_dir"])
    p.add_argument("--spatial-scenes", default=_PATHS["spatial_scenes"])
    p.add_argument("--llm-path", default=None)
    p.add_argument("--modes", nargs="+", default=list(BEV_MODES), choices=BEV_MODES)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=None, help="default: 384 answer-only, 640 with chain-of-thought")
    p.add_argument("--subset-per-cat", type=int, default=0, help="0 = all questions; >0 = quick seeded subset")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--report-path", default="outputs/drivelm/eval_report.json")
    evaluate_drivelm(p.parse_args())


if __name__ == "__main__":
    main()
