#!/usr/bin/env python3
"""Builds the per-sample spatial scene table used as chain-of-thought supervision.

Output: <out> = {"info": {...}, "scenes": {sample_token: [[class, x, y, status], ...]}}
with objects in the ego frame of each keyframe (x forward, y left, metres), within
+-range, with at least --min-points lidar+radar points, sorted by distance.
The text form is produced on the fly by bev_vqa.data.spatial_cot.format_scene, so CoT
variants (all / relevant / no coordinates / K) need no rebuild.

With --qa-json it also prints how long the targets would be (tokens) for that QA file.

Example:
    python scripts/build_spatial_cot.py --nuscenes-root ~/nuscenes \
        --out $BEV_VQA_DATASETS_DIR/spatial_scenes_v1.0-trainval.json \
        --qa-json $BEV_VQA_DATASETS_DIR/nuscenes_qa_val.json
"""

import argparse
import json
import statistics
from pathlib import Path

from bev_vqa.data.spatial_cot import compact_objects, format_scene, format_target
from bev_vqa.utils.nuscenes_gt import load_ego_frame_objects


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nuscenes-root", type=str, required=True)
    parser.add_argument("--version", type=str, default="v1.0-trainval")
    parser.add_argument("--gt-cache", type=str, default=None)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--range-m", type=float, default=50.0)
    parser.add_argument("--min-points", type=int, default=1)
    parser.add_argument("--qa-json", type=str, default=None, help="Optional: report target lengths for this QA file")
    parser.add_argument("--tokenizer", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--max-objects", type=int, default=20)
    args = parser.parse_args()

    gt = load_ego_frame_objects(args.nuscenes_root, args.version, args.gt_cache)
    scenes = {tok: compact_objects(rec["objects"], args.range_m, args.min_points) for tok, rec in gt.items()}
    n_obj = [len(v) for v in scenes.values()]
    info = {
        "version": args.version, "range_m": args.range_m, "min_points": args.min_points,
        "frame": "ego (LIDAR_TOP keyframe pose): x forward, y left, metres",
        "num_samples": len(scenes), "objects_per_sample_mean": round(statistics.mean(n_obj), 2),
        "objects_per_sample_median": statistics.median(n_obj),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"info": info, "scenes": scenes}, f)
    print(json.dumps(info, indent=2))

    if args.qa_json:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.tokenizer)
        with open(args.qa_json) as f:
            qs = json.load(f)["questions"][:2000]
        for mode in ("all", "relevant"):
            lens = []
            for q in qs:
                block = format_scene(scenes.get(q["sample_token"], []), q["question"], mode, args.max_objects)
                lens.append(len(tok(format_target(block, q["answer"])).input_ids))
            lens.sort()
            print(f"target tokens, mode={mode}, K={args.max_objects}: mean {statistics.mean(lens):.0f}, "
                  f"p50 {lens[len(lens) // 2]}, p95 {lens[int(0.95 * len(lens))]}, max {lens[-1]}")
        q = qs[0]
        print("\nExample\nQ:", q["question"])
        print(format_target(format_scene(scenes[q["sample_token"]], q["question"], "relevant", args.max_objects), q["answer"]))


if __name__ == "__main__":
    main()
