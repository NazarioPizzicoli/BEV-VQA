#!/usr/bin/env python3
"""Builds DriveLM-nuScenes with ego-frame object tags, in the unified QA format.

Reads the official ``v1_1_train_nus.json`` (HuggingFace OpenDriveLab/DriveLM, gated),
matches every camera tag to a nuScenes 3D box (bev_vqa/data/drivelm_ego.py) and writes
``drivelm_ego_{train,val}.json``. The split follows an existing unified split file
(by default drivelm_val.json: its sample tokens form the val split), so results stay
comparable with earlier runs. Each question keeps the original text in metadata.

    python scripts/build_drivelm_ego.py --drivelm-json <raw>/v1_1_train_nus.json \
        --nuscenes-root ~/nuscenes --out-dir <unified>
"""

import argparse
import collections
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bev_vqa.data.drivelm_ego import TAG_RE, load_camera_calibration, match_tag, rewrite_text  # noqa: E402
from bev_vqa.utils.nuscenes_gt import load_ego_frame_objects  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("build_drivelm_ego")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--drivelm-json", required=True, help="official v1_1_train_nus.json")
    p.add_argument("--nuscenes-root", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--val-split-json", default=None, help="unified file whose sample tokens form val (default <out-dir>/drivelm_val.json)")
    p.add_argument("--min-iou", type=float, default=0.5)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    with open(args.drivelm_json) as f:
        raw = json.load(f)
    frames = {ft: (scene_token, fr) for scene_token, s in raw.items() for ft, fr in s["key_frames"].items()}
    val_json = Path(args.val_split_json or out_dir / "drivelm_val.json")
    with open(val_json) as f:
        val_tokens = {q["sample_token"] for q in json.load(f)["questions"]}
    logger.info(f"{len(frames)} frames; {len(val_tokens & set(frames))} in the val split from {val_json.name}")

    objects = load_ego_frame_objects(args.nuscenes_root)
    cams = load_camera_calibration(args.nuscenes_root, frames)

    stats = collections.Counter()
    by_category = collections.defaultdict(collections.Counter)
    tag_maps = {}
    questions = {"train": [], "val": []}
    for ft, (scene_token, fr) in frames.items():
        matches = {}
        for tag, info in fr["key_object_infos"].items():
            m = TAG_RE.fullmatch(tag)
            if m is None:
                stats["malformed_tag"] += 1
                continue
            r = match_tag(info, m.group(2), objects[ft], cams.get(ft, {}), args.min_iou)
            matches[tag] = r
            by_category[r["category"]]["matched" if r["matched"] else "unmatched"] += 1
        tag_maps[ft] = matches
        split = "val" if ft in val_tokens else "train"
        for qtype, qas in fr["QA"].items():
            for i, qa in enumerate(qas):
                q, unk_q = rewrite_text(qa["Q"], matches)
                a, unk_a = rewrite_text(qa["A"], matches)
                stats["tags_not_in_key_objects"] += unk_q + unk_a
                stats["tags_in_text"] += len(TAG_RE.findall(qa["Q"] + qa["A"]))
                questions[split].append({
                    "sample_token": ft,
                    "question": q,
                    "answer": a,
                    "template_type": qtype,
                    "source_dataset": "drivelm_ego",
                    "split": split,
                    "metadata": {"scene_token": scene_token, "qa_index": i, "question_raw": qa["Q"], "answer_raw": qa["A"]},
                })

    out_dir.mkdir(parents=True, exist_ok=True)
    for split, qs in questions.items():
        path = out_dir / f"drivelm_ego_{split}.json"
        info = {
            "dataset": "drivelm_ego", "split": split, "num_questions": len(qs),
            "unique_samples": len({q["sample_token"] for q in qs}),
            "type_distribution": dict(collections.Counter(q["template_type"] for q in qs)),
            "source": Path(args.drivelm_json).name, "min_iou": args.min_iou,
            "tag_format": "<cN,x,y>: ego frame of the keyframe, x forward, y left, metres, 0.5 m steps; "
                          "<cN,CAM_X> when no nuScenes box matches (traffic elements)",
        }
        with open(path, "w") as f:
            json.dump({"info": info, "questions": qs}, f)
        logger.info(f"wrote {path}: {len(qs):,} questions, {info['unique_samples']} frames")
    with open(out_dir / "drivelm_ego_tag_matches.json", "w") as f:
        json.dump(tag_maps, f)

    report = {cat: dict(c, rate=round(c["matched"] / max(1, sum(c.values())), 4)) for cat, c in by_category.items()}
    logger.info(f"tag matching (IoU >= {args.min_iou}): {json.dumps(report)}")
    logger.info(f"text stats: {dict(stats)}")


if __name__ == "__main__":
    main()
