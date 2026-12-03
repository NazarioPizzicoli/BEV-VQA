#!/usr/bin/env python3
"""Scene-level held-out split of a nuScenes *train* file, for model selection.

The official val split is reserved for the final reported numbers; checkpoints are
selected on scenes held out from train. Splitting by scene (not by question or
sample) keeps consecutive, near-identical keyframes on the same side.

Reads <nuscenes-root>/<version>/sample.json and scene.json directly (no devkit needed).
Works on any unified JSON with a top-level "questions" or "descriptions" list.

Example:
    python scripts/make_scene_split.py \
        --input  $BEV_VQA_DATASETS_DIR/nuscenes_qa_train.json \
        --nuscenes-root /path/to/nuscenes --heldout-frac 0.05 --seed 42
    # writes nuscenes_qa_train_sub.json, nuscenes_qa_heldout.json and nuscenes_qa_split_scenes.json
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=str, required=True, help="Unified train JSON")
    parser.add_argument("--nuscenes-root", type=str, required=True)
    parser.add_argument("--version", type=str, default="v1.0-trainval")
    parser.add_argument("--heldout-frac", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scenes-file", type=str, default=None,
                        help="Reuse the held-out scene list of an earlier split (keeps datasets consistent)")
    args = parser.parse_args()

    meta = Path(args.nuscenes_root) / args.version
    with open(meta / "sample.json") as f:
        sample_to_scene = {s["token"]: s["scene_token"] for s in json.load(f)}
    with open(meta / "scene.json") as f:
        scene_name = {s["token"]: s["name"] for s in json.load(f)}

    in_path = Path(args.input)
    with open(in_path) as f:
        data = json.load(f)
    key = "questions" if "questions" in data else "descriptions"
    items = data[key]

    missing = [it["sample_token"] for it in items if it["sample_token"] not in sample_to_scene]
    if missing:
        raise SystemExit(f"{len(missing)} sample tokens are not in {meta / 'sample.json'} (e.g. {missing[0]})")

    scenes = sorted({sample_to_scene[it["sample_token"]] for it in items})
    if args.scenes_file:
        with open(args.scenes_file) as f:
            heldout = set(json.load(f)["heldout_scene_tokens"])
    else:
        rng = random.Random(args.seed)
        n_held = max(1, round(len(scenes) * args.heldout_frac))
        heldout = set(rng.sample(scenes, n_held))

    train_items = [it for it in items if sample_to_scene[it["sample_token"]] not in heldout]
    held_items = [it for it in items if sample_to_scene[it["sample_token"]] in heldout]

    stem = in_path.stem[:-len("_train")] if in_path.stem.endswith("_train") else in_path.stem
    out_train = in_path.with_name(f"{stem}_train_sub.json")
    out_held = in_path.with_name(f"{stem}_heldout.json")
    out_scenes = in_path.with_name(f"{stem}_split_scenes.json")

    for path, subset in ((out_train, train_items), (out_held, held_items)):
        with open(path, "w") as f:
            json.dump({**{k: v for k, v in data.items() if k != key}, key: subset}, f)
    with open(out_scenes, "w") as f:
        json.dump({
            "source": str(in_path), "seed": args.seed, "heldout_frac": args.heldout_frac,
            "heldout_scene_tokens": sorted(heldout),
            "heldout_scene_names": sorted(scene_name.get(s, s) for s in heldout),
        }, f, indent=2)

    def cats(xs):
        return dict(Counter(x.get("template_type", "-") for x in xs))

    print(f"scenes: {len(scenes)} total, {len(heldout & set(scenes))} held out")
    print(f"{out_train.name}: {len(train_items):,} items {cats(train_items)}")
    print(f"{out_held.name}: {len(held_items):,} items {cats(held_items)}")
    print(f"scene list: {out_scenes}")


if __name__ == "__main__":
    main()
