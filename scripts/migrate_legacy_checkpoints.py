#!/usr/bin/env python3
"""Writes config.json into legacy checkpoints that were saved without one.

The projector architecture is recovered by trying every (arch_type, pos_embed_type)
combination and keeping the one whose state dict matches exactly (keys and shapes).
LoRA r/alpha/dropout/targets come from lora_adapters/adapter_config.json.
A checkpoint is skipped (and reported) if zero or several combinations match.

Usage:
    python scripts/migrate_legacy_checkpoints.py checkpoints/ [--llm Qwen/Qwen2.5-3B-Instruct] [--dry-run]
"""

import argparse
import json
from pathlib import Path

import torch

from bev_vqa.models.projector import ProjectorConfig, build_projector
from bev_vqa.models.vlm import CONFIG_FILENAME, BEVVLMConfig

ARCHS = ["multiscale_peak", "dual_pooling", "hybrid_sparse", "question_aware", "deeper_conv"]
POS_EMBEDS = ["1d_learned", "2d_cartesian_metric", "2d_polar_metric", "2d_separable_learned"]


def detect_projector(state_dict: dict, hidden_size: int) -> list:
    """Returns every ProjectorConfig whose parameters match state_dict exactly."""
    sd = dict(state_dict)
    shape = sd.pop("pool_shape_tensor", None)
    if shape is None:
        raise ValueError("projector.pt has no pool_shape_tensor; grid shape cannot be recovered")
    spatial_shape = tuple(int(x) for x in shape.tolist())
    matches = []
    for arch in ARCHS:
        for pe in POS_EMBEDS:
            cfg = ProjectorConfig(
                arch_type=arch, pos_embed_type=pe, spatial_shape=spatial_shape,
                num_tokens=spatial_shape[0] * spatial_shape[1], projector_output_size=hidden_size,
            )
            try:
                proj = build_projector(cfg)
                res = proj.load_state_dict(sd, strict=False)
            except (RuntimeError, ValueError):
                continue
            missing = [k for k in res.missing_keys if k != "pool_shape_tensor"]
            # deeper_conv rewrites pos_embed_type, so dedupe on the effective config
            if not missing and not res.unexpected_keys and cfg not in matches:
                matches.append(cfg)
    return matches


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=str, help="Directory searched recursively for projector.pt")
    parser.add_argument("--llm", type=str, default="Qwen/Qwen2.5-3B-Instruct", help="LLM the checkpoints were trained with")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    for proj_path in sorted(Path(args.root).rglob("projector.pt")):
        ckpt = proj_path.parent
        if (ckpt / CONFIG_FILENAME).exists():
            print(f"[skip] {ckpt}: already has {CONFIG_FILENAME}")
            continue
        lora_cfg_path = ckpt / "lora_adapters" / "adapter_config.json"
        if not lora_cfg_path.exists():
            print(f"[skip] {ckpt}: no lora_adapters/adapter_config.json")
            continue
        sd = torch.load(proj_path, map_location="cpu", weights_only=True)
        hidden = sd["mlp.2.weight"].shape[0]
        matches = detect_projector(sd, hidden)
        if len(matches) != 1:
            print(f"[skip] {ckpt}: {len(matches)} matching architectures {[(m.arch_type, m.pos_embed_type) for m in matches]}")
            continue
        with open(lora_cfg_path) as f:
            lora = json.load(f)
        config = BEVVLMConfig(
            llm_name_or_path=args.llm,
            projector_config=matches[0],
            lora_r=lora["r"],
            lora_alpha=lora["lora_alpha"],
            lora_dropout=lora.get("lora_dropout", 0.05),
            lora_target_modules=sorted(lora["target_modules"]),
        )
        print(f"[ok]   {ckpt}: {matches[0].arch_type} / {matches[0].pos_embed_type} / {matches[0].spatial_shape} / r{lora['r']} a{lora['lora_alpha']}")
        if not args.dry_run:
            with open(ckpt / CONFIG_FILENAME, "w") as f:
                json.dump(config.to_dict(), f, indent=2)


if __name__ == "__main__":
    main()
