#!/usr/bin/env python3
"""Phase-1 diagnosis: do the GaussianCar BEV features encode the objects of the scene?

Three checks, written to <out-dir>/probe_report.json plus overlay figures:

1. Grid orientation. The axis convention of features_fused is not documented, so the
   ego-frame GT grid (row = x forward, col = y left, +-range m) is tried under the 8
   flips/rotations of the square; the one whose linear "object centre in cell" probe
   reaches the highest val AUC is kept. Overlays let a human (and the GaussianCar
   author) confirm it.
2. Linear probes, trained on BEV train samples and tested on val samples (nuScenes
   train/val are scene-disjoint):
   - per-class occupancy of 2 m cells (logistic regression on the 128-d cell feature),
     AUC and AP, compared with a position-only prior (per-cell train frequency);
   - per-class object count in range (ridge on mean+max pooled features), R^2.
3. Projector collapse (optional, --checkpoint): do different scenes give different
   visual tokens, and how far is the all-zero map from real ones?

If the probes are near the prior, no LLM can read objects from these features and the
plan must change (other GaussianCar layer / resolution). If they are well above it while
the VLM's shuffle gap is ~0, the bottleneck is the projector/LLM interface or training.

Example (on the server):
    python scripts/probe_bev_features.py --nuscenes-root /path/to/nuscenes \
        --checkpoint checkpoints/sota_nuscenes_64tokens/best_model --out-dir outputs/probes
"""

import argparse
import json
import logging
import random
import types
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from bev_vqa.utils.io import get_default_paths, load_bev_features
from bev_vqa.utils.nuscenes_gt import DETECTION_CLASSES, load_ego_frame_objects

logger = logging.getLogger("probe")

TRANSFORMS = [(t, k) for t in (False, True) for k in range(4)]  # (transpose first?, rot90 k)


def transform_name(tk: Tuple[bool, int]) -> str:
    return f"{'transpose+' if tk[0] else ''}rot90x{tk[1]}"


def apply_transform(grid: torch.Tensor, tk: Tuple[bool, int]) -> torch.Tensor:
    """Applies one of the 8 square symmetries to the last two dims."""
    if tk[0]:
        grid = grid.transpose(-2, -1)
    return torch.rot90(grid, tk[1], dims=(-2, -1))


# ------------------------------------------------------------------------------ data

def list_tokens(bev_dir: Path, split: str) -> List[str]:
    d = bev_dir / split
    return sorted(p.stem for p in d.glob("*.pt")) if d.is_dir() else []


def gt_grids(objects: List[Dict], grid: int, rng_m: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """Base-convention occupancy [C, G, G] (object centre in cell) and counts [C] within range."""
    occ = torch.zeros((len(DETECTION_CLASSES), grid, grid))
    counts = torch.zeros(len(DETECTION_CLASSES))
    cell = 2 * rng_m / grid
    for o in objects:
        if o["class"] is None or abs(o["x"]) >= rng_m or abs(o["y"]) >= rng_m:
            continue
        c = DETECTION_CLASSES.index(o["class"])
        i, j = int((o["x"] + rng_m) / cell), int((o["y"] + rng_m) / cell)
        occ[c, i, j] = 1.0
        counts[c] += 1
    return occ, counts


def load_split(tokens, bev_dir, gt, pool, rng_m, keep_full=0):
    feats, globs, occs, counts, full = [], [], [], [], []
    for n, tok in enumerate(tokens):
        bev = load_bev_features(tok, bev_dir, "cpu")
        if bev is None:
            continue
        bev = bev[0].float()  # [128, H, W]
        if n < keep_full:
            full.append(bev.norm(dim=0))
        pooled = F.avg_pool2d(bev[None], pool)[0]
        feats.append(pooled.half())
        globs.append(torch.cat([bev.mean((1, 2)), bev.amax((1, 2))]))
        o, c = gt_grids(gt[tok]["objects"], pooled.shape[-1], rng_m)
        occs.append(o)
        counts.append(c)
        if (n + 1) % 250 == 0:
            logger.info(f"  loaded {n + 1}/{len(tokens)}")
    return torch.stack(feats), torch.stack(globs), torch.stack(occs), torch.stack(counts), full


# ------------------------------------------------------------------------------ metrics

def auc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    pos = labels.sum().item()
    neg = labels.numel() - pos
    if pos == 0 or neg == 0:
        return float("nan")
    ranks = torch.empty_like(scores, dtype=torch.float64)
    ranks[scores.argsort()] = torch.arange(1, scores.numel() + 1, dtype=torch.float64, device=scores.device)
    return float((ranks[labels.bool()].sum() - pos * (pos + 1) / 2) / (pos * neg))


def average_precision(scores: torch.Tensor, labels: torch.Tensor) -> float:
    if labels.sum() == 0:
        return float("nan")
    order = scores.argsort(descending=True)
    lab = labels[order].double()
    tp = lab.cumsum(0)
    precision = tp / torch.arange(1, lab.numel() + 1, device=lab.device)
    return float((precision * lab).sum() / lab.sum())


def fit_logistic(x: torch.Tensor, y: torch.Tensor, steps: int = 300, neg_ratio: int = 20, seed: int = 0) -> torch.nn.Linear:
    """Logistic regression on standardized inputs, positives kept, negatives subsampled."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    pos = torch.nonzero(y > 0.5).flatten()
    neg = torch.nonzero(y <= 0.5).flatten()
    n_neg = min(neg.numel(), max(neg_ratio * pos.numel(), 10_000))
    neg = neg[torch.randperm(neg.numel(), generator=g)[:n_neg].to(neg.device)]
    idx = torch.cat([pos, neg])
    xs, ys = x[idx], y[idx]
    lin = torch.nn.Linear(x.shape[1], 1).to(x.device)
    opt = torch.optim.Adam(lin.parameters(), lr=1e-2, weight_decay=1e-4)
    pw = torch.tensor([neg.numel() / max(pos.numel(), 1)], device=x.device)
    for _ in range(steps):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(lin(xs).squeeze(1), ys, pos_weight=pw)
        loss.backward()
        opt.step()
    return lin


def cells(feats: torch.Tensor) -> torch.Tensor:
    """[N, C, G, G] -> [N*G*G, C]"""
    return feats.permute(0, 2, 3, 1).reshape(-1, feats.shape[1])


def ridge_r2(xtr, ytr, xva, yva, lam=10.0) -> List[float]:
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
    a, b = (xtr - mu) / sd, (xva - mu) / sd
    a = torch.cat([a, torch.ones(a.shape[0], 1, device=a.device)], 1)
    b = torch.cat([b, torch.ones(b.shape[0], 1, device=b.device)], 1)
    w = torch.linalg.solve(a.T @ a + lam * torch.eye(a.shape[1], device=a.device), a.T @ ytr)
    pred = b @ w
    ss_res = ((yva - pred) ** 2).sum(0)
    ss_tot = ((yva - yva.mean(0)) ** 2).sum(0)
    return [float(1 - r / t) if t > 0 else float("nan") for r, t in zip(ss_res, ss_tot)]


# ------------------------------------------------------------------------------ main checks

def orientation_search(ftr, otr, fva, ova, device, n_tr=300, n_va=150) -> Tuple[Tuple[bool, int], Dict[str, float]]:
    """Picks the symmetry under which 'any object centre in cell' is best linearly decodable."""
    xtr = cells(ftr[:n_tr].float().to(device))
    xva = cells(fva[:n_va].float().to(device))
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
    xtr, xva = (xtr - mu) / sd, (xva - mu) / sd
    scores = {}
    for tk in TRANSFORMS:
        ytr = apply_transform(otr[:n_tr].amax(1), tk).reshape(-1).to(device)
        yva = apply_transform(ova[:n_va].amax(1), tk).reshape(-1).to(device)
        lin = fit_logistic(xtr, ytr, steps=200)
        with torch.no_grad():
            scores[transform_name(tk)] = auc(lin(xva).squeeze(1), yva)
        logger.info(f"  orientation {transform_name(tk):<18} AUC={scores[transform_name(tk)]:.3f}")
    best = max(TRANSFORMS, key=lambda tk: scores[transform_name(tk)])
    return best, scores


def occupancy_probes(ftr, otr, fva, ova, tk, device) -> Dict[str, Dict[str, float]]:
    xtr = cells(ftr.float().to(device))
    xva = cells(fva.float().to(device))
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
    xtr, xva = (xtr - mu) / sd, (xva - mu) / sd
    otr_t, ova_t = apply_transform(otr, tk), apply_transform(ova, tk)
    grid = otr.shape[-1]
    results = {}
    targets = [("any_object", otr_t.amax(1), ova_t.amax(1))] + [
        (cls, otr_t[:, c], ova_t[:, c]) for c, cls in enumerate(DETECTION_CLASSES)
    ]
    for name, ytr_g, yva_g in targets:
        ytr, yva = ytr_g.reshape(-1).to(device), yva_g.reshape(-1).to(device)
        prior = ytr_g.mean(0).reshape(-1).to(device)  # per-cell train frequency
        prior_scores = prior.repeat(yva_g.shape[0]) + 1e-9 * torch.rand(yva.numel(), device=device)
        lin = fit_logistic(xtr, ytr)
        with torch.no_grad():
            s = lin(xva).squeeze(1)
        results[name] = {
            "val_positives": int(yva.sum().item()),
            "auc": round(auc(s, yva), 4),
            "ap": round(average_precision(s, yva), 4),
            "prior_auc": round(auc(prior_scores, yva), 4),
            "prior_ap": round(average_precision(prior_scores, yva), 4),
        }
        logger.info(f"  occupancy {name:<22} AUC {results[name]['auc']:.3f} (prior {results[name]['prior_auc']:.3f})"
                    f"  AP {results[name]['ap']:.3f} (prior {results[name]['prior_ap']:.3f})  n+={results[name]['val_positives']}")
    assert grid == ova.shape[-1]
    return results


def projector_collapse(checkpoint: str, tokens: List[str], bev_dir: Path, device) -> Dict[str, float]:
    from bev_vqa.models.projector import build_projector
    from bev_vqa.models.vlm import BEVVLM, BEVVLMConfig

    with open(Path(checkpoint) / "config.json") as f:
        cfg = BEVVLMConfig.from_dict(json.load(f))
    holder = types.SimpleNamespace(projector=build_projector(cfg.projector_config))
    BEVVLM.load_projector(holder, str(Path(checkpoint) / "projector.pt"), strict=True)
    proj = holder.projector.to(device).eval()

    outs = []
    with torch.no_grad():
        for tok in tokens:
            bev = load_bev_features(tok, bev_dir, device)
            outs.append(proj(bev.float())[0])
        zero = proj(torch.zeros_like(bev, dtype=torch.float32))[0]
    z = torch.stack(outs)  # [M, N, D]
    flat = F.normalize(z.reshape(z.shape[0], -1), dim=1)
    cos = flat @ flat.T
    m = cos.shape[0]
    off_diag = (cos.sum() - cos.diag().sum()) / (m * (m - 1))
    mean = z.mean(0)
    rel_std = (z.std(0).norm(dim=-1) / mean.norm(dim=-1).clamp_min(1e-6)).mean()
    dist_real = (z - mean).norm(dim=(1, 2)).mean()
    dist_zero = (zero - mean).norm()
    return {
        "checkpoint": checkpoint,
        "num_scenes": m,
        "mean_pairwise_cosine_between_scenes": round(float(off_diag), 4),
        "mean_relative_token_std_across_scenes": round(float(rel_std), 4),
        "mean_distance_real_to_centroid": round(float(dist_real), 3),
        "distance_zero_bev_to_centroid": round(float(dist_zero), 3),
    }


def save_overlays(full_maps, tokens, gt, tk, rng_m, out_dir: Path) -> List[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = []
    for fmap, tok in zip(full_maps, tokens):
        res = fmap.shape[-1]
        cell = 2 * rng_m / res
        mask = torch.zeros((len(DETECTION_CLASSES), res, res))
        for o in gt[tok]["objects"]:
            if o["class"] and abs(o["x"]) < rng_m and abs(o["y"]) < rng_m:
                mask[DETECTION_CLASSES.index(o["class"]), int((o["x"] + rng_m) / cell), int((o["y"] + rng_m) / cell)] = 1
        mask = apply_transform(mask, tk)
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(fmap.numpy(), cmap="gray")
        for c, cls in enumerate(DETECTION_CLASSES):
            ys, xs = torch.nonzero(mask[c], as_tuple=True)
            if len(xs):
                ax.scatter(xs.numpy(), ys.numpy(), s=12, label=cls)
        ax.scatter([res / 2], [res / 2], marker="*", s=120, c="red", label="ego (assumed centre)")
        ax.set_title(f"{tok[:8]}  feature norm + GT centres ({transform_name(tk)})")
        ax.legend(fontsize=6, loc="upper right")
        p = out_dir / f"overlay_{tok[:8]}.png"
        fig.savefig(p, dpi=120, bbox_inches="tight")
        plt.close(fig)
        paths.append(str(p))
    return paths


def main() -> None:
    paths = get_default_paths()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nuscenes-root", type=str, required=True)
    parser.add_argument("--version", type=str, default="v1.0-trainval")
    parser.add_argument("--gt-cache", type=str, default=None, help="Where to cache the parsed GT (default: inside nuscenes-root)")
    parser.add_argument("--bev-dir", type=str, default=paths["bev_dir"])
    parser.add_argument("--range-m", type=float, default=50.0, help="Assumed half-extent of the BEV map in metres")
    parser.add_argument("--pool", type=int, default=4, help="Average-pool factor: 4 on a 200 grid = 2 m cells")
    parser.add_argument("--num-train", type=int, default=1500)
    parser.add_argument("--num-val", type=int, default=750)
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional checkpoint for the projector collapse check")
    parser.add_argument("--collapse-samples", type=int, default=64)
    parser.add_argument("--num-overlays", type=int, default=6)
    parser.add_argument("--out-dir", type=str, default="outputs/probes")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bev_dir = Path(args.bev_dir)

    gt = load_ego_frame_objects(args.nuscenes_root, args.version, args.gt_cache)
    rng = random.Random(args.seed)
    tr_tokens = [t for t in list_tokens(bev_dir, "train") if t in gt]
    va_tokens = [t for t in list_tokens(bev_dir, "val") if t in gt]
    logger.info(f"BEV maps with GT: train {len(tr_tokens)}, val {len(va_tokens)}")
    tr_scenes = {gt[t]["scene_token"] for t in tr_tokens}
    overlap = sum(gt[t]["scene_token"] in tr_scenes for t in va_tokens)
    tr_tokens = rng.sample(tr_tokens, min(args.num_train, len(tr_tokens)))
    va_tokens = rng.sample(va_tokens, min(args.num_val, len(va_tokens)))

    logger.info("Loading train features ...")
    ftr, gtr, otr, ctr, _ = load_split(tr_tokens, bev_dir, gt, args.pool, args.range_m)
    logger.info("Loading val features ...")
    fva, gva, ova, cva, full = load_split(va_tokens, bev_dir, gt, args.pool, args.range_m, keep_full=args.num_overlays)

    logger.info("1) Orientation search")
    best_tk, orient_scores = orientation_search(ftr, otr, fva, ova, device)
    logger.info(f"   best: {transform_name(best_tk)}")

    logger.info("2a) Occupancy probes (2 m cells)")
    occ = occupancy_probes(ftr, otr, fva, ova, best_tk, device)

    logger.info("2b) Count probes (ridge on global mean+max features)")
    r2 = ridge_r2(gtr.to(device), ctr.to(device), gva.to(device), cva.to(device))
    count_r2 = {cls: round(v, 4) for cls, v in zip(DETECTION_CLASSES, r2)}
    logger.info(f"   R^2: {count_r2}")

    collapse = None
    if args.checkpoint:
        logger.info("3) Projector collapse check")
        collapse = projector_collapse(args.checkpoint, va_tokens[:args.collapse_samples], bev_dir, device)
        logger.info(f"   {collapse}")

    overlays = save_overlays(full, va_tokens[:len(full)], gt, best_tk, args.range_m, out_dir)

    report = {
        "bev_dir": str(bev_dir),
        "num_train_samples": int(ftr.shape[0]),
        "num_val_samples": int(fva.shape[0]),
        "val_samples_in_train_scenes": overlap,
        "assumed_range_m": args.range_m,
        "cell_size_m": 2 * args.range_m / ftr.shape[-1],
        "orientation": {"best": transform_name(best_tk), "auc_by_transform": orient_scores},
        "occupancy_probes": occ,
        "count_probe_r2": count_r2,
        "projector_collapse": collapse,
        "overlays": overlays,
        "seed": args.seed,
    }
    with open(out_dir / "probe_report.json", "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"Report: {out_dir / 'probe_report.json'}")


if __name__ == "__main__":
    main()
