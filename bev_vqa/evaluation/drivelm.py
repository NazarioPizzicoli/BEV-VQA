"""DriveLM-nuScenes evaluation with ego-frame object tags (scripts/build_drivelm_ego.py).

Protocol:
- Every question of the split (optionally a seeded per-category subset, flagged).
- The answer is the text after the last "Answer:" marker (chain-of-thought models).
- BEV modes real / shuffle / blind on the same questions, as in NuScenes-QA.
- Metrics, per question type and overall:
    language: BLEU-4, ROUGE-L, CIDEr, METEOR (bev_vqa.training.metrics, keyword arguments)
    token_f1: SQuAD-style token F1 of normalised answers (cheap; used for model selection)
    tag F1:   the <cN,x,y> objects in the answer against those of the GT answer, matched
              within 2 m / 4 m (DriveLM's "match" score, in metres instead of pixels).
  The LLM-as-a-judge score is computed afterwards from the predictions file
  (scripts/judge_drivelm.py), so the judge model never shares the GPU with the VLM.
"""

import json
import logging
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence

import torch

from bev_vqa.data.dataset import normalize_answer

logger = logging.getLogger(__name__)

DRIVELM_CATEGORIES = ["perception", "prediction", "planning", "behavior"]
EGO_TAG_RE = re.compile(r"<(c\d+),(-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?)>")
TAG_THRESHOLDS = (2.0, 4.0)


def default_max_new_tokens(cot_mode: str) -> int:
    """DriveLM perception answers reach ~800 tokens (99th percentile ~300); a scene block adds ~200."""
    return 384 if cot_mode == "none" else 640


def token_f1(prediction: str, ground_truth: str) -> float:
    p = normalize_answer(prediction).split()
    g = normalize_answer(ground_truth).split()
    if not p or not g:
        return float(p == g)
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)


def ego_tags(text: str) -> List[tuple]:
    """(x, y) of every <cN,x,y> tag in a text."""
    return [(float(m.group(2)), float(m.group(3))) for m in EGO_TAG_RE.finditer(text)]


def match_points(pred: Sequence[tuple], gt: Sequence[tuple], threshold: float) -> int:
    """Greedy one-to-one matching of 2D points by distance; returns the number of matches."""
    cand = sorted((math.hypot(p[0] - g[0], p[1] - g[1]), i, j) for i, p in enumerate(pred) for j, g in enumerate(gt))
    used_p, used_g, n = set(), set(), 0
    for d, i, j in cand:
        if d > threshold:
            break
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            n += 1
    return n


def tag_scores(records: Sequence[Dict]) -> Dict:
    """Tag F1 over the questions whose GT answer names objects with coordinates."""
    out = {"num_questions": 0}
    tp, n_pred, n_gt = Counter(), 0, 0
    for r in records:
        gt = ego_tags(r["ground_truth"])
        if not gt:
            continue
        pred = ego_tags(r["prediction"])
        out["num_questions"] += 1
        n_pred += len(pred)
        n_gt += len(gt)
        for t in TAG_THRESHOLDS:
            tp[t] += match_points(pred, gt, t)
    for t in TAG_THRESHOLDS:
        p = tp[t] / n_pred if n_pred else 0.0
        r_ = tp[t] / n_gt if n_gt else 0.0
        out[f"@{t:g}m"] = {"precision": round(p, 4), "recall": round(r_, 4),
                           "f1": round(2 * p * r_ / (p + r_), 4) if p + r_ else 0.0}
    return out


def score_drivelm(records: Sequence[Dict], with_nlg: bool = True) -> Dict:
    """Per-category and overall metrics. Language metrics are in % (CIDEr as is)."""
    by_cat = defaultdict(list)
    for r in records:
        by_cat[r["category"]].append(r)
    cats = [c for c in DRIVELM_CATEGORIES if c in by_cat] + sorted(c for c in by_cat if c not in DRIVELM_CATEGORIES)

    def block(rs):
        res = {"n": len(rs), "token_f1": round(100 * sum(token_f1(r["prediction"], r["ground_truth"]) for r in rs) / max(len(rs), 1), 2)}
        if with_nlg:
            from bev_vqa.training.metrics import compute_nlg_metrics

            nlg = compute_nlg_metrics(predictions=[r["prediction"] for r in rs], references=[r["ground_truth"] for r in rs])
            res.update({k: round(float(nlg[k]), 3) for k in ("bleu_4", "rouge_l", "cider", "meteor") if k in nlg})
        res["tags"] = tag_scores(rs)
        return res

    per_cat = {c: block(by_cat[c]) for c in cats}
    overall = block(records)
    overall["token_f1_macro"] = round(sum(per_cat[c]["token_f1"] for c in cats) / max(len(cats), 1), 2)
    return {"overall": overall, "per_category": per_cat}


def evaluate_drivelm(args) -> Dict:
    """Generation in each BEV mode, metrics, JSON report plus a predictions file for the judge."""
    from bev_vqa.data.spatial_cot import system_prompt_for
    from bev_vqa.evaluation.cot_grounding import score_records
    from bev_vqa.evaluation.nuscenes_qa import ANSWER_MARKER, derangement_map, generate_answers, load_qa_data, select_subset
    from bev_vqa.models.vlm import BEVVLM

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BEVVLM.from_checkpoint(args.checkpoint, device=device, llm_name_or_path=getattr(args, "llm_path", None))
    tokenizer = model.tokenizer
    cot_mode = getattr(model.config, "cot_mode", "none")
    task = getattr(model.config, "task", "nuscenes_qa")
    if task != "drivelm":
        logger.warning(f"checkpoint was trained for task={task!r}; evaluating it with the DriveLM prompt anyway")
    system_prompt = system_prompt_for(cot_mode, "drivelm")
    max_new_tokens = args.max_new_tokens or default_max_new_tokens(cot_mode)
    scenes = None
    if cot_mode != "none" and getattr(args, "spatial_scenes", None):
        with open(args.spatial_scenes) as f:
            scenes = json.load(f)["scenes"]

    questions = load_qa_data(args.drivelm_json, Path(args.bev_dir))
    is_subset = bool(getattr(args, "subset_per_cat", 0))
    if is_subset:
        questions = select_subset(questions, args.subset_per_cat, args.seed)
        logger.warning(f"Quick-check subset: {len(questions)} questions. Not for reported numbers.")
    shuffle_map = derangement_map((q["sample_token"] for q in questions), seed=args.seed) if "shuffle" in args.modes else None

    results, all_records = {}, {}
    for mode in args.modes:
        t0 = time.time()
        records = generate_answers(
            model, tokenizer, questions, Path(args.bev_dir), device,
            bev_mode=mode, shuffle_map=shuffle_map, batch_size=args.batch_size,
            max_new_tokens=max_new_tokens, system_prompt=system_prompt, desc=f"DriveLM [{mode}]",
        )
        res = score_drivelm(records)
        res["seconds"] = round(time.time() - t0, 1)
        if scenes is not None:
            res["cot_grounding"] = score_records(records, scenes, cot_mode, model.config.cot_max_objects)
            res["answers_without_marker"] = sum(ANSWER_MARKER not in r["generated"] for r in records)
        results[mode] = res
        all_records[mode] = records
        o = res["overall"]
        logger.info(f"[{mode}] token F1 {o['token_f1']:.2f} | BLEU-4 {o.get('bleu_4', float('nan')):.2f} | "
                    f"ROUGE-L {o.get('rouge_l', float('nan')):.2f} | CIDEr {o.get('cider', float('nan')):.3f} | "
                    f"tag F1@2m {o['tags']['@2m']['f1']:.3f}")

    gaps = {}
    if "real" in results:
        for m in ("shuffle", "blind"):
            if m in results:
                gaps[f"real_minus_{m}"] = {
                    k: round(results["real"]["overall"][k] - results[m]["overall"][k], 3)
                    for k in ("token_f1", "bleu_4", "rouge_l", "cider", "meteor") if k in results[m]["overall"]
                }
                gaps[f"real_minus_{m}"]["tag_f1@2m"] = round(
                    results["real"]["overall"]["tags"]["@2m"]["f1"] - results[m]["overall"]["tags"]["@2m"]["f1"], 4)

    with open(Path(args.checkpoint) / "config.json") as f:
        model_config = json.load(f)
    report = {
        "benchmark": "drivelm_ego",
        "checkpoint": str(args.checkpoint),
        "model_config": model_config,
        "eval_json": str(args.drivelm_json),
        "num_questions": len(questions),
        "is_quick_subset": is_subset,
        "seed": args.seed,
        "cot_mode": cot_mode,
        "max_new_tokens": max_new_tokens,
        "results": results,
        "grounding_gaps": gaps,
    }
    report_path = Path(args.report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2))
    pred_path = report_path.with_suffix(".predictions.jsonl")
    with open(pred_path, "w") as f:
        for mode, records in all_records.items():
            for r in records:
                f.write(json.dumps({"mode": mode, **r}) + "\n")
    logger.info(f"Report: {report_path} | predictions: {pred_path}")
    return report
