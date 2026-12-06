"""NuScenes-QA evaluation.

Protocol (paper-grade):
- Every question of the given split is evaluated (optionally a seeded per-category
  subset for quick checks; such runs are flagged in the report).
- Exact match after normalize_answer. If the model emits a reasoning trace, the
  answer is the text after the last "Answer:" marker.
- BEV modes, each run over the same questions:
    real    : the question's own BEV map
    shuffle : the BEV map of a different sample (seeded derangement over samples)
    blind   : an all-zero BEV map
  Grounding gaps (real - shuffle, real - blind) measure how much the answers depend
  on the map rather than on language priors.
- The model is rebuilt from the checkpoint's config.json and loaded strictly.
"""

import json
import logging
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from tqdm import tqdm

from bev_vqa.constants import VQA_SYSTEM_PROMPT, Colors
from bev_vqa.data.dataset import build_chat_prompt, normalize_answer
from bev_vqa.utils.io import load_bev_features

logger = logging.getLogger(__name__)

CATEGORIES = ["exist", "count", "object", "status", "comparison"]
BEV_MODES = ("real", "shuffle", "blind")
ANSWER_MARKER = "Answer:"

# Full NuScenes-QA val accuracy (%) as reported in GridDriver (arXiv:2611.21924, Table IV).
# Columns there: Ext., Obj., Sts., Cnt., Cmp., Acc.
PUBLISHED_BASELINES = {
    "OpenDriveVLA-0.5B": {"overall": 58.4, "exist": 83.9, "object": 50.2, "status": 57.0, "count": 22.0, "comparison": 68.4},
    "OpenDriveVLA-3B": {"overall": 58.5, "exist": 84.0, "object": 50.3, "status": 56.9, "count": 22.3, "comparison": 68.5},
    "DriveIK-0.5B": {"overall": 56.4, "exist": 83.7, "object": 47.1, "status": 52.8, "count": 19.5, "comparison": 67.3},
    "DrivePI": {"overall": 60.7, "exist": 85.3, "object": 57.5, "status": 59.1, "count": 22.4, "comparison": 68.3},
    "GridDriver": {"overall": 57.6, "exist": 83.3, "object": 51.4, "status": 54.6, "count": 20.6, "comparison": 66.9},
}
BASELINE_SOURCE = "GridDriver, arXiv:2611.21924, Table IV (full nuScenes-QA val, 83,337 questions)"


# ----------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------

def load_qa_data(json_path: str, bev_dir: Path) -> List[Dict]:
    """Loads NuScenes-QA questions whose BEV map exists under bev_dir/{val,train} or bev_dir.

    Questions without a BEV map are dropped and their number is logged, because the
    reported accuracy must state on how many questions it was computed.
    """
    with open(json_path) as f:
        data = json.load(f).get("questions", [])

    bev_dir = Path(bev_dir)
    available = set()
    for d in (bev_dir / "val", bev_dir / "train", bev_dir):
        if d.is_dir():
            available.update(p.stem for p in d.glob("*.pt"))

    valid = [q for q in data if q.get("sample_token") in available]
    logger.info(f"{Path(json_path).name}: {len(valid):,} / {len(data):,} questions have a BEV map.")
    return valid


def select_subset(questions: List[Dict], per_category: int, seed: int) -> List[Dict]:
    """Seeded per-category subset, for quick checks only (not for reported numbers)."""
    rng = random.Random(seed)
    by_cat = defaultdict(list)
    for q in questions:
        by_cat[q.get("template_type", "unknown")].append(q)
    subset = []
    # NuScenes-QA categories first, in their fixed order (keeps earlier subsets identical), then any others.
    for cat in [c for c in CATEGORIES if c in by_cat] + sorted(c for c in by_cat if c not in CATEGORIES):
        pool = by_cat.get(cat, [])
        subset.extend(rng.sample(pool, min(per_category, len(pool))))
    return subset


def derangement_map(sample_tokens: Iterable[str], seed: int) -> Dict[str, str]:
    """Maps every sample token to a different sample token (no fixed points).

    All questions of one sample receive the same foreign map, so the shuffle test
    replaces the scene, not individual questions.
    """
    tokens = sorted(set(sample_tokens))
    if len(tokens) < 2:
        raise ValueError("Shuffle test needs at least two distinct samples.")
    rng = random.Random(seed)
    perm = tokens[:]
    rng.shuffle(perm)
    # Cyclic shift of a random permutation is a derangement.
    return {perm[i]: perm[(i + 1) % len(perm)] for i in range(len(perm))}


# ----------------------------------------------------------------------------------------
# Answer handling
# ----------------------------------------------------------------------------------------

def default_max_new_tokens(cot_mode: str) -> int:
    """Answer-only models need a few tokens; a scene block of 20 objects needs ~200."""
    return 16 if cot_mode == "none" else 320


def extract_answer(generated: str) -> str:
    """Returns the final answer: text after the last 'Answer:' marker, else the whole text."""
    if ANSWER_MARKER in generated:
        generated = generated.rsplit(ANSWER_MARKER, 1)[1]
    return generated.strip()


def is_correct(prediction: str, ground_truth: str) -> bool:
    """Exact match after normalization (lowercase, no punctuation/articles)."""
    return normalize_answer(prediction) == normalize_answer(ground_truth)


def accuracy_table(records: Sequence[Dict]) -> Tuple[float, Dict[str, float], Dict[str, int]]:
    """Overall (micro) accuracy, per-category accuracy and per-category counts, in %."""
    correct, cat_correct, cat_total = 0, defaultdict(int), defaultdict(int)
    for r in records:
        correct += int(r["correct"])
        cat_correct[r["category"]] += int(r["correct"])
        cat_total[r["category"]] += 1
    overall = round(100.0 * correct / max(len(records), 1), 2)
    per_cat = {c: round(100.0 * cat_correct[c] / cat_total[c], 2) for c in cat_total}
    return overall, per_cat, dict(cat_total)


# ----------------------------------------------------------------------------------------
# Generation
# ----------------------------------------------------------------------------------------

class _BEVCache:
    """Tiny LRU-free cache: questions are sorted by sample, so one entry per sample suffices."""

    def __init__(self, bev_dir: Path) -> None:
        self.bev_dir = bev_dir
        self.token: Optional[str] = None
        self.tensor: Optional[torch.Tensor] = None

    def get(self, token: str) -> torch.Tensor:
        if token != self.token:
            bev = load_bev_features(token, self.bev_dir, "cpu")
            if bev is None:
                raise FileNotFoundError(f"BEV map not found for sample {token} under {self.bev_dir}")
            self.token, self.tensor = token, bev[0]
        return self.tensor


@torch.no_grad()
def generate_answers(
    model,
    tokenizer,
    questions: List[Dict],
    bev_dir: Path,
    device: torch.device,
    bev_mode: str = "real",
    shuffle_map: Optional[Dict[str, str]] = None,
    batch_size: int = 32,
    max_new_tokens: int = 16,
    system_prompt: str = VQA_SYSTEM_PROMPT,
    desc: str = "Eval",
) -> List[Dict]:
    """Greedy batched generation; returns one record per question (same order as input)."""
    if bev_mode not in BEV_MODES:
        raise ValueError(f"bev_mode must be one of {BEV_MODES}")
    if bev_mode == "shuffle" and shuffle_map is None:
        raise ValueError("bev_mode='shuffle' needs shuffle_map")

    model.eval()
    num_tokens = model.config.projector_config.num_tokens
    proj_dtype = next(model.projector.parameters()).dtype
    cache = _BEVCache(Path(bev_dir))
    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    order = sorted(range(len(questions)), key=lambda i: questions[i]["sample_token"])
    records: List[Optional[Dict]] = [None] * len(questions)
    try:
        for start in tqdm(range(0, len(order), batch_size), desc=desc, dynamic_ncols=True):
            idx = order[start:start + batch_size]
            items = [questions[i] for i in idx]
            prompts = [build_chat_prompt(tokenizer, system_prompt, it["question"], num_tokens) for it in items]
            enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)

            if bev_mode == "blind":
                bev = torch.zeros((len(items), 128, 200, 200), dtype=proj_dtype, device=device)
            else:
                src = [it["sample_token"] if bev_mode == "real" else shuffle_map[it["sample_token"]] for it in items]
                bev = torch.stack([cache.get(t) for t in src]).to(device=device, dtype=proj_dtype)

            out = model.generate(
                bev=bev,
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            texts = tokenizer.batch_decode(out, skip_special_tokens=True)
            for i, it, text in zip(idx, items, texts):
                pred = extract_answer(text)
                records[i] = {
                    "sample_token": it["sample_token"],
                    "category": it.get("template_type", "unknown"),
                    "question": it["question"],
                    "ground_truth": it["answer"],
                    "generated": text.strip(),
                    "prediction": pred,
                    "correct": is_correct(pred, it["answer"]),
                }
    finally:
        tokenizer.padding_side = prev_side
    return records  # type: ignore[return-value]


# ----------------------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------------------

def print_nuscenes_results(results: Dict[str, Dict], n_questions: int) -> None:
    print(f"\n{Colors.BOLD}{Colors.GREEN}{'=' * 78}{Colors.RESET}")
    print(f"{Colors.BOLD}  NuScenes-QA ({n_questions:,} questions, exact match){Colors.RESET}")
    print(f"{Colors.GREEN}{'=' * 78}{Colors.RESET}")
    modes = list(results)
    print(f"  {'Category':<12}" + "".join(f"| {m:>9} " for m in modes))
    for cat in CATEGORIES + ["overall"]:
        row = f"  {cat:<12}"
        for m in modes:
            v = results[m]["overall_accuracy"] if cat == "overall" else results[m]["category_accuracies"].get(cat, float("nan"))
            row += f"| {v:>8.2f}% "
        print(row)
    if "real" in results:
        for m in ("shuffle", "blind"):
            if m in results:
                gap = results["real"]["overall_accuracy"] - results[m]["overall_accuracy"]
                print(f"  {Colors.BOLD}Grounding gap real-{m}: {gap:+.2f} pp{Colors.RESET}")
    print(f"{Colors.GREEN}{'=' * 78}{Colors.RESET}\n")


def evaluate_nuscenes_qa(args) -> Dict:
    """Runs the evaluation described in the module docstring and writes a JSON report.

    Expected args: checkpoint, nuscenes_val_json, bev_dir, modes, batch_size,
    max_new_tokens, subset_per_cat (0 = all), seed, report_path, llm_path (optional).
    """
    from bev_vqa.models.vlm import BEVVLM

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BEVVLM.from_checkpoint(args.checkpoint, device=device, llm_name_or_path=getattr(args, "llm_path", None))
    tokenizer = model.tokenizer

    from bev_vqa.data.spatial_cot import system_prompt_for

    cot_mode = getattr(model.config, "cot_mode", "none")
    system_prompt = system_prompt_for(cot_mode)
    max_new_tokens = args.max_new_tokens or default_max_new_tokens(cot_mode)
    scenes = None
    if cot_mode != "none" and getattr(args, "spatial_scenes", None):
        with open(args.spatial_scenes) as f:
            scenes = json.load(f)["scenes"]

    questions = load_qa_data(args.nuscenes_val_json, Path(args.bev_dir))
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
            max_new_tokens=max_new_tokens, system_prompt=system_prompt, desc=f"NuScenes-QA [{mode}]",
        )
        overall, per_cat, counts = accuracy_table(records)
        results[mode] = {
            "overall_accuracy": overall,
            "category_accuracies": per_cat,
            "category_counts": counts,
            "seconds": round(time.time() - t0, 1),
        }
        if scenes is not None:
            from bev_vqa.evaluation.cot_grounding import score_records

            results[mode]["cot_grounding"] = score_records(records, scenes, cot_mode, model.config.cot_max_objects)
            results[mode]["answers_without_marker"] = sum(ANSWER_MARKER not in r["generated"] for r in records)
        all_records[mode] = records

    print_nuscenes_results(results, len(questions))

    gaps = {}
    if "real" in results:
        for m in ("shuffle", "blind"):
            if m in results:
                gaps[f"real_minus_{m}"] = {
                    "overall": round(results["real"]["overall_accuracy"] - results[m]["overall_accuracy"], 2),
                    "per_category": {
                        c: round(results["real"]["category_accuracies"].get(c, 0) - results[m]["category_accuracies"].get(c, 0), 2)
                        for c in CATEGORIES
                    },
                }

    with open(Path(args.checkpoint) / "config.json") as f:
        model_config = json.load(f)
    report = {
        "benchmark": "nuscenes_qa",
        "checkpoint": str(args.checkpoint),
        "model_config": model_config,
        "eval_json": str(args.nuscenes_val_json),
        "num_questions": len(questions),
        "is_quick_subset": is_subset,
        "seed": args.seed,
        "metric": "exact_match_after_normalize_answer",
        "cot_mode": cot_mode,
        "max_new_tokens": max_new_tokens,
        "results": results,
        "grounding_gaps": gaps,
        "published_baselines": {"source": BASELINE_SOURCE, "values": PUBLISHED_BASELINES},
    }

    report_path = Path(args.report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    pred_path = report_path.with_suffix(".predictions.jsonl")
    with open(pred_path, "w") as f:
        for mode, records in all_records.items():
            for r in records:
                f.write(json.dumps({"mode": mode, **r}) + "\n")
    logger.info(f"Report: {report_path} | predictions: {pred_path}")
    return report
