#!/usr/bin/env python3
"""LLM-as-a-judge for DriveLM predictions, with an open model run locally.

Reads <report>.predictions.jsonl, written by scripts/evaluate_drivelm.py. Every
(question, ground truth, prediction) gets a 0-100 score from the judge, using the
prompt of the DriveLM challenge's ChatGPT score (verbatim, see JUDGE_PROMPT). The
report records the prompt and the judge model.

Writes:
- per-question scores to <report>.judge.jsonl;
- mean scores per BEV mode and question type into the report under "llm_judge".

The judge runs in its own process, after generation, so it never shares the GPU with
the VLM. Rerunning resumes from the scores already in the .judge.jsonl file.

    python scripts/judge_drivelm.py --report-path outputs/drivelm/<run>.json \
        --judge-model Qwen/Qwen2.5-14B-Instruct
"""

import argparse
import json
import logging
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("judge_drivelm")

# Verbatim from the DriveLM challenge (OpenDriveLab/DriveLM, challenge/gpt_eval.py), including the
# missing separators between the pieces. The original uses gpt-3.5-turbo at temperature 0.6;
# here the judge is an open model with greedy decoding, so scores are deterministic.
JUDGE_SYSTEM = "an evaluator who rates my answer based on the correct answer"
JUDGE_PROMPT = (
    "Rate my answer based on the correct answer out of 100, with higher scores indicating that the answer is "
    "closer to the correct answer, and you should be accurate to single digits like 62, 78, 41,etc. "
    "Output the number only" + "This is the correct answer: {gt}" + "This is my answer: {pred}"
)
_NUM_RE = re.compile(r"-?\d+")


def parse_score(text: str):
    m = _NUM_RE.search(text)
    if m is None:
        return None
    v = int(m.group(0))
    return v if 0 <= v <= 100 else None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--report-path", required=True, help="report JSON of scripts/evaluate_drivelm.py")
    p.add_argument("--judge-model", default="Qwen/Qwen2.5-14B-Instruct")
    p.add_argument("--modes", nargs="+", default=None, help="BEV modes to judge (default: all in the file)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--limit-per-mode", type=int, default=0, help=">0: judge only the first N questions per mode (quick check)")
    args = p.parse_args()

    report_path = Path(args.report_path)
    pred_path = report_path.with_suffix(".predictions.jsonl")
    out_path = report_path.with_suffix(".judge.jsonl")
    with open(pred_path) as f:
        records = [json.loads(line) for line in f]
    if args.modes:
        records = [r for r in records if r["mode"] in args.modes]
    if args.limit_per_mode:
        seen = defaultdict(int)
        kept = []
        for r in records:
            if seen[r["mode"]] < args.limit_per_mode:
                kept.append(r)
                seen[r["mode"]] += 1
        records = kept

    def key(r):
        return f"{r['mode']}|{r['sample_token']}|{r['question']}|{r['ground_truth']}"

    done = {}
    if out_path.exists():
        with open(out_path) as f:
            for line in f:
                d = json.loads(line)
                if d.get("judge_model") == args.judge_model:
                    done[d["key"]] = d
    todo = [r for r in records if key(r) not in done]
    logger.info(f"{len(records):,} predictions, {len(done):,} already judged, {len(todo):,} to judge with {args.judge_model}")

    if todo:
        tok = AutoTokenizer.from_pretrained(args.judge_model)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(args.judge_model, torch_dtype=torch.bfloat16, device_map="cuda")
        model.eval()
        # Longest prompts first: padding waste stays low and an out-of-memory error shows up at once.
        todo.sort(key=lambda r: -(len(r["ground_truth"]) + len(r["prediction"])))
        t0 = time.time()
        with open(out_path, "a") as fout:
            for i in tqdm(range(0, len(todo), args.batch_size), desc="judge", dynamic_ncols=True):
                batch = todo[i:i + args.batch_size]
                prompts = [tok.apply_chat_template(
                    [{"role": "system", "content": JUDGE_SYSTEM},
                     {"role": "user", "content": JUDGE_PROMPT.format(gt=r["ground_truth"], pred=r["prediction"])}],
                    tokenize=False, add_generation_prompt=True) for r in batch]
                enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
                with torch.no_grad():
                    out = model.generate(**enc, max_new_tokens=6, do_sample=False, pad_token_id=tok.pad_token_id)
                texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
                for r, text in zip(batch, texts):
                    d = {"key": key(r), "mode": r["mode"], "category": r["category"], "judge_model": args.judge_model,
                         "raw": text.strip(), "score": parse_score(text)}
                    done[d["key"]] = d
                    fout.write(json.dumps(d) + "\n")
        logger.info(f"judged {len(todo):,} in {time.time() - t0:.0f} s")

    # Summary over the requested records only.
    agg = defaultdict(lambda: defaultdict(list))
    unparsed = defaultdict(int)
    for r in records:
        d = done[key(r)]
        if d["score"] is None:
            unparsed[r["mode"]] += 1
            continue
        agg[r["mode"]][r["category"]].append(d["score"])
        agg[r["mode"]]["overall"].append(d["score"])
    summary = {
        "judge_model": args.judge_model,
        "system_prompt": JUDGE_SYSTEM,
        "prompt": JUDGE_PROMPT,
        "decoding": "greedy",
        "is_partial": bool(args.limit_per_mode),
        "modes": {m: {c: {"mean": round(sum(v) / len(v), 2), "n": len(v)} for c, v in cats.items()}
                  for m, cats in agg.items()},
        "unparsed": dict(unparsed),
    }
    if "real" in summary["modes"]:
        for m in ("shuffle", "blind"):
            if m in summary["modes"]:
                summary[f"real_minus_{m}"] = round(
                    summary["modes"]["real"]["overall"]["mean"] - summary["modes"][m]["overall"]["mean"], 2)
    for m, cats in summary["modes"].items():
        logger.info(f"[{m}] judge score {cats['overall']['mean']:.2f} " +
                    " ".join(f"{c} {v['mean']:.1f}" for c, v in cats.items() if c != "overall"))

    report = json.loads(report_path.read_text())
    report["llm_judge"] = summary
    report_path.write_text(json.dumps(report, indent=2))
    logger.info(f"summary written to {report_path} under 'llm_judge'")


if __name__ == "__main__":
    main()
