#!/usr/bin/env python3
"""Unified NuScenes-QA / DriveLM trainer for BEV-VLM (projector + LoRA), single GPU.

--task nuscenes_qa (default) or drivelm (DriveLM-nuScenes with ego-frame object tags,
scripts/build_drivelm_ego.py). The task sets the default data files, the system prompt
and the model-selection metric, and is stored in config.json for evaluation.

Targets (--cot):
    none      answer only
    relevant  <scene> objects of the classes named in the question </scene> Answer: ...
    all       <scene> nearest --cot-max-objects objects </scene> Answer: ...
--blind trains on an all-zero BEV map: the language-only control.

Model selection: every --eval-every optimizer steps, greedy generation on a fixed
per-category subset of the scene-held-out split (never the val split). The best
checkpoint by held-out score (NuScenes-QA: exact-match accuracy; DriveLM: macro token F1
over question types) goes to <output-dir>/best_model; every checkpoint has config.json,
so the evaluation scripts need only --checkpoint.

Restart after an interruption with the same command plus --resume: it reloads
<output-dir>/last (weights, optimizer, scheduler, step) and continues the same data order.

Examples:
    python scripts/train.py --output-dir checkpoints/grid8_none_s42 --dry-run
    python scripts/train.py --output-dir checkpoints/grid8_none_s42 --grid 8 --cot none
    python scripts/train.py --output-dir checkpoints/grid8_relevant_s42 --grid 8 --cot relevant
    python scripts/train.py --output-dir checkpoints/grid8_blind_s42 --grid 8 --blind
"""

import argparse
import hashlib
import json
import logging
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

from bev_vqa.data.dataset import build_tokenizer
from bev_vqa.data.qa_train import NuScenesQATrainDataset, collate_qa_train, epoch_order, load_scenes
from bev_vqa.data.sampler import DEFAULT_CATEGORY_RATIOS
from bev_vqa.data.spatial_cot import COT_MODES, TASKS, system_prompt_for
from bev_vqa.evaluation import drivelm as drivelm_eval
from bev_vqa.evaluation.cot_grounding import score_records
from bev_vqa.evaluation.nuscenes_qa import accuracy_table, default_max_new_tokens, generate_answers, select_subset
from bev_vqa.models.projector import ProjectorConfig
from bev_vqa.models.vlm import BEVVLM, BEVVLMConfig
from bev_vqa.utils.io import get_default_paths
from bev_vqa.utils.seed import set_seed

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("train")
_PATHS = get_default_paths()
REPO = Path(__file__).resolve().parents[1]
BEV_SHAPE = (128, 200, 200)
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    d = p.add_argument_group("data")
    d.add_argument("--task", choices=TASKS, default="nuscenes_qa")
    d.add_argument("--train-json", default=None, help="default: the task's train_sub file")
    d.add_argument("--heldout-json", default=None, help="default: the task's scene-held-out file")
    d.add_argument("--max-length", type=int, default=None, help="max tokens per sequence (default 1024 NuScenes-QA, 1536 DriveLM)")
    d.add_argument("--bev-dir", default=_PATHS["bev_dir"])
    d.add_argument("--spatial-scenes", default=_PATHS["spatial_scenes"])
    d.add_argument("--sampler", choices=["natural", "balanced"], default="natural",
                   help="natural: random order; balanced: category ratios of data/sampler.py")
    d.add_argument("--num-workers", type=int, default=8)

    m = p.add_argument_group("model")
    m.add_argument("--llm-path", default="Qwen/Qwen2.5-3B-Instruct")
    m.add_argument("--grid", type=int, default=8, help="S: S x S visual tokens (GridProjector)")
    m.add_argument("--pos-embed", default="2d_ego_metric", choices=["2d_ego_metric", "1d_learned"])
    m.add_argument("--patch-channels", type=int, default=64)
    m.add_argument("--hidden-channels", type=int, default=256)
    m.add_argument("--lora-r", type=int, default=32)
    m.add_argument("--lora-alpha", type=int, default=64)
    m.add_argument("--lora-dropout", type=float, default=0.05)
    m.add_argument("--dtype", choices=list(DTYPES), default="bf16", help="LLM weights and autocast (fp32 for CPU tests)")
    m.add_argument("--init-projector", default=None, help="Optional projector.pt to warm-start from (non-strict)")
    m.add_argument("--no-grad-checkpointing", action="store_true")

    t = p.add_argument_group("target")
    t.add_argument("--cot", choices=COT_MODES, default="none")
    t.add_argument("--cot-max-objects", type=int, default=20)
    t.add_argument("--answer-weight", type=float, default=1.0, help="Loss weight of the answer tokens vs the scene block")
    t.add_argument("--blind", action="store_true", help="Train on an all-zero BEV (language-only control)")

    o = p.add_argument_group("optimisation")
    o.add_argument("--epochs", type=float, default=1.0)
    o.add_argument("--max-steps", type=int, default=0, help=">0 overrides --epochs")
    o.add_argument("--batch-size", type=int, default=16)
    o.add_argument("--grad-accum", type=int, default=2)
    o.add_argument("--lr-lora", type=float, default=2e-4)
    o.add_argument("--lr-projector", type=float, default=2e-4)
    o.add_argument("--weight-decay", type=float, default=0.01)
    o.add_argument("--warmup-ratio", type=float, default=0.03)
    o.add_argument("--max-grad-norm", type=float, default=1.0)
    o.add_argument("--seed", type=int, default=42)

    e = p.add_argument_group("selection and saving")
    e.add_argument("--output-dir", required=True)
    e.add_argument("--eval-every", type=int, default=1000, help="optimizer steps")
    e.add_argument("--eval-per-cat", type=int, default=200, help="held-out questions per category")
    e.add_argument("--eval-batch-size", type=int, default=32)
    e.add_argument("--save-every", type=int, default=500, help="optimizer steps between resumable saves")
    e.add_argument("--log-every", type=int, default=20)
    e.add_argument("--resume", action="store_true")
    e.add_argument("--dry-run", action="store_true",
                   help="Tiny data, 4 steps, 1 eval on 4 questions per category: checks the whole pipeline")
    return p.parse_args()


def code_fingerprint() -> str:
    """Hash of the package and this script: identifies the code even without git (rsync to the server)."""
    h = hashlib.sha256()
    for f in sorted((REPO / "bev_vqa").rglob("*.py")) + [Path(__file__).resolve()]:
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


def build_model(args, tokenizer, device) -> BEVVLM:
    proj = ProjectorConfig(
        arch_type="grid",
        pos_embed_type=args.pos_embed,
        spatial_shape=(args.grid, args.grid),
        num_tokens=args.grid * args.grid,
        hidden_channels=args.hidden_channels,
        grid_patch_channels=args.patch_channels,
    )
    cfg = BEVVLMConfig(
        llm_name_or_path=args.llm_path,
        projector_config=proj,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        llm_dtype={"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}[args.dtype],
        cot_mode=args.cot,
        cot_max_objects=args.cot_max_objects,
        task=args.task,
    )
    model = BEVVLM(cfg, tokenizer)
    model.projector.float()
    if args.init_projector:
        model.load_projector(args.init_projector, strict=False)
    model.set_stage(2)
    if not args.no_grad_checkpointing:
        model.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.llm.config.use_cache = False
    return model.to(device)


def weighted_lm_loss(logits, labels, weights):
    """Token-level CE, weighted (answer vs scene tokens) and averaged over weighted tokens.

    Returns (loss, answer-only CE, scene-only CE) for logging.
    """
    shift_logits, shift_labels, shift_w = logits[:, :-1], labels[:, 1:], weights[:, 1:]
    mask = shift_labels != -100
    ce = F.cross_entropy(shift_logits[mask].float(), shift_labels[mask], reduction="none")
    w = shift_w[mask]
    loss = (ce * w).sum() / w.sum().clamp_min(1e-8)
    return loss, ce.detach(), mask


def save_state(model, tokenizer, optimizer, scheduler, scaler, state, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    model.save_checkpoint(str(tmp))
    tokenizer.save_pretrained(str(tmp / "tokenizer"))
    torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict() if scaler else None, **state}, tmp / "trainer_state.pt")
    if path.exists():
        old = path.with_name(path.name + ".old")
        path.rename(old)
        tmp.rename(path)
        import shutil
        shutil.rmtree(old)
    else:
        tmp.rename(path)


@torch.no_grad()
def evaluate_heldout(model, tokenizer, questions, args, device, scenes):
    was_training = model.training
    model.eval()
    if not args.no_grad_checkpointing:
        model.llm.config.use_cache = True
    t0 = time.time()
    drivelm = args.task == "drivelm"
    records = generate_answers(
        model, tokenizer, questions, Path(args.bev_dir), device,
        bev_mode="blind" if args.blind else "real",
        batch_size=args.eval_batch_size,
        max_new_tokens=(drivelm_eval.default_max_new_tokens if drivelm else default_max_new_tokens)(args.cot),
        system_prompt=system_prompt_for(args.cot, args.task), desc="held-out",
    )
    if drivelm:
        s = drivelm_eval.score_drivelm(records, with_nlg=False)
        res = {"score": s["overall"]["token_f1_macro"],
               "category_scores": {c: v["token_f1"] for c, v in s["per_category"].items()},
               "tag_f1@2m": s["overall"]["tags"]["@2m"]["f1"]}
    else:
        overall, per_cat, _ = accuracy_table(records)
        res = {"score": overall, "category_scores": per_cat}
    res["seconds"] = round(time.time() - t0, 1)
    if args.cot != "none":
        g = score_records(records, scenes, args.cot, args.cot_max_objects)
        if "@2m" in g:
            res["object_f1@2m"] = g["@2m"]["f1"]
        res["class_count_f1"] = g["class_count_f1"]
        res["object_f1@4m"] = g["@4m"]["f1"]
        res["missing_answer_marker"] = sum("Answer:" not in r["generated"] for r in records)
    res["examples"] = [{k: r[k] for k in ("question", "ground_truth", "generated")} for r in records[:3]]
    if not args.no_grad_checkpointing:
        model.llm.config.use_cache = False
    model.train(was_training)
    return res


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.dtype != "fp32" and device.type != "cuda":
        sys.exit("bf16/fp16 training needs a GPU; use --dtype fp32 on CPU")
    amp_dtype = DTYPES[args.dtype]
    use_amp = args.dtype != "fp32"

    if args.task == "drivelm" and args.cot == "relevant_nocoord":
        sys.exit("--cot relevant_nocoord is a NuScenes-QA ablation")
    prefix = "nuscenes_qa" if args.task == "nuscenes_qa" else "drivelm_ego"
    args.train_json = args.train_json or _PATHS[f"{prefix}_train_sub"]
    args.heldout_json = args.heldout_json or _PATHS[f"{prefix}_heldout"]
    args.max_length = args.max_length or (1024 if args.task == "nuscenes_qa" else 1536)
    tokenizer = build_tokenizer(args.llm_path)
    scenes = load_scenes(args.spatial_scenes) if args.cot != "none" else {}
    num_tokens = args.grid * args.grid
    train_set = NuScenesQATrainDataset(
        args.train_json, args.bev_dir, tokenizer, num_tokens, cot_mode=args.cot, scenes=scenes,
        max_objects=args.cot_max_objects, answer_weight=args.answer_weight, blind=args.blind,
        max_length=args.max_length, limit=64 if args.dry_run else None, seed=args.seed, task=args.task,
    )
    from bev_vqa.evaluation.nuscenes_qa import load_qa_data
    heldout = select_subset(load_qa_data(args.heldout_json, Path(args.bev_dir)),
                            1 if args.dry_run else args.eval_per_cat, args.seed)

    micro_per_epoch = len(train_set) // args.batch_size
    steps_per_epoch = max(1, micro_per_epoch // args.grad_accum)
    total_steps = 4 if args.dry_run else (args.max_steps or math.ceil(args.epochs * steps_per_epoch))
    eval_every = total_steps if args.dry_run else args.eval_every

    model = build_model(args, tokenizer, device)
    counts = model.count_trainable_parameters()
    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.projector.parameters() if p.requires_grad], "lr": args.lr_projector},
        {"params": [p for p in model.llm.parameters() if p.requires_grad], "lr": args.lr_lora},
    ], weight_decay=args.weight_decay)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(args.warmup_ratio * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda") if args.dtype == "fp16" else None

    state = {"step": 0, "best_accuracy": -1.0, "best_step": None, "history": [], "evals": []}
    last_dir, best_dir = out_dir / "last", out_dir / "best_model"
    if args.resume:
        if not (last_dir / "trainer_state.pt").exists():
            sys.exit(f"--resume: nothing to resume in {last_dir}")
        model.load_checkpoint(str(last_dir), strict=True)
        model.set_stage(2)
        ck = torch.load(last_dir / "trainer_state.pt", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        if scaler and ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        state = {k: ck[k] for k in state}
        logger.info(f"Resumed from {last_dir} at step {state['step']}")

    run_info = {
        "args": vars(args), "code_fingerprint": code_fingerprint(), "model_config": model.config.to_dict(),
        "train_questions": len(train_set), "heldout_eval_questions": len(heldout),
        "steps_per_epoch": steps_per_epoch, "total_steps": total_steps,
        "effective_batch_size": args.batch_size * args.grad_accum, "trainable_parameters": counts,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
    }
    (out_dir / "run_info.json").write_text(json.dumps(run_info, indent=2))
    logger.info(f"train {len(train_set):,} questions | {steps_per_epoch:,} steps/epoch | {total_steps:,} steps | "
                f"eff. batch {args.batch_size * args.grad_accum} | cot={args.cot} blind={args.blind} | "
                f"trainable: projector {counts['projector_trainable']:,}, LoRA {counts['llm_trainable']:,}")

    ratios = DEFAULT_CATEGORY_RATIOS if args.sampler == "balanced" else None

    def loader_from(micro_index: int):
        epoch, offset = divmod(micro_index, micro_per_epoch)
        order = epoch_order(train_set.categories, args.seed, epoch, ratios)[offset * args.batch_size:micro_per_epoch * args.batch_size]
        return epoch, DataLoader(
            train_set, batch_size=args.batch_size, sampler=order.tolist(), drop_last=True,
            num_workers=0 if args.dry_run else args.num_workers, pin_memory=device.type == "cuda",
            persistent_workers=False, prefetch_factor=None if args.dry_run else 4,
            collate_fn=lambda b: collate_qa_train(b, tokenizer.pad_token_id),
        )

    model.train()
    micro = state["step"] * args.grad_accum
    epoch, loader = loader_from(micro)
    it = iter(loader)
    log_loss = log_ans = log_scene = 0.0
    log_n = log_ans_n = log_scene_n = 0
    t_log, n_seen = time.time(), 0
    optimizer.zero_grad(set_to_none=True)

    while state["step"] < total_steps:
        try:
            batch = next(it)
        except StopIteration:
            epoch, loader = loader_from(micro)
            it = iter(loader)
            continue
        micro += 1
        bsz = batch["input_ids"].shape[0]
        bev = (torch.zeros((bsz, *BEV_SHAPE), device=device) if batch["bev"] is None
               else batch["bev"].to(device, non_blocking=True))
        with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
            embeds, attn, labels = model.prepare_multimodal_inputs(
                bev, batch["input_ids"].to(device), batch["attention_mask"].to(device), batch["labels"].to(device))
            logits = model.llm(inputs_embeds=embeds, attention_mask=attn).logits
        weights = batch["loss_weights"].to(device)
        assert weights.shape == labels.shape, "BEV token replacement changed sequence lengths"
        loss, ce, mask = weighted_lm_loss(logits, labels, weights)
        (scaler.scale(loss / args.grad_accum) if scaler else loss / args.grad_accum).backward()

        # logging: answer tokens vs scene tokens (positions >= answer_start are the answer)
        pos = torch.arange(labels.shape[1] - 1, device=device)[None].expand(bsz, -1) + 1
        is_ans = (pos >= batch["answer_start"].to(device)[:, None])[mask]
        log_loss += loss.item(); log_n += 1
        log_ans += ce[is_ans].sum().item(); log_ans_n += int(is_ans.sum())
        log_scene += ce[~is_ans].sum().item(); log_scene_n += int((~is_ans).sum())
        n_seen += bsz
        del logits, embeds, loss, ce

        if micro % args.grad_accum:
            continue
        if scaler:
            scaler.unscale_(optimizer)
        gnorm = torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), args.max_grad_norm)
        if torch.isfinite(gnorm):
            if scaler:
                scaler.step(optimizer); scaler.update()
            else:
                optimizer.step()
        else:
            logger.warning(f"step {state['step']}: non-finite grad norm, update skipped")
            if scaler:
                scaler.update()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        state["step"] += 1
        step = state["step"]

        if step % args.log_every == 0 or step == total_steps:
            dt = time.time() - t_log
            rec = {
                "step": step, "epoch": round(micro / micro_per_epoch, 3), "loss": round(log_loss / log_n, 4),
                "answer_ce": round(log_ans / max(log_ans_n, 1), 4),
                "scene_ce": round(log_scene / log_scene_n, 4) if log_scene_n else None,
                "lr_lora": scheduler.get_last_lr()[1], "grad_norm": round(float(gnorm), 3),
                "samples_per_s": round(n_seen / dt, 2),
                "gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1) if device.type == "cuda" else None,
            }
            state["history"].append(rec)
            eta_h = (total_steps - step) * args.batch_size * args.grad_accum / max(rec["samples_per_s"], 1e-6) / 3600
            logger.info(" | ".join(f"{k} {v}" for k, v in rec.items()) + f" | eta {eta_h:.1f} h")
            log_loss = log_ans = log_scene = 0.0
            log_n = log_ans_n = log_scene_n = 0
            t_log, n_seen = time.time(), 0

        if step % eval_every == 0 or step == total_steps:
            res = evaluate_heldout(model, tokenizer, heldout, args, device, scenes)
            res["step"] = step
            state["evals"].append(res)
            metric = "acc" if args.task == "nuscenes_qa" else "token-F1"
            logger.info(f"held-out @ step {step}: {metric} {res['score']:.2f} {res['category_scores']}"
                        + (f" | tag F1@2m {res['tag_f1@2m']:.3f}" if "tag_f1@2m" in res else "")
                        + (f" | object F1@2m {res['object_f1@2m']:.3f}" if "object_f1@2m" in res else "")
                        + (f" | class-count F1 {res['class_count_f1']:.3f}" if "class_count_f1" in res else ""))
            for ex in res["examples"][:1]:
                logger.info(f"  e.g. Q: {ex['question']} | GT: {ex['ground_truth']} | gen: {ex['generated'][:200]!r}")
            if res["score"] > state["best_accuracy"]:  # "best_accuracy" holds the selection score of either task
                state["best_accuracy"], state["best_step"] = res["score"], step
                model.save_checkpoint(str(best_dir))
                tokenizer.save_pretrained(str(best_dir / "tokenizer"))
                logger.info(f"  new best -> {best_dir}")
            t_log, n_seen = time.time(), 0

        if step % args.save_every == 0 or step == total_steps:
            save_state(model, tokenizer, optimizer, scheduler, scaler, state, last_dir)
            report = {**run_info, **{k: state[k] for k in ("step", "best_accuracy", "best_step", "evals", "history")}}
            (out_dir / "train_report.json").write_text(json.dumps(report, indent=2))

    logger.info(f"done: {state['step']} steps, best held-out score {state['best_accuracy']:.2f} "
                f"at step {state['best_step']} -> {best_dir}")


if __name__ == "__main__":
    main()
