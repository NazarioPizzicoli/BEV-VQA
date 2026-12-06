"""NuScenes-QA / DriveLM training data for scripts/train.py: answer-only or spatial chain-of-thought targets.

Each item is the chat prompt (built by data.dataset.build_chat_prompt, as in evaluation)
followed by the target and EOS. Labels mask the prompt. ``loss_weights`` gives every
target token weight 1, except the tokens from "Answer:" onwards, which get
``answer_weight``; with cot_mode="none" the whole target is the answer.

With ``blind=True`` no BEV map is read; the training loop feeds an all-zero map, which
gives the language-only control model.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from bev_vqa.data.dataset import build_chat_prompt
from bev_vqa.data.spatial_cot import ANSWER_PREFIX, COT_MODES, build_target, system_prompt_for

logger = logging.getLogger(__name__)


def available_bev_tokens(bev_dir: Path) -> Dict[str, Path]:
    """sample_token -> path of its BEV map, searched in bev_dir/train, bev_dir/val and bev_dir."""
    found: Dict[str, Path] = {}
    for d in (bev_dir, bev_dir / "val", bev_dir / "train"):
        if d.is_dir():
            found.update({p.stem: p for p in d.glob("*.pt")})
    return found


def load_scenes(path: Optional[str]) -> Dict[str, List]:
    if not path:
        return {}
    with open(path) as f:
        return json.load(f)["scenes"]


class NuScenesQATrainDataset(Dataset):
    def __init__(
        self,
        json_path: str,
        bev_dir: str,
        tokenizer,
        num_bev_tokens: int,
        cot_mode: str = "none",
        scenes: Optional[Dict[str, List]] = None,
        max_objects: int = 20,
        answer_weight: float = 1.0,
        blind: bool = False,
        max_length: int = 1024,
        limit: Optional[int] = None,
        seed: int = 0,
        task: str = "nuscenes_qa",
    ) -> None:
        if cot_mode not in COT_MODES:
            raise ValueError(f"cot_mode must be one of {COT_MODES}")
        if cot_mode != "none" and not scenes:
            raise ValueError("chain-of-thought targets need the spatial scenes table (scripts/build_spatial_cot.py)")
        self.tokenizer = tokenizer
        self.num_bev_tokens = num_bev_tokens
        self.cot_mode = cot_mode
        self.scenes = scenes or {}
        self.max_objects = max_objects
        self.answer_weight = answer_weight
        self.blind = blind
        self.max_length = max_length
        self.system_prompt = system_prompt_for(cot_mode, task)

        with open(json_path) as f:
            questions = json.load(f)["questions"]
        self.bev_paths = available_bev_tokens(Path(bev_dir))
        self.items = [q for q in questions if q["sample_token"] in self.bev_paths]
        dropped = len(questions) - len(self.items)
        logger.info(f"{json_path}: {len(self.items):,} questions with a BEV map ({dropped:,} without, dropped)")
        if cot_mode != "none":
            missing = sum(q["sample_token"] not in self.scenes for q in self.items)
            if missing:
                logger.warning(f"{missing:,} questions have no entry in the scenes table: their scene block is empty")
        if limit is not None and limit < len(self.items):
            idx = np.random.default_rng(seed).choice(len(self.items), size=limit, replace=False)
            self.items = [self.items[i] for i in sorted(idx)]
        self.categories = [q.get("template_type", "unknown") for q in self.items]

    def __len__(self) -> int:
        return len(self.items)

    def target_text(self, item: Dict) -> str:
        rows = self.scenes.get(item["sample_token"], [])
        return build_target(rows, item["question"], item["answer"], self.cot_mode, self.max_objects)

    def __getitem__(self, idx: int) -> Dict:
        item = self.items[idx]
        tok = self.tokenizer
        prompt = build_chat_prompt(tok, self.system_prompt, item["question"], self.num_bev_tokens)
        target = self.target_text(item)

        prompt_ids = tok(prompt, add_special_tokens=False).input_ids
        full_ids = tok(prompt + target + tok.eos_token, add_special_tokens=False).input_ids
        if full_ids[: len(prompt_ids)] != prompt_ids:
            raise RuntimeError("prompt tokens changed when the target was appended")
        if len(full_ids) > self.max_length:
            raise RuntimeError(f"sequence of {len(full_ids)} tokens exceeds max_length={self.max_length}")

        n_prompt = len(prompt_ids)
        if self.cot_mode == "none":
            answer_start = n_prompt
        else:
            marker = ANSWER_PREFIX.strip()
            answer_start = len(tok(prompt + target.rsplit(marker, 1)[0], add_special_tokens=False).input_ids)

        input_ids = torch.tensor(full_ids, dtype=torch.long)
        labels = input_ids.clone()
        labels[:n_prompt] = -100
        weights = torch.zeros(len(full_ids), dtype=torch.float32)
        weights[n_prompt:] = 1.0
        weights[answer_start:] = self.answer_weight

        out = {
            "input_ids": input_ids,
            "labels": labels,
            "loss_weights": weights,
            "answer_start": answer_start,
            "category": self.categories[idx],
        }
        if not self.blind:
            bev = torch.load(self.bev_paths[item["sample_token"]], map_location="cpu", weights_only=True)["features_fused"]
            out["bev"] = bev.squeeze(0) if bev.dim() == 4 else bev
        return out


def collate_qa_train(batch: Sequence[Dict], pad_id: int) -> Dict:
    """Right-pads a training batch; the BEV is None for blind training."""
    out = {
        "input_ids": pad_sequence([b["input_ids"] for b in batch], batch_first=True, padding_value=pad_id),
        "labels": pad_sequence([b["labels"] for b in batch], batch_first=True, padding_value=-100),
        "loss_weights": pad_sequence([b["loss_weights"] for b in batch], batch_first=True, padding_value=0.0),
        "answer_start": torch.tensor([b["answer_start"] for b in batch]),
        "categories": [b["category"] for b in batch],
        "bev": torch.stack([b["bev"] for b in batch]) if "bev" in batch[0] else None,
    }
    out["attention_mask"] = (torch.arange(out["input_ids"].shape[1])[None] < torch.tensor(
        [len(b["input_ids"]) for b in batch])[:, None]).long()
    return out


def epoch_order(categories: Sequence[str], seed: int, epoch: int, ratios: Optional[Dict[str, float]] = None) -> np.ndarray:
    """Index order for one epoch, reproducible from (seed, epoch) so a run can resume mid-epoch.

    ratios=None: a plain random permutation (natural category mix).
    ratios given: each position draws a category with these probabilities, then a
    question of that category uniformly (with replacement), len(categories) draws.
    """
    rng = np.random.default_rng([seed, epoch])
    n = len(categories)
    if ratios is None:
        return rng.permutation(n)
    by_cat: Dict[str, np.ndarray] = {}
    cats = np.asarray(categories)
    for c in ratios:
        by_cat[c] = np.flatnonzero(cats == c)
    names = [c for c in ratios if len(by_cat[c])]
    p = np.array([ratios[c] for c in names], dtype=float)
    p /= p.sum()
    draws = rng.choice(len(names), size=n, p=p)
    order = np.empty(n, dtype=np.int64)
    for k, c in enumerate(names):
        pos = np.flatnonzero(draws == k)
        order[pos] = rng.choice(by_cat[c], size=len(pos), replace=True)
    return order
