"""Training targets, loss weights and resumable epoch order of bev_vqa.data.qa_train."""

import json

import numpy as np
import pytest
import torch

from bev_vqa.data.qa_train import NuScenesQATrainDataset, collate_qa_train, epoch_order
from bev_vqa.data.spatial_cot import system_prompt_for

SCENES = {"tok1": [["car", 12.3, -4.4, "moving"], ["pedestrian", 5.0, 2.2, "standing"]]}


@pytest.fixture(scope="module")
def tokenizer():
    try:
        from bev_vqa.data.dataset import build_tokenizer
        return build_tokenizer("Qwen/Qwen2.5-0.5B-Instruct")
    except Exception as e:  # no HF cache / network
        pytest.skip(f"tokenizer unavailable: {e}")


def _dataset(tmp_path, tokenizer, cot, answer_weight=1.0):
    (tmp_path / "bev").mkdir(exist_ok=True)
    torch.save({"features_fused": torch.zeros(128, 4, 4, dtype=torch.float16)}, tmp_path / "bev" / "tok1.pt")
    q = {"questions": [{"sample_token": "tok1", "question": "How many cars are there?", "answer": "1",
                        "template_type": "count"},
                       {"sample_token": "missing", "question": "x", "answer": "no", "template_type": "exist"}]}
    (tmp_path / "q.json").write_text(json.dumps(q))
    return NuScenesQATrainDataset(str(tmp_path / "q.json"), str(tmp_path / "bev"), tokenizer, num_bev_tokens=4,
                                  cot_mode=cot, scenes=SCENES, answer_weight=answer_weight)


def test_answer_only_target(tmp_path, tokenizer):
    ds = _dataset(tmp_path, tokenizer, "none")
    assert len(ds) == 1  # the question without a BEV map is dropped
    item = ds[0]
    target = tokenizer.decode(item["input_ids"][item["labels"] != -100])
    assert target == "1" + tokenizer.eos_token
    assert item["answer_start"] == int((item["labels"] == -100).sum())


def test_cot_target_and_weights(tmp_path, tokenizer):
    ds = _dataset(tmp_path, tokenizer, "relevant", answer_weight=3.0)
    item = ds[0]
    ids, w, s = item["input_ids"], item["loss_weights"], item["answer_start"]
    assert tokenizer.decode(ids[s:]) == "Answer: 1" + tokenizer.eos_token
    scene = tokenizer.decode(ids[(item["labels"] != -100).nonzero()[0, 0]:s])
    assert scene.startswith("<scene>\ncar 12 -4 moving") and "pedestrian" not in scene
    assert (w[s:] == 3.0).all() and (w[:s][item["labels"][:s] != -100] == 1.0).all()
    assert system_prompt_for("relevant") != system_prompt_for("none")


def test_collate_blind(tmp_path, tokenizer):
    ds = _dataset(tmp_path, tokenizer, "none")
    ds.blind = True
    b = collate_qa_train([ds[0], ds[0]], tokenizer.pad_token_id)
    assert b["bev"] is None and b["attention_mask"].sum() == 2 * len(ds[0]["input_ids"])


def test_epoch_order_reproducible_and_balanced():
    cats = ["exist"] * 900 + ["count"] * 100
    a, b = epoch_order(cats, 42, 0), epoch_order(cats, 42, 0)
    assert np.array_equal(a, b) and sorted(a) == list(range(1000))
    assert not np.array_equal(a, epoch_order(cats, 42, 1))
    bal = epoch_order(cats, 42, 0, {"exist": 0.5, "count": 0.5})
    frac_count = np.mean([cats[i] == "count" for i in bal])
    assert 0.45 < frac_count < 0.55
