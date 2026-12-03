"""Tests for the evaluation protocol and self-describing checkpoints (no LLM download needed)."""

import json
import types

import pytest
import torch

from bev_vqa.evaluation.nuscenes_qa import accuracy_table, derangement_map, extract_answer, is_correct, select_subset
from bev_vqa.models.projector import ProjectorConfig, build_projector
from bev_vqa.models.vlm import BEVVLM, BEVVLMConfig


# ---------------------------------------------------------------- answers and metrics

@pytest.mark.parametrize("generated,expected", [
    ("yes", "yes"),
    ("<scene>car (1.0,2.0) moving</scene> Answer: 2", "2"),
    ("Answer: no. Answer: yes", "yes"),
    ("  parked  ", "parked"),
])
def test_extract_answer(generated, expected):
    assert extract_answer(generated) == expected


def test_exact_match_is_strict():
    assert is_correct("Yes.", "yes")
    assert is_correct("the car", "car")
    assert not is_correct("yes no", "no")  # the old subset match accepted this
    assert not is_correct("2 cars", "2")


def test_accuracy_table():
    recs = [
        {"category": "exist", "correct": True},
        {"category": "exist", "correct": False},
        {"category": "count", "correct": True},
    ]
    overall, per_cat, counts = accuracy_table(recs)
    assert overall == pytest.approx(66.67)
    assert per_cat == {"exist": 50.0, "count": 100.0}
    assert counts == {"exist": 2, "count": 1}


def test_derangement_has_no_fixed_points_and_is_deterministic():
    tokens = [f"t{i}" for i in range(50)] * 3
    m1 = derangement_map(tokens, seed=1)
    assert set(m1) == set(tokens) and set(m1.values()) == set(tokens)
    assert all(k != v for k, v in m1.items())
    assert m1 == derangement_map(tokens, seed=1)
    with pytest.raises(ValueError):
        derangement_map(["only"], seed=0)


def test_subset_is_seeded_and_balanced():
    qs = [{"template_type": c, "id": i} for c in ["exist", "count", "object", "status", "comparison"] for i in range(30)]
    a = select_subset(qs, 5, seed=3)
    assert len(a) == 25 and a == select_subset(qs, 5, seed=3)


# ---------------------------------------------------------------- checkpoints

def test_config_roundtrip():
    cfg = BEVVLMConfig(
        projector_config=ProjectorConfig(arch_type="multiscale_peak", pos_embed_type="2d_polar_metric", spatial_shape=(8, 8)),
        lora_r=64, lora_alpha=128, llm_dtype="bfloat16",
    )
    restored = BEVVLMConfig.from_dict(json.loads(json.dumps(cfg.to_dict())))
    assert restored == cfg
    assert restored.projector_config.spatial_shape == (8, 8)


def _projector_holder(**kwargs):
    """Object exposing .projector, enough to call BEVVLM.load_projector without an LLM."""
    cfg = ProjectorConfig(projector_output_size=64, hidden_channels=32, **kwargs)
    return types.SimpleNamespace(projector=build_projector(cfg))


def test_strict_load_accepts_matching_projector(tmp_path):
    src = _projector_holder(arch_type="multiscale_peak", pos_embed_type="2d_polar_metric", spatial_shape=(8, 4))
    path = tmp_path / "projector.pt"
    torch.save(src.projector.state_dict(), path)
    dst = _projector_holder(arch_type="multiscale_peak", pos_embed_type="2d_polar_metric", spatial_shape=(8, 4))
    BEVVLM.load_projector(dst, str(path), strict=True)
    for k, v in src.projector.state_dict().items():
        assert torch.equal(v, dst.projector.state_dict()[k])


@pytest.mark.parametrize("kwargs", [
    dict(arch_type="multiscale_peak", pos_embed_type="1d_learned", spatial_shape=(8, 4)),   # wrong pos embed
    dict(arch_type="multiscale_peak", pos_embed_type="2d_polar_metric", spatial_shape=(8, 8)),  # wrong grid
    dict(arch_type="dual_pooling", pos_embed_type="2d_polar_metric", spatial_shape=(8, 4)),  # wrong arch
])
def test_strict_load_rejects_mismatch(tmp_path, kwargs):
    src = _projector_holder(arch_type="multiscale_peak", pos_embed_type="2d_polar_metric", spatial_shape=(8, 4))
    path = tmp_path / "projector.pt"
    torch.save(src.projector.state_dict(), path)
    with pytest.raises((ValueError, RuntimeError)):
        BEVVLM.load_projector(_projector_holder(**kwargs), str(path), strict=True)
