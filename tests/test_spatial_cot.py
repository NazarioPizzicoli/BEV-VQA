"""Tests for the spatial chain-of-thought format, its parser, the grounding scorer and GridProjector."""

import pytest
import torch

from bev_vqa.data.spatial_cot import (
    classes_in_question, compact_objects, format_scene, format_target, parse_scene,
)
from bev_vqa.evaluation.cot_grounding import GroundingScorer, match_objects
from bev_vqa.evaluation.nuscenes_qa import extract_answer
from bev_vqa.models.projector import ProjectorConfig, build_projector

GT_OBJECTS = [
    {"class": "car", "x": 12.3, "y": -4.4, "attributes": ["vehicle.moving"], "num_pts": 50},
    {"class": "pedestrian", "x": 5.0, "y": 2.2, "attributes": ["pedestrian.standing"], "num_pts": 10},
    {"class": "traffic_cone", "x": 8.0, "y": 1.0, "attributes": [], "num_pts": 3},
    {"class": "car", "x": 70.0, "y": 0.0, "attributes": ["vehicle.parked"], "num_pts": 2},  # out of range
    {"class": None, "x": 1.0, "y": 1.0, "attributes": [], "num_pts": 5},  # non-detection class
]


def test_compact_objects_filters_and_sorts():
    rows = compact_objects(GT_OBJECTS)
    assert [r[0] for r in rows] == ["pedestrian", "traffic_cone", "car"]
    assert rows[2][3] == "moving" and rows[1][3] == ""


def test_format_parse_roundtrip_and_answer():
    rows = compact_objects(GT_OBJECTS)
    text = format_target(format_scene(rows), "2")
    parsed = parse_scene(text)
    assert [(p["class"], p["x"], p["y"], p["status"]) for p in parsed] == [
        ("pedestrian", 5.0, 2.0, "standing"), ("traffic_cone", 8.0, 1.0, ""), ("car", 12.0, -4.0, "moving"),
    ]
    assert extract_answer(text) == "2"


def test_relevant_mode_and_generic_questions():
    rows = compact_objects(GT_OBJECTS)
    block = format_scene(rows, "How many moving cars are there?", mode="relevant")
    assert "car 12 -4 moving" in block and "pedestrian" not in block
    assert classes_in_question("Are there any other things of the same status as the car?") is None
    assert classes_in_question("How many traffic cones are there?") == {"traffic_cone"}
    no_xy = format_scene(rows, with_coords=False)
    assert "car moving" in no_xy


def test_parser_skips_garbage():
    text = "<scene>\ncar 3 4\nbanana 1 2\ncar x y\nbus -10.5 3\n</scene>\nAnswer: yes"
    assert [(p["class"], p["x"]) for p in parse_scene(text)] == [("car", 3.0), ("bus", -10.5)]


def test_nocoord_mode_roundtrip_and_scoring():
    from bev_vqa.data.spatial_cot import build_target, gt_scene_objects, system_prompt_for
    from bev_vqa.evaluation.cot_grounding import score_records

    rows = compact_objects(GT_OBJECTS)
    q = "How many moving cars are there?"
    target = build_target(rows, q, "1", "relevant_nocoord")
    assert target == "<scene>\ncar moving\n</scene>\nAnswer: 1"
    assert "'class status'" in system_prompt_for("relevant_nocoord")
    gt = gt_scene_objects(rows, q, "relevant_nocoord")
    assert gt == [{"class": "car", "x": None, "y": None, "status": "moving"}]
    assert parse_scene("<scene>\nbicycle with rider\ncar 3 4\nbus\n</scene>", with_coords=False) == [
        {"class": "bicycle", "x": None, "y": None, "status": "with rider"},
        {"class": "bus", "x": None, "y": None, "status": ""},
    ]
    scenes = {"s1": rows}
    rec = [{"sample_token": "s1", "question": q, "generated": "<scene>\ncar moving\ncar parked\n</scene>\nAnswer: 2"}]
    m = score_records(rec, scenes, "relevant_nocoord")
    assert "@2m" not in m and m["class_count_f1"] == round(2 * 0.5 * 1.0 / 1.5, 4)
    # the coordinate modes report the same position-free metric next to object F1
    rec_xy = [{"sample_token": "s1", "question": q, "generated": target.replace("car moving", "car 12 -4 moving")}]
    m_xy = score_records(rec_xy, scenes, "relevant")
    assert m_xy["@2m"]["f1"] == 1.0 and m_xy["class_count_f1"] == 1.0


def test_grounding_scorer():
    gt = [{"class": "car", "x": 10, "y": 0, "status": "moving"}, {"class": "pedestrian", "x": 5, "y": 5, "status": ""}]
    pred = [{"class": "car", "x": 11, "y": 0, "status": "moving"}, {"class": "car", "x": 30, "y": 0, "status": ""}]
    assert len(match_objects(pred, gt, 2.0)) == 1
    s = GroundingScorer(thresholds=(2.0,))
    s.add(pred, gt)
    m = s.summary()["@2m"]
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["f1"] == 0.5
    assert m["mean_position_error_m"] == pytest.approx(1.0)
    assert s.summary()["status_accuracy_of_matched"] == 1.0


@pytest.mark.parametrize("shape", [(8, 8), (18, 18), (25, 25)])
def test_grid_projector_shapes_and_geometry(shape):
    cfg = ProjectorConfig(arch_type="grid", pos_embed_type="2d_ego_metric", spatial_shape=shape,
                          projector_output_size=64, hidden_channels=16, grid_patch_channels=8)
    proj = build_projector(cfg)
    out = proj(torch.randn(1, 128, 200, 200))
    assert out.shape == (1, shape[0] * shape[1], 64)
    xy = proj.token_xy
    # first token: front-left (x>0, y>0); last token: back-right; symmetric grid
    assert xy[0, 0] > 0 and xy[0, 1] > 0 and xy[-1, 0] < 0 and xy[-1, 1] < 0
    assert torch.allclose(xy[0], -xy[-1])
