"""DriveLM ego-tag conversion and DriveLM metrics."""

import math

import numpy as np
import pytest

from bev_vqa.data.drivelm_ego import (
    box_corners_ego, category_compatible, ego_tag, iou, match_tag, project_box, rewrite_text, round_coord,
)
from bev_vqa.evaluation.drivelm import ego_tags, match_points, score_drivelm, tag_scores, token_f1

IDENTITY = [1.0, 0.0, 0.0, 0.0]


def _front_camera():
    """Camera at the ego origin looking forward: camera z = ego x, camera x = -ego y, camera y = -ego z."""
    # Rotation camera -> ego, as a quaternion [w, x, y, z]: columns are camera axes in ego coordinates.
    rot = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)
    w = math.sqrt(1 + np.trace(rot)) / 2
    q = [w, (rot[2, 1] - rot[1, 2]) / (4 * w), (rot[0, 2] - rot[2, 0]) / (4 * w), (rot[1, 0] - rot[0, 1]) / (4 * w)]
    return {"ego_translation": [0, 0, 0], "ego_rotation": IDENTITY, "sensor_translation": [0, 0, 0],
            "sensor_rotation": q, "intrinsic": [[1000, 0, 800], [0, 1000, 450], [0, 0, 1]]}


def _obj(x, y, category="vehicle.car", cls="car"):
    return {"x": x, "y": y, "z": 0.0, "yaw": 0.0, "size": [2.0, 4.0, 1.5], "category": category,
            "class": cls, "instance": f"i{x}_{y}"}


def test_projection_centre_and_side():
    cam = _front_camera()
    pose = {"translation": [0, 0, 0], "rotation": IDENTITY}
    box = project_box(box_corners_ego(_obj(20, 0)), pose, cam)
    assert box is not None
    cx = (box[0] + box[2]) / 2
    assert abs(cx - 800) < 1  # straight ahead -> image centre
    left = project_box(box_corners_ego(_obj(20, 5)), pose, cam)
    assert (left[0] + left[2]) / 2 < 800  # y left -> left half of the image
    assert project_box(box_corners_ego(_obj(-20, 0)), pose, cam) is None  # behind the camera


def test_match_tag_picks_overlapping_compatible_box():
    cam = _front_camera()
    pose = {"translation": [0, 0, 0], "rotation": IDENTITY}
    target = _obj(20, 0)
    sample = {"ego_pose": pose, "objects": [target, _obj(20, 8), _obj(20, 0, "human.pedestrian.adult", "pedestrian")]}
    bbox = project_box(box_corners_ego(target), pose, cam)
    r = match_tag({"Category": "Vehicle", "2d_bbox": list(bbox)}, "CAM_FRONT", sample, {"CAM_FRONT": cam}, 0.5)
    assert r["matched"] and r["x"] == 20 and r["y"] == 0 and r["nuscenes_category"] == "vehicle.car"
    light = match_tag({"Category": "Traffic element", "2d_bbox": list(bbox)}, "CAM_FRONT", sample, {"CAM_FRONT": cam}, 0.5)
    assert not light["matched"]


def test_category_compatibility():
    assert category_compatible("Vehicle", "vehicle.truck")
    assert not category_compatible("Vehicle", "vehicle.bicycle")
    assert category_compatible("Cycle", "vehicle.motorcycle")
    assert category_compatible("Pedestrian", "human.pedestrian.adult")
    assert not category_compatible("Traffic element", "movable_object.barrier")


def test_iou():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)
    assert iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(1 / 3)
    assert iou([0, 0, 1, 1], [2, 2, 3, 3]) == 0.0


def test_rewrite_text_and_rounding():
    matches = {
        "<c1,CAM_BACK,1088.3,497.5>": {"matched": True, "x": -12.26, "y": 3.74, "camera": "CAM_BACK"},
        "<c3,CAM_FRONT,1043.2,82.2>": {"matched": False, "camera": "CAM_FRONT"},
    }
    text, unknown = rewrite_text("Is <c1,CAM_BACK,1088.3,497.5> near <c3,CAM_FRONT,1043.2,82.2>?", matches)
    assert text == "Is <c1,-12.5,3.5> near <c3,CAM_FRONT>?" and unknown == 0
    assert round_coord(-0.2) == 0.0 and ego_tag("c2", {"matched": True, "x": 0.1, "y": -0.1}) == "<c2,0.0,0.0>"
    _, unknown = rewrite_text("<c9,CAM_FRONT,1.0,2.0>", matches)
    assert unknown == 1


def test_token_f1_and_tags():
    assert token_f1("Moving.", "moving") == 1.0
    assert token_f1("going straight fast", "going straight slowly") == pytest.approx(2 / 3)
    assert ego_tags("<c1,-12.5,3.0> and <c2,CAM_FRONT> and <c3,4.0,-1.5>") == [(-12.5, 3.0), (4.0, -1.5)]
    assert match_points([(0, 0), (10, 0)], [(1, 0), (30, 0)], 2.0) == 1
    recs = [{"prediction": "<c1,1.0,0.0>", "ground_truth": "<c1,0.0,0.0>, <c2,9.0,9.0>"},
            {"prediction": "yes", "ground_truth": "no"}]
    t = tag_scores(recs)
    assert t["num_questions"] == 1 and t["@2m"]["precision"] == 1.0 and t["@2m"]["recall"] == 0.5


def test_score_drivelm_without_nlg():
    recs = [{"category": "perception", "prediction": "moving", "ground_truth": "Moving."},
            {"category": "planning", "prediction": "stop", "ground_truth": "keep going"}]
    s = score_drivelm(recs, with_nlg=False)
    assert s["per_category"]["perception"]["token_f1"] == 100.0
    assert s["per_category"]["planning"]["token_f1"] == 0.0
    assert s["overall"]["token_f1_macro"] == 50.0


def test_drivelm_prompts_and_judge_parse():
    from bev_vqa.data.spatial_cot import system_prompt_for

    assert "<cN,x,y>" in system_prompt_for("none", "drivelm")
    assert "<scene>" in system_prompt_for("all", "drivelm")
    with pytest.raises(ValueError):
        system_prompt_for("relevant_nocoord", "drivelm")
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("judge_drivelm", Path(__file__).parents[1] / "scripts" / "judge_drivelm.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.parse_score("78") == 78 and mod.parse_score(" Score: 100.") == 100 and mod.parse_score("n/a") is None
    assert mod.parse_score("250") is None and mod.parse_score("-20") is None
    assert "Output the number onlyThis is the correct answer: A" in mod.JUDGE_PROMPT.format(gt="A", pred="B")
