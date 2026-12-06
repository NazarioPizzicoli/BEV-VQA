"""DriveLM-nuScenes camera tags -> ego-frame coordinates readable from the BEV map.

DriveLM points at objects with tags like ``<c1,CAM_BACK,1088.3,497.5>``: a camera and a
pixel. A BEV-only model cannot read pixels, so each tag is matched to a nuScenes 3D box
and rewritten as ``<c1,-12.5,3.0>``: x forward, y left, metres, in the ego frame of the
keyframe (the frame of ``features_fused``).

Matching: every annotated box of the keyframe is projected into the tag's camera; the
tag gets the box whose projected 2D extent has the highest IoU with DriveLM's
``2d_bbox``, among the boxes of a compatible category, if that IoU reaches a threshold.
Tags that do not match (traffic lights and signs have no 3D box in nuScenes) keep only
their camera: ``<c3,CAM_FRONT>``.
"""

import json
import logging
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from bev_vqa.utils.nuscenes_gt import quat_to_rot

logger = logging.getLogger(__name__)

TAG_RE = re.compile(r"<(c\d+),(CAM_[A-Z_]+),(-?[\d.]+),(-?[\d.]+)>")
CAMERAS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")
IMAGE_W, IMAGE_H = 1600, 900
COORD_STEP_M = 0.5


def category_compatible(drivelm_category: str, nuscenes_category: str) -> bool:
    """Whether a DriveLM key-object category can be this nuScenes box."""
    cyc = nuscenes_category.startswith(("vehicle.bicycle", "vehicle.motorcycle"))
    if drivelm_category == "Vehicle":
        return nuscenes_category.startswith("vehicle.") and not cyc
    if drivelm_category == "Cycle":
        return cyc
    if drivelm_category == "Pedestrian":
        return nuscenes_category.startswith("human.")
    if drivelm_category == "Others":
        return True
    return False  # "Traffic element": lights and signs are not annotated in 3D


def box_corners_ego(obj: Dict) -> np.ndarray:
    """8 corners [8, 3] of a box from load_ego_frame_objects (size is [w, l, h])."""
    w, l, h = obj["size"]
    xs = np.array([1, 1, 1, 1, -1, -1, -1, -1]) * l / 2
    ys = np.array([1, -1, -1, 1, 1, -1, -1, 1]) * w / 2
    zs = np.array([1, 1, -1, -1, 1, 1, -1, -1]) * h / 2
    c, s = np.cos(obj["yaw"]), np.sin(obj["yaw"])
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return (rot @ np.stack([xs, ys, zs])).T + np.array([obj["x"], obj["y"], obj["z"]])


def project_box(corners_ego: np.ndarray, lidar_ego_pose: Dict, cam: Dict) -> Optional[Tuple[float, float, float, float]]:
    """Projected 2D extent (x1, y1, x2, y2), clipped to the image, or None if not visible.

    corners_ego are in the ego frame of the keyframe (LIDAR_TOP ego pose); ``cam`` holds the
    camera's own ego pose and calibration, because the camera fires at a slightly different time.
    """
    g = corners_ego @ quat_to_rot(lidar_ego_pose["rotation"]).T + np.asarray(lidar_ego_pose["translation"])
    e = (g - np.asarray(cam["ego_translation"])) @ quat_to_rot(cam["ego_rotation"])
    p = (e - np.asarray(cam["sensor_translation"])) @ quat_to_rot(cam["sensor_rotation"])
    in_front = p[:, 2] > 0.1
    if not in_front.any():
        return None
    uv = (np.asarray(cam["intrinsic"]) @ p[in_front].T).T
    uv = uv[:, :2] / uv[:, 2:3]
    x1, y1 = np.clip(uv.min(0), 0, [IMAGE_W, IMAGE_H])
    x2, y2 = np.clip(uv.max(0), 0, [IMAGE_W, IMAGE_H])
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None
    return float(x1), float(y1), float(x2), float(y2)


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_tag(info: Dict, camera: str, sample: Dict, cams: Dict[str, Dict], min_iou: float) -> Dict:
    """Best compatible nuScenes box for one DriveLM key object."""
    out = {"camera": camera, "category": info.get("Category"), "matched": False, "iou": 0.0}
    bbox = info.get("2d_bbox")
    if bbox is None or camera not in cams or info.get("Category") == "Traffic element":
        return out
    best, best_iou = None, 0.0
    for obj in sample["objects"]:
        if not category_compatible(info["Category"], obj["category"]):
            continue
        proj = project_box(box_corners_ego(obj), sample["ego_pose"], cams[camera])
        if proj is None:
            continue
        v = iou(proj, bbox)
        if v > best_iou:
            best, best_iou = obj, v
    out["iou"] = round(best_iou, 3)
    if best is not None and best_iou >= min_iou:
        out.update({
            "matched": True,
            "x": float(best["x"]), "y": float(best["y"]),
            "nuscenes_category": best["category"], "class": best["class"],
            "instance": best["instance"],
        })
    return out


def round_coord(v: float, step: float = COORD_STEP_M) -> float:
    r = round(v / step) * step
    return 0.0 if r == 0 else r


def ego_tag(tag_id: str, match: Dict) -> str:
    if match.get("matched"):
        return f"<{tag_id},{round_coord(match['x']):.1f},{round_coord(match['y']):.1f}>"
    return f"<{tag_id},{match['camera']}>"


def rewrite_text(text: str, frame_matches: Dict[str, Dict]) -> Tuple[str, int]:
    """Replaces every camera tag; returns the new text and the number of tags left unknown."""
    unknown = 0

    def sub(m: re.Match) -> str:
        nonlocal unknown
        match = frame_matches.get(m.group(0))
        if match is None:
            unknown += 1
            return f"<{m.group(1)},{m.group(2)}>"
        return ego_tag(m.group(1), match)

    return TAG_RE.sub(sub, text), unknown


def load_camera_calibration(nuscenes_root: str, sample_tokens: Iterable[str], version: str = "v1.0-trainval") -> Dict[str, Dict[str, Dict]]:
    """{sample_token: {CAM_X: ego pose + calibration of that camera's keyframe image}}."""
    meta = Path(nuscenes_root) / version
    wanted = set(sample_tokens)
    with open(meta / "sample_data.json") as f:
        rows = [sd for sd in json.load(f)
                if sd["sample_token"] in wanted and sd.get("is_key_frame") and sd["filename"].startswith("samples/CAM_")]
    with open(meta / "ego_pose.json") as f:
        need = {sd["ego_pose_token"] for sd in rows}
        ego = {e["token"]: e for e in json.load(f) if e["token"] in need}
    with open(meta / "calibrated_sensor.json") as f:
        calib = {c["token"]: c for c in json.load(f)}
    out: Dict[str, Dict[str, Dict]] = {}
    for sd in rows:
        channel = sd["filename"].split("/")[1]
        e, c = ego[sd["ego_pose_token"]], calib[sd["calibrated_sensor_token"]]
        out.setdefault(sd["sample_token"], {})[channel] = {
            "ego_translation": e["translation"], "ego_rotation": e["rotation"],
            "sensor_translation": c["translation"], "sensor_rotation": c["rotation"],
            "intrinsic": c["camera_intrinsic"],
        }
    return out
