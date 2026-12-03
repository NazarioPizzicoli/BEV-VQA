"""nuScenes ground truth in the ego frame, read from the raw v1.0 JSON tables.

No nuscenes-devkit dependency. For every keyframe (sample) it returns the annotated
objects with their position in the ego frame of that keyframe (LIDAR_TOP ego pose):
x forward, y left, z up, in metres. The compact per-sample result is cached to disk,
because the raw tables take a few minutes and several GB of RAM to parse.

Used by the BEV feature probes and by the spatial chain-of-thought builder.
"""

import json
import logging
import math
import pickle
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# Standard nuScenes detection classes (same mapping as the official detection benchmark).
DETECTION_CLASSES = [
    "car", "truck", "bus", "trailer", "construction_vehicle",
    "pedestrian", "motorcycle", "bicycle", "traffic_cone", "barrier",
]
_PREFIX_TO_CLASS = [
    ("vehicle.car", "car"),
    ("vehicle.truck", "truck"),
    ("vehicle.bus", "bus"),
    ("vehicle.trailer", "trailer"),
    ("vehicle.construction", "construction_vehicle"),
    ("human.pedestrian", "pedestrian"),
    ("vehicle.motorcycle", "motorcycle"),
    ("vehicle.bicycle", "bicycle"),
    ("movable_object.trafficcone", "traffic_cone"),
    ("movable_object.barrier", "barrier"),
]


def category_to_class(category_name: str) -> Optional[str]:
    for prefix, cls in _PREFIX_TO_CLASS:
        if category_name.startswith(prefix):
            return cls
    return None


def quat_to_rot(q: List[float]) -> np.ndarray:
    """Rotation matrix from a nuScenes quaternion [w, x, y, z]."""
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _load_table(meta_dir: Path, name: str) -> List[Dict]:
    logger.info(f"Reading {name}.json ...")
    with open(meta_dir / f"{name}.json") as f:
        return json.load(f)


def build_ego_frame_objects(nuscenes_root: str, version: str = "v1.0-trainval") -> Dict[str, Dict]:
    """Parses the raw tables; returns {sample_token: {"scene_token", "timestamp", "ego_pose", "objects"}}.

    Each object: {"class", "category", "x", "y", "z", "yaw", "size" [w, l, h],
    "attributes" [names], "num_pts" (lidar + radar), "visibility" (token), "instance"}.
    """
    meta = Path(nuscenes_root) / version
    # The two big tables are parsed one at a time and reduced immediately, to keep peak RAM low.
    sample_ego = {}  # keyframe sample -> ego pose of its LIDAR_TOP sample_data
    for sd in _load_table(meta, "sample_data"):
        if sd.get("is_key_frame") and "LIDAR_TOP" in sd.get("filename", ""):
            sample_ego[sd["sample_token"]] = sd["ego_pose_token"]
    needed = set(sample_ego.values())
    ego_poses = {e["token"]: e for e in _load_table(meta, "ego_pose") if e["token"] in needed}
    samples = _load_table(meta, "sample")
    annotations = _load_table(meta, "sample_annotation")
    instances = {i["token"]: i for i in _load_table(meta, "instance")}
    categories = {c["token"]: c["name"] for c in _load_table(meta, "category")}
    attributes = {a["token"]: a["name"] for a in _load_table(meta, "attribute")}

    out: Dict[str, Dict] = {}
    for s in samples:
        ep = ego_poses[sample_ego[s["token"]]]
        out[s["token"]] = {
            "scene_token": s["scene_token"],
            "timestamp": s["timestamp"],
            "ego_pose": {"translation": ep["translation"], "rotation": ep["rotation"]},
            "objects": [],
        }

    rot_cache: Dict[str, np.ndarray] = {}
    for ann in annotations:
        rec = out.get(ann["sample_token"])
        if rec is None:
            continue
        st = ann["sample_token"]
        if st not in rot_cache:
            rot_cache[st] = quat_to_rot(rec["ego_pose"]["rotation"]).T  # global -> ego
        r_inv = rot_cache[st]
        p_global = np.asarray(ann["translation"], dtype=np.float64)
        p_ego = r_inv @ (p_global - np.asarray(rec["ego_pose"]["translation"], dtype=np.float64))
        r_box = r_inv @ quat_to_rot(ann["rotation"])
        category = categories[instances[ann["instance_token"]]["category_token"]]
        rec["objects"].append({
            "class": category_to_class(category),
            "category": category,
            "x": float(p_ego[0]), "y": float(p_ego[1]), "z": float(p_ego[2]),
            "yaw": float(math.atan2(r_box[1, 0], r_box[0, 0])),
            "size": [float(v) for v in ann["size"]],
            "attributes": [attributes[a] for a in ann.get("attribute_tokens", [])],
            "num_pts": int(ann.get("num_lidar_pts", 0)) + int(ann.get("num_radar_pts", 0)),
            "visibility": ann.get("visibility_token", ""),
            "instance": ann["instance_token"],
        })
    return out


def load_ego_frame_objects(
    nuscenes_root: str,
    version: str = "v1.0-trainval",
    cache_path: Optional[str] = None,
) -> Dict[str, Dict]:
    """Cached wrapper of build_ego_frame_objects."""
    cache = Path(cache_path) if cache_path else Path(nuscenes_root) / f".bev_vqa_ego_objects_{version}.pkl"
    if cache.exists():
        with open(cache, "rb") as f:
            return pickle.load(f)
    data = build_ego_frame_objects(nuscenes_root, version)
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with open(cache, "wb") as f:
            pickle.dump(data, f)
        logger.info(f"Cached ego-frame objects to {cache}")
    except OSError as e:
        logger.warning(f"Could not write cache {cache}: {e}")
    return data
