"""Spatial chain-of-thought: a metric, verifiable scene read-out before the answer.

Target text produced for training (ego frame: x forward, y left, metres, rounded):

    <scene>
    car 12 -4 moving
    pedestrian 5 2 standing
    traffic cone 8 1
    </scene>
    Answer: 2

The scene block is generated from nuScenes GT, so at test time the generated block can
be parsed back and scored against GT (object F1, position error, count error). The
same module formats (for training) and parses (for evaluation), so both always agree.
"""

import math
import re
from typing import Dict, Iterable, List, Optional, Sequence

from bev_vqa.constants import (
    COT_NOCOORD_SYSTEM_PROMPT, COT_SYSTEM_PROMPT, DRIVELM_EGO_COT_SYSTEM_PROMPT, DRIVELM_EGO_SYSTEM_PROMPT,
    VQA_SYSTEM_PROMPT,
)
from bev_vqa.utils.nuscenes_gt import DETECTION_CLASSES

SCENE_OPEN, SCENE_CLOSE = "<scene>", "</scene>"
ANSWER_PREFIX = "Answer: "

# Surface names (as used in NuScenes-QA questions) and their plural forms.
CLASS_NAMES = {
    "car": "car", "truck": "truck", "bus": "bus", "trailer": "trailer",
    "construction_vehicle": "construction vehicle", "pedestrian": "pedestrian",
    "motorcycle": "motorcycle", "bicycle": "bicycle", "traffic_cone": "traffic cone", "barrier": "barrier",
}
NAME_TO_CLASS = {v: k for k, v in CLASS_NAMES.items()}
_PLURALS = {
    "car": ["car", "cars"], "truck": ["truck", "trucks"], "bus": ["bus", "buses"],
    "trailer": ["trailer", "trailers"], "construction_vehicle": ["construction vehicle", "construction vehicles"],
    "pedestrian": ["pedestrian", "pedestrians", "people", "person"], "motorcycle": ["motorcycle", "motorcycles"],
    "bicycle": ["bicycle", "bicycles"], "traffic_cone": ["traffic cone", "traffic cones"],
    "barrier": ["barrier", "barriers"],
}
_GENERIC_WORDS = ("thing", "things", "object", "objects")

# nuScenes attribute -> short status word (vocabulary of NuScenes-QA status questions).
STATUS_WORDS = {
    "vehicle.moving": "moving", "vehicle.parked": "parked", "vehicle.stopped": "stopped",
    "cycle.with_rider": "with rider", "cycle.without_rider": "without rider",
    "pedestrian.moving": "moving", "pedestrian.standing": "standing",
    "pedestrian.sitting_lying_down": "sitting",
}

_LINE_RE = re.compile(
    r"^\s*(?P<name>" + "|".join(sorted(map(re.escape, NAME_TO_CLASS), key=len, reverse=True)) + r")"
    r"\s+(?P<x>-?\d+(?:\.\d+)?)\s+(?P<y>-?\d+(?:\.\d+)?)(?:\s+(?P<status>.+?))?\s*$"
)
# Lines without coordinates ('car moving'), for the no-coordinates ablation.
_STATUS_ALTS = "|".join(sorted(map(re.escape, set(STATUS_WORDS.values())), key=len, reverse=True))
_NOCOORD_LINE_RE = re.compile(
    r"^\s*(?P<name>" + "|".join(sorted(map(re.escape, NAME_TO_CLASS), key=len, reverse=True)) + r")"
    r"(?:\s+(?P<status>" + _STATUS_ALTS + r"))?\s*$"
)


def compact_objects(objects: Iterable[Dict], range_m: float = 50.0, min_points: int = 1) -> List[List]:
    """GT objects -> [[class, x, y, status_or_empty], ...] sorted by distance (stored per sample)."""
    out = []
    for o in objects:
        if o.get("class") is None or abs(o["x"]) >= range_m or abs(o["y"]) >= range_m:
            continue
        if o.get("num_pts", 1) < min_points:
            continue
        status = next((STATUS_WORDS[a] for a in o.get("attributes", []) if a in STATUS_WORDS), "")
        out.append([o["class"], round(o["x"], 1), round(o["y"], 1), status])
    out.sort(key=lambda r: math.hypot(r[1], r[2]))
    return out


def classes_in_question(question: str) -> Optional[set]:
    """Detection classes mentioned in a question; None if it is generic ('things', 'objects')."""
    q = " " + question.lower().replace("-", " ") + " "
    found = {cls for cls, forms in _PLURALS.items() if any(f" {f} " in q or f" {f}s " in q or f" {f}?" in q for f in forms)}
    if not found or any(f" {w} " in q or f" {w}?" in q for w in _GENERIC_WORDS):
        return None
    return found


def format_scene(
    objects: Sequence[Sequence],
    question: Optional[str] = None,
    mode: str = "all",
    max_objects: int = 20,
    with_coords: bool = True,
) -> str:
    """Scene block for compact objects.

    mode: "all" lists the nearest max_objects objects; "relevant" keeps only classes
    named in the question (all classes if the question is generic).
    with_coords=False drops positions (ablation: does the metric part matter?).
    """
    rows = list(objects)
    if mode == "relevant" and question is not None:
        wanted = classes_in_question(question)
        if wanted is not None:
            rows = [r for r in rows if r[0] in wanted]
    elif mode != "all":
        raise ValueError(f"unknown mode {mode}")
    lines = []
    for cls, x, y, status in rows[:max_objects]:
        parts = [CLASS_NAMES[cls]]
        if with_coords:
            parts += [str(int(round(x))), str(int(round(y)))]
        if status:
            parts.append(status)
        lines.append(" ".join(parts))
    return SCENE_OPEN + "\n" + "\n".join(lines) + ("\n" if lines else "") + SCENE_CLOSE


def format_target(scene_block: str, answer: str) -> str:
    return f"{scene_block}\n{ANSWER_PREFIX}{answer}"


def parse_scene(text: str, with_coords: bool = True) -> List[Dict]:
    """Parses the scene block of generated text; malformed lines are skipped.

    with_coords=False parses 'class [status]' lines; their x and y are None.
    """
    if SCENE_OPEN in text:
        text = text.split(SCENE_OPEN, 1)[1]
    text = text.split(SCENE_CLOSE, 1)[0]
    text = text.split(ANSWER_PREFIX.strip(), 1)[0]
    objs = []
    for line in text.splitlines():
        if not with_coords:
            m = _NOCOORD_LINE_RE.match(line)
            if m:
                objs.append({"class": NAME_TO_CLASS[m.group("name")], "x": None, "y": None,
                             "status": (m.group("status") or "").strip()})
            continue
        m = _LINE_RE.match(line)
        if m:
            objs.append({
                "class": NAME_TO_CLASS[m.group("name")],
                "x": float(m.group("x")), "y": float(m.group("y")),
                "status": (m.group("status") or "").strip(),
            })
    return objs


__all__ = [
    "DETECTION_CLASSES", "CLASS_NAMES", "STATUS_WORDS", "compact_objects", "classes_in_question",
    "format_scene", "format_target", "parse_scene", "SCENE_OPEN", "SCENE_CLOSE", "ANSWER_PREFIX",
]


# cot_mode -> (object selection passed to format_scene, whether lines carry x y).
_COT_LAYOUTS = {
    "relevant": ("relevant", True),
    "all": ("all", True),
    "relevant_nocoord": ("relevant", False),  # ablation: same objects, no metric positions
}
COT_MODES = ("none",) + tuple(_COT_LAYOUTS)


def cot_has_coords(cot_mode: str) -> bool:
    return _COT_LAYOUTS[cot_mode][1]


TASKS = ("nuscenes_qa", "drivelm")


def system_prompt_for(cot_mode: str, task: str = "nuscenes_qa") -> str:
    """System prompt shared by training and evaluation for a given task and target format."""
    if cot_mode not in COT_MODES:
        raise ValueError(f"cot_mode must be one of {COT_MODES}, got {cot_mode!r}")
    if task not in TASKS:
        raise ValueError(f"task must be one of {TASKS}, got {task!r}")
    if task == "drivelm":
        if cot_mode == "relevant_nocoord":
            raise ValueError("the no-coordinates ablation is defined for NuScenes-QA only")
        return DRIVELM_EGO_SYSTEM_PROMPT if cot_mode == "none" else DRIVELM_EGO_COT_SYSTEM_PROMPT
    if cot_mode == "none":
        return VQA_SYSTEM_PROMPT
    return COT_SYSTEM_PROMPT if cot_has_coords(cot_mode) else COT_NOCOORD_SYSTEM_PROMPT


def build_target(rows: Sequence[Sequence], question: str, answer: str, cot_mode: str, max_objects: int = 20) -> str:
    """Training target text: the bare answer, or scene block + 'Answer: <answer>'."""
    if cot_mode == "none":
        return str(answer)
    select, coords = _COT_LAYOUTS[cot_mode]
    return format_target(format_scene(rows, question, select, max_objects, with_coords=coords), str(answer))


def gt_scene_objects(rows: Sequence[Sequence], question: str, cot_mode: str, max_objects: int = 20) -> List[Dict]:
    """The objects the target scene block lists, parsed back (same rounding as a prediction)."""
    select, coords = _COT_LAYOUTS[cot_mode]
    return parse_scene(format_scene(rows, question, select, max_objects, with_coords=coords), with_coords=coords)
