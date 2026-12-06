"""Scores a generated spatial chain-of-thought against nuScenes GT.

Matching: per class, greedy nearest-pair assignment in the ego plane, accepted if the
centre distance is within the threshold (V2V-LLM-style grounding F1). Reports, per
threshold, precision / recall / F1 and the mean position error of matched pairs, plus
the absolute error of per-class counts and a position-free class-count F1 (objects of a
class matched up to the smaller of the two counts), which also scores lists without
coordinates.
"""

import math
from collections import defaultdict
from typing import Dict, List, Sequence

from bev_vqa.utils.nuscenes_gt import DETECTION_CLASSES


def match_objects(pred: Sequence[Dict], gt: Sequence[Dict], threshold: float) -> List[tuple]:
    """Returns matched (pred_idx, gt_idx, distance) pairs, same class, distance <= threshold."""
    pairs = []
    for cls in {p["class"] for p in pred} & {g["class"] for g in gt}:
        pi = [i for i, p in enumerate(pred) if p["class"] == cls]
        gi = [j for j, g in enumerate(gt) if g["class"] == cls]
        cand = sorted(
            (math.hypot(pred[i]["x"] - gt[j]["x"], pred[i]["y"] - gt[j]["y"]), i, j) for i in pi for j in gi
        )
        used_p, used_g = set(), set()
        for d, i, j in cand:
            if d > threshold:
                break
            if i not in used_p and j not in used_g:
                used_p.add(i)
                used_g.add(j)
                pairs.append((i, j, d))
    return pairs


class GroundingScorer:
    """Accumulates detection-style grounding metrics over many generated scene blocks."""

    def __init__(self, thresholds: Sequence[float] = (2.0, 4.0)) -> None:
        self.thresholds = tuple(thresholds)
        self.tp = defaultdict(int)
        self.fp = defaultdict(int)
        self.fn = defaultdict(int)
        self.err_sum = defaultdict(float)
        self.cls_tp = defaultdict(lambda: defaultdict(int))
        self.cls_np = defaultdict(lambda: defaultdict(int))
        self.cls_ng = defaultdict(lambda: defaultdict(int))
        self.count_abs_err = defaultdict(float)
        self.count_n = 0
        self.status_correct = 0
        self.status_total = 0
        self.cnt_tp = self.cnt_np = self.cnt_ng = 0

    def add(self, pred: Sequence[Dict], gt: Sequence[Dict]) -> None:
        for t in self.thresholds:
            pairs = match_objects(pred, gt, t)
            self.tp[t] += len(pairs)
            self.fp[t] += len(pred) - len(pairs)
            self.fn[t] += len(gt) - len(pairs)
            self.err_sum[t] += sum(d for _, _, d in pairs)
            for i, _, _ in pairs:
                self.cls_tp[t][pred[i]["class"]] += 1
            for p in pred:
                self.cls_np[t][p["class"]] += 1
            for g in gt:
                self.cls_ng[t][g["class"]] += 1
            if t == self.thresholds[-1]:
                for i, j, _ in pairs:
                    if gt[j].get("status"):
                        self.status_total += 1
                        self.status_correct += int(pred[i].get("status", "") == gt[j]["status"])
        for cls in DETECTION_CLASSES:
            n_p = sum(p["class"] == cls for p in pred)
            n_g = sum(g["class"] == cls for g in gt)
            self.count_abs_err[cls] += abs(n_p - n_g)
            self.cnt_tp += min(n_p, n_g)
        self.cnt_np += len(pred)
        self.cnt_ng += len(gt)
        self.count_n += 1

    def summary(self) -> Dict:
        out = {"num_scenes": self.count_n}
        for t in self.thresholds:
            tp, fp, fn = self.tp[t], self.fp[t], self.fn[t]
            p = tp / (tp + fp) if tp + fp else 0.0
            r = tp / (tp + fn) if tp + fn else 0.0
            per_class = {}
            for cls in DETECTION_CLASSES:
                ctp, cnp, cng = self.cls_tp[t][cls], self.cls_np[t][cls], self.cls_ng[t][cls]
                cp = ctp / cnp if cnp else 0.0
                cr = ctp / cng if cng else 0.0
                per_class[cls] = round(2 * cp * cr / (cp + cr), 4) if cp + cr else 0.0
            out[f"@{t:g}m"] = {
                "precision": round(p, 4), "recall": round(r, 4),
                "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
                "mean_position_error_m": round(self.err_sum[t] / tp, 3) if tp else None,
                "f1_per_class": per_class,
            }
        cp = self.cnt_tp / self.cnt_np if self.cnt_np else 0.0
        cr = self.cnt_tp / self.cnt_ng if self.cnt_ng else 0.0
        out["class_count_f1"] = round(2 * cp * cr / (cp + cr), 4) if cp + cr else 0.0
        out["count_mae_per_class"] = {c: round(v / max(self.count_n, 1), 3) for c, v in self.count_abs_err.items()}
        out["status_accuracy_of_matched"] = round(self.status_correct / self.status_total, 4) if self.status_total else None
        return out


def score_records(records: Sequence[Dict], scenes: Dict[str, List], cot_mode: str, max_objects: int = 20) -> Dict:
    """Grounding metrics of generated scene blocks against the GT block of each question.

    The GT is always the question's own sample, so with a shuffled BEV map the score
    shows how much the listed objects come from the map.

    Lists without coordinates (cot_mode="relevant_nocoord") get only the position-free
    metrics: class-count F1 and count error.
    """
    from bev_vqa.data.spatial_cot import cot_has_coords, gt_scene_objects, parse_scene

    coords = cot_has_coords(cot_mode)
    scorer = GroundingScorer() if coords else GroundingScorer(thresholds=())
    for r in records:
        gt = gt_scene_objects(scenes.get(r["sample_token"], []), r["question"], cot_mode, max_objects)
        scorer.add(parse_scene(r["generated"], with_coords=coords), gt)
    return scorer.summary()
