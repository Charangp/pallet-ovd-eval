"""Matching, recall/precision per subset, threshold sweeps and confidence intervals."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .data import Dataset, GTBox, Prediction


def iou(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


# How a prediction is matched to a ground-truth pallet:
#   "iou"  - standard: IoU >= 0.5 (labels and predictions box the same thing)
#   "base" - for datasets that label only the pallet at the bottom of the load, while detectors box the whole
#            load: the prediction must cover the pallet, its bottom edge must sit on the pallet, and it must
#            not be much wider than the pallet (one box over a whole row does not count as finding each pallet).
#   "area" - like "base" but without the width limit: counts a pallet as found even when one box covers
#            several neighbouring pallets (the pallet *area* was found, but not the single pallet).
MATCH_MODE = "iou"


def base_match(pred: tuple[float, ...], gt: tuple[float, ...], width_limit: bool = True) -> float:
    """Fraction of the labelled pallet covered by the prediction, or 0 if the box does not sit on the pallet."""
    ix1, iy1 = max(pred[0], gt[0]), max(pred[1], gt[1])
    ix2, iy2 = min(pred[2], gt[2]), min(pred[3], gt[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    gt_w, gt_h = gt[2] - gt[0], gt[3] - gt[1]
    if inter == 0 or gt_w <= 0 or gt_h <= 0:
        return 0.0
    covered = inter / (gt_w * gt_h)
    pred_h = pred[3] - pred[1]
    bottom_ok = abs(pred[3] - gt[3]) <= max(0.15 * pred_h, 2 * gt_h)
    width_ok = (not width_limit) or (pred[2] - pred[0]) <= 1.6 * gt_w
    return covered if (bottom_ok and width_ok) else 0.0


def similarity(pred: tuple[float, ...], gt: tuple[float, ...]) -> float:
    if MATCH_MODE == "base":
        return base_match(pred, gt)
    if MATCH_MODE == "area":
        return base_match(pred, gt, width_limit=False)
    return iou(pred, gt)


def nms(preds: list[Prediction], iou_thr: float = 0.5) -> list[Prediction]:
    """Class-agnostic non-maximum suppression, used when several prompts are merged."""
    keep: list[Prediction] = []
    for p in sorted(preds, key=lambda p: p.score, reverse=True):
        if all(iou(p.box, k.box) < iou_thr for k in keep):
            keep.append(p)
    return keep


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion. Honest error bars for small subsets."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


@dataclass
class MatchResult:
    """Outcome of matching one set of predictions against the ground truth at one threshold."""

    matched_gt: set[int]           # indices into dataset.boxes that were found
    tp_preds: list[Prediction]
    fp_preds: list[Prediction]
    missed_gt: list[GTBox]


def match(dataset: Dataset, preds: list[Prediction], score_thr: float, iou_thr: float = 0.5) -> MatchResult:
    """Greedy matching per image: highest-scoring prediction first, each GT box used at most once."""
    gt_index = {id(b): i for i, b in enumerate(dataset.boxes)}
    by_file: dict[str, list[Prediction]] = {}
    for p in preds:
        if p.score >= score_thr:
            by_file.setdefault(p.file, []).append(p)

    matched: set[int] = set()
    tps, fps = [], []
    for file in dataset.files:
        gts = dataset.boxes_for(file)
        used = [False] * len(gts)
        for p in sorted(by_file.get(file, []), key=lambda p: p.score, reverse=True):
            best_j, best_iou = -1, iou_thr
            for j, g in enumerate(gts):
                if not used[j]:
                    v = similarity(p.box, g.box)
                    if v >= best_iou:
                        best_j, best_iou = j, v
            if best_j >= 0:
                used[best_j] = True
                matched.add(gt_index[id(gts[best_j])])
                tps.append(p)
            else:
                fps.append(p)
    missed = [b for i, b in enumerate(dataset.boxes) if i not in matched]
    return MatchResult(matched, tps, fps, missed)


@dataclass
class SubsetScores:
    subset: str
    n_gt: int
    found: int
    recall: float
    recall_ci: tuple[float, float]
    precision: float
    n_pred: int


def subset_scores(dataset: Dataset, result: MatchResult) -> list[SubsetScores]:
    """Recall per GT subset (plain / wrapped / other tags) and precision per image group.

    Recall is box-level: of all wrapped pallets, how many were found.
    Precision is image-level: on images that contain a wrapped pallet, how many detections were correct.
    """
    tags = {"wrapped", "plain"} | {t for b in dataset.boxes for t in b.tags}
    out = []
    for tag in sorted(tags, key=lambda t: (t not in ("plain", "wrapped"), t)):
        idx = [i for i, b in enumerate(dataset.boxes) if (b.subset == tag if tag in ("plain", "wrapped") else tag in b.tags)]
        if not idx:
            continue
        found = sum(1 for i in idx if i in result.matched_gt)
        files = {dataset.boxes[i].file for i in idx}
        tp = sum(1 for p in result.tp_preds if p.file in files)
        fp = sum(1 for p in result.fp_preds if p.file in files)
        out.append(
            SubsetScores(
                subset=tag,
                n_gt=len(idx),
                found=found,
                recall=found / len(idx),
                recall_ci=wilson_interval(found, len(idx)),
                precision=tp / (tp + fp) if tp + fp else float("nan"),
                n_pred=tp + fp,
            )
        )
    total_found = len(result.matched_gt)
    n = len(dataset.boxes)
    n_pred = len(result.tp_preds) + len(result.fp_preds)
    out.insert(
        0,
        SubsetScores(
            "all", n, total_found, total_found / n if n else float("nan"), wilson_interval(total_found, n),
            len(result.tp_preds) / n_pred if n_pred else float("nan"), n_pred,
        ),
    )
    return out


def pr_curve(dataset: Dataset, preds: list[Prediction], subset: str = "all", iou_thr: float = 0.5, steps: int = 41):
    """Recall and precision over a range of score thresholds, for one subset."""
    thresholds = np.linspace(0.0, 1.0, steps)
    recalls, precisions = [], []
    for t in thresholds:
        scores = {s.subset: s for s in subset_scores(dataset, match(dataset, preds, float(t), iou_thr))}
        s = scores.get(subset)
        recalls.append(s.recall if s else float("nan"))
        precisions.append(s.precision if s else float("nan"))
    return thresholds, np.array(recalls), np.array(precisions)


def best_threshold_for_recall(dataset: Dataset, preds: list[Prediction], target_recall: float, subset: str = "wrapped",
                              iou_thr: float = 0.5) -> float | None:
    """Highest score threshold that still reaches the target recall on a subset (keeps false positives low)."""
    thresholds, recalls, _ = pr_curve(dataset, preds, subset, iou_thr, steps=101)
    ok = [t for t, r in zip(thresholds, recalls) if not math.isnan(r) and r >= target_recall]
    return float(max(ok)) if ok else None
