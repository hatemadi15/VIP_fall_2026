"""Score one tool's output on one exam (Section 5.2 of the paper-direction plan).

Dice-type metrics compare the output, mapped to CSpineSeg's protocol, with the expert mask, after the one
declared extent rule: output outside the expert mask's craniocaudal extent is removed, the same for every
tool. Level identification uses the uncropped output and the adjudicated level points: a point is right
when it falls inside a predicted structure of the right kind and level. Outputs without level names get
levels by counting down from C2, and the results say so.
"""

from __future__ import annotations

import numpy as np

from . import metrics
from .annotation import Point, label_reference_components, to_voxel
from .labelmaps import BONE, LabelMap, assign_levels_top_down, to_cspineseg, world_axis
from .levels import level_kind, level_offset


def crop_to_reference(prediction: np.ndarray, reference: np.ndarray, affine: np.ndarray,
                      margin_mm: float = 0.0) -> np.ndarray:
    """Zero the prediction above and below the reference's craniocaudal extent (plus margin_mm)."""

    if not reference.any():
        return prediction
    superior = np.broadcast_to(world_axis(reference.shape, affine, 2), reference.shape)
    covered = superior[reference > 0]
    keep = (superior >= covered.min() - margin_mm) & (superior <= covered.max() + margin_mm)
    return np.where(keep, prediction, 0).astype(prediction.dtype)


def identify_levels(points: list[Point], labels: np.ndarray, labelmap: LabelMap, affine: np.ndarray) -> list[dict]:
    """One row per reference point: the predicted structure at the point and the outcome, one of
    correct, wrong level (with the offset in vertebra steps, + meaning too low), wrong structure, no level,
    missed, outside image."""

    rows = []
    for point in points:
        kind = level_kind(point.label)
        row = {"label": point.label, "kind": kind, "predicted_kind": "", "predicted_level": "",
               "outcome": "", "correct": False, "offset": ""}
        voxel = to_voxel(point.ras, affine)
        if any(v < 0 or v >= n for v, n in zip(voxel, labels.shape)):
            row["outcome"] = "outside image"
            rows.append(row)
            continue
        found = labelmap.labels.get(int(labels[voxel]))
        if found is None:
            row["outcome"] = "missed"
        else:
            row["predicted_kind"], row["predicted_level"] = found.kind, found.level or ""
            if (kind == "body") != (found.kind in BONE) or (kind == "disc") != (found.kind == "disc"):
                row["outcome"] = "wrong structure"
            elif not found.level or labelmap.relative_levels:
                row["outcome"] = "no level"
            elif found.level == point.label:
                row["outcome"], row["correct"] = "correct", True
            else:
                row["outcome"], row["offset"] = "wrong level", level_offset(found.level, point.label)
        rows.append(row)
    return rows


def _mean(values: list[float]) -> float:
    return float(np.mean(values)) if all(np.isfinite(values)) else float("nan")


def evaluate_exam(labels: np.ndarray, labelmap: LabelMap, reference: np.ndarray, affine: np.ndarray,
                  points: list[Point] | None = None, vertebra_rule: str = "canal", margin_mm: float = 0.0,
                  crop: bool = True, tolerance_mm: float = 2.0, first_body: str = "C2",
                  canal: np.ndarray | None = None) -> dict:
    """{"exam": one row of metrics, "points": one row per point, "levels": per-level Dice and centroid error}.
    All arrays share the NIfTI's stored voxel order and the reference's affine. canal is an optional canal
    mask from another tool, for whole-vertebra outputs with no canal or cord of their own."""

    reference = np.asarray(reference)
    spacing = metrics.spacing_from_affine(affine)
    cspine = to_cspineseg(labels, labelmap, affine, vertebra_rule, margin_mm, canal)
    scored = crop_to_reference(cspine, reference, affine) if crop else cspine
    exam: dict = {}
    for value, name in ((1, "body"), (2, "disc")):
        predicted, expected = scored == value, reference == value
        exam[f"{name}_dice"] = metrics.dice(predicted, expected)
        exam[f"{name}_official_dice"] = metrics.official_slice_dice(scored, reference, value)
        for key, result in metrics.boundary_metrics(predicted, expected, spacing, tolerance_mm).items():
            exam[f"{name}_{key}"] = result
    exam["macro_dice"] = _mean([exam["body_dice"], exam["disc_dice"]])
    exam["macro_official_dice"] = _mean([exam["body_official_dice"], exam["disc_official_dice"]])

    if labelmap.has_levels():
        level_labels, level_map, exam["levels_from"] = labels, labelmap, "tool"
    else:
        level_labels, level_map = assign_levels_top_down(cspine, affine, first_body)
        exam["levels_from"] = f"counted from {first_body}"
    point_rows: list[dict] = []
    level_rows: list[dict] = []
    if points:
        point_rows = identify_levels(points, level_labels, level_map, affine)
        correct = sum(r["correct"] for r in point_rows)
        exam.update({"points": len(point_rows), "points_correct": correct, "level_accuracy": correct / len(point_rows),
                     "all_levels_correct": correct == len(point_rows)})
        named = label_reference_components(reference, points, affine)
        for level, expected in sorted(named["levels"].items()):
            kind = level_kind(level)
            values = [v for v, s in level_map.labels.items()
                      if s.level == level and (s.kind in BONE if kind == "body" else s.kind == "disc")]
            predicted = np.isin(level_labels, values) & (cspine == (1 if kind == "body" else 2))
            level_rows.append({"level": level, "kind": kind, "dice": metrics.dice(predicted, expected),
                               "centroid_error_mm": metrics.centroid_error_mm(predicted, expected, affine)})
        exam["fused_reference_components"] = len(named["fused"])
        exam["unlabelled_reference_components"] = named["unlabelled"]
    return {"exam": exam, "points": point_rows, "levels": level_rows}
