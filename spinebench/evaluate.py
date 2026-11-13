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


def load_labels(path) -> tuple[np.ndarray, np.ndarray]:
    """A label NIfTI as integers in its stored voxel order, with its affine."""

    import nibabel as nib

    image = nib.load(str(path))
    return np.rint(np.asarray(image.dataobj)).astype(np.int32), image.affine


def on_grid(labels: np.ndarray, affine: np.ndarray, shape: tuple[int, ...], target_affine: np.ndarray
            ) -> tuple[np.ndarray, bool]:
    """Labels on the target grid, and whether they had to be moved. Grids within rounding of each other
    (nnunet.same_grid) are one grid; otherwise each target voxel takes the label of the nearest source voxel,
    and 0 beyond the source grid."""

    from .nnunet import same_grid

    if labels.shape == tuple(shape) and same_grid(target_affine, affine, shape):
        return labels, False
    grid = np.indices(shape).reshape(3, -1)
    world = np.asarray(target_affine) @ np.vstack([grid, np.ones((1, grid.shape[1]))])
    source = np.rint(np.linalg.solve(np.asarray(affine), world)[:3]).astype(np.int64)
    inside = np.all((source >= 0) & (source < np.array(labels.shape)[:, None]), axis=0)
    moved = np.zeros(grid.shape[1], labels.dtype)
    moved[inside] = labels[tuple(source[:, inside])]
    return moved.reshape(shape), True


def load_reference(mask_path, image_path=None) -> tuple[np.ndarray, np.ndarray]:
    """The expert mask and the affine to score on: its image's, when the mask is on the image's grid up to
    rounding (nnunet.check_geometry), because the tools' outputs and the level points were made on the image;
    otherwise the mask's own, and outputs are moved onto it."""

    import nibabel as nib

    from .nnunet import check_geometry

    reference, affine = load_labels(mask_path)
    if image_path is not None and check_geometry(image_path, mask_path) is None:
        affine = nib.load(str(image_path)).affine
    return reference, affine


def load_prediction(path, shape: tuple[int, ...], affine: np.ndarray, semantic_path=None,
                    spineps_endplates: str = "disc") -> tuple[np.ndarray, bool]:
    """A tool's output on the reference grid. With semantic_path, path is SPINEPS's instance mask and the two
    are folded together first (labelmaps.combine_spineps)."""

    from .labelmaps import combine_spineps

    labels, own_affine = load_labels(path)
    if semantic_path is not None:
        labels = combine_spineps(labels, load_labels(semantic_path)[0], spineps_endplates).astype(np.int32)
    return on_grid(labels, own_affine, shape, affine)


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


def level_presence(points: list[Point], labels: np.ndarray, labelmap: LabelMap, affine: np.ndarray) -> list[dict]:
    """One row per level of the annotation template (C2 to T3): whether the reference has a point for it, and the
    volume in mm³ of what the output names with it, of the right kind, uncropped. Level-presence specificity and
    the level-presence ROC curve and AUC come from these rows (runs_to_be_done/METRICS.md)."""

    from .annotation import template_labels

    placed = {point.label for point in points}
    voxel_mm3 = float(np.prod(metrics.spacing_from_affine(affine)))
    values, counts = np.unique(np.asarray(labels), return_counts=True)
    voxels_of = dict(zip(values.tolist(), counts.tolist()))
    rows = []
    for level in template_labels():
        kind = level_kind(level)
        named = [v for v, s in labelmap.labels.items()
                 if s.level == level and (s.kind in BONE if kind == "body" else s.kind == "disc")]
        rows.append({"level": level, "kind": kind, "reference_present": level in placed,
                     "predicted_mm3": sum(voxels_of.get(v, 0) for v in named) * voxel_mm3})
    return rows


def level_confusion(point_rows: list[dict]) -> tuple[list[str], list[str]]:
    """(reference level, predicted level) for each point, the predicted level being "none" when the output puts
    no named structure there. For macro-F1 over levels."""

    named = ("correct", "wrong level", "wrong structure")
    return ([r["label"] for r in point_rows],
            [r["predicted_level"] if r["outcome"] in named and r["predicted_level"] else "none" for r in point_rows])


def pooled_level_metrics(tables: dict[str, list[dict]]) -> dict:
    """The level metrics pooled over exams, each with the patient-level bootstrap: "level_macro_f1" from the points
    table, and "level_presence_auc" with the ROC curve's corners ("roc") from the presence table. A table that is
    missing or empty gives nothing."""

    from . import stats

    result: dict = {}
    if tables.get("points"):
        reference, predicted = level_confusion(tables["points"])
        result["level_macro_f1"] = stats.bootstrap_statistic(metrics.macro_f1, [reference, predicted],
                                                             [r["patient_id"] for r in tables["points"]])
    if tables.get("presence"):
        truth = [bool(r["reference_present"]) for r in tables["presence"]]
        scores = [float(r["predicted_mm3"]) for r in tables["presence"]]
        result["level_presence_auc"] = stats.bootstrap_statistic(metrics.auc, [truth, scores],
                                                                 [r["patient_id"] for r in tables["presence"]])
        result["roc"] = metrics.roc_curve(truth, scores)
    return result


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
        exam[f"{name}_precision"], exam[f"{name}_recall"] = metrics.precision_recall(predicted, expected)
        found = metrics.detection(predicted, expected, spacing)
        exam[f"{name}_detection_precision"], exam[f"{name}_detection_recall"] = found["precision"], found["recall"]
    exam["macro_dice"] = _mean([exam["body_dice"], exam["disc_dice"]])
    exam["macro_official_dice"] = _mean([exam["body_official_dice"], exam["disc_official_dice"]])

    if labelmap.has_levels():
        level_labels, level_map, exam["levels_from"] = labels, labelmap, "tool"
    else:
        level_labels, level_map = assign_levels_top_down(cspine, affine, first_body)
        exam["levels_from"] = f"counted from {first_body}"
    point_rows: list[dict] = []
    level_rows: list[dict] = []
    presence_rows: list[dict] = []
    if points:
        point_rows = identify_levels(points, level_labels, level_map, affine)
        correct = sum(r["correct"] for r in point_rows)
        off_by_one = sum(r["outcome"] == "wrong level" and abs(float(r["offset"])) == 1 for r in point_rows)
        exam.update({"points": len(point_rows), "points_correct": correct, "level_accuracy": correct / len(point_rows),
                     "off_by_one_rate": off_by_one / len(point_rows), "all_levels_correct": correct == len(point_rows)})
        presence_rows = level_presence(points, level_labels, level_map, affine)
        absent = [r for r in presence_rows if not r["reference_present"]]
        exam["level_presence_specificity"] = (sum(r["predicted_mm3"] == 0 for r in absent) / len(absent)
                                              if absent else float("nan"))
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
    return {"exam": exam, "points": point_rows, "levels": level_rows, "presence": presence_rows}


DEFAULT_MARGINS = (-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0)


def tune_body_rule(tool: str, exams: list[dict[str, str]], data_root, predictions, pattern: str = "{stem}.nii.gz",
                   semantic_pattern: str | None = None, margins: tuple[float, ...] = DEFAULT_MARGINS,
                   canal_pattern: str | None = None, canal_values: list[int] | None = None) -> dict:
    """Fix a tool's mapping rule on development exams before any test score is read (Section 5.2).

    Whole-vertebra outputs: the canal rule's margin that gives the highest mean vertebral-body Dice.
    SPINEPS: whether its endplates join the disc or are dropped, by mean disc Dice. Ties go to the smaller
    margin and to "disc". Other tools have nothing to tune."""

    from pathlib import Path

    from . import metrics
    from .labelmaps import TOOLS, combine_spineps
    from .nnunet import nifti_index

    labelmap = TOOLS[tool]
    if semantic_pattern is not None:
        parameter, settings = "spineps_endplates", ("disc", "background")
    elif labelmap.values(("vertebra",)) and not labelmap.values(("body",)):
        parameter, settings = "margin_mm", tuple(margins)
    else:
        return {"tool": tool, "parameter": None, "best": None, "note": "no whole-vertebra labels; nothing to tune"}
    references = nifti_index(Path(data_root))
    per_exam: list[dict] = []
    for row in exams:
        stem = Path(row["image_file"]).name.split(".nii")[0]
        fields = {"stem": stem, "series": row["series_submitter_id"]}
        reference_path = references.get(Path(row["mask_file"]).name.split(".nii")[0])
        prediction_path = Path(predictions) / pattern.format(**fields)
        if reference_path is None or not prediction_path.exists():
            continue
        reference, affine = load_reference(reference_path, references.get(stem))
        raw, own_affine = load_labels(prediction_path)
        semantic = load_labels(Path(predictions) / semantic_pattern.format(**fields))[0] if semantic_pattern else None
        canal = None
        if canal_pattern:
            canal_labels, canal_affine = load_labels(Path(canal_pattern.format(**fields)))
            canal_labels, _ = on_grid(canal_labels, canal_affine, reference.shape, affine)
            canal = np.isin(canal_labels, canal_values) if canal_values else canal_labels > 0
        for setting in settings:
            labels = combine_spineps(raw, semantic, setting).astype(np.int32) if semantic is not None else raw
            labels, _ = on_grid(labels, own_affine, reference.shape, affine)
            margin = setting if parameter == "margin_mm" else 0.0
            cspine = crop_to_reference(to_cspineseg(labels, labelmap, affine, "canal", margin, canal), reference, affine)
            per_exam.append({"series_submitter_id": row["series_submitter_id"], parameter: setting,
                             "body_dice": metrics.dice(cspine == 1, reference == 1),
                             "disc_dice": metrics.dice(cspine == 2, reference == 2)})
    score = "body_dice" if parameter == "margin_mm" else "disc_dice"
    results = []
    for setting in settings:
        values = [r[score] for r in per_exam if r[parameter] == setting and np.isfinite(r[score])]
        other = "disc_dice" if score == "body_dice" else "body_dice"
        also = [r[other] for r in per_exam if r[parameter] == setting and np.isfinite(r[other])]
        results.append({parameter: setting, f"mean_{score}": float(np.mean(values)) if values else float("nan"),
                        f"mean_{other}": float(np.mean(also)) if also else float("nan"), "exams": len(values)})
    scored = [r for r in results if np.isfinite(r[f"mean_{score}"])]
    best = None
    if scored:
        top = max(r[f"mean_{score}"] for r in scored)
        tied = [r[parameter] for r in scored if r[f"mean_{score}"] == top]
        best = min(tied, key=lambda s: abs(s)) if parameter == "margin_mm" else tied[0]
    return {"tool": tool, "parameter": parameter, "best": best, "results": results, "per_exam": per_exam}


def evaluate_tool(tool: str, exams: list[dict[str, str]], data_root, predictions, pattern: str = "{stem}.nii.gz",
                  semantic_pattern: str | None = None, points_dir=None, points_pattern: str = "{stem}_final.mrk.json",
                  vertebra_rule: str = "canal", margin_mm: float = 0.0, crop: bool = True,
                  canal_pattern: str | None = None, canal_values: list[int] | None = None,
                  spineps_endplates: str = "disc") -> dict[str, list[dict]]:
    """Score one tool on the given exams. Returns the exams, points and levels tables; exams without an
    output or a reference are skipped and listed under "skipped"."""

    from pathlib import Path

    from .annotation import index_points, read_points
    from .labelmaps import TOOLS
    from .nnunet import nifti_index

    labelmap = TOOLS[tool]
    references = nifti_index(Path(data_root))
    point_files = index_points(Path(points_dir)) if points_dir else {}
    tables: dict[str, list[dict]] = {"exams": [], "points": [], "levels": [], "presence": [], "skipped": []}
    for row in exams:
        stem = Path(row["image_file"]).name.split(".nii")[0]
        fields = {"stem": stem, "series": row["series_submitter_id"]}
        ids = {"tool": tool, "series_submitter_id": row["series_submitter_id"], "patient_id": row["patient_id"]}
        reference_path = references.get(Path(row["mask_file"]).name.split(".nii")[0])
        prediction_path = Path(predictions) / pattern.format(**fields)
        if reference_path is None or not prediction_path.exists():
            tables["skipped"].append({**ids, "reason": "no reference" if reference_path is None else "no output"})
            continue
        reference, affine = load_reference(reference_path, references.get(stem))
        semantic_path = Path(predictions) / semantic_pattern.format(**fields) if semantic_pattern else None
        labels, resampled = load_prediction(prediction_path, reference.shape, affine, semantic_path, spineps_endplates)
        canal = None
        if canal_pattern:
            canal_labels, canal_affine = load_labels(Path(canal_pattern.format(**fields)))
            canal_labels, _ = on_grid(canal_labels, canal_affine, reference.shape, affine)
            canal = np.isin(canal_labels, canal_values) if canal_values else canal_labels > 0
        points_path = point_files.get(points_pattern.format(**fields))
        exam_points = read_points(points_path) if points_path else None
        result = evaluate_exam(labels, labelmap, reference, affine, exam_points, vertebra_rule, margin_mm,
                               crop=crop, canal=canal)
        tables["exams"].append({**ids, "resampled": resampled, **result["exam"]})
        tables["points"] += [{**ids, **r} for r in result["points"]]
        tables["levels"] += [{**ids, **r} for r in result["levels"]]
        tables["presence"] += [{**ids, **r} for r in result["presence"]]
    return tables
