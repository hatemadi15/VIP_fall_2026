"""Segmentation metrics for direction A (Section 5.2 of the plan).

All functions take boolean or label arrays in the NIfTI's stored voxel order and the voxel spacing in mm.
Distances are measured between surface voxels, the voxels of a mask that touch its outside along a face.

Conventions, chosen to match common practice and stated so every tool is scored the same way:
- dice: 3D Dice; NaN when both masks are empty.
- official_slice_dice: the CSpineSeg descriptor's metric, which averages 2D Dice over every slice along the
  last axis and scores a slice where both masks are empty as 1.0.
- hd95: the larger of the two directed 95th-percentile surface distances (as MONAI computes it).
- surface_dice: the share of both surfaces lying within the tolerance of the other surface, counted in
  surface voxels (normalized surface Dice).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def dice(prediction: np.ndarray, reference: np.ndarray) -> float:
    prediction, reference = prediction.astype(bool), reference.astype(bool)
    total = int(prediction.sum()) + int(reference.sum())
    if total == 0:
        return float("nan")
    return 2.0 * int(np.logical_and(prediction, reference).sum()) / total


def official_slice_dice(prediction: np.ndarray, reference: np.ndarray, label: int) -> float:
    """calculate_nifti_all_labels_dice_score from DSC_analysis.ipynb in github.com/JikaiZ/CSpineSeg
    (commit daf7ddd, MIT licence), vectorized. The arrays must keep the NIfTI's stored axis order, since the
    slices run along the last axis."""

    prediction, reference = prediction == label, reference == label
    area = prediction.sum(axis=(0, 1)) + reference.sum(axis=(0, 1))
    overlap = np.logical_and(prediction, reference).sum(axis=(0, 1))
    per_slice = np.where(area > 0, 2.0 * overlap / np.maximum(area, 1), 1.0)
    return float(per_slice.mean())


def surface(mask: np.ndarray) -> np.ndarray:
    """Voxels of the mask with at least one face neighbour outside it (the image border counts as outside)."""

    mask = mask.astype(bool)
    if not mask.any():
        return mask
    eroded = ndimage.binary_erosion(mask, structure=ndimage.generate_binary_structure(mask.ndim, 1),
                                    border_value=0)
    return mask & ~eroded


def surface_distances(source: np.ndarray, target: np.ndarray, spacing: tuple[float, ...]) -> np.ndarray:
    """Distance in mm from each surface voxel of source to the nearest surface voxel of target."""

    source_surface, target_surface = surface(source), surface(target)
    if not source_surface.any():
        return np.zeros(0)
    if not target_surface.any():
        return np.full(int(source_surface.sum()), np.inf)
    distance_to_target = ndimage.distance_transform_edt(~target_surface, sampling=spacing)
    return distance_to_target[source_surface]


def boundary_metrics(prediction: np.ndarray, reference: np.ndarray, spacing: tuple[float, ...],
                     tolerance_mm: float = 2.0) -> dict[str, float]:
    """hd95 and surface_dice from one pair of distance computations."""

    forward = surface_distances(prediction, reference, spacing)
    backward = surface_distances(reference, prediction, spacing)
    if forward.size == 0 and backward.size == 0:
        return {"hd95": float("nan"), "surface_dice": float("nan")}
    within = (forward <= tolerance_mm).sum() + (backward <= tolerance_mm).sum()
    nsd = float(within / (forward.size + backward.size))
    if forward.size == 0 or backward.size == 0:
        return {"hd95": float("inf"), "surface_dice": nsd}
    return {"hd95": float(max(np.percentile(forward, 95), np.percentile(backward, 95))), "surface_dice": nsd}


def hd95(prediction: np.ndarray, reference: np.ndarray, spacing: tuple[float, ...]) -> float:
    """95th-percentile Hausdorff distance in mm; NaN if both are empty, infinite if only one is."""

    return boundary_metrics(prediction, reference, spacing)["hd95"]


def surface_dice(prediction: np.ndarray, reference: np.ndarray, spacing: tuple[float, ...],
                 tolerance_mm: float = 2.0) -> float:
    """Normalized surface Dice at the given tolerance; NaN if both masks are empty, 0 if only one is."""

    return boundary_metrics(prediction, reference, spacing, tolerance_mm)["surface_dice"]


def centroid_mm(mask: np.ndarray, affine: np.ndarray) -> np.ndarray | None:
    """Centre of mass in world (RAS) millimetres, or None for an empty mask."""

    indices = np.argwhere(mask)
    if indices.size == 0:
        return None
    centre = indices.mean(axis=0)
    return (affine @ np.append(centre, 1.0))[:3]


def centroid_error_mm(prediction: np.ndarray, reference: np.ndarray, affine: np.ndarray) -> float:
    predicted, expected = centroid_mm(prediction, affine), centroid_mm(reference, affine)
    if predicted is None or expected is None:
        return float("nan")
    return float(np.linalg.norm(predicted - expected))


def spacing_from_affine(affine: np.ndarray) -> tuple[float, float, float]:
    """Voxel size in mm along each stored axis."""

    return tuple(float(v) for v in np.sqrt((np.asarray(affine)[:3, :3] ** 2).sum(axis=0)))


# ---------------------------------------------------------------------------------------------------------
# The rest of the metric protocol (runs_to_be_done/METRICS.md): precision, detection, levels as classes
# ---------------------------------------------------------------------------------------------------------

MIN_COMPONENT_MM3 = 10.0  # smaller pieces, of a prediction or a reference, are not structures for detection
DETECTION_IOU = 0.5


def precision_recall(prediction: np.ndarray, reference: np.ndarray) -> tuple[float, float]:
    """Voxel precision, TP / (TP + FP), and recall, TP / (TP + FN); NaN where nothing is predicted or expected."""

    prediction, reference = prediction.astype(bool), reference.astype(bool)
    tp = int(np.logical_and(prediction, reference).sum())
    predicted, expected = int(prediction.sum()), int(reference.sum())
    return (tp / predicted if predicted else float("nan"), tp / expected if expected else float("nan"))


def structures(mask: np.ndarray, spacing: tuple[float, ...], min_mm3: float = MIN_COMPONENT_MM3) -> np.ndarray:
    """The mask's face-connected pieces of at least min_mm3, numbered 1, 2, ...; 0 elsewhere."""

    labelled, count = ndimage.label(mask.astype(bool))
    if not count:
        return labelled
    sizes = np.bincount(labelled.ravel())[1:] * float(np.prod(spacing))
    keep = np.zeros(count + 1, dtype=np.int64)
    kept = np.flatnonzero(sizes >= min_mm3)
    keep[kept + 1] = np.arange(1, kept.size + 1)
    return keep[labelled]


def detection(prediction: np.ndarray, reference: np.ndarray, spacing: tuple[float, ...],
              iou: float = DETECTION_IOU, min_mm3: float = MIN_COMPONENT_MM3) -> dict[str, float]:
    """Structure detection: a predicted piece and a reference piece match when their IoU is at least iou, each
    piece matching at most one other (the best pairs first). Precision is the share of predicted pieces that
    match, recall the share of reference pieces; NaN where there are none."""

    predicted, expected = structures(prediction, spacing, min_mm3), structures(reference, spacing, min_mm3)
    n_predicted, n_expected = int(predicted.max()), int(expected.max())
    matched = 0
    if n_predicted and n_expected:
        both = (predicted > 0) & (expected > 0)
        pairs = predicted[both].astype(np.int64) * (n_expected + 1) + expected[both]
        overlap = np.bincount(pairs, minlength=(n_predicted + 1) * (n_expected + 1)).reshape(n_predicted + 1,
                                                                                            n_expected + 1)
        size_p, size_e = np.bincount(predicted.ravel(), minlength=n_predicted + 1), \
            np.bincount(expected.ravel(), minlength=n_expected + 1)
        candidates = []
        for p, e in zip(*np.nonzero(overlap)):
            union = size_p[p] + size_e[e] - overlap[p, e]
            if union and overlap[p, e] / union >= iou:
                candidates.append((overlap[p, e] / union, p, e))
        used_p, used_e = set(), set()
        for _, p, e in sorted(candidates, reverse=True):
            if p not in used_p and e not in used_e:
                used_p.add(p)
                used_e.add(e)
        matched = len(used_p)
    return {"precision": matched / n_predicted if n_predicted else float("nan"),
            "recall": matched / n_expected if n_expected else float("nan"),
            "predicted": n_predicted, "reference": n_expected, "matched": matched}


def auc(truth, scores) -> float:
    """The area under the ROC curve: the chance that a random positive scores above a random negative, ties
    counting half (the Mann-Whitney statistic). NaN without both classes."""

    from scipy.stats import rankdata

    truth, scores = np.asarray(truth, dtype=bool), np.asarray(scores, dtype=float)
    positives, negatives = int(truth.sum()), int((~truth).sum())
    if not positives or not negatives:
        return float("nan")
    ranks = rankdata(scores)
    return float((ranks[truth].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def roc_curve(truth, scores) -> list[dict[str, float]]:
    """The ROC curve's corners: for each distinct score, from the highest down, the false- and true-positive
    rates of calling every case at or above it positive. Starts at (0, 0)."""

    truth, scores = np.asarray(truth, dtype=bool), np.asarray(scores, dtype=float)
    positives, negatives = max(int(truth.sum()), 1), max(int((~truth).sum()), 1)
    points = [{"threshold": float("inf"), "fpr": 0.0, "tpr": 0.0}]
    for threshold in np.unique(scores)[::-1]:
        called = scores >= threshold
        points.append({"threshold": float(threshold), "fpr": float((called & ~truth).sum() / negatives),
                       "tpr": float((called & truth).sum() / positives)})
    return points


def macro_f1(reference, predicted) -> float:
    """The mean F1 over the classes the reference holds, from the confusion of reference and predicted classes.
    Each class's F1 is 2TP / (2TP + FP + FN): an item predicted as another class is a false negative for its own
    class and a false positive for the class predicted."""

    reference, predicted = np.asarray(reference, dtype=object), np.asarray(predicted, dtype=object)
    scores = []
    for name in sorted(set(reference.tolist())):
        tp = int(((reference == name) & (predicted == name)).sum())
        fn = int(((reference == name) & (predicted != name)).sum())
        fp = int(((reference != name) & (predicted == name)).sum())
        scores.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(scores)) if scores else float("nan")
