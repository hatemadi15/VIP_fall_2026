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
