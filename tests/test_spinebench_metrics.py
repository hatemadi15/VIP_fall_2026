from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spinebench import metrics, stats  # noqa: E402


# Verbatim from DSC_analysis.ipynb, github.com/JikaiZ/CSpineSeg commit daf7ddd (MIT licence, (c) 2025 JikaiZ).
def calculate_slice_all_labels_dice_score(segmentation, truth, label):
    segmentation = np.where(segmentation == label, 1, 0)
    truth = np.where(truth == label, 1, 0)
    area_sum = np.sum(segmentation) + np.sum(truth)
    if area_sum > 0:
        return np.sum(segmentation[truth==1])*2.0 / area_sum  # noqa: E225
    else:
        return 1


def calculate_nifti_all_labels_dice_score(seg_data, truth_data, label):
    z_range = range(seg_data.shape[-1])
    z_len = len(z_range)
    dice_sum = 0
    for z in z_range:
        seg_slice = seg_data[:, :, z]
        truth_slice = truth_data[:, :, z]
        slice_dice = calculate_slice_all_labels_dice_score(seg_slice, truth_slice, label)
        dice_sum += slice_dice
    return dice_sum / z_len


def test_official_slice_dice_matches_the_descriptors_code() -> None:
    rng = np.random.default_rng(0)
    for _ in range(20):
        truth = rng.integers(0, 3, size=(12, 10, 7)).astype(float)
        prediction = np.where(rng.random(truth.shape) < 0.8, truth, rng.integers(0, 3, size=truth.shape))
        truth[:, :, 0] = 0  # a slice empty in both masks scores 1.0
        prediction[:, :, 0] = 0
        for label in (1, 2):
            assert metrics.official_slice_dice(prediction, truth, label) == pytest.approx(
                calculate_nifti_all_labels_dice_score(prediction, truth, label), abs=1e-12)


def cube(shape: tuple[int, int, int], start: tuple[int, int, int], size: int = 10) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    mask[tuple(slice(s, s + size) for s in start)] = True
    return mask


def test_dice_and_boundary_metrics_on_shifted_cubes() -> None:
    reference = cube((30, 30, 30), (10, 10, 10))
    prediction = cube((30, 30, 30), (11, 10, 10))
    assert metrics.dice(prediction, reference) == pytest.approx(0.9)
    assert metrics.hd95(prediction, reference, (1.0, 1.0, 1.0)) == pytest.approx(1.0)
    assert metrics.surface_dice(prediction, reference, (1.0, 1.0, 1.0), 2.0) == pytest.approx(1.0)
    # The same one-voxel shift along a 4 mm axis moves the boundary 4 mm, beyond a 2 mm tolerance.
    assert metrics.hd95(prediction, reference, (4.0, 1.0, 1.0)) == pytest.approx(4.0)
    assert metrics.surface_dice(prediction, reference, (4.0, 1.0, 1.0), 2.0) < 1.0


def test_empty_masks() -> None:
    empty, full = np.zeros((5, 5, 5), bool), cube((5, 5, 5), (1, 1, 1), 3)
    assert math.isnan(metrics.dice(empty, empty))
    assert math.isnan(metrics.hd95(empty, empty, (1, 1, 1)))
    assert metrics.hd95(empty, full, (1, 1, 1)) == math.inf
    assert metrics.surface_dice(empty, full, (1, 1, 1)) == 0.0
    assert metrics.dice(empty, full) == 0.0


def test_centroid_error_uses_world_coordinates() -> None:
    affine = np.diag([0.5, 0.5, 4.0, 1.0])
    reference, prediction = cube((20, 20, 20), (2, 2, 2), 4), cube((20, 20, 20), (2, 2, 3), 4)
    assert metrics.centroid_error_mm(prediction, reference, affine) == pytest.approx(4.0)
    assert metrics.spacing_from_affine(affine) == (0.5, 0.5, 4.0)


def test_bootstrap_resamples_patients_not_exams() -> None:
    values = [1.0, 1.0, 1.0, 0.0]
    patients = ["a", "a", "a", "b"]  # patient a's three exams always move together
    distribution = stats.bootstrap_means(values, patients, resamples=500, seed=1)
    assert set(np.round(distribution, 6)) <= {0.0, 0.75, 1.0}
    result = stats.bootstrap_ci([0.5, 0.5, float("nan")], ["x", "y", "z"])
    assert (result["estimate"], result["low"], result["high"], result["n"]) == (0.5, 0.5, 0.5, 2)


def test_noninferiority_and_its_power() -> None:
    rng = np.random.default_rng(3)
    reference = rng.uniform(0.85, 0.95, size=76)
    patients = [f"p{i}" for i in range(76)]
    close = stats.noninferiority(reference + rng.normal(0, 0.01, 76), reference, patients, margin=0.01)
    worse = stats.noninferiority(reference - 0.05 + rng.normal(0, 0.01, 76), reference, patients, margin=0.01)
    assert close["noninferior"] and close["p_one_sided"] < 0.05
    assert not worse["noninferior"] and worse["p_one_sided"] > 0.5
    # Section 5.6: 76 patients, paired SD 0.03, margin 0.01 gives about 80% power; SD 0.02 gives more.
    assert stats.noninferiority_power(76, 0.03) == pytest.approx(0.828, abs=0.005)
    assert stats.noninferiority_power(76, 0.02) > 0.99


def test_holm() -> None:
    assert stats.holm([0.01, 0.04, 0.03]).tolist() == pytest.approx([0.03, 0.06, 0.06])


def test_agreement_coefficients() -> None:
    assert stats.weighted_kappa([0, 0, 1, 1], [0, 1, 1, 1], weights="none") == pytest.approx(0.5)
    assert stats.weighted_kappa([0, 1, 2, 3], [0, 1, 2, 3]) == pytest.approx(1.0)
    assert stats.weighted_kappa([0, 1, 2], [0, 2, 2]) > stats.weighted_kappa([0, 1, 2], [2, 0, 1])
    assert stats.gwet_ac1([1, 1, 1, 0], [1, 1, 0, 0]) == pytest.approx(0.28125 / 0.53125)
    interval = stats.bootstrap_statistic(stats.gwet_ac1, [[1, 1, 0, 0] * 10, [1, 0, 0, 0] * 10],
                                         [f"p{i // 4}" for i in range(40)], resamples=200)
    assert interval["low"] <= interval["estimate"] <= interval["high"] and interval["clusters"] == 10


def test_clustered_wilson_shrinks_to_the_number_of_patients() -> None:
    independent = stats.clustered_wilson([1] * 40 + [0] * 10, [str(i) for i in range(50)])
    assert independent["low"] == pytest.approx(stats.wilson(40, 50)[0], abs=0.01)
    # Six levels per patient, all right or all wrong: the information is that of ten patients, nine after
    # the k / (k - 1) small-sample correction.
    clustered = stats.clustered_wilson([1] * 48 + [0] * 12, [str(i // 6) for i in range(60)])
    assert clustered["effective_n"] == pytest.approx(9.0)
    assert clustered["high"] - clustered["low"] > independent["high"] - independent["low"]


def test_mcnemar_exact() -> None:
    result = stats.mcnemar_exact([True] * 8 + [False] + [True] * 5, [False] * 8 + [True] + [True] * 5)
    assert (result["only_new"], result["only_reference"]) == (8, 1)
    assert result["p_value"] == pytest.approx(20 / 512)


def test_precision_recall_and_detection_count_structures_not_voxels() -> None:
    reference = np.zeros((10, 10, 30), dtype=bool)
    reference[2:8, 2:8, 2:8] = True
    reference[2:8, 2:8, 12:18] = True
    assert metrics.precision_recall(reference, reference) == (1.0, 1.0)
    half = reference.copy()
    half[:, :, 12:18] = False
    assert metrics.precision_recall(half, reference) == (1.0, 0.5)
    spacing = (1.0, 1.0, 1.0)
    same = metrics.detection(reference, reference, spacing)
    assert (same["precision"], same["recall"], same["matched"]) == (1.0, 1.0, 2)
    fused = reference.copy()
    fused[2:8, 2:8, 2:18] = True  # one block over both: IoU 216/576 with each, below 0.5
    merged = metrics.detection(fused, reference, spacing)
    assert (merged["predicted"], merged["matched"], merged["precision"], merged["recall"]) == (1, 0, 0.0, 0.0)
    speck = reference.copy()
    speck[0, 0, 25:27] = True  # 2 mm³: below the 10 mm³ floor, so not a structure
    assert metrics.detection(speck, reference, spacing)["predicted"] == 2
    assert math.isnan(metrics.detection(np.zeros_like(reference), reference, spacing)["precision"])


def test_auc_roc_and_macro_f1() -> None:
    assert metrics.auc([1, 1, 0, 0], [0.9, 0.8, 0.1, 0.2]) == 1.0
    assert metrics.auc([1, 1, 0, 0], [0.1, 0.2, 0.9, 0.8]) == 0.0
    assert metrics.auc([1, 0, 1, 0], [5, 5, 5, 5]) == 0.5
    assert math.isnan(metrics.auc([1, 1], [0.3, 0.4]))
    curve = metrics.roc_curve([1, 0, 1, 0], [3.0, 2.0, 1.0, 0.0])
    assert (curve[0]["fpr"], curve[0]["tpr"]) == (0.0, 0.0) and (curve[-1]["fpr"], curve[-1]["tpr"]) == (1.0, 1.0)
    assert metrics.macro_f1(["C2", "C3"], ["C2", "C3"]) == 1.0
    assert metrics.macro_f1(["C2", "C3"], ["C3", "none"]) == 0.0
    assert metrics.macro_f1(["C2", "C2", "C3"], ["C2", "C3", "C3"]) == pytest.approx((2 / 3 + 2 / 3) / 2)
