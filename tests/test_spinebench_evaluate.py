from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spinebench import evaluate, labelmaps  # noqa: E402
from spinebench.annotation import Point  # noqa: E402
from spinebench.labelmaps import LabelMap, Structure  # noqa: E402

# Voxel axes run R, A, S at 1 x 1 x 2 mm, so A is the second index and S is twice the third.
AFFINE = np.diag([1.0, 1.0, 2.0, 1.0])
SHAPE = (8, 30, 60)
STRUCTURES = [("C2", 1, 50, 57), ("C2-C3", 2, 47, 49), ("C3", 1, 39, 46), ("C3-C4", 2, 36, 38), ("C4", 1, 28, 35)]


def reference() -> np.ndarray:
    mask = np.zeros(SHAPE, dtype=np.uint8)
    for _, value, low, high in STRUCTURES:
        mask[2:7, 15:26, low:high + 1] = value
    return mask


def points() -> list[Point]:
    return [Point(label, (4.0, 20.0, float(low + high))) for label, _, low, high in STRUCTURES]


def whole_vertebra_tool(shift: int = 0) -> tuple[np.ndarray, LabelMap]:
    """A tool that labels whole vertebrae (bodies plus bone behind the canal), discs and the canal, with its
    level names moved down by shift levels."""

    names = ["C2", "C3", "C4", "C5", "C6"]
    labels = np.zeros(SHAPE, dtype=np.uint16)
    entries = {200: Structure("canal")}
    for index, (label, value, low, high) in enumerate(STRUCTURES):
        if value == 1:
            level = names[names.index(label) + shift]
            code = 10 + names.index(label)
            labels[2:7, 3:26, low:high + 1] = code  # body (A 15-25) plus posterior elements (A 3-10)
            entries[code] = Structure("vertebra", level)
        else:
            upper = names[names.index(label.split("-")[0]) + shift]
            code = 50 + index
            labels[2:7, 15:26, low:high + 1] = code
            entries[code] = Structure("disc", f"{upper}-{names[names.index(upper) + 1]}")
    labels[3:6, 11:15, 28:58] = 200  # canal, A 11-14, behind the bodies
    return labels, LabelMap("toy", entries, "test")


def test_canal_rule_keeps_the_bone_in_front_of_the_canal() -> None:
    labels, labelmap = whole_vertebra_tool()
    cspine = labelmaps.to_cspineseg(labels, labelmap, AFFINE)
    assert np.array_equal(cspine, reference())
    whole = labelmaps.to_cspineseg(labels, labelmap, AFFINE, vertebra_rule="whole")
    assert (whole == 1).sum() > (cspine == 1).sum()
    with pytest.raises(ValueError, match="canal"):
        labelmaps.to_cspineseg(np.where(labels == 200, 0, labels), labelmap, AFFINE)


def test_levels_are_counted_down_from_c2() -> None:
    named, labelmap = labelmaps.assign_levels_top_down(reference(), AFFINE)
    found = {s.level for v, s in labelmap.labels.items() if (named == v).any()}
    assert found == {"C2", "C2-C3", "C3", "C3-C4", "C4"}


def test_crop_removes_output_beyond_the_reference_extent() -> None:
    prediction = reference()
    prediction[2:7, 15:26, 58:60] = 1  # a body above the reference's top
    assert np.array_equal(evaluate.crop_to_reference(prediction, reference(), AFFINE), reference())


def test_a_perfect_level_less_prediction() -> None:
    result = evaluate.evaluate_exam(reference(), labelmaps.CSPINESEG, reference(), AFFINE, points())
    exam = result["exam"]
    assert exam["body_dice"] == exam["disc_dice"] == exam["macro_official_dice"] == 1.0
    assert exam["body_hd95"] == 0.0 and exam["disc_surface_dice"] == 1.0
    assert exam["levels_from"] == "counted from C2"
    assert exam["level_accuracy"] == 1.0 and exam["all_levels_correct"]
    assert {r["level"]: r["dice"] for r in result["levels"]} == {s[0]: 1.0 for s in STRUCTURES}


def test_a_tool_one_level_off_scores_offset_one_everywhere() -> None:
    labels, labelmap = whole_vertebra_tool(shift=1)
    result = evaluate.evaluate_exam(labels, labelmap, reference(), AFFINE, points())
    assert result["exam"]["body_dice"] == 1.0  # the geometry is right ...
    assert result["exam"]["level_accuracy"] == 0.0  # ... and every level name is wrong
    assert {r["outcome"] for r in result["points"]} == {"wrong level"}
    assert {r["offset"] for r in result["points"]} == {1.0}
    assert all(math.isnan(r["centroid_error_mm"]) or r["dice"] == 0.0 for r in result["levels"])


def test_points_outside_any_structure_are_missed() -> None:
    off = [Point("C3", (4.0, 2.0, 85.0)), Point("C3-C4", (4.0, 20.0, 85.0))]
    rows = evaluate.identify_levels(off, reference(), labelmaps.CSPINESEG, AFFINE)
    assert [r["outcome"] for r in rows] == ["missed", "wrong structure"]


def test_outputs_move_onto_the_reference_grid_only_beyond_rounding() -> None:
    labels = np.arange(1, 25, dtype=np.int32).reshape(4, 3, 2)
    grid = np.diag([0.5, 0.5, 3.0, 1.0])
    rounded = grid.copy()
    rounded[:3, 3] += 0.003
    same, moved = evaluate.on_grid(labels, rounded, labels.shape, grid)
    assert same is labels and not moved
    for shift, expected in ((0.2, labels), (0.3, np.concatenate([labels[1:], np.zeros_like(labels[:1])]))):
        target = grid.copy()
        target[0, 3] += shift  # 0.4 and 0.6 of a voxel: nearest neighbours, with the edge planes kept or emptied
        result, moved = evaluate.on_grid(labels, grid, labels.shape, target)
        assert moved and np.array_equal(result, expected)


def test_scores_use_the_images_grid_when_the_mask_is_on_it(tmp_path: Path) -> None:
    import nibabel as nib

    grid = np.diag([0.5, 0.5, 3.0, 1.0])
    image, mask = tmp_path / "x.nii.gz", tmp_path / "x_SEG.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((4, 4, 3), np.float32), grid), str(image))
    for origin, expected in ((0.003, grid), (3.0, None)):  # rounding, then a whole slice
        own = grid.copy()
        own[2, 3] = origin
        nib.save(nib.Nifti1Image(np.ones((4, 4, 3), np.uint8), own), str(mask))
        reference, affine = evaluate.load_reference(mask, image)
        assert reference.sum() == 48
        assert np.allclose(affine, own if expected is None else expected, atol=1e-6)
        assert np.allclose(evaluate.load_reference(mask)[1], own, atol=1e-6)


def test_level_presence_and_the_pooled_level_metrics() -> None:
    perfect = evaluate.evaluate_exam(reference(), labelmaps.CSPINESEG, reference(), AFFINE, points())
    exam = perfect["exam"]
    assert len(perfect["presence"]) == 17  # C2 to T3, bodies and discs
    assert sum(r["reference_present"] for r in perfect["presence"]) == 5
    assert exam["level_presence_specificity"] == 1.0 and exam["off_by_one_rate"] == 0.0
    assert exam["body_precision"] == exam["disc_recall"] == 1.0
    assert exam["body_detection_precision"] == exam["disc_detection_recall"] == 1.0
    shifted = evaluate.evaluate_exam(*whole_vertebra_tool(shift=1), reference(), AFFINE, points())
    # C5 and C4-C5 are named but have no point: 2 of the 12 absent levels
    assert shifted["exam"]["level_presence_specificity"] == pytest.approx(10 / 12)
    assert shifted["exam"]["off_by_one_rate"] == 1.0
    tables = {"points": [], "presence": []}
    for patient, result in (("P1", perfect), ("P2", shifted)):
        tables["points"] += [{**r, "patient_id": patient} for r in result["points"]]
        tables["presence"] += [{**r, "patient_id": patient} for r in result["presence"]]
    pooled = evaluate.pooled_level_metrics(tables)
    assert set(pooled) == {"level_macro_f1", "level_presence_auc", "roc"}
    assert 0.0 < pooled["level_macro_f1"]["estimate"] < 1.0 and 0.5 < pooled["level_presence_auc"]["estimate"] < 1.0
    assert pooled["level_presence_auc"]["clusters"] == 2
    only_perfect = evaluate.pooled_level_metrics({"points": tables["points"][:5], "presence": tables["presence"][:17]})
    assert only_perfect["level_macro_f1"]["estimate"] == 1.0 and only_perfect["level_presence_auc"]["estimate"] == 1.0
    assert evaluate.pooled_level_metrics({"points": [], "presence": []}) == {}
