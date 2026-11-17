from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spinebench import b_audit as audit  # noqa: E402
from spinebench import kaggle  # noqa: E402
from spinebench import multidataset as md  # noqa: E402
from spinebench.levels import DISCS, VERTEBRAE  # noqa: E402

IDS = md.label_ids()
SETS = md.label_sets(IDS, md.PROTOCOLS, {})
ID = {i.name: i.id for i in IDS}


def row(case: str, dataset: str, group: str, fold: int | None, split: str = "train", provenance: str = "",
        source: str = "") -> dict:
    """A case_id_mapping.json row. CSpineSeg's stratum is the split manifest's provenance, which calls silver masks
    "model-generated"; its source ID is the exam's series ID."""

    protocol = f"cspineseg-{provenance}" if dataset == "cspineseg" and split == "train" else ""
    stratum = {"expert": "expert", "silver": "model-generated"}.get(provenance, "")
    return {"case_id": case, "dataset": dataset, "group": group, "fold": fold, "split": split,
            "stratum": stratum, "protocol": protocol, "source_id": source or case}


def clean_mapping() -> list[dict]:
    return [row("B_0001", "cspineseg", "patient:1", 0, provenance="expert"),
            row("B_0002", "cspineseg", "patient:1", 0, provenance="silver"),  # a validation patient's silver exam
            row("B_0003", "cspineseg", "patient:2", 0, provenance="expert"),
            row("B_0004", "cspineseg", "patient:3", 1, provenance="expert"),
            row("B_0005", "cspineseg", "patient:4", 2, provenance="silver"),
            row("B_0006", "cspineseg", "patient:5", None, "test", "expert"),
            row("B_0007", "whole-spine", "subject:a", 0),
            row("B_0008", "whole-spine", "subject:b", 3)]


def test_split_audit_passes_a_split_that_keeps_every_patient_on_one_side() -> None:
    report = audit.split_audit(clean_mapping())
    assert report["clean"]
    cspineseg = report["cspineseg"]
    assert cspineseg["cases"] == {"validation": 3, "training": 2, "test": 1}
    assert cspineseg["validation patients"] == {
        "expert exams": 2, "silver exams": 1, "patients": 2, "patients with more than one exam": 1, "their exams": 2,
        "silver exams of validation patients in training": 0, "exams of validation patients in training or test": 0}
    assert report["whole-spine"]["shared groups"] == {"validation and training": 0, "test and training": 0,
                                                      "test and validation": 0}


def test_split_audit_flags_a_silver_exam_of_a_validation_patient_in_training_and_a_test_patient_in_training() -> None:
    mapping = clean_mapping() + [row("B_0009", "cspineseg", "patient:1", 4, provenance="silver"),
                                 row("B_0010", "cspineseg", "patient:5", 1, provenance="silver")]
    report = audit.split_audit(mapping)
    assert not report["clean"]
    shared = report["cspineseg"]["shared groups"]
    assert shared["validation and training"] == 1 and shared["test and training"] == 1
    assert report["cspineseg"]["validation patients"]["silver exams of validation patients in training"] == 1


def spine(levels: list[str], shape: tuple[int, int, int] = (4, 60, 4), height: int = 8, gap: int = 4):
    """A reference column of whole-spine vertebrae stacked head to foot along axis 1, with a disc below each."""

    target = np.full(shape, ID["whole-spine:background"], dtype=np.int64)
    blocks = {}
    for k, level in enumerate(levels):
        top = k * (height + gap)
        blocks[level] = (top, top + height)
        target[:, top:top + height, :] = ID[f"whole-spine:{level}"]
        disc = f"{level}-{md.VERTEBRAE[md.VERTEBRAE.index(level) + 1]}"
        target[:, top + height:top + height + gap, :] = ID[f"whole-spine:disc {disc}"]
    return target, blocks


def test_whole_spine_scores_tell_a_level_shift_from_bad_segmentation() -> None:
    levels = ["C3", "C4", "C5", "C6"]
    target, blocks = spine(levels)
    exact = np.zeros_like(target)
    shifted = np.zeros_like(target)
    for level, (top, bottom) in blocks.items():
        below = md.VERTEBRAE[md.VERTEBRAE.index(level) + 1]
        exact[:, top:bottom, :] = md.BODY[level]
        exact[:, bottom:bottom + 4, :] = md.DISC[f"{level}-{below}"]
        shifted[:, top:bottom, :] = md.BODY[below]  # every vertebra called one level lower
        shifted[:, bottom:bottom + 4, :] = md.DISC[f"{below}-{md.VERTEBRAE[md.VERTEBRAE.index(below) + 1]}"]
    right = audit.whole_spine_scores(exact, target, SETS, min_voxels=10)
    assert right["per-level dice"] == pytest.approx(1.0) and right["agnostic dice"] == pytest.approx(1.0)
    assert (right["shifted"], right["missed"], right["vertebrae checked"]) == (0, 0, 4)
    wrong = audit.whole_spine_scores(shifted, target, SETS, min_voxels=10)
    assert wrong["agnostic dice"] == pytest.approx(1.0)  # the right voxels, the wrong names
    assert wrong["per-level dice"] == pytest.approx(0.0)
    assert (wrong["shifted"], wrong["offsets"]) == (4, [1])
    assert set(wrong["labels"]) == {*levels, "disc C3-C4", "disc C4-C5", "disc C5-C6", "disc C6-C7"}


def test_whole_spine_scores_count_a_vertebra_given_no_bone_as_missed_and_skip_slivers() -> None:
    target, blocks = spine(["C3", "C4"])
    prediction = np.zeros_like(target)
    top, bottom = blocks["C3"]
    prediction[:, top:bottom, :] = md.BODY["C3"]
    scores = audit.whole_spine_scores(prediction, target, SETS, min_voxels=10)
    assert (scores["shifted"], scores["missed"]) == (0, 1)
    assert audit.whole_spine_scores(prediction, target, SETS, min_voxels=10 ** 6)["vertebrae checked"] == 0


def cspineseg_exam():
    target = np.full((3, 40, 3), ID["cspineseg-expert:background"], dtype=np.int64)
    prediction = np.zeros_like(target)
    for k, level in enumerate(["C5", "C6", "C7"]):
        top = k * 10
        target[:, top:top + 6, :] = ID["cspineseg-expert:body"]
        target[:, top + 6:top + 9, :] = ID["cspineseg-expert:disc"]
        below = md.VERTEBRAE[md.VERTEBRAE.index(level) + 1]
        prediction[:, top:top + 6, :] = md.BODY[level]
        prediction[:, top + 6:top + 9, :] = md.DISC[f"{level}-{below}"]
    return target, prediction


def test_cspineseg_scores_marginal_forgives_unlabelled_levels_plain_counts_them() -> None:
    target, prediction = cspineseg_exam()
    target[:, 31:, :] = ID["cspineseg-expert:background bottom"]  # below the annotated range, as the writer marks it
    prediction[:, 31:37, :] = md.BODY["T2"]  # a T2 body, which that background may hold
    scores = audit.cspineseg_scores(prediction, target, SETS)
    assert scores["marginal body"] == pytest.approx(1.0)
    assert scores["plain C2-T1 body"] == pytest.approx(1.0)
    assert scores["plain body"] == pytest.approx(2 * 162 / (2 * 162 + 54))  # the T2 body's 54 voxels count against B
    assert scores["marginal disc"] == scores["plain disc"] == pytest.approx(1.0)
    assert scores["plain macro"] == pytest.approx((scores["plain body"] + 1.0) / 2)


def test_cspineseg_scores_leave_unknown_reference_voxels_out_of_plain_dice() -> None:
    target, prediction = cspineseg_exam()
    target[:, 31:37, :] = md.UNKNOWN
    prediction[:, 31:37, :] = md.BODY["T2"]
    assert audit.cspineseg_scores(prediction, target, SETS)["plain body"] == pytest.approx(1.0)


def test_per_label_mean_and_dropping_largest() -> None:
    assert audit.per_label_mean([{"a": 1.0, "b": 0.5}, {"a": 0.0}]) == pytest.approx((0.5 + 0.5) / 2)
    assert audit.dropping_largest([0.5, 0.0, 0.1, 0.2]) == pytest.approx([0.2, 0.1, 0.05, 0.0])


def test_b_audit_stage_scores_both_arms_and_names_no_subject(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                             capsys: pytest.CaptureFixture) -> None:
    nib = pytest.importorskip("nibabel")
    monkeypatch.setattr(kaggle, "INPUT", tmp_path / "input")
    monkeypatch.setattr(kaggle, "SCRATCH", tmp_path / "scratch")  # merged_results links there, not in /kaggle/temp
    monkeypatch.setattr(kaggle, "WORKING", tmp_path / "working")
    raw = tmp_path / "input" / "prep-1" / "nnUNet_raw" / "Dataset201_SpineB"
    raw.mkdir(parents=True)
    mapping = [row("B_0001", "cspineseg", "patient:1", 0, provenance="expert"),
               row("B_0002", "whole-spine", "subject:sub-ws01", 0), row("B_0003", "whole-spine", "subject:b", 1)]
    (raw / "case_id_mapping.json").write_text(json.dumps(mapping))
    (raw / "label_sets.json").write_text(json.dumps(SETS))
    exam_target, exam_prediction = cspineseg_exam()
    spine_target, blocks = spine(["C3", "C4"])
    spine_prediction = np.zeros_like(spine_target)
    for level, (top, bottom) in blocks.items():
        spine_prediction[:, top:bottom, :] = md.BODY[level]

    def save(array: np.ndarray, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(array.astype(np.uint8), np.eye(4)), str(path))

    save(exam_target, tmp_path / "input" / "prep-1" / "nnUNet_preprocessed" / "Dataset201_SpineB" / "gt_segmentations" / "B_0001.nii.gz")
    save(spine_target, tmp_path / "input" / "prep-2" / "nnUNet_preprocessed" / "Dataset201_SpineB" / "gt_segmentations" / "B_0002.nii.gz")
    for trainer in ("b", "b-uniform"):
        fold = (tmp_path / "input" / "train" / "nnUNet_results" / "Dataset201_SpineB" /
                f"{kaggle.B_TRAINERS[trainer]}__{kaggle.PLANS}__{kaggle.CONFIGURATION}" / "fold_0" / "validation")
        save(exam_prediction, fold / "B_0001.nii.gz")
        save(spine_prediction, fold / "B_0002.nii.gz")
        (fold / "summary_b.json").write_text(json.dumps({"for_selection": {"cspineseg-expert": 1.0, "whole-spine": 0.5}}))
    kaggle.stage_b_audit(min_voxels=10)
    log = capsys.readouterr().out
    assert "split: every group is on one side" in log
    assert "CSpineSeg expert exams in fold 0: 1; scored: 1" in log
    assert "b, plain Dice per exam: mean 1.0000" in log
    assert "b, extent Dice per exam: mean 1.0000" in log
    assert "whole-spine subject 1: b per-level" in log and "sub-ws01" not in log
    assert "whole-spine subjects in fold 0: 1; scored: 1" in log
    assert "b, what B called CSpineSeg's reference bodies: background 0.0%" not in log
    assert "b, what B called CSpineSeg's reference bodies: bodies C2-T1 100.0%" in log
    assert "CSpineSeg, b: B's vertebra levels run head to foot" in log
    out = tmp_path / "working" / "b_audit"
    assert json.loads((out / "split_audit.json").read_text())["clean"] is True
    assert "B_0002" in (out / "whole_spine.csv").read_text()
    assert (out / "cspineseg_expert.csv").read_text().count("B_0001") == 2


def test_b_audit_stage_scores_in_domain_models_on_the_same_exams_and_pairs_them_with_b(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    nib = pytest.importorskip("nibabel")
    monkeypatch.setattr(kaggle, "INPUT", tmp_path / "input")
    monkeypatch.setattr(kaggle, "SCRATCH", tmp_path / "scratch")  # merged_results links there, not in /kaggle/temp
    monkeypatch.setattr(kaggle, "WORKING", tmp_path / "working")
    raw = tmp_path / "input" / "prep-1" / "nnUNet_raw" / "Dataset201_SpineB"
    raw.mkdir(parents=True)
    (raw / "case_id_mapping.json").write_text(json.dumps([row("B_0001", "cspineseg", "patient:1", 0, provenance="expert",
                                                              source="series-1")]))
    (raw / "label_sets.json").write_text(json.dumps(SETS))
    target, prediction = cspineseg_exam()

    def save(array: np.ndarray, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(array.astype(np.uint8), np.eye(4)), str(path))

    save(target, tmp_path / "input" / "prep-1" / "nnUNet_preprocessed" / "Dataset201_SpineB" / "gt_segmentations" / "B_0001.nii.gz")
    for trainer in ("b", "b-uniform"):
        save(prediction, tmp_path / "input" / "train" / "nnUNet_results" / "Dataset201_SpineB" /
             f"{kaggle.B_TRAINERS[trainer]}__{kaggle.PLANS}__{kaggle.CONFIGURATION}" / "fold_0" / "validation" / "B_0001.nii.gz")
    # The in-domain model: its own case ID for the same exam, CSpineSeg's values, and one of the three discs missed.
    indomain = tmp_path / "input" / "indomain-prep"
    folder = indomain / "nnUNet_raw" / "Dataset111_CSpineSegDevBFolds"
    folder.mkdir(parents=True)
    (folder / "case_id_mapping.json").write_text(json.dumps([{"case_id": "CSPINE_0001", "split": "train",
                                                               "series_submitter_id": "series-1"}]))
    values = np.where(target == ID["cspineseg-expert:body"], 1, np.where(target == ID["cspineseg-expert:disc"], 2, 0))
    save(values, indomain / "nnUNet_preprocessed" / "Dataset111_CSpineSegDevBFolds" / "gt_segmentations" / "CSPINE_0001.nii.gz")
    missed = values.copy()
    missed[:, 26:29, :] = 0  # the last disc
    save(missed, tmp_path / "input" / "indomain-train" / "nnUNet_results" / "Dataset111_CSpineSegDevBFolds" /
         f"{kaggle.TRAINER}__{kaggle.PLANS}__{kaggle.CONFIGURATION}" / "fold_0" / "validation" / "CSPINE_0001.nii.gz")
    kaggle.stage_b_audit(min_voxels=10, indomain=(111, 112))
    log = capsys.readouterr().out
    assert "in-domain 111, extent Dice per exam: mean 0.9000" in log and "body 1.0000, disc 0.8000; 1 of 1 exams" in log
    assert "b minus in-domain 111, extent Dice per exam: mean 0.1000, median 0.1000; b higher in 1 of 1 exams" in log
    assert "in-domain 112: not scored" in log and "series-1" not in log
    assert "B_0001" in (tmp_path / "working" / "b_audit" / "indomain_expert.csv").read_text()
    kaggle.stage_b_audit(trainers=(), indomain=(111,))  # the in-domain model alone, before B's fold exists
    log = capsys.readouterr().out
    assert "in-domain 111, extent Dice per exam: mean 0.9000" in log and "minus" not in log and "whole-spine" not in log


def column(order: list[str], shape: tuple[int, int, int] = (3, 3, 40), height: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Bodies stacked on the third axis, which RAS makes superior: the first named level at the top."""

    mask = np.zeros(shape, dtype=bool)
    prediction = np.zeros(shape, dtype=np.int64)
    for k, level in enumerate(order):
        top = shape[2] - k * (height + 2)
        mask[:, :, top - height:top] = True
        prediction[:, :, top - height:top] = md.BODY[level]
    return prediction, mask


def test_level_order_reads_whether_levels_run_head_to_foot() -> None:
    right, mask = column(["C3", "C4", "C5", "C6"])
    assert audit.level_order(right, mask, min_voxels=10) == pytest.approx(-1.0)
    upside_down, _ = column(["C6", "C5", "C4", "C3"])
    assert audit.level_order(upside_down, mask, min_voxels=10) == pytest.approx(1.0)
    two, two_mask = column(["C3", "C4"])
    assert audit.level_order(two, two_mask, min_voxels=10) is None  # fewer than three levels


def test_class_groups_sort_bodies_by_range() -> None:
    prediction, mask = column(["C7", "T1", "T2", "L1"])
    groups = audit.class_groups(audit.class_counts(prediction, mask))
    block = 3 * 3 * 8
    assert (groups["bodies C2-T1"], groups["bodies T2-T12"], groups["bodies L1-S1"]) == (2 * block, block, block)
    assert groups["background"] == 0 and groups["discs C2-C3 to C7-T1"] == 0


def test_cspineseg_scores_extent_is_the_score_stages_dice_and_drops_what_lies_below_the_reference() -> None:
    target = np.full((3, 3, 40), ID["cspineseg-expert:background"], dtype=np.int64)
    prediction = np.zeros_like(target)
    for k, level in enumerate(["C5", "C6", "C7"]):  # head at the top of the third axis, which RAS makes superior
        top = 40 - k * 10
        target[:, :, top - 6:top] = ID["cspineseg-expert:body"]
        target[:, :, top - 9:top - 6] = ID["cspineseg-expert:disc"]
        prediction[:, :, top - 6:top] = md.BODY[level]
        prediction[:, :, top - 9:top - 6] = md.DISC[f"{level}-{md.VERTEBRAE[md.VERTEBRAE.index(level) + 1]}"]
    prediction[:, :, 2:8] = md.BODY["T2"]  # below the reference's lowest voxel, at height 11
    scores = audit.cspineseg_scores(prediction, target, SETS, affine=np.eye(4))
    assert scores["plain body"] < 1.0
    assert scores["extent body"] == pytest.approx(1.0) and scores["extent disc"] == pytest.approx(1.0)
    assert "extent macro" not in audit.cspineseg_scores(prediction, target, SETS)


def test_marginal_dice_counts_a_body_painted_inside_the_annotated_range() -> None:
    """The 2026-11-16 fix: inside CSpineSeg's annotated range, background may be posterior bone but no body."""

    target, prediction = cspineseg_exam()
    prediction[:, 29:30, :] = md.POSTERIOR["C7"]  # posterior bone on background: allowed
    assert audit.cspineseg_scores(prediction, target, SETS)["marginal body"] == pytest.approx(1.0)
    prediction[:, 29:30, :] = md.BODY["T3"]  # a body painted on the same background: counted
    assert audit.cspineseg_scores(prediction, target, SETS)["marginal body"] < 1.0


def test_describe_classes_names_each_kind_with_its_levels() -> None:
    assert audit.describe_classes(SETS["ids"][ID["whole-spine:C5"]]["fine"], SETS["fine_classes"]) == \
        "posterior C5 to C5 (1), bodies C5 to C5 (1)"
    inside = audit.describe_classes(SETS["ids"][ID["cspineseg-expert:background"]]["fine"], SETS["fine_classes"])
    assert inside.startswith("background, posterior C2 to S1") and "bodies" not in inside


def test_region_heights_report_each_region_and_a_broken_rule() -> None:
    regions = md.region_ids(md.label_ids())["cspineseg-expert"]
    affine = np.diag([1.0, 1.0, 2.0, 1.0])
    values = np.full((2, 2, 60), regions["background"], dtype=np.int64)
    values[0, 0, 10:50] = regions["body"]
    values = md.cspineseg_regions(values, affine, regions)
    height = np.broadcast_to(kaggle_world_axis(values.shape, affine), values.shape)
    seen, broken = audit.region_heights(values, height, regions, md.TOP_MM, md.BOTTOM_MM)
    assert broken == [] and seen["background above"][1] > 0 and seen["background bottom"][1] < -60
    values[1, 1, 59] = regions["background"]  # an inside-background voxel above the range breaks its rule
    assert audit.region_heights(values, height, regions, md.TOP_MM, md.BOTTOM_MM)[1] == ["background"]


def test_region_heights_read_the_range_from_per_level_pieces_too() -> None:
    regions = md.region_ids(md.label_ids())["cspineseg-expert"]
    affine = np.diag([1.0, 1.0, 2.0, 1.0])
    values = np.full((2, 2, 60), regions["background"], dtype=np.int64)
    values[0, 0, 10:50] = regions["body"]
    values = md.cspineseg_regions(values, affine, regions)
    values[values == regions["body"]] = ID["cspineseg-expert:body C4"]  # the piece named by TotalSpineSeg's levels
    height = np.broadcast_to(kaggle_world_axis(values.shape, affine), values.shape)
    assert audit.region_heights(values, height, regions, md.TOP_MM, md.BOTTOM_MM)[1] == ["no body or disc"]
    structures = audit.structure_ids(SETS, "cspineseg-expert", "body") + audit.structure_ids(SETS, "cspineseg-expert", "disc")
    assert audit.region_heights(values, height, regions, md.TOP_MM, md.BOTTOM_MM, structures)[1] == []


def test_reference_levels_run_head_first_and_their_order_is_checked() -> None:
    values = np.full((2, 2, 40), ID["cspineseg-expert:background"], dtype=np.int64)
    for k, level in enumerate(("C3", "C4", "C5")):  # RAS: a higher third index is higher up
        values[:, :, 34 - 10 * k:38 - 10 * k] = ID[f"cspineseg-expert:body {level}"]
    values[:, :, 30:32] = ID["cspineseg-expert:disc C3-C4"]
    height = np.broadcast_to(kaggle_world_axis(values.shape, np.eye(4)), values.shape)
    bodies = audit.reference_levels(values, height, SETS, "cspineseg-expert", "body")
    assert bodies == ["C3", "C4", "C5"] and audit.levels_in_order(bodies, VERTEBRAE)
    assert audit.reference_levels(values, height, SETS, "cspineseg-expert", "disc") == ["C3-C4"]
    assert audit.reference_levels(values, height, SETS, "cspineseg-silver", "body") == []
    assert not audit.levels_in_order(["C3", "C5"], VERTEBRAE)  # a level missing between two
    assert not audit.levels_in_order(["C4", "C3"], VERTEBRAE)  # upside down
    assert audit.levels_in_order([], DISCS)


def kaggle_world_axis(shape, affine):
    from spinebench.labelmaps import world_axis

    return world_axis(shape, affine, 2)


def test_b_label_check_stage_prints_each_region_and_its_rule(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                              capsys: pytest.CaptureFixture) -> None:
    nib = pytest.importorskip("nibabel")
    monkeypatch.setattr(kaggle, "INPUT", tmp_path / "input")
    monkeypatch.setattr(kaggle, "SCRATCH", tmp_path / "scratch")  # merged_results links there, not in /kaggle/temp
    raw = tmp_path / "input" / "prep-1" / "nnUNet_raw" / "Dataset201_SpineB"
    raw.mkdir(parents=True)
    (raw / "case_id_mapping.json").write_text(json.dumps([row("B_0001", "cspineseg", "patient:1", 0, provenance="expert")]))
    (raw / "label_sets.json").write_text(json.dumps(SETS))
    regions = md.region_ids(md.label_ids())["cspineseg-expert"]
    values = np.full((2, 2, 60), regions["background"], dtype=np.uint8)
    values[0, 0, 10:50] = regions["body"]
    affine = np.diag([1.0, 1.0, 2.0, 1.0])
    gt = tmp_path / "input" / "prep-1" / "nnUNet_preprocessed" / "Dataset201_SpineB" / "gt_segmentations"
    gt.mkdir(parents=True)
    nib.save(nib.Nifti1Image(md.cspineseg_regions(values, affine, regions).astype(np.uint8), affine), str(gt / "B_0001.nii.gz"))
    kaggle.stage_b_label_check()
    log = capsys.readouterr().out
    assert "whole-spine:C5 may be: posterior C5 to C5 (1), bodies C5 to C5 (1)" in log
    assert "cspineseg-expert:background above may be: background, C1" in log
    assert "cspineseg-expert exam 1:" in log and "| level-agnostic | rules hold" in log
    assert "every region keeps its rule | 0 exams checked carry TotalSpineSeg's levels" in log

    named = md.cspineseg_regions(values, affine, regions).astype(np.uint8)  # TotalSpineSeg's levels, as b-prepare names them
    named[0, 0, 30:50], named[0, 0, 10:30] = ID["cspineseg-expert:body C3"], ID["cspineseg-expert:body C4"]
    nib.save(nib.Nifti1Image(named, affine), str(gt / "B_0001.nii.gz"))
    kaggle.stage_b_label_check()
    log = capsys.readouterr().out
    assert "| bodies C3 to C4 (2), discs none | rules hold" in log
    assert "every region keeps its rule | 1 exams checked carry TotalSpineSeg's levels" in log
    named[0, 0, 30:50], named[0, 0, 10:30] = ID["cspineseg-expert:body C4"], ID["cspineseg-expert:body C3"]
    nib.save(nib.Nifti1Image(named, affine), str(gt / "B_0001.nii.gz"))
    kaggle.stage_b_label_check()
    assert "RULES BROKEN: ['levels out of order']" in capsys.readouterr().out


def test_level_agreement_counts_bodies_b_names_as_totalspineseg_does() -> None:
    target = np.full((3, 3, 40), ID["cspineseg-expert:background"], dtype=np.int64)
    prediction = np.zeros_like(target)
    for k, (level, named) in enumerate((("C3", "C3"), ("C4", "C5"), ("C5", "C5"))):
        target[:, :, 30 - 10 * k:36 - 10 * k] = ID[f"cspineseg-expert:body {level}"]
        prediction[:, :, 30 - 10 * k:36 - 10 * k] = md.BODY[named]
    assert audit.level_agreement(prediction, target, SETS, min_voxels=10) == (2, 3)
    assert set(audit.structure_ids(SETS, "cspineseg-expert", "body")) >= {ID["cspineseg-expert:body"], ID["cspineseg-expert:body C4"]}
    scores = audit.cspineseg_scores(prediction, target, SETS)
    assert scores["plain body"] == pytest.approx(1.0)  # per-level references count as bodies for the plain Dice
