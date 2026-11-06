from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spinebench import kaggle, labelmaps  # noqa: E402
from spinebench import multidataset as md  # noqa: E402

nib = pytest.importorskip("nibabel")


def save(array: np.ndarray, affine: np.ndarray, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(array, affine), str(path))
    return path


def column(shape: tuple[int, int, int], runs: list[tuple[int, int, int]], axis: int = 2) -> np.ndarray:
    """A label volume with value v over [start, stop) along the head-foot axis, in the middle of the other two."""

    labels = np.zeros(shape, dtype=np.int16)
    for value, start, stop in runs:
        index = [slice(None), slice(shape[1] // 4, 3 * shape[1] // 4), slice(None)]
        index[axis] = slice(start, stop)
        labels[tuple(index)] = value
    return labels


def make_cspineseg(root: Path) -> list[dict[str, str]]:
    """Five exams stored left-posterior-superior: two development, one silver, one test, one test patient."""

    affine = np.array([[-3.99, 0, 0, 10], [0, -0.5, 0, 20], [0, 0, 0.5, -30], [0, 0, 0, 1]])
    rows = []
    for n, (role, provenance, patient) in enumerate((("development", "expert", "P1"), ("development", "expert", "P2"),
                                                     ("silver", "silver", "P3"), ("test", "expert", "P4"),
                                                     ("test_patient", "silver", "P4"))):
        stem = f"CASE{n}_Study-MR-1_Series-{n}"
        image = np.random.default_rng(n).normal(100, 10, (5, 32, 40)).astype(np.float32)
        save(image, affine, root / "DukeCSpineSeg_annotation" / f"{stem}.nii.gz")
        labels = column((5, 32, 40), [(1, 30, 36), (2, 27, 29), (1, 20, 26), (2, 17, 19), (1, 10, 16)])
        save(labels, affine, root / "DukeCSpineSeg_segmentation" / f"{stem}_SEG.nii.gz")
        rows.append({"series_submitter_id": f"S{n}", "patient_id": patient, "image_file": f"{stem}.nii.gz",
                     "mask_file": f"{stem}_SEG.nii.gz", "provenance": provenance, "role": role,
                     "fc_gold_split": "", "fc_mix_split": "", "practice": ""})
    return rows


def make_bids(root: Path, subjects: list[str], runs: list[tuple[int, int, int]], affine: np.ndarray,
              shape=(6, 24, 48)) -> None:
    for n, subject in enumerate(subjects):
        image = np.random.default_rng(10 + n).normal(50, 5, shape).astype(np.float32)
        save(image, affine, root / subject / "anat" / f"{subject}_T2w.nii.gz")
        save(column(shape, runs), affine,
             root / "derivatives" / "labels" / subject / "anat" / f"{subject}_T2w_label-spine_dseg.nii.gz")


# whole-spine, stored head-down (k runs inferior): C1 41 at the top, then C2 40, disc C2-C3 224, C3 39, C3-C4 223,
# C4 38, and the cord (200) does not matter here.
WHOLE_SPINE_RUNS = [(41, 2, 6), (40, 8, 14), (224, 15, 17), (39, 18, 24), (223, 25, 27), (38, 28, 34)]
HEAD_DOWN = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, -1.0, 60], [0, 0, 0, 1]])
# spine-generic, in TotalSpineSeg's values: C2 12, C2-C3 63, C3 13, C3-C4 64, C4 14, and an L6 (46) TotalSpineSeg can write.
SPINE_GENERIC_RUNS = [(12, 30, 36), (63, 27, 29), (13, 20, 26), (64, 17, 19), (14, 10, 16), (46, 2, 4)]


def make_spider(root: Path) -> None:
    sitk = pytest.importorskip("SimpleITK")
    for scan in ("1_t2", "1_t1", "2_t2"):
        image = sitk.GetImageFromArray(np.random.default_rng(3).normal(80, 8, (36, 30, 5)).astype(np.float32))
        image.SetSpacing((3.3, 0.6, 0.6))  # x, y, z; GetImageFromArray takes arrays as (z, y, x)
        labels = np.zeros((36, 30, 5), dtype=np.int16)
        labels[4:10, 8:22] = 1  # numbered from the bottom: vertebra 1 is the lowest
        labels[11:13, 8:22] = 201
        labels[14:20, 8:22] = 2
        labels[:, 23:25] = 100
        mask = sitk.GetImageFromArray(labels)
        mask.CopyInformation(image)
        for folder, item in (("images", image), ("masks", mask)):
            (root / folder / folder).mkdir(parents=True, exist_ok=True)
            sitk.WriteImage(item, str(root / folder / folder / f"{scan}.mha"))


def make_neck_positions(root: Path) -> None:
    save(np.zeros((4, 20, 30), dtype=np.float32), np.eye(4),
         root / "sub-002" / "ses-headNormal" / "anat" / "sub-002_ses-headNormal_T2w.nii.gz")


def all_cases(tmp_path: Path, heldout: float = 0.5):
    rows = make_cspineseg(tmp_path / "cspineseg")
    make_bids(tmp_path / "ds005616", ["sub-ws01", "sub-ws02", "sub-ws03", "sub-ws04"], WHOLE_SPINE_RUNS, HEAD_DOWN)
    make_bids(tmp_path / "data-multi-subject", ["sub-amu01", "sub-amu02", "sub-cardiff01"], SPINE_GENERIC_RUNS,
              np.diag([0.8, 0.8, 0.8, 1.0]))
    make_spider(tmp_path / "spider")
    make_neck_positions(tmp_path / "ds004507")
    cases, problems = md.cspineseg_cases(rows, tmp_path / "cspineseg")
    for found, missing in (md.bids_spine_cases(tmp_path / "ds005616", "whole-spine", heldout),
                           md.bids_spine_cases(tmp_path / "data-multi-subject", "spine-generic", by_site=True),
                           md.spider_cases(tmp_path / "spider")):
        cases += found
        problems += missing
    return cases + md.neck_positions_cases(tmp_path / "ds004507"), problems


def test_every_label_is_read_as_the_set_of_classes_it_may_stand_for() -> None:
    assert len(md.FINE) == 73 and md.FINE[:5] == ("background", "C1", "body_C2", "posterior_C2", "disc_C2-C3")
    ids = md.label_ids()
    assert [i.id for i in ids] == list(range(len(ids))) and len(ids) == 109
    whole = md.PROTOCOLS["whole-spine"]
    assert whole.sets[whole.values[41]] == {md.C1} and whole.sets[whole.values[40]] == {md.BODY["C2"], md.POSTERIOR["C2"]}
    assert whole.values[224] == "disc C2-C3" and whole.values[92] == "S1" and whole.values[200] == "background"
    generic = md.PROTOCOLS["spine-generic"]
    assert 46 not in generic.values and 96 not in generic.values  # L6 and L5-L6 stay unknown: any class
    spider = md.PROTOCOLS["spider"]
    assert spider.values[1] == spider.values[25] == "vertebra" and spider.values[100] == "background"
    assert md.BODY["S1"] in spider.sets["background"]  # SPIDER leaves the sacrum unlabelled
    background = md.PROTOCOLS["cspineseg-expert"].sets["background"]
    may = ("C1", "posterior_C4", "body_T2", "disc_T1-T2", "body_L3")
    may_not = ("body_C2", "body_T1", "disc_C2-C3", "disc_C7-T1")
    assert all(md.INDEX[n] in background for n in may) and not any(md.INDEX[n] in background for n in may_not)
    table = md.value_table(whole, ids)
    labels = md.to_label_ids(np.array([0, 41, 224, 999, -3, 200]), table)
    names = [ids[v].name for v in labels]
    assert names == ["whole-spine:background", "whole-spine:C1", "whole-spine:disc C2-C3", "unknown", "unknown",
                     "whole-spine:background"]


def test_b_writes_one_ras_dataset_with_label_ids_folds_by_group_and_held_out_tests(tmp_path: Path) -> None:
    cases, problems = all_cases(tmp_path)
    assert problems == [] and not any(c.dataset == "spider" and c.source_id == "1_t1" for c in cases)
    summary = md.write_b_dataset(cases, tmp_path / "raw", 201, folds=2)
    folder = tmp_path / "raw" / "Dataset201_SpineB"
    assert summary["not_written"] == 0 and summary["label_ids"] == 109
    dataset = json.loads((folder / "dataset.json").read_text())
    assert sorted(dataset["labels"].values()) == list(range(109)) and dataset["labels"]["background"] == 0
    mapping = json.loads((folder / "case_id_mapping.json").read_text())
    sets = json.loads((folder / "label_sets.json").read_text())
    ids = {i["name"]: i for i in sets["ids"]}
    by_split = {(m["dataset"], m["split"]) for m in mapping}
    assert ("cspineseg", "test") in by_split and ("neck-positions", "test") in by_split
    assert ("whole-spine", "test") in by_split and ("whole-spine", "train") in by_split
    assert not any(m["source_id"] == "S4" for m in mapping)  # the test patient's other exam: never in B
    for m in mapping:
        split = "Tr" if m["split"] == "train" else "Ts"
        image = nib.load(str(folder / f"images{split}" / f"{m['case_id']}_0000.nii.gz"))
        assert nib.aff2axcodes(image.affine) == ("R", "A", "S")
        label = folder / f"labels{split}" / f"{m['case_id']}.nii.gz"
        if m["split"] == "train":
            allowed = {i["id"] for i in sets["ids"] if i["protocol"] == m["protocol"]} | {md.UNKNOWN}
            assert set(np.unique(np.asarray(nib.load(str(label)).dataobj))) <= allowed
            assert sets["case_datasets"][m["case_id"]] == m["dataset"]
        else:
            assert m["case_id"] not in sets["case_datasets"]
            assert label.exists() == (m["dataset"] == "whole-spine")  # held-out labels keep their own values
    test_exam = next(m for m in mapping if m["dataset"] == "cspineseg" and m["split"] == "test")
    assert test_exam["output_name"] == "CASE3_Study-MR-1_Series-3" and test_exam["fold"] is None
    # Head-down whole-spine and left-posterior CSpineSeg both end up with the head at high k.
    whole = next(m for m in mapping if m["dataset"] == "whole-spine" and m["split"] == "train")
    labels = np.asarray(nib.load(str(folder / "labelsTr" / f"{whole['case_id']}.nii.gz")).dataobj)
    k_of = {name: np.nonzero(labels == ids[f"whole-spine:{name}"]["id"])[2].mean() for name in ("C1", "C4")}
    assert k_of["C1"] > k_of["C4"]
    generic = next(m for m in mapping if m["dataset"] == "spine-generic")
    labels = np.asarray(nib.load(str(folder / "labelsTr" / f"{generic['case_id']}.nii.gz")).dataobj)
    assert md.UNKNOWN in labels  # its L6
    splits = json.loads((folder / "splits_final.json").read_text())
    training = sorted(m["case_id"] for m in mapping if m["split"] == "train")
    assert sorted(splits[0]["val"] + splits[1]["val"]) == training
    for fold in splits:
        assert sorted(fold["train"] + fold["val"]) == training
    fold_of_site = {}
    for m in mapping:
        if m["dataset"] == "spine-generic":
            assert fold_of_site.setdefault(md.site_of(m["source_id"]), m["fold"]) == m["fold"]
    assert md.site_of("sub-amu01") == md.site_of("sub-amu02") == "amu"


def test_sampling_weights_and_the_left_right_axis() -> None:
    weights = md.sampling_weights({"a": "big", "b": "big", "c": "big", "d": "big", "e": "small"})
    share_big, share_small = sum(weights[k] for k in "abcd"), weights["e"]
    assert share_big / share_small == pytest.approx(2.0)  # square root of 4 to 1
    assert md.sampling_weights({"a": "x", "b": "y"}, power=1.0) == {"a": 1.0, "b": 1.0}
    assert md.left_right_axis([2, 0, 1]) == 0 and md.left_right_axis([0, 1, 2]) == 2


def test_b_output_scores_through_its_own_label_map() -> None:
    b = labelmaps.SPINEBENCH_B
    values = np.array([md.INDEX[n] for n in ("background", "C1", "body_C3", "posterior_C3", "disc_C3-C4")])
    assert list(labelmaps.to_cspineseg(values, b)) == [0, 0, 1, 0, 2]
    assert b.has_levels() and b.labels[md.INDEX["body_T1"]].level == "T1"
    assert labelmaps.TOOLS["spinebench-b"] is b


def test_marginal_dice_does_not_count_classes_a_voxel_may_be() -> None:
    sets = md.label_sets(md.label_ids(), md.PROTOCOLS, {})
    ids = {i["name"]: i["id"] for i in sets["ids"]}
    target = np.array([ids["cspineseg-expert:body"], ids["cspineseg-expert:background"]])
    allowed = np.array([md.BODY["C4"], md.BODY["T3"]])  # an unlabelled T3 body is allowed
    ruled_out = np.array([md.BODY["C4"], md.BODY["C5"]])  # a C5 body would have been labelled
    assert md.marginal_dice(allowed, target, sets) == {"cspineseg-expert:body": 1.0}
    assert md.marginal_dice(ruled_out, target, sets)["cspineseg-expert:body"] == pytest.approx(2 / 3)


def test_the_marginal_loss_reduces_to_cross_entropy_and_ignores_unknown_voxels() -> None:
    torch = pytest.importorskip("torch")
    from spinebench.marginal import MarginalLoss

    sets = md.label_sets(md.label_ids(), md.PROTOCOLS, {})
    ids = {i["name"]: i["id"] for i in sets["ids"]}
    loss = MarginalLoss(sets, weight_dice=0.0)
    generator = torch.Generator().manual_seed(0)
    logits = torch.randn(1, len(md.FINE), 2, 3, 4, generator=generator, requires_grad=True)
    fine = torch.full((1, 2, 3, 4), md.BACKGROUND)
    fine[0, 1] = md.DISC["C3-C4"]
    target = torch.full((1, 1, 2, 3, 4), ids["whole-spine:background"])
    target[0, 0, 1] = ids["whole-spine:disc C3-C4"]  # singleton sets: plain cross-entropy
    expected = torch.nn.functional.cross_entropy(logits, fine)
    assert torch.allclose(loss(logits, target), expected, atol=1e-5)
    target[0, 0, 0, 0, 0] = md.UNKNOWN
    loss(logits, target).backward()
    assert torch.count_nonzero(logits.grad[0, :, 0, 0, 0]) == 0 and torch.count_nonzero(logits.grad) > 0


def test_the_marginal_dice_term_rewards_allowed_classes_on_cspineseg_background() -> None:
    torch = pytest.importorskip("torch")
    from spinebench.marginal import MarginalLoss

    sets = md.label_sets(md.label_ids(), md.PROTOCOLS, {})
    ids = {i["name"]: i["id"] for i in sets["ids"]}
    loss = MarginalLoss(sets, weight_ce=0.0)

    def dice_loss(background_guess: str) -> float:
        logits = torch.full((1, len(md.FINE), 1, 1, 2), -20.0)
        logits[0, md.BODY["C4"], 0, 0, 0] = 20.0  # the labelled body: right
        logits[0, md.INDEX[background_guess], 0, 0, 1] = 20.0  # the background voxel
        target = torch.tensor([[[[[ids["cspineseg-expert:body"], ids["cspineseg-expert:background"]]]]]])
        return float(loss(logits, target))

    # Mean over CSpineSeg's two labels; disc, absent and not predicted, scores 1. T3 may be unlabelled, so no false
    # positive; C5 would have been labelled, so body Dice is 2 / 3.
    assert dice_loss("body_T3") == pytest.approx(-1.0, abs=1e-4)
    assert dice_loss("body_C5") == pytest.approx(-(2 / 3 + 1) / 2, abs=1e-4)
    assert dice_loss("posterior_C4") == pytest.approx(-1.0, abs=1e-4)
    counts = loss.group_counts(torch.zeros(1, len(md.FINE), 1, 1, 1), torch.tensor([[[[[ids["whole-spine:C3"]]]]]]))
    assert [int(c[0]) for c in counts] == [0, 0, 1]  # a C3 voxel predicted as background: one bone false negative


def test_b_trainer_shim_puts_spinebench_on_the_path() -> None:
    source = kaggle.b_trainer_shim(Path("/tmp/pkg"))
    assert "sys.path.insert(0, '/tmp/pkg')" in source and f"import {kaggle.B_TRAINER}" in source
    compile(source, "spinebench_b_trainer.py", "exec")
    assert "b-prepare" in kaggle.STAGES


def test_parts_of_b_data_must_share_their_plans(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kaggle, "INPUT", tmp_path / "input")
    for part, plans in (("part1", "{}"), ("part2", '{"other": 1}')):
        folder = tmp_path / "input" / part / "nnUNet_preprocessed" / "Dataset201_SpineB"
        folder.mkdir(parents=True)
        (folder / f"{kaggle.PLANS}.json").write_text(plans)
        (folder / f"{part}.b2nd").write_text("x")
    with pytest.raises(SystemExit, match="planned differently"):
        kaggle.merge_preprocessed(tmp_path / "merged")
    (tmp_path / "input" / "part2" / "nnUNet_preprocessed" / "Dataset201_SpineB" / f"{kaggle.PLANS}.json").write_text("{}")
    assert kaggle.merge_preprocessed(tmp_path / "merged") == 2
    assert {p.name for p in (tmp_path / "merged" / "Dataset201_SpineB").iterdir()} == {
        f"{kaggle.PLANS}.json", "part1.b2nd", "part2.b2nd"}


@pytest.mark.skipif(not os.environ.get("SPINEBENCH_NNUNET_TEST"), reason="slow: set SPINEBENCH_NNUNET_TEST=1")
def test_b_trains_and_predicts_with_nnunet(tmp_path: Path) -> None:
    """End to end with nnU-Net 2.8.1 on the CPU: plan, preprocess, two tiny epochs of B's trainer, predict."""

    pytest.importorskip("torch")
    nnunetv2 = pytest.importorskip("nnunetv2")
    cases, _ = all_cases(tmp_path, heldout=0.3)
    md.write_b_dataset(cases, tmp_path / "raw", 201, folds=2)
    raw, preprocessed, results = tmp_path / "raw", tmp_path / "pre", tmp_path / "results"
    env = {**os.environ, "nnUNet_raw": str(raw), "nnUNet_preprocessed": str(preprocessed), "nnUNet_results": str(results),
           "nnUNet_compile": "f", "SPINEBENCH_EPOCHS": "2", "SPINEBENCH_ITERATIONS": "2", "SPINEBENCH_VAL_ITERATIONS": "1",
           "SPINEBENCH_SAVE_EVERY": "1"}

    def run(*command: str, **extra: str) -> None:
        result = subprocess.run(command, env={**env, **extra}, capture_output=True, text=True)
        assert result.returncode == 0, f"{command[0]} failed:\n{result.stderr[-4000:]}"

    run("nnUNetv2_extract_fingerprint", "-d", "201", "-np", "1", "--verify_dataset_integrity")
    run("nnUNetv2_plan_experiment", "-d", "201", "-pl", kaggle.PLANNER)
    run("nnUNetv2_preprocess", "-d", "201", "-plans_name", kaggle.PLANS, "-c", kaggle.CONFIGURATION, "-np", "1")
    for file in ("splits_final.json", "label_sets.json"):
        shutil.copy2(raw / "Dataset201_SpineB" / file, preprocessed / "Dataset201_SpineB" / file)
    shim = Path(nnunetv2.__file__).parent / "training" / "nnUNetTrainer" / "spinebench_b_trainer.py"
    shim.write_text(kaggle.b_trainer_shim(ROOT))
    try:
        # One data-loading process: the planner, which also reads nnUNet_n_proc_DA, would reject 0.
        run("nnUNetv2_train", "201", kaggle.CONFIGURATION, "0", "-p", kaggle.PLANS, "-tr", kaggle.B_TRAINER, "-device", "cpu",
            nnUNet_n_proc_DA="1")
        model = results / "Dataset201_SpineB" / f"{kaggle.B_TRAINER}__{kaggle.PLANS}__{kaggle.CONFIGURATION}"
        assert json.loads((model / "dataset.json").read_text())["labels"]["disc_C2-C3"] == md.INDEX["disc_C2-C3"]
        summary = json.loads((model / "fold_0" / "validation" / "summary_b.json").read_text())
        assert summary["cases"] > 0 and summary["protocols"]
        import torch

        checkpoint = torch.load(model / "fold_0" / "checkpoint_final.pth", map_location="cpu", weights_only=False)
        plans = json.loads((model / "plans.json").read_text())
        assert tuple(checkpoint["inference_allowed_mirroring_axes"]) == (md.left_right_axis(plans["transpose_forward"]),)
        out = tmp_path / "predicted"
        run("nnUNetv2_predict", "-i", str(raw / "Dataset201_SpineB" / "imagesTs"), "-o", str(out), "-d", "201",
            "-c", kaggle.CONFIGURATION, "-p", kaggle.PLANS, "-tr", kaggle.B_TRAINER, "-f", "0", "-device", "cpu")
        predictions = sorted(out.glob("*.nii.gz"))
        assert len(predictions) == len(list((raw / "Dataset201_SpineB" / "imagesTs").glob("*.nii.gz")))
        assert all(np.asarray(nib.load(str(p)).dataobj).max() < len(md.FINE) for p in predictions)
    finally:
        shim.unlink(missing_ok=True)
