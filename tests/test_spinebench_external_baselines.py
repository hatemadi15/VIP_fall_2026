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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from spinebench import baselines, external, kaggle, labelmaps  # noqa: E402
from spinebench import multidataset as md  # noqa: E402
from spinebench.annotation import Point  # noqa: E402

nib = pytest.importorskip("nibabel")
B = labelmaps.SPINEBENCH_B


def save(array: np.ndarray, affine: np.ndarray, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(array, affine), str(path))
    return path


def disc_slab(shape=(4, 20, 40), level: str = "C3-C4", k=(18, 21), j=(6, 12)) -> np.ndarray:
    """B-class labels with one disc: a slab across the head-foot axis k, between AP rows j."""

    labels = np.zeros(shape, dtype=np.uint8)
    labels[:, j[0]:j[1], k[0]:k[1]] = md.DISC[level]
    return labels


def test_sct_disc_values_name_the_disc_below_a_vertebra(tmp_path: Path) -> None:
    assert [external.sct_disc_name(v) for v in (1, 2, 3, 4, 8, 9, 25, 26)] == [
        None, None, "C2-C3", "C3-C4", "C7-T1", "T1-T2", "L5-S1", None]
    points = np.zeros((4, 20, 40), dtype=np.uint8)
    points[1, 13, 19] = 4  # C3-C4, at the disc's posterior edge
    points[1, 13, 30] = 2  # C1-C2: no disc in B's classes
    affine = np.diag([2.0, 1.0, 1.0, 1.0])
    parsed = external.sct_disc_points(save(points, affine, tmp_path / "discs.nii.gz"))
    assert parsed == [Point("C3-C4", (2.0, 13.0, 19.0))]


def test_a_disc_point_takes_the_nearest_predicted_disc_within_the_radius() -> None:
    affine = np.eye(4)
    labels = disc_slab()
    outcomes = external.disc_point_outcomes(
        [Point("C3-C4", (1.0, 13.0, 19.0)),  # 2 mm behind the disc's posterior edge (row 11)
         Point("C4-C5", (1.0, 13.0, 19.0)),  # the disc is there, but it is C3-C4
         Point("C3-C4", (1.0, 19.0, 19.0)),  # 8 mm away: missed
         Point("C3-C4", (1.0, 13.0, 90.0))], labels, B, affine)
    assert [r["outcome"] for r in outcomes] == ["correct", "wrong level", "missed", "outside image"]
    assert outcomes[0]["distance_mm"] == 2.0 and outcomes[1]["offset"] == -1.0
    rows = [{**r, "cluster": c, "vendor": v} for r, c, v in zip(outcomes[:3], ("a", "a", "b"), ("GE", "GE", "Siemens"))]
    summary = {(s["group"], s["value"]): s for s in external.summarize_points(rows, ("vendor",))}
    assert summary[("all", "")]["points"] == 3 and summary[("all", "")]["clusters"] == 2
    assert summary[("vendor", "GE")]["estimate"] == pytest.approx(0.5)


def test_spine_generic_and_neck_positions_cases_pair_predictions_with_manual_points(tmp_path: Path) -> None:
    root = tmp_path / "data-multi-subject"
    (root).mkdir()
    (root / "participants.tsv").write_text("participant_id\tinstitution_id\tmanufacturer\tsex\tage\theight\tweight\n"
                                           "sub-amu01\tamu\tSiemens\tM\t30\t180\t75\n")
    save(np.zeros((2, 2, 2), np.uint8), np.eye(4),
         root / "derivatives" / "labels" / "sub-amu01" / "anat" / "sub-amu01_T2w_label-discs_dlabel.nii.gz")
    predictions = tmp_path / "oof"
    save(np.zeros((2, 2, 2), np.uint8), np.eye(4), predictions / "sub-amu01.nii.gz")
    [case] = external.spine_generic_cases(predictions, root)
    assert case["points"].name.endswith("_label-discs_dlabel.nii.gz")
    assert (case["site"], case["vendor"], case["cluster"]) == ("amu", "Siemens", "sites:amu")
    neck = tmp_path / "ds004507"
    save(np.zeros((2, 2, 2), np.uint8), np.eye(4), neck / "derivatives" / "labels" / "sub-002" / "ses-headUp" /
         "anat" / "sub-002_ses-headUp_T2w_labels-disc-manual.nii.gz")
    save(np.zeros((2, 2, 2), np.uint8), np.eye(4), tmp_path / "pred" / "sub-002_ses-headUp_T2w.nii.gz")
    [case] = external.neck_positions_cases(tmp_path / "pred", neck)
    assert (case["subject"], case["posture"], case["cluster"]) == ("sub-002", "headUp", "sub-002")
    rows = external.score_points([case, {"prediction": None, "points": case["points"], "cluster": "x"}], B)
    assert [r["outcome"] for r in rows] == ["no prediction"]  # a points file with no disc gives no rows


def test_whole_spine_agreement_reads_b_through_whole_spines_label_sets(tmp_path: Path) -> None:
    root = tmp_path / "ds005616"
    labels = np.zeros((4, 20, 40), dtype=np.int16)
    labels[:, 6:12, 10:16] = 39  # C3, whole vertebra
    labels[:, 6:12, 18:21] = 223  # C3-C4 disc
    save(labels, np.eye(4), root / "derivatives" / "labels" / "sub-ws01" / "anat" / "sub-ws01_T2w_label-spine_dseg.nii.gz")
    predicted = np.zeros(labels.shape, dtype=np.uint8)
    predicted[:, 6:9, 10:16] = md.BODY["C3"]  # body and posterior elements: both inside C3's set
    predicted[:, 9:12, 10:16] = md.POSTERIOR["C3"]
    predicted[:, 6:12, 18:21] = md.DISC["C4-C5"]  # the right disc, named one level too low
    save(predicted, np.eye(4), tmp_path / "oof" / "sub-ws01.nii.gz")
    rows = {r["label"]: r["dice"] for r in external.whole_spine_agreement(tmp_path / "oof", root)}
    assert rows == {"C3": 1.0, "disc C3-C4": 0.0}


def test_two_stage_keeps_m_mix_masks_and_takes_totalspinesegs_levels() -> None:
    masks = np.zeros((2, 10, 30), dtype=np.uint8)
    masks[:, 2:6, 2:8] = 1  # a body TotalSpineSeg calls C3 (13)
    masks[:, 2:6, 9:11] = 2  # a disc it calls C3-C4 (64)
    masks[:, 2:6, 12:18] = 1  # a body it misses
    levels = np.zeros(masks.shape, dtype=np.int16)
    levels[:, 1:9, 2:8] = 13
    levels[:, 2:6, 9:11] = 64
    out = baselines.two_stage(masks, levels)
    assert out[0, 3, 4] == md.BODY["C3"] and out[0, 3, 10] == md.DISC["C3-C4"]
    assert out[0, 3, 14] == baselines.NO_LEVEL_BODY
    assert np.array_equal(labelmaps.to_cspineseg(out, labelmaps.TWO_STAGE), masks)  # M_mix's Dice, unchanged
    assert labelmaps.TOOLS["two-stage"].labels[baselines.NO_LEVEL_DISC].kind == "disc"


def test_naive_pooling_names_every_voxel_by_a_heuristic() -> None:
    affine = np.eye(4)  # RAS: j runs anterior, k superior
    whole = np.zeros((2, 20, 30), dtype=np.int16)
    whole[:, 2:18, 20:26] = 39  # C3, around the canal: in front of it its body, behind it its posterior elements
    whole[:, 10:18, 17:19] = 223  # C3-C4
    whole[:, 4:7, 2:28] = 201  # the canal
    whole[:, 12:14, 5:7] = 150  # a value the map does not list
    out = baselines.naive_classes(whole, affine, "whole-spine")
    assert out[0, 16, 22] == md.BODY["C3"] and out[0, 2, 22] == md.POSTERIOR["C3"]
    assert out[0, 11, 18] == md.DISC["C3-C4"] and out[0, 5, 22] == md.INDEX["background"]
    assert out[0, 13, 6] == baselines.UNKNOWN and out[0, 0, 0] == md.INDEX["background"]
    spider = np.zeros((2, 20, 30), dtype=np.int16)
    spider[:, 10:18, 2:8] = 1  # the lowest vertebra: taken as L5
    spider[:, 10:18, 9:11] = 202  # the second disc from the bottom: L4-L5
    spider[:, 10:18, 12:18] = 2
    spider[:, 4:7, :] = 100
    out = baselines.naive_classes(spider, affine, "spider")
    assert out[0, 14, 4] == md.BODY["L5"] and out[0, 14, 15] == md.BODY["L4"] and out[0, 14, 10] == md.DISC["L4-L5"]
    cspine = np.zeros((2, 20, 40), dtype=np.uint8)
    cspine[:, 8:16, 30:36] = 1
    cspine[:, 8:16, 26:29] = 2
    cspine[:, 8:16, 18:24] = 1
    out = baselines.naive_classes(cspine, affine, "cspineseg-expert")
    assert out[0, 10, 32] == md.BODY["C2"] and out[0, 10, 20] == md.BODY["C3"] and out[0, 10, 27] == md.DISC["C2-C3"]
    assert out[0, 2, 2] == md.INDEX["background"]


def test_the_token_network_adds_a_one_hot_dataset_map() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("nnunetv2")
    from spinebench import b_trainer

    seen = {}

    class Inner(torch.nn.Module):
        def forward(self, x):
            seen["x"] = x
            return x[:, :1]

    network = b_trainer.TokenNetwork(Inner(), default=0)
    x = torch.zeros(2, 1, 3, 4, 5)
    network.tokens = torch.tensor([2, 3])
    network(x)
    channels = seen["x"][:, 1:, 0, 0, 0]
    assert seen["x"].shape[1] == 1 + len(b_trainer.TOKEN_DATASETS)
    assert channels.tolist() == [[0, 0, 1, 0], [0, 0, 0, 1]]
    network.tokens = None
    network(x[:1])
    assert seen["x"][0, 1:, 0, 0, 0].tolist() == [1, 0, 0, 0]  # the default: cspineseg
    assert kaggle.B_TRAINERS["b-token"] == "nnUNetTrainer_spinebenchB_token"
    assert issubclass(b_trainer.nnUNetTrainer_spinebenchB_token, b_trainer.nnUNetTrainer_spinebenchB)


def test_score_runs_use_the_right_label_map_and_test_sets_wait_for_frozen(tmp_path: Path,
                                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    assert [kaggle.scored_labelmap(n) for n in ("spineps", "nnunet-cspinesegmix", "spinebench-b-fold0",
                                                "naive-pooling", "two-stage")] == [
        "spineps", "cspineseg", "spinebench-b", "spinebench-b", "two-stage"]
    monkeypatch.setattr(kaggle, "INPUT", tmp_path / "input")
    monkeypatch.setattr(kaggle, "WORKING", tmp_path / "working")
    (tmp_path / "input" / "collect" / "predictions" / "spinebench-b-oof" / "spine-generic").mkdir(parents=True)
    kaggle.stage_score_external()  # not frozen: spine-generic is not scored, nor unpacked
    assert not (tmp_path / "working" / "results_external" / "spinebench-b" / "spine-generic").exists()


@pytest.mark.skipif(not os.environ.get("SPINEBENCH_NNUNET_TEST"), reason="slow: set SPINEBENCH_NNUNET_TEST=1")
def test_naive_pooling_and_the_token_arm_train_and_predict_with_nnunet(tmp_path: Path) -> None:
    """End to end on the CPU: baseline 4's dataset trained with B's trainer, and B with the dataset token."""

    pytest.importorskip("torch")
    nnunetv2 = pytest.importorskip("nnunetv2")
    import test_spinebench_multidataset as mt

    cases, _ = mt.all_cases(tmp_path)
    raw, pre, results = tmp_path / "raw", tmp_path / "pre", tmp_path / "results"
    env = {**os.environ, "nnUNet_raw": str(raw), "nnUNet_preprocessed": str(pre), "nnUNet_results": str(results),
           "nnUNet_compile": "f", "SPINEBENCH_EPOCHS": "1", "SPINEBENCH_ITERATIONS": "2", "SPINEBENCH_VAL_ITERATIONS": "1",
           "SPINEBENCH_SAVE_EVERY": "1"}

    def run(*command: str, **extra: str) -> None:
        result = subprocess.run(command, env={**env, **extra}, capture_output=True, text=True)
        assert result.returncode == 0, f"{command[0]} failed:\n{result.stderr[-4000:]}"

    shim = Path(nnunetv2.__file__).parent / "training" / "nnUNetTrainer" / "spinebench_b_trainer.py"
    shim.write_text(kaggle.b_trainer_shim(ROOT))
    try:
        for dataset_id, naive, trainer in ((202, True, kaggle.B_TRAINERS["b"]), (201, False, kaggle.B_TRAINERS["b-token"])):
            md.write_b_dataset(cases, raw, dataset_id, folds=2, naive=naive)
            name = next(p.name for p in raw.glob(f"Dataset{dataset_id}_*"))
            run("nnUNetv2_extract_fingerprint", "-d", str(dataset_id), "-np", "1", "--verify_dataset_integrity")
            run("nnUNetv2_plan_experiment", "-d", str(dataset_id), "-pl", kaggle.PLANNER)
            run("nnUNetv2_preprocess", "-d", str(dataset_id), "-plans_name", kaggle.PLANS, "-c", kaggle.CONFIGURATION, "-np", "1")
            for file in ("splits_final.json", "label_sets.json"):
                shutil.copy2(raw / name / file, pre / name / file)
            run("nnUNetv2_train", str(dataset_id), kaggle.CONFIGURATION, "0", "-p", kaggle.PLANS, "-tr", trainer,
                "-device", "cpu", nnUNet_n_proc_DA="1")
            out = tmp_path / f"predicted{dataset_id}"
            run("nnUNetv2_predict", "-i", str(raw / name / "imagesTs"), "-o", str(out), "-d", str(dataset_id), "-c",
                kaggle.CONFIGURATION, "-p", kaggle.PLANS, "-tr", trainer, "-f", "0", "-device", "cpu",
                SPINEBENCH_B_TOKEN="spine-generic")
            assert all(np.asarray(nib.load(str(p)).dataobj).max() < len(md.FINE) for p in out.glob("*.nii.gz"))
            summary = json.loads(next(results.glob(f"{name}/{trainer}__*/fold_0/validation/summary_b.json")).read_text())
            assert summary["cases"] > 0
    finally:
        shim.unlink(missing_ok=True)
