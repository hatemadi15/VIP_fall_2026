from __future__ import annotations

import itertools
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
    assert [i.id for i in ids] == list(range(len(ids))) and len(ids) == 143
    regions = [i for i in ids if i.protocol == "cspineseg-expert" and i.name.split(":")[1].startswith("background")]
    assert len(regions) == 4 and all(i.background for i in regions)  # every region is background to the loss
    cspine = md.PROTOCOLS["cspineseg-expert"]
    assert md.BODY["T3"] not in cspine.sets["background"] and md.POSTERIOR["C4"] in cspine.sets["background"]
    assert md.BODY["T3"] in cspine.sets["background bottom"] and md.C1 in cspine.sets["background above"]
    assert cspine.sets["body"] == {md.BODY[v] for v in md.CSPINESEG_BODIES} and md.BODY["L2"] not in cspine.sets["body"]
    whole = md.PROTOCOLS["whole-spine"]
    assert whole.sets[whole.values[41]] == {md.C1} and whole.sets[whole.values[40]] == {md.BODY["C2"], md.POSTERIOR["C2"]}
    assert whole.values[224] == "disc C2-C3" and whole.values[92] == "S1" and whole.values[200] == "background"
    generic = md.PROTOCOLS["spine-generic"]
    assert 46 not in generic.values and 96 not in generic.values  # L6 and L5-L6 stay unknown: any class
    spider = md.PROTOCOLS["spider"]
    assert spider.values[1] == spider.values[25] == "vertebra" and spider.values[100] == "background"
    assert md.BODY["S1"] in spider.sets["background"]  # SPIDER leaves the sacrum unlabelled
    rules = {  # CSpineSeg's background by region (2026-11-16): what each may and may not be
        "background": (("posterior_C4",), ("C1", "body_T2", "body_C2", "disc_C2-C3", "body_L3")),
        "background above": (("C1",), ("posterior_C4", "body_C2", "disc_C2-C3")),
        "background top": (("C1", "posterior_C2"), ("body_C2", "body_T2", "disc_C2-C3")),
        "background bottom": (("posterior_C4", "body_T2", "disc_T1-T2", "body_L3"), ("C1", "body_C2", "disc_C2-C3")),
    }
    for region, (may, may_not) in rules.items():
        allowed = md.PROTOCOLS["cspineseg-expert"].sets[region]
        assert all(md.INDEX[n] in allowed for n in may) and not any(md.INDEX[n] in allowed for n in may_not), region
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
    assert summary["not_written"] == 0 and summary["label_ids"] == 143
    dataset = json.loads((folder / "dataset.json").read_text())
    assert sorted(dataset["labels"].values()) == list(range(143)) and dataset["labels"]["background"] == 0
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
            assert sets["case_protocols"][m["case_id"]] == m["protocol"]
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
    target = np.array([ids["cspineseg-expert:body"], ids["cspineseg-expert:background bottom"]])
    allowed = np.array([md.BODY["C4"], md.BODY["T3"]])  # below the annotated range, an unlabelled T3 body is allowed
    ruled_out = np.array([md.BODY["C4"], md.BODY["C5"]])  # a C5 body would have been labelled
    assert md.marginal_dice(allowed, target, sets) == {"cspineseg-expert:body": 1.0}
    assert md.marginal_dice(ruled_out, target, sets)["cspineseg-expert:body"] == pytest.approx(2 / 3)


def test_the_marginal_loss_reduces_to_weighted_cross_entropy_and_ignores_unknown_voxels() -> None:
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
    target[0, 0, 1] = ids["whole-spine:disc C3-C4"]  # singleton sets: plain cross-entropy, times whole-spine's 0.75
    expected = md.PROTOCOLS["whole-spine"].weight * torch.nn.functional.cross_entropy(logits, fine)
    assert torch.allclose(loss(logits, target), expected, atol=1e-5)
    target[0, 0, 0, 0, 0] = md.UNKNOWN
    loss(logits, target).backward()
    assert torch.count_nonzero(logits.grad[0, :, 0, 0, 0]) == 0 and torch.count_nonzero(logits.grad) > 0


def test_protocol_weights_are_absolute_even_when_a_batch_holds_one_protocol() -> None:
    torch = pytest.importorskip("torch")
    from spinebench.marginal import MarginalLoss

    sets = md.label_sets(md.label_ids(), md.PROTOCOLS, {})
    ids = {i["name"]: i["id"] for i in sets["ids"]}
    loss = MarginalLoss(sets)
    logits = torch.randn(2, len(md.FINE), 2, 3, 4, generator=torch.Generator().manual_seed(1))

    def batch(provenance: str) -> torch.Tensor:
        target = torch.full((2, 1, 2, 3, 4), ids[f"cspineseg-{provenance}:background"])
        target[:, 0, 1] = ids[f"cspineseg-{provenance}:body"]
        target[:, 0, 0, 0] = ids[f"cspineseg-{provenance}:disc"]
        return target

    # Silver labels at weight 0.5 count half as much as expert ones, though each batch holds only one protocol.
    assert float(loss(logits, batch("silver"))) == pytest.approx(0.5 * float(loss(logits, batch("expert"))), rel=1e-5)


def test_spine_generic_sites_that_share_a_person_form_one_fold_group() -> None:
    def row(subject: str, site: str, vendor: str, person: tuple[str, str, str, str]) -> dict[str, str]:
        return {"participant_id": subject, "institution_id": site, "manufacturer": vendor,
                **dict(zip(("sex", "age", "height", "weight"), person))}

    rows = [row("sub-tokyo750w01", "tokyo750w", "GE", ("M", "36", "177", "70")),
            row("sub-tokyoIngenia01", "tokyo", "Philips", ("M", "36", "177", "70")),  # the same person
            row("sub-tokyoSkyra02", "tokyoSkyra", "Siemens", ("F", "30", "160", "48")),
            row("sub-tokyo750w02", "tokyo750w", "GE", ("F", "30", "160", "48")),  # joins Skyra to the others
            row("sub-amu01", "amu", "Siemens", ("M", "25", "180", "75")),
            row("sub-mniS01", "mni", "Siemens", ("n/a", "", "", ""))]  # incomplete: matches nobody
    groups = md.site_groups(rows)
    assert groups["sub-tokyo750w01"] == groups["sub-tokyoIngenia01"] == groups["sub-tokyoSkyra02"] == (
        "sites:tokyo+tokyo750w+tokyoSkyra", "GE+Philips+Siemens")
    assert groups["sub-amu01"] == ("sites:amu", "Siemens") and groups["sub-mniS01"] == ("sites:mni", "Siemens")


def test_folds_are_balanced_over_strata() -> None:
    cases = [md.Case("spine-generic", f"sub-{v}{n}", f"sites:{v}{n}", Path("x"), protocol="spine-generic", stratum=v)
             for v, count in (("GE", 5), ("Siemens", 20)) for n in range(count)]
    folds = md.assign_folds(cases, folds=5)
    ge = sorted(f for c, f in zip(cases, folds) if c.stratum == "GE")
    assert ge == [0, 1, 2, 3, 4]  # one GE site per fold, not wherever the hash puts them
    assert sorted(folds.count(f) for f in range(5)) == [5, 5, 5, 5, 5]
    assert md.bids_spine_cases.__defaults__[0] == 0.0  # whole-spine is scored out of fold: nothing held out


def test_b_collect_gathers_each_folds_validation_predictions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kaggle, "INPUT", tmp_path / "input")
    monkeypatch.setattr(kaggle, "WORKING", tmp_path / "working")
    raw = tmp_path / "input" / "prep" / "nnUNet_raw" / "Dataset201_SpineB"
    raw.mkdir(parents=True)
    (raw / "case_id_mapping.json").write_text(json.dumps([
        {"case_id": "B_0001", "dataset": "spine-generic", "output_name": "sub-amu01", "split": "train", "fold": 0},
        {"case_id": "B_0002", "dataset": "whole-spine", "output_name": "sub-ws01", "split": "train", "fold": 1}]))
    model = (tmp_path / "input" / "train" / "nnUNet_results" / "Dataset201_SpineB" /
             f"{kaggle.B_TRAINER}__{kaggle.PLANS}__{kaggle.CONFIGURATION}")
    for case, fold in (("B_0001", 0), ("B_0002", 1)):
        (model / f"fold_{fold}" / "validation").mkdir(parents=True)
        (model / f"fold_{fold}" / "validation" / f"{case}.nii.gz").write_text(case)
    kaggle.stage_b_collect()
    out = tmp_path / "working" / "predictions" / "spinebench-b-oof"
    assert (out / "spine-generic" / "sub-amu01.nii.gz").read_text() == "B_0001"
    assert (out / "whole-spine" / "sub-ws01.nii.gz").read_text() == "B_0002"
    assert "whole-spine,sub-ws01,1" in (out / "folds.csv").read_text()


def test_b_collect_merges_folds_trained_in_separate_notebooks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kaggle, "INPUT", tmp_path / "input")
    monkeypatch.setattr(kaggle, "WORKING", tmp_path / "working")
    monkeypatch.setattr(kaggle, "SCRATCH", tmp_path / "scratch")
    raw = tmp_path / "input" / "prep" / "nnUNet_raw" / "Dataset201_SpineB"
    raw.mkdir(parents=True)
    (raw / "case_id_mapping.json").write_text(json.dumps([
        {"case_id": "B_0001", "dataset": "spine-generic", "output_name": "sub-amu01", "split": "train", "fold": 0},
        {"case_id": "B_0002", "dataset": "whole-spine", "output_name": "sub-ws01", "split": "train", "fold": 1}]))
    for notebook, case, fold in (("b-f0", "B_0001", 0), ("b-f1", "B_0002", 1)):
        model = (tmp_path / "input" / notebook / "nnUNet_results" / "Dataset201_SpineB" /
                 f"{kaggle.B_TRAINER}__{kaggle.PLANS}__{kaggle.CONFIGURATION}")
        (model / f"fold_{fold}" / "validation").mkdir(parents=True)
        (model / f"fold_{fold}" / "validation" / f"{case}.nii.gz").write_text(case)
        (model / f"fold_{fold}" / "checkpoint_final.pth").write_text("done")
    kaggle.stage_b_collect()
    out = tmp_path / "working" / "predictions" / "spinebench-b-oof"
    assert (out / "spine-generic" / "sub-amu01.nii.gz").read_text() == "B_0001"
    assert (out / "whole-spine" / "sub-ws01.nii.gz").read_text() == "B_0002"


def test_b_saves_a_checkpoint_every_epoch_unless_told_otherwise(monkeypatch: pytest.MonkeyPatch) -> None:
    """B's epochs take about 7 minutes on a T4, so a session stopped at its time budget loses at most the one under way."""

    pytest.importorskip("nnunetv2")
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

    from spinebench import b_trainer

    def base_init(self, plans, configuration, fold, dataset_json, device=None) -> None:
        self.save_every, self.preprocessed_dataset_folder_base = 50, "/nonexistent"

    monkeypatch.setattr(nnUNetTrainer, "__init__", base_init)
    for value, expected in ((None, 1), ("5", 5)):
        if value is None:
            monkeypatch.delenv("SPINEBENCH_SAVE_EVERY", raising=False)
        else:
            monkeypatch.setenv("SPINEBENCH_SAVE_EVERY", value)
        trainer = object.__new__(b_trainer.nnUNetTrainer_spinebenchB)
        with pytest.raises(RuntimeError, match="label_sets.json"):  # stops after the settings, at the missing file
            b_trainer.nnUNetTrainer_spinebenchB.__init__(trainer, {}, "3d_fullres", 0, {})
        assert trainer.save_every == expected


def test_every_b_trainer_arm_exists_and_differs_as_named() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("nnunetv2")
    from spinebench import b_trainer

    arms = {name: getattr(b_trainer, cls) for name, cls in kaggle.B_TRAINERS.items()}
    assert (arms["b"].sampling_by, arms["b"].sampling_power, arms["b"].equal_weights) == ("protocol", 0.5, False)
    assert arms["b-uniform"].sampling_power == 1.0 and arms["b-perdataset"].sampling_by == "dataset"
    assert arms["b-equalweights"].equal_weights and all(issubclass(a, arms["b"]) for a in arms.values())


def per_label_dice(loss, probabilities, target, members):
    """The marginal Dice as first written, with an array per label: the reference for the version without them."""

    import torch

    ruled_out = probabilities * ~members
    sample_protocol = loss.protocol_of[target].flatten(1).max(1).values
    axes = tuple(range(2, probabilities.ndim))
    total, present = probabilities.new_zeros(()), 0
    for protocol in sample_protocol.unique().tolist():
        labels = loss.dice_ids[protocol] if protocol >= 0 else None
        if labels is None or labels.numel() == 0:
            continue
        rows = sample_protocol == protocol
        sets = loss.members[labels].float()
        inside = torch.einsum("bf...,lf->bl...", probabilities[rows], sets)
        false_mass = torch.einsum("bf...,lf->bl...", ruled_out[rows], sets)
        own = (target[rows].unsqueeze(1) == labels.view(1, -1, *[1] * (target.ndim - 1))).float()
        tp, fn, fp = (inside * own).sum(axes), ((1 - inside) * own).sum(axes), (false_mass * (1 - own)).sum(axes)
        if loss.batch_dice:
            tp, fp, fn = tp.sum(0), fp.sum(0), fn.sum(0)
        dc = (2 * tp + loss.smooth) / (2 * tp + fp + fn + loss.smooth).clamp_min(1e-8)
        total, present = total + loss.protocol_weight[protocol] * dc.mean(), present + 1
    return total / present if present else total


@pytest.mark.parametrize("batch_dice", [True, False])
@pytest.mark.parametrize("shape", [(4, 5, 6), (7, 9)])  # 3D patches, and the 2D models' slices
def test_the_marginal_dice_without_per_label_arrays_matches_the_per_label_one(batch_dice, shape) -> None:
    """Two whole-spine samples (48 labels), spine-generic (48), CSpineSeg and SPIDER, with unknown voxels."""

    torch = pytest.importorskip("torch")
    from spinebench.marginal import MarginalLoss

    sets = md.label_sets(md.label_ids(), md.PROTOCOLS, {})
    loss = MarginalLoss(sets, batch_dice=batch_dice)
    by_protocol = {}
    for entry in sets["ids"]:
        if entry["protocol"]:
            by_protocol.setdefault(entry["protocol"], []).append(entry["id"])
    generator = torch.Generator().manual_seed(2)
    protocols = ["whole-spine", "whole-spine", "spine-generic", "cspineseg-silver", "spider"]
    target = torch.stack([torch.tensor(by_protocol[p])[torch.randint(len(by_protocol[p]), shape, generator=generator)]
                          for p in protocols])
    target[0].view(-1)[:3] = md.UNKNOWN
    logits = (3 * torch.randn(len(protocols), len(md.FINE), *shape, generator=generator)).requires_grad_()
    members = torch.movedim(loss.members[target], -1, 1)
    probabilities = torch.softmax(logits, 1)
    new, old = loss.dice(probabilities, target, members), per_label_dice(loss, probabilities, target, members)
    assert torch.allclose(new, old, rtol=1e-5, atol=1e-6)
    new_grad, = torch.autograd.grad(new, logits, retain_graph=True)
    old_grad, = torch.autograd.grad(old, logits)
    assert torch.allclose(new_grad, old_grad, rtol=1e-4, atol=1e-7)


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
        target = torch.tensor([[[[[ids["cspineseg-expert:body"], ids["cspineseg-expert:background bottom"]]]]]])
        return float(loss(logits, target))

    # Mean over CSpineSeg's two labels; disc, absent and not predicted, scores 1. Below the annotated range T3 may be
    # unlabelled, so no false positive; C5 would have been labelled, so body Dice is 2 / 3.
    assert dice_loss("body_T3") == pytest.approx(-1.0, abs=1e-4)
    assert dice_loss("body_C5") == pytest.approx(-(2 / 3 + 1) / 2, abs=1e-4)
    assert dice_loss("posterior_C4") == pytest.approx(-1.0, abs=1e-4)
    counts = loss.group_counts(torch.zeros(1, len(md.FINE), 1, 1, 1), torch.tensor([[[[[ids["whole-spine:C3"]]]]]]))
    assert [int(c[0]) for c in counts] == [0, 0, 1]  # a C3 voxel predicted as background: one bone false negative


def test_b_summary_finishes_a_validation_cut_by_the_time_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """2026-11-21: the fixed fold 0's b-agnostic exported all 338 validation cases, then the session's time ran out
    while B's summary was being computed. b-summary writes it on CPU, as the trainer would, with the arm's own
    label sets and the ground truth that B's data holds as .nii, and leaves an arm with a case missing alone."""

    pytest.importorskip("nnunetv2")
    monkeypatch.setattr(kaggle, "INPUT", tmp_path / "input")
    monkeypatch.setattr(kaggle, "WORKING", tmp_path / "working")
    monkeypatch.setattr(kaggle, "SCRATCH", tmp_path / "scratch")
    monkeypatch.setattr(kaggle, "pip", lambda *requirements: None)
    data = tmp_path / "input" / "b-data" / "nnUNet_preprocessed" / "Dataset201_SpineB"
    (data / "gt_segmentations").mkdir(parents=True)
    cases = ["case_0001", "case_0002", "case_0003"]
    (data / "splits_final.json").write_text(json.dumps([{"train": ["case_0009"], "val": cases}]))
    (data / "label_sets.json").write_text('{"which": "levels"}')
    (data / "label_sets_agnostic.json").write_text('{"which": "agnostic"}')
    for case in cases:
        save(np.full((2, 2, 2), 3, dtype=np.uint8), np.eye(4), data / "gt_segmentations" / f"{case}.nii")
    training = tmp_path / "input" / "s3" / "nnUNet_results" / "Dataset201_SpineB"
    for arm, exported, summarized in (("b", cases, True), ("b-agnostic", cases, False),
                                      ("b-uniform", cases[:2], False)):
        validation = training / f"{kaggle.B_TRAINERS[arm]}__{kaggle.PLANS}__{kaggle.CONFIGURATION}" / "fold_0" / "validation"
        validation.mkdir(parents=True)
        (validation.parent / "checkpoint_final.pth").write_bytes(b"weights")
        for case in exported:
            save(np.full((2, 2, 2), 3, dtype=np.uint8), np.eye(4), validation / f"{case}.nii.gz")
        (validation / ("summary_b.json" if summarized else "summary.json")).write_text("{}")
    calls = []

    def summary(predictions: Path, references: Path, sets: dict) -> dict:
        names = sorted(p.name for p in references.iterdir())
        calls.append((predictions.parent.parent.name.split("__")[0], sets["which"], names))
        return {"cases": len(names), "for_selection": {"cspineseg-expert": 0.5}}

    monkeypatch.setattr(md, "validation_summary", summary)
    kaggle.run("b-summary", trainer=("b", "b-agnostic", "b-uniform"))
    assert calls == [(kaggle.B_TRAINERS["b-agnostic"], "agnostic", [f"{c}.nii.gz" for c in cases])]
    out = tmp_path / "working" / "nnUNet_results" / "Dataset201_SpineB"
    folders = {arm: out / f"{kaggle.B_TRAINERS[arm]}__{kaggle.PLANS}__{kaggle.CONFIGURATION}" / "fold_0" / "validation"
               for arm in ("b", "b-agnostic", "b-uniform")}
    assert json.loads((folders["b-agnostic"] / "summary_b.json").read_text())["cases"] == 3
    assert (folders["b-agnostic"] / "summary_nnunet_label_ids.json").exists()
    assert (folders["b"] / "summary_b.json").read_text() == "{}"  # already summarized: untouched
    assert not (folders["b-uniform"] / "summary_b.json").exists()  # a case missing: left for a GPU session
    assert (folders["b-agnostic"].parent / "checkpoint_final.pth").exists()  # the whole output, for later stages
    monkeypatch.setattr(kaggle, "INPUT", tmp_path / "empty")
    with pytest.raises(SystemExit, match="Attach the training notebook"):
        kaggle.run("b-summary")


def test_b_trainer_shim_puts_spinebench_on_the_path() -> None:
    source = kaggle.b_trainer_shim(Path("/tmp/pkg"))
    assert "sys.path.insert(0, '/tmp/pkg')" in source
    assert all(name in source for name in kaggle.B_TRAINERS.values())
    compile(source, "spinebench_b_trainer.py", "exec")
    assert "b-prepare" in kaggle.STAGES and "b-collect" in kaggle.STAGES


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
    """End to end with nnU-Net 2.8.1 on the CPU: plan, preprocess, two tiny epochs of B's trainer, predict; then the
    demo app's path, with the shim gone: the model package and the app's in-process predictor (spinebench.app)."""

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
        validated = sorted((model / "fold_0" / "validation").glob("*.nii.gz"))
        assert validated and all(np.asarray(nib.load(str(p)).dataobj).max() < len(md.FINE) for p in validated)
        out = tmp_path / "predicted"
        # As nnunet-predict runs B: nnUNetv2_predict with the lighter export of spinebench.nnunet_export.
        run(sys.executable, "-m", "spinebench.nnunet_export", "-i", str(raw / "Dataset201_SpineB" / "imagesTs"),
            "-o", str(out), "-d", "201", "-c", kaggle.CONFIGURATION, "-p", kaggle.PLANS, "-tr", kaggle.B_TRAINER,
            "-f", "0", "-npp", "1", "-nps", "2", "-device", "cpu", PYTHONPATH=str(ROOT))
        predictions = sorted(out.glob("*.nii.gz"))
        assert len(predictions) == len(list((raw / "Dataset201_SpineB" / "imagesTs").glob("*.nii.gz")))
        assert all(np.asarray(nib.load(str(p)).dataobj).max() < len(md.FINE) for p in predictions)
    finally:
        shim.unlink(missing_ok=True)
    from spinebench.app.package import package_model
    from spinebench.app.predictors import NnUNetPredictor
    from spinebench.app.ui import process

    package = package_model(model, tmp_path / "demo_model", card={"name": "tiny B"})
    assert not list(package.rglob("validation")) and (package / "fold_0" / "checkpoint_final.pth").is_file()
    predictor = NnUNetPredictor(package, device="cpu")
    assert predictor.folds == (0,) and predictor.name == "tiny B"
    assert predictor.labels[md.INDEX["disc_C2-C3"]] == "disc_C2-C3" and len(predictor.labels) == len(md.FINE) - 1
    image = min((raw / "Dataset201_SpineB" / "imagesTs").glob("*.nii.gz"))
    result = process(predictor, image, tmp_path / "app")
    mask = nib.load(str(result["files"][0]))
    assert mask.shape == nib.load(str(image)).shape and np.allclose(mask.affine, nib.load(str(image)).affine)
    assert np.asarray(mask.dataobj).max() < len(md.FINE) and result["info"]["device"] == "cpu"
    assert result["info"]["voxel_order"] == "RAS"  # as B's writer stores its training images
    assert len(np.unique(np.asarray(mask.dataobj))) > 1  # so the comparison below is not of two empty masks
    # The same scan stored in another voxel order reaches B as the same array, so B gives the same mask.
    source = nib.load(str(image))
    data = np.asanyarray(source.dataobj)
    turn = nib.orientations.ornt_transform(nib.io_orientation(source.affine),
                                           nib.orientations.axcodes2ornt(("P", "I", "L")))
    stored = tmp_path / "stored_otherwise.nii.gz"
    nib.save(nib.Nifti1Image(nib.orientations.apply_orientation(data, turn),
                             source.affine @ nib.orientations.inv_ornt_aff(turn, data.shape)), str(stored))
    again = process(predictor, stored, tmp_path / "app2")
    assert nib.aff2axcodes(nib.load(str(again["files"][0])).affine) == ("P", "I", "L")
    assert np.array_equal(np.asarray(nib.as_closest_canonical(nib.load(str(again["files"][0]))).dataobj),
                          np.asarray(nib.as_closest_canonical(mask).dataobj))


def test_b_data_saves_its_test_images_when_no_test_case_has_labels(tmp_path: Path) -> None:
    """B's default holds nothing out, so no test case has labels and labelsTs never exists. The B0 smoke test on
    Kaggle stopped there; the step that keeps the test files for prediction must skip the missing folder."""

    cases, _ = all_cases(tmp_path, heldout=0.0)
    summary = md.write_b_dataset(cases, tmp_path / "raw", 201, folds=2)
    folder = tmp_path / "raw" / summary["dataset"]
    assert (folder / "imagesTs").is_dir() and not (folder / "labelsTs").exists()
    keep = tmp_path / "working" / "nnUNet_raw" / summary["dataset"]
    assert kaggle.keep_test_files(folder, keep) == ["imagesTs"]
    assert sorted(p.name for p in (keep / "imagesTs").iterdir()) == sorted(p.name for p in (folder / "imagesTs").iterdir())
    for file in ("dataset.json", "case_id_mapping.json", "splits_final.json", "label_sets.json"):
        assert (keep / file).is_file()
    held_out, _ = all_cases(tmp_path / "held", heldout=0.5)
    labelled = md.write_b_dataset(held_out, tmp_path / "held" / "raw", 201, folds=2)
    assert kaggle.keep_test_files(tmp_path / "held" / "raw" / labelled["dataset"],
                                  tmp_path / "held" / "keep") == ["imagesTs", "labelsTs"]


def test_cspineseg_regions_split_the_background_by_height_in_millimetres() -> None:
    """The 2026-11-16 fix: above the annotated range background or C1; in its top 20 mm also posterior bone; inside
    only background or posterior bone; in its bottom 10 mm and below also lower bodies and discs."""

    ids = md.label_ids()
    regions = md.region_ids(ids)["cspineseg-expert"]
    affine = np.diag([1.0, 1.0, 2.0, 1.0])  # 2 mm voxels along the third axis, which points superior
    values = np.full((2, 2, 60), regions["background"], dtype=np.int64)
    values[0, 0, 10:50] = regions["body"]  # the annotated range: heights 20 to 98 mm
    out = md.cspineseg_regions(values, affine, regions)
    column = out[1, 1]  # a background column beside the range
    height = 2.0 * np.arange(60)
    assert (column[height > 98] == regions["background above"]).all()
    assert (column[(height <= 98) & (height > 78)] == regions["background top"]).all()
    assert (column[(height < 30)] == regions["background bottom"]).all()
    assert (column[(height >= 30) & (height <= 78)] == regions["background"]).all()
    assert (out[0, 0, 10:50] == regions["body"]).all()  # labels are untouched
    empty = md.cspineseg_regions(np.full((2, 2, 4), regions["background"]), affine, regions)
    assert (empty == regions["background bottom"]).all()  # no mask, no rule: the most permissive background



def tss_column(levels: list[str], shape: tuple[int, int, int] = (4, 4, 80), height: int = 8, gap: int = 3):
    """A CSpineSeg expert exam's plain body and disc IDs stacked on the third axis (superior), the head first, and
    TotalSpineSeg's labels for the same structures, with the given levels."""

    ids = md.level_ids(md.label_ids())
    tss_value = {s.level: v for v, s in labelmaps.TOTALSPINESEG.labels.items() if s.level}
    tss_disc = {s.level: v for v, s in labelmaps.TOTALSPINESEG.labels.items() if s.kind == "disc" and s.level}
    values = np.zeros(shape, dtype=np.int64)
    tss = np.zeros(shape, dtype=np.int64)
    pieces = []
    for k, level in enumerate(levels):
        top = shape[2] - k * (height + gap)
        values[:, :, top - height:top] = ids["body"]
        tss[:, :, top - height:top] = tss_value[level]
        below = md.VERTEBRAE[md.VERTEBRAE.index(level) + 1]
        if k < len(levels) - 1:
            values[:, :, top - height - gap:top - height] = ids["disc"]
            tss[:, :, top - height - gap:top - height] = tss_disc[f"{level}-{below}"]
        pieces.append((top - height, top))
    return values, tss, ids, pieces


def test_tss_levels_name_a_consistent_exams_bodies_and_discs() -> None:
    values, tss, ids, pieces = tss_column(["C3", "C4", "C5", "C6"])
    out, reason = md.tss_levels(values, tss, np.eye(4), ids, min_voxels=10)
    assert reason is None
    bottom, top = pieces[1]
    assert (out[:, :, bottom:top] == ids["body C4"]).all()
    assert (out[:, :, bottom - 3:bottom] == ids["disc C4-C5"]).all()


def test_tss_levels_leave_an_inconsistent_exam_level_agnostic() -> None:
    values, tss, ids, pieces = tss_column(["C3", "C5", "C6"])  # TotalSpineSeg skips C4
    tss[values == ids["disc"]] = 0
    values[values == ids["disc"]] = 0  # bodies only, so the gap is the one rule broken
    out, reason = md.tss_levels(values, tss, np.eye(4), ids, min_voxels=10)
    assert reason == "body levels not contiguous" and (out == values).all()
    values, tss, ids, pieces = tss_column(["C3", "C4", "C5"])
    bottom, _ = pieces[0]
    tss[:, :, bottom:bottom + 4] = {s.level: v for v, s in labelmaps.TOTALSPINESEG.labels.items() if s.level}["C4"]
    # Half of C3's body is C4 to TotalSpineSeg, and so is the next body: C4 at two heights.
    assert md.tss_levels(values, tss, np.eye(4), ids, min_voxels=10)[1] == "one body level at two heights"
    values, tss, ids, _ = tss_column(["T7", "T8", "T9"])
    assert md.tss_levels(values, tss, np.eye(4), ids, min_voxels=10)[1] == "a body outside C2 to T8"
    values, tss, ids, pieces = tss_column(["T6", "T7", "T8"])
    tss[0:2, :, pieces[2][0]] = {s.level: v for v, s in labelmaps.TOTALSPINESEG.labels.items() if s.level}["T9"]
    # 8 of T8's 128 voxels in T9: spill, but below CSpineSeg's range, so the exam stays level-agnostic
    assert md.tss_levels(values, tss, np.eye(4), ids, min_voxels=5)[1] == "a body reaching below T8"
    values, tss, ids, _ = tss_column(["C3", "C4", "C5"])
    flipped = tss[:, :, ::-1].copy()  # TotalSpineSeg's levels upside down
    assert md.tss_levels(values, flipped, np.eye(4), ids, min_voxels=10)[1] in (
        "body levels out of head-to-foot order", "a disc not between its bodies", "a body mostly outside TotalSpineSeg's vertebras")


def test_tss_levels_cut_a_piece_that_joins_two_bodies_between_them() -> None:
    values, tss, ids, pieces = tss_column(["C3", "C4", "C5"])
    (c4_bottom, c4_top), (c3_bottom, _) = pieces[1], pieces[0]
    values[:, 0, c4_top:c3_bottom] = ids["body"]  # CSpineSeg's C3 and C4 touch along the disc's front edge
    out, reason = md.tss_levels(values, tss, np.eye(4), ids, min_voxels=10)
    assert reason is None
    assert (out[:, :, c3_bottom:c3_bottom + 8] == ids["body C3"]).all() and (out[:, :, c4_bottom:c4_top] == ids["body C4"]).all()
    bridge = out[:, 0, c4_top:c3_bottom]
    assert np.isin(bridge, [ids["body C3"], ids["body C4"]]).all()  # each voxel to the nearer body
    assert (out[:, 1:, c4_top:c3_bottom] == ids["disc C3-C4"]).all()


def test_tss_levels_let_a_little_spill_join_its_body_but_not_a_skipped_level() -> None:
    tss_value = {s.level: v for v, s in labelmaps.TOTALSPINESEG.labels.items() if s.level}
    values, tss, ids, pieces = tss_column(["C3", "C4", "C5"])
    bottom, top = pieces[2]
    tss[0:2, :, bottom] = tss_value["C6"]  # 8 of C5's 128 voxels: spill into the next vertebra
    out, reason = md.tss_levels(values, tss, np.eye(4), ids, min_voxels=10)
    assert reason is None and (out[:, :, bottom:top] == ids["body C5"]).all()
    tss[:, :, bottom:bottom + 4] = tss_value["C7"]  # half of C5's body two levels down
    assert md.tss_levels(values, tss, np.eye(4), ids, min_voxels=10)[1] == "a body across levels not contiguous"
    values, tss, ids, pieces = tss_column(["C3", "C4", "C5"])
    bottom, top = pieces[2]
    tss[:, :, bottom:bottom + 2] = tss_value["C6"]  # a quarter of C5 is C6 to TotalSpineSeg, with no disc between
    assert md.tss_levels(values, tss, np.eye(4), ids, min_voxels=10)[1] == "a body piece across levels with no disc between them"


def test_tss_levels_accept_one_body_in_two_halves_at_the_same_height() -> None:
    values, tss, ids, pieces = tss_column(["C3", "C4", "C5"])
    bottom, top = pieces[1]
    values[1:3, :, bottom:top] = 0  # C4's body in two halves, left and right, at one height
    tss[1:3, :, bottom:top] = 0
    out, reason = md.tss_levels(values, tss, np.eye(4), ids, min_voxels=10)
    assert reason is None and (out[0, :, bottom:top] == ids["body C4"]).all() and (out[3, :, bottom:top] == ids["body C4"]).all()


def test_label_sets_read_per_level_labels_in_their_group_and_agnostically_as_plain() -> None:
    ids = md.label_ids()
    levels, agnostic = md.label_sets(ids, md.PROTOCOLS, {}), md.label_sets(ids, md.PROTOCOLS, {}, agnostic=True)
    by_name = {e["name"]: e for e in levels["ids"]}
    plain = by_name["cspineseg-expert:body"]
    assert by_name["cspineseg-expert:body C5"]["fine"] == [md.BODY["C5"]]
    assert by_name["cspineseg-expert:body C5"]["group"] == plain["id"] and plain["group"] == plain["id"]
    agnostic_by_name = {e["name"]: e for e in agnostic["ids"]}
    assert agnostic_by_name["cspineseg-expert:body C5"]["fine"] == plain["fine"]
    assert agnostic_by_name["whole-spine:disc C2-C3"]["fine"] == by_name["whole-spine:disc C2-C3"]["fine"]
    assert by_name["whole-spine:C5"]["group"] == by_name["whole-spine:C5"]["id"]  # every other label is its own group


def test_marginal_dice_counts_a_per_level_label_in_its_plain_labels_dice() -> None:
    ids = md.label_ids()
    levels, agnostic = md.label_sets(ids, md.PROTOCOLS, {}), md.label_sets(ids, md.PROTOCOLS, {}, agnostic=True)
    id_of = {i.name: i.id for i in ids}
    target = np.array([id_of["cspineseg-expert:body C5"], id_of["cspineseg-expert:body C6"]])
    wrong_level = np.array([md.BODY["C5"], md.BODY["C5"]])  # the C6 body named C5
    assert md.marginal_dice(wrong_level, target, levels) == {"cspineseg-expert:body": pytest.approx(2 / 3)}
    assert md.marginal_dice(wrong_level, target, agnostic) == {"cspineseg-expert:body": 1.0}


def test_the_losss_dice_matches_marginal_dice_with_per_level_groups() -> None:
    torch = pytest.importorskip("torch")
    from spinebench.marginal import MarginalLoss

    ids = md.label_ids()
    sets = md.label_sets(ids, md.PROTOCOLS, {})
    id_of = {i.name: i.id for i in ids}
    target = np.array([id_of["cspineseg-expert:body C5"], id_of["cspineseg-expert:body C6"], id_of["cspineseg-expert:disc"],
                       id_of["cspineseg-expert:background"], id_of["cspineseg-expert:body"]])
    prediction = np.array([md.BODY["C5"], md.BODY["C5"], md.DISC["C5-C6"], md.BODY["C7"], md.BODY["C3"]])
    expected = md.marginal_dice(prediction, target, sets)
    one_hot = torch.zeros(1, len(md.FINE), 1, 1, len(target))
    one_hot[0, torch.tensor(prediction), 0, 0, torch.arange(len(target))] = 1.0
    loss = MarginalLoss(sets, smooth=0.0)
    dice = loss.dice(one_hot, torch.tensor(target).view(1, 1, 1, -1), None)
    assert float(dice) == pytest.approx(np.mean(list(expected.values())), abs=1e-6)  # one protocol, weight 1


def test_b_writes_totalspinesegs_levels_on_a_consistent_expert_exam_and_counts_the_rest(tmp_path: Path) -> None:
    """tss_levels end to end: TotalSpineSeg's output, named after the exam's image, on the exam's own grid."""

    values, tss, ids, _ = tss_column(["C3", "C4", "C5"], gap=4)  # discs of 64 voxels, over the writer's 50
    mask = np.where(values == ids["body"], 1, np.where(values == ids["disc"], 2, 0)).astype(np.int16)
    affine = np.diag([-1.0, -1.0, 1.0, 1.0])  # LPS-like, so B's writer must reorient TotalSpineSeg's output too
    cases = []
    for k, stem in enumerate(("exam-one", "exam-two")):
        image = save(np.random.default_rng(k).random(mask.shape).astype(np.float32), affine, tmp_path / "img" / f"{stem}.nii.gz")
        label = save(mask, affine, tmp_path / "msk" / f"{stem}_SEG.nii.gz")
        cases.append(md.Case("cspineseg", f"series-{k}", f"patient:{k}", image, label, "cspineseg-expert", "train", "",
                             stem, "expert"))
    save(tss.astype(np.int16), affine, tmp_path / "tss" / "exam-one.nii.gz")  # exam-two has no TotalSpineSeg output
    summary = md.write_b_dataset(cases, tmp_path / "raw", 201, folds=2, levels_dir=tmp_path / "tss")
    assert summary["TotalSpineSeg levels"] == {"levels": 1, "no TotalSpineSeg output": 1}
    folder = tmp_path / "raw" / summary["dataset"]
    mapping = {m["source_id"]: m["case_id"] for m in json.loads((folder / "case_id_mapping.json").read_text())}
    sets = json.loads((folder / "label_sets.json").read_text())
    names = {e["id"]: e["name"] for e in sets["ids"]}
    written = {names[int(v)] for v in np.unique(nib.load(str(folder / "labelsTr" / f"{mapping['series-0']}.nii.gz")).dataobj)}
    assert {"cspineseg-expert:body C3", "cspineseg-expert:body C5", "cspineseg-expert:disc C4-C5"} <= written
    plain = {names[int(v)] for v in np.unique(nib.load(str(folder / "labelsTr" / f"{mapping['series-1']}.nii.gz")).dataobj)}
    assert "cspineseg-expert:body" in plain and not any(n.startswith("cspineseg-expert:body ") for n in plain)
    agnostic = json.loads((folder / "label_sets_agnostic.json").read_text())
    assert agnostic["levels"] == "agnostic" and sets["levels"] == "as labelled"


def test_the_agnostic_arm_reads_its_own_label_sets() -> None:
    assert kaggle.B_TRAINERS["b-agnostic"] == "nnUNetTrainer_spinebenchB_agnostic"
    source = (ROOT / "spinebench" / "b_trainer.py").read_text(encoding="utf-8")
    assert 'sets_name = "label_sets_agnostic.json"' in source and "Path(self.preprocessed_dataset_folder_base) / self.sets_name" in source


def discs_column(discs: int, body_under_last: bool = True, tilt: float = 0.0, pitch: int = 20) -> np.ndarray:
    """A CSpineSeg-like mask at 1 mm, head at high k: C2's body, then `discs` discs, each with the body under it.
    tilt shifts each disc's height along the second axis, in mm per mm."""

    shape = (4, 21, pitch * discs + 40)
    labels = np.zeros(shape, dtype=np.int16)
    top = shape[2] - 25
    labels[:, :, top + 3:top + 15] = 1  # C2
    for n in range(discs):
        k = top - pitch * n
        for j in range(shape[1]):
            dk = round(tilt * (j - shape[1] // 2))
            labels[:, j, k - 2 + dk:k + 1 + dk] = 2
            if body_under_last or n < discs - 1:
                labels[:, j, k - 18 + dk:k - 4 + dk] = 1
    return labels


def test_discs_are_counted_head_first_with_a_split_disc_as_one() -> None:
    labels = discs_column(6)
    labels[1:3, :, :] = np.where(labels[1:3] == 2, 0, labels[1:3])  # every disc split in two, at one height
    height = np.broadcast_to(labelmaps.world_axis(labels.shape, np.eye(4), 2), labels.shape)
    discs = md.discs_head_first(labels == 2, height, min_voxels=10)
    assert len(discs) == 6 and all(a[1] > b[0] for a, b in itertools.pairwise(discs))  # head first, apart
    tilted = discs_column(6, tilt=0.6)  # neighbouring discs overlap a little in height, but stay two
    height = np.broadcast_to(labelmaps.world_axis(tilted.shape, np.eye(4), 2), tilted.shape)
    assert len(md.discs_head_first(tilted == 2, height)) == 6


def test_a_mask_is_beyond_cspinesegs_range_only_below_t8() -> None:
    assert md.CSPINESEG_LAST == "T8" and len(md.CSPINESEG_DISCS) == 14
    eye = np.eye(4)
    assert not md.beyond_cspineseg_range(discs_column(9), eye)  # C2 to T4
    assert not md.beyond_cspineseg_range(discs_column(13), eye)  # C2 to T8, the range's last body
    assert not md.beyond_cspineseg_range(discs_column(14, body_under_last=False), eye)  # to the T8-T9 disc
    assert md.beyond_cspineseg_range(discs_column(14), eye)  # T9's body under the range's last disc
    assert md.beyond_cspineseg_range(discs_column(15), eye)  # the T9-T10 disc
    assert md.beyond_cspineseg_range(discs_column(16, tilt=0.6), eye)


def test_b_sets_aside_an_exam_beyond_the_range_without_moving_any_fold(tmp_path: Path) -> None:
    """The exam that reaches T10 (a supervisor's review, 2026-11-17): set aside, after the folds are dealt."""

    def write(root: Path, long_exam: int | None) -> tuple[dict, list[dict], Path]:
        cases = []
        for k in range(6):
            mask = discs_column(16 if k == long_exam else 9)
            image = save(np.random.default_rng(k).random(mask.shape).astype(np.float32), np.eye(4),
                         root / "img" / f"exam-{k}.nii.gz")
            label = save(mask, np.eye(4), root / "msk" / f"exam-{k}_SEG.nii.gz")
            protocol = "cspineseg-expert" if k % 2 else "cspineseg-silver"
            cases.append(md.Case("cspineseg", f"series-{k}", f"patient:{k}", image, label, protocol, "train", "",
                                 f"exam-{k}", protocol.split("-")[1]))
        summary = md.write_b_dataset(cases, root / "raw", 201, folds=2)
        folder = root / "raw" / summary["dataset"]
        return summary, json.loads((folder / "case_id_mapping.json").read_text()), folder

    _, before, _ = write(tmp_path / "all", None)
    summary, after, folder = write(tmp_path / "aside", 3)
    assert summary["training"] == 5 and summary["not_written"] == 0
    assert summary["set aside"] == {"cspineseg-expert: a mask reaching below T8": 1}
    aside = next(m for m in after if m["source_id"] == "series-3")
    assert aside["split"] == "excluded" and aside["exclusion"] == "a mask reaching below T8"
    assert not (folder / "imagesTr" / f"{aside['case_id']}_0000.nii.gz").exists()
    assert not (folder / "labelsTr" / f"{aside['case_id']}.nii.gz").exists()
    keep = lambda rows: {m["source_id"]: (m["case_id"], m["fold"]) for m in rows if m["source_id"] != "series-3"}
    assert keep(after) == keep(before)  # every other exam keeps its case ID and its fold
    splits = json.loads((folder / "splits_final.json").read_text())
    assert all(aside["case_id"] not in fold["train"] + fold["val"] for fold in splits)
    assert sorted(splits[0]["val"] + splits[1]["val"]) == sorted(m["case_id"] for m in after if m["split"] == "train")
    sets = json.loads((folder / "label_sets.json").read_text())
    assert aside["case_id"] not in sets["case_datasets"]
    assert json.loads((folder / "dataset.json").read_text())["numTraining"] == 5
