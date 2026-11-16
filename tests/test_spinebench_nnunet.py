from __future__ import annotations

import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spinebench import nnunet  # noqa: E402


def row(series: str, patient: str, role: str, provenance: str = "expert", gold: str = "", mix: str = "") -> dict:
    stem = f"593973-{series}_Study-MR-1_Series-1"
    return {"series_submitter_id": series, "patient_id": patient, "image_file": f"{stem}.nii.gz",
            "mask_file": f"{stem}_SEG.nii.gz", "provenance": provenance, "role": role,
            "fc_gold_split": gold, "fc_mix_split": mix, "practice": ""}


MANIFEST = [
    row("000001", "P1", "test", gold="test", mix="test"),
    row("000002", "P1", "test_patient", "model-generated"),
    row("000003", "P2", "development", gold="train", mix="train"),
    row("000004", "P2", "silver", "model-generated", mix="train"),
    row("000005", "P3", "development", gold="val", mix="val"),
    row("000006", "P4", "development"),
    row("000007", "P5", "silver", "model-generated"),
]


def test_subsets_take_the_right_exams() -> None:
    ids = lambda rows: [r["series_submitter_id"] for r in rows]  # noqa: E731
    train, test = nnunet.select(MANIFEST, "gold")
    assert ids(train) == ["000003", "000005"] and ids(test) == ["000001"]
    assert ids(nnunet.select(MANIFEST, "mix")[0]) == ["000003", "000004", "000005"]
    assert ids(nnunet.select(MANIFEST, "development")[0]) == ["000003", "000005", "000006"]
    assert ids(nnunet.select(MANIFEST, "development+silver")[0]) == ["000003", "000004", "000005", "000006", "000007"]
    leaky = [*MANIFEST, row("000008", "P1", "test_patient", gold="train")]
    with pytest.raises(SystemExit, match="test-patient"):
        nnunet.select(leaky, "gold")


def test_folds_never_split_a_patient() -> None:
    rows = [{"case_id": f"C{i}", "patient_id": f"P{i // 3}"} for i in range(30)]
    folds = nnunet.patient_folds(rows)
    assert len(folds) == 5
    assert sorted(c for f in folds for c in f["val"]) == sorted(r["case_id"] for r in rows)
    for fold in folds:
        patients_in_val = {r["patient_id"] for r in rows if r["case_id"] in fold["val"]}
        assert not patients_in_val & {r["patient_id"] for r in rows if r["case_id"] in fold["train"]}


def save(array: np.ndarray, path: Path, affine: np.ndarray | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(array, np.diag([0.5, 0.5, 3.0, 1.0]) if affine is None else affine), str(path))


def kaggle_copy(root: Path, rows: list[dict]) -> None:
    for i, r in enumerate(rows):
        stem = r["image_file"].split(".nii")[0]
        save(np.full((6, 6, 4), i, np.float32), root / "DukeCSpineSeg_annotation" / f"{stem}.nii")
        mask = np.zeros((6, 6, 4), np.uint8)
        mask[1:3, 1:3, 1] = 1
        mask[3:5, 1:3, 1] = 2
        # Kaggle puts some masks in a folder named after the original file, holding a file with another name.
        target = (root / "DukeCSpineSeg_segmentation" / f"{stem}_SEG.nii" / "older_SEG.nii" if i % 2
                  else root / "DukeCSpineSeg_segmentation" / f"{stem}_SEG.nii")
        save(mask, target)


def test_write_dataset_lays_out_nnunet_raw(tmp_path: Path) -> None:
    kaggle_copy(tmp_path / "kaggle", MANIFEST)
    summary = nnunet.write_dataset(MANIFEST, tmp_path / "kaggle", tmp_path / "raw", "development+silver", 101)
    folder = tmp_path / "raw" / "Dataset101_CSpineSegDevSilver"
    assert summary == {"dataset": folder.name, "training": 5, "test": 1, "expert_training": 3}
    dataset = json.loads((folder / "dataset.json").read_text())
    assert dataset["numTraining"] == 5 and dataset["labels"]["intervertebral_disc"] == 2
    mapping = json.loads((folder / "case_id_mapping.json").read_text())
    test_case = next(m["case_id"] for m in mapping if m["split"] == "test")
    image = nib.load(str(folder / "imagesTs" / f"{test_case}_0000.nii.gz"))
    assert image.shape == (6, 6, 4) and float(np.asarray(image.dataobj)[0, 0, 0]) == 0.0
    assert set(np.unique(np.asarray(nib.load(str(folder / "labelsTs" / f"{test_case}.nii.gz")).dataobj))) == {0, 1, 2}
    assert len(list((folder / "imagesTr").glob("*_0000.nii.gz"))) == 5
    folds = json.loads((folder / "splits_final.json").read_text())
    assert sorted(c for f in folds for c in f["val"]) == sorted(m["case_id"] for m in mapping if m["split"] == "train")


def test_write_dataset_refuses_mismatched_geometry(tmp_path: Path) -> None:
    rows = [MANIFEST[0], MANIFEST[2]]
    kaggle_copy(tmp_path / "kaggle", rows)
    stem = rows[1]["image_file"].split(".nii")[0]
    save(np.zeros((6, 6, 5), np.float32), tmp_path / "kaggle" / "DukeCSpineSeg_annotation" / f"{stem}.nii")
    with pytest.raises(SystemExit, match="shape"):
        nnunet.write_dataset(rows, tmp_path / "kaggle", tmp_path / "raw", "gold", 102)


def test_headers_that_differ_by_rounding_describe_one_grid() -> None:
    affine, shape = np.diag([0.43, 0.43, 3.3, 1.0]), (512, 512, 15)
    rounded = affine.copy()
    rounded[:3, 3] += 0.003  # CSpineSeg's largest origin difference
    rounded[0, 0] += 6e-5  # and its largest per-voxel one, which adds up across 512 voxels
    assert nnunet.corner_shift_mm(affine, rounded, shape) == pytest.approx(np.hypot(0.003 + 511 * 6e-5, 0.003 * 2 ** 0.5))
    assert nnunet.same_grid(affine, rounded, shape)
    drift = affine.copy()
    drift[0, 0] += 3e-4  # under 0.001 mm per voxel, yet 0.15 mm, over a third of a voxel, at the far edge
    assert not nnunet.same_grid(affine, drift, shape)
    assert not nnunet.same_grid(affine, affine @ np.diag([-1.0, 1.0, 1.0, 1.0]), shape)  # a flipped axis


def test_masks_on_their_images_grid_get_its_header(tmp_path: Path) -> None:
    rows = [MANIFEST[0], MANIFEST[2]]
    kaggle_copy(tmp_path / "kaggle", rows)
    mask_path = tmp_path / "kaggle" / "DukeCSpineSeg_segmentation" / f"{rows[0]['image_file'].split('.nii')[0]}_SEG.nii"
    labels = np.asarray(nib.load(str(mask_path)).dataobj)
    rounded = np.diag([0.5, 0.5, 3.0, 1.0])
    rounded[:3, 3] = 0.003
    save(labels, mask_path, rounded)
    nnunet.write_dataset(rows, tmp_path / "kaggle", tmp_path / "raw", "gold", 102)
    folder = tmp_path / "raw" / "Dataset102_CSpineSegGold"
    case = next(m["case_id"] for m in json.loads((folder / "case_id_mapping.json").read_text()) if m["split"] == "test")
    image, label = nib.load(str(folder / "imagesTs" / f"{case}_0000.nii.gz")), nib.load(str(folder / "labelsTs" / f"{case}.nii.gz"))
    assert np.array_equal(label.affine, image.affine) and np.array_equal(np.asarray(label.dataobj), labels)
    for field in ("qform_code", "sform_code", "quatern_b", "qoffset_z", "srow_z", "pixdim"):
        assert np.array_equal(label.header[field], image.header[field])
    slice_off = np.diag([0.5, 0.5, 3.0, 1.0])
    slice_off[2, 3] = 3.0
    save(labels, mask_path, slice_off)
    with pytest.raises(SystemExit, match="not rounding"):
        nnunet.write_dataset(rows, tmp_path / "kaggle", tmp_path / "raw2", "gold", 102)


def test_write_dataset_takes_given_folds_and_only_their_exams(tmp_path: Path) -> None:
    """An in-domain model on B's split: B's folds per series, and only the exams B has."""

    kaggle_copy(tmp_path / "kaggle", MANIFEST)
    folds = {"000003": 0, "000004": 0, "000005": 1, "000006": 1}  # 000007 is not in B's data
    summary = nnunet.write_dataset(MANIFEST, tmp_path / "kaggle", tmp_path / "raw", "development+silver", 112,
                                   name="CSpineSegDevSilverBFolds", folds=folds)
    assert summary["training"] == 4 and summary["training exams without a given fold, left out"] == 1
    folder = tmp_path / "raw" / "Dataset112_CSpineSegDevSilverBFolds"
    mapping = {m["case_id"]: m["series_submitter_id"] for m in json.loads((folder / "case_id_mapping.json").read_text())
               if m["split"] == "train"}
    splits = json.loads((folder / "splits_final.json").read_text())
    assert len(splits) == 2
    assert sorted(mapping[c] for c in splits[0]["val"]) == ["000003", "000004"]  # one patient's exams stay together
    assert sorted(mapping[c] for c in splits[0]["train"]) == ["000005", "000006"]
