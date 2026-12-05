"""The demo app (spinebench.app): uploads, the stub model end to end, the report, the model package and the page.

The real model's path, from training through the package to the app's predictor, is in
test_spinebench_multidataset.py's slow test (SPINEBENCH_NNUNET_TEST=1).
"""

from __future__ import annotations

import json
import stat
import sys
import types
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spinebench import kaggle  # noqa: E402
from spinebench.app import __main__ as cli  # noqa: E402
from spinebench.app import predictors, report, scans  # noqa: E402
from spinebench.app.package import KEPT, package_model  # noqa: E402
from spinebench.app.ui import process  # noqa: E402

SAGITTAL = np.diag([3.5, 0.6, 0.6, 1.0])  # RAS: few thick sagittal slices, as cervical MRI is acquired


def write_scan(path: Path, shape: tuple[int, ...] = (12, 64, 80), affine: np.ndarray = SAGITTAL) -> Path:
    volume = np.random.default_rng(0).normal(100, 20, shape).astype(np.float32)
    nib.save(nib.Nifti1Image(volume, affine), str(path))
    return path


def test_a_nifti_upload_becomes_one_3d_nifti(tmp_path: Path) -> None:
    scan = scans.to_nifti(write_scan(tmp_path / "upload.nii.gz"), tmp_path / "work")
    assert scan.path == tmp_path / "work" / "scan.nii.gz" and scan.path.is_file()
    assert scan.shape == (12, 64, 80) and scan.spacing_mm == pytest.approx((3.5, 0.6, 0.6))
    assert scan.orientation == "RAS" and scan.source == "NIfTI"
    assert "12 x 64 x 80 voxels, 3.50 x 0.60 x 0.60 mm" in scan.describe()
    plain = scans.to_nifti(write_scan(tmp_path / "upload.nii"), tmp_path / "plain")
    assert plain.path.name == "scan.nii.gz" and nib.load(str(plain.path)).shape == (12, 64, 80)


def test_a_4d_image_with_one_volume_is_squeezed(tmp_path: Path) -> None:
    scan = scans.to_nifti(write_scan(tmp_path / "four.nii.gz", (12, 64, 80, 1)), tmp_path / "work")
    assert scan.shape == (12, 64, 80) and nib.load(str(scan.path)).shape == (12, 64, 80)


@pytest.mark.parametrize("name, shape, says", [
    ("scan.png", None, "Files ending .png"),
    ("scan", None, "Files without an ending"),
    ("series.nii.gz", (12, 64, 80, 3), "One 3D volume per upload"),
    ("slice.nii.gz", (64, 80), "One 3D volume per upload"),
    ("thin.nii.gz", (2, 64, 80), "too thin"),
])
def test_unusable_uploads_say_why(tmp_path: Path, name: str, shape: tuple[int, ...] | None, says: str) -> None:
    upload = tmp_path / name
    if shape is None:
        upload.write_bytes(b"not an image")
    else:
        affine = np.eye(4) if len(shape) == 2 else SAGITTAL
        nib.save(nib.Nifti1Image(np.zeros(shape, dtype=np.float32), affine), str(upload))
    with pytest.raises(scans.ScanError, match=says):
        scans.to_nifti(upload, tmp_path / "work")


def test_a_corrupt_file_cannot_be_read(tmp_path: Path) -> None:
    (tmp_path / "broken.nii.gz").write_bytes(b"\x1f\x8b not really gzip")
    with pytest.raises(scans.ScanError, match="could not be read"):
        scans.to_nifti(tmp_path / "broken.nii.gz", tmp_path / "work")


def zipped(path: Path, members: dict[str, bytes], link: str | None = None) -> Path:
    with zipfile.ZipFile(path, "w") as bundle:
        for name, data in members.items():
            bundle.writestr(name, data)
        if link:
            info = zipfile.ZipInfo(link)
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            bundle.writestr(info, "/etc/passwd")
    return path


@pytest.mark.parametrize("members, link", [
    ({"../escape.txt": b"x"}, None),
    ({"inner/../../escape.txt": b"x"}, None),
    ({"/escape.txt": b"x"}, None),
    ({"C:/escape.txt": b"x"}, None),
    ({"ok.txt": b"x"}, "series/link.dcm"),
])
def test_a_zip_cannot_write_outside_its_folder(tmp_path: Path, members: dict[str, bytes], link: str | None) -> None:
    archive = zipped(tmp_path / "upload.zip", members, link)
    with pytest.raises(scans.ScanError, match="unsafe path|link"):
        scans.to_nifti(archive, tmp_path / "work")
    assert not (tmp_path / "escape.txt").exists() and not (tmp_path / "work" / "escape.txt").exists()


def test_a_zip_with_too_many_files_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scans, "MAX_ZIP_MEMBERS", 3)
    archive = zipped(tmp_path / "upload.zip", {f"{i}.dcm": b"x" for i in range(4)})
    with pytest.raises(scans.ScanError, match="4 files"):
        scans.to_nifti(archive, tmp_path / "work")


def test_a_zip_without_a_series_says_so(tmp_path: Path) -> None:
    with pytest.raises(scans.ScanError, match="no DICOM series"):
        scans.to_nifti(zipped(tmp_path / "upload.zip", {"notes.txt": b"hello"}), tmp_path / "work")
    (tmp_path / "fake.zip").write_bytes(b"PK not a zip")
    with pytest.raises(scans.ScanError, match="could not be opened"):
        scans.to_nifti(tmp_path / "fake.zip", tmp_path / "work2")


def write_dicom_series(folder: Path, volume: np.ndarray, spacing: tuple[float, float, float], series: str) -> None:
    """volume is (slices, rows, columns), written one file per slice, as a scanner would."""

    import SimpleITK as sitk

    folder.mkdir(parents=True, exist_ok=True)
    image = sitk.GetImageFromArray(volume.astype(np.int16))
    image.SetSpacing(spacing)
    writer = sitk.ImageFileWriter()
    writer.KeepOriginalImageUIDOn()
    shared = {"0008|0060": "MR", "0020|000d": "1.2.826.0.1.3680043.2.1125.1", "0020|000e": series,
              "0020|0037": "\\".join(map(str, (1, 0, 0, 0, 1, 0))), "0008|103e": "test series"}
    for index in range(image.GetDepth()):
        piece = image[:, :, index]
        for tag, value in shared.items():
            piece.SetMetaData(tag, value)
        piece.SetMetaData("0020|0032", "\\".join(map(str, image.TransformIndexToPhysicalPoint((0, 0, index)))))
        piece.SetMetaData("0020|0013", str(index + 1))
        writer.SetFileName(str(folder / f"slice{index:03d}.dcm"))
        writer.Execute(piece)


def test_a_zipped_dicom_series_is_read_and_the_longest_series_wins(tmp_path: Path) -> None:
    pytest.importorskip("SimpleITK")
    series = tmp_path / "dicom"
    write_dicom_series(series / "long", np.random.default_rng(1).integers(0, 500, (9, 40, 30)), (0.6, 0.6, 3.5),
                       "1.2.826.0.1.3680043.2.1125.2")
    write_dicom_series(series / "short", np.zeros((5, 20, 20)), (1.0, 1.0, 1.0), "1.2.826.0.1.3680043.2.1125.3")
    archive = tmp_path / "upload.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        for file in sorted(series.rglob("*.dcm")):
            bundle.write(file, file.relative_to(series).as_posix())
    scan = scans.to_nifti(archive, tmp_path / "work")
    assert scan.source == "DICOM series" and scan.shape == (30, 40, 9)
    assert scan.spacing_mm == pytest.approx((0.6, 0.6, 3.5))


def test_a_zipped_metaimage_is_read_with_its_raw_file(tmp_path: Path) -> None:
    sitk = pytest.importorskip("SimpleITK")
    image = sitk.GetImageFromArray(np.random.default_rng(2).normal(size=(8, 24, 16)).astype(np.float32))
    image.SetSpacing((0.6, 0.6, 3.5))
    sitk.WriteImage(image, str(tmp_path / "scan.mhd"))
    archive = tmp_path / "upload.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        for file in (tmp_path / "scan.mhd", tmp_path / "scan.raw"):
            bundle.write(file, file.name)
    scan = scans.to_nifti(archive, tmp_path / "work")
    assert scan.source == "MHD" and scan.shape == (16, 24, 8)


def test_the_stub_runs_end_to_end_on_a_scan_in_any_orientation(tmp_path: Path) -> None:
    flipped = SAGITTAL.copy()
    flipped[:3, :3] = SAGITTAL[:3, :3] @ np.array([[0, 0, -1], [0, -1, 0], [1, 0, 0]])  # axes S, P, L: not RAS
    upload = write_scan(tmp_path / "upload.nii.gz", (80, 64, 12), flipped)
    result = process(predictors.StubPredictor(), upload, tmp_path / "work")
    mask = nib.load(str(result["files"][0]))
    assert mask.shape == (80, 64, 12) and np.allclose(mask.affine, nib.load(str(upload)).affine)
    names = [row["structure"] for row in result["rows"]]
    assert names[:3] == ["C2 vertebral body", "C2 posterior elements", "C2–C3 disc"]
    assert report.levels_line(result["rows"]) == "Found vertebral bodies C2 to C7 (6); discs C2-C3 to C7-T1 (6)."
    assert [f.name for f in result["files"]] == ["mask.nii.gz", "summary.json", "overlay.png"]
    summary = json.loads(result["files"][1].read_text())
    assert summary["levels"].startswith("Found") and len(summary["structures"]) == 18 and "seconds" in summary
    case = result["case"]
    assert case.image.shape == (12, 64, 80)  # turned to RAS: sagittal slices first


def test_the_view_puts_superior_up_and_anterior_left(tmp_path: Path) -> None:
    volume = np.zeros((4, 40, 60), dtype=np.float32)  # RAS: x, y (posterior to anterior), z (inferior to superior)
    volume[:, 20:, 30:] = 1000.0  # the anterior and superior quarter
    scan = tmp_path / "scan.nii.gz"
    nib.save(nib.Nifti1Image(volume, np.diag([3.0, 1.0, 1.0, 1.0])), str(scan))
    mask = tmp_path / "mask.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros(volume.shape, dtype=np.int16), np.diag([3.0, 1.0, 1.0, 1.0])), str(mask))
    case = report.load_case(scan, mask, {})
    picture = np.asarray(report.render(case, 2, overlay=False, width=400).convert("L"), dtype=float)
    height, width = picture.shape
    assert (height, width) == (600, 400)  # 60 mm tall, 40 mm wide
    inner = picture[40:-40, 40:-40]  # away from the S, I, A and P markers
    top_left = inner[: inner.shape[0] // 4, : inner.shape[1] // 4].mean()
    bottom_right = inner[-inner.shape[0] // 4:, -inner.shape[1] // 4:].mean()
    assert top_left > 200 and bottom_right < 50


def test_the_summary_counts_each_structure_in_millilitres() -> None:
    mask = np.zeros((5, 10, 10), dtype=np.int16)
    mask[1:3, 2:7, 2:7] = 2  # 50 voxels of body_C2
    mask[4, 0, :5] = 3  # 5 voxels: under the minimum, left out
    mask[0, 0, 0] = 9  # a value the model does not name
    labels = {1: "C1", 2: "body_C2", 3: "disc_C2-C3"}
    case = report.Case(np.zeros(mask.shape, np.float32), mask, (2.0, 1.0, 1.0), labels, (0.0, 1.0))
    rows = report.summarize(case, min_voxels=1)
    assert [r["name"] for r in rows] == ["body_C2", "disc_C2-C3", "label 9"]
    assert rows[0]["volume_ml"] == pytest.approx(0.1) and rows[0]["sagittal_slices"] == "1-2"
    assert [r["name"] for r in report.summarize(case, min_voxels=10)] == ["body_C2"]
    assert report.levels_line(report.summarize(case, min_voxels=1)) == (
        "Found vertebral bodies C2 to C2 (1); discs C2-C3 to C2-C3 (1); 1 structure without a level.")
    assert report.levels_line([]) == "No spine structures found."
    assert report.pretty("C1") == "C1 (atlas)" and report.pretty("posterior_C7") == "C7 posterior elements"


def fake_training_output(root: Path, folds: tuple[int, ...] = (0, 1), trainer: str = kaggle.B_TRAINER,
                         dataset: str = "Dataset201_SpineB") -> Path:
    torch = pytest.importorskip("torch")
    model = root / dataset / f"{trainer}__{kaggle.PLANS}__{kaggle.CONFIGURATION}"
    model.mkdir(parents=True)
    (model / "plans.json").write_text(json.dumps({"plans_name": kaggle.PLANS}))
    (model / "dataset.json").write_text(json.dumps({"name": "SpineB", "file_ending": ".nii.gz",
                                                    "labels": {"background": 0, "C1": 1, "body_C2": 2}}))
    (model / "progress.png").write_bytes(b"png")
    for fold in folds:
        folder = model / f"fold_{fold}"
        (folder / "validation").mkdir(parents=True)
        (folder / "validation" / "case_0001.nii.gz").write_bytes(b"a patient's predicted mask")
        (folder / "debug.json").write_text("{}")
        (folder / "training_log_2026_11_21.txt").write_text("epoch 1")
        torch.save({"network_weights": {"conv.weight": torch.ones(2, 2)}, "optimizer_state": {"state": {}},
                    "grad_scaler_state": None, "logging": {"mean_fg_dice": [0.5]}, "_best_ema": 0.5,
                    "current_epoch": 250, "trainer_name": trainer, "inference_allowed_mirroring_axes": (0,),
                    "init_args": {"plans": {"big": "plans"}, "configuration": kaggle.CONFIGURATION, "fold": fold,
                                  "dataset_json": {"big": "json"}, "device": torch.device("cpu")}},
                   folder / "checkpoint_final.pth")
    return model


def test_the_package_keeps_only_what_prediction_needs(tmp_path: Path) -> None:
    import torch

    model = fake_training_output(tmp_path / "results")
    out = package_model(model, tmp_path / "package", card={"notes": "test"})
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()) == [
        "dataset.json", "fold_0/checkpoint_final.pth", "fold_1/checkpoint_final.pth", "model_card.json", "plans.json"]
    state = torch.load(out / "fold_1" / "checkpoint_final.pth", map_location="cpu", weights_only=True)
    assert set(state) == {*KEPT, "init_args"}
    assert state["init_args"] == {"configuration": kaggle.CONFIGURATION, "fold": 1}
    card = json.loads((out / "model_card.json").read_text())
    assert card["folds"] == [0, 1] and card["classes"] == 2 and card["epochs"] == {"0": 250, "1": 250}
    assert card["trainer"] == kaggle.B_TRAINER and card["notes"] == "test" and "not for clinical use" in card[
        "intended_use"]
    assert card["voxel_order"] == "RAS"  # B's writer stores every training image in RAS voxel order
    indomain = fake_training_output(tmp_path / "indomain", (0,), kaggle.TRAINER, "Dataset112_CSpineSeg")
    assert json.loads((package_model(indomain, tmp_path / "p2") / "model_card.json").read_text())[
        "voxel_order"] == "stored"
    assert json.loads((package_model(indomain, tmp_path / "p3", card={"voxel_order": "pil"}) / "model_card.json")
                      .read_text())["voxel_order"] == "PIL"
    with pytest.raises(ValueError, match="one end of each axis"):
        package_model(indomain, tmp_path / "p4", card={"voxel_order": "RRS"})
    assert package_model(model, tmp_path / "one", folds=(1,)).joinpath("fold_1").is_dir()
    with pytest.raises(ValueError, match="not for \\[3\\]"):
        package_model(model, tmp_path / "none", folds=(3,))
    with pytest.raises(ValueError, match="lacks plans.json"):
        package_model(tmp_path, tmp_path / "bad")


def test_the_kaggle_stage_zips_only_the_package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    results = tmp_path / "nnUNet_results"
    fake_training_output(results)
    monkeypatch.setattr(kaggle, "pip", lambda *requirements: None)
    monkeypatch.setattr(kaggle, "merged_results", lambda: results)
    monkeypatch.setattr(kaggle, "SCRATCH", tmp_path / "scratch")
    monkeypatch.setattr(kaggle, "WORKING", tmp_path / "working")
    (tmp_path / "working").mkdir()
    kaggle.run("demo-model", folds=(0,), name="B, fold 0", check=False)
    with zipfile.ZipFile(tmp_path / "working" / "spinebench_demo_model.zip") as bundle:
        files = sorted(name for name in bundle.namelist() if not name.endswith("/"))
        card = json.loads(bundle.read("spinebench_demo_model/model_card.json"))
    assert files == [f"spinebench_demo_model/{name}" for name in (
        "dataset.json", "fold_0/checkpoint_final.pth", "model_card.json", "plans.json")]
    assert card["name"] == "B, fold 0" and card["source"].startswith("Dataset201_SpineB/")
    assert card["voxel_order"] == "RAS"
    with pytest.raises(SystemExit, match="Unknown trainer"):
        kaggle.run("demo-model", trainer="nope")
    fake_training_output(results, (0,), kaggle.TRAINER, "Dataset112_CSpineSeg")
    monkeypatch.setattr(kaggle, "INPUT", tmp_path / "input")
    tests = tmp_path / "input" / "prepare-112" / "nnUNet_raw" / "Dataset112_CSpineSeg" / "imagesTs"
    tests.mkdir(parents=True)
    pil = np.array([[0, 0, -3.5, 0], [-0.6, 0, 0, 0], [0, -0.6, 0, 0], [0, 0, 0, 1]])  # axes P, I, L
    for case in ("case_0001_0000.nii.gz", "case_0002_0000.nii"):
        write_scan(tests / case, (64, 80, 12), pil)
    kaggle.run("demo-model", dataset_id=112, trainer="spinebench", check=False)
    with zipfile.ZipFile(tmp_path / "working" / "spinebench_demo_model.zip") as bundle:
        assert json.loads(bundle.read("spinebench_demo_model/model_card.json"))["voxel_order"] == "PIL"
    monkeypatch.setattr(kaggle, "merged_results", lambda: None)
    with pytest.raises(SystemExit, match="Attach the training output"):
        kaggle.run("demo-model")


def test_the_trainer_lookup_finds_bs_trainers_without_the_shim_and_restores_nnunets() -> None:
    pytest.importorskip("nnunetv2")

    def nnunets_own(name: str):
        raise RuntimeError(f"no trainer {name}")

    module = types.SimpleNamespace(recursive_find_trainer_class_by_name=nnunets_own)
    with predictors.trainer_lookup(module):
        found = module.recursive_find_trainer_class_by_name(kaggle.B_TRAINERS["b-agnostic"])
        assert found.__name__ == kaggle.B_TRAINERS["b-agnostic"] and found.__module__ == "spinebench.b_trainer"
        with pytest.raises(RuntimeError, match="no trainer nnUNetTrainerX"):
            module.recursive_find_trainer_class_by_name("nnUNetTrainerX")
        assert module.recursive_find_trainer_class_by_name(kaggle.TRAINER).__name__ == "nnUNetTrainer"
    assert module.recursive_find_trainer_class_by_name is nnunets_own


UNUSUAL = np.array([[0, 0, -3.5, 10], [0, -0.6, 0, 20], [0.6, 0, 0, -30], [0, 0, 0, 1]])  # axes S, P, L


def test_scans_reach_the_model_as_bs_writer_stores_its_training_images(tmp_path: Path) -> None:
    from spinebench import multidataset as md

    upload = write_scan(tmp_path / "upload.nii.gz", (80, 64, 12), UNUSUAL)
    written = nib.load(str(predictors.reorient(upload, "RAS", tmp_path / "ras.nii.gz")))
    expected, _, affine = md.to_ras(nib.load(str(upload)))
    assert np.array_equal(np.asarray(written.dataobj), expected) and np.allclose(written.affine, affine)
    assert nib.aff2axcodes(written.affine) == ("R", "A", "S")
    assert int(written.header["qform_code"]) == int(written.header["sform_code"]) == 1


@pytest.mark.parametrize("order", ["RAS", "LPS", "PIL", None])
def test_the_mask_comes_back_on_the_scans_own_grid(tmp_path: Path, order: str | None) -> None:
    upload = write_scan(tmp_path / "upload.nii.gz", (80, 64, 12), UNUSUAL)
    seen = []

    def model(model_input: Path, stem: Path) -> None:  # marks the bright voxels, wherever the model reads them
        image = nib.load(str(model_input))
        seen.append("".join(nib.aff2axcodes(image.affine)))
        nib.save(nib.Nifti1Image((np.asarray(image.dataobj) > 130).astype(np.uint8), image.affine),
                 f"{stem}.nii.gz")

    mask = predictors.predict_in_voxel_order(model, upload, tmp_path / "work", order)
    assert seen == [order or "SPL"] and mask == tmp_path / "work" / "mask.nii.gz"
    restored = nib.load(str(mask))
    assert restored.shape == (80, 64, 12) and np.allclose(restored.affine, UNUSUAL)
    assert np.array_equal(np.asarray(restored.dataobj), np.asarray(nib.load(str(upload)).dataobj) > 130)
    assert sorted(p.name for p in (tmp_path / "work").iterdir()) == ["mask.nii.gz"]


def test_a_voxel_order_names_one_end_of_each_axis() -> None:
    assert predictors.check_voxel_order("ras") == "RAS" and predictors.check_voxel_order("stored") is None
    for bad in ("RRS", "RA", "RAX", "RASL"):
        with pytest.raises(ValueError, match="one end of each axis"):
            predictors.check_voxel_order(bad)


def test_a_model_folder_must_hold_its_files(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="lacks dataset.json, plans.json"):
        predictors.NnUNetPredictor(tmp_path)
    (tmp_path / "dataset.json").write_text("{}")
    (tmp_path / "plans.json").write_text("{}")
    with pytest.raises(ValueError, match="no checkpoint_final.pth for fold"):
        predictors.NnUNetPredictor(tmp_path)
    assert predictors.model_labels({"labels": {"background": 0, "a": 1, "b": 2, "region": [1, 2]}}) == {1: "a", 2: "b"}
    assert isinstance(predictors.load_predictor("stub"), predictors.StubPredictor)


def test_a_model_unzipped_one_folder_deeper_is_found(tmp_path: Path) -> None:
    """Windows' Extract All unzips spinebench_demo_model.zip into spinebench_demo_model\\spinebench_demo_model."""

    outer = tmp_path / "spinebench_demo_model"
    inner = outer / "spinebench_demo_model"
    for name in ("dataset.json", "plans.json"):
        (inner / name).parent.mkdir(parents=True, exist_ok=True)
        (inner / name).write_text("{}")
    assert predictors.model_folder(outer) == inner
    assert predictors.model_folder(inner) == inner
    with pytest.raises(ValueError, match=r"spinebench_demo_model[/\\]spinebench_demo_model has no checkpoint_final"):
        predictors.NnUNetPredictor(outer)  # it looked inside: the files are found, only the weights are missing
    (outer / "other").mkdir()
    (outer / "other" / "dataset.json").write_text("{}")
    (outer / "other" / "plans.json").write_text("{}")
    assert predictors.model_folder(outer) == outer  # two candidates: no guessing
    assert predictors.model_folder(tmp_path / "missing") == tmp_path / "missing"


def test_the_command_line_segments_one_scan(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    upload = write_scan(tmp_path / "upload.nii.gz", (20, 128, 128))
    assert cli.main(["predict", "--stub", str(upload), "--out", str(tmp_path / "out")]) == 0
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["mask.nii.gz", "overlay.png", "summary.json"]
    assert "Found vertebral bodies C2 to C7" in capsys.readouterr().out
    (tmp_path / "notes.txt").write_text("hello")
    assert cli.main(["predict", "--stub", str(tmp_path / "notes.txt"), "--out", str(tmp_path / "out2")]) == 2
    assert "cannot be used" in capsys.readouterr().err


def test_the_page_answers_an_upload_and_a_bad_file(tmp_path: Path) -> None:
    pytest.importorskip("gradio")
    from spinebench.app.ui import build_app

    app = build_app(predictors.StubPredictor(), tmp_path / "work")
    handlers = {f.fn.__name__: f.fn for f in app.fns.values()}
    first, last = list(handlers["on_upload"](str(write_scan(tmp_path / "s.nii.gz"))))
    assert first[1] == "Segmenting..." and all(part == {"__type__": "update"} for part in first[2:])
    case, status, levels, found, table, measured, view, slider, files = last
    assert status.startswith("Segmented in") and "C2 to C7" in levels and len(table) == 18 and len(files) == 3
    assert "No issue flagged" in found and [row[0] for row in measured] == ["C2", "C3", "C4", "C5", "C6", "C7"]
    assert view.size[0] == 640 and slider["interactive"] is True
    assert handlers["on_view"](case, 0, False).size == view.size
    (tmp_path / "notes.txt").write_text("hello")
    failed = list(handlers["on_upload"](str(tmp_path / "notes.txt")))[-1]
    assert failed[0] is None and failed[1].startswith("**This file cannot be used:**") and failed[4] == []
    assert [answer[1] for answer in handlers["on_upload"](None)] == ["Upload a scan to start."]
