from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from spinebench import kaggle  # noqa: E402
from spinebench import multidataset as md  # noqa: E402
from spinebench import slices2d  # noqa: E402

nib = pytest.importorskip("nibabel")
pytest.importorskip("scipy")
from test_spinebench_multidataset import all_cases  # noqa: E402


def test_slices_keep_the_slice_axis_and_go_back_onto_the_grid() -> None:
    labels = np.zeros((4, 40, 60), dtype=np.int16)
    labels[:, 10:30, 20:44] = 7  # blocks of 2 x 2 voxels at 0.5 mm: exactly one pixel each at 1 mm
    labels[1, 12:14, 30:32] = 9
    image = np.random.default_rng(0).normal(100, 10, labels.shape).astype(np.float32)
    affine = np.diag([3.0, 0.5, 0.5, 1.0])
    cut = slices2d.to_slices(image, affine, labels)
    assert cut["image"].shape == cut["labels"].shape == (4, 20, 30)
    assert cut["image"].dtype == cut["labels"].dtype == np.uint8
    assert cut["geometry"]["pixel_mm"] == [1.0, 1.0] and cut["geometry"]["slice_mm"] == 3.0
    back = slices2d.from_slices(cut["labels"], cut["geometry"])
    assert back.shape == labels.shape and np.array_equal(back, labels)
    # a grid that does not divide evenly still goes back onto itself, nearly everywhere
    odd = np.zeros((2, 37, 23), dtype=np.int16)
    odd[:, 5:30, 4:19] = 3
    cut = slices2d.to_slices(odd.astype(np.float32), np.diag([2.0, 0.7, 0.9, 1.0]), odd)
    assert (cut["geometry"]["height"], cut["geometry"]["width"]) == (26, 21)
    assert (slices2d.from_slices(cut["labels"], cut["geometry"]) == odd).mean() > 0.95
    with pytest.raises(ValueError):
        slices2d.from_slices(cut["labels"][:, :-1], cut["geometry"])


def test_window_ignores_the_black_border_and_scales_to_8_bits() -> None:
    image = np.zeros((2, 30, 30), dtype=np.float32)
    image[:, 5:25, 5:25] = np.random.default_rng(1).uniform(100, 200, (2, 20, 20))
    low, high = slices2d.window(image)
    assert 100 <= low < 102 and 198 < high <= 200
    scaled = slices2d.to_uint8(image, low, high)
    assert scaled.min() == 0 and scaled.max() == 255 and scaled[0, 0, 0] == 0


def test_a_prediction_written_from_slices_scores_on_the_exam_grid(tmp_path: Path) -> None:
    from spinebench.evaluate import load_labels, on_grid

    # stored left-posterior-superior, like the CSpineSeg exams in the tests: to_ras flips two axes
    affine = np.array([[-3.99, 0, 0, 10], [0, -0.5, 0, 20], [0, 0, 0.5, -30], [0, 0, 0, 1]])
    reference = np.zeros((5, 32, 40), dtype=np.int16)
    reference[1:4, 4:20, 6:30] = 2
    image_path = tmp_path / "exam.nii.gz"
    nib.save(nib.Nifti1Image(np.random.default_rng(2).normal(100, 5, reference.shape).astype(np.float32), affine),
             str(image_path))
    cut = slices2d.slices_of(image_path, spacing_mm=0.5)  # no resampling, so the round trip must be exact
    ras_reference = md.to_ras(nib.Nifti1Image(reference, affine))[0]
    predicted = slices2d.to_slices(ras_reference.astype(np.float32), np.asarray(cut["geometry"]["affine"]),
                                   ras_reference, spacing_mm=0.5)["labels"]
    out = slices2d.write_volume(predicted, cut["geometry"], tmp_path / "predictions" / "exam.nii.gz")
    labels, written_affine = load_labels(out)
    moved, resampled = on_grid(labels, written_affine, reference.shape, affine)
    assert resampled and np.array_equal(moved, reference)


def test_the_2d_dataset_takes_bs_case_ids_folds_and_label_ids(tmp_path: Path) -> None:
    cases, _ = all_cases(tmp_path, heldout=0.0)
    summary = md.write_b_dataset(cases, tmp_path / "raw", 201, folds=2)
    folder = tmp_path / "raw" / summary["dataset"]
    mapping = json.loads((folder / "case_id_mapping.json").read_text())
    entries = [m for m in mapping if m["split"] == "train"]
    # one case B wrote but the attached datasets no longer hold
    entries.append({**entries[0], "case_id": "B_9999", "source_id": "missing"})
    out = tmp_path / "spinebench_2d"
    result = slices2d.export_cases(entries, cases, out, folder / "label_sets.json", folder / "splits_final.json")
    assert result["cases"] == len(entries) - 1 and result["problems"] == ["B_9999: not in the attached datasets"]
    assert set(result["per_dataset"]) == {"cspineseg", "spider", "spine-generic", "whole-spine"}
    rows = list(csv.DictReader(open(out / "index.csv", encoding="utf-8")))
    assert [r["case_id"] for r in rows] == sorted(m["case_id"] for m in entries[:-1])
    folds = {m["case_id"]: str(m["fold"]) for m in mapping}
    assert all(r["fold"] == folds[r["case_id"]] for r in rows)
    geometry = json.loads((out / "geometry.json").read_text())
    for row in rows:
        image, labels = slices2d.read_case(out / "cases" / f"{row['case_id']}.npz")
        assert image.shape == labels.shape == (int(row["slices"]), int(row["height"]), int(row["width"]))
        written = np.asarray(nib.load(str(folder / "labelsTr" / f"{row['case_id']}.nii.gz")).dataobj)
        assert set(np.unique(labels)) <= set(np.unique(written))  # B's own label IDs, nothing new
        assert geometry[row["case_id"]]["shape"] == list(written.shape)  # B's RAS grid, which from_slices restores
    for file in ("label_sets.json", "splits_final.json", "README.md"):
        assert (out / file).is_file()
    assert (out / "splits_final.json").read_text() == (folder / "splits_final.json").read_text()
    assert not (out / "case_id_mapping.json").exists()  # it names subjects; it stays with B1's output
    assert "export-2d" in kaggle.STAGES
