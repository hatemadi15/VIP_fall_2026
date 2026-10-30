from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "demo" / "cspineseg_demo.py"
sys.path.insert(0, str(ROOT / "demo"))
import cspineseg_demo  # noqa: E402


def test_real_data_demo_pairs_files_and_writes_outputs(tmp_path: Path) -> None:
    data_root = tmp_path / "dataset"
    images = data_root / "DukeCSpineSeg_annotation"
    masks = data_root / "DukeCSpineSeg_segmentation"
    structured = data_root / "DukeCSpineSeg_structured"
    images.mkdir(parents=True)
    masks.mkdir()
    structured.mkdir()

    key = "593973-000003_Study-MR-3_Series-2"
    image = np.linspace(0, 1, 8 * 10 * 4, dtype=np.float32).reshape(8, 10, 4)
    mask = np.zeros((8, 10, 4), dtype=np.uint8)
    mask[2:6, 2:8, 2] = 1
    mask[3:5, 5:7, 2] = 2
    affine = np.diag([0.5, 0.5, 4.0, 1.0])
    nib.save(nib.Nifti1Image(image, affine), images / f"{key}.nii.gz")
    nib.save(nib.Nifti1Image(mask, affine), masks / f"{key}_SEG.nii.gz")

    pd.DataFrame(
        [
            {
                "submitter_id": "593973-000003",
                "age_at_index": 55,
                "sex": "Female",
                "race": "White",
            }
        ]
    ).to_csv(structured / "case_RSNA_20250321.tsv", sep="\t", index=False)

    output_dir = tmp_path / "outputs"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--data-root",
            str(data_root),
            "--case-id",
            "593973-000003",
            "--output-dir",
            str(output_dir),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert (output_dir / "cspineseg_demo.png").stat().st_size > 0
    record = json.loads((output_dir / "cspineseg_record.json").read_text())
    assert record["pair_key"] == key
    assert record["affines_match"] is True
    assert record["label_counts"]["1"] > 0
    assert record["label_counts"]["2"] > 0
    assert record["metadata_matches"][0]["match_count"] == 1
    assert record["mask_provenance"] == "unknown"


def write_pair(root: Path, key: str) -> None:
    (root / "DukeCSpineSeg_annotation").mkdir(parents=True, exist_ok=True)
    (root / "DukeCSpineSeg_segmentation").mkdir(parents=True, exist_ok=True)
    mask = np.zeros((8, 10, 4), dtype=np.uint8)
    mask[2:6, 2:8, 2] = 1
    affine = np.diag([0.5, 0.5, 4.0, 1.0])
    nib.save(nib.Nifti1Image(np.ones((8, 10, 4), dtype=np.float32), affine),
             root / "DukeCSpineSeg_annotation" / f"{key}.nii")
    nib.save(nib.Nifti1Image(mask, affine), root / "DukeCSpineSeg_segmentation" / f"{key}_SEG.nii")


def run_demo(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(SCRIPT), *args], check=False, capture_output=True, text=True)


def test_real_data_demo_reads_provenance_from_the_kaggle_table(tmp_path: Path) -> None:
    # The Kaggle copy stores uncompressed .nii files; the table names MIDRC's .nii.gz files.
    expert, model = "593973-000001_Study-MR-1_Series-22", "593973-000002_Study-MR-2_Series-3"
    for key in (expert, model):
        write_pair(tmp_path, key)
    (tmp_path / cspineseg_demo.PROVENANCE_TABLE).write_text(
        "mask_file,image_file,patient_id,mask_source\n"
        f"{expert}_SEG.nii.gz,{expert}.nii.gz,593973-000001,expert\n"
        f"{model}_SEG.nii.gz,{model}.nii.gz,593973-000002,model\n"
    )
    for key, provenance in ((expert, "expert"), (model, "model-generated")):
        result = run_demo("--data-root", str(tmp_path), "--case-id", key, "--output-dir", str(tmp_path / key))
        assert result.returncode == 0, result.stderr
        record = json.loads((tmp_path / key / "cspineseg_record.json").read_text())
        assert record["mask_provenance"] == provenance
        assert record["provenance_source"].endswith(cspineseg_demo.PROVENANCE_TABLE)
        assert record["provenance_warning"] is None
        assert "unknown" not in result.stdout


def test_real_data_demo_prefers_an_explicit_expert_list(tmp_path: Path) -> None:
    key = "593973-000001_Study-MR-1_Series-22"
    write_pair(tmp_path / "data", key)
    (tmp_path / "data" / cspineseg_demo.PROVENANCE_TABLE).write_text(
        f"mask_file,image_file,patient_id,mask_source\n{key}_SEG.nii.gz,{key}.nii.gz,593973-000001,model\n"
    )
    experts = tmp_path / "experts.txt"
    experts.write_text(f"{key}_SEG.nii.gz\n")
    result = run_demo("--data-root", str(tmp_path / "data"), "--expert-list", str(experts),
                      "--output-dir", str(tmp_path / "out"))
    assert result.returncode == 0, result.stderr
    record = json.loads((tmp_path / "out" / "cspineseg_record.json").read_text())
    assert (record["mask_provenance"], record["provenance_source"]) == ("expert", str(experts))


def test_preview_mode_rejects_real_data_filters() -> None:
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--published-example", "--case-id", "x"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "apply only" in result.stderr


def test_bundle_archives_are_not_taken_for_dicom_series(tmp_path: Path) -> None:
    # fetch cspineseg keeps the bundle zips next to what it unzipped; they hold NIfTI, not DICOM.
    with zipfile.ZipFile(tmp_path / "DukeCSpineSeg_annotation.zip", "w") as archive:
        archive.writestr("DukeCSpineSeg_annotation/593973-000003_Study-MR-3_Series-2.nii.gz", b"not DICOM")
    assert cspineseg_demo.find_dicom_zip(tmp_path, "593973-000003") is None
    series = tmp_path / "DukeCSpineSeg_imaging_files/case_image/593973-000003/1.2/1.2.3.zip"
    series.parent.mkdir(parents=True)
    zipfile.ZipFile(series, "w").close()
    assert cspineseg_demo.find_dicom_zip(tmp_path, "593973-000003") == series

