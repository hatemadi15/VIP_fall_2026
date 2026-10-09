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

