from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "demo" / "research_datasets_demo.py"
sys.path.insert(0, str(ROOT / "demo"))
import research_datasets_demo as demo  # noqa: E402

SHAPE = (6, 40, 80)  # RAS: left-right, posterior-anterior, inferior-superior


def run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, check=False)


def save(array: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(array, np.eye(4)), path)


def spine_labels(values_top_down: list[int], x: int = 3) -> np.ndarray:
    """Stack labelled slabs from the top (high z) down; each slab is 6 voxels tall."""

    labels = np.zeros(SHAPE, dtype=np.uint8)
    for index, value in enumerate(values_top_down):
        top = SHAPE[2] - 4 - 6 * index
        labels[x - 1 : x + 2, 15:30, top - 5 : top] = value
    return labels


def image() -> np.ndarray:
    return np.linspace(0, 1, np.prod(SHAPE), dtype=np.float32).reshape(SHAPE)


def load_record(output_dir: Path, name: str) -> list[dict]:
    return json.loads((output_dir / f"{name}_record.json").read_text())


# ----- label schemes -------------------------------------------------------

def test_whole_spine_scheme_counts_down_from_c1() -> None:
    names = {v: demo.whole_spine_structure(v).name for v in (41, 40, 35, 34, 224, 219, 205)}
    assert names == {41: "C1", 40: "C2", 35: "C7", 34: "T1", 224: "C2-C3", 219: "C7-T1", 205: "L2-L3"}
    assert demo.whole_spine_structure(224).kind == "disc"
    assert demo.whole_spine_structure(17) is None
    assert demo.whole_spine_structure(225) is None


def test_totalspineseg_scheme() -> None:
    assert demo.tss_structure(12).name == "C2"
    assert demo.tss_structure(63).name == "C2-C3"
    assert demo.tss_structure(71).name == "C7-T1"
    assert demo.tss_structure(1).kind == "cord"
    assert demo.tss_structure(18) is None


def test_spider_scheme_is_relative() -> None:
    assert demo.spider_structure(1) == demo.Structure("vertebra", "V1", False)
    assert demo.spider_structure(201) == demo.Structure("disc", "D1", False)
    assert demo.spider_structure(100).kind == "canal"
    assert demo.spider_structure(105).kind == "partial_vertebra"
    assert demo.spider_structure(150) is None


def test_sct_disc_points() -> None:
    assert [demo.sct_point_name(v) for v in (1, 2, 3, 8)] == ["C1 top", "C1-C2", "C2-C3", "C7-T1"]


def test_rsna_spellings_normalize_identically() -> None:
    assert demo.normalize_token("Normal/Mild") == demo.normalize_token("normal_mild") == "normal_mild"
    assert demo.normalize_token("Spinal Canal Stenosis") == "spinal_canal_stenosis"
    assert demo.normalize_token("L4/L5") == demo.normalize_token("l4_l5") == "l4_l5"


def test_sitk_to_ras_orientation() -> None:
    sitk = pytest.importorskip("SimpleITK")
    array = np.zeros((20, 12, 10), dtype=np.int16)  # SimpleITK order: z, y, x
    array[19, 6, 5] = 1  # high z index: superior in LPS
    array[10, 6, 9] = 2  # high x index: left in LPS
    array[10, 11, 5] = 3  # high y index: posterior in LPS
    ras, zooms = demo.sitk_to_ras(sitk.GetImageFromArray(array))
    data = np.asarray(ras.dataobj)
    assert np.argwhere(data == 1)[0][2] == data.shape[2] - 1  # superior -> top of RAS z
    assert np.argwhere(data == 2)[0][0] == 0  # left -> low RAS x
    assert np.argwhere(data == 3)[0][1] == 0  # posterior -> low RAS y
    assert zooms == (1.0, 1.0, 1.0)


# ----- commands ---------------------------------------------------------

def test_catalog_lists_every_dataset() -> None:
    result = run("catalog", "--json")
    assert result.returncode == 0, result.stderr
    assert set(json.loads(result.stdout)) == {
        "cspineseg", "whole-spine", "spine-generic", "neck-positions", "spider", "rsna-lumbar",
    }


@pytest.mark.parametrize("dataset", ["spider", "rsna-lumbar", "cspineseg", "spine-generic"])
def test_fetch_explains_datasets_it_cannot_download(dataset: str) -> None:
    result = run("fetch", dataset)
    assert result.returncode == 0, result.stderr
    assert "git annex get" in result.stdout or "cannot be fetched" in result.stdout


def make_whole_spine(root: Path, extra_value: int | None = None) -> None:
    subject = "sub-01"
    labels = spine_labels([41, 40, 224, 39, *([extra_value] if extra_value else [])])
    save(image(), root / subject / "anat" / f"{subject}_T2w.nii.gz")
    save(labels, root / "derivatives/labels" / subject / "anat" / f"{subject}_T2w_label-spine_dseg.nii.gz")
    (root / "participants.tsv").write_text("participant_id\tage\tstenosis\nsub-01\t30\tC4-C5\n")


def test_show_whole_spine_maps_levels_and_flags_unknown_values(tmp_path: Path) -> None:
    make_whole_spine(tmp_path / "ws", extra_value=7)
    result = run("show", "whole-spine", "--root", str(tmp_path / "ws"), "--output-dir", str(tmp_path / "out"))
    assert result.returncode == 0, result.stderr
    record = load_record(tmp_path / "out", "whole-spine")[0]
    levels = {v["level"] for v in record["label_values"].values()}
    assert {"C1", "C2", "C2-C3", "C3"} <= levels
    assert record["participant"]["stenosis"] == "C4-C5"
    assert "[7]" in record["warnings"][0]
    assert "WARNING" in result.stderr
    assert (tmp_path / "out" / "whole-spine_demo.png").stat().st_size > 0


def test_show_spine_generic_reads_disc_points(tmp_path: Path) -> None:
    root, subject = tmp_path / "sg", "sub-amu01"
    points = np.zeros(SHAPE, dtype=np.uint8)
    points[3, 20, 60], points[3, 20, 50] = 3, 4
    save(image(), root / subject / "anat" / f"{subject}_T2w.nii.gz")
    label_dir = root / "derivatives/labels" / subject / "anat"
    save(spine_labels([12, 63, 13]), label_dir / f"{subject}_T2w_label-spine_dseg.nii.gz")
    save(points, label_dir / f"{subject}_T2w_label-discs_dlabel.nii.gz")
    result = run("show", "spine-generic", "--root", str(root), "--output-dir", str(tmp_path / "out"))
    assert result.returncode == 0, result.stderr
    record = load_record(tmp_path / "out", "spine-generic")[0]
    assert record["disc_points"] == {"3": "C2-C3", "4": "C3-C4"}
    assert {v["level"] for v in record["label_values"].values()} == {"C2", "C2-C3", "C3"}


def test_show_neck_positions_draws_each_session(tmp_path: Path) -> None:
    root, subject = tmp_path / "np", "sub-002"
    for session in ("ses-headUp", "ses-headNormal", "ses-headDown"):
        stem = f"{subject}_{session}_T2w"
        save(image(), root / subject / session / "anat" / f"{stem}.nii.gz")
        cord = np.zeros(SHAPE, dtype=np.uint8)
        cord[3, 18:22, 10:70] = 1
        points = np.zeros(SHAPE, dtype=np.uint8)
        points[3, 20, 60] = 3
        label_dir = root / "derivatives/labels" / subject / session / "anat"
        save(cord, label_dir / f"{stem}_seg-manual.nii.gz")
        save(points, label_dir / f"{stem}_labels-disc-manual.nii.gz")
    result = run("show", "neck-positions", "--root", str(root), "--output-dir", str(tmp_path / "out"))
    assert result.returncode == 0, result.stderr
    records = load_record(tmp_path / "out", "neck-positions")
    assert [r["session"] for r in records] == ["ses-headUp", "ses-headNormal", "ses-headDown"]
    assert all(r["disc_points"] == {"3": "C2-C3"} for r in records)


def make_cspineseg(root: Path) -> str:
    key = "593973-000003_Study-MR-3_Series-2"
    labels = spine_labels([1, 2, 1, 2, 1])
    save(image(), root / "images" / f"{key}.nii.gz")
    save(labels, root / "masks" / f"{key}_SEG.nii.gz")
    return key


def test_show_cspineseg_reports_provenance_and_numbers_discs(tmp_path: Path) -> None:
    key = make_cspineseg(tmp_path / "cs")
    experts = tmp_path / "experts.tsv"
    experts.write_text(f"file_name\tannotation_method\n{key}_SEG.nii.gz\tRetrospective_expert\n")
    result = run("show", "cspineseg", "--root", str(tmp_path / "cs"), "--expert-list", str(experts),
                 "--output-dir", str(tmp_path / "out"))
    assert result.returncode == 0, result.stderr
    record = load_record(tmp_path / "out", "cspineseg")[0]
    assert record["provenance"] == "expert (gold)"
    assert record["discs_numbered_top_down"] == 2
    assert {v["kind"] for v in record["label_values"].values()} == {"vertebral_body", "disc"}

    result = run("show", "cspineseg", "--root", str(tmp_path / "cs"), "--output-dir", str(tmp_path / "out"))
    assert load_record(tmp_path / "out", "cspineseg")[0]["provenance"].startswith("unknown")


def make_spider(root: Path) -> None:
    sitk = pytest.importorskip("SimpleITK")
    (root / "images").mkdir(parents=True)
    (root / "masks").mkdir()
    labels = spine_labels([3, 202, 2, 201, 1])  # bottom-up numbering: V1 is lowest
    to_sitk = lambda a: sitk.GetImageFromArray(np.transpose(a, (2, 1, 0)))  # noqa: E731
    sitk.WriteImage(to_sitk((image() * 1000).astype(np.int16)), str(root / "images" / "7_t2.mha"))
    sitk.WriteImage(to_sitk(labels), str(root / "masks" / "7_t2.mha"))
    with (root / "radiological_gradings.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Patient", "IVD label", "Modic", "Disc herniation", "Pfirrman grade"])
        writer.writerows([[7, 1, 0, 1, 4], [7, 2, 0, 0, 3]])
    (root / "overview.csv").write_text("new_file_name,subset,Manufacturer\n7_t2,training,SIEMENS\n")


def test_show_spider_attaches_gradings_to_discs(tmp_path: Path) -> None:
    make_spider(tmp_path / "spider")
    result = run("show", "spider", "--root", str(tmp_path / "spider"), "--output-dir", str(tmp_path / "out"))
    assert result.returncode == 0, result.stderr
    record = load_record(tmp_path / "out", "spider")[0]
    assert record["scan_id"] == "7_t2"
    assert record["gradings_by_ivd_label"]["1"]["Pfirrman grade"] == "4"
    assert record["overview"] == {"subset": "training", "Manufacturer": "SIEMENS"}
    assert record["warnings"] == []


def make_rsna(root: Path, kaggle_spelling: bool) -> None:
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid

    (root / "train_images/11/22").mkdir(parents=True)
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = MRImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID, ds.SOPInstanceUID, ds.Modality = MRImageStorage, meta.MediaStorageSOPInstanceUID, "MR"
    ds.Rows, ds.Columns, ds.SamplesPerPixel, ds.PhotometricInterpretation = 32, 24, 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
    ds.PixelSpacing, ds.InstanceNumber = [0.5, 0.5], 5
    ds.PixelData = np.arange(32 * 24, dtype=np.uint16).tobytes()
    ds.save_as(root / "train_images/11/22/5.dcm", enforce_file_format=True)

    condition, level, severe = (
        ("Spinal Canal Stenosis", "L4/L5", "Severe") if kaggle_spelling
        else ("spinal_canal_stenosis", "l4_l5", "severe")
    )
    (root / "train.csv").write_text(f"study_id,spinal_canal_stenosis_l4_l5\n11,{severe}\n")
    (root / "train_series_descriptions.csv").write_text(
        "study_id,series_id,series_description\n11,22,Sagittal T2/STIR\n11,33,Axial T2\n"
    )
    (root / "train_label_coordinates.csv").write_text(
        "study_id,series_id,instance_number,condition,level,x,y\n"
        f"11,22,5,{condition},{level},10.5,20.0\n"
        f"11,33,3,{condition},{level},1.0,1.0\n"
    )


@pytest.mark.parametrize("kaggle_spelling", [True, False])
def test_show_rsna_lumbar_reads_both_spellings(tmp_path: Path, kaggle_spelling: bool) -> None:
    make_rsna(tmp_path / "rsna", kaggle_spelling)
    result = run(
        "show", "rsna-lumbar", "--root", str(tmp_path / "rsna"), "--output-dir", str(tmp_path / "out")
    )
    assert result.returncode == 0, result.stderr
    record = load_record(tmp_path / "out", "rsna-lumbar")[0]
    assert (record["study_id"], record["series_id"], record["instance_number"]) == ("11", "22", "5")
    assert record["severity_by_level"] == {"L4/L5": "severe"}


def test_compare_draws_every_dataset_given(tmp_path: Path) -> None:
    make_whole_spine(tmp_path / "ws")
    make_cspineseg(tmp_path / "cs")
    make_spider(tmp_path / "spider")
    make_rsna(tmp_path / "rsna", kaggle_spelling=True)
    result = run(
        "compare", "--whole-spine", str(tmp_path / "ws"), "--cspineseg", str(tmp_path / "cs"),
        "--spider", str(tmp_path / "spider"), "--rsna-lumbar", str(tmp_path / "rsna"),
        "--output-dir", str(tmp_path / "out"),
    )
    assert result.returncode == 0, result.stderr
    records = json.loads((tmp_path / "out" / "research_datasets_comparison.json").read_text())
    assert [r["dataset"] for r in records] == ["cspineseg", "whole-spine", "spider", "rsna-lumbar"]
    assert (tmp_path / "out" / "research_datasets_comparison.png").stat().st_size > 0


def test_compare_needs_two_datasets(tmp_path: Path) -> None:
    make_whole_spine(tmp_path / "ws")
    result = run("compare", "--whole-spine", str(tmp_path / "ws"), "--output-dir", str(tmp_path / "out"))
    assert result.returncode != 0
    assert "at least two" in result.stderr


def test_annex_pointer_gets_a_clear_message(tmp_path: Path) -> None:
    make_whole_spine(tmp_path / "ws")
    pointer = tmp_path / "ws" / "sub-01" / "anat" / "sub-01_T2w.nii.gz"
    pointer.write_text("/annex/objects/SHA256E-s1--abc.nii.gz\n")
    result = run("show", "whole-spine", "--root", str(tmp_path / "ws"), "--output-dir", str(tmp_path / "out"))
    assert result.returncode != 0
    assert "git annex get" in result.stderr


@pytest.mark.skipif(os.environ.get("RUN_NETWORK_TESTS") != "1", reason="set RUN_NETWORK_TESTS=1 to download")
def test_fetch_and_show_real_whole_spine_subject(tmp_path: Path) -> None:
    result = run("fetch", "whole-spine", "--dest", str(tmp_path / "ws"))
    assert result.returncode == 0, result.stderr
    result = run("show", "whole-spine", "--root", str(tmp_path / "ws"), "--output-dir", str(tmp_path / "out"))
    assert result.returncode == 0, result.stderr
    record = load_record(tmp_path / "out", "whole-spine")[0]
    assert record["warnings"] == []
    assert record["label_values"]["41"]["level"] == "C1"


def test_rsna_condition_selects_matching_series(tmp_path: Path) -> None:
    make_rsna(tmp_path / "rsna", kaggle_spelling=True)
    root = tmp_path / "rsna"
    (root / "train_series_descriptions.csv").write_text(
        "study_id,series_id,series_description\n11,22,Sagittal T1\n"
    )
    (root / "train_label_coordinates.csv").write_text(
        "study_id,series_id,instance_number,condition,level,x,y\n"
        "11,22,5,Left Neural Foraminal Narrowing,L5/S1,5.0,6.0\n"
    )
    (root / "train.csv").write_text("study_id,left_neural_foraminal_narrowing_l5_s1\n11,Moderate\n")
    result = run("show", "rsna-lumbar", "--root", str(root), "--condition", "left_neural_foraminal_narrowing",
                 "--output-dir", str(tmp_path / "out"))
    assert result.returncode == 0, result.stderr
    assert load_record(tmp_path / "out", "rsna-lumbar")[0]["severity_by_level"] == {"L5/S1": "moderate"}

    result = run("show", "rsna-lumbar", "--root", str(root), "--output-dir", str(tmp_path / "out"))
    assert result.returncode != 0
    assert "sagittal t2" in result.stderr


def test_compare_uses_another_neck_position_when_neutral_is_missing(tmp_path: Path) -> None:
    root, subject, session = tmp_path / "np", "sub-011", "ses-headUp"
    save(image(), root / subject / session / "anat" / f"{subject}_{session}_T2w.nii.gz")
    make_whole_spine(tmp_path / "ws")
    result = run("compare", "--neck-positions", str(root), "--whole-spine", str(tmp_path / "ws"),
                 "--output-dir", str(tmp_path / "out"))
    assert result.returncode == 0, result.stderr
    records = json.loads((tmp_path / "out" / "research_datasets_comparison.json").read_text())
    assert records[1]["session"] == "ses-headUp"
