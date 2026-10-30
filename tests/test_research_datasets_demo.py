from __future__ import annotations

import csv
import gzip
import hashlib
import http.server
import io
import json
import os
import shutil
import subprocess
import sys
import threading
import zipfile
from collections.abc import Iterator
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
    assert demo.whole_spine_structure(92) == demo.Structure("sacrum", "S", True)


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


def test_level_span_summarises_ranges() -> None:
    assert demo.level_span(["C2-C3", "C1", "C2", "C3", "C1-C2"]) == "vertebrae C1 to C3; discs C1-C2 to C2-C3"
    assert demo.level_span(["V1", "D1", "V2"]) == "vertebrae V1 to V2; discs D1"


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


def test_fetch_rsna_without_kaggle_client_explains_setup(tmp_path: Path) -> None:
    empty_bin = tmp_path / "bin"
    empty_bin.mkdir()
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "fetch", "rsna-lumbar", "--dest", str(tmp_path / "rsna")],
        capture_output=True, text=True, check=False, env={**os.environ, "PATH": str(empty_bin)},
    )
    assert result.returncode != 0
    assert "pip install kaggle" in result.stderr and "rules" in result.stderr


def test_annex_key_from_pointer_and_symlink_target() -> None:
    key = "SHA256E-s86696--5e67f0043973f461397c9ae9d6ab6d7dfd0e8b430c0686cc62815ed6181c6ec9.nii.gz"
    assert demo.annex_key(f"/annex/objects/{key}\n".encode()) == key
    assert demo.annex_key(f"../../.git/annex/objects/Vk/M6/{key}/{key}".encode()) == key
    assert demo.annex_key(b"participant_id\tsex\n") is None


def test_retries_dropped_connections_but_not_missing_files(monkeypatch: pytest.MonkeyPatch) -> None:
    import urllib.error

    monkeypatch.setattr(demo.time, "sleep", lambda seconds: None)
    calls = []

    def flaky() -> str:
        calls.append(1)
        if len(calls) < 3:
            raise ConnectionResetError("dropped")
        return "ok"

    assert demo.with_retries(flaky) == "ok" and len(calls) == 3

    def missing() -> None:
        calls.append(1)
        raise urllib.error.HTTPError("https://example.org", 404, "Not Found", None, None)

    calls.clear()
    with pytest.raises(urllib.error.HTTPError):
        demo.with_retries(missing)
    assert len(calls) == 1


class RangeHandler(http.server.SimpleHTTPRequestHandler):
    """Serves files with HTTP range support, like Zenodo."""

    def log_message(self, *args: object) -> None:
        pass

    def send_head(self):  # type: ignore[no-untyped-def]
        path = Path(self.translate_path(self.path))
        data = path.read_bytes()
        start, end = 0, len(data) - 1
        if "Range" in self.headers:
            first, last = self.headers["Range"].removeprefix("bytes=").split("-")
            start, end = int(first), int(last)
            self.send_response(206)
        else:
            self.send_response(200)
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        return io.BytesIO(data[start : end + 1])


def test_extract_one_member_from_a_remote_zip(tmp_path: Path) -> None:
    served = tmp_path / "served"
    served.mkdir()
    with zipfile.ZipFile(served / "images.zip", "w") as archive:
        archive.writestr("images/1_t2.mha", b"a" * 50_000)
        archive.writestr("images/2_t2.mha", b"b" * 50_000)
    handler = lambda *a, **k: RangeHandler(*a, directory=str(served), **k)  # noqa: E731
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/images.zip"
    proxies = {k: os.environ.pop(k) for k in list(os.environ) if k.lower() in ("http_proxy", "https_proxy")}
    try:
        path = demo.extract_remote_member(url, "images/2_t2.mha", tmp_path / "out")
        assert path.read_bytes() == b"b" * 50_000
        with pytest.raises(SystemExit, match="not in"):
            demo.extract_remote_member(url, "images/9_t2.mha", tmp_path / "out")
    finally:
        os.environ.update(proxies)
        server.shutdown()


def make_whole_spine(root: Path, extra_value: int | None = None, subject: str = "sub-01") -> None:
    labels = spine_labels([41, 40, 224, 39, *([extra_value] if extra_value else [])])
    save(image(), root / subject / "anat" / f"{subject}_T2w.nii.gz")
    (root / subject / "anat" / f"{subject}_T2w.json").write_text(
        json.dumps({"Manufacturer": "Siemens", "ManufacturersModelName": "Prisma_fit",
                    "MagneticFieldStrength": 3})
    )
    save(labels, root / "derivatives/labels" / subject / "anat" / f"{subject}_T2w_label-spine_dseg.nii.gz")
    (root / "participants.tsv").write_text(f"participant_id\tage\tstenosis\n{subject}\t30\tC4-C5\n")


def test_show_whole_spine_maps_levels_and_flags_unknown_values(tmp_path: Path) -> None:
    make_whole_spine(tmp_path / "ws", extra_value=7)
    result = run("show", "whole-spine", "--root", str(tmp_path / "ws"), "--output-dir", str(tmp_path / "out"))
    assert result.returncode == 0, result.stderr
    record = load_record(tmp_path / "out", "whole-spine")[0]
    levels = {v["level"] for v in record["label_values"].values()}
    assert {"C1", "C2", "C2-C3", "C3"} <= levels
    assert record["participant"]["stenosis"] == "C4-C5"
    assert record["scanner"] == "Siemens Prisma fit 3T"
    assert "[7]" in record["warnings"][0]
    assert "WARNING" in result.stderr
    assert (tmp_path / "out" / "whole-spine_demo.png").stat().st_size > 0


def test_bids_loaders_read_kaggles_uncompressed_copies(tmp_path: Path) -> None:
    # Kaggle stores .nii.gz as .nii, and puts a file whose gzip header stores another name in a folder
    # named after the original file.
    root = tmp_path / "ws"
    make_whole_spine(root)
    image_path = root / "sub-01" / "anat" / "sub-01_T2w.nii.gz"
    label_path = root / "derivatives/labels/sub-01/anat/sub-01_T2w_label-spine_dseg.nii.gz"
    save(np.asanyarray(nib.load(image_path).dataobj), image_path.with_name("sub-01_T2w.nii"))
    nested = label_path.with_name("sub-01_T2w_label-spine_dseg.nii") / "older-name_dseg.nii"
    save(np.asanyarray(nib.load(label_path).dataobj), nested)
    image_path.unlink()
    label_path.unlink()
    result = run("show", "whole-spine", "--root", str(root), "--output-dir", str(tmp_path / "out"))
    assert result.returncode == 0, result.stderr
    record = load_record(tmp_path / "out", "whole-spine")[0]
    assert {"C1", "C2", "C2-C3", "C3"} <= {v["level"] for v in record["label_values"].values()}
    assert record["scanner"] == "Siemens Prisma fit 3T"
    assert record["files"][0].endswith("sub-01_T2w.nii")

    neck, subject = tmp_path / "np", "sub-002"
    stem = f"{subject}_ses-headUp_T2w"
    save(image(), neck / subject / "ses-headUp" / "anat" / f"{stem}.nii")
    points = np.zeros(SHAPE, dtype=np.uint8)
    points[3, 20, 60] = 3
    label_dir = neck / "derivatives/labels" / subject / "ses-headUp" / "anat"
    save(points, label_dir / f"{stem}_labels-disc-manual.nii")
    result = run("show", "neck-positions", "--root", str(neck), "--output-dir", str(tmp_path / "out_np"))
    assert result.returncode == 0, result.stderr
    assert load_record(tmp_path / "out_np", "neck-positions")[0]["disc_points"] == {"3": "C2-C3"}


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


def test_show_cspineseg_matches_expert_masks_in_kaggles_uncompressed_copy(tmp_path: Path) -> None:
    # Kaggle unzips each MIDRC bundle into a folder and stores .nii.gz files as .nii. An expert mask's
    # gzip header stores an older file name, so Kaggle puts it in a folder named after the mask.
    root = tmp_path / "kaggle"
    labels = spine_labels([1, 2, 1, 2, 1])
    expert, model = "593973-000001_Study-MR-1_Series-22", "593973-000002_Study-MR-2_Series-3"
    for key in (expert, model):
        save(image(), root / "DukeCSpineSeg_annotation" / f"{key}.nii")
    save(labels, root / "DukeCSpineSeg_segmentation" / f"{expert}_SEG.nii" / "older-name_SEG.nii")
    save(labels, root / "DukeCSpineSeg_segmentation" / f"{model}_SEG.nii")
    experts = tmp_path / "experts.txt"
    experts.write_text(f"{expert}_SEG.nii.gz\n")  # MIDRC's metadata names the compressed file
    for key, provenance in ((expert, "expert (gold)"), (model, "model-generated (silver)")):
        result = run("show", "cspineseg", "--root", str(root), "--id", key, "--expert-list", str(experts),
                     "--output-dir", str(tmp_path / key))
        assert result.returncode == 0, result.stderr
        assert load_record(tmp_path / key, "cspineseg")[0]["provenance"] == provenance


def test_expert_list_reads_the_kaggle_provenance_table(tmp_path: Path) -> None:
    table = tmp_path / "CSpineSeg_mask_provenance.csv"
    table.write_text("mask_file,image_file,patient_id,mask_source\n"
                     "a_SEG.nii.gz,a.nii.gz,1,expert\nb_SEG.nii.gz,b.nii.gz,2,model\n")
    assert demo.read_expert_list(table) == {"a_SEG.nii.gz"}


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


def test_show_spider_reads_kaggles_nested_folders(tmp_path: Path) -> None:
    root = tmp_path / "spider"
    make_spider(root)
    for name in ("images", "masks"):  # Kaggle unpacks images.zip, which holds images/, into images/images
        (root / name).rename(tmp_path / name)
        (root / name).mkdir()
        (tmp_path / name).rename(root / name / name)
    result = run("show", "spider", "--root", str(root), "--output-dir", str(tmp_path / "out"))
    assert result.returncode == 0, result.stderr
    assert load_record(tmp_path / "out", "spider")[0]["scan_id"] == "7_t2"


def test_spider_gradings_accept_the_older_pfirrmann_header(tmp_path: Path) -> None:
    make_spider(tmp_path / "spider")
    with (tmp_path / "spider" / "radiological_gradings.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Patient", "IVD label", "Modic", "Disc herniation", "Pfirrman"])  # Zenodo 10159224
        writer.writerows([[7, 1, 0, 1, 4], [7, 2, 0, 0, 3]])
    result = run("show", "spider", "--root", str(tmp_path / "spider"), "--output-dir", str(tmp_path / "out"))
    assert result.returncode == 0, result.stderr
    record = load_record(tmp_path / "out", "spider")[0]
    assert record["gradings_by_ivd_label"]["1"]["Pfirrman grade"] == "4"
    assert record["gradings_by_disc"]["D2"]["Pfirrman grade"] == "3"


def test_spider_gradings_numbered_from_zero_are_aligned(tmp_path: Path) -> None:
    make_spider(tmp_path / "spider")
    with (tmp_path / "spider" / "radiological_gradings.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Patient", "IVD label", "Modic", "Disc herniation", "Pfirrman grade"])
        writer.writerows([[7, 0, 0, 0, 1], [7, 1, 0, 1, 5]])  # two grades for the two masked discs
    result = run("show", "spider", "--root", str(tmp_path / "spider"), "--output-dir", str(tmp_path / "out"))
    assert result.returncode == 0, result.stderr
    record = load_record(tmp_path / "out", "spider")[0]
    assert record["gradings_offset"] == 1
    assert record["gradings_by_disc"]["D1"]["Pfirrman grade"] == "1"
    assert record["gradings_by_disc"]["D2"]["Pfirrman grade"] == "5"
    assert "count discs from 0" in record["warnings"][0]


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
    assert record["levels_on_slice"] == ["L4/L5"]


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


@pytest.mark.skipif(os.environ.get("RUN_NETWORK_TESTS") != "1", reason="set RUN_NETWORK_TESTS=1 to download")
@pytest.mark.parametrize(("dataset", "item"), [("spider", "2_t2"), ("spine-generic", "sub-amu01")])
def test_fetch_and_show_real_spider_and_spine_generic(tmp_path: Path, dataset: str, item: str) -> None:
    result = run("fetch", dataset, "--id", item, "--dest", str(tmp_path / dataset))
    assert result.returncode == 0, result.stderr
    result = run("show", dataset, "--root", str(tmp_path / dataset), "--id", item,
                 "--output-dir", str(tmp_path / "out"))
    assert result.returncode == 0, result.stderr
    record = load_record(tmp_path / "out", dataset)[0]
    assert record["warnings"] == []
    if dataset == "spider":
        discs = {int(v) - 200 for v in record["label_values"] if 201 <= int(v) <= 225}
        assert discs == {int(k) for k in record["gradings_by_ivd_label"]}
    else:
        assert record["label_values"]["63"]["level"] == "C2-C3"


@pytest.mark.skipif(
    os.environ.get("RUN_NETWORK_TESTS") != "1" or shutil.which("kaggle") is None,
    reason="set RUN_NETWORK_TESTS=1 with the Kaggle client and a token whose account accepted the rules",
)
def test_fetch_and_show_real_rsna_lumbar(tmp_path: Path) -> None:
    result = run("fetch", "rsna-lumbar", "--id", "4003253", "--dest", str(tmp_path / "rsna"))
    assert result.returncode == 0, result.stderr
    result = run("show", "rsna-lumbar", "--root", str(tmp_path / "rsna"), "--id", "4003253",
                 "--condition", "left_neural_foraminal_narrowing", "--output-dir", str(tmp_path / "out"))
    assert result.returncode == 0, result.stderr
    record = load_record(tmp_path / "out", "rsna-lumbar")[0]
    assert record["severity_by_level"]["L4/L5"] == "moderate"
    assert set(record["levels_on_slice"]) <= set(record["severity_by_level"])


def test_samples_builds_folder_from_local_cache(tmp_path: Path) -> None:
    make_whole_spine(tmp_path / "cache" / "whole-spine", subject="sub-amuMD")
    result = run("samples", "--no-fetch", "--dataset", "whole-spine", "--dataset", "cspineseg",
                 "--cache-dir", str(tmp_path / "cache"), "--output-dir", str(tmp_path / "samples"))
    assert result.returncode == 0, result.stderr
    out = tmp_path / "samples"
    assert (out / "open" / "whole-spine" / "sub-amuMD.png").stat().st_size > 0
    rows = list(csv.DictReader((out / "samples.csv").open()))
    assert [r["id"] for r in rows] == ["sub-amuMD"]
    assert rows[0]["scanner"] == "Siemens Prisma fit 3T"
    readme = (out / "README.md").read_text()
    assert "## Sharing rules" in readme and "sub-amuAM" in readme  # missing cases are listed
    assert "CSpineSeg" in readme.split("## Not included")[1]


# ----- fetch cspineseg, against a fake MIDRC on localhost --------------------

CSPINESEG_CASE = "593973-000003_Study-MR-3_Series-2"


def zip_bytes(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def nifti_gz(array: np.ndarray) -> bytes:
    return gzip.compress(nib.Nifti1Image(array, np.eye(4)).to_bytes())


def fake_bundles() -> dict[str, tuple[str, bytes]]:
    """Tiny stand-ins for MIDRC's four zips (GUID -> file name, bytes) with the real names and folders."""

    table = b"submitter_id\tsex\n593973-000003\tFemale\n"
    mask = nifti_gz(spine_labels([1, 2, 1, 2, 1]))
    series = zip_bytes({"1.dcm": b"DICM"})
    bundles = {
        "structured": ("DukeCSpineSeg_structured.zip", {
            "DukeCSpineSeg_structured/case_RSNA_20250321.tsv": table}),
        "segmentation": ("DukeCSpineSeg_segmentation.zip", {
            f"DukeCSpineSeg_segmentation/{CSPINESEG_CASE}_SEG.nii.gz": mask}),
        "annotation": ("DukeCSpineSeg_annotation.zip", {
            f"DukeCSpineSeg_annotation/{CSPINESEG_CASE}.nii.gz": nifti_gz(image())}),
        "imaging": ("DukeCSpineSeg_imaging_files.zip", {
            "DukeCSpineSeg_imaging_files/case_image/593973-000003/1.2/1.2.3.zip": series}),
    }
    return {demo.CSPINESEG_BUNDLES[key]: (name, zip_bytes(files)) for key, (name, files) in bundles.items()}


class FakeMidrc(http.server.ThreadingHTTPServer):
    """MIDRC's Gen3 API on localhost: key-for-token exchange, public index, signed URLs and the files."""

    api_key = "fake-api-key"

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), FakeMidrcHandler)
        self.url = f"http://127.0.0.1:{self.server_address[1]}"
        self.files = fake_bundles()
        self.tokens: list[str] = []
        self.requests: list[tuple[str, dict[str, str]]] = []  # path with query, lower-cased headers
        self.expire_first_token = False  # answer 401 to the first token, as if it had expired
        self.cut_after: int | None = None  # drop the next file transfer after this many bytes
        self.ignore_range = False  # answer 200 with the whole file, like a server without range support
        self.corrupt = False  # serve bytes that do not match the index's MD5

    def paths(self, prefix: str) -> list[str]:
        return [path for path, _ in self.requests if path.startswith(prefix)]

    def headers(self, prefix: str, name: str) -> list[str | None]:
        return [headers.get(name) for path, headers in self.requests if path.startswith(prefix)]


class FakeMidrcHandler(http.server.BaseHTTPRequestHandler):
    server: FakeMidrc

    def log_message(self, *args: object) -> None:
        pass

    def reply(self, code: int, payload: object) -> None:
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def record(self) -> None:
        self.server.requests.append((self.path, {k.lower(): v for k, v in self.headers.items()}))

    def do_POST(self) -> None:
        fake = self.server
        self.record()
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        is_json = self.headers["Content-Type"] == "application/json"
        if self.path != "/user/credentials/cdis/access_token" or not is_json:
            return self.reply(404, {"error": "not found"})
        if body != {"api_key": fake.api_key}:
            return self.reply(401, {"error": "invalid API key"})
        fake.tokens.append(f"token-{len(fake.tokens)}")
        self.reply(200, {"access_token": fake.tokens[-1]})

    def do_GET(self) -> None:
        fake = self.server
        self.record()
        path, _, query = self.path.partition("?")
        guid = path.removeprefix("/index/index/").removeprefix("/user/data/download/")
        served = dict(fake.files.values())
        if path.startswith("/index/index/") and guid in fake.files:
            name, data = fake.files[guid]
            hashes = {"md5": hashlib.md5(data).hexdigest()}
            return self.reply(200, {"did": guid, "file_name": name, "size": len(data), "hashes": hashes})
        if path.startswith("/user/data/download/") and guid in fake.files and query == "protocol=s3":
            valid = fake.tokens[1:] if fake.expire_first_token else fake.tokens
            if self.headers.get("Authorization", "").removeprefix("Bearer ") not in valid:
                return self.reply(401, {"error": "token expired"})
            signed = f"{fake.url}/files/{fake.files[guid][0]}?X-Amz-Signature=secret{len(fake.requests)}"
            return self.reply(200, {"url": signed})
        if path.startswith("/files/") and path.removeprefix("/files/") in served:
            data = served[path.removeprefix("/files/")]
            if fake.corrupt:
                data = data[:-1] + bytes([data[-1] ^ 0xFF])
            start = 0
            if "Range" in self.headers and not fake.ignore_range:
                start = int(self.headers["Range"].removeprefix("bytes=").rstrip("-"))
            body = data[start:]
            self.send_response(206 if start else 200)
            self.send_header("Content-Length", str(len(body)))
            if start:
                self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
            self.end_headers()
            if fake.cut_after is not None:  # send part of the body, then close the connection
                body, fake.cut_after = body[:fake.cut_after], None
            self.wfile.write(body)
            return
        self.reply(404, {"error": "not found"})


@pytest.fixture
def midrc(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeMidrc]:
    """A fake MIDRC on localhost. Real MIDRC settings are removed, so no test can reach the real one."""

    for name in list(os.environ):
        if name.startswith("MIDRC_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")  # talk to the fake server directly
    monkeypatch.setattr(demo.time, "sleep", lambda seconds: None)  # no retry backoff
    server = FakeMidrc()
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def fetch_cspineseg(midrc: FakeMidrc, root: Path, *options: str) -> int:
    return demo.main(["fetch", "cspineseg", "--dest", str(root), "--midrc-url", midrc.url, *options])


def test_fetch_cspineseg_downloads_checks_and_unzips_every_bundle(
    midrc: FakeMidrc, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("MIDRC_API_KEY", midrc.api_key)
    monkeypatch.setenv("MIDRC_URL", midrc.url)
    root = tmp_path / "cs"
    assert demo.main(["fetch", "cspineseg", "--dest", str(root)]) == 0
    out = capsys.readouterr().out
    for name, data in midrc.files.values():
        assert (root / name).read_bytes() == data and not (root / f"{name}.part").exists()
        assert (root / f".extracted_{Path(name).stem}").is_file()
    assert (root / "DukeCSpineSeg_structured" / "case_RSNA_20250321.tsv").is_file()
    assert (root / "DukeCSpineSeg_imaging_files/case_image/593973-000003/1.2/1.2.3.zip").is_file()
    panel = demo.load_cspineseg(root, None, None)  # pairs the image and mask across the unzipped folders
    assert panel.record["files"] == [f"DukeCSpineSeg_annotation/{CSPINESEG_CASE}.nii.gz",
                                     f"DukeCSpineSeg_segmentation/{CSPINESEG_CASE}_SEG.nii.gz"]
    done = [line.split() for line in out.splitlines() if "done" in line]
    assert [words[0] for words in done] == ["structured", "segmentation", "annotation", "imaging"]
    assert all(words[2] == "GB" for words in done)
    # Only MIDRC's API sees the token, and the output shows no key, token or URL.
    assert midrc.headers("/files/", "authorization") == [None] * 4
    assert set(midrc.headers("/user/data/download/", "authorization")) == {"Bearer token-0"}
    assert midrc.api_key not in out and "token-" not in out and "http" not in out

    (root / "DukeCSpineSeg_imaging_files.zip").unlink()  # an unzipped bundle need not keep its zip
    seen = len(midrc.requests)
    assert demo.main(["fetch", "cspineseg", "--dest", str(root)]) == 0
    assert capsys.readouterr().out.count("skipped (already downloaded and unzipped)") == 4
    assert midrc.paths("/")[seen:] == [f"/index/index/{guid}" for guid in demo.CSPINESEG_BUNDLES.values()]


def test_fetch_cspineseg_bundles_option_with_a_credentials_file(
    midrc: FakeMidrc, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    credentials = tmp_path / "credentials.json"
    credentials.write_text(json.dumps({"api_key": midrc.api_key, "key_id": "fake-key-id"}))
    root = tmp_path / "cs"
    assert fetch_cspineseg(midrc, root, "--credentials", str(credentials),
                           "--bundles", "segmentation, structured", "--no-extract") == 0
    assert sorted(p.name for p in root.iterdir()) == [
        "DukeCSpineSeg_segmentation.zip", "DukeCSpineSeg_structured.zip"  # in order, not unzipped
    ]
    guids = [demo.CSPINESEG_BUNDLES[name] for name in ("structured", "segmentation")]
    assert midrc.paths("/user/data/download/") == [f"/user/data/download/{g}?protocol=s3" for g in guids]

    capsys.readouterr()
    with pytest.raises(SystemExit) as exit_info:
        fetch_cspineseg(midrc, root, "--bundles", "structured,masks")
    assert exit_info.value.code == 2 and "segmentation, annotation, imaging" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="--id does not apply"):
        fetch_cspineseg(midrc, root, "--credentials", str(credentials), "--id", "593973-000003")


@pytest.mark.parametrize("server_ignores_range", [False, True])
def test_fetch_cspineseg_resumes_a_partial_download(
    midrc: FakeMidrc, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, server_ignores_range: bool
) -> None:
    monkeypatch.setenv("MIDRC_API_KEY", midrc.api_key)
    midrc.ignore_range = server_ignores_range  # then the download starts again from zero
    name, data = midrc.files[demo.CSPINESEG_BUNDLES["annotation"]]
    root = tmp_path / "cs"
    root.mkdir()
    half = len(data) // 2
    (root / f"{name}.part").write_bytes(data[:half])
    assert fetch_cspineseg(midrc, root, "--bundles", "annotation") == 0
    assert (root / name).read_bytes() == data and not (root / f"{name}.part").exists()
    assert midrc.headers("/files/", "range") == [f"bytes={half}-"]


def test_fetch_cspineseg_renews_the_token_and_signed_url_after_a_dropped_download(
    midrc: FakeMidrc, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MIDRC_API_KEY", midrc.api_key)
    midrc.expire_first_token, midrc.cut_after = True, 100
    root = tmp_path / "cs"
    assert fetch_cspineseg(midrc, root, "--bundles", "annotation", "--no-extract") == 0
    name, data = midrc.files[demo.CSPINESEG_BUNDLES["annotation"]]
    assert (root / name).read_bytes() == data
    assert midrc.tokens == ["token-0", "token-1"]
    assert midrc.headers("/user/data/download/", "authorization") == [
        "Bearer token-0", "Bearer token-1", "Bearer token-1"
    ]
    assert midrc.headers("/files/", "range") == [None, "bytes=100-"]
    assert len(set(midrc.paths("/files/"))) == 2  # the retry used a new signed URL


def test_fetch_cspineseg_deletes_a_download_whose_md5_is_wrong(
    midrc: FakeMidrc, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MIDRC_API_KEY", midrc.api_key)
    midrc.corrupt = True
    root = tmp_path / "cs"
    with pytest.raises(SystemExit, match="MD5 does not match"):
        fetch_cspineseg(midrc, root, "--bundles", "structured")
    assert list(root.iterdir()) == []


def test_fetch_cspineseg_without_credentials_explains_how_to_get_a_key(
    midrc: FakeMidrc, tmp_path: Path
) -> None:
    env = {name: os.environ[name] for name in os.environ if not name.startswith(("MIDRC_", "KAGGLE_"))}
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "fetch", "cspineseg", "--dest", str(tmp_path / "cs")],
        capture_output=True, text=True, check=False, env={**env, "MIDRC_URL": midrc.url},
    )
    assert result.returncode == 1
    for text in ("their own MIDRC account", "Data Use Agreement", "https://data.midrc.org/identity",
                 "Create API key", "credentials.json", "--credentials", "MIDRC_API_KEY"):
        assert text in result.stderr
    with pytest.raises(SystemExit, match="Cannot read an api_key"):
        fetch_cspineseg(midrc, tmp_path / "cs", "--credentials", str(tmp_path / "missing.json"))
    assert midrc.requests == [] and not (tmp_path / "cs").exists()


def test_fetch_cspineseg_explains_a_rejected_key(
    midrc: FakeMidrc, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MIDRC_API_KEY", "an-expired-key")
    with pytest.raises(SystemExit, match=r"rejected the API key \(HTTP 401\).*identity"):
        fetch_cspineseg(midrc, tmp_path / "cs", "--bundles", "structured")
    assert midrc.paths("/files/") == []


@pytest.mark.parametrize("unsafe", [
    "../evil.txt", "/evil.txt", "DukeCSpineSeg_structured/../../evil.txt", "..\\evil.txt", "C:/evil.txt",
])
def test_fetch_cspineseg_refuses_zip_members_outside_the_folder(
    midrc: FakeMidrc, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, unsafe: str
) -> None:
    monkeypatch.setenv("MIDRC_API_KEY", midrc.api_key)
    members = {"DukeCSpineSeg_structured/case.tsv": b"ok", unsafe: b"evil"}
    midrc.files[demo.CSPINESEG_BUNDLES["structured"]] = ("DukeCSpineSeg_structured.zip", zip_bytes(members))
    root = tmp_path / "data" / "cs"
    with pytest.raises(SystemExit, match="unsafe path"):
        fetch_cspineseg(midrc, root, "--bundles", "structured")
    assert [p.name for p in root.iterdir()] == ["DukeCSpineSeg_structured.zip"]  # nothing unzipped, no marker
    assert not list(tmp_path.rglob("*evil.txt"))
