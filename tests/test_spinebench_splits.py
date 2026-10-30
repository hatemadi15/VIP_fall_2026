from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spinebench import splits  # noqa: E402

LOCALIZER = next(iter(splits.EXCLUDED_SERIES))
# series: (patient, provenance, gold split, mix split). P1 is the test patient.
EXAMS = {
    "S1": ("P1", "expert", "test", "test"),
    "S2": ("P1", "model", "", ""),    # silver exam of the test patient, outside both files
    "S3": ("P1", "expert", "", ""),   # one of the expert exams outside the files, of the test patient
    "S4": ("P2", "expert", "train", "train"),
    "S5": ("P3", "expert", "val", "val"),
    "S6": ("P4", "model", "", "train"),
    "S7": ("P5", "expert", "", "train"),  # dropped from the gold file by sex balancing
    "S8": ("P6", "model", "", ""),
    LOCALIZER: ("P6", "model", "", ""),
    "S10": ("P2", "model", "", "train"),
}


def write_tsv(path: Path, header: list[str], rows: list[list[str]], delimiter: str = "\t") -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter=delimiter)
        writer.writerow(header)
        writer.writerows(rows)


def make_inputs(root: Path, monkeypatch: pytest.MonkeyPatch, with_patient_ids: bool = True) -> dict[str, Path]:
    data = root / "kaggle"
    (data / "DukeCSpineSeg_structured").mkdir(parents=True)
    fc = root / "fc"
    fc.mkdir()
    name = {s: f"593973-{i:06d}_Study-MR-1_Series-{i}" for i, s in enumerate(EXAMS, start=1)}
    write_tsv(data / splits.PROVENANCE_TABLE, ["mask_file", "image_file", "patient_id", "mask_source"],
              [[f"{name[s]}_SEG.nii.gz", f"{name[s]}.nii.gz", p if with_patient_ids else "", src]
               for s, (p, src, _, _) in EXAMS.items()], delimiter=",")
    annotation_rows = []
    for s in EXAMS:
        annotation_rows += [[f"{name[s]}.nii.gz", s, "Retrospective_auto"], [f"{name[s]}_SEG.nii.gz", s, "Retrospective_auto"]]
    write_tsv(data / "DukeCSpineSeg_structured" / "annotation_file_RSNA_20250321.tsv",
              ["file_name", "mr_series_files.submitter_id", "annotation_method"], annotation_rows)
    write_tsv(data / "DukeCSpineSeg_structured" / "mr_series_RSNA_20250321.tsv", ["submitter_id", "case_ids"],
              [[s, p] for s, (p, *_) in EXAMS.items()])
    header = ["patient_id", "series_submitter_id", "split", "annotation_quality"]
    write_tsv(fc / "split_gold.tsv", header, [[p, s, g, "gold"] for s, (p, _, g, _) in EXAMS.items() if g])
    write_tsv(fc / "split_mix.tsv", header, [[p, s, m, "gold" if src == "expert" else "silver"]
                                             for s, (p, src, _, m) in EXAMS.items() if m])
    monkeypatch.setattr(splits, "FC_SHA256", {n: splits.sha256_file(fc / n) for n in splits.FC_SHA256})
    monkeypatch.setattr(splits, "FC_GOLD_TEST_EXAMS", 1)
    return {"data": data, "fc": fc}


def test_roles_keep_every_exam_of_a_test_patient_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = make_inputs(tmp_path, monkeypatch)
    summary = splits.build(paths["data"], None, None, None, paths["fc"], tmp_path / "cache", tmp_path / "out", practice=2)
    rows = {r["series_submitter_id"]: r for r in splits.read_manifest(tmp_path / "out" / "cspineseg_split_manifest.tsv")}
    assert {s: r["role"] for s, r in rows.items()} == {
        "S1": "test", "S2": "test_patient", "S3": "test_patient", "S4": "development", "S5": "development",
        "S6": "silver", "S7": "development", "S8": "silver", LOCALIZER: "excluded", "S10": "silver",
    }
    assert rows["S2"]["provenance"] == "model-generated"
    assert sum(r["practice"] == "yes" for r in rows.values()) == 2
    assert all(r["role"] == "development" for r in rows.values() if r["practice"] == "yes")
    assert summary["test_patients"] == 1
    assert summary["other_exams_of_test_patients"] == {"expert": 1, "model-generated": 1}
    assert summary["expert_exams_outside_fc_gold"] == 2
    assert summary["expert_exams_outside_fc_gold_of_test_patients"] == 1
    saved = json.loads((tmp_path / "out" / "cspineseg_split_summary.json").read_text())
    assert saved["manifest_sha256"] == splits.sha256_file(tmp_path / "out" / "cspineseg_split_manifest.tsv")
    assert "P1" not in json.dumps(saved) and "S1" not in json.dumps(saved["roles"])


def test_manifest_is_reproducible(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = make_inputs(tmp_path, monkeypatch)
    first = splits.build(paths["data"], None, None, None, paths["fc"], tmp_path / "c", tmp_path / "a", 2)
    second = splits.build(paths["data"], None, None, None, paths["fc"], tmp_path / "c", tmp_path / "b", 2)
    assert first["manifest_sha256"] == second["manifest_sha256"]


def test_patient_ids_fall_back_to_mr_series(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = make_inputs(tmp_path, monkeypatch, with_patient_ids=False)
    splits.build(paths["data"], None, None, None, paths["fc"], tmp_path / "cache", tmp_path / "out", 0)
    rows = {r["series_submitter_id"]: r for r in splits.read_manifest(tmp_path / "out" / "cspineseg_split_manifest.tsv")}
    assert rows["S3"]["role"] == "test_patient" and rows["S3"]["patient_id"] == "P1"


def test_a_pinned_file_with_another_hash_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = make_inputs(tmp_path, monkeypatch)
    with (paths["fc"] / "split_gold.tsv").open("a") as handle:
        handle.write("P9\tS99\ttrain\tgold\n")
    with pytest.raises(SystemExit, match="SHA-256"):
        splits.build(paths["data"], None, None, None, paths["fc"], tmp_path / "cache", tmp_path / "out", 0)


def test_inconsistent_inputs_are_refused() -> None:
    exams = [{"series_submitter_id": "S1", "patient_id": "P1", "image_file": "a", "mask_file": "a_SEG",
              "provenance": "model-generated"}]
    gold = [{"patient_id": "P1", "series_submitter_id": "S1", "split": "test"}]
    with pytest.raises(SystemExit, match="not an expert mask"):
        splits.assign_roles(exams, gold, [], 0)
    with pytest.raises(SystemExit, match="not in the provenance table"):
        splits.assign_roles(exams, [{"patient_id": "P1", "series_submitter_id": "S2", "split": "test"}], [], 0)
    with pytest.raises(SystemExit, match="patient"):
        splits.assign_roles(exams, [], [{"patient_id": "P2", "series_submitter_id": "S1", "split": "train"}], 0)


def test_provenance_and_mr_series_must_agree_on_the_patient() -> None:
    rows = [{"mask_file": "a_SEG.nii.gz", "image_file": "a.nii.gz", "patient_id": "P1", "mask_source": "expert"}]
    with pytest.raises(SystemExit, match="mr_series"):
        splits.read_exams(rows, {"a_SEG": "S1", "a": "S1"}, {"S1": "P2"})


def test_unknown_mask_sources_are_refused() -> None:
    with pytest.raises(SystemExit, match="mask_source"):
        splits.normalized_source("radiologist")
