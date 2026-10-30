from __future__ import annotations

import csv
import sys
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spinebench import annotation, evaluate, labelmaps, tools  # noqa: E402
from spinebench.annotation import Point, write_points  # noqa: E402
from spinebench.labelmaps import LabelMap, Structure  # noqa: E402

AFFINE = np.diag([1.0, 1.0, 2.0, 1.0])
SHAPE = (8, 30, 60)
LEVELS = [("C2", 1, 50, 57), ("C2-C3", 2, 47, 49), ("C3", 1, 39, 46), ("C3-C4", 2, 36, 38), ("C4", 1, 28, 35)]


def reference() -> np.ndarray:
    mask = np.zeros(SHAPE, np.uint8)
    for _, value, low, high in LEVELS:
        mask[2:7, 15:26, low:high + 1] = value
    return mask


def manifest_rows(n: int = 2, role: str = "test") -> list[dict[str, str]]:
    rows = []
    for i in range(1, n + 1):
        stem = f"593973-{i:06d}_Study-MR-1_Series-{i}"
        rows.append({"series_submitter_id": f"S{i}", "patient_id": f"P{i}", "image_file": f"{stem}.nii.gz",
                     "mask_file": f"{stem}_SEG.nii.gz", "provenance": "expert", "role": role,
                     "fc_gold_split": "", "fc_mix_split": "", "practice": ""})
    return rows


def kaggle_copy(root: Path, rows: list[dict[str, str]], image: np.ndarray | None = None) -> None:
    for row in rows:
        stem = row["image_file"].split(".nii")[0]
        (root / "DukeCSpineSeg_annotation").mkdir(parents=True, exist_ok=True)
        (root / "DukeCSpineSeg_segmentation").mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(reference() if image is None else image, AFFINE),
                 str(root / "DukeCSpineSeg_annotation" / f"{stem}.nii"))
        nib.save(nib.Nifti1Image(reference(), AFFINE), str(root / "DukeCSpineSeg_segmentation" / f"{stem}_SEG.nii"))


def copy_tool(write_output: bool = True) -> tools.Tool:
    """A stand-in tool that copies its input image to seg.nii.gz, the way TotalSegmentator writes one file."""

    script = "import shutil, sys; shutil.copy(sys.argv[1], sys.argv[2])" if write_output else "pass"
    return tools.Tool("copy", "", (sys.executable, "-c", script, "{input}", "{work}/seg.nii.gz"),
                      {"": "seg.nii.gz"}, known={"": frozenset({0, 1})})


def test_runner_names_outputs_resumes_and_flags_unknown_values(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(tools.TOOL_RUNS, "copy", copy_tool())
    rows = manifest_rows(3)
    kaggle_copy(tmp_path / "data", rows)
    out = tmp_path / "predictions"
    assert tools.run_tool("copy", rows, tmp_path / "data", out, limit=2) == {
        "ok": 2, "failed": 0, "done_before": 0, "not_started": 1}
    assert tools.run_tool("copy", rows, tmp_path / "data", out) == {"ok": 1, "failed": 0, "done_before": 2, "not_started": 0}
    assert tools.run_tool("copy", rows, tmp_path / "data", tmp_path / "late", stop_at=1.0)["not_started"] == 3
    assert sorted(p.name for p in out.glob("*.nii.gz")) == sorted(f"{r['image_file']}" for r in rows)
    log = list(csv.DictReader((out / "run_log.csv").open()))
    assert [r["status"] for r in log] == ["ok", "ok", "ok"]
    assert log[0]["values"] == "main:0 1 2" and log[0]["unknown_values"] == "main:2"  # 2 is not in the known set


def test_runner_reports_a_tool_that_writes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(tools.TOOL_RUNS, "silent", copy_tool(write_output=False))
    rows = manifest_rows(1)
    kaggle_copy(tmp_path / "data", rows)
    counts = tools.run_tool("silent", rows, tmp_path / "data", tmp_path / "out")
    assert counts["failed"] == 1
    log = list(csv.DictReader((tmp_path / "out" / "run_log.csv").open()))
    assert log[0]["status"] == "failed" and "no output" in log[0]["message"]


def test_every_registered_tool_has_a_label_map() -> None:
    assert set(tools.TOOL_RUNS) <= set(labelmaps.TOOLS)
    assert tools.ordered_exams(manifest_rows(2, "development") + manifest_rows(1, "test"))[0]["role"] == "test"


def whole_vertebra_output() -> tuple[np.ndarray, LabelMap]:
    labels = np.zeros(SHAPE, np.uint16)
    entries = {200: Structure("canal")}
    for index, (level, value, low, high) in enumerate(LEVELS):
        code = 10 + index
        if value == 1:
            labels[2:7, 3:26, low:high + 1] = code  # whole vertebra: body (A 15-25) plus arch (A 3-10)
            entries[code] = Structure("vertebra", level)
        else:
            labels[2:7, 15:26, low:high + 1] = code
            entries[code] = Structure("disc", level)
    labels[3:6, 11:15, 28:58] = 200
    return labels, LabelMap("toy-vertebra", entries, "test")


def test_tuning_finds_the_margin_that_reproduces_the_body_mask(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    labels, labelmap = whole_vertebra_output()
    monkeypatch.setitem(labelmaps.TOOLS, "toy-vertebra", labelmap)
    rows = manifest_rows(2, "development")
    kaggle_copy(tmp_path / "data", rows)
    (tmp_path / "pred").mkdir()
    for row in rows:
        nib.save(nib.Nifti1Image(labels, AFFINE), str(tmp_path / "pred" / row["image_file"]))
    result = evaluate.tune_body_rule("toy-vertebra", rows, tmp_path / "data", tmp_path / "pred", margins=(-1.0, 0.0, 1.0))
    assert result["parameter"] == "margin_mm" and result["best"] == 0.0
    by_margin = {r["margin_mm"]: r["mean_body_dice"] for r in result["results"]}
    assert by_margin[0.0] == 1.0 and by_margin[-1.0] < 1.0 and by_margin[1.0] < 1.0
    assert evaluate.tune_body_rule("vibesegmentator", rows, tmp_path / "data", tmp_path / "pred")["best"] is None


def test_annotation_bundle_holds_images_but_no_masks(tmp_path: Path) -> None:
    rows = manifest_rows(2)
    kaggle_copy(tmp_path / "data", rows)
    summary = annotation.package(rows, tmp_path / "data", "ha", "test", tmp_path / "bundle.zip")
    assert summary["exams"] == 2 and not summary["missing"]
    names = zipfile.ZipFile(tmp_path / "bundle.zip").namelist()
    assert "worklist_ha_test.csv" in names and "level_points_template.mrk.json" in names and "README.txt" in names
    assert sorted(n for n in names if n.startswith("images/")) == sorted(f"images/{r['image_file']}" for r in rows)
    assert not any("_SEG" in n for n in names)


def test_review_and_finalize_across_exams(tmp_path: Path) -> None:
    rows = manifest_rows(2)
    kaggle_copy(tmp_path / "data", rows)
    truth = [Point(level, (4.0, 20.0, float(low + high))) for level, _, low, high in LEVELS]
    shifted = [Point(level, p.ras) for level, p in zip(["C3", "C3-C4", "C4", "C4-C5", "C5"], truth)]
    stems = [r["image_file"].split(".nii")[0] for r in rows]
    points = tmp_path / "points"
    write_points(points / "ha" / f"{stems[0]}_ha.mrk.json", truth)
    write_points(points / "rk" / f"{stems[0]}_rk.mrk.json", truth)
    write_points(points / "ha" / f"{stems[1]}_ha.mrk.json", truth)
    write_points(points / "rk" / f"{stems[1]}_rk.mrk.json", shifted)  # counted one level low throughout
    tables = annotation.review(rows, tmp_path / "data", points, ["ha", "rk"])
    assert [a["agree"] for a in tables["agreement"]] == [5, 0]
    assert {r["stem"] for r in tables["adjudication"]} == {stems[1]}
    assert not [i for i in tables["issues"] if i["severity"] == "error"]
    still_open = annotation.finalize(rows, points, ["ha", "rk"], tmp_path / "final")
    assert [r["stem"] for r in still_open] == [stems[1]] and (tmp_path / "final" / f"{stems[0]}_final.mrk.json").exists()
    # The third member places the levels that exist; leaving no file for rk's extra labels is not enough ...
    write_points(points / "adj" / f"{stems[1]}_adj.mrk.json", truth)
    assert annotation.finalize(rows, points, ["ha", "rk"], tmp_path / "final")[0]["labels"] == "C4-C5 C5"
    # ... rejecting them takes leaving them unplaced, as the Slicer template does for every label not placed.
    write_points(points / "adj" / f"{stems[1]}_adj.mrk.json", truth, unplaced=["C4-C5", "C5"])
    assert annotation.finalize(rows, points, ["ha", "rk"], tmp_path / "final") == []
    assert len(annotation.read_points(tmp_path / "final" / f"{stems[1]}_final.mrk.json")) == 5


def test_practice_exams_are_the_marked_development_exams() -> None:
    rows = manifest_rows(3, "development")
    rows[1]["practice"] = "yes"
    assert [r["series_submitter_id"] for r in annotation.exams_for(rows, "practice")] == ["S2"]
    assert len(annotation.exams_for(rows, "development")) == 3 and annotation.exams_for(rows, "test") == []


def test_runs_on_two_gpus_download_once_then_alternate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    script = ("import os, shutil, sys; shutil.copy(sys.argv[1], sys.argv[2]); "
              "open(sys.argv[3], 'a').write(os.environ.get('CUDA_VISIBLE_DEVICES', '-') + '\\n')")
    monkeypatch.setitem(tools.TOOL_RUNS, "copy", tools.Tool(
        "copy", "", (sys.executable, "-c", script, "{input}", "{work}/seg.nii.gz", str(tmp_path / "gpus.txt")),
        {"": "seg.nii.gz"}, known={"": frozenset({0, 1, 2})}))
    rows = manifest_rows(5)
    kaggle_copy(tmp_path / "data", rows)
    out = tmp_path / "predictions"
    assert tools.run_tool("copy", rows[:1], tmp_path / "data", out) == {"ok": 1, "failed": 0, "done_before": 0, "not_started": 0}
    (tmp_path / "gpus.txt").unlink()
    counts = tools.run_tool_on_gpus("copy", rows, tmp_path / "data", out, gpus=2)
    assert counts == {"ok": 4, "failed": 0, "done_before": 1, "not_started": 0}
    # The first exam still to do runs alone on GPU 0; the other three alternate, GPU 0 taking the first and third.
    assert sorted((tmp_path / "gpus.txt").read_text().split()) == ["0", "0", "0", "1"]
    log = list(csv.DictReader((out / "run_log.csv").open()))
    assert len(log) == 5 and {r["status"] for r in log} == {"ok"} and len({r["stem"] for r in log}) == 5
    assert tools.run_tool_on_gpus("copy", rows, tmp_path / "data", out, gpus=2)["done_before"] == 5
