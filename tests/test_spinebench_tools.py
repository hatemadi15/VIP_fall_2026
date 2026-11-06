from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spinebench import evaluate, labelmaps  # noqa: E402
from spinebench.annotation import Point, write_points  # noqa: E402
from spinebench.levels import is_disc, is_vertebra  # noqa: E402

AFFINE = np.diag([1.0, 1.0, 2.0, 1.0])


def test_every_level_name_in_every_map_is_valid_for_its_kind() -> None:
    for labelmap in [*labelmaps.TOOLS.values(), *labelmaps.DATASETS.values()]:
        for value, structure in labelmap.labels.items():
            if structure.level is None:
                continue
            valid = is_disc(structure.level) if structure.kind == "disc" else is_vertebra(structure.level)
            assert valid, (labelmap.name, value, structure)


def test_known_values_of_the_pinned_tools() -> None:
    assert labelmaps.TOTALSPINESEG.labels[12] == labelmaps.Structure("vertebra", "C2")
    assert labelmaps.TOTALSPINESEG.labels[63] == labelmaps.Structure("disc", "C2-C3")
    assert labelmaps.TOTALSPINESEG.labels[71] == labelmaps.Structure("disc", "C7-T1")
    assert labelmaps.TOTALSEGMENTATOR_VERTEBRAE_MR.labels[24] == labelmaps.Structure("vertebra", "C2")
    assert labelmaps.SPINEPS.labels[107] == labelmaps.Structure("disc", "C7-T1")
    assert labelmaps.WHOLE_SPINE.labels[40] == labelmaps.Structure("vertebra", "C2")
    assert labelmaps.WHOLE_SPINE.labels[224] == labelmaps.Structure("disc", "C2-C3")
    assert labelmaps.SPIDER.relative_levels and not labelmaps.SPIDER.has_levels()
    assert not labelmaps.VIBESEGMENTATOR.has_levels() and labelmaps.TOTALSPINESEG.has_levels()


def test_spineps_masks_fold_into_bodies_posterior_elements_and_discs() -> None:
    instance = np.zeros((4, 20, 20), np.uint16)
    semantic = np.zeros_like(instance)
    instance[:, 10:18, 10:16], semantic[:, 10:18, 10:16] = 3, 49   # C3 body
    instance[:, 2:6, 10:16], semantic[:, 2:6, 10:16] = 3, 41       # C3 arch
    instance[:, 10:18, 7:9], semantic[:, 10:18, 7:9] = 103, 100    # C3-C4 disc
    instance[:, 10:18, 9], semantic[:, 10:18, 9] = 203, 53         # C3's inferior endplate
    semantic[:, 7:9, 2:18] = 61                                     # canal
    combined = labelmaps.combine_spineps(instance, semantic)
    assert labelmaps.SPINEPS.labels[int(combined[0, 12, 12])] == labelmaps.Structure("body", "C3")
    assert labelmaps.SPINEPS.labels[int(combined[0, 3, 12])] == labelmaps.Structure("posterior", "C3")
    assert int(combined[0, 12, 9]) == 103  # the endplate joins its disc, as in CSpineSeg's protocol
    assert int(labelmaps.combine_spineps(instance, semantic, "background")[0, 12, 9]) == 0
    cspine = labelmaps.to_cspineseg(combined, labelmaps.SPINEPS, AFFINE)
    assert cspine[0, 12, 12] == 1 and cspine[0, 3, 12] == 0 and cspine[0, 12, 9] == 2


def test_spineps_discs_without_a_level_score_as_discs_without_one() -> None:
    from spinebench import tools
    from spinebench.annotation import Point

    instance = np.zeros((4, 20, 20), np.uint16)
    semantic = np.zeros_like(instance)
    instance[:, 2:4, 10:16], semantic[:, 2:4, 10:16] = 101, 100      # a disc above C2's body, numbered "below C1"
    instance[:, 12:14, 10:16], semantic[:, 12:14, 10:16] = 225, 62   # an endplate beside a vertebra named L6
    instance[:, 16:18, 10:16], semantic[:, 16:18, 10:16] = 226, 62   # and one beside a vertebra named S1
    combined = labelmaps.combine_spineps(instance, semantic)
    for voxel in ((0, 3, 12), (0, 13, 12), (0, 17, 12)):
        assert labelmaps.SPINEPS.labels[int(combined[voxel])] == labelmaps.Structure("disc")
    dropped = labelmaps.combine_spineps(instance, semantic, "background")
    assert int(dropped[0, 3, 12]) == 101 and int(dropped[0, 13, 12]) == 0 and int(dropped[0, 17, 12]) == 0
    cspine = labelmaps.to_cspineseg(combined, labelmaps.SPINEPS, AFFINE)
    assert cspine[0, 3, 12] == 2 and cspine[0, 13, 12] == 2
    rows = evaluate.identify_levels([Point("C2-C3", (0.0, 3.0, 24.0))], combined, labelmaps.SPINEPS, AFFINE)
    assert rows[0]["outcome"] == "no level"
    # Every value SPINEPS wrote on CSpineSeg's 490 exams (Kaggle, 2026-11-06) is now in its map.
    written = {0, *range(2, 27), *range(101, 125), *range(202, 227)}
    assert written <= tools.TOOL_RUNS["spineps"].known[""]


def test_the_cord_stands_in_for_the_canal_when_a_tool_has_no_canal() -> None:
    labels = np.zeros((4, 30, 10), np.uint8)
    labels[:, 3:26, 2:8] = 19   # total_mr's single vertebra class: body (A 15-25) and arch (A 3-10)
    labels[:, 12:14, :] = 21    # its cord
    cspine = labelmaps.to_cspineseg(labels, labelmaps.TOTALSEGMENTATOR_TOTAL_MR, AFFINE, margin_mm=1.0)
    assert (cspine[:, 15:26, 2:8] == 1).all() and not cspine[:, 3:14].any()


def test_level_identification_with_totalspineseg_values() -> None:
    labels = np.zeros((4, 20, 20), np.uint8)
    labels[:, 10:18, 10:16] = 13  # C3
    labels[:, 10:18, 7:10] = 64   # C3-C4
    rows = evaluate.identify_levels([Point("C3", (1.0, 14.0, 26.0)), Point("C3-C4", (1.0, 14.0, 16.0)),
                                     Point("C4", (1.0, 14.0, 26.0))], labels, labelmaps.TOTALSPINESEG, AFFINE)
    assert [r["outcome"] for r in rows] == ["correct", "correct", "wrong level"]
    assert rows[2]["offset"] == -1.0


def run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", "spinebench", *args], cwd=ROOT, capture_output=True, text=True)


def test_evaluate_summarize_and_compare_from_the_command_line(tmp_path: Path) -> None:
    stem = "593973-000001_Study-MR-1_Series-2"
    reference = np.zeros((8, 30, 60), np.uint8)
    for value, low, high in ((1, 50, 57), (2, 47, 49), (1, 39, 46), (2, 36, 38), (1, 28, 35)):
        reference[2:7, 15:26, low:high + 1] = value
    data = tmp_path / "kaggle" / "DukeCSpineSeg_segmentation"
    data.mkdir(parents=True)
    nib.save(nib.Nifti1Image(reference, AFFINE), str(data / f"{stem}_SEG.nii"))
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    nib.save(nib.Nifti1Image(reference, AFFINE), str(predictions / f"{stem}.nii.gz"))
    points = tmp_path / "points"
    write_points(points / f"{stem}_final.mrk.json",
                 [Point(n, (4.0, 20.0, float(lo + hi))) for n, lo, hi in
                  (("C2", 50, 57), ("C2-C3", 47, 49), ("C3", 39, 46), ("C3-C4", 36, 38), ("C4", 28, 35))])
    manifest = tmp_path / "manifest.tsv"
    with manifest.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["series_submitter_id", "patient_id", "image_file", "mask_file", "provenance", "role",
                         "fc_gold_split", "fc_mix_split", "practice"])
        writer.writerow(["S1", "P1", f"{stem}.nii.gz", f"{stem}_SEG.nii.gz", "expert", "test", "test", "test", ""])
    result = run("evaluate", "--tool", "cspineseg", "--manifest", str(manifest), "--data-root", str(tmp_path / "kaggle"),
                 "--predictions", str(predictions), "--points", str(points), "--out", str(tmp_path / "results"))
    assert result.returncode == 0, result.stderr
    exams = list(csv.DictReader((tmp_path / "results" / "exams.csv").open()))
    assert exams[0]["macro_dice"] == "1.0" and exams[0]["level_accuracy"] == "1.0"
    assert exams[0]["levels_from"] == "counted from C2" and exams[0]["resampled"] == "False"
    assert len(list(csv.DictReader((tmp_path / "results" / "points.csv").open()))) == 5
    summary = run("summarize", str(tmp_path / "results"))
    assert summary.returncode == 0 and "macro_dice" in summary.stdout
    compared = run("compare", "--new", str(tmp_path / "results"), "--test", f"{tmp_path / 'results'}:macro_dice:0.01",
                   "--test", f"{tmp_path / 'results'}:all_levels_correct")
    assert compared.returncode == 0, compared.stderr
    rows = list(csv.DictReader(compared.stdout.splitlines()))
    assert rows[0]["noninferior"] == "True" and rows[1]["test"] == "exact McNemar"
    assert float(rows[0]["p_holm"]) >= float(rows[0]["p"])
    bad = run("evaluate", "--tool", "nope", "--manifest", str(manifest), "--data-root", ".", "--predictions", ".",
              "--out", str(tmp_path / "x"))
    assert bad.returncode != 0 and "Unknown --tool" in bad.stderr
