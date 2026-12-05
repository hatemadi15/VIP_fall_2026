"""The app's findings (spinebench/app/findings.py) on a synthetic spine: each check flags what it should and
nothing else."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spinebench.app import findings, predictors, report  # noqa: E402
from spinebench.app.ui import process  # noqa: E402
from spinebench.labelmaps import B_CLASSES  # noqa: E402

VALUE = {name: value for value, name in enumerate(B_CLASSES)}
LEVELS = ("C2", "C3", "C4", "C5", "C6", "C7", "T1")
BODY_Y, ARCH_Y = (25, 41), (3, 11)  # body 16 mm deep, posterior elements 8 mm thick, a 14 mm canal between
BODY_H, DISC_H, TOP = 14, 5, 134


def layout() -> dict[str, tuple[int, int]]:
    """Each body's and disc's z range (inclusive, in voxels of 1 mm), head to foot."""

    spans, top = {}, TOP
    for upper, lower in zip(LEVELS, LEVELS[1:] + ("",)):
        spans[f"body_{upper}"] = (top - BODY_H + 1, top)
        top -= BODY_H
        if lower:
            spans[f"disc_{upper}-{lower}"] = (top - DISC_H + 1, top)
            top -= DISC_H
    return spans


def spine(tilt: dict[str, float] | None = None, draw=None) -> report.Case:
    """A straight cervical spine in RAS, 1 mm voxels in plane and 3 mm slices, structures on slices 1 to 3. tilt
    raises each named body's anterior end by that many degrees; draw(mask, spans) edits the mask afterwards."""

    mask = np.zeros((5, 60, 140), dtype=np.int16)
    spans = layout()
    for name, (z0, z1) in spans.items():
        level = name.split("_", 1)[1]
        if name.startswith("body"):
            angle = math.radians((tilt or {}).get(level, 0.0))  # the whole body turns about its centre
            cy, cz = (BODY_Y[0] + BODY_Y[1] - 1) / 2, (z0 + z1) / 2
            ys, zs = np.mgrid[0:mask.shape[1], max(0, z0 - 8):min(mask.shape[2], z1 + 9)]
            u = (ys - cy) * math.cos(angle) + (zs - cz) * math.sin(angle)
            v = -(ys - cy) * math.sin(angle) + (zs - cz) * math.cos(angle)
            inside = (np.abs(u) <= (BODY_Y[1] - BODY_Y[0]) / 2 - 0.01) & (np.abs(v) <= BODY_H / 2 - 0.01)
            region = mask[1:4, :, max(0, z0 - 8):min(mask.shape[2], z1 + 9)]
            region[:, inside] = VALUE[name]
            mask[1:4, ARCH_Y[0]:ARCH_Y[1], z0:z1 + 1] = VALUE[f"posterior_{level}"]
        else:
            mask[1:4, BODY_Y[0]:BODY_Y[1], z0:z1 + 1] = VALUE[name]
    if draw:
        draw(mask, spans)
    labels = {value: name for value, name in enumerate(B_CLASSES) if value}
    return report.Case(np.zeros(mask.shape, np.float32), mask, (3.0, 1.0, 1.0), labels, (0.0, 1.0))


def kinds(analysis: findings.Analysis) -> list[tuple[str, str, str]]:
    return [(f.kind, f.level, f.severity) for f in analysis.findings]


def test_a_normal_spine_is_measured_and_nothing_is_flagged() -> None:
    analysis = findings.analyze(spine())
    assert analysis.findings == [] and findings.headline(analysis) == "No issue flagged."
    rows = {row["level"]: row for row in analysis.measurements}
    assert list(rows) == list(LEVELS)
    c4 = rows["C4"]
    for key in ("body_anterior_mm", "body_middle_mm", "body_posterior_mm"):
        assert c4[key] == pytest.approx(BODY_H, abs=1.0)
    assert c4["body_depth_mm"] == pytest.approx(16, abs=1.0)
    assert c4["canal_mm"] == pytest.approx(14, abs=0.5) and c4["torg_pavlov"] == pytest.approx(0.875, abs=0.05)
    assert c4["disc_below"] == "C4-C5" and c4["disc_height_mm"] == pytest.approx(DISC_H, abs=1.0)
    assert c4["disc_bulge_mm"] < 1.5
    assert analysis.alignment["shape"] == "straight" and abs(analysis.alignment["degrees"]) < 2
    assert "What it found" in findings.markdown(analysis)


def test_a_narrowed_disc_is_flagged() -> None:
    def thin(mask, spans):
        z0, z1 = spans["disc_C5-C6"]
        mask[mask == VALUE["disc_C5-C6"]] = 0
        mask[1:4, BODY_Y[0]:BODY_Y[1], z0 + 1:z0 + 3] = VALUE["disc_C5-C6"]  # 2 mm, the others 5

    analysis = findings.analyze(spine(draw=thin))
    assert kinds(analysis) == [("disc height", "C5-C6", findings.POSSIBLE)]
    assert analysis.findings[0].labels == (VALUE["disc_C5-C6"],)
    assert "narrowed" in findings.headline(analysis)


def test_a_wedged_body_is_measured_but_not_graded() -> None:
    def wedge(mask, spans):
        z0, z1 = spans["body_C6"]
        mask[1:4, 36:BODY_Y[1], z1 - 4:z1 + 1] = 0  # the anterior third loses its top 5 mm: 9 against 14

    analysis = findings.analyze(spine(draw=wedge))
    assert analysis.findings == []  # body heights are shown, not graded (findings.py's docstring says why)
    row = next(r for r in analysis.measurements if r["level"] == "C6")
    assert row["body_anterior_mm"] == pytest.approx(9, abs=1.0) and row["body_posterior_mm"] == pytest.approx(14, abs=1.0)


def test_touching_bodies_without_a_disc_read_as_a_possible_fusion() -> None:
    def fuse(mask, spans):
        mask[mask == VALUE["disc_C4-C5"]] = 0
        z0, z1 = spans["disc_C4-C5"]
        mask[1:4, BODY_Y[0]:BODY_Y[1], z0:z1 + 1] = VALUE["body_C5"]  # C5 grows up to C4

    analysis = findings.analyze(spine(draw=fuse))
    assert ("no disc", "C4-C5", findings.POSSIBLE) in kinds(analysis)
    assert "fusion" in next(f.detail for f in analysis.findings if f.kind == "no disc")


def test_an_empty_gap_between_bodies_is_a_problem_with_the_result() -> None:
    analysis = findings.analyze(spine(draw=lambda mask, spans: mask.__setitem__(mask == VALUE["disc_C4-C5"], 0)))
    assert kinds(analysis) == [("no disc", "C4-C5", findings.CHECK)]


def test_a_disc_reaching_behind_the_bodies_is_flagged() -> None:
    def bulge(mask, spans):
        z0, z1 = spans["disc_C5-C6"]
        mask[1:4, 20:BODY_Y[0], z0:z1 + 1] = VALUE["disc_C5-C6"]  # 5 mm behind the bodies' backs

    analysis = findings.analyze(spine(draw=bulge))
    assert kinds(analysis) == [("disc bulge", "C5-C6", findings.POSSIBLE)]
    row = next(r for r in analysis.measurements if r["level"] == "C5")
    assert row["disc_bulge_mm"] == pytest.approx(5, abs=1.0)


def test_a_narrow_canal_is_flagged_by_the_torg_pavlov_ratio() -> None:
    def narrow(mask, spans):
        mask[mask == VALUE["posterior_C5"]] = 0
        z0, z1 = spans["body_C5"]
        mask[1:4, 13:19, z0:z1 + 1] = VALUE["posterior_C5"]  # a 6 mm canal behind a 16 mm body

    analysis = findings.analyze(spine(draw=narrow))
    assert kinds(analysis) == [("canal", "C5", findings.POSSIBLE)]
    assert analysis.findings[0].labels == (VALUE["body_C5"],)


def test_a_reversed_curve_is_kyphosis_and_a_forward_one_lordosis() -> None:
    kyphotic = findings.analyze(spine(tilt={"C3": -10, "C4": -5, "C6": 5, "C7": 10}))
    assert kyphotic.alignment["shape"] == "kyphosis" and kyphotic.alignment["degrees"] < -15
    assert ("alignment", "C3-C7", findings.POSSIBLE) in kinds(kyphotic)
    lordotic = findings.analyze(spine(tilt={"C3": 10, "C4": 5, "C6": -5, "C7": -10}))
    assert lordotic.alignment["shape"] == "lordosis" and lordotic.alignment["degrees"] > 15
    assert not [f for f in lordotic.findings if f.kind == "alignment"]


def test_levels_out_of_order_missing_or_in_pieces_are_problems_with_the_result() -> None:
    def swap(mask, spans):
        c4, c5 = mask == VALUE["body_C4"], mask == VALUE["body_C5"]
        mask[c4], mask[c5] = VALUE["body_C5"], VALUE["body_C4"]

    assert ("levels", "C4-C5", findings.CHECK) in kinds(findings.analyze(spine(draw=swap)))

    def drop(mask, spans):
        for name in ("body_C4", "posterior_C4", "disc_C4-C5"):
            mask[mask == VALUE[name]] = 0

    missing = findings.analyze(spine(draw=drop))
    assert ("levels", "C3-C5", findings.CHECK) in kinds(missing)
    assert "No C4 between C3 and C5" in findings.headline(missing)

    def split(mask, spans):
        mask[1:4, 45:56, 100:111] = VALUE["body_C6"]  # a third of "C6" far from the rest

    assert ("levels", "C6", findings.CHECK) in kinds(findings.analyze(spine(draw=split)))


def test_a_model_without_levels_gets_a_note_not_findings() -> None:
    case = report.Case(np.zeros((3, 10, 10), np.float32), np.ones((3, 10, 10), np.int16), (1.0, 1.0, 1.0),
                       {1: "vertebral_body", 2: "disc"}, (0.0, 1.0))
    analysis = findings.analyze(case)
    assert analysis.findings == [] and "does not name vertebral levels" in findings.headline(analysis)


def test_a_scan_without_posterior_elements_says_the_canal_was_not_measured() -> None:
    def no_arches(mask, spans):
        mask[np.isin(mask, [VALUE[f"posterior_{level}"] for level in LEVELS])] = 0

    analysis = findings.analyze(spine(draw=no_arches))
    assert analysis.findings == [] and "no posterior elements" in findings.markdown(analysis)
    assert all(row["canal_mm"] is None for row in analysis.measurements)


def test_flagged_structures_are_outlined_in_red() -> None:
    case = spine()
    plain = np.asarray(report.render(case, 2, width=300))
    case.highlight = frozenset({VALUE["disc_C5-C6"]})
    marked = np.asarray(report.render(case, 2, width=300))
    red = (marked[..., 0] > 240) & (marked[..., 1] < 60) & (marked[..., 2] < 60)
    assert red.sum() > 50 and not ((plain[..., 0] > 240) & (plain[..., 1] < 60) & (plain[..., 2] < 60)).any()


def test_the_page_and_summary_say_what_it_found(tmp_path: Path) -> None:
    import nibabel as nib

    scan = tmp_path / "scan.nii.gz"
    volume = np.random.default_rng(0).normal(100, 20, (12, 64, 80)).astype(np.float32)
    nib.save(nib.Nifti1Image(volume, np.diag([3.5, 0.6, 0.6, 1.0])), str(scan))
    result = process(predictors.StubPredictor(), scan, tmp_path / "work")
    summary = json.loads(result["files"][1].read_text())
    assert summary["headline"] == "No issue flagged." and summary["findings"] == []
    assert [row["level"] for row in summary["measurements"]] == ["C2", "C3", "C4", "C5", "C6", "C7"]
    assert "Checked, on the cervical spine" in findings.markdown(result["analysis"])


def test_the_kaggle_check_counts_findings_on_predicted_masks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                            capsys: pytest.CaptureFixture) -> None:
    import nibabel as nib

    from spinebench import kaggle

    folder = tmp_path / "input" / "b-collect" / "predictions" / "spinebench-b-oof" / "cspineseg"
    folder.mkdir(parents=True)

    def thin(mask, spans):
        z0, _ = spans["disc_C5-C6"]
        mask[mask == VALUE["disc_C5-C6"]] = 0
        mask[1:4, BODY_Y[0]:BODY_Y[1], z0 + 1:z0 + 3] = VALUE["disc_C5-C6"]

    for name, case in (("exam_a", spine()), ("exam_b", spine(draw=thin))):
        nib.save(nib.Nifti1Image(case.mask, np.diag([3.0, 1.0, 1.0, 1.0])), str(folder / f"{name}.nii.gz"))
    monkeypatch.setattr(kaggle, "INPUT", tmp_path / "input")
    monkeypatch.setattr(kaggle, "WORKING", tmp_path / "working")
    kaggle.stage_findings_check(workers=1)
    printed = capsys.readouterr().out
    assert "findings on 2 cspineseg exams: no issue flagged on 1; a possible finding on 1" in printed
    assert "disc height 1 (50 %)" in printed and "exam_" not in printed  # counts only: no exam names in the log
    assert (tmp_path / "working" / "findings_check" / "exams.csv").read_text().count("exam_") == 2
