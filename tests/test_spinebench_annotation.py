from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spinebench import annotation  # noqa: E402
from spinebench.annotation import Point  # noqa: E402

# Voxel axis 2 runs superior, 2 mm per voxel, so a level's RAS z is twice its slice index.
AFFINE = np.diag([1.0, 1.0, 2.0, 1.0])
SHAPE = (8, 20, 60)
# label, value, first and last slice along the superior axis; C2 is at the top.
STRUCTURES = [("C2", 1, 50, 57), ("C2-C3", 2, 47, 49), ("C3", 1, 39, 46), ("C3-C4", 2, 36, 38), ("C4", 1, 28, 35)]


def spine(fused: bool = False) -> np.ndarray:
    mask = np.zeros(SHAPE, dtype=np.uint8)
    for label, value, low, high in STRUCTURES:
        mask[2:7, 5:16, low:high + 1] = 1 if fused and label == "C3-C4" else value
    return mask


def true_points() -> list[Point]:
    return [Point(label, (4.0, 10.0, 2.0 * (low + high) / 2)) for label, _, low, high in STRUCTURES]


def write_mrk(path: Path, points: list[tuple[str, tuple[float, float, float]]], system: str = "LPS") -> None:
    controls = [{"id": str(i), "label": label, "position": list(xyz), "positionStatus": "defined"}
                for i, (label, xyz) in enumerate(points)]
    controls.append({"id": "x", "label": "T1", "position": [0, 0, 0], "positionStatus": "undefined"})
    path.write_text(json.dumps({"markups": [{"type": "Fiducial", "coordinateSystem": system, "controlPoints": controls}]}))


def test_template_lists_every_level_unplaced(tmp_path: Path) -> None:
    annotation.write_template(tmp_path / "template.mrk.json")
    data = json.loads((tmp_path / "template.mrk.json").read_text())
    labels = [c["label"] for c in data["markups"][0]["controlPoints"]]
    assert labels[:4] == ["C2", "C2-C3", "C3", "C3-C4"] and labels[-1] == "T3"
    assert {c["positionStatus"] for c in data["markups"][0]["controlPoints"]} == {"undefined"}
    assert annotation.read_points(tmp_path / "template.mrk.json") == []


def test_slicer_lps_points_become_ras_and_voxels(tmp_path: Path) -> None:
    write_mrk(tmp_path / "a.mrk.json", [("C3", (-4.0, -10.0, 85.0))])
    points = annotation.read_points(tmp_path / "a.mrk.json")
    assert points == [Point("C3", (4.0, 10.0, 85.0))]  # the unplaced T1 is skipped
    assert annotation.to_voxel(points[0].ras, AFFINE) == (4, 10, 42)
    (tmp_path / "b.fcsv").write_text("# Markups fiducial file version = 4.11\n# CoordinateSystem = LPS\n"
                                     "# columns = id,x,y,z,ow,ox,oy,oz,vis,sel,lock,label,desc,associatedNodeID\n"
                                     "1,-4,-10,85,0,0,0,1,1,1,0,C3,,\n")
    assert annotation.read_points(tmp_path / "b.fcsv") == [Point("C3", (4.0, 10.0, 85.0))]
    (tmp_path / "c.fcsv").write_text("# CoordinateSystem = RAS\n1,4,10,85,0,0,0,1,1,1,0,C3,,\n")
    assert annotation.read_points(tmp_path / "c.fcsv") == [Point("C3", (4.0, 10.0, 85.0))]


def test_checks_flag_bad_points() -> None:
    good = true_points()
    assert annotation.check_points(good, AFFINE, SHAPE, spine()) == []
    swapped = [Point("C3", good[0].ras), Point("C2", good[2].ras)]
    issues = {(i["label"], i["issue"].split(" (")[0]) for i in annotation.check_points(
        swapped + [Point("C2", good[0].ras), Point("C9", good[1].ras), Point("C4", (4.0, 10.0, 500.0))],
        AFFINE, SHAPE, spine())}
    assert ("C2", "duplicate label") in issues
    assert ("C9", "unknown label") in issues
    assert ("C3", "not below C2") in issues
    assert ("C2-C3", "missing between placed levels") in issues
    assert any(label == "C4" and issue.startswith("outside the image") for label, issue in issues)
    assert ("C3", "on mask value 1, expected 1") not in issues
    on_disc = annotation.check_points([Point("C3", good[1].ras)], AFFINE, SHAPE, spine())
    assert on_disc[0]["issue"] == "on mask value 2, expected 1"


def test_annotator_comparison_finds_off_by_one_shifts() -> None:
    a = true_points()
    by_label = {p.label: p for p in a}
    # b names every level one too low from C3 down, the classic counting error, and places C2 far off.
    b = [Point("C2", (4.0, 10.0, 120.0)), Point("C2-C3", by_label["C2-C3"].ras),
         Point("C4", by_label["C3"].ras), Point("C4-C5", by_label["C3-C4"].ras), Point("C5", by_label["C4"].ras)]
    rows = {r["label"]: r for r in annotation.compare_annotators(a, b)}
    assert rows["C2-C3"]["status"] == "agree"
    assert rows["C2"]["status"] == "position"
    assert rows["C3"]["status"] == "shift" and rows["C3"]["b_label_near_a"] == "C4"
    assert rows["C5"]["status"] == "only_b"
    summary = annotation.agreement_summary(list(rows.values()))
    assert summary["agree"] == 1 and summary["shift"] >= 2
    merged, unresolved = annotation.merge_points(a, b, adjudicated=[by_label["C3"], by_label["C2"]])
    assert {p.label for p in merged} == {"C2", "C2-C3", "C3"}
    assert "C3-C4" in unresolved and "C2" not in unresolved


def test_points_name_the_expert_masks_components() -> None:
    result = annotation.label_reference_components(spine(), true_points(), AFFINE)
    assert sorted(result["levels"]) == ["C2", "C2-C3", "C3", "C3-C4", "C4"]
    assert result["levels"]["C3"].sum() == 5 * 11 * 8
    fused = annotation.label_reference_components(spine(fused=True), true_points(), AFFINE)
    assert fused["fused"][0][0] == ["C3", "C4"]
    assert fused["points_outside"] == ["C3-C4"]  # the disc became bone in the fused block


def test_worklists_differ_by_annotator_and_carry_the_flags() -> None:
    manifest = [{"series_submitter_id": f"S{i}", "image_file": f"case{i}.nii.gz", "role": "test", "practice": ""}
                for i in range(20)] + [{"series_submitter_id": "D1", "image_file": "dev.nii.gz",
                                        "role": "development", "practice": "yes"}]
    first, second = annotation.worklist(manifest, "ha"), annotation.worklist(manifest, "rk")
    assert len(first) == 20 and [r["series_submitter_id"] for r in first] != [r["series_submitter_id"] for r in second]
    assert first == annotation.worklist(manifest, "ha")
    assert set(annotation.FLAGS) <= set(first[0]) and first[0]["points_file"].endswith("_ha.mrk.json")
    assert [r["series_submitter_id"] for r in annotation.worklist(manifest, "ha", role="practice")] == ["D1"]
