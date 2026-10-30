"""Level points for the 76 test exams (Section 5.5 of the paper-direction plan).

Two trained team members place one point per vertebral body (C2 to the last annotated body) and one per disc
(C2-C3 to the last annotated disc) in 3D Slicer, blinded to tool outputs and to each other. A third member
adjudicates. This module writes the Slicer template and the worklists, reads the saved points, checks them,
compares the two annotators, merges them after adjudication, and uses the points to give the expert mask's
connected components level names.

Coordinates: Slicer saves points in LPS millimetres; NIfTI affines map voxels to RAS. Points are held in RAS
here, and to_voxel converts them to the image's voxel indices.
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage

from .levels import CERVICAL_BODIES, CERVICAL_DISCS, is_disc, is_vertebra, level_kind, level_rank

SLICER_SCHEMA = ("https://raw.githubusercontent.com/slicer/slicer/master/Modules/Loadable/Markups/Resources/"
                 "Schema/markups-schema-v1.0.3.json#")
FLAGS = ("fusion", "hardware", "fov_ends_above_T1", "postoperative", "not_assessable")
AGREEMENT_TOLERANCE_MM = 5.0


@dataclass(frozen=True)
class Point:
    label: str
    ras: tuple[float, float, float]


def template_labels() -> list[str]:
    """C2, C2-C3, C3, ... T3 in craniocaudal order: CSpineSeg's masks start at C2 and often reach T1-T3."""

    return sorted([*CERVICAL_BODIES, *CERVICAL_DISCS], key=level_rank)


def _write_markups(path: Path, controls: list[tuple[str, list[float], str]]) -> None:
    """Write (label, LPS position, positionStatus) control points as a Slicer .mrk.json point list."""

    points = [{
        "id": str(i + 1), "label": label, "description": "", "associatedNodeID": "",
        "position": position, "orientation": [-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0],
        "selected": True, "locked": False, "visibility": True, "positionStatus": status,
    } for i, (label, position, status) in enumerate(controls)]
    markup = {
        "type": "Fiducial", "coordinateSystem": "LPS", "coordinateUnits": "mm", "locked": False,
        "fixedNumberOfControlPoints": False, "labelFormat": "%N-%d", "lastUsedControlPointNumber": len(points),
        "controlPoints": points, "measurements": [],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"@schema": SLICER_SCHEMA, "markups": [markup]}, indent=2) + "\n", encoding="utf-8")


def write_template(path: Path, labels: list[str] | None = None) -> None:
    """A Slicer point list with every label present but unplaced, so annotators place them one by one and
    leave the levels the exam does not show unplaced."""

    _write_markups(path, [(label, [0.0, 0.0, 0.0], "undefined") for label in labels or template_labels()])


def write_points(path: Path, points: list[Point], unplaced: list[str] | tuple[str, ...] = ()) -> None:
    """Placed points (RAS) as a Slicer point list, for example the adjudicated set, to reopen in Slicer, with
    any unplaced labels listed after them."""

    _write_markups(path, [(p.label, [-p.ras[0], -p.ras[1], p.ras[2]], "defined") for p in points]
                   + [(label, [0.0, 0.0, 0.0], "undefined") for label in unplaced])


def read_points(path: Path) -> list[Point]:
    """Placed points from a Slicer .mrk.json or .fcsv file, in RAS millimetres. Unplaced points are skipped."""

    if path.name.endswith(".fcsv"):
        return _read_fcsv(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    points: list[Point] = []
    for markup in data.get("markups", []):
        lps = markup.get("coordinateSystem", "LPS").upper() == "LPS"
        for control in markup.get("controlPoints", []):
            if control.get("positionStatus", "defined") != "defined":
                continue
            x, y, z = (float(v) for v in control["position"])
            points.append(Point(control.get("label", "").strip(), (-x, -y, z) if lps else (x, y, z)))
    return points


def read_unplaced(path: Path) -> set[str]:
    """Labels a Slicer .mrk.json file lists but leaves unplaced. In the adjudicator's file, a disputed label
    left unplaced means it was rejected."""

    if not path.name.endswith(".mrk.json"):
        return set()
    data = json.loads(path.read_text(encoding="utf-8"))
    return {control.get("label", "").strip() for markup in data.get("markups", [])
            for control in markup.get("controlPoints", []) if control.get("positionStatus", "defined") != "defined"}


def _read_fcsv(path: Path) -> list[Point]:
    lps = False
    points: list[Point] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            if "CoordinateSystem" in line:
                value = line.split("=", 1)[1].strip().upper()
                lps = value in ("LPS", "1")
            continue
        fields = next(csv.reader([line]))
        if len(fields) < 12:
            continue
        x, y, z = (float(v) for v in fields[1:4])
        points.append(Point(fields[11].strip(), (-x, -y, z) if lps else (x, y, z)))
    return points


def to_voxel(ras: tuple[float, float, float], affine: np.ndarray) -> tuple[int, int, int]:
    """Nearest voxel index of a RAS point in an image with this affine."""

    ijk = np.linalg.solve(np.asarray(affine, dtype=float), np.append(np.asarray(ras, dtype=float), 1.0))[:3]
    return tuple(int(v) for v in np.rint(ijk))


def check_points(points: list[Point], affine: np.ndarray | None = None, shape: tuple[int, ...] | None = None,
                 reference: np.ndarray | None = None) -> list[dict[str, str]]:
    """Problems with one annotator's points for one exam, each {"severity", "label", "issue"}.

    Errors: an unknown label, a duplicate label, a point outside the image.
    Warnings: a level placed below the next level down, a gap between placed levels, and, given CSpineSeg's
    reference mask, a body point outside a body or a disc point outside a disc."""

    issues: list[dict[str, str]] = []

    def add(severity: str, label: str, issue: str) -> None:
        issues.append({"severity": severity, "label": label, "issue": issue})

    seen: set[str] = set()
    valid: list[Point] = []
    for point in points:
        if not (is_vertebra(point.label) or is_disc(point.label)):
            add("error", point.label, "unknown label")
        elif point.label in seen:
            add("error", point.label, "duplicate label")
        else:
            seen.add(point.label)
            valid.append(point)
    ordered = sorted(valid, key=lambda p: level_rank(p.label))
    for upper, lower in zip(ordered, ordered[1:]):
        if lower.ras[2] >= upper.ras[2]:
            add("warning", lower.label, f"not below {upper.label} (superior coordinate)")
    placed = {p.label for p in ordered}
    if ordered:
        expected = [label for label in sorted([*CERVICAL_BODIES, *CERVICAL_DISCS], key=level_rank)
                    if level_rank(ordered[0].label) < level_rank(label) < level_rank(ordered[-1].label)]
        for label in expected:
            if label not in placed:
                add("warning", label, "missing between placed levels")
    if affine is not None and shape is not None:
        for point in ordered:
            voxel = to_voxel(point.ras, affine)
            if any(v < 0 or v >= n for v, n in zip(voxel, shape)):
                add("error", point.label, f"outside the image at voxel {voxel}")
                continue
            if reference is not None:
                value = int(reference[voxel])
                wanted = 1 if level_kind(point.label) == "body" else 2
                if value != wanted:
                    add("warning", point.label, f"on mask value {value}, expected {wanted}")
    return issues


def compare_annotators(a: list[Point], b: list[Point], tolerance_mm: float = AGREEMENT_TOLERANCE_MM) -> list[dict]:
    """One row per label placed by either annotator, with status:
    agree (same label within the tolerance), position (same label, farther apart), shift (a's point has a
    different label of b's within the tolerance, the off-by-one error that matters most), only_a or only_b."""

    by_a, by_b = {p.label: p for p in a}, {p.label: p for p in b}
    rows: list[dict] = []
    for label in sorted(by_a.keys() | by_b.keys(), key=lambda name: (level_rank(name) if is_vertebra(name) or is_disc(name) else 1e9, name)):
        pa, pb = by_a.get(label), by_b.get(label)
        row: dict = {"label": label, "a_ras": pa.ras if pa else None, "b_ras": pb.ras if pb else None,
                     "distance_mm": None, "b_label_near_a": None}
        if pa and pb:
            row["distance_mm"] = float(np.linalg.norm(np.subtract(pa.ras, pb.ras)))
            row["status"] = "agree" if row["distance_mm"] <= tolerance_mm else "position"
        else:
            row["status"] = "only_a" if pa else "only_b"
        if pa and row["status"] != "agree":
            near = [(float(np.linalg.norm(np.subtract(pa.ras, q.ras))), q.label) for q in b if q.label != label]
            near = [item for item in near if item[0] <= tolerance_mm]
            if near:
                row["b_label_near_a"] = min(near)[1]
                row["status"] = "shift"
        rows.append(row)
    return rows


def agreement_summary(rows: list[dict]) -> dict[str, float]:
    distances = [r["distance_mm"] for r in rows if r["distance_mm"] is not None]
    counts = {status: sum(r["status"] == status for r in rows)
              for status in ("agree", "position", "shift", "only_a", "only_b")}
    return {"labels": len(rows), **counts,
            "median_distance_mm": float(np.median(distances)) if distances else float("nan"),
            "p95_distance_mm": float(np.percentile(distances, 95)) if distances else float("nan")}


def merge_points(a: list[Point], b: list[Point], adjudicated: list[Point] | None = None,
                 tolerance_mm: float = AGREEMENT_TOLERANCE_MM,
                 rejected: set[str] | None = None) -> tuple[list[Point], list[str]]:
    """Final points: the mean of the two annotators where they agree, the adjudicator's point for every
    other label, and the adjudicator's points take precedence everywhere. A disputed label the adjudicator
    rejected (left unplaced in their file) is dropped. Returns the points and the labels still unresolved
    because they disagree and no adjudication covers them."""

    by_a, by_b = {p.label: p for p in a}, {p.label: p for p in b}
    final = {p.label: p for p in adjudicated or []}
    unresolved: list[str] = []
    for row in compare_annotators(a, b, tolerance_mm):
        label = row["label"]
        if label in final:
            continue
        if row["status"] == "agree":
            final[label] = Point(label, tuple(float(v) for v in np.mean([by_a[label].ras, by_b[label].ras], axis=0)))
        elif label not in (rejected or set()):
            unresolved.append(label)
    return sorted(final.values(), key=lambda p: level_rank(p.label)), unresolved


def label_reference_components(reference: np.ndarray, points: list[Point], affine: np.ndarray) -> dict:
    """Give CSpineSeg's level-less expert mask level names from the adjudicated points.

    Each connected component of the body (1) and disc (2) labels takes the level of the one point of the
    matching kind inside it. Returns:
    - "levels": {level: boolean mask} for components with exactly one point;
    - "fused": [(levels, boolean mask)] for components holding several points, such as fused bodies;
    - "unlabelled": the number of components with no point, usually partial levels at the field's edge;
    - "points_outside": labels whose point sits on no component of its kind."""

    structure = ndimage.generate_binary_structure(3, 1)
    result: dict = {"levels": {}, "fused": [], "unlabelled": 0, "points_outside": []}
    for value, kind in ((1, "body"), (2, "disc")):
        components, count = ndimage.label(reference == value, structure=structure)
        owners: dict[int, list[str]] = {}
        for point in points:
            if level_kind(point.label) != kind:
                continue
            voxel = to_voxel(point.ras, affine)
            inside = all(0 <= v < n for v, n in zip(voxel, reference.shape))
            component = int(components[voxel]) if inside else 0
            if component == 0:
                result["points_outside"].append(point.label)
            else:
                owners.setdefault(component, []).append(point.label)
        for component in range(1, count + 1):
            labels = sorted(owners.get(component, []), key=level_rank)
            mask = components == component
            if len(labels) == 1:
                result["levels"][labels[0]] = mask
            elif labels:
                result["fused"].append((labels, mask))
            else:
                result["unlabelled"] += 1
    return result


def worklist(manifest_rows: list[dict[str, str]], annotator: str, role: str = "test") -> list[dict[str, str]]:
    """The exams one annotator labels, in an order fixed by a hash of the annotator's name, so the two
    annotators see the exams in different, reproducible orders. Includes the flag columns to fill in."""

    rows = sorted(exams_for(manifest_rows, role),
                  key=lambda r: hashlib.sha256(f"{annotator}:{r['series_submitter_id']}".encode()).hexdigest())
    return [{"order": str(i + 1), "annotator": annotator, "series_submitter_id": r["series_submitter_id"],
             "nifti_file": r["image_file"], "points_file": f"{Path(r['image_file']).name.split('.nii')[0]}_{annotator}.mrk.json",
             **{flag: "" for flag in FLAGS}, "notes": ""} for i, r in enumerate(rows)]


# --- Batch steps over all exams of a role, for running on Kaggle (docs/kaggle_runbook.md) ---------------------

def index_points(folder: Path) -> dict[str, Path]:
    """File name -> path for every Slicer points file under folder."""

    return {p.name: p for p in sorted(Path(folder).rglob("*")) if p.name.endswith((".mrk.json", ".fcsv"))}


def _points_file(index: dict[str, Path], stem: str, who: str) -> Path | None:
    return index.get(f"{stem}_{who}.mrk.json") or index.get(f"{stem}_{who}.fcsv")


def exams_for(manifest_rows: list[dict[str, str]], role: str) -> list[dict[str, str]]:
    """The exams of a manifest role, by series ID; "practice" means the development exams marked practice."""

    chosen = [r for r in manifest_rows if (r.get("practice") == "yes" if role == "practice" else r["role"] == role)]
    return sorted(chosen, key=lambda r: r["series_submitter_id"])


def _stem(row: dict[str, str], key: str = "image_file") -> str:
    return Path(row[key]).name.split(".nii")[0]


def _ras_text(ras: tuple[float, float, float] | None) -> str:
    return "" if ras is None else " ".join(f"{v:.1f}" for v in ras)


def package(manifest_rows: list[dict[str, str]], data_root: Path, annotator: str, role: str, out_zip: Path) -> dict:
    """One annotator's bundle: their worklist, the Slicer template and the images (image only, no masks) of
    the role's exams, as <stem>.nii.gz. The images are CSpineSeg data under the MIDRC Data Use Agreement."""

    import io
    import tempfile
    import zipfile

    from .nnunet import copy_as_nii_gz, nifti_index

    rows = worklist(manifest_rows, annotator, role)
    images = nifti_index(Path(data_root))
    missing: list[str] = []
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w") as archive, tempfile.TemporaryDirectory() as tmp:
        text = io.StringIO()
        writer = csv.DictWriter(text, fieldnames=list(rows[0]) if rows else ["order"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        archive.writestr(f"worklist_{annotator}_{role}.csv", text.getvalue(), compress_type=zipfile.ZIP_DEFLATED)
        template = Path(tmp) / "level_points_template.mrk.json"
        write_template(template)
        archive.write(template, template.name, compress_type=zipfile.ZIP_DEFLATED)
        for row in rows:
            stem = Path(row["nifti_file"]).name.split(".nii")[0]
            source = images.get(stem)
            if source is None:
                missing.append(stem)
                continue
            copy = Path(tmp) / f"{stem}.nii.gz"
            copy_as_nii_gz(source, copy)
            archive.write(copy, f"images/{stem}.nii.gz", compress_type=zipfile.ZIP_STORED)
            copy.unlink()
        archive.writestr("README.txt", (
            f"Level-point bundle for annotator {annotator}, {role} exams ({len(rows) - len(missing)} images).\n"
            "These are CSpineSeg exams under the MIDRC Data Use Agreement: keep them on the computer the team lead\n"
            "approved, share them with no one, and delete them once adjudication is done.\n"
            "Follow docs/level_point_protocol.md. Save each exam's points under the points_file name in the\n"
            "worklist, then upload all of them to the team's private Kaggle points dataset.\n"),
            compress_type=zipfile.ZIP_DEFLATED)
    return {"annotator": annotator, "role": role, "exams": len(rows) - len(missing), "missing": missing,
            "zip": str(out_zip)}


def review(manifest_rows: list[dict[str, str]], data_root: Path, points_dir: Path, annotators: list[str],
           role: str = "test", tolerance_mm: float = AGREEMENT_TOLERANCE_MM) -> dict[str, list[dict]]:
    """Check every points file of the role's exams against its image and expert mask, and compare the two
    annotators. Returns issues (one row per problem), agreement (one row per exam) and adjudication (one row
    per label that is not an agreement), all without image data."""

    import nibabel as nib

    from .nnunet import nifti_index

    images, points = nifti_index(Path(data_root)), index_points(Path(points_dir))
    issues: list[dict] = []
    agreement: list[dict] = []
    adjudication: list[dict] = []
    for row in exams_for(manifest_rows, role):
        stem, ids = _stem(row), {"stem": _stem(row), "series_submitter_id": row["series_submitter_id"]}
        image_path, mask_path = images.get(stem), images.get(_stem(row, "mask_file"))
        affine = shape = reference = None
        if image_path is not None:
            header = nib.load(str(image_path))
            affine, shape = header.affine, header.shape[:3]
        if mask_path is not None:
            reference = np.rint(np.asarray(nib.load(str(mask_path)).dataobj)).astype(np.int16)
        loaded: dict[str, list[Point]] = {}
        for who in annotators:
            path = _points_file(points, stem, who)
            if path is None:
                issues.append({**ids, "annotator": who, "severity": "error", "label": "", "issue": "no points file"})
                continue
            loaded[who] = read_points(path)
            issues += [{**ids, "annotator": who, **issue} for issue in check_points(loaded[who], affine, shape, reference)]
        if len(annotators) == 2 and all(who in loaded for who in annotators):
            rows = compare_annotators(loaded[annotators[0]], loaded[annotators[1]], tolerance_mm)
            agreement.append({**ids, **agreement_summary(rows)})
            adjudication += [{**ids, "label": r["label"], "status": r["status"], "a_ras": _ras_text(r["a_ras"]),
                              "b_ras": _ras_text(r["b_ras"]), "distance_mm": r["distance_mm"],
                              "b_label_near_a": r["b_label_near_a"] or ""} for r in rows if r["status"] != "agree"]
    return {"issues": issues, "agreement": agreement, "adjudication": adjudication}


def finalize(manifest_rows: list[dict[str, str]], points_dir: Path, annotators: list[str], out_dir: Path,
             role: str = "test", tolerance_mm: float = AGREEMENT_TOLERANCE_MM) -> list[dict]:
    """Write <stem>_final.mrk.json for every exam whose disagreements are all adjudicated, using the third
    member's <stem>_adj.mrk.json where present. Returns the exams still open and why."""

    points = index_points(Path(points_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    still_open: list[dict] = []
    for row in exams_for(manifest_rows, role):
        stem = _stem(row)
        files = {who: _points_file(points, stem, who) for who in annotators}
        if any(path is None for path in files.values()):
            missing = [who for who, path in files.items() if path is None]
            still_open.append({"stem": stem, "reason": f"no points file from {', '.join(missing)}", "labels": ""})
            continue
        adjudicated = _points_file(points, stem, "adj")
        merged, unresolved = merge_points(read_points(files[annotators[0]]), read_points(files[annotators[1]]),
                                          read_points(adjudicated) if adjudicated else None, tolerance_mm,
                                          read_unplaced(adjudicated) if adjudicated else None)
        if unresolved:
            still_open.append({"stem": stem, "reason": "disagreement without adjudication", "labels": " ".join(unresolved)})
        else:
            write_points(out_dir / f"{stem}_final.mrk.json", merged)
    return still_open
