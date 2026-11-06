"""B's tests beyond CSpineSeg (plan, Section 5.3): level accuracy against spine-generic's and the neck-positions
set's manual disc points, and agreement with whole-spine's labels.

The disc points are Spinal Cord Toolbox label images: one voxel per disc, at the disc's posterior tip, valued by
position. 1 is the top of C1, 2 the C1-C2 junction, 3 the C2-C3 disc, and in general v the disc below the
(v - 1)th vertebra. Values 1 and 2 name no disc B labels, so they are skipped. A point on a disc's posterior edge
is not inside it, so a point takes the level of the nearest voxel the prediction labels as disc, within
RADIUS_MM, fixed before any score was read; with no predicted disc that close, the point is missed.

spine-generic and neck positions are B's tests: score them only once B is final (plan, Section 5.1). whole-spine's
out-of-fold agreement is one of the numbers model choices may use.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .annotation import Point, to_voxel
from .labelmaps import LabelMap
from .levels import DISCS, VERTEBRAE, level_offset

RADIUS_MM = 5.0


def sct_disc_name(value: int) -> str | None:
    """The disc an SCT disc label value names, or None: 3 -> C2-C3, 4 -> C3-C4, ..., 25 -> L5-S1."""

    if not 3 <= value <= len(VERTEBRAE):
        return None
    name = f"{VERTEBRAE[value - 2]}-{VERTEBRAE[value - 1]}"
    return name if name in DISCS else None


def sct_disc_points(path: Path) -> list[Point]:
    """The disc points of an SCT label image, in RAS millimetres, one per labelled disc (its voxels' centre)."""

    import nibabel as nib

    image = nib.load(str(path))
    data = np.rint(np.asarray(image.dataobj, dtype=np.float64)).astype(np.int64)
    if data.ndim == 4:
        data = data[..., 0]
    points = []
    for value in sorted(int(v) for v in np.unique(data) if v > 0):
        name = sct_disc_name(value)
        if name is not None:
            ijk = np.argwhere(data == value).mean(0)
            ras = (np.asarray(image.affine, dtype=float) @ np.append(ijk, 1.0))[:3]
            points.append(Point(name, (float(ras[0]), float(ras[1]), float(ras[2]))))
    return points


def disc_point_outcomes(points: list[Point], labels: np.ndarray, labelmap: LabelMap, affine: np.ndarray,
                        radius_mm: float = RADIUS_MM) -> list[dict]:
    """One row per disc point: the level of the nearest predicted disc voxel within radius_mm and the outcome:
    correct, wrong level (with the offset in vertebra steps, + meaning too low), no level, missed or outside
    image."""

    affine = np.asarray(affine, dtype=float)
    discs = np.isin(labels, [v for v, s in labelmap.labels.items() if s.kind == "disc"])
    spacing = np.sqrt((affine[:3, :3] ** 2).sum(axis=0))
    reach = np.ceil(radius_mm / spacing).astype(int) + 1
    rows = []
    for point in points:
        row = {"label": point.label, "predicted_level": "", "distance_mm": "", "outcome": "", "correct": False,
               "offset": ""}
        voxel = np.array(to_voxel(point.ras, affine))
        if np.any(voxel < 0) or np.any(voxel >= labels.shape):
            rows.append({**row, "outcome": "outside image"})
            continue
        low, high = np.maximum(voxel - reach, 0), np.minimum(voxel + reach + 1, labels.shape)
        found = np.argwhere(discs[low[0]:high[0], low[1]:high[1], low[2]:high[2]]) + low
        if not len(found):
            rows.append({**row, "outcome": "missed"})
            continue
        world = (affine @ np.c_[found, np.ones(len(found))].T)[:3].T
        distance = np.linalg.norm(world - np.asarray(point.ras), axis=1)
        nearest = int(np.argmin(distance))
        if distance[nearest] > radius_mm:
            rows.append({**row, "outcome": "missed"})
            continue
        structure = labelmap.labels[int(labels[tuple(found[nearest])])]
        row.update(predicted_level=structure.level or "", distance_mm=round(float(distance[nearest]), 2))
        if not structure.level or labelmap.relative_levels:
            row["outcome"] = "no level"
        elif structure.level == point.label:
            row.update(outcome="correct", correct=True)
        else:
            row.update(outcome="wrong level", offset=level_offset(structure.level, point.label))
        rows.append(row)
    return rows


def score_points(cases: list[dict], labelmap: LabelMap, radius_mm: float = RADIUS_MM) -> list[dict]:
    """Score predictions against disc points. Each case: {"prediction", "points"} paths plus columns (subject,
    cluster, ...) copied into its rows. A case whose prediction or points file is missing gives one row with
    outcome "no prediction" or "no points"."""

    import nibabel as nib

    rows = []
    for case in cases:
        columns = {k: v for k, v in case.items() if k not in ("prediction", "points")}
        if case["points"] is None or not Path(case["points"]).is_file():
            rows.append({**columns, "outcome": "no points"})
            continue
        if case["prediction"] is None or not Path(case["prediction"]).is_file():
            rows.append({**columns, "outcome": "no prediction"})
            continue
        image = nib.load(str(case["prediction"]))
        labels = np.rint(np.asarray(image.dataobj, dtype=np.float64)).astype(np.int64)
        for row in disc_point_outcomes(sct_disc_points(Path(case["points"])), labels, labelmap, image.affine, radius_mm):
            rows.append({**columns, **row})
    return rows


def summarize_points(rows: list[dict], by: tuple[str, ...] = ()) -> list[dict]:
    """Level accuracy over all scored points and per value of each column in by, with Wilson intervals
    clustered by the rows' "cluster" column (a spine-generic site group, or a subject)."""

    from .stats import clustered_wilson

    scored = [r for r in rows if r.get("outcome") not in ("no points", "no prediction")]
    groups: list[tuple[str, str, list[dict]]] = [("all", "", scored)]
    for column in by:
        for value in sorted({str(r.get(column, "")) for r in scored}):
            groups.append((column, value, [r for r in scored if str(r.get(column, "")) == value]))
    summary = []
    for column, value, members in groups:
        if not members:
            continue
        result = clustered_wilson([float(bool(r["correct"])) for r in members], [r["cluster"] for r in members])
        summary.append({"group": column, "value": value, "points": len(members),
                        "clusters": len({r["cluster"] for r in members}), **result})
    return summary


def spine_generic_cases(predictions: Path, root: Path) -> list[dict]:
    """B's out-of-fold spine-generic predictions with each subject's manual T2w disc points. The cluster is the
    subject's site group (multidataset.site_groups), so the interval counts a person scanned at several sites once."""

    from .multidataset import existing_nifti, read_participants, site_groups

    participants = read_participants(root)
    groups = site_groups(participants)
    site = {r["participant_id"]: r.get("institution_id", "") for r in participants}
    cases = []
    for prediction in sorted(predictions.glob("sub-*.nii.gz")):
        subject = prediction.name.removesuffix(".nii.gz")
        points = existing_nifti(root / "derivatives" / "labels" / subject / "anat" / f"{subject}_T2w_label-discs_dlabel.nii.gz")
        group, vendor = groups.get(subject, (f"sites:{subject}", ""))
        cases.append({"prediction": prediction, "points": points, "subject": subject, "site": site.get(subject, ""),
                      "vendor": vendor, "cluster": group})
    return cases


def neck_positions_cases(predictions: Path, root: Path) -> list[dict]:
    """B's neck-positions predictions (one per subject and posture) with their manual disc points."""

    from .multidataset import existing_nifti

    cases = []
    for prediction in sorted(predictions.glob("sub-*_ses-*_T2w.nii.gz")):
        name = prediction.name.removesuffix(".nii.gz")
        subject, session = name.split("_")[:2]
        points = existing_nifti(root / "derivatives" / "labels" / subject / session / "anat" / f"{name}_labels-disc-manual.nii.gz")
        cases.append({"prediction": prediction, "points": points, "subject": subject,
                      "posture": session.removeprefix("ses-"), "cluster": subject})
    return cases


def whole_spine_agreement(predictions: Path, root: Path) -> list[dict]:
    """B's out-of-fold whole-spine predictions against the subjects' manually corrected labels: marginal Dice of
    each vertebra and disc (multidataset.marginal_dice), one row per subject and label."""

    import nibabel as nib

    from .evaluate import on_grid
    from .multidataset import PROTOCOLS, existing_nifti, label_ids, label_sets, marginal_dice, to_label_ids, value_table

    ids = label_ids()
    sets = label_sets(ids, PROTOCOLS, {})
    table = value_table(PROTOCOLS["whole-spine"], ids)
    rows = []
    for prediction in sorted(predictions.glob("sub-*.nii.gz")):
        subject = prediction.name.removesuffix(".nii.gz")
        label_path = existing_nifti(root / "derivatives" / "labels" / subject / "anat" / f"{subject}_T2w_label-spine_dseg.nii.gz")
        if label_path is None:
            continue
        reference, predicted = nib.load(str(label_path)), nib.load(str(prediction))
        target = to_label_ids(np.asarray(reference.dataobj), table)
        moved, _ = on_grid(np.rint(np.asarray(predicted.dataobj)).astype(np.int64), predicted.affine, target.shape,
                           reference.affine)
        for label, dice in marginal_dice(moved, target, sets).items():
            rows.append({"subject": subject, "label": label.split(":", 1)[1], "dice": dice})
    return rows
