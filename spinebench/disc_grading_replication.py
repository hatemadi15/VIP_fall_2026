"""Pfirrmann grading from SPIDER expert masks and three MRI measurements.

Run: python -m spinebench.disc_grading_replication --root DATA --output OUTPUT
Patient-level artifacts belong in OUTPUT/private; only OUTPUT/aggregate is shareable.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SEED = 20261215
FEATURES = ("disc_to_csf_signal", "disc_height_mm", "disc_volume_ml")
GRADES = [1, 2, 3, 4, 5]


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fields=None):
    rows = list(rows)
    fields = fields or (list(rows[0]) if rows else [])
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def source_folder(root, name):
    folder = root / name
    return folder / name if (folder / name).is_dir() else folder


def grade_table(path):
    """Accept the two official spellings; never convert a missing grade to zero."""
    result = {}
    for row in read_csv(path):
        patient = str(int(row["Patient"]))
        disc = int(row["IVD label"])
        raw = row.get("Pfirrman grade", row.get("Pfirrman", "")).strip()
        grade = None if raw in ("", "NA", "NaN", "nan") else int(raw)
        if grade is not None and grade not in GRADES:
            raise ValueError("Pfirrmann grade outside 1..5")
        if disc in result.setdefault(patient, {}):
            raise ValueError("Duplicate patient/disc grading")
        result[patient][disc] = grade
    return result


def match_grades(patient, grades, mask_values):
    """Match the repository's documented SPIDER zero-based exceptions, strictly.

    Ordinarily IVD k -> mask 200+k. For 107/152, offset one only when the
    entire shifted grade-label set matches the expert mask-label set.
    """
    indices = {int(v) - 200 for v in mask_values if 201 <= int(v) <= 225}
    offset = 0
    if 0 in grades:
        if patient not in {"107", "152"} or {k + 1 for k in grades} != indices:
            raise ValueError("Unresolved zero-based SPIDER disc numbering")
        offset = 1
    return {200 + k + offset: grade for k, grade in grades.items()}, offset


def height_mm(plane, spacing_yz):
    """Median central disc thickness along its PCA minor axis, in physical mm.

    Use the sagittal slice with largest disc area. Fit axes in physical AP/SI
    coordinates, then measure thickness in AP bins over the central 50% of
    the disc. A projected voxel width accounts for voxel-centre endpoints.
    This is a reproducible geometric feature, not a clinical height standard.
    """
    points = np.argwhere(plane) * np.asarray(spacing_yz)
    if len(points) < 12:
        raise ValueError("disc_plane_too_small")
    points -= points.mean(axis=0)
    values, axes = np.linalg.eigh(np.cov(points, rowvar=False))
    if values[0] <= 0:
        raise ValueError("degenerate_disc_geometry")
    major, minor = axes[:, 1], axes[:, 0]
    ap, normal = points @ major, points @ minor
    lo, hi = np.quantile(ap, [0.25, 0.75])
    width = float(min(spacing_yz))
    voxel_width = float(np.abs(minor) @ np.asarray(spacing_yz))
    bins = np.floor((ap - lo) / width).astype(int)
    central = (ap >= lo) & (ap <= hi)
    heights = []
    for b in np.unique(bins[central]):
        sample = normal[central & (bins == b)]
        if len(sample) >= 2:
            heights.append(float(np.ptp(sample) + voxel_width))
    if len(heights) < 3:
        raise ValueError("insufficient_disc_height_bins")
    return float(np.median(heights))


def disc_features(image, mask, spacing, label, canal_core=None, signal_floor=None):
    """Arrays follow closest-LPS native grid axes; inputs have the same grid."""
    from scipy.ndimage import distance_transform_edt

    part = mask == label
    coordinates = np.argwhere(part)
    if len(coordinates) < 30:
        raise ValueError("disc_too_small")
    # Public SPIDER includes both zero-based and negative-offset MRI storage.
    # Subtract the scan's intensity floor before taking a ratio; never discard
    # dark/negative stored disc voxels, which would bias degenerated discs.
    floor = float(np.nanmin(image)) if signal_floor is None else float(signal_floor)
    if not np.isfinite(floor):
        raise ValueError("invalid_scan_intensity_floor")
    disc_signal = image[part & np.isfinite(image)] - floor
    if len(disc_signal) < 30:
        raise ValueError("insufficient_finite_disc_signal")
    sagittal = int(np.argmax(part.sum(axis=(1, 2))))
    disc_height = height_mm(part[sagittal], spacing[1:])
    # Erode the canal in physical millimetres to reduce boundary partial volume.
    core = canal_core if canal_core is not None else distance_transform_edt(mask == 100, sampling=spacing) > 0.5
    if core.sum() < 50:
        raise ValueError("insufficient_canal_fluid_roi")
    zlo, zhi = coordinates[:, 2].min(), coordinates[:, 2].max()
    pad = int(np.ceil(10.0 / spacing[2]))
    local = core.copy()
    local[:, :, :max(0, zlo - pad)] = False
    local[:, :, min(mask.shape[2], zhi + pad + 1):] = False
    local[:max(0, sagittal - 1)] = False
    local[min(mask.shape[0], sagittal + 2):] = False
    sample = image[local & np.isfinite(image)] - floor
    reference = "local_canal"
    if len(sample) < 50:
        sample = image[core & np.isfinite(image)] - floor
        reference = "scan_canal"
    if len(sample) < 50:
        raise ValueError("insufficient_finite_canal_signal")
    # Canal labels include nerves: the upper intensity quartile is a fixed
    # bright-fluid surrogate. No grade is used to select this ROI/threshold.
    bright = sample[sample >= np.quantile(sample, 0.75)]
    csf = float(np.median(bright))
    if not np.isfinite(csf) or csf <= 0:
        raise ValueError("invalid_csf_reference")
    return {
        "disc_to_csf_signal": float(np.median(disc_signal) / csf),
        "disc_height_mm": disc_height,
        "disc_volume_ml": float(part.sum() * np.prod(spacing) / 1000.0),
        "csf_roi": reference,
        "csf_voxels": len(bright),
        "signal_floor": floor,
    }


def load_scan(image_path, mask_path, with_geometry=False):
    import SimpleITK as sitk

    image, mask = sitk.ReadImage(str(image_path)), sitk.ReadImage(str(mask_path))
    if image.GetDimension() != 3 or mask.GetDimension() != 3:
        raise ValueError("expected_3d_image_and_mask")
    for a, b in ((image.GetSize(), mask.GetSize()), (image.GetSpacing(), mask.GetSpacing()),
                 (image.GetDirection(), mask.GetDirection()), (image.GetOrigin(), mask.GetOrigin())):
        if not np.allclose(a, b, atol=1e-5, rtol=0):
            raise ValueError("image_mask_grid_mismatch")
    image, mask = sitk.DICOMOrient(image, "LPS"), sitk.DICOMOrient(mask, "LPS")
    direction = np.asarray(image.GetDirection()).reshape(3, 3)
    # DICOMOrient permutes/flips to closest LPS; it does not resample an
    # oblique acquisition. Rigid direction cosines preserve physical lengths,
    # PCA thickness and voxel volume in the native sagittal grid.
    if not np.allclose(direction.T @ direction, np.eye(3), atol=1e-5):
        raise ValueError("non_orthonormal_image_direction")
    geometry = {"native_axis_tilt_degrees": float(np.degrees(np.arccos(
        np.clip(np.diag(direction), -1, 1))).max())}
    image_array = sitk.GetArrayFromImage(image).transpose(2, 1, 0).astype(np.float64)
    mask_array = sitk.GetArrayFromImage(mask).transpose(2, 1, 0)
    if not np.allclose(mask_array, np.rint(mask_array)):
        raise ValueError("non_integer_expert_mask")
    result = (image_array, np.rint(mask_array).astype(np.int32), np.asarray(image.GetSpacing()))
    return result + (geometry,) if with_geometry else result


def extract(root):
    grades = grade_table(root / "radiological_gradings.csv")
    overview = [r for r in read_csv(root / "overview.csv") if r["new_file_name"].endswith("_t2")]
    if len({r["new_file_name"] for r in overview}) != len(overview):
        raise ValueError("Duplicate T2 series in overview")
    patients = [r["new_file_name"].split("_")[0] for r in overview]
    if len(set(patients)) != len(patients):
        raise ValueError("More than one conventional T2 series per patient; define selection first")
    images, masks = source_folder(root, "images"), source_folder(root, "masks")
    rows, exclusions, scan_records = [], [], []
    for index, entry in enumerate(overview, 1):
        scan = entry["new_file_name"]
        patient = str(int(scan.split("_")[0]))
        image_path, mask_path = images / f"{scan}.mha", masks / f"{scan}.mha"
        # An incomplete download must never silently become a smaller evaluation.
        if not image_path.is_file() or not mask_path.is_file():
            raise FileNotFoundError("T2 images/masks are incomplete; finish acquisition before evaluation")
        image, mask, spacing, geometry = load_scan(image_path, mask_path, with_geometry=True)
        from scipy.ndimage import distance_transform_edt
        canal_core = distance_transform_edt(mask == 100, sampling=spacing) > 0.5
        signal_floor = float(np.nanmin(image))
        labels = sorted(int(v) for v in np.unique(mask) if 201 <= int(v) <= 225)
        mapping, offset = match_grades(patient, grades.get(patient, {}), labels)
        valid = 0
        for label in sorted(set(labels) | set(mapping)):
            reason = ""
            if label not in labels:
                reason = "grade_without_disc_mask"
            elif mapping.get(label) is None:
                reason = "disc_without_valid_grade"
            else:
                try:
                    features = disc_features(image, mask, spacing, label, canal_core, signal_floor)
                except ValueError as exc:
                    reason = str(exc)
            if reason:
                exclusions.append({"patient": patient, "scan": scan, "mask_label": label, "reason": reason})
                continue
            rows.append({"patient": patient, "scan": scan, "mask_label": label,
                         "grade": mapping[label], "grading_offset": offset, **features})
            valid += 1
        scan_records.append({"patient": patient, "scan": scan, "included_discs": valid,
                             "grading_offset": offset,
                             "signal_floor": signal_floor,
                             **geometry,
                             "image_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
                             "mask_sha256": hashlib.sha256(mask_path.read_bytes()).hexdigest()})
        if index % 10 == 0 or index == len(overview):
            print(f"Measured {index}/{len(overview)} T2 scans; {len(rows)} included discs", flush=True)
    return rows, exclusions, scan_records


def metric_values(y, predicted):
    from sklearn.metrics import accuracy_score, cohen_kappa_score
    return {"accuracy": float(accuracy_score(y, predicted)),
            "quadratic_weighted_kappa": float(cohen_kappa_score(y, predicted, labels=GRADES, weights="quadratic")),
            "linear_weighted_kappa": float(cohen_kappa_score(y, predicted, labels=GRADES, weights="linear"))}


def evaluate(rows, folds=5, seed=SEED, bootstraps=1000):
    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import confusion_matrix
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    x = np.array([[r[name] for name in FEATURES] for r in rows], dtype=float)
    y = np.array([r["grade"] for r in rows], dtype=int)
    groups = np.array([r["patient"] for r in rows])
    if not np.isfinite(x).all() or len(np.unique(groups)) < folds:
        raise ValueError("Invalid features or insufficient patients")
    if set(y) - set(GRADES):
        raise ValueError("Invalid outcome labels")
    predicted, baseline, fold_id = np.full(len(y), -1), np.full(len(y), -1), np.full(len(y), -1)
    fold_reports, coefficients = [], []
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    for fold, (train, test) in enumerate(splitter.split(x, y, groups)):
        if set(groups[train]) & set(groups[test]):
            raise AssertionError("Patient leakage across CV train/test")
        if len(np.unique(y[train])) < 2:
            raise ValueError("Training fold has fewer than two grades")
        classifier = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000))
        classifier.fit(x[train], y[train])
        predicted[test] = classifier.predict(x[test])
        dummy = DummyClassifier(strategy="most_frequent").fit(x[train], y[train])
        baseline[test] = dummy.predict(x[test])
        fold_id[test] = fold
        fold_reports.append({"fold": fold, "train_patients": len(set(groups[train])),
                             "test_patients": len(set(groups[test])), "train_discs": len(train),
                             "test_discs": len(test), "patient_overlap": 0,
                             **metric_values(y[test], predicted[test])})
        model = classifier.named_steps["logisticregression"]
        coefficients.append({"fold": fold, "classes": model.classes_.tolist(),
                             "standardized_coefficients": model.coef_.tolist(),
                             "intercepts": model.intercept_.tolist()})
    if np.any(fold_id < 0) or np.any(predicted < 0):
        raise AssertionError("Every disc must have exactly one out-of-fold prediction")
    summary = metric_values(y, predicted)
    unique = np.unique(groups)
    summary.update(patients=len(unique), discs=len(y), folds=folds,
                   patient_mean_accuracy=float(np.mean([np.mean(y[groups == g] == predicted[groups == g]) for g in unique])),
                   grade_counts={str(g): int((y == g).sum()) for g in GRADES},
                   majority_baseline=metric_values(y, baseline),
                   confusion_matrix=confusion_matrix(y, predicted, labels=GRADES).tolist(),
                   confusion_matrix_order=GRADES, confusion_matrix_axes="rows=true; columns=predicted",
                   seed=seed, features=list(FEATURES), classifier="StandardScaler + LogisticRegression(C=1, class_weight=balanced)",
                   leakage_check="all folds: zero patient overlap; scaler fitted within training fold")
    rng = np.random.default_rng(seed)
    indices = {g: np.flatnonzero(groups == g) for g in unique}
    intervals = {name: [] for name in metric_values(y, predicted)}
    for _ in range(bootstraps):
        sample = np.concatenate([indices[g] for g in rng.choice(unique, len(unique), replace=True)])
        for name, value in metric_values(y[sample], predicted[sample]).items():
            if np.isfinite(value):
                intervals[name].append(value)
    summary["patient_bootstrap_95_ci"] = {name: np.quantile(values, [0.025, 0.975]).tolist()
                                          for name, values in intervals.items() if values}
    summary["bootstrap_repetitions"] = bootstraps
    predictions = [{**r, "fold": int(fold_id[i]), "predicted_grade": int(predicted[i]),
                    "majority_baseline_grade": int(baseline[i])} for i, r in enumerate(rows)]
    split = sorted((str(g), int(fold_id[np.flatnonzero(groups == g)[0]])) for g in unique)
    summary["patient_split_sha256"] = hashlib.sha256(json.dumps(split, separators=(",", ":")).encode()).hexdigest()
    return summary, fold_reports, predictions, coefficients


def plot_confusion(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matrix = np.asarray(summary["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(matrix, cmap="Blues")
    for i in range(5):
        for j in range(5):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                    color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    ax.set(xticks=range(5), yticks=range(5), xticklabels=GRADES, yticklabels=GRADES,
           xlabel="Predicted Pfirrmann grade", ylabel="Expert Pfirrmann grade",
           title="SPIDER T2: patient-grouped out-of-fold predictions")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    private, aggregate = args.output / "private", args.output / "aggregate"
    private.mkdir(parents=True, exist_ok=True)
    aggregate.mkdir(parents=True, exist_ok=True)
    rows, exclusions, scans = extract(args.root)
    write_csv(private / "disc_features.csv", rows)
    write_csv(private / "exclusions.csv", exclusions, ["patient", "scan", "mask_label", "reason"])
    write_csv(private / "scan_provenance.csv", scans)
    summary, folds, predictions, coefficients = evaluate(rows, args.folds, args.seed)
    summary.update(scans_requested=len(scans), scans_with_included_discs=sum(r["included_discs"] > 0 for r in scans),
                   exclusions_by_reason=dict(Counter(r["reason"] for r in exclusions)),
                   csf_reference_counts=dict(Counter(r["csf_roi"] for r in rows)),
                   scan_intensity_floor_counts=dict(Counter(str(r["signal_floor"]) for r in scans)),
                   oblique_scans=sum(r["native_axis_tilt_degrees"] > .01 for r in scans),
                   max_native_axis_tilt_degrees=max(r["native_axis_tilt_degrees"] for r in scans),
                   zero_based_numbering_scans=sum(r["grading_offset"] != 0 for r in scans),
                   created_utc=datetime.now(timezone.utc).isoformat(),
                   population="SPIDER public conventional sagittal T2 only, expert masks, valid Pfirrmann 1..5",
                   source="https://zenodo.org/records/10159290",
                   feature_protocol="scan-floor-corrected disc median / median brightest quartile of eroded canal; central PCA height; full disc volume",
                   interpretation="Internal grouped CV with expert masks; lumbar grading, not B segmentation or cervical/full-spine validation")
    import importlib.metadata
    summary["software"] = {name: importlib.metadata.version(name) for name in
                           ("numpy", "scipy", "scikit-learn", "SimpleITK", "matplotlib")}
    summary["software"]["python"] = platform.python_version()
    summary["input_metadata_sha256"] = {name: hashlib.sha256((args.root / name).read_bytes()).hexdigest()
                                         for name in ("overview.csv", "radiological_gradings.csv")}
    summary["analysis_module_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    summary["feature_summary"] = {name: dict(zip(("min", "q25", "median", "q75", "max"),
                                         np.quantile([r[name] for r in rows], [0, .25, .5, .75, 1]).tolist()))
                                  for name in FEATURES}
    for name, value in (("summary.json", summary), ("folds.json", folds), ("fold_coefficients.json", coefficients)):
        (aggregate / name).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    write_csv(private / "out_of_fold_predictions.csv", predictions)
    write_csv(aggregate / "confusion_matrix.csv", [dict(true_grade=g, **{f"predicted_{v}": summary["confusion_matrix"][i][j]
              for j, v in enumerate(GRADES)}) for i, g in enumerate(GRADES)])
    plot_confusion(summary, aggregate / "confusion_matrix.png")
    print(json.dumps({k: summary[k] for k in ("patients", "discs", "accuracy", "quadratic_weighted_kappa",
                                              "linear_weighted_kappa", "patient_split_sha256")}), flush=True)


if __name__ == "__main__":
    main()
