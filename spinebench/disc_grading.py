"""Automatic disc degeneration grading on SPIDER's lumbar MRI (Hadi, 15 December 2026).

For every graded disc on SPIDER's sagittal T2 scans, three measurements come from the image and the expert mask
(mask values: discs 201-225 counted from the bottom, spinal canal 100):

- **signal:** the disc's mean T2 intensity in its three central sagittal slices (its mid-sagittal slice, where its
  area is largest, and the two beside it), divided by the median intensity of the spinal canal in the same slices,
  within MARGIN_MM above and below the disc. The canal is mostly fluid on T2, so the ratio compares across scans
  and coils. Both are measured from the image's zero-signal level, its minimum: SPIDER stores its MR images as
  signed 16-bit integers with the empty background at -1000, so a ratio of the stored values would mean nothing
  (the first run, on 15 December, did that and gave negative ratios);
- **height (mm):** in the mid-sagittal slice, the disc's area divided by its length along its own long axis (the
  first principal axis of its pixels), so that a tilted disc such as L5-S1 is not measured too tall;
- **volume (mL):** the disc mask's volume.

A simple classifier, multinomial logistic regression on the three standardized measurements, predicts the
Pfirrmann grade (1-5). Cross-validation is split by patient (GroupKFold, 5 folds), so no patient has discs on both
sides of a fold. Reported: accuracy, linearly and quadratically weighted kappa and the confusion matrix, over the
out-of-fold predictions, with patient-level bootstrap intervals; and the majority grade as a baseline. Every choice
here was fixed before any grade was read.

SPIDER's grading "IVD label" k is disc mask value 200 + k. Two patients (107 and 152) number their grades from 0;
with as many grades as masked discs they are shifted by one, as the demo does (demo/research_datasets_demo.py).
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

CANAL = 100
DISC_VALUES = range(201, 226)
MARGIN_MM = 10.0
GRADES = (1, 2, 3, 4, 5)
FEATURES = ("signal_ratio", "height_mm", "volume_ml")
ZENODO = "https://zenodo.org/api/records/10159290/files/{name}/content"  # SPIDER's public release, CC BY 4.0


# ---------------------------------------------------------------------------------------------------------
# Grades
# ---------------------------------------------------------------------------------------------------------

def read_pfirrmann(path: Path) -> dict[str, dict[int, int]]:
    """SPIDER's radiological_gradings.csv as {patient: {IVD label: Pfirrmann grade}}. Older Zenodo records head the
    column "Pfirrman", the newest "Pfirrman grade"; rows without a whole-number grade are left out."""

    grades: dict[str, dict[int, int]] = {}
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            grade = (row.get("Pfirrman grade") or row.get("Pfirrman") or "").strip()
            label = (row.get("IVD label") or "").strip()
            patient = (row.get("Patient") or "").strip()
            if patient and label.isdigit() and grade.isdigit():
                grades.setdefault(patient, {})[int(label)] = int(grade)
    return grades


def align_grades(grades: dict[int, int], mask_discs: list[int]) -> tuple[dict[int, int], bool]:
    """Each grade on its disc's mask value, and whether the patient's labels had to be shifted. IVD label k is mask
    value 200 + k; labels that start at 0 are shifted onto the masked discs when there are as many of each."""

    present = sorted(mask_discs)
    labels = sorted(grades)
    offset = 0
    if labels and present and labels[0] == 0 and len(labels) == len(present):
        offset = present[0]
    values = {200 + k + offset: grade for k, grade in grades.items()}
    return {value: grade for value, grade in values.items() if value - 200 in present}, offset != 0


# ---------------------------------------------------------------------------------------------------------
# Measurements
# ---------------------------------------------------------------------------------------------------------

def disc_measurements(image: np.ndarray, labels: np.ndarray, canal: np.ndarray, spacing: tuple[float, float, float],
                      value: int, margin_mm: float = MARGIN_MM, min_pixels: int = 5, zero: float = 0.0) -> dict | None:
    """One disc's signal ratio, height and volume. image, labels and canal are in RAS voxel order (axis 0 left to
    right, 1 back to front, 2 foot to head), with spacing in mm; canal is labels == CANAL; zero is the image's
    zero-signal level (its minimum), from which both intensities are measured."""

    disc = labels == value
    voxels = int(disc.sum())
    if voxels == 0:
        return None
    sx, sy, sz = (float(s) for s in spacing)
    mid = int(np.argmax(disc.sum(axis=(1, 2))))
    lo, hi = max(mid - 1, 0), min(mid + 2, disc.shape[0])
    central = disc[lo:hi]
    signal = float(image[lo:hi][central].mean()) - zero

    rows = np.nonzero(central.any(axis=(0, 1)))[0]
    margin = int(math.ceil(margin_mm / sz))
    z0, z1 = max(int(rows.min()) - margin, 0), min(int(rows.max()) + margin + 1, disc.shape[2])
    reference, where = math.nan, "none"
    for name, region, values in (("near the disc", canal[lo:hi, :, z0:z1], image[lo:hi, :, z0:z1]),
                                 ("central slices", canal[lo:hi], image[lo:hi]),
                                 ("whole canal", canal, image)):
        if int(region.sum()) >= 20:
            reference, where = float(np.median(values[region])) - zero, name
            break
    ratio = signal / reference if reference > 0 else math.nan

    ys, zs = np.nonzero(disc[mid])
    height = math.nan
    if ys.size >= min_pixels:
        coords = np.column_stack([ys * sy, zs * sz]).astype(float)
        coords -= coords.mean(axis=0)
        _, vectors = np.linalg.eigh(np.cov(coords.T))
        axis = vectors[:, -1]  # the long axis
        projection = coords @ axis
        length = float(projection.max() - projection.min()) + abs(axis[0]) * sy + abs(axis[1]) * sz
        height = ys.size * sy * sz / length
    return {"signal_ratio": ratio, "height_mm": height, "volume_ml": voxels * sx * sy * sz / 1000.0,
            "canal_reference": where}


def scan_measurements(image_path: Path, mask_path: Path, values: list[int] | None = None) -> dict[int, dict]:
    """The measurements of each disc on one scan (all masked discs, or the given mask values)."""

    from .multidataset import load_image, to_ras

    image, labels, affine = to_ras(load_image(Path(image_path)), load_image(Path(mask_path)))
    labels = np.rint(labels).astype(np.int64)
    image = image.astype(np.float64)
    spacing = tuple(np.linalg.norm(affine[:3, :3], axis=0))
    canal = labels == CANAL
    zero = float(image.min())  # SPIDER: -1000, its empty background
    wanted = values if values is not None else [v for v in DISC_VALUES if (labels == v).any()]
    out = {}
    for value in wanted:
        found = disc_measurements(image, labels, canal, spacing, value, zero=zero)
        if found is not None:
            out[value] = found
    return out


def spider_rows(root: Path, gradings: Path, series: tuple[str, ...] = ("t2",)) -> tuple[list[dict], list[str]]:
    """One row per graded disc of SPIDER's scans in the given series: patient, scan, disc (counted from the
    bottom), Pfirrmann grade and the three measurements. Also the problems met."""

    from .multidataset import load_image, spider_cases

    grades = read_pfirrmann(gradings)
    cases, problems = spider_cases(Path(root), series)
    rows = []
    for case in cases:
        patient = case.source_id.split("_")[0]
        if patient not in grades:
            problems.append(f"{case.source_id}: no grades")
            continue
        labels = np.rint(np.asarray(load_image(case.label).dataobj)).astype(np.int64)
        mask_discs = sorted(int(v) - 200 for v in np.unique(labels) if 201 <= v <= 225)
        aligned, shifted = align_grades(grades[patient], mask_discs)
        if not aligned:
            problems.append(f"{case.source_id}: no grade matches a masked disc")
            continue
        measured = scan_measurements(case.image, case.label, sorted(aligned))
        for value, grade in sorted(aligned.items()):
            if value not in measured:
                continue
            rows.append({"patient": patient, "scan": case.source_id, "disc": value - 200, "grade": grade,
                         "shifted": shifted, **measured[value]})
    return rows, problems


# ---------------------------------------------------------------------------------------------------------
# Agreement
# ---------------------------------------------------------------------------------------------------------

def confusion(truth, predicted, labels=GRADES) -> np.ndarray:
    """Counts with the true grade in rows and the predicted grade in columns."""

    index = {label: i for i, label in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for t, p in zip(truth, predicted):
        matrix[index[t], index[p]] += 1
    return matrix


def weighted_kappa(truth, predicted, labels=GRADES, weights: str = "quadratic") -> float:
    """Cohen's kappa with linear or quadratic disagreement weights (as sklearn's cohen_kappa_score)."""

    observed = confusion(truth, predicted, labels).astype(float)
    n = observed.sum()
    if n == 0:
        return math.nan
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / n
    i, j = np.indices(observed.shape)
    w = np.abs(i - j) if weights == "linear" else (i - j) ** 2
    denominator = float((w * expected).sum())
    return 1.0 - float((w * observed).sum()) / denominator if denominator else math.nan


def accuracy(truth, predicted) -> float:
    truth, predicted = np.asarray(truth), np.asarray(predicted)
    return float((truth == predicted).mean()) if truth.size else math.nan


def patient_bootstrap(truth, predicted, groups, statistic, resamples: int = 2000, seed: int = 0
                      ) -> tuple[float, float]:
    """A 95% interval for statistic(truth, predicted), resampling patients with replacement."""

    truth, predicted, groups = np.asarray(truth), np.asarray(predicted), np.asarray(groups)
    patients = np.unique(groups)
    members = {p: np.nonzero(groups == p)[0] for p in patients}
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(resamples):
        chosen = np.concatenate([members[p] for p in rng.choice(patients, size=patients.size, replace=True)])
        value = statistic(truth[chosen], predicted[chosen])
        if not math.isnan(value):
            values.append(value)
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def cross_validate(features: np.ndarray, grades: np.ndarray, groups: np.ndarray, folds: int = 5
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Out-of-fold predictions of the classifier and of the majority-grade baseline, and each disc's fold.
    GroupKFold keeps every patient's discs in one fold. Needs scikit-learn."""

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    predicted = np.zeros_like(grades)
    baseline = np.zeros_like(grades)
    fold_of = np.full(grades.shape, -1)
    for fold, (train, test) in enumerate(GroupKFold(n_splits=folds).split(features, grades, groups)):
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
        model.fit(features[train], grades[train])
        predicted[test] = model.predict(features[test])
        values, counts = np.unique(grades[train], return_counts=True)
        baseline[test] = values[np.argmax(counts)]
        fold_of[test] = fold
    return predicted, baseline, fold_of


def evaluate(rows: list[dict], folds: int = 5, resamples: int = 2000) -> dict:
    """The classifier's agreement with the Pfirrmann grades, cross-validated by patient. Aggregates only."""

    usable = [r for r in rows if all(isinstance(r[f], float) and math.isfinite(r[f]) for f in FEATURES)]
    features = np.array([[r[f] for f in FEATURES] for r in usable], dtype=float)
    grades = np.array([r["grade"] for r in usable], dtype=np.int64)
    groups = np.array([r["patient"] for r in usable])
    predicted, baseline, fold_of = cross_validate(features, grades, groups, folds)

    def report(prediction) -> dict:
        out = {"accuracy": round(accuracy(grades, prediction), 3),
               "kappa_linear": round(weighted_kappa(grades, prediction, weights="linear"), 3),
               "kappa_quadratic": round(weighted_kappa(grades, prediction), 3)}
        for name, statistic in (("accuracy", accuracy),
                                ("kappa_linear", lambda t, p: weighted_kappa(t, p, weights="linear")),
                                ("kappa_quadratic", weighted_kappa)):
            low, high = patient_bootstrap(grades, prediction, groups, statistic, resamples)
            out[f"{name}_95ci"] = [round(low, 3), round(high, 3)]
        return out

    per_fold = []
    for fold in range(folds):
        chosen = fold_of == fold
        per_fold.append({"fold": fold, "discs": int(chosen.sum()), "patients": int(np.unique(groups[chosen]).size),
                         "accuracy": round(accuracy(grades[chosen], predicted[chosen]), 3),
                         "kappa_quadratic": round(weighted_kappa(grades[chosen], predicted[chosen]), 3)})
    by_grade = {}
    for grade in GRADES:
        chosen = grades == grade
        if chosen.any():
            by_grade[str(grade)] = {"discs": int(chosen.sum()),
                                    **{f: round(float(np.median(features[chosen, k])), 3)
                                       for k, f in enumerate(FEATURES)}}
    correlations = {}
    try:
        from scipy.stats import spearmanr

        for k, f in enumerate(FEATURES):
            rho, p = spearmanr(features[:, k], grades)
            correlations[f] = {"spearman_rho": round(float(rho), 3), "p": float(p)}
    except ImportError:  # scipy is optional here
        pass
    return {
        "discs": int(grades.size), "patients": int(np.unique(groups).size), "left_out": len(rows) - len(usable),
        "shifted_patients": sorted({r["patient"] for r in rows if r["shifted"]}),
        "grades": {str(g): int((grades == g).sum()) for g in GRADES},
        "classifier": "multinomial logistic regression on the standardized measurements (scikit-learn defaults)",
        "features": list(FEATURES), "folds": folds, "split": "GroupKFold by patient",
        "model": report(predicted), "majority_baseline": report(baseline),
        "confusion_matrix": {"rows": "true grade 1-5", "columns": "predicted grade 1-5",
                             "counts": confusion(grades, predicted).tolist()},
        "per_fold": per_fold, "median_by_grade": by_grade, "spearman_with_grade": correlations,
        "canal_reference": {name: sum(1 for r in usable if r["canal_reference"] == name)
                            for name in ("near the disc", "central slices", "whole canal")},
    }


def fetch(name: str, path: Path, chunk: int = 64 << 20, retries: int = 6) -> None:
    """One file of SPIDER's Zenodo record, to path, in ranged pieces that resume after a dropped connection (one
    long request for the 3.7 GB images.zip can time out behind a gateway). Zenodo turns away clients without a
    user agent."""

    import shutil
    import time
    import urllib.error
    import urllib.request

    url = ZENODO.format(name=name)
    partial = path.with_name(path.name + ".part")
    have = partial.stat().st_size if partial.exists() else 0
    total, failures = None, 0
    while total is None or have < total:
        request = urllib.request.Request(url, headers={"User-Agent": "spinebench/1.0 (research)",
                                                       "Range": f"bytes={have}-{have + chunk - 1}"})
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                if response.status == 200:  # the server ignored the range: this is the whole file
                    with partial.open("wb") as handle:
                        shutil.copyfileobj(response, handle, 1 << 20)
                    break
                total = int(response.headers["Content-Range"].rsplit("/", 1)[1])
                with partial.open("ab") as handle:
                    shutil.copyfileobj(response, handle, 1 << 20)
            have, failures = partial.stat().st_size, 0
            if total > chunk:
                print(f"  {name}: {have / 2**20:.0f} of {total / 2**20:.0f} MB", flush=True)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as error:
            failures += 1
            if failures > retries:
                raise
            print(f"  {name}: {error}; retrying", flush=True)
            time.sleep(min(60, 2 ** failures))
            have = partial.stat().st_size if partial.exists() else 0
    partial.replace(path)


def download_spider(target: Path) -> None:
    """SPIDER's public release (doi:10.5281/zenodo.10159290) into target: radiological_gradings.csv, overview.csv,
    and images.zip and masks.zip unzipped into images/ and masks/. A few GB; what is already there is kept."""

    import zipfile

    target.mkdir(parents=True, exist_ok=True)
    for name in ("radiological_gradings.csv", "overview.csv", "masks.zip", "images.zip"):
        folder = target / name.removesuffix(".zip")
        if (target / name).exists() or (name.endswith(".zip") and folder.is_dir() and any(folder.rglob("*.mha"))):
            continue
        print(f"downloading {name} from Zenodo")
        fetch(name, target / name)
        if name.endswith(".zip"):
            with zipfile.ZipFile(target / name) as archive:
                archive.extractall(target)
            (target / name).unlink()


def main(argv: list[str] | None = None) -> int:
    """Run the grading on a local copy of SPIDER: images/, masks/ and radiological_gradings.csv in one folder, as
    the Zenodo record's archives unzip (doi:10.5281/zenodo.10159290)."""

    import argparse
    import json

    parser = argparse.ArgumentParser(prog="python -m spinebench.disc_grading", description=main.__doc__)
    parser.add_argument("spider", type=Path, help="the folder holding images/, masks/ and radiological_gradings.csv")
    parser.add_argument("--out", type=Path, default=Path("results_disc_grading"), help="where to write the results")
    parser.add_argument("--folds", type=int, default=5, help="cross-validation folds, split by patient")
    parser.add_argument("--series", default="t2", help="SPIDER series: t2 (sagittal T2, the default), t1 or t2_SPACE")
    parser.add_argument("--download", action="store_true",
                        help="first download SPIDER from Zenodo into the folder (a few GB; kept if already there)")
    args = parser.parse_args(argv)
    if args.download:
        download_spider(args.spider)

    gradings = next(iter(sorted(args.spider.rglob("radiological_gradings.csv"))), None)
    if gradings is None:
        parser.error(f"no radiological_gradings.csv under {args.spider}")
    rows, problems = spider_rows(args.spider, gradings, (args.series,))
    for problem in problems:
        print("  " + problem)
    if not rows:
        parser.error("no graded disc found")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "disc_features.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = evaluate(rows, folds=args.folds)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    model = summary["model"]
    print(f"{summary['discs']} discs from {summary['patients']} patients; grades {summary['grades']}")
    print(f"accuracy {model['accuracy']} {model['accuracy_95ci']}; weighted kappa linear {model['kappa_linear']} "
          f"{model['kappa_linear_95ci']}, quadratic {model['kappa_quadratic']} {model['kappa_quadratic_95ci']}; "
          f"majority grade: accuracy {summary['majority_baseline']['accuracy']}")
    print("confusion matrix (rows true grade 1-5, columns predicted 1-5):")
    for grade, row in zip(GRADES, summary["confusion_matrix"]["counts"]):
        print(f"  {grade}: {row}")
    print(f"written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
