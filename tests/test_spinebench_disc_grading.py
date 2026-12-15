import math

import numpy as np
import pytest

from spinebench import disc_grading as dg


def test_read_pfirrmann_takes_either_header(tmp_path):
    path = tmp_path / "radiological_gradings.csv"
    path.write_text("Patient,IVD label,Modic,Pfirrman\n1,1,0,3\n1,2,0,4\n2,1,0,\n107,0,0,2\n", encoding="utf-8")
    assert dg.read_pfirrmann(path) == {"1": {1: 3, 2: 4}, "107": {0: 2}}
    path.write_text("Patient,IVD label,Pfirrman grade\n5,3,5\n", encoding="utf-8")
    assert dg.read_pfirrmann(path) == {"5": {3: 5}}


def test_align_grades_shifts_labels_counted_from_zero():
    assert dg.align_grades({1: 3, 2: 4, 3: 2}, [1, 2, 3]) == ({201: 3, 202: 4, 203: 2}, False)
    # patients 107 and 152 count from 0: shifted onto the masked discs
    assert dg.align_grades({0: 3, 1: 4, 2: 2}, [1, 2, 3]) == ({201: 3, 202: 4, 203: 2}, True)
    # from 0 but not as many grades as masked discs: no shift, and label 0 matches no disc
    assert dg.align_grades({0: 3, 1: 4}, [1, 2, 3]) == ({201: 4}, False)
    # a grade for a disc that is not masked is left out
    assert dg.align_grades({1: 3, 7: 5}, [1, 2]) == ({201: 3}, False)


def _scan(height_mm=8.0, length_mm=40.0, tilt_degrees=30.0, spacing=(3.0, 0.5, 0.5)):
    """A RAS volume with one tilted disc (value 201, intensity 40) in sagittal slices 3-7 and the canal (100,
    intensity 100) behind it."""
    shape = (11, 160, 160)
    labels = np.zeros(shape, np.int64)
    image = np.full(shape, 10.0)
    _, sy, sz = spacing
    y, z = np.meshgrid(np.arange(shape[1]) * sy, np.arange(shape[2]) * sz, indexing="ij")
    centre = (40.0, 40.0)
    angle = math.radians(tilt_degrees)
    along = (y - centre[0]) * math.cos(angle) + (z - centre[1]) * math.sin(angle)
    across = -(y - centre[0]) * math.sin(angle) + (z - centre[1]) * math.cos(angle)
    disc = (np.abs(along) <= length_mm / 2) & (np.abs(across) <= height_mm / 2)
    canal = (y >= 64) & (y <= 72)
    for x in range(3, 8):
        labels[x][canal] = 100
        labels[x][disc] = 201
    image[labels == 201] = 40.0
    image[labels == 100] = 100.0
    return image, labels, spacing, disc


def test_disc_measurements_on_a_tilted_disc():
    image, labels, spacing, disc = _scan()
    found = dg.disc_measurements(image, labels, labels == 100, spacing, 201)
    sx, sy, sz = spacing
    assert found["volume_ml"] == pytest.approx(5 * disc.sum() * sx * sy * sz / 1000)
    assert found["signal_ratio"] == pytest.approx(0.4)
    # SPIDER's stored intensities carry an offset (background -1000): measured from the image's minimum, the ratio
    # is the same as without the offset
    stored = image - 1000.0
    shifted = dg.disc_measurements(stored, labels, labels == 100, spacing, 201, zero=-1000.0)
    assert shifted["signal_ratio"] == pytest.approx(0.4)
    # from the stored values instead, the canal reference is negative and there is no ratio
    assert math.isnan(dg.disc_measurements(stored, labels, labels == 100, spacing, 201)["signal_ratio"])
    assert found["canal_reference"] == "near the disc"
    assert found["height_mm"] == pytest.approx(8.0, rel=0.1)  # not the vertical extent of a 30-degree tilt
    assert dg.disc_measurements(image, labels, labels == 100, spacing, 202) is None


def test_disc_height_does_not_depend_on_tilt():
    heights = []
    for tilt in (0.0, 20.0, 40.0):
        image, labels, spacing, _ = _scan(height_mm=10.0, tilt_degrees=tilt)
        heights.append(dg.disc_measurements(image, labels, labels == 100, spacing, 201)["height_mm"])
    assert max(heights) - min(heights) < 1.0
    assert all(h == pytest.approx(10.0, rel=0.1) for h in heights)


def test_weighted_kappa_and_confusion():
    truth = [1, 2, 3, 4, 5, 3, 3, 2]
    assert dg.weighted_kappa(truth, truth) == pytest.approx(1.0)
    assert dg.confusion([1, 2, 2], [1, 3, 2]).tolist()[1] == [0, 1, 1, 0, 0]
    predicted = [1, 3, 3, 3, 4, 2, 3, 2]
    sklearn = pytest.importorskip("sklearn.metrics")
    for weights in ("linear", "quadratic"):
        assert dg.weighted_kappa(truth, predicted, weights=weights) == pytest.approx(
            sklearn.cohen_kappa_score(truth, predicted, labels=list(dg.GRADES), weights=weights))


def _rows(patients=40, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(patients):
        for disc in range(1, 6):
            grade = int(rng.integers(1, 6))
            rows.append({"patient": str(p), "scan": f"{p}_t2", "disc": disc, "grade": grade, "shifted": False,
                         "signal_ratio": float(1.2 - 0.2 * grade + rng.normal(0, 0.05)),
                         "height_mm": float(12 - grade + rng.normal(0, 0.5)),
                         "volume_ml": float(rng.normal(15, 2)), "canal_reference": "near the disc"})
    return rows


def test_cross_validation_keeps_each_patient_in_one_fold():
    pytest.importorskip("sklearn")
    rows = _rows()
    features = np.array([[r[f] for f in dg.FEATURES] for r in rows])
    grades = np.array([r["grade"] for r in rows])
    groups = np.array([r["patient"] for r in rows])
    predicted, baseline, fold_of = dg.cross_validate(features, grades, groups, folds=5)
    for patient in np.unique(groups):
        assert np.unique(fold_of[groups == patient]).size == 1
    assert (fold_of >= 0).all()
    assert dg.accuracy(grades, predicted) > 0.8  # the synthetic grades follow the signal and the height
    assert np.unique(baseline).size <= 5


def test_evaluate_reports_the_agreed_measures():
    pytest.importorskip("sklearn")
    rows = _rows()
    rows.append({**rows[0], "height_mm": math.nan})  # a disc with a missing measurement is left out
    summary = dg.evaluate(rows, folds=5, resamples=200)
    assert summary["discs"] == 200 and summary["patients"] == 40 and summary["left_out"] == 1
    model = summary["model"]
    assert model["accuracy_95ci"][0] <= model["accuracy"] <= model["accuracy_95ci"][1]
    assert model["kappa_quadratic"] > summary["majority_baseline"]["kappa_quadratic"]
    assert np.array(summary["confusion_matrix"]["counts"]).sum() == 200
    assert sum(f["discs"] for f in summary["per_fold"]) == 200
