"""Synthetic geometry and patient-leakage checks; not evidence of real accuracy."""
import unittest
import tempfile
from pathlib import Path
import numpy as np
from spinebench.disc_grading_replication import disc_features, evaluate, height_mm, match_grades, load_scan, metric_values


class DiscGradingTests(unittest.TestCase):
    def test_numbering(self):
        self.assertEqual(match_grades("1", {1: 3, 2: 4}, [201, 202]), ({201: 3, 202: 4}, 0))
        self.assertEqual(match_grades("107", {0: 3, 1: 4}, [201, 202]), ({201: 3, 202: 4}, 1))
        with self.assertRaises(ValueError):
            match_grades("107", {0: 3, 1: 4}, [201, 202, 203])
        with self.assertRaises(ValueError):
            match_grades("9", {0: 3}, [201])

    def test_physical_height_and_volume(self):
        plane = np.zeros((60, 60), bool)
        plane[10:50, 20:30] = True
        self.assertAlmostEqual(height_mm(plane, [0.5, 1.0]), 10.0)
        image = np.zeros((7, 60, 60))
        mask = np.zeros(image.shape, np.int32)
        mask[1:6, 10:50, 20:30] = 201
        mask[1:6, 51:59, 5:55] = 100
        image[mask == 201] = 50
        image[mask == 100] = 100
        features = disc_features(image, mask, np.array([2.0, .5, 1.0]), 201)
        self.assertAlmostEqual(features["disc_to_csf_signal"], .5)
        self.assertAlmostEqual(features["disc_volume_ml"], 2.0)
        self.assertAlmostEqual(features["disc_height_mm"], 10.0)
        shifted = disc_features(2 * image - 1000, mask, np.array([2.0, .5, 1.0]), 201)
        self.assertAlmostEqual(shifted["disc_to_csf_signal"], features["disc_to_csf_signal"])

    def test_missing_canal_rejected(self):
        mask = np.zeros((7, 60, 60), np.int32)
        mask[:, 10:50, 20:30] = 201
        with self.assertRaisesRegex(ValueError, "canal"):
            disc_features(np.ones(mask.shape), mask, np.ones(3), 201)

    def test_grid_mismatch_rejected(self):
        import SimpleITK as sitk
        with tempfile.TemporaryDirectory() as directory:
            image = sitk.GetImageFromArray(np.ones((5, 6, 7), np.float32))
            mask = sitk.GetImageFromArray(np.ones((5, 6, 7), np.uint16))
            mask.SetSpacing((1, 1, 2))
            a, b = Path(directory) / "image.mha", Path(directory) / "mask.mha"
            sitk.WriteImage(image, str(a))
            sitk.WriteImage(mask, str(b))
            with self.assertRaisesRegex(ValueError, "grid_mismatch"):
                load_scan(a, b)

    def test_metrics_perfect_agreement(self):
        self.assertEqual(metric_values([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]),
                         dict(accuracy=1.0, quadratic_weighted_kappa=1.0, linear_weighted_kappa=1.0))

    def test_oblique_native_grid_preserves_voxels_and_spacing(self):
        import SimpleITK as sitk
        with tempfile.TemporaryDirectory() as directory:
            array = np.arange(5*6*7,dtype=np.float32).reshape(5,6,7)
            image = sitk.GetImageFromArray(array)
            mask = sitk.GetImageFromArray(np.ones(array.shape,np.uint16))
            theta = np.deg2rad(6.3)
            direction = (1.,0.,0.,0.,float(np.cos(theta)),float(-np.sin(theta)),0.,float(np.sin(theta)),float(np.cos(theta)))
            for obj in (image,mask):
                obj.SetDirection(direction)
                obj.SetSpacing((4.,.6,.7))
            a,b=Path(directory)/"image.mha",Path(directory)/"mask.mha"
            sitk.WriteImage(image,str(a));sitk.WriteImage(mask,str(b))
            actual,labels,spacing,geometry=load_scan(a,b,with_geometry=True)
            np.testing.assert_array_equal(actual,array.transpose(2,1,0))
            np.testing.assert_allclose(spacing,[4.,.6,.7])
            self.assertTrue((labels==1).all())
            self.assertAlmostEqual(geometry["native_axis_tilt_degrees"],6.3)

    def test_every_patient_stays_in_one_fold(self):
        rows = []
        rng = np.random.default_rng(42)
        for patient in range(40):
            for disc in range(5):
                grade = (patient + disc) % 5 + 1
                rows.append(dict(patient=str(patient), grade=grade, disc_to_csf_signal=float(rng.random()),
                                 disc_height_mm=float(rng.uniform(2, 10)), disc_volume_ml=float(rng.uniform(1, 4))))
        summary, folds, predictions, _ = evaluate(rows, bootstraps=20)
        for patient in range(40):
            self.assertEqual(len({r["fold"] for r in predictions if r["patient"] == str(patient)}), 1)
        self.assertEqual(sum(map(sum, summary["confusion_matrix"])), len(rows))
        self.assertEqual(sum(f["test_discs"] for f in folds), len(rows))
        self.assertTrue(all(f["patient_overlap"] == 0 for f in folds))


if __name__ == "__main__":
    unittest.main()
