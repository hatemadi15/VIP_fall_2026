# Disc degeneration grading on SPIDER

- **Who:** Hatem.
- **Asked by:** Hadi, 15 December: add automatic disc degeneration grading on MRI to the submission. It uses SPIDER's sagittal T2 scans, expert disc masks and Pfirrmann grades. For each disc it measures the signal relative to the spinal canal fluid, the height and the volume. A simple classifier predicts the grade, cross-validated by patient, and the run reports accuracy, weighted kappa and the confusion matrix.
- **Notebook:** `hatemmadi/spinebench-disc-grading`, version 2 (15 December, CPU, private). Version 1 is the first run, described below.
- **Stage and options:** `"disc-grading"`, `{}`, code version 47 (version 1 used code 46). Code: `spinebench/disc_grading.py`.
- **Inputs:** `hatemmadi/spinebench-code` and `hatemmadi/spider-lumbar-spine-mri`.
- **Time:** 19:51 to 19:54 UTC, of which 173 s measuring. No errors, and no scan met a problem.

## How it is measured

All of this was fixed before any grade was read.

- **Discs.** Every graded disc on SPIDER's `t2` series, one scan per patient.
  - Grading label k is mask value 200 + k.
  - Patients 107 and 152 number their grades from 0. With as many grades as masked discs, their grades were shifted by one, as in the demo.
- **Signal.**
  - **The disc:** its mean intensity in its three central sagittal slices (the slice where it is largest, and its two neighbours).
  - **The reference:** the median intensity of the canal (mask value 100) in the same slices, within 10 mm above and below the disc.
  - **The ratio:** both are measured from the image's zero level, its minimum.
  - **The canal reference came from:** near the disc for 1,366 discs, the central slices for 33 and the whole canal for 55.
- **Height:** in the mid-sagittal slice, the disc's area divided by its length along its first principal axis.
- **Volume:** the mask's volume.
- **Classifier:** multinomial logistic regression (scikit-learn's defaults) on the three standardized measurements.
- **Cross-validation:** GroupKFold by patient, five folds.
- **Intervals:** 95% patient-level bootstrap, 2,000 resamples.
- **Baseline:** each fold's most common training grade.

## Result

1,454 discs from 210 patients, with none left out. Grades 1 to 5: 220, 341, 418, 291 and 184 discs.

| Out of fold | Accuracy | Weighted kappa, linear | Weighted kappa, quadratic |
|---|---|---|---|
| Logistic regression | 0.482 [0.448, 0.516] | 0.525 [0.483, 0.564] | 0.686 [0.642, 0.726] |
| Most common grade | 0.287 | 0 | 0 |

**Confusion matrix** (rows: true grade 1 to 5; columns: predicted grade 1 to 5):

| True \ predicted | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| 1 | 77 | 106 | 27 | 8 | 2 |
| 2 | 37 | 154 | 144 | 3 | 3 |
| 3 | 11 | 64 | 256 | 74 | 13 |
| 4 | 2 | 15 | 94 | 135 | 45 |
| 5 | 0 | 7 | 30 | 68 | 79 |

- **Within one grade:** 1,333 of the 1,454 predictions (91.7%).
- **Recall by grade:** 0.35, 0.45, 0.61, 0.46 and 0.43.
- **Per fold** (42 patients each): accuracy 0.514, 0.509, 0.443, 0.440 and 0.505; quadratic kappa 0.724, 0.702, 0.622, 0.650 and 0.716.
- **Median by grade, 1 to 5:**
  - signal ratio: 0.499, 0.352, 0.231, 0.141 and 0.133;
  - height (mm): 5.66, 5.88, 6.33, 5.72 and 4.47;
  - volume (mL): 5.50, 6.43, 8.15, 7.45 and 6.23.
- **Spearman with the grade:**
  - signal ratio −0.676 (p < 10⁻¹⁹⁰);
  - height −0.166 (p 2 × 10⁻¹⁰);
  - volume +0.108 (p 4 × 10⁻⁵).

## The first run, and the fix

**What went wrong.** Version 1 (code 46, 19:37 UTC) divided the stored intensities directly.
- **Its result:** 1,451 discs (3 left out), accuracy 0.447 [0.412, 0.481], quadratic kappa 0.573 [0.516, 0.624].
- **Why it was suspect:** its median ratio was negative for grades 3 to 5.

**The intensity check** (`hatemmadi/spinebench-spider-intensity`, version 1, CPU, private) found the cause:
- **188 of SPIDER's 210 T2 scans** are stored as signed 16-bit integers with negative values. Every one inspected has its background at −1000 and its maximum at 3,096.
- **The other 22** are unsigned, with the background at 0.

**The fix.** Code 47 measures both intensities from each image's minimum, which is what a ratio to the canal fluid means. A unit test pins it. No other choice changed.

## What this supports, and what it does not

- **It supports** that three measurements from the image and the expert mask predict one radiologist's Pfirrmann grade well above chance, cross-validated by patient. The signal ratio does most of the work.
- **It does not support** an end-to-end grader. The measurements use the expert masks, not B's segmentation, and the grades come from one radiologist.
- **A published model on SPIDER** (Patil et al., Sci Rep 2026) reports 0.60 accuracy with radiomics and deep features. It used another split and many more features, so the numbers are not directly comparable.
- **SPIDER is lumbar**, and no cervical grades exist in our data.

## Reproduce

- **Locally, from Zenodo:** `python -m spinebench.disc_grading data/spider --download` (README, step 3).
  - **The full local run on 15 December** (46 minutes, nearly all of it downloading) found the same 1,454 discs and the same measurements: every median and correlation is identical.
  - **Its scores differ slightly:** accuracy 0.486 [0.453, 0.518] and quadratic kappa 0.687 [0.643, 0.726], against 0.482 and 0.686 on Kaggle.
  - **The reason:** scikit-learn's GroupKFold assigned the patients to folds of the same sizes but different membership. The local session had version 1.9.1, and Kaggle's version differs.
- **On Kaggle:** stage `disc-grading` with SPIDER attached.
- **What leaves Kaggle:** the per-disc table (`disc_features.csv`) stays there. Only `summary.json` (aggregates) is copied to `docs/report/tables/`.
