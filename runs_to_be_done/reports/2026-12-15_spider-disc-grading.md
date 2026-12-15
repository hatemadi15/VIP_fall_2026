# SPIDER automatic disc degeneration grading â€” completed report

**Contributor:** Youssuf Karake. **Run:** local CPU, no Kaggle GPU quota used.  
**Analysis started:** 2026-12-15T21:58:21+02:00.  
**Analysis ended:** 2026-12-15T22:10:37+02:00. **Analysis wall time:** 12.3 minutes, excluding acquisition.  
**Status:** completed; five patient-grouped folds, aggregate results below.

## Primary result and this independent replication

Hatem published the primary experiment while this local run was finishing: [his run report](2026-12-15_disc-grading.md) reports **48.2% accuracy and 0.686 quadratic weighted kappa** on the same cohort. His implementation, paper figures and main results remain unchanged. The numbers below belong to **Youssuf's separately implemented replication protocol**, not to Hatem's run. [The method comparison](../../docs/spider_disc_grading.md#relationship-to-the-primary-submission) explains the different intensity/height definitions, folds and class weights. These are not a controlled model comparison and must not be merged.

## Requested addition and achieved result

Implemented automatic prediction of expert Pfirrmann grade 1â€“5 from three MRI measurements: disc signal relative to bright spinal-canal fluid, disc height and disc volume. This is a standalone experiment on SPIDER's lumbar-focused sagittal T2 scans using expert masks. It does not measure B's segmentation performance, fix lower-lumbar segmentation failures, or validate cervical degeneration grading.

| Out-of-fold metric | Estimate (patient-bootstrap 95% interval) |
|---|---|
| Exact-grade accuracy | 47.04% (43.92â€“50.21%) |
| Quadratic weighted Cohen's kappa | 0.6759 (0.6262â€“0.7155) |
| Linear weighted Cohen's kappa | 0.5337 (0.4930â€“0.5706) |

The training-fold majority-grade baseline achieved **28.75% accuracy**, quadratic weighted kappa **0.0000**. Mean accuracy with equal weight per patient was **47.08%**. The headline accuracy weights each included disc equally; it is exact agreement on the expert grade, not a segmentation Dice score.

## Data and checks

- Source: [official SPIDER release, Zenodo 10159290](https://zenodo.org/records/10159290), CC BY 4.0; [data descriptor](https://doi.org/10.1038/s41597-024-03090-w). The original release was used rather than a resized third-party mirror.
- All **210** conventional `_t2` imageâ€“mask pairs acquired and verified by archive-member size and CRC. T1 and T2-SPACE were excluded before modelling. No files silently skipped due to incomplete acquisition.
- **210 patients**, **1454 included discs**; **210 scans** with included discs. Counts: grade 1: 220, grade 2: 341, grade 3: 418, grade 4: 291, grade 5: 184.
- Exclusions: **grade_without_disc_mask: 7**. This is the complete declared conventional-T2 cohort after these feature/label checks, not the hidden SPIDER challenge test set.
- Matching image/mask grids and physical units checked; **14** mildly oblique acquisitions retained without interpolation (maximum axis tilt **6.30Â°**). The **2** documented zero-based grading cases were corrected only after complete label-set agreement.
- Scan intensity floors: `{"-1000.0": 188, "0.0": 22}`. A common scan-floor correction handles the release's negative-offset storage without discarding dark disc voxels.
- Canal-fluid references: `{"local_canal": 1362, "scan_canal": 92}`. Bright eroded-canal intensity is a CSF surrogate, not an expert-isolated fluid mask.
- Every patient belongs to one held-out fold only. All five folds have **zero train/test patient overlap**. Scaling is fitted on training patients only.

## Method

For each expert disc mask, compute the median intensity after subtracting the scan's minimum intensity, divided by the similarly corrected median of the brightest quartile in an eroded expert canal ROI. The local ROI covers the disc's largest sagittal slice and two adjacent slices, with a 10 mm superior/inferior margin; a whole-canal fallback is counted explicitly. Measure central sagittal thickness along the disc's PCA short axis in millimetres, and full 3D mask volume in mL. Height is a reproducible geometric feature rather than a validated clinical height measure.

Fit `StandardScaler` and multinomial `LogisticRegression(C=1, class_weight="balanced", max_iter=5000)` within each of five patient-grouped folds. These three measurements are the only predictors: no pathology labels, demographics, patient IDs, disc indices or grades enter the features. No hyperparameter search or outcome-guided model selection was performed. Seed: **20261215**. Intervals use **1,000 patient-cluster bootstrap resamples of the fixed out-of-fold predictions**; they do not refit models or establish external validity.

## Confusion matrix

Rows are expert grades; columns are predicted grades. All 1454 included discs are represented exactly once.

| Expert \ Predicted | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| 1 | 143 | 36 | 20 | 11 | 10 |
| 2 | 100 | 128 | 86 | 19 | 8 |
| 3 | 39 | 75 | 149 | 114 | 41 |
| 4 | 10 | 15 | 46 | 133 | 87 |
| 5 | 2 | 6 | 8 | 37 | 131 |

![Patient-grouped out-of-fold confusion matrix](2026-12-15_spider-disc-grading/confusion_matrix.png)

## Fold checks

| Fold | Train patients | Held-out patients | Held-out discs | Accuracy | Quadratic kappa | Patient overlap |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 168 | 42 | 291 | 46.05% | 0.7028 | 0 |
| 1 | 168 | 42 | 292 | 48.63% | 0.7148 | 0 |
| 2 | 168 | 42 | 289 | 43.60% | 0.6633 | 0 |
| 3 | 168 | 42 | 292 | 48.97% | 0.7257 | 0 |
| 4 | 168 | 42 | 290 | 47.93% | 0.5753 | 0 |

## Measurement ranges

| Feature | Min | 25th percentile | Median | 75th percentile | Max |
|---|---:|---:|---:|---:|---:|
| disc_to_csf_signal | 0.0000 | 0.1028 | 0.1698 | 0.2536 | 1.1464 |
| disc_height_mm | 0.5237 | 5.2337 | 6.5757 | 8.2317 | 18.1664 |
| disc_volume_ml | 1.1765 | 4.9008 | 6.9775 | 9.3928 | 29.1669 |

## Reproduce and inspect

- [Protocol and local/Kaggle CPU commands](../../docs/spider_disc_grading.md).
- [Analysis code](../../spinebench/disc_grading_replication.py), [source downloader](../../scripts/fetch_spider_t2.py), [seven verification tests](../../tests/test_disc_grading_replication.py).
- [Machine-readable results](2026-12-15_spider-disc-grading/summary.json), [per-fold metrics](2026-12-15_spider-disc-grading/folds.json), [confusion-matrix CSV](2026-12-15_spider-disc-grading/confusion_matrix.csv), [fold model coefficients](2026-12-15_spider-disc-grading/fold_coefficients.json).
- [Public release provenance](2026-12-15_spider-disc-grading/source_record.json), [execution times](2026-12-15_spider-disc-grading/run_timing.json), [pinned direct dependencies](2026-12-15_spider-disc-grading/requirements-lock.txt). Python: **3.12.14**.
- Patient split fingerprint: `6d35600afe23e3e58767e430beac5df9484ca29f2188457c5a0a049377dddb18`. Input metadata, original execution-module and renamed repository-module hashes are in the summary; the renamed module preserves the computations. Private per-disc predictions, measurements and input-file hashes remain local under `outputs/spider_disc_grading/private/`; images, masks and patient-level files are not uploaded to GitHub.

## Scope for the submission

This satisfies the requested feature-based grading experiment and reports its measured internal cross-validation performance. Expert masks are available at evaluation time; using predicted masks would require a separate end-to-end assessment. The experiment uses the public lumbar-focused SPIDER cohort and cannot establish cervical/full-spine degeneration accuracy or alter the existing A/B benchmark claims. The existing frozen benchmark and its held-out tests were not read or changed for this experiment.
