# SPIDER MRI disc degeneration grading: independent replication

This CPU experiment addresses the requested addition: predict expert Pfirrmann grades 1â€“5 using three measurements from conventional sagittal T2 MRI and expert disc masks. It is a separate lumbar grading experiment. It does not evaluate B's predicted masks or establish cervical or full-spine segmentation performance.

## Reproduce locally

From the repository root, using Python 3.12 or later:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate; Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements-disc-grading.txt
python scripts/fetch_spider_t2.py data/spider --workers 4
python -m unittest discover -s tests -p test_disc_grading_replication.py -v
python -m spinebench.disc_grading_replication --root data/spider --output outputs/spider_disc_grading
```

The downloader selects all 210 conventional `_t2` series from the official overview, excluding T1 and T2-SPACE. It fetches only the selected members from the published archives, verifies their ZIP size and CRC, and resumes verified files on another invocation. The official source is [Zenodo record 10159290](https://zenodo.org/records/10159290), licensed CC BY 4.0. Attribution: van der Graaf, J.W., van Hooff, M.L., Buckens, C.F.M. et al. [Lumbar spine segmentation in MR images: a dataset and a public benchmark](https://doi.org/10.1038/s41597-024-03090-w). *Scientific Data* 11, 264 (2024).

The completed report's `requirements-lock.txt` records the exact direct dependency versions used; install it instead of the broad requirements file when comparing a reproduction to the reported numbers.

Alternatively, attach the team's private [SPIDER Kaggle dataset](https://www.kaggle.com/datasets/hatemmadi/spider-lumbar-spine-mri) and repository code in a CPU notebook, install the same requirements, then use its mounted folder as `--root`. The runner accepts `images/` and `masks/` directly or their nested `images/images/` and `masks/masks/` layout. Both CSVs must be at the root. No GPU is required.

## Frozen measurement and evaluation protocol

- **Inputs:** one conventional T2 series per patient, its expert segmentation and the expert `Pfirrman grade` column. Other pathology annotations, patient demographics, scan identifiers and disc numbers are never classifier predictors.
- **Matching:** spinal canal label 100; disc labels 201â€“225; IVD index `k` normally maps to mask `200+k`. The repository's two documented zero-based grading exceptions are shifted by one only if the entire shifted label set agrees with the masks. Unresolved zero-based numbering fails the run. Missing grades or unmatched masks are explicitly excluded and counted.
- **Geometry:** require matching image/mask size, origin, spacing and direction. Permute/flip both to the closest LPS orientation without interpolation; preserve mild acquisition obliquity in the native grid. Require orthonormal direction cosines and integer masks. Physical in-plane distances, PCA thickness and voxel volume are invariant to this rigid rotation; sagittal slice selection and the local canal margin follow the native acquisition axes. Record the maximum axis tilt. Use physical voxel spacing throughout.
- **Signal:** first subtract the scan's minimum finite intensity from disc and canal values. The public release contains negative-offset storage (observed range âˆ’1000 to 3096) as well as zero-based storage, so dividing raw stored values or discarding negative disc voxels is inappropriate. The common floor is an image-background surrogate, not a calibrated physical zero. Divide the median finite intensity over the expert disc by the median of the brightest quartile in the expert spinal-canal mask after 0.5 mm physical erosion, both after this correction. Use the disc's largest sagittal slice and its two adjacent slices, with a 10 mm superior/inferior margin. If fewer than 50 valid canal voxels remain, use the eroded canal over the scan. The bright canal region is a **CSF signal surrogate**, because the canal mask also contains neural tissue; it is not a separate expert CSF annotation. ROI choice and intensity correction use no grade information.
- **Height:** choose the sagittal slice with the largest disc area. Fit principal axes in physical in-plane coordinates. Along the disc's long axis, use the central 50% and bins of the smaller in-plane voxel spacing. Measure thickness along the short axis in each bin, including projected voxel width; take the median. This is an explicit geometric height feature, not a validated clinical height measurement.
- **Volume:** all voxels in the expert disc mask multiplied by voxel volume, converted from mmÂ³ to mL. This is visible segmented volume; a disc truncated by the acquisition field of view need not represent its full anatomical volume.
- **Model:** standardized signal ratio, height and volume only; multinomial logistic regression with `C=1`, balanced class weights and up to 5,000 solver iterations. No outcome-guided feature selection, tuning or model search.
- **Validation:** five-fold `StratifiedGroupKFold`, patient as the grouping unit, shuffled with seed 20261215. Fit scaling and classification using training patients only. Every included disc gets exactly one prediction from a model that did not train on its patient. Compare with a majority-grade baseline trained separately within each fold.
- **Reporting:** pooled out-of-fold exact-grade accuracy, quadratic weighted Cohen's kappa (primary weighted kappa), linear weighted kappa, ordered 5Ã—5 confusion matrix and per-fold counts. Also report patient-mean accuracy. The 95% intervals resample patients with all their discs, 1,000 times; these describe uncertainty of the fixed out-of-fold predictions, not a new external validation or repeated model fitting.

## Outputs and sharing

`outputs/spider_disc_grading/aggregate/` contains summary JSON, fold metrics, fold coefficients, and the confusion matrix as CSV and PNG. Only reviewed aggregate artifacts are copied to the repository report folder.

`outputs/spider_disc_grading/private/` contains per-disc features, exclusions, input hashes and out-of-fold predictions. Keep these files and all images/masks outside Git. `outputs/` and `data/` are ignored by the repository.

The result estimates internal grading performance **given expert masks**. An end-to-end application would need a separate evaluation using predicted masks and their failure cases. Lumbar expert grades cannot validate cervical degeneration grades. This experiment does not alter the existing B benchmark's held-out scores or split protocol.

## Relationship to the primary submission

Hatem concurrently completed the [primary experiment](../runs_to_be_done/reports/2026-12-15_disc-grading.md), implemented in `spinebench/disc_grading.py`: 48.2% accuracy and 0.686 quadratic weighted kappa. This independently developed local run is retained as a **separate replication protocol**, under `spinebench/disc_grading_replication.py`, with 47.04% accuracy and 0.6759 quadratic weighted kappa on the same 210-patient/1,454-disc cohort. It does not replace his implementation, run record, paper figures or scores.

| Choice | Primary experiment (Hatem) | Independent replication (Youssuf) |
|---|---|---|
| Disc intensity | Mean over three central sagittal slices | Median over the full expert disc mask |
| Canal reference | Median canal signal, tiered local fallback | Median brightest quartile after 0.5 mm erosion, local/scan fallback |
| Height | Sagittal area divided by PCA long-axis length | Median short-axis thickness in central 50% of disc |
| Patient folds | GroupKFold | Shuffled StratifiedGroupKFold, seed 20261215 |
| Class weights | Default | Balanced |
| Patient bootstrap | 2,000 resamples | 1,000 resamples |

Both use scan-floor-corrected intensity, physical volume, three features, training-fold standardization and logistic regression. Different feature definitions, folds and weights mean the scores are not a controlled head-to-head model comparison and must not be merged. Both are internal evaluations with expert masks, not end-to-end predicted-mask grading.
