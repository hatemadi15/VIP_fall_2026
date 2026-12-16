# Lumbar disc segmentation and degeneration grading

**Status, 16 December 2026:** implementation and expert-geometry feasibility complete; private frozen-B prediction evaluation and new lumbar-name training are not yet run. Kaggle was signed out when checked. The frozen dataset 201 and its model weights remain unchanged.

## The goal and the two corrections

The intended product takes an MRI, segments individual discs and predicts their Pfirrmann degeneration grades. It must not present cervical placeholder names as lumbar anatomy. The [lumbar check](../runs_to_be_done/reports/2026-12-15_lumbar-check.md) found good level-agnostic disc overlap but poor lumbar names.

1. **Current output correction:** `disc_pipeline` extracts connected disc instances from B's disc classes, ignores their unreliable anatomical names and orders the visible instances from inferior to superior. It reports relative visible-disc identifiers. This prevents false level names; it does not repair the learned level predictions or verify an anatomical L5–S1 anchor.
2. **New training correction:** `lumbar_retraining` supports reviewed usual-anatomy SPIDER anchors in a new dataset, ID 203. Only reviewer-confirmed L5 anchors receive exact lumbar-name supervision. Unreviewed or ambiguous scans retain the original level-agnostic protocol. This is prepared code, not a completed retraining result.

## A grader that can run without an expert canal mask

The existing [primary grading experiment](../runs_to_be_done/reports/2026-12-15_disc-grading.md) uses an expert canal mask. That mask is unavailable for a new upload, and B has no canal output class. Reusing that grader without its reference would change the feature definition silently.

The new prototype therefore has a separate feature protocol, `posterior-fluid-roi-v1`. It uses the disc median intensity, central sagittal height and volume. Its reference is a bright MRI ROI 2–15 mm posterior to the disc's posterior 95th-percentile boundary, on three central sagittal slices, with a 10 mm superior/inferior margin. Both signals use the same scan-minimum correction. The brightest-quartile median is a **fluid-signal surrogate**, not a validated CSF segmentation. Anatomical distortion, narrow canals and fat can affect it. The pipeline abstains when the ROI is unavailable or geometry fails its checks.

This changed reference requires its own grader and validation. The code rejects the older expert-canal grader. Class probabilities are model outputs, not calibrated clinical confidence.

## Local inference

Use the existing repository environment plus `requirements-disc-grading.txt`, `nibabel` and `joblib`. Full model inference also needs the [app's dependencies](../spinebench/app/requirements.txt), authorized private B weights and a matching nnU-Net installation.

First fit the research grader from the public conventional-T2 SPIDER cohort:

```bash
python -m spinebench.train_disc_pipeline --root data/spider --output outputs/disc_pipeline
```

This writes a fitted grader under `outputs/disc_pipeline/private/disc_grader.joblib`. It also evaluates feature/classifier feasibility with **expert disc geometry**; these scores are not end-to-end predicted-mask scores. Keep the grader and per-disc files private.

For an authorized new MRI:

```bash
python -m spinebench.disc_pipeline --image scan.nii.gz --model spinebench_demo_model --grader outputs/disc_pipeline/private/disc_grader.joblib --output outputs/disc_inference --device cpu
```

Alternatively, replace `--model` with `--predicted-mask` pointing to an existing B prediction. The input must be a B fine-class mask, never an expert mask passed off as a prediction. Output is an LPS-oriented instance mask with physical coordinates and a per-disc grade/QC JSON file. Both remain private. MHA image input is converted to NIfTI before the app predictor runs.

## Patient-separated end-to-end evaluation

Use frozen B's existing SPIDER out-of-fold predictions from the private `hatemmadi/spinebench-b-collect` output. They include `predictions/spinebench-b-oof/folds.csv` and `spider/*.nii.gz`. No new segmentation training is required for this evaluation.

```bash
python -m spinebench.evaluate_disc_pipeline --root data/spider --predictions /path/to/predictions/spinebench-b-oof --features outputs/disc_pipeline/private/disc_features.csv --output outputs/disc_pipeline_evaluation
```

The evaluator checks the collection's fold manifest against B's patient-fold assignment, requires all 210 predictions and fits one grader for each B fold using expert features from **other patients only**. It then measures and grades B's predicted disc instances for the held-out patients. Expert masks are used only to match predictions and compute scores. Training on expert features and testing predicted geometry is a declared distribution shift.

Report disc-union Dice, spatial matching coverage, extra predicted instances and exact-grade accuracy over **all reference discs**. Missed and ungradable reference discs count as wrong. The 5×6 confusion matrix has a missed/ungradable column. Weighted kappa is conditional on matched, graded discs and must be presented with coverage. Relative disc ordering does not establish correct anatomical level naming.

An importable [CPU evaluation notebook](../kaggle/lumbar_disc_pipeline_cpu.ipynb) bundles the new modules while using the team's existing code and private data inputs. Keep its visibility private. Attach `hatemmadi/spinebench-code`, `hatemmadi/spider-lumbar-spine-mri`, and the private `hatemmadi/spinebench-b-collect` notebook output. It fits the new grader and evaluates cached B masks without GPU quota.

## Preparing genuinely corrected lumbar-name training

Create a private worklist using `write_anchor_worklist(cases, path)`. A qualified reviewer must check the lowest vertebra and transitional anatomy before marking a row `reviewed=true`, `lowest_vertebra=L5`, `anatomy_status=usual_confirmed`, with a reviewer name. Relative order and the lowest visible disc alone cannot rule out transitional anatomy. Ambiguous cases remain level-agnostic.

```python
from spinebench import kaggle
from spinebench.lumbar_retraining import prepare
cases, problems = kaggle.b_cases()
summary = prepare(cases, "private_reviewed_anchors.csv", "/kaggle/temp/nnUNet_raw",
                  dataset_id=203, workers=2, levels_dir="/path/to/development_totalspineseg_predictions")
```

Use the same development TotalSpineSeg inputs as B preparation so unrelated cervical supervision remains comparable. Fingerprint, plan and preprocess this **new** dataset using the existing [B-data instructions](../runs_to_be_done/handoffs/B-data.md); do not attach the old preprocessed dataset 201 as if it contained the corrected labels. Preserve the patient folds and split hash. The adapter refuses dataset IDs 201/202 and refuses to proceed with no verified anchors.

After preprocessing and quota checks, train dataset 203 with trainer `b`, initially fold 0, in a new private notebook. Follow the [B training runbook](../runs_to_be_done/handoffs/B-train.md) for session limits and continuation. Resume only the new dataset's saved checkpoint, never substitute frozen B's checkpoint. The repository estimate is about 30 GPU-hours per fold, not a measured runtime for the new dataset. Evaluate lumbar naming and disc overlap after training before claiming the learned naming problem is fixed.

## Sharing and presentation

Only aggregate results, code and documentation belong in GitHub. Patient tables, predictions, reviewer worklists and model artifacts remain private. The completed 15-slide `SpineBench_Segmentation_and_Grading.pptx` was uploaded and visibly verified in the shared **VIP – Fall 2026** OneDrive root at **2026-12-16 00:04:16 +02:00**. The deck separates completed expert-mask evidence from the pending end-to-end assessment.


## Access update, 16 December 2026, 03:07:50 +02:00

Youssuf's Kaggle login is restored and the account was verified. The private `hatemmadi/spinebench-b-collect` page returns “We can't find that page”, and the notebook is absent from the account's shared-notebook list. The current blocker is viewer access to that saved notebook output, not sign-in. Ask its owner to share it with `youssufkarake` as **Can view**, including the saved version containing the frozen B out-of-fold predictions and `folds.csv`. Then attach that output to the prepared private CPU evaluator. No new evaluation or GPU run was launched in this check.
