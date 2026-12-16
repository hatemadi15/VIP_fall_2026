# Disc segmentation-to-grading pipeline: completed work and remaining validation

**Owner:** Youssuf Karake. **Recorded:** 16 December 2026, Beirut (UTC+02:00). Local CPU, no new GPU training. Status: expert-geometry feasibility completed; predicted-mask validation and lumbar-name retraining pending.

## Direction checked against the repository

The [lumbar check](2026-12-15_lumbar-check.md), completed by Hatem, reports SPIDER level-agnostic Dice of 0.927 for vertebrae and 0.901 for discs. The main lower-back failure is anatomical naming. This work follows its proposed reviewed L5/L5-S1 anchoring direction while retaining the frozen B benchmark. It does not claim that the segmentation weights have been corrected.

The supervisor's three-feature SPIDER expert-mask grading request was already completed by Hatem's [primary experiment](2026-12-15_disc-grading.md), with a separate [Youssuf replication](2026-12-15_spider-disc-grading.md). Those results remain unchanged. This extension addresses the remaining transition from expert-mask measurements to predicted-disc inference.

## Implemented and checked

- MRI plus B prediction to connected disc instances, physical height/volume, MRI-only posterior reference signal, and five-grade classifier or explicit abstention. Unverified cervical labels are not presented as lumbar anatomy; outputs use relative visible-disc order.
- Separate feature protocol and separately fitted grader. The bright posterior ROI is an unvalidated fluid-signal surrogate, not the expert spinal-canal reference used in the supervisor's original experiment. These scores must remain separate.
- Evaluator for frozen B's private out-of-fold SPIDER predictions. Checks patient-fold provenance, requires the complete cohort, fits each classifier on other patients, and counts missed/ungradable reference discs as incorrect. Reports union Dice, coverage, extra instances, accuracy, conditional weighted kappa and a 5-by-6 confusion matrix.
- Opt-in reviewed-anchor adapter for new dataset 203. No unreviewed or transitional anatomy is assigned an exact L5 anchor. Existing dataset 201/202 and folds remain unchanged. This is prepared training code, not a trained model.
- Nine focused tests pass: physical units, equivalent image orientation, signal offsets, abstention, incompatible grader rejection, missing-disc penalties, fold provenance, anatomical-name handling and reviewed-only supervision.

## Actual completed CPU experiment

The new posterior-ROI grader used 210 SPIDER patients and 1,454 expert-masked discs, five patient-grouped folds, with no patient overlap. Exact-grade accuracy: **45.19%**; quadratic weighted kappa: **0.6581**; linear weighted kappa: **0.5142**. Majority baseline: **28.75%**. Seven grading entries lacked a matched mask or grade. Execution record: 15 December 2026, 23:54:28 +02:00 (summary creation).

These are **expert-disc-geometry feasibility results**, not predicted-mask or corrected-model performance. Different references and protocols mean they cannot be ranked as a controlled comparison with the primary 48.2% / 0.686 or independent 47.04% / 0.6759 results.

[Summary and uncertainty](2026-12-16_disc-pipeline/summary.json), [fold metrics](2026-12-16_disc-pipeline/folds.json), [confusion matrix](2026-12-16_disc-pipeline/confusion_matrix.csv). Split fingerprint: `6d35600afe23e3e58767e430beac5df9484ca29f2188457c5a0a049377dddb18`.

## Remaining steps

1. Restore authorized Kaggle access and attach frozen B-collect predictions. Run the [CPU notebook](../../kaggle/lumbar_disc_pipeline_cpu.ipynb); no new segmentation training is needed for this evaluation. Private predictions and checkpoints are not available locally; Kaggle was signed out when checked. The notebook is prepared, not launched.
2. Review the predicted-mask results and failures before claiming that the full pipeline works. The existing demo page has not yet been wired to this new CLI grader.
3. If exact lumbar names are required, obtain qualified review of usual L5 anchors and transitional anatomy, prepare new dataset 203, then preprocess/train/evaluate it. The B runbook estimates approximately 30 GPU-hours per fold. No new training was launched, and no corrected lumbar-name result exists.

## Presentation and records

The 15-slide PowerPoint was uploaded and visibly verified in the shared VIP - Fall 2026 OneDrive root at **16 December 2026, 00:04:16 +02:00**. It distinguishes completed results from pending validation. SHA-256: `f9a046f45029b9fd656e864e9070200650a2da36741c1d978ede636b724aa0df`.

See the [implementation and run guide](../../docs/lumbar_disc_pipeline.md) and [Youssuf contribution record](../../docs/contributions/youssuf_karake.md). Patient-level tables, scans, masks and fitted models remain private; GitHub receives code, aggregate metrics and documentation only.


## Access update, 16 December 2026, 03:07:50 +02:00

Youssuf's Kaggle login is restored and the account was verified. The private `hatemmadi/spinebench-b-collect` page returns “We can't find that page”, and the notebook is absent from the account's shared-notebook list. The current blocker is viewer access to that saved notebook output, not sign-in. Ask its owner to share it with `youssufkarake` as **Can view**, including the saved version containing the frozen B out-of-fold predictions and `folds.csv`. Then attach that output to the prepared private CPU evaluator. No new evaluation or GPU run was launched in this check.
