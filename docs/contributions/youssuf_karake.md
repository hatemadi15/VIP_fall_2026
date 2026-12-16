# Youssuf Karake: individual contribution record

[Download the three-page contribution report (PDF)](youssuf_karake.pdf).

SpineBench contributions

Youssuf Karake, VIP Fall 2026. Individual contribution report, updated 16 December 2026.

My work covered preparing training data, running and tuning two public segmentation tools, training assigned nnU-Net folds, and producing the naive-pooling baseline used in the final comparison. I later completed an independent SPIDER disc-grading experiment and prepared an extension that connects predicted disc masks to degeneration grading. I also contributed to the paper, demonstration video and presentation.

Early-semester research and joint work

Heart-failure report. I analysed the Heart Failure Prediction dataset, reviewed its clinical variables and relevant machine-learning studies, and compared published methods and performance. My original heart-failure report is included in my individual submission. This research preceded the final spine project.

OCTDL and longitudinal CT with Omar. I worked jointly with Omar on OCTDL and the longitudinal CT project. I carried out runs through his account because I had no chat usage left on my own account. These were joint contributions to the earlier project, which did not become our final SpineBench result.

Data preparation and public-tool runs

Gold and Mixed datasets. I completed both preparation jobs on 5 November. Dataset 101 contained 332 expert training exams and 76 test images; dataset 102 contained 914 training exams, including 365 expert exams, and 76 test images. Both passed recorded integrity checks. These jobs supplied nnU-Net-compatible data for the earlier training experiments.

TotalSpineSeg. I processed all 490 usable expert exams with zero failures. The saved predictions supported the public-tool benchmark and were subsequently reused by Hatem in the two-stage baseline to provide anatomical levels.

SPINEPS. I processed 254 exams in the first session and resumed from the saved output for the remaining 236. All 490 completed with no failures or exams remaining. The team resolved the additional output-label values through source-code review.

Gold preparation

Mixed preparation

TotalSpineSeg predictions

SPINEPS predictions, final version 2

Record: Completed assignments, counts and downstream reuse

Development tuning and model training

TotalSpineSeg tuning. I tested body-conversion margins on 414 development exams. The chosen 2 mm margin gave mean body Dice 0.773 and disc Dice 0.750. The rule was selected before final test scoring.

SPINEPS tuning. Assigning endplates to the disc gave development disc Dice 0.8054, compared with 0.7546 when dropped; body Dice was 0.8301 in both settings. This supplied the development-selected output-conversion rule.

TotalSpineSeg tuning

SPINEPS tuning

Gold-model folds 2 and 3. I completed both 250-epoch folds across three saved sessions. Final mean validation Dice was 0.8794 and 0.8661. These were development-validation scores. The team later replaced this earlier configuration with the in-domain models on B’s split.

Gold folds 2 and 3, final version 3

Record: Tuning and Gold-fold completion

B7 naive pooling, dataset 202, fold 0. I completed 250 epochs over four sessions: 85, 89, 58 and 18 epochs. The run used 1,369 training and 338 validation cases, saved the final checkpoint and completed validation. Each session continued the preceding checkpoint. All four private notebooks were shared with Hatem as Can view.

B7 session 1

B7 session 2

B7 session 3

B7 session 4, final checkpoint

Record: B7 completion record

Contribution to the final comparison. Hatem subsequently generated and scored test predictions from my B7 checkpoint. It achieved macro Dice 0.872, body Dice 0.900, disc Dice 0.843 and level accuracy 0.536. The fold-0 B comparison achieved 0.886, 0.909, 0.863 and 0.992 respectively. My baseline therefore enabled the team to measure the effect of handling conflicting annotation protocols. Dice measures mask overlap, not diagnostic accuracy.

Record: Final benchmark tables and interpretation

Disc degeneration grading and final deliverables

Independent SPIDER replication, 15 December. I independently implemented and ran a CPU experiment using 210 patients and 1,454 expert-masked discs. It measured signal relative to the spinal-canal fluid surrogate, disc height and disc volume, then predicted five Pfirrmann grades using logistic regression with patient-grouped five-fold cross-validation. Exact-grade accuracy was 47.04%, quadratic weighted kappa 0.6759 and linear kappa 0.5337. I recorded the confusion matrix, fold checks, uncertainty, source provenance and reproducibility instructions. No patient appeared in both training and validation within a fold.

This is my separate replication. Hatem’s primary experiment achieved 48.2% accuracy and quadratic kappa 0.686 with a different documented protocol. I preserved his implementation and paper results. Both experiments use expert disc masks; they do not establish grading accuracy on automatically predicted masks.

Record: My replication, metrics and reproduction files

Pipeline extension, 16 December. I prepared a separate pipeline that extracts individual discs from B predictions, measures their height and volume, and predicts degeneration grades or records a quality-control abstention. It uses an MRI-estimated posterior fluid-reference ROI, so it can operate without an expert canal mask. Its separate expert-geometry feasibility experiment achieved 45.19% accuracy and quadratic kappa 0.6581. These are not end-to-end predicted-mask scores.

I added a patient-separated evaluator for the existing B out-of-fold predictions and an importable CPU notebook. Nine focused checks passed. I also prepared an opt-in training-data adapter for reviewer-confirmed lumbar anchors, preserving the original model and patient folds. Predicted-mask evaluation and anatomical-name retraining remain pending; I have not claimed that the lumbar model is already corrected.

Record: Pipeline implementation, measured results and next steps

Paper, video and presentation. I contributed with the team to writing the paper and preparing the demonstration video. I also prepared the 15-slide segmentation-and-grading presentation and uploaded it to the shared OneDrive folder on 16 December. It presents the completed benchmark and grading results and distinguishes them from pending pipeline validation.

What the final project achieved. The team delivered a six-tool benchmark, a level-aware nnU-Net trained across four datasets, and a local MRI demonstration application. The final five-fold B model achieved macro Dice 0.886 and cervical level accuracy 0.992. The added SPIDER experiments demonstrate internal disc-grading performance with expert masks. My completed baseline, tool outputs, tuning and replication support these results; the full predicted-mask degeneration pipeline is the next validation step.

Record: Team project, attribution and demonstrated scope

## Evidence and notebook links

- https://www.kaggle.com/code/youssufkarake/spinebench-prepare-gold
- https://www.kaggle.com/code/youssufkarake/spinebench-prepare-mix
- https://www.kaggle.com/code/youssufkarake/spinebench-tool-totalspineseg
- https://www.kaggle.com/code/youssufkarake/spinebench-tool-spineps
- https://github.com/hatemadi15/VIP_fall_2026/blob/main/runs_to_be_done/README.md
- https://www.kaggle.com/code/youssufkarake/spinebench-tune-totalspineseg
- https://www.kaggle.com/code/youssufkarake/spinebench-tune-spineps
- https://www.kaggle.com/code/youssufkarake/spinebench-train-gold-f23
- https://github.com/hatemadi15/VIP_fall_2026/blob/main/runs_to_be_done/reports/2026-11-08_A4-spineps_A6-gold-f23.md
- https://www.kaggle.com/code/youssufkarake/spinebench-b7-train
- https://www.kaggle.com/code/youssufkarake/spinebench-b7-train-s2
- https://www.kaggle.com/code/youssufkarake/spinebench-b7-train-s3
- https://www.kaggle.com/code/youssufkarake/spinebench-b7-train-s4?scriptVersionId=375712893
- https://github.com/hatemadi15/VIP_fall_2026/blob/main/runs_to_be_done/reports/2026-11-29_B7-train.md
- https://github.com/hatemadi15/VIP_fall_2026/blob/main/docs/semester_writeup_draft.md
- https://github.com/hatemadi15/VIP_fall_2026/blob/main/docs/semester_submission.md
- https://github.com/hatemadi15/VIP_fall_2026/blob/main/demo/submission/README.md
- https://github.com/hatemadi15/VIP_fall_2026/blob/main/runs_to_be_done/reports/2026-12-15_spider-disc-grading.md
- https://github.com/hatemadi15/VIP_fall_2026/blob/main/runs_to_be_done/reports/2026-12-16_disc-pipeline.md
