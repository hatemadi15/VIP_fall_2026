# Metrics: one protocol for every run

Agreed on 2026-11-13, after an independent review (Fable). Every model reports the same numbers, computed the same way, so that the rows of the paper's tables can be compared. That covers nnU-Net, B, the 2D U-Nets, YOLO26 and the public tools.

## How every run is scored

- **Predictions:** every model writes 3D NIfTI predictions on each exam's own grid, under `predictions/<model>/`. A 2D model stacks its slices back into a volume first.
- **Scoring:** the same `score` stage scores every model. Nobody computes their own numbers.
- **Statistics:** every metric is computed per exam, then averaged over exams. Confidence intervals and tests follow the plan, Section 5.6.

## What we report, against the list the team asked for

| Asked for | Reported as | Definition | In the code |
|---|---|---|---|
| Accuracy | **Level-identification accuracy**, and the off-by-one rate | The share of reference points whose predicted level equals the reference level; off by one = the neighbouring level | Yes |
| F1 | **Dice** per structure, which is the voxel F1; and **macro-F1 over levels** | Dice = 2TP / (2TP + FP + FN), foreground only. Macro-F1 = the mean F1 of the levels, from the level confusion matrix | Dice yes; macro-F1 to add |
| Precision | **Voxel precision and recall** per structure; **structure-detection precision and recall** | TP / (TP + FP) and TP / (TP + FN). A structure counts as detected when it overlaps its reference with IoU ≥ 0.5 | To add |
| Specificity | **Level-presence specificity** | Per exam and level: levels absent from the reference that the model also leaves out, over all absent levels | To add |
| AUC, ROC | **Not reported for segmentation** | The public tools output hard masks with no probability, so they have no curve. AUC and ROC are kept for a real classification task, such as optional direction D | — |

Also kept: normalized surface Dice at 2 mm, HD95, and the official slice-averaged Dice, for comparison with CSpineSeg's published numbers.

**Never reported:** voxel accuracy and voxel specificity. Background fills most of every image, so both come out at about 0.99 for every model and tell the reader nothing.

## Rules for comparing models

- **Same data:** every model uses B's cases and folds. 2D models use the one shared 2D export of B's data; nobody builds their own slices.
- **Choices on development data:** a model's settings are chosen on its development folds only. Test exams are scored once, after A is frozen on 11 December.
- **One confirmatory test:** B against M_mix is the paper's only confirmatory comparison. Every other row is descriptive.
