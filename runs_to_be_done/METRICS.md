# Metrics: one protocol for every run

Agreed on 2026-11-13, after an independent review (Fable); AUC and ROC added the same day at Hatem's request. Every model reports the same numbers, computed the same way, so that the rows of the paper's tables can be compared. That covers nnU-Net, B and the public tools; the 2D U-Nets and YOLO26 were dropped on 2026-11-17.

## How every run is scored

- **Predictions:** every model writes 3D NIfTI predictions on each exam's own grid, under `predictions/<model>/`. A 2D model stacks its slices back into a volume first.
- **Folder names:** the `score` stage picks the label map from the folder's name. A model that outputs B's classes, such as a U-Net trained with B's loss, writes to `predictions/spinebench-b-2d-<model>/`. YOLO26 needs a label map of its own: agree its output values with Hatem first, and Claude adds the map.
- **Scoring:** the same `score` stage scores every model. Nobody computes their own numbers.
- **Statistics:** every metric is computed per exam, then averaged over exams, except macro-F1 over levels and the level-presence AUC: an exam holds one point per level, so those two are pooled over exams. Every confidence interval resamples patients (the plan, Section 5.6).

## What we report, against the list the team asked for

| Asked for | Reported as | Definition | In the code |
|---|---|---|---|
| Accuracy | **Level-identification accuracy**, and the off-by-one rate | The share of reference points whose predicted level equals the reference level; off by one = the neighbouring level | Yes |
| F1 | **Dice** per structure, which is the voxel F1; and **macro-F1 over levels** | Dice = 2TP / (2TP + FP + FN), foreground only. Macro-F1 = the mean F1 of the levels the reference holds, from the confusion of each reference point's level with the level the model puts there ("none" if it names nothing there), pooled over exams | Yes |
| Precision | **Voxel precision and recall** per structure; **structure-detection precision and recall** | TP / (TP + FP) and TP / (TP + FN), inside the reference's craniocaudal extent like Dice. For detection, each face-connected piece of at least 10 mm³ is a structure, and a predicted and a reference structure match when their IoU is at least 0.5, each matching at most one | Yes |
| Specificity | **Level-presence specificity** | Per exam and level, over the annotation template's 17 levels (bodies C2 to T3 and the discs between them): the levels absent from the reference that the model also leaves out, over all absent levels. A level is absent from the reference when it has no final point, and left out by the model when no voxel of its uncropped output is named with it | Yes |
| AUC, ROC | **Level-presence ROC curve and AUC** | The same task as specificity, with a score: per exam and level, the volume in mm³ of the structure the model names with that level, 0 if none, against whether the level has a final point. One curve and one AUC per model, over every exam's levels; the confidence interval resamples exams. It needs no probabilities, so every model and tool gets one. The curve's corners go in `level_presence_roc.csv` | Yes |

Also kept: normalized surface Dice at 2 mm, HD95, and the official slice-averaged Dice, for comparison with CSpineSeg's published numbers.

**Never reported:** voxel accuracy, voxel specificity and voxel AUC. Background fills most of every image and most of it is easy to rule out, so all three come out near 1 for every model and tell the reader nothing. The public tools also output plain masks with no probabilities, so they would have no voxel curve at all.

## Rules for comparing models

- **Same data:** every model uses B's cases and folds. 2D models use the one shared 2D export of B's data; nobody builds their own slices.
- **Choices on development data:** a model's settings are chosen on its development folds only. Test exams are scored once, after A is frozen on 11 December.
- **One confirmatory test:** B against the in-domain nnU-Net, fixed as M_mix and, from 2026-11-17, the gold plus silver in-domain model on B's split, is the paper's only confirmatory comparison: B's fold 0 against that model's fold 0 (2026-11-18). Every other row is descriptive.
