# How the attached AUBMC CT paper connects

Paper reviewed: **"End-to-End Deep Learning Pipeline for Opportunistic Vertebral Fracture and Schmorl's Node Detection from Routine CT Scans"** by Hasan et al.

## What the previous work contributes

The attached work describes an end-to-end CT pipeline with:

- YOLOv11l-seg localization and anatomical labeling from C1-S1, trained on CTSpine1K, VerSe2019, and VerSe2020.
- Three YOLOv11m classification stages on an AUBMC cohort of 5,000 routine CT scans: normal/fractured/unknown, Schmorl's-node detection, and Genant mild/moderate/severe grading.
- A radiologist correction interface and proposed repeated retraining loop.
- Reported segmentation/localization mIoU of 0.94; fracture F1 of 0.916; Schmorl's-node F1 of 0.935; and severity macro F1 of 0.795.

Its strongest connection to the Fall 2026 project is the **pipeline pattern**: anatomy first, then clinically meaningful measurements or labels, then a review interface. The data and clinical task are not interchangeable with CSpineSeg.

## Dataset/task mismatch to keep explicit

| Dimension | Previous AUBMC work | CSpineSeg |
|---|---|---|
| Modality | Routine chest/abdomen/pelvis CT | Sagittal T2 cervical MRI |
| Main anatomy | Broad spine, C1-S1 | Cervical vertebral bodies/discs, approximately C2-T1 |
| Labels | Vertebral level, fracture state, Genant severity, Schmorl's nodes | Background, vertebral body, intervertebral disc |
| Pathology target | Osteoporotic VCF and Schmorl's nodes | None provided |
| Cohort | Older AUBMC population; age 65+ | Adult Duke cohort, mean age about 55 |
| Clinical use | Opportunistic osteoporosis/VCF screening | Anatomical cervical MRI segmentation resource |

Therefore, CSpineSeg cannot directly train or validate the CT paper's fracture or Schmorl's-node classifiers. Cervical MRI also represents a different clinical target from opportunistic thoracolumbar osteoporotic fracture screening.

## Best way to build on it

Reuse the previous paper's system-level thinking, not its labels:

1. Segment cervical vertebral bodies and discs in MRI.
2. Add reliable C2-T1 instance/level identities.
3. Estimate uncertainty and flag questionable silver masks or incomplete anatomy for review.
4. Only after that, add a clinically coherent MRI task such as degeneration, stenosis, or morphometric change - if expert labels or reports can be obtained.

A later multi-modality project could test whether the CT model's anatomical representations transfer to MRI, but it would need explicit domain adaptation and an aligned clinical endpoint.

## Methodology items to strengthen in the new work

These are not claims that the prior results are wrong; they are reporting and validation items that should be made explicit in the next study:

- Use patient-level splits. The attached paper reports random train/validation/test partitions but does not state that repeat studies from the same patient are kept together.
- Report the number of vertebra-level samples per class, not only the 5,000 scan-level count.
- Report confidence intervals and prospective/external validation, especially for deployment claims.
- Separate localization accuracy, mask quality, and downstream classification error propagation.
- Avoid direct leaderboard-style comparisons across studies with different populations, modalities, label definitions, and operating thresholds.
- Freeze an expert-only test set before any feedback-loop retraining.
- Version every model and dataset snapshot; document which radiologist corrections enter each retraining cycle.
- Treat "moderate" Genant fractures as an ambiguity problem and quantify inter-rater agreement rather than only model accuracy.

## Practical conclusion

If the Fall 2026 objective is a publishable project using CSpineSeg now, the cleanest direction is **provenance-aware, level-aware MRI segmentation and quality control**. If the objective remains vertebral compression fracture detection, CSpineSeg is not a replacement dataset; it can only contribute anatomy pretraining, and a new MRI pathology-labeling plan will be required.

