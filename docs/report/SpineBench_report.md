# SpineBench: level-aware segmentation of cervical-spine MRI, and disc degeneration grading

**VIP Fall 2026, cervical-spine MRI team** (Hatem Madi, Omar, Ranim, Youssuf and Fawzi). Advisor: Hadi Hasan. Report of 15 December 2026.

## 1. Introduction

Reading a cervical-spine MRI starts with finding each vertebra and disc and naming its level, because findings such as a narrowed disc or a narrow canal are reported level by level. Automating that first step means segmenting the vertebral bodies and discs and naming their levels. Public tools do parts of it, but each was trained on its own label protocol, and none on CSpineSeg. CSpineSeg is Duke University's set of 1,255 sagittal T2-weighted cervical-spine MRI exams, with masks of vertebral bodies and discs and no level names [12,13].

This report covers one semester of the project. We built and evaluated four pieces:

1. **A benchmark** of six public tools on CSpineSeg's expert masks.
2. **B,** one level-aware nnU-Net trained across four datasets whose label protocols conflict.
3. **A demo app.** It segments a scan on a laptop, names the levels and reports automatic measurements.
4. **An automatic disc degeneration grader** on SPIDER's lumbar MRI, added at the advisor's request.

All training and scoring ran on Kaggle, and the images stayed in private storage. The code, the run board and a report for every run are in the GitHub repository.

## 2. Problem and proposed solution

**The problem.** Three things stand between the public data and a level-aware model for cervical MRI.

- **Label protocols conflict.**
  - CSpineSeg labels only vertebral bodies and discs, with no level names.
  - spine-generic and whole-spine label whole vertebrae (body plus posterior elements) with anatomical level names.
  - SPIDER labels lumbar vertebrae numbered upward from the lowest one, so its numbers are relative, not anatomical.

  Pooling them naively forces one protocol's label onto another's voxels.
- **CSpineSeg has no level names.** A model trained on it alone cannot name levels. Counting bodies down from the top of the image fails, because the top body is C2 in only about half of the exams.
- **There is no fair comparison yet.** No public tool was trained on CSpineSeg, and every tool's output follows a different protocol.

**The proposed solution.**

- **A, the benchmark.** Each tool ran on all 490 usable expert exams. The rules that turn a tool's output into bodies and discs were fixed on 414 development exams. Only then were the 76 test exams (76 patients) scored.
- **B, one model across the protocols.** B is an nnU-Net [14] with ResEnc-M plans [15] (3d_fullres, 250 epochs) and 73 output classes: background, C1, and for each level from C2 to S1 a vertebral body, its posterior elements and the disc below.
  - **No protocol is converted.** Each dataset's labels are read as sets of B's classes through a marginal loss [16,17]. A CSpineSeg body voxel may be any level's body, a SPIDER vertebra voxel any level's vertebra, and a whole-spine L3 voxel only L3.
  - **CSpineSeg gets levels where they are reliable.** Its bodies and discs carry TotalSpineSeg's levels on the 249 of 413 expert training exams where those levels are consistent.
  - **Weights by label source:** expert 1.0, manually corrected 0.75, model-generated 0.5. Sampling is square-root by protocol.
  - **Training data:** 1,707 cases in five folds, grouped by patient or by site.
- **Comparators.**
  - **In-domain nnU-Nets** trained on CSpineSeg alone, one on its expert masks and one on its expert plus model-generated masks.
  - **Naive pooling** (Baseline 4).
  - **A two-stage model** (Baseline 3): the in-domain masks with TotalSpineSeg's levels.
- **Evaluation.**
  - **Dice** against the expert masks.
  - **Level accuracy** against human level points (Section 5.3).
  - **Paired bootstrap tests** by patient, named in advance and Holm-adjusted.
  - **External level tests** against manual disc points no tool produced.
- **The demo app.** It runs B on a laptop and accepts NIfTI, MetaImage, NRRD or a DICOM series. It shows the segmentation with level names, and measures disc height, disc protrusion, the cervical curve (Harrison's posterior tangents [25]) and the canal (the Torg–Pavlov ratio [24]).
- **Disc degeneration grading.** It uses SPIDER's sagittal T2 scans, expert disc masks and Pfirrmann grades [11,20]. Three measurements per disc feed a logistic regression, cross-validated by patient:
  - signal relative to the spinal canal fluid;
  - height;
  - volume.

## 3. Literature review

### Spine MRI segmentation and level identification

General-purpose MRI segmenters treat the spine coarsely. TotalSegmentator, developed for 104 structures on CT [1], was extended to MRI of any sequence [2]; its main MRI task has single vertebra and disc classes, and another task names vertebrae by level but omits discs. MRSegmentator has a single spine class [3], and VIBESegmentator separates vertebral bodies, posterior elements and discs without naming levels [4].

Spine-specific tools identify levels. SPINEPS performs semantic and instance segmentation of vertebrae, their subregions and discs on sagittal T2-weighted images [5], and VERIDAH labels the vertebrae while allowing for enumeration anomalies [6]. TotalSpineSeg cascades two networks that keep neighbouring vertebrae apart and anchors level labels to anatomical landmarks [7]; it is included in the Spinal Cord Toolbox [8].

Public datasets follow conflicting label protocols. The spine-generic [9] and whole-spine [10] datasets hold scans of healthy volunteers, with level-labelled whole vertebrae and discs that TotalSpineSeg's pipeline generated or seeded. SPIDER has 447 lumbar series from 218 patients and numbers vertebrae upward from the lowest vertebra [11]. CSpineSeg has 1,255 sagittal T2 cervical exams from 1,232 patients, with masks of vertebral bodies and discs but no levels; 491 masks are expert-drawn and 764 model-generated [12,13]. SPINEPS and TotalSpineSeg were trained on SPIDER, TotalSpineSeg also on spine-generic and whole-spine, and no tool above on CSpineSeg.

### Learning from partial and conflicting labels

nnU-Net configures a U-Net pipeline automatically for each dataset [14], and a later benchmark found that CNN U-Nets, including residual-encoder (ResEnc) variants, remain state of the art when scaled within nnU-Net [15]. The marginal loss treats a partially labelled image's background as true background plus the unlabelled classes, summing their probabilities [16]; label-set losses formalise this for any voxel labelled with a set of possible classes [17]. MultiTalent trained one network across CT datasets with conflicting class definitions [18].

The closest prior work on CSpineSeg is False Confidence, which trained nnU-Nets on mixed expert and model-generated masks and showed that scoring against model-generated references overestimates Dice by about eight points and can make a non-significant age disparity appear significant [19]. It used CSpineSeg alone and did not name levels.

### Automatic disc degeneration grading

The Pfirrmann scale grades lumbar discs from I to V on T2-weighted MRI by structure, nucleus–anulus distinction, signal intensity relative to cerebrospinal fluid, and height [20]; SPIDER gives one radiologist's grade for each disc [11]. The convolutional network SpineNet predicts Pfirrmann and seven other gradings from sagittal T2 disc volumes with near-human performance [21]. On SPIDER, a model combining radiomic and deep features reached a five-class macro-AUROC of 0.87 and accuracy of 0.60 on a patient-level split; its deep features added nothing measurable [22]. For ordinal grades, weighted kappa gives partial credit for near misses [23].

Segmentations also support classical measurements: the Torg–Pavlov ratio divides the canal's sagittal diameter by the vertebral body's, so it is independent of image scale [24], and Harrison's posterior tangents follow the cervical curve along the posterior body margins [25].

To our knowledge, no published work has scored public tools against CSpineSeg's expert masks, or trained one level-aware model on its level-free, body-only masks alongside whole-vertebra datasets without converting their labels. This project addresses both gaps and adds an interpretable, measurement-based Pfirrmann grader on SPIDER.

## 4. Datasets used

| Dataset | Scans used | Region | Labels and classes | Level names | Use |
|---|---|---|---|---|---|
| CSpineSeg [12,13] | 1,255 exams from 1,232 patients: 491 expert masks, 764 model-generated. Training 1,174 (413 expert, 761 model-generated); test 76 expert exams from 76 patients | Cervical, to the upper thoracic spine | 2 classes: vertebral body (C1 excluded, fused bodies as one), disc | None | A; B (training, test) |
| SPIDER [11] | 210 sagittal T2 scans, one per patient (218 patients, 447 series public) | Lumbar | Whole vertebrae (1–25), discs (201–225), spinal canal (100); one radiologist's Pfirrmann grade (1–5) for each disc | Relative, numbered up from the lowest vertebra | B (training); disc grading: 1,454 graded discs |
| spine-generic [9] | 267 cases from 36 site groups | Cervical and upper thoracic | Whole vertebrae and discs, made by TotalSpineSeg's pipeline; manual disc points | Anatomical | B (training); external level test (2,331 points) |
| whole-spine [10] | 56 subjects (OpenNeuro ds005616, v1.1.6) | Whole spine | Whole vertebrae and discs, manually corrected | Anatomical | B (training); out-of-fold check |
| Neck positions | 30 scans of 10 healthy people in 3 postures, 19 of them with manual disc points (OpenNeuro ds004507) | Cervical | Manual disc points only | Anatomical | External level test (132 points); demo video |

- **B's output:** 73 classes. These are background, C1, the body and the posterior elements of each of the 24 levels from C2 to S1, and the 23 discs from C2-C3 to L5-S1.
- **The disc grading's labels:** grades 1 to 5 on 220, 341, 418, 291 and 184 discs.
- **Splits are by patient,** or by site group for spine-generic. No test patient appears in training.

## 5. Experiments conducted and achieved results

### 5.1 Training

B's fold 0 and the in-domain model's fold 0 (trained on CSpineSeg's expert plus model-generated masks) each trained for 250 epochs. Each took three Kaggle sessions on two T4 GPUs, resumed from checkpoints: about 6 to 8 minutes an epoch, or 30 GPU-hours a fold.

In Figure 1, the training and validation losses fall together and flatten after about 100 epochs, with no sign of overfitting. The validation pseudo-Dice is nnU-Net's running estimate on validation patches. It levels off at 0.92 for B and 0.94 for the in-domain model. B's loss and pseudo-Dice come from its own marginal-loss trainer, so the two models' curves are not directly comparable; the test Dice in Section 5.2 is.

![Training and validation curves](figures/training_curves.png)

**Figure 1.** Training and validation loss per epoch for B and for the in-domain model, and the validation pseudo-Dice (moving average) of both.

### 5.2 Segmentation on the 76 test exams

Macro Dice is the mean of body and disc Dice, scored against the expert masks (Figure 2).
- **Against the in-domain model,** fold 0 against fold 0, B scores 0.886 and the in-domain model 0.892.
  - **B is non-inferior.** The paired difference is −0.0061 (95% interval −0.0094 to −0.0033), inside the 0.01 margin set in advance (Holm p 0.010).
  - **B is still reliably a little lower:** it scores below the in-domain model on 64 of the 76 exams.
  - **The five-fold ensembles** show the same gap (−0.0062) but miss the margin, with a lower end of −0.0106. That test was exploratory.
- **Naive pooling** reaches 0.872.
- **The public tools** reach 0.13 to 0.82. They were built for other label protocols, and their body Dice partly rests on a rule that cuts off the posterior elements. So these numbers describe the tools; they do not rank them.

![Dice on the test exams](figures/test_dice.png)

**Figure 2.** Macro Dice on CSpineSeg's 76 test exams, with 95% patient-level bootstrap intervals.

### 5.3 Naming the levels

**How level accuracy is measured.** It is the share of human level points that fall inside a predicted structure of the right kind and level. The points are one per vertebral body from C2 down, and one per disc.
- **The reference is Omar's read:** 1,258 points on 75 test exams.
- **It is one read.** No second human reader was available, so it was not adjudicated.
- **It was cross-checked** against AI-generated candidate points that Hatem reviewed. The conclusions are the same against the human read, the AI-assisted candidates and their merge.

**What it shows.** B names cervical levels as accurately as TotalSpineSeg and SPINEPS, and more accurately than the other four tools (Figure 3 and the table below).
- **The in-domain models name no levels.** Counting their bodies down from C2 scores 0.56 to 0.59. Naive pooling reaches 0.54.
- **A caveat:** B learns CSpineSeg's levels partly from TotalSpineSeg, so against TotalSpineSeg it is partly a student against its teacher.

![Level accuracy](figures/level_accuracy.png)

**Figure 3.** Level accuracy against the human level points. Intervals are shown where the paired family needed them.

| B (five folds) against | B minus the other [95% interval] | Holm p |
|---|---|---|
| TotalSpineSeg | −0.005 [−0.011, 0.000] | 0.20 |
| SPINEPS | +0.008 [−0.002, +0.018] | 0.20 |
| TotalSegmentator `total_mr` | +0.081 [+0.039, +0.132] | 0.004 |
| `vertebrae_mr`, VIBESegmentator, MRSegmentator | +0.478 to +0.982 | 0.0035 each |

**External tests,** against manual disc points no tool produced:
- **spine-generic:** 0.999 (0.996 to 1.000), 2,331 points. Each subject is scored by the fold model that never saw its site group.
- **Neck positions:** 0.985 (0.922 to 0.997), 132 points from 8 people B never trained on. Head-down scans score 0.944.

**Ablations** (fold 0, development exams):
- Changing the sampling, the weights or adding a dataset token each moved CSpineSeg Dice by less than 0.002.
- Per-dataset sampling raised whole-spine's per-label Dice by 0.054, but on only 12 subjects. B's arm stayed as it was.

### 5.4 Beyond the neck: why B fails in the lumbar spine

Every test above covers C2 to T3. On whole-spine, B's per-label Dice is 0.119 at L3 and close to 0 from L4 to S1. To see why, we separated segmentation from naming on B's existing out-of-fold predictions, with no retraining.
- **The segmentation is good.** Ignoring level names, Dice within each region on whole-spine's 56 subjects is:
  - vertebrae: 0.77 cervical, 0.86 thoracic, 0.83 lumbar;
  - discs: 0.78, 0.84 and 0.82.

  On SPIDER's 210 lumbar scans, never seen by the fold model that predicted them, it is 0.93 for vertebrae and 0.90 for discs.
- **The naming is not (Figure 4).**
  - B names C1 to T3 right in all 56 subjects.
  - From T4 down it makes scattered one-level errors.
  - It names L3 right in 5 of 38 subjects, and L4, L5 and S1 never.
- **The cause is the training data.**
  - B learns lumbar names only from whole-spine, whose labels reach L4 in 22 subjects, L5 in 11 and S1 in 4.
  - SPIDER's relative numbers are masked out of the level loss. Nothing penalised any name there, and B calls SPIDER's lowest lumbar disc "C7-T1" in 68 of 210 scans.
- **The fix.** SPIDER's lowest disc lies below its lowest vertebra in all 210 scans. Its numbering can therefore be anchored at L5-S1 (bar transitional vertebrae), and B retrained with lumbar names. That is about 30 GPU-hours per fold.

![Level naming on whole-spine](figures/level_naming_whole_spine.png)

**Figure 4.** Which level B names each whole-spine vertebra, out of fold. Each row is a true level, and each cell counts subjects by how many levels B's name is off.

### 5.5 Disc degeneration grading on SPIDER

**Data.** 1,454 graded discs from 210 patients. Patients 107 and 152 number their grades from 0, and their grades were shifted onto the masks.

**Measurements,** fixed before any grade was read:
- **Signal:** the mean T2 intensity of the disc's three central sagittal slices, divided by the canal's median intensity in the same slices within 10 mm of the disc. Both are measured from the image's zero level.
- **Height:** the disc's area divided by its length along its own long axis, in the mid-sagittal slice.
- **Volume:** the mask's volume.

**Classifier.** Multinomial logistic regression on the standardized measurements, with five-fold cross-validation grouped by patient. Nothing was tuned.

| Out of fold, 1,454 discs | Accuracy | Weighted kappa, linear | Weighted kappa, quadratic |
|---|---|---|---|
| Logistic regression on the three measurements | 0.482 [0.448, 0.516] | 0.525 [0.483, 0.564] | 0.686 [0.642, 0.726] |
| Always the most common grade (baseline) | 0.287 | 0 | 0 |

The intervals are 95% patient-level bootstrap intervals.

- **Folds:** accuracy runs from 0.44 to 0.51 and quadratic kappa from 0.62 to 0.72.
- **Errors are mostly adjacent grades.** 91.7% of predictions are within one grade (Figure 5). Recall by grade runs from 0.35 at grade 1 to 0.61 at grade 3.
- **The signal ratio carries most of the information.** Its Spearman ρ with the grade is −0.68, and its median falls from 0.50 at grade 1 to 0.13 at grade 5. Height (ρ −0.17) and volume (ρ +0.11) add little on their own.
- **A first run was wrong.** It measured the signal from SPIDER's stored values, which carry an offset: 188 of the 210 scans hold negative values, with the background at −1000 in every one we inspected. Its ratios came out negative, giving accuracy 0.447 and quadratic kappa 0.573. Measuring from each image's minimum fixed it, and the numbers above come from the corrected run.
- **A published comparison.** A radiomics model on SPIDER reached 0.60 accuracy [22], with a different split and many more features, so the two are not directly comparable.

![Confusion matrix of the disc grading](figures/disc_grading_confusion.png)

**Figure 5.** True against predicted Pfirrmann grade, pooled over the five patient-level folds. Each cell gives the count and the share of its row.

## 6. Conclusion

**What holds.**
- **One model across four protocols.** One level-aware nnU-Net, trained across four conflicting label protocols, segments CSpineSeg within 0.01 Dice of an in-domain nnU-Net.
- **Level naming.** It names cervical levels as accurately as TotalSpineSeg and SPINEPS, and more accurately than four other public tools.
- **External tests.** It holds against manual disc points on held-out sites (0.999) and on unseen neck positions (0.985).

**What does not.** B does not name lumbar levels. The segmentation is there, but its training data almost never named L4 to S1.

**The grading.** Three simple measurements grade lumbar disc degeneration with quadratic weighted kappa 0.69 against one radiologist, cross-validated by patient. The disc's signal relative to the canal fluid does most of the work.

**Limits.**
- The level reference is a single human read.
- B learns levels partly from TotalSpineSeg.
- The ablations rest on one fold.
- The grader uses expert masks and one radiologist's grades.

**Next steps.**
- A second human read of the level points.
- SPIDER anchored at L5-S1, to teach B the lumbar names.
- The grader on B's own disc masks, for end-to-end grading.
- Graded cervical data, to take the grading to the neck.

## References

1. Wasserthal J, Breit HC, Meyer MT, Pradella M, Hinck D, Sauter AW, et al. TotalSegmentator: robust segmentation of 104 anatomic structures in CT images. Radiol Artif Intell. 2023;5(5):e230024. doi:10.1148/ryai.230024
2. Akinci D'Antonoli T, Berger LK, Indrakanti AK, Vishwanathan N, Weiss J, Jung M, et al. TotalSegmentator MRI: robust sequence-independent segmentation of multiple anatomic structures in MRI. Radiology. 2025;314(2):e241613. doi:10.1148/radiol.241613
3. Häntze H, Xu L, Mertens CJ, Dorfner FJ, Donle L, Busch F, et al. Segmenting whole-body MRI and CT for multiorgan anatomic structure delineation. Radiol Artif Intell. 2025;7(6):e240777. doi:10.1148/ryai.240777
4. Graf R, Platzek P, Riedel EO, Ramschütz C, Starck S, Möller HK, et al. VIBESegmentator: full body MRI segmentation for the NAKO and UK Biobank. Eur Radiol. 2026;36(4):2548-62. doi:10.1007/s00330-025-12035-9
5. Möller H, Graf R, Schmitt J, Keinert B, Schön H, Atad M, et al. SPINEPS—automatic whole spine segmentation of T2-weighted MR images using a two-phase approach to multi-class semantic and instance segmentation. Eur Radiol. 2025;35(3):1178-89. doi:10.1007/s00330-024-11155-y
6. Möller H, Schön H, Graf R, Atad M, Molinier N, Sekuboyina A, et al. VERIDAH: solving enumeration anomaly-aware vertebra labeling across imaging sequences. Eur Radiol. 2026 Oct 16 [Epub ahead of print]. doi:10.1007/s00330-026-12966-x
7. Warszawer Y, Molinier N, Valošek J, Benveniste PL, Bédard S, Shirbint E, et al. TotalSpineSeg: automated whole-spine vertebral segmentation with high robustness to labeling errors. Eur Radiol. 2026 Nov 7 [Epub ahead of print]. doi:10.1007/s00330-026-13008-2
8. De Leener B, Lévy S, Dupont SM, Fonov VS, Stikov N, Louis Collins D, et al. SCT: Spinal Cord Toolbox, an open-source software for processing spinal cord MRI data. Neuroimage. 2017;145(Pt A):24-43. doi:10.1016/j.neuroimage.2016.10.009
9. Cohen-Adad J, Alonso-Ortiz E, Abramovic M, Arneitz C, Atcheson N, Barlow L, et al. Open-access quantitative MRI data of the spinal cord and reproducibility across participants, sites and manufacturers. Sci Data. 2021;8(1):219. doi:10.1038/s41597-021-00941-8
10. Molinier N, Bédard S, Boudreau M, Cohen-Adad J, Callot V, Alonso-Ortiz E, et al. whole-spine [dataset]. OpenNeuro ds005616, version 1.1.6; 2026. doi:10.18112/openneuro.ds005616.v1.1.6
11. van der Graaf JW, van Hooff ML, Buckens CFM, Rutten M, van Susante JLC, Kroeze RJ, et al. Lumbar spine segmentation in MR images: a dataset and a public benchmark. Sci Data. 2024;11(1):264. doi:10.1038/s41597-024-03090-w
12. Zhou L, Wiggins W, Zhang J. The Duke University Cervical Spine MRI Segmentation Dataset (CSpineSeg) [dataset]. Version 1. Medical Imaging and Data Resource Center (MIDRC); 2025. doi:10.60701/H6K0-A61V
13. Zhou L, Wiggins W, Zhang J, Colglazier R, Willhite J, Dixon A, et al. The Duke University Cervical Spine MRI Segmentation Dataset (CSpineSeg). Sci Data. 2025;12(1):1695. doi:10.1038/s41597-025-05975-w
14. Isensee F, Jaeger PF, Kohl SAA, Petersen J, Maier-Hein KH. nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. Nat Methods. 2021;18(2):203-11. doi:10.1038/s41592-020-01008-z
15. Isensee F, Wald T, Ulrich C, Baumgartner M, Roy S, Maier-Hein K, et al. nnU-Net revisited: a call for rigorous validation in 3D medical image segmentation. In: Medical Image Computing and Computer Assisted Intervention – MICCAI 2024. Lecture Notes in Computer Science, vol. 15009. Cham: Springer; 2024. p. 488-98. doi:10.1007/978-3-031-72114-4_47
16. Shi G, Xiao L, Chen Y, Zhou SK. Marginal loss and exclusion loss for partially supervised multi-organ segmentation. Med Image Anal. 2021;70:101979. doi:10.1016/j.media.2021.101979
17. Fidon L, Aertsen M, Emam D, Mufti N, Guffens F, Deprest T, et al. Label-set loss functions for partial supervision: application to fetal brain 3D MRI parcellation. In: Medical Image Computing and Computer Assisted Intervention – MICCAI 2021. Lecture Notes in Computer Science, vol. 12902. Cham: Springer; 2021. p. 647-57. doi:10.1007/978-3-030-87196-3_60
18. Ulrich C, Isensee F, Wald T, Zenk M, Baumgartner M, Maier-Hein KH. MultiTalent: a multi-dataset approach to medical image segmentation. In: Medical Image Computing and Computer Assisted Intervention – MICCAI 2023. Lecture Notes in Computer Science, vol. 14222. Cham: Springer; 2023. p. 648-58. doi:10.1007/978-3-031-43898-1_62
19. Juni L, Feragen A, Parikh A. False Confidence: automated labels confound fairness audits in cervical spine segmentation [preprint]. arXiv:2607.07852; 2026. Available from: https://arxiv.org/abs/2607.07852
20. Pfirrmann CW, Metzdorf A, Zanetti M, Hodler J, Boos N. Magnetic resonance classification of lumbar intervertebral disc degeneration. Spine (Phila Pa 1976). 2001;26(17):1873-8. doi:10.1097/00007632-200109010-00011
21. Jamaludin A, Kadir T, Zisserman A. SpineNet: automated classification and evidence visualization in spinal MRIs. Med Image Anal. 2017;41:63-73. doi:10.1016/j.media.2017.07.002
22. Patil S, Gandhi OH, Karabacak M, Carr MT, Margetis K. MRI-based deep learning radiomics model for automated classification of disc degeneration in the lumbar spine. Sci Rep. 2026;16(1):24695. doi:10.1038/s41598-026-56056-w
23. Cohen J. Weighted kappa: nominal scale agreement with provision for scaled disagreement or partial credit. Psychol Bull. 1968;70(4):213-20. doi:10.1037/h0026256
24. Pavlov H, Torg JS, Robie B, Jahre C. Cervical spinal stenosis: determination with vertebral body ratio method. Radiology. 1987;164(3):771-5. doi:10.1148/radiology.164.3.3615879
25. Harrison DE, Harrison DD, Cailliet R, Troyanovich SJ, Janik TJ, Holland B. Cobb method or Harrison posterior tangent method: which to choose for lateral cervical radiographic analysis. Spine (Phila Pa 1976). 2000;25(16):2072-8. doi:10.1097/00007632-200008150-00011
