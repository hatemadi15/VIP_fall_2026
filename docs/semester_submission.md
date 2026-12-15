# SpineBench: semester submission

*The front pages of the submission PDF, which continues with the [semester write-up](semester_writeup_draft.md). The PDF and the video stay out of the repository, as they show MRI scans; [demo/submission](../demo/submission/README.md) says how both were made.*

**VIP Fall 2026, cervical-spine MRI. 14 December 2026.** Prepared by Hatem Madi for the team (Hatem, Omar, Ranim, Youssuf and Fawzi). Advisor: Hadi Hasan.

## 15 December addition: disc degeneration grading

Hatem completed the [primary SPIDER grading experiment](../runs_to_be_done/reports/2026-12-15_disc-grading.md), reported in the [semester report](report/SpineBench_report.md): accuracy **48.2%**, quadratic weighted kappa **0.686**, 210 patients and 1,454 expert-masked discs. Youssuf independently implemented and ran a [local CPU replication](../runs_to_be_done/reports/2026-12-15_spider-disc-grading.md): **47.04%** accuracy, quadratic kappa **0.6759**, on the same cohort with a different documented measurement and patient-fold protocol. The replication adds source verification, geometric checks, explicit unmatched-mask exclusions and aggregate reproducibility records; it does not replace the primary results. Both experiments use expert masks and do not establish end-to-end or cervical/full-spine degeneration accuracy. This dated repository addendum does not regenerate the earlier video/PDF.

## Summary

This semester we built three things:

1. **A benchmark of six public tools on CSpineSeg's expert masks.** TotalSpineSeg, SPINEPS, TotalSegmentator (`total_mr` and `vertebrae_mr`), VIBESegmentator and MRSegmentator each ran on all 490 usable expert exams. Every rule was fixed on 414 development exams before the 76 test exams were scored, from 11 December.
2. **B, one level-aware nnU-Net trained across four datasets whose labels conflict:** CSpineSeg, SPIDER, spine-generic and whole-spine, 1,707 training cases. B segments each vertebral body, its posterior elements and each disc, and names its level. B was frozen on 12 December: arm `b`, five folds.
3. **The product, the SpineBench demo app.** You upload a spine MRI and B segments it on your own computer. The page shows the levels found, possible issues in plain words, a sagittal view with the level names, measurements per level, and the mask to download. The video shows it on two public scans.

### What we can claim

On the 76 test exams, with level accuracy measured against Omar's level points, a single human read that no tool produced:

1. **B's segmentation is non-inferior to an in-domain nnU-Net trained on CSpineSeg alone.** Macro Dice is 0.886 against 0.892, fold 0 against fold 0. The paired difference is -0.0061 (95% interval -0.0094 to -0.0033), inside the margin of 0.01 set in advance (Holm p 0.010).
2. **B names cervical levels more accurately than four public tools.** B scores 0.992, against 0.911 for TotalSegmentator `total_mr`, 0.514 for `vertebrae_mr`, 0.222 for VIBESegmentator and 0.010 for MRSegmentator (Holm p 0.004 or less for each).
3. **One model does both.** The in-domain models name no levels: counting their bodies down from C2 gives 0.56 to 0.59. Naive pooling of the four datasets reaches 0.54.
4. **Level naming holds against manual disc points outside CSpineSeg.** B scores 0.999 on spine-generic's held-out site groups (2,331 points; B trains on spine-generic's other sites) and 0.985 on the neck-positions scans, which it never trained on (132 points, 8 people). No tool was scored on these sets.

The claim we propose: *one level-aware nnU-Net, trained across four conflicting label protocols, segments CSpineSeg within 0.01 Dice of an in-domain nnU-Net and names cervical levels as accurately as TotalSpineSeg and SPINEPS, and more accurately than four other public tools.*

### Where B is on par

1. **Level naming with the two best tools,** TotalSpineSeg (0.997) and SPINEPS (0.984). B minus TotalSpineSeg is -0.005 (-0.011 to 0.000) and B minus SPINEPS is +0.008 (-0.002 to +0.018), Holm p 0.20 for both. B is not ahead of either, and TotalSpineSeg may be slightly ahead. B learns CSpineSeg's levels partly from TotalSpineSeg, so against TotalSpineSeg it is partly a student against its teacher.
2. **Dice with the in-domain model,** within the margin, though B is lower on 64 of the 76 exams.

### What we cannot claim

1. The plan's headline, that B names levels more accurately than every public tool.
2. Non-inferiority of the five-fold ensembles. Their lower end is -0.0106, just past the margin (an exploratory test).
3. An adjudicated reference from two readers. No second human reader was available, so the level reference is Omar's points alone. Ranim's AI-generated candidates (from TotalSegmentator, reviewed by Hatem) serve as a cross-check, and the conclusions are the same against all three references (Section 1.5).

### What this submission holds

- **This document:** the summary, the product (page 2), then the Methods, Results and Limitations (Sections 1 to 3), with every table.
- **The video,** `SpineBench_demo.mp4`: the app on two public scans.
- **The code and the records** are in the team's private GitHub repository, `hatemadi15/VIP_fall_2026`. The code is in `spinebench/`, and the run board and a report for every run are in `runs_to_be_done/`. The images, the model weights and the per-exam tables stay in private Kaggle storage.

### AI assistance

Claude, an AI assistant, helped throughout. It wrote much of the code, ran the Kaggle jobs from Hatem's account at his request, drafted this document and made the video. It also applied the rule that merged the two level reads, and checked the 19 level conflicts against the expert masks (Section 1.5). It placed no level point and viewed no CSpineSeg image. The decisions on record are Hatem's and Hadi's.

## The product: the SpineBench demo app

The app is a page that runs on your own computer. You upload a spine MRI, and B segments it. It accepts NIfTI, MetaImage, NRRD, or a zip of one DICOM series, and works best on sagittal T2-weighted MRI of the cervical spine, as B was trained on. The page then shows:

- **the levels found,** such as "Found vertebral bodies C2 to C7 (6); discs C2-C3 to C7-T1 (6)";
- **what it found, in plain words.** These are automatic measurements on the segmentation against simple published limits: a narrowed disc, a missing disc between two bodies (a possible fusion), a disc reaching behind the bodies (a possible protrusion), loss of the cervical curve, a narrow canal by the Torgâ€“Pavlov ratio, and problems with the result itself. Each flag gives the level and the measurement, and the flagged structures are outlined in red. It is not a diagnosis.
- **a sagittal view** with the segmentation over the scan and the level names beside the bodies, with a slider across the slices;
- **a table of measurements per level** and each structure's level, volume and slices;
- **downloads:** the mask on the scan's own grid, `summary.json` and `overlay.png`.

Everything stays on the computer: the page listens only on the computer itself, and uploads are deleted when the app stops. On a laptop's processor a scan takes a few minutes; with an NVIDIA GPU it takes seconds. The model drops in as one folder made on Kaggle: B, arm `b`, fold 0. The checks were run on B's out-of-fold predictions of all 1,174 CSpineSeg development exams: 41% had no issue flagged, 58% a possible finding and 5% a problem with the result. These are rates on a clinical population, not accuracies, since no reference says which exams truly have each finding. The app is a research prototype, not for clinical use.

**The video.** The video (2 min 47 s) shows the app on two public scans of one healthy volunteer from OpenNeuro ds004507 (CC0), with the head neutral and then bent down. B never trained on this dataset. So that the model weights stay on Kaggle, B (arm `b`, fold 0) segmented both scans there with the app's own predictor, on Kaggle's CPU, in 201 s and 195 s. The video shows the real app running on another machine: for each upload it replays B's mask and computes everything else live, the levels, the findings, the measurements and the view. The page says so on screen, and the replayed results match those computed on Kaggle exactly. On both scans B names C1 and the bodies and discs from C2 down into the upper thoracic spine. The app's own checks flag the result near the bottom of the image: T2 and T3 out of order on the neutral scan, and C7, the C7â€“T1 disc and T1 in separate pieces with the head bent down. On these scans B labels the spinous processes as part of their bodies, so the canal is not measured. No possible issue is flagged, as expected for a healthy volunteer.

<!-- figure: app -->

<div class="page-break"></div>

