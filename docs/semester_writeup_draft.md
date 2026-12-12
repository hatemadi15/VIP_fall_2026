# SpineBench: Methods, Results and Limitations (semester draft)

**Draft of 12 December 2026.** This is the semester deliverable of the plan (`docs/complementary_datasets_and_paper_direction.md`, Section 5.8): A, the internal benchmark of public tools on CSpineSeg's expert masks, written as B's benchmark sections, with B's code and single-fold results. B is one level-aware nnU-Net trained across conflicting label protocols. Test level accuracy is reported against three references (Section 1.5): an AI-assisted one, a single human read, and the two reads merged by a rule that an AI assistant applied. None is the plan's two-reader, adjudicated reference.

## 1. Methods

### 1.1 Data and patient-level split

CSpineSeg is Duke's set of sagittal cervical-spine MRI, distributed by MIDRC, with masks of vertebral bodies and discs: 491 expert and 764 model-generated (silver). Its official split is not public, so we use the False Confidence split files. Every subset is defined by patient, never by exam. The split manifest covers 1,255 exams from 1,232 patients:
- **Test:** the 76 expert exams of the False Confidence gold test split, from 76 patients. No test patient has another exam in CSpineSeg.
- **Development:** the other 414 usable expert exams, including the 10 practice exams for the annotators. Every rule is fixed on them before any test score is read.
- **Silver:** the 764 model-generated masks, all from non-test patients, for training only, never as truth.
- **Excluded:** one localizer series, an expert exam, which leaves 490 usable expert exams.
- **Set aside from training:** 4 of the 1,178 training exams (1 development, 3 silver), whose masks reach below T8, the end of CSpineSeg's level range in B. The rule was fixed from the masks alone, before any model scored these exams.

A dry run on 10 December matched the manifest's SHA-256. Table 1 lists every dataset B uses.

**Table 1.** Datasets, label protocols, and how B reads them.

| Dataset | Labels and level IDs | Label source | B reads them as | Use |
|---|---|---|---|---|
| CSpineSeg | Bodies only (C1 excluded, fusions one block) and discs; no levels | 491 expert, 764 model-generated | Union of bodies; union of discs; background by region; TotalSpineSeg's levels where consistent | Training (1,174 exams); test (76 exams) |
| whole-spine 1.1.6 | Whole vertebrae and discs; anatomical levels | Manually corrected | Body or posterior elements of that level; that disc | Training (56 subjects); out-of-fold check |
| spine-generic | Whole vertebrae and discs; anatomical levels | TotalSpineSeg-generated (silver) | As whole-spine | Training (267 cases); out-of-fold level test |
| SPIDER | Whole vertebrae and discs; relative levels, counted from the bottom | Semi-automatic, expert-supervised | Unions over levels; relative IDs masked out of the level loss | Training (210 cases) |
| neck positions | Manual disc points (Spinal Cord Toolbox labels) | Manual | Not trained on | External level test (30 scans) |

### 1.2 Public tools and the rules fixed before any test score

No general-purpose tool was trained on CSpineSeg. Each tool in Table 2 ran on Kaggle over the 490 usable expert exams, recording its package versions and model-file hashes; all six completed 490 of 490 exams. A's rules were fixed before any test score was read:
- **Discs** are scored directly.
- **Bodies** come from the tool's own body output where it has one. Otherwise a cut set by a canal margin removes the posterior elements; `vertebrae_mr` and MRSegmentator use TotalSpineSeg's canal. The margin, and for SPINEPS whether endplates join the disc, was chosen on the 414 development exams. Body Dice that rests on a canal cut is descriptive, not ranked.
- **Labels with no level name,** such as SPINEPS's 101, 225 and 226, count toward Dice and score "no level" at a point. This was decided from SPINEPS's source on 7 November 2026, before any of its scores was read.
- **Extent:** one rule, the same for every model, removes predictions outside the reference's craniocaudal extent.

**Table 2.** The tools, their body output and rule, and their speed.

| Tool | Body from | Rule, chosen on the development exams | Median s per exam |
|---|---|---|---|
| TotalSpineSeg, both steps | Canal cut | Margin 2 mm | 81 |
| SPINEPS 2.1.3, with VERIDAH | Its corpus subregion | Endplates join the disc | 311 |
| TotalSegmentator `total_mr` | Canal cut | Margin -3 mm | 49 |
| TotalSegmentator `vertebrae_mr`, CSpineSeg only (training data undocumented) | Canal cut | Margin 2 mm | 33 |
| VIBESegmentator, sagittal model (ID 99) | Its `vertebra_body` class | None needed | 17 |
| MRSegmentator, a bodies-only check | Canal cut | Margin 0 mm | 61 |

The test exams were scored once, after A was frozen on 11 December.

### 1.3 B: one level-aware model across conflicting protocols

**Label space.** B predicts a vertebral body, posterior elements and a disc for each level, plus background. Each dataset's labels are read as unions over this set through a marginal loss, so no protocol is converted (Table 1). The canal and cord are not in B.

**CSpineSeg's labels.** The audit of B's first training (B2) found that B painted bodies on posterior bone and named no CSpineSeg vertebra C2 to T1. Before any test score, CSpineSeg's background was read by region, so inside the annotated range it can only be background or posterior elements. On the expert exams where TotalSpineSeg's levels are consistent (one level per body and disc, contiguous and head to foot, each disc between its bodies; bodies the mask joins are cut apart at CSpineSeg's own discs), CSpineSeg's bodies and discs now carry those levels (bodies C2 to T8). That holds on 249 of the 413 expert training exams, about 60%; the rest stay level-agnostic.

**Weights and sampling.** Each voxel's cross-entropy, and each protocol's Dice, is weighted by protocol: 1.0 for expert labels, 0.75 for manually corrected or expert-supervised ones, 0.5 for silver. Square-root sampling per protocol, not per dataset, gives CSpineSeg's expert exams about 24% of the draws rather than 17%; whole-spine gets about one draw in twelve, against one in thirty under nnU-Net's uniform draw.

**Training.** nnU-Net 2.8.1 with ResEnc-M plans, `3d_fullres`, 250 epochs, rotation within 15 degrees and left-right mirroring only. The final data hold 1,707 training cases: CSpineSeg 1,174, SPIDER 210, spine-generic 267 and whole-spine 56. Five folds group CSpineSeg by patient, spine-generic by its 36 site groups, balanced over vendors, and whole-spine by subject. Fold 0 validates on 338 cases, among them 82 CSpineSeg expert exams and 12 whole-spine subjects.

**Choices.** Every choice about B was judged only on CSpineSeg development exams and whole-spine's out-of-fold agreement, never on B's tests, spine-generic and neck positions. The arm `b` was chosen on 22 November (Section 2.5), and B was declared final on 12 December: arm `b`, five folds. Test predictions come from the five folds together, the final B, and from each fold alone.

### 1.4 Comparators

- **In-domain nnU-Nets.** False Confidence's M_gold and M_mix have no released weights. In place of reproducing them on False Confidence's split, we trained the same two models on B's CSpineSeg exams and folds (decided 17 November): gold only (413 expert exams) and gold plus silver (413 expert, 761 silver). They are ResEnc-M `3d_fullres` at 250 epochs, with body and disc classes and no levels. Both have fold 0; the gold plus silver model also has five folds. For level scoring, their bodies are counted down from the top body, taken as C2.
- **The Dice comparator** is the gold plus silver in-domain nnU-Net, fold 0 against B's fold 0 (fixed 18 November).
- **Baseline 3, two-stage:** the gold plus silver model's five-fold masks, each body or disc taking the TotalSpineSeg level that covers most of its voxels. Its Dice is that model's.
- **Baseline 4, naive pooling:** B's cases and folds, every label forced onto one class by heuristics (CSpineSeg's bodies counted down from C2; whole-spine's and spine-generic's vertebrae cut at the canal; SPIDER's lowest vertebra taken as L5), trained as B is, fold 0 only.
- **Published, not rerun:** False Confidence's mixed-label model (ResEnc-L, 2D and 3D ensemble) reports macro 3D Dice of 0.897 on the same 76 exams.

### 1.5 Level references

The plan's reference is points placed independently by two trained team members, on the image only, blind to tool outputs and to each other, then adjudicated by a third: one per vertebral body from C2 to the last body fully in view (T3 at most), and one per disc between two placed bodies. No second human annotator's round was uploaded. This draft uses these references:
- **The AI-assisted reference.** Ranim's AI-generated candidate points: vertebral bodies from TotalSegmentator `vertebrae_mr`, discs from `total_mr`; 76 exams, 1,210 points (649 bodies, 561 discs). Hatem reviewed all 76 files and approved them for test scoring on 11 December. It is not an independent second human annotator and was not adjudicated, and it favours both TotalSegmentator tasks and any model whose levels agree with theirs. The plan's level claim needs references no tool produced, so it cannot rest on this one.
- **A single human reference:** Omar's annotator-1 points for the 76 test exams, on their own, 1,258 points. It is a single human read that no tool produced, not adjudicated, and it passed its check with 0 errors. Omar placed no points on one exam, so level accuracy against it covers 75 exams.
- **The merged reference:** the two reads above, combined.
  - Omar's points were compared with them on 12 December. Of 1,280 labels, the two name the same level for 1,173 (937 within 5 mm, 236 farther apart) and conflict on 19, in 10 exams.
  - Omar alone placed 66 points, most at T2-T3 and T3, and the candidates alone placed 22.
  - 343 labels are flagged in all, and no person adjudicated them. At Hatem's request, an AI assistant (Claude) wrote and applied a rule, with no image viewed: agreed points are averaged; wherever the two disagree, Omar's point stands; points only the candidates placed are dropped. So the merged reference carries exactly Omar's levels.
  - No one looked at the images for the 19 level conflicts. A second automated check, also written and run by an AI assistant, counted the expert mask's discs from levels both reads agree on. It named Omar's level for 7 conflicts and the candidates' for 1. For the other 11 the masks could not settle it: 6 counted to neither read's label, and 5 gave counts from above and below that disagree. No exam changed.

**External references.** spine-generic's and neck positions' manual disc points are Spinal Cord Toolbox labels at each disc's posterior tip; no tool produced them. B is scored on the T2w points. whole-spine's labels come from TotalSpineSeg's pipeline, so agreement with them is an internal check, not an external test.

### 1.6 Metrics

One `score` stage scores every model the same way (`runs_to_be_done/METRICS.md`):
- **Dice** per structure, foreground only, inside the reference's craniocaudal extent. Macro Dice is the mean of body and disc Dice. Discs also get normalized surface Dice at 2 mm.
- **Detection:** voxel and structure precision and recall. A structure is a face-connected piece of at least 10 mm³; pieces match at an IoU of at least 0.5.
- **Level accuracy:** the share of reference points that fall inside a predicted structure of the right kind and level; the off-by-one rate; the macro-F1 over levels.
- **Level presence:** specificity and ROC AUC over the template's 17 levels, scoring each level by the volume the model names with it.
- **Kept for comparison:** HD95, and the official Dice, which averages 2D Dice over slices and scores a slice where both masks are empty as 1.0. Any comparison with the descriptor's published ensemble values, 0.9287 for bodies and 0.9039 for discs, must use that function. **Never reported:** voxel accuracy, specificity and AUC.
- **External tests:** a disc point takes the level of the nearest voxel B labels as disc within 5 mm, or is missed. This was fixed on 6 November, before any score.

Metrics are computed per exam and averaged over exams, except the macro-F1 and the level-presence AUC, which are pooled.

### 1.7 Statistics

The unit is the patient: 95% intervals come from a patient-level bootstrap with 2,000 resamples. The primary family was named in advance:
1. B's level accuracy against each public tool on the 76 test exams, paired by exam, two-sided. We report it against each of the three references.
2. Non-inferiority of B's macro Dice to the gold plus silver in-domain nnU-Net, fold 0 against fold 0, with a margin of 0.01. It passes when the paired 95% interval's lower end is above -0.01.

The seven p-values are Holm-adjusted together; everything else is exploratory. On 76 patients with a true difference of zero, the test's power is about 83% if the paired differences have an SD of 0.03, and over 99% at 0.02. External level accuracy has Wilson intervals, clustered by site group for spine-generic and by subject for neck positions.

### 1.8 Compute

Everything ran on Kaggle, in sessions of up to 12 hours on two 16 GB T4s, stopped at 11 hours and resumed from checkpoints, spread over the team's accounts at about 30 GPU-hours a week each. With no 24 GB GPU, every nnU-Net is ResEnc-M, and every model trains 250 epochs, since nnU-Net's 1,000 would take about 85 hours per fold. One training of B takes about 30 GPU-hours. Images, points and per-exam tables stay in private Kaggle storage.

Sources (Methods): plan, Sections 1.1 to 1.4, 3.2, 5.1 to 5.3 and 5.5 to 5.7; `runs_to_be_done/METRICS.md`, `MODELS.md` and `README.md` (decisions on record, annotation roles, Done table); `docs/level_point_protocol.md`; `docs/kaggle_runbook.md` (stages 3, 4 and B2); reports `2026-11-07_A3-spineps-2_review.md`, `2026-11-08_A4-spineps_A6-gold-f23.md`, the A3 and A4 reports of 18 and 21 November, `2026-11-15_B2-ablation.md`, `2026-11-22_B-fix-f0.md`, `2026-11-29_B7-train.md`, `2026-12-11_A10-test-airef.md`, `2026-12-12_paired-tests-airef.md`, `2026-12-12_A10-test-human-refs.md`, `2026-12-12_B5-frozen.md`.

## 2. Results

### 2.1 Development

**The tools on the 414 development exams** (Table 3; macro Dice with 95% patient-level bootstrap intervals; no level accuracy). Five tools' rules were chosen on these exams, so their numbers are in-sample for the setting tuned. In the tuning, TotalSpineSeg's body Dice was 0.773 at 2 mm, against 0.772 at 1 mm and 0.762 at 3 mm; SPINEPS's disc Dice was 0.805 with endplates joined to the disc, against 0.755 without.

**Table 3.** The tools on the development exams.

| Tool | Macro Dice | Body Dice | Disc Dice | Disc surface Dice |
|---|---|---|---|---|
| SPINEPS | 0.818 [0.813, 0.822] | 0.830 | 0.805 | 0.924 |
| TotalSegmentator `total_mr` | 0.769 [0.764, 0.773] | 0.804 | 0.733 | 0.881 |
| TotalSpineSeg | 0.762 [0.757, 0.766] | 0.773 | 0.750 | 0.921 |
| VIBESegmentator | 0.756 [0.752, 0.761] | 0.795 | 0.717 | 0.887 |
| TotalSegmentator `vertebrae_mr` | 0.341 [0.339, 0.343] | 0.682 | 0.000, no discs | 0.000, no discs |
| MRSegmentator | 0.133 [0.125, 0.142] | 0.266 | 0.000, no discs | 0.000, no discs |

**B and the in-domain models, fold 0.** These are development numbers on fold 0's 82 CSpineSeg expert validation exams, not comparable with Table 3, with the same score-stage Dice for all three: gold plus silver 0.8927, B 0.8875 and gold only 0.8870. B minus gold only is +0.0004 (B higher in 33 of the 82 exams); B minus gold plus silver is -0.0052 (B lower in 65 of the 82). On the 47 of these exams that carry TotalSpineSeg's levels, B gives all 460 bodies TotalSpineSeg's level. B learned these levels from TotalSpineSeg, so this is agreement with TotalSpineSeg, not correctness.

Sources: `runs_to_be_done/reports/2026-11-29_A10-dev.md`, `2026-11-08_A4-spineps_A6-gold-f23.md`, `2026-11-28_B-vs-indomain-f0.md`, `2026-11-22_B-fix-f0.md`; `runs_to_be_done/README.md` (Done: A4-tss).

### 2.2 Dice on the 76 test exams

Scored against the expert masks; the level reference plays no part (Table 4, with 95% patient-level bootstrap intervals).

**Table 4.** Dice on the test exams.

| Model | Macro Dice | Body Dice | Disc Dice | Disc surface Dice |
|---|---|---|---|---|
| In-domain, gold plus silver, five folds | 0.893 [0.878, 0.904] | 0.918 | 0.868 | 0.956 |
| In-domain, gold plus silver, fold 0 | 0.892 [0.878, 0.903] | 0.917 | 0.867 | 0.955 |
| B, five folds | 0.886 [0.871, 0.899] | 0.909 | 0.864 | 0.953 |
| B, fold 0 | 0.886 [0.872, 0.898] | 0.909 | 0.863 | 0.954 |
| In-domain, gold only, fold 0 | 0.885 [0.870, 0.897] | 0.911 | 0.859 | 0.947 |
| Baseline 4, naive pooling | 0.872 [0.856, 0.886] | 0.900 | 0.843 | 0.943 |
| SPINEPS | 0.818 [0.804, 0.830] | 0.830 | 0.806 | 0.922 |
| TotalSegmentator `total_mr` | 0.768 [0.750, 0.782] | 0.802 | 0.733 | 0.882 |
| TotalSpineSeg | 0.765 [0.753, 0.776] | 0.775 | 0.756 | 0.927 |
| VIBESegmentator | 0.759 [0.747, 0.770] | 0.796 | 0.723 | 0.893 |
| TotalSegmentator `vertebrae_mr` | 0.340 [0.335, 0.345] | 0.681 | 0.000, no discs | 0.000, no discs |
| MRSegmentator | 0.130 [0.111, 0.148] | 0.259 | 0.000, no discs | 0.000, no discs |

- Baseline 3 uses the gold plus silver five-fold masks, so its Dice is that row's. B's folds 1 to 4, each alone, score 0.885 to 0.886.
- B's fold 0 is 0.006 below its comparator's fold 0 (0.886 against 0.892); on development (fold 0) the gap was 0.005. These intervals are not paired; the paired test is in Section 2.4.
- The tools' test Dice is within 0.003 of their development Dice, so the test exams behave like the development exams.
- Body Dice that rests on a canal cut is descriptive. Dice against the tools is not used for a "beats" claim, because they were built for other label protocols.

Sources: `runs_to_be_done/reports/2026-12-11_A10-test-airef.md`.

### 2.3 Level accuracy on the 76 test exams: AI-assisted reference

Every number here is against the AI-assisted reference: Ranim's AI-generated candidate points, with vertebral bodies from TotalSegmentator `vertebrae_mr` and discs from `total_mr`, reviewed and approved by Hatem. It is not an independent second human annotator, it was not adjudicated, and it favours both TotalSegmentator tasks. Read every row of Table 5 with that in mind.

**Table 5.** Level accuracy against the AI-assisted reference.

| Model | Level accuracy | Off by one level | Level macro-F1 |
|---|---|---|---|
| TotalSpineSeg | 0.973 [0.954, 0.988] | 0.016 | 0.976 |
| B, fold 0 | 0.973 [0.955, 0.987] | 0.016 | 0.974 |
| B, five folds | 0.971 [0.953, 0.986] | 0.017 | 0.972 |
| SPINEPS | 0.967 [0.947, 0.984] | 0.013 | 0.972 |
| TotalSegmentator `total_mr`, source of the reference's discs | 0.902 [0.845, 0.951] | 0.082 | 0.905 |
| Baseline 3, two-stage | 0.882 [0.851, 0.912] | 0.067 | 0.890 |
| In-domain, gold plus silver, fold 0 | 0.590 [0.512, 0.672] | 0.161 | 0.580 |
| In-domain, gold plus silver, five folds | 0.588 [0.508, 0.670] | 0.180 | 0.580 |
| In-domain, gold only, fold 0 | 0.576 [0.496, 0.658] | 0.206 | 0.563 |
| Baseline 4, naive pooling | 0.549 [0.474, 0.622] | 0.198 | 0.521 |
| TotalSegmentator `vertebrae_mr`, source of the reference's bodies | 0.537 [0.533, 0.541] | 0.000 | 0.511 |
| VIBESegmentator | 0.231 [0.190, 0.279] | 0.146 | 0.170 |
| MRSegmentator | 0.009 [0.001, 0.019] | 0.024 | 0.015 |

- **The bias shows in `vertebrae_mr`'s row.** Its 0.537 is almost exactly the bodies' share of the points (649 of 1,210 is 0.536), and it is never off by one, because the reference's bodies are its own. `total_mr` is favoured on the discs in the same way.
- **B, TotalSpineSeg and SPINEPS are level, at about 0.97,** with intervals that overlap almost completely; B is clearly ahead of the other four tools. Agreement on 97% of points cannot show whether the three are right or share errors with the reference.
- **Baseline 3** loses 0.09 against TotalSpineSeg's own levels (0.882 against 0.973). **Baseline 4** names levels far less well than B (0.549 against 0.971); this comparison shows what B's label sets buy.
- **The in-domain models name no levels:** their 0.58 to 0.59 measures the count-from-C2 rule, not the models. B's folds 1 to 4, each alone, score 0.969 to 0.971.
- **Level presence is left out.** A level counts as absent when the candidates have no point for it, and `vertebrae_mr` still names a structure at many such levels (specificity 0.616), so "absent" reflects how the candidates were picked more than the images. B's specificity is 0.050 and its AUC 0.529.

Sources: `runs_to_be_done/reports/2026-12-11_A10-test-airef.md`.

### 2.3b Level accuracy against the human-based references

Omar's points alone cover 75 exams and 1,258 points. The merged reference carries the same levels, with agreed points averaged. Dice does not change.

**Table 5b.** Level accuracy against the three references.

| Model | Omar's points | Merged | AI-assisted |
|---|---|---|---|
| TotalSpineSeg | 0.997 [0.993, 1.000] | 0.998 [0.995, 1.000] | 0.973 [0.954, 0.988] |
| B, five folds | 0.992 [0.984, 0.998] | 0.993 [0.986, 0.998] | 0.971 [0.953, 0.986] |
| B, fold 0 | 0.992 [0.984, 0.998] | 0.993 [0.986, 0.998] | 0.973 [0.955, 0.987] |
| SPINEPS | 0.984 [0.974, 0.993] | 0.985 [0.976, 0.993] | 0.967 [0.947, 0.984] |
| TotalSegmentator `total_mr` | 0.911 | 0.914 | 0.902 |
| Baseline 3, two-stage | 0.909 | 0.909 | 0.882 |
| In-domain, gold plus silver, fold 0 | 0.590 | 0.590 | 0.590 |
| In-domain, gold plus silver, five folds | 0.587 | 0.587 | 0.588 |
| In-domain, gold only, fold 0 | 0.563 | 0.563 | 0.576 |
| Baseline 4, naive pooling | 0.536 | 0.535 | 0.549 |
| TotalSegmentator `vertebrae_mr` | 0.514 | 0.514 | 0.537 |
| VIBESegmentator | 0.222 | 0.222 | 0.231 |
| MRSegmentator | 0.010 | 0.010 | 0.009 |

- Against the human read, the three leading models all score higher than against the AI-assisted reference. `vertebrae_mr`, which made the candidates' bodies, scores lower.
- The order is the same under every reference. TotalSpineSeg, B and SPINEPS are within about 0.01 of each other and far ahead of everything else.

Sources: `runs_to_be_done/reports/2026-12-12_A10-test-human-refs.md`.

### 2.4 Paired tests: the primary family

The level rows are against the AI-assisted reference above (Ranim's AI-generated TotalSegmentator candidates, reviewed and approved by Hatem; not an independent human read, not adjudicated, favouring both TotalSegmentator tasks). In them, B is the five-fold model, the final B. The Dice row does not use the reference.

**Table 6.** The primary family, Holm-adjusted together.

| B against | Metric | B minus the other | 95% interval | p | Holm p | Exams B higher, lower, equal |
|---|---|---|---|---|---|---|
| TotalSpineSeg | Level accuracy | -0.002 | -0.010 to +0.006 | 0.58 | 0.76 | 3, 6, 67 |
| SPINEPS | Level accuracy | +0.004 | -0.004 to +0.013 | 0.38 | 0.76 | 4, 2, 70 |
| TotalSegmentator `total_mr` | Level accuracy | +0.069 | +0.027 to +0.122 | 0.005 | 0.015 | 10, 2, 64 |
| TotalSegmentator `vertebrae_mr` | Level accuracy | +0.434 | +0.414 to +0.451 | 0.0005 | 0.0035 | 76, 0, 0 |
| VIBESegmentator | Level accuracy | +0.740 | +0.690 to +0.785 | 0.0005 | 0.0035 | 74, 0, 2 |
| MRSegmentator | Level accuracy | +0.962 | +0.943 to +0.979 | 0.0005 | 0.0035 | 76, 0, 0 |
| Gold plus silver in-domain fold 0 (B here is fold 0) | Macro Dice, non-inferiority, margin 0.01 | -0.0061 | -0.0094 to -0.0033 | 0.0025, one-sided | 0.0100 | 12, 64, 0 |

A p of 0.0005 is the floor of a 2,000-resample bootstrap.

- **Dice is non-inferior, narrowly.** B's fold 0 is lower in 64 of the 76 exams, and the interval excludes zero, so B is reliably a little lower. The lower end, -0.0094, clears the margin by 0.0006.
- **Exploratory, outside the family:** five folds against five folds give -0.0062 (-0.0106 to -0.0030; one-sided p 0.012), which does not meet the margin. The confirmatory test is fold 0 against fold 0, named on 18 November, so the primary result stands; the paper shows both.
- **Level accuracy:** after Holm's correction, B is better than both TotalSegmentator tasks, VIBESegmentator and MRSegmentator, and shows no difference from TotalSpineSeg or SPINEPS.

**Against the human-based references.** The same tests on the runs against Omar's points and against the merged reference:

| B against | Omar's points: B minus the other [95% interval], Holm p | Merged: B minus the other [95% interval], Holm p |
|---|---|---|
| TotalSpineSeg | -0.005 [-0.011, 0.000], 0.20 | -0.0055 [-0.0118, -0.0008], 0.11 |
| SPINEPS | +0.008 [-0.002, +0.018], 0.20 | +0.0079 [+0.0008, +0.0165], 0.11 |
| TotalSegmentator `total_mr` | +0.081 [+0.039, +0.132], 0.004 | +0.079 [+0.037, +0.131], 0.006 |
| `vertebrae_mr`, VIBESegmentator and MRSegmentator | +0.478 to +0.982, 0.0035 each | +0.479 to +0.983, 0.0035 each |

The Dice row does not depend on the reference and is unchanged. Against the merged reference, the intervals for TotalSpineSeg and SPINEPS just exclude zero, in opposite directions. The planned test is still not significant, with p 0.054 for each before Holm's correction.

**What the results support.** The plan's headline claim is that B identifies cervical levels more accurately than every public tool, against references no tool produced. It is not supported: against Omar's human read, a reference no tool produced, B is level with TotalSpineSeg and SPINEPS, and TotalSpineSeg may be slightly ahead. The results support a narrower claim, now against a human read, though a single reader:
- B names cervical levels as accurately as the two best public tools, and better than the other four.
- B's Dice stays within 0.01 of an in-domain nnU-Net trained on CSpineSeg alone, fold 0 against fold 0.

Whether the paper makes this claim is open (Hatem and Hadi).

Sources: `runs_to_be_done/reports/2026-12-12_paired-tests-airef.md`, `2026-12-12_A10-test-human-refs.md`.

### 2.5 B's ablations (fold 0, development)

These are development numbers from fold 0: 82 CSpineSeg expert exams (83 before the label fix) and 12 whole-spine subjects. None is a test.

**Choosing the arm.** Before the label fix, square-root sampling (`b`) and nnU-Net's uniform draw (`b-uniform`) both named no CSpineSeg vertebra C2 to T1 (score-stage Dice 0.605 and 0.595); on whole-spine, `b` was higher in all 12 subjects (per-label Dice 0.6833 against 0.4816). After the fix, `b` and its level-agnostic twin `b-agnostic` scored 0.888 and 0.889 on CSpineSeg, but `b-agnostic` called every body T1 or T2. `b` was chosen on 22 November as the only arm that names cervical levels, accepting a lower whole-spine per-label Dice (0.634, against B2's 0.683).

**Table 7.** The ablations of the final arm, each changing one thing in `b`. Marginal Dice is B's own validation Dice; score-stage Dice is the one every model gets.

| Arm | Change from `b` | CSpineSeg marginal Dice | CSpineSeg score-stage Dice | Bodies named as TotalSpineSeg does | whole-spine per-label Dice | whole-spine subjects with a shifted vertebra |
|---|---|---|---|---|---|---|
| `b` | None, the final arm | 0.8923 | 0.8875 | 460 of 460 | 0.6343 | 10 of 12 |
| `b-perdataset` | Square-root sampling over datasets | 0.8917 | 0.8870 | 457 of 460 | 0.6884 | 9 of 12 |
| `b-equalweights` | Every protocol weight 1 | 0.8914 | 0.8881 | 457 of 460 | 0.6377 | 10 of 12 |
| `b-token` | Dataset token as one-hot input channels | 0.8915 | 0.8874 | 457 of 460 | 0.6522 | 9 of 12 |

- On CSpineSeg the four arms are level: mean Dice within 0.002 and marginal Dice within 0.001.
- On whole-spine, per-dataset sampling is 0.054 higher per label than `b` and higher in 11 of the 12 subjects, but it rests on 12 subjects from one fold.
- The dataset token is 0.018 higher per label, but shifts more vertebrae in total: 34 of the 267, against 31 for `b` and 28 for per-dataset sampling.
- Equal weights change nothing measurable. B's arm stays `b`; the ablations are reported as ablations.

Sources: `runs_to_be_done/reports/2026-11-15_B2-ablation.md`, `2026-11-22_B-fix-f0.md`, `2026-12-07_B-ablations-f0.md`; `runs_to_be_done/README.md` (decision of 22 November).

### 2.6 External level tests and whole-spine's out-of-fold check

These were read once, after B was final on 12 December, so no choice about B follows from them. The references are manual disc points that no tool produced. No tool was scored on these sets, so they do not compare B with the tools.

**spine-generic, held-out site groups** (Table 8). Each subject is scored by the fold model that never saw its site group. Every site follows one harmonised protocol and B trains on spine-generic, so this measures B's robustness only.

**Table 8.** B's level accuracy on spine-generic's held-out site groups.

| Site groups' vendor | Level accuracy | 95% interval | Points | Site groups |
|---|---|---|---|---|
| All | 0.999 | 0.996 to 1.000 | 2,331 | 36 |
| GE | 1.000 | 0.979 to 1.000 | 175 | 3 |
| Philips | 1.000 | 0.988 to 1.000 | 312 | 6 |
| Siemens | 0.998 | 0.994 to 0.999 | 1,490 | 24 |
| GE and Philips | 1.000 | 0.964 to 1.000 | 102 | 1 |
| GE and Siemens | 1.000 | 0.948 to 1.000 | 70 | 1 |
| GE, Philips and Siemens | 1.000 | 0.979 to 1.000 | 182 | 1 |

B gets 3 of the 2,331 points wrong, all in Siemens site groups.

**Neck positions, external** (Table 9). B never trained on them. The set has 10 healthy people in three postures, and 19 of its 30 scans have manual disc points; they are scored with B's five-fold predictions.

**Table 9.** B's level accuracy on neck positions.

| Posture | Level accuracy | 95% interval | Points | People |
|---|---|---|---|---|
| All | 0.985 | 0.922 to 0.997 | 132 | 8 |
| Head down (flexion) | 0.944 | 0.732 to 0.991 | 36 | 5 |
| Neutral | 1.000 | 0.926 to 1.000 | 48 | 7 |
| Head up (extension) | 1.000 | 0.926 to 1.000 | 48 | 7 |

B gets 2 of the 132 points wrong, both in head-down scans.

**whole-spine, out of fold (a development check).** Over all 56 subjects, each scored by the fold model that never saw it, B's mean Dice per label is 0.604 (vertebrae 0.638, discs 0.566); a structure at the wrong level counts as a miss. C1 to C7 and the discs down to C7-T1 average 0.778. L3 scores 0.119, and L4, L5, S1 and the lumbar discs score close to 0.

Sources: `runs_to_be_done/reports/2026-12-12_B5-frozen.md`, `2026-11-15_B2-ablation.md` (the per-label measure).

## 3. Limitations

- **The level references.** The plan's reference, two independent human reads adjudicated by a third person, does not exist. We report three instead:
  - an AI-assisted reference, which favours both TotalSegmentator tasks;
  - Omar's points alone, a single human read that no tool produced;
  - the two merged by a rule that keeps Omar's read wherever they differ. An AI assistant wrote and applied the rule, and no person adjudicated. For the 19 level conflicts, a count of the expert masks' discs sided with Omar in 7 of the 8 it could decide.

  The two reads name the same level for 1,173 labels and conflict on 19. That is agreement between one person and a reviewed tool output, not agreement between two human annotators.
- **B learns CSpineSeg's levels partly from TotalSpineSeg** (the board's flag, since 16 November): on 249 expert training exams. spine-generic's level masks are TotalSpineSeg output too, and whole-spine's were corrected from an early TotalSpineSeg model. Against TotalSpineSeg, B is partly a student against its teacher and can inherit its systematic naming errors, so every level comparison with TotalSpineSeg must say so.
- **The Dice margin is narrow.** The confirmatory test clears the margin by 0.0006. The exploratory five-fold comparison has the same gap, -0.0062, but misses the margin (lower end -0.0106).
- **Single folds.** The arm choices and ablations rest on fold 0 alone: 82 CSpineSeg expert exams and 12 whole-spine subjects. Baseline 4 and the gold-only in-domain model also have one fold each.
- **The small neck-positions set.** Only 8 people have points, and the head-down interval runs from 0.732 to 0.991. spine-generic is in-domain for B, and no tool was scored on either set.
- **whole-spine's lumbar failure.** B never names L4 to S1 right on whole-spine, and L3 scores 0.119: a limit of B below the thoracic spine.
- **Other limits.** Every nnU-Net is ResEnc-M at 250 epochs, so the in-domain models do not reproduce False Confidence's ResEnc-L models exactly. Level presence cannot be judged against the AI-assisted reference.
- **Not yet reported:** the official slice-averaged Dice and HD95, detection precision and recall, per-level accuracy, the subgroups, the failure analysis, and the secondary table over all 490 usable expert exams (plan, Section 5.2).

Sources: `runs_to_be_done/reports/2026-12-11_A10-test-airef.md`, `2026-12-12_paired-tests-airef.md`, `2026-12-12_B5-frozen.md`, `2026-12-07_B-ablations-f0.md`; plan, Sections 5.2, 5.3 and 5.5; `runs_to_be_done/README.md` (annotation roles; decisions on record).
