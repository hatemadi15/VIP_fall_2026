# Complementary datasets and suggested paper direction

**Step 3 of the CSpineSeg project.** Search date: 2026-09-30.
**Anchor dataset:** Duke CSpineSeg, MIDRC DOI [10.60701/H6K0-A61V](https://doi.org/10.60701/H6K0-A61V).
**Assumptions agreed with the team (revised 2026-11-06):** we have MIDRC access; all compute runs on Kaggle; radiologist time is optional, and only D depends on it; there is one paper, B, and A is its internal benchmark.

## Recommendation in one paragraph

Pursue one paper, B, built on an internal benchmark A, with a third direction as an option:

- **B. Multi-dataset model: the paper.** Build a level-aware cervical model trained across datasets that use conflicting label protocols.
- **A. Benchmark: inside B.** Test public spine-MRI segmentation tools against CSpineSeg's expert masks. A is not a paper of its own: it is B's internal benchmark, and B documents it in full, with its own methods and results sections (decided 2026-11-06).
- **D, optional. Degeneration grading.** Grade cervical degeneration on CSpineSeg against new radiologist grades, comparing a grader trained on lumbar MRI with one trained on cervical MRI.

A and B together make the paper, and neither needs a radiologist. They use public data plus level points that two trained team members place on the 76 test exams (Section 5.5), and they run on Kaggle (Section 5.7). The claim to aim for is that B identifies cervical levels more accurately than every public tool, with Dice non-inferior to an in-domain nnU-Net; it is not that B beats the tools' Dice (Section 5.3). D has the highest novelty: it would turn CSpineSeg from an anatomy-only resource into the first public cervical degeneration benchmark. It runs only if two radiologists commit the reading time and MIDRC says derived grades may be shared (Section 5.4).

Beating the published CSpineSeg Dice by itself is **not** recommended as a paper goal (see Section 1). We also advise against making silver-label quality control the headline contribution. Nobody has yet detected or corrected CSpineSeg's silver masks, but the DTU group behind False Confidence has the provenance pipeline and a label-error method (Section 1.5), so it could get there first.

## How this was researched, and its limits

- Five parallel searches covered:
  - cervical MRI and spinal cord datasets
  - lumbar and whole-spine MRI datasets
  - CT and paired MR–CT datasets
  - state-of-the-art tools and papers that use CSpineSeg
  - prior art for each candidate idea, plus venues
- The claims most important to the recommendation were checked directly against cloned repositories: the official Dice code, the False Confidence splits and results, spine-generic metadata, and whole-spine labels.
- **Citation counts** were added on 2026-10-01 from Semantic Scholar, cross-checked with OpenAlex where the two disagreed. They are in Appendix B. During the original search these services were blocked, so the first ranking used venue, research group, recency, Kaggle team counts and GitHub stars.
  - **Rule applied:** keep work that is old and widely cited, or recent from a reputable venue or established group; flag anything else.
  - The counts did not change the recommendation (see Appendix B).
- Web search hit a session budget limit part-way through. The search is a strong snapshot, not an exhaustive guarantee.

**Legend:**
- **VERIFIED** means checked in a primary source: a paper page, repository, or data file.
- **Repo-verified** means checked in cloned code or data.
- **UNVERIFIED** means seen only in search excerpts or recalled from memory.

---

## 1. What we learned about CSpineSeg itself

These points correct or extend `docs/literature_review.md` and `docs/dataset_guide.md`.

### 1.1 Gold/silver provenance is recoverable (VERIFIED)

- MIDRC's data dictionary has an `annotation_method` field with the values `Clinically_derived`, `Retrospective_expert`, `Retrospective_general` and `Retrospective_auto` ([midrc_dictionary](https://github.com/uc-cdis/midrc_dictionary), `annotation_file.yaml`).
- The False Confidence code fetches this field from MIDRC's public GraphQL API without a login. It uses project `Open-Duke-CSpineSeg`, where `Retrospective_expert` marks the 491 expert masks ([provenance.py](https://github.com/linusjuni/false-confidence/blob/main/src/false_confidence/splits/provenance.py)). Repo-verified.
- Both demos now read this field (since 2026-10-30): from the Kaggle copy's `CSpineSeg_mask_provenance.csv`, a saved list of expert masks, or MIDRC's API.
- Official repo issue #1 (2026-09-15, unanswered) asks the authors for the 491 expert IDs. So this is not widely known yet.

### 1.2 The official Dice metric is non-standard (repo-verified)

- In `DSC_analysis.ipynb`, `calculate_nifti_all_labels_dice_score` averages **2D Dice over every slice along the last axis**. It scores a slice where both masks are empty as **1.0**.
- Its saved outputs reproduce the published numbers exactly:
  - ensemble vertebral body 0.9287
  - ensemble disc 0.9039
  - 2D model 0.928 / 0.901
  - 3D full-resolution model 0.925 / 0.900
- Any comparison against the published baseline must use this function, and should also report standard 3D Dice, HD95 and normalized surface Dice.

### 1.3 The official split and weights are not public (repo-verified)

- The scripts read placeholder paths (`<PATH_TO_TEST_METADATA_CSV>`, `<PATH_TO_CV_SPLITS_JSON>`).
- The README says trained models are available "via reasonable requests".
- **Action:** email the authors for the 391/100 split and the weights.
- **Public alternative:** use the False Confidence split files (repo-verified):
  - `split_gold.tsv`: 408 gold exams, split 288 / 44 / 76 by patient
  - `split_mix.tsv`: 1,142 exams, split 798 / 116 / 228

### 1.4 Current best public numbers on expert labels (repo-verified)

**False Confidence mixed-label model** (nnU-Net ResEnc-L, 2D+3D ensemble) on its 76 gold test exams, 3D Dice:

| Reference | Vertebral body | Disc | Macro | HD95 vertebral body |
|---|---:|---:|---:|---:|
| Expert masks | 0.922 | 0.872 | 0.897 | 2.09 mm |
| Silver "ruler" | 0.979 | 0.968 | 0.973 | 0.48 mm |

Scoring against the silver ruler inflates Dice by about 8 points, as that paper reports. These numbers are the most reproducible public baseline for expert-label evaluation.

**Official per-level disc Dice** (2D mid-sagittal, connected components, from `connected_component.ipynb`):

| C2/3 | C3/4 | C4/5 | C5/6 | C6/7 | C7/T1 |
|---:|---:|---:|---:|---:|---:|
| 0.915 | 0.900 | 0.894 | 0.871 | 0.879 | 0.907 |

- The mid-cervical discs score lowest (C5/6 0.871, C6/7 0.879), and C2/3 and C7/T1 highest (0.915, 0.907).
- 13 of the 100 test cases are hard-coded as excluded from this analysis.
- The descriptor reportedly attributes those failures to fused bodies and oblique slices, where even the reference masks break automatic level ordering (UNVERIFIED; from a search excerpt of the supplement). This is a concrete target for B.

### 1.5 Other work using CSpineSeg (update to the literature review)

**Superseded on 2026-10-23** by Section 1 of the [literature review](literature_review.md), which lists the thirteen works that use CSpineSeg. The table below is kept as it was, with the Parikh et al. row corrected.

| Work | Status | Quality verdict | Relevance |
|---|---|---|---|
| Zhou et al., [Sci Data 12:1695 (2025)](https://doi.org/10.1038/s41597-025-05975-w) | Peer reviewed | Keep: dataset descriptor, Duke | Baseline |
| Juni, Feragen, Parikh, [False Confidence, arXiv 2607.07852](https://arxiv.org/abs/2607.07852) | FAIMI 2026 workshop at MICCAI (oral per repo); [code](https://github.com/linusjuni/false-confidence) and splits public, released 2026-09-27 | Keep: established DTU group, workshop level | Provenance-aware **evaluation** is done |
| Parikh, Frank, Das, Feragen, [Label bias in segmentation, arXiv 2605.06891](https://arxiv.org/abs/2605.06891) | Preprint, May 2026; NeurIPS 2026 per arXiv v2 | Keep with flag: same group | **Corrected 2026-10-23: does not use CSpineSeg.** Neither arXiv version mentions it; its only spine reference cites False Confidence. It adapts confident learning to audit label bias in segmentation in general, so the group is active on label quality, but this paper is not silver-mask QC on CSpineSeg |
| Parikh, Das, Feragen, [arXiv 2511.00477](https://arxiv.org/abs/2511.00477) | 2025; listed at ISBI by Semantic Scholar | Keep: recent, peer reviewed | Machine-generated labels amplify bias (breast MRI); same line of work |
| Luo et al., [arXiv 2602.09407](https://arxiv.org/abs/2602.09407) | Preprint (also on Research Square) | Keep as a usage example: credible Harvard lab | Single-slice-to-3D reconstruction; **not** a segmentation competitor |
| MedSegMNIST "SpineSegMNIST3D" (Zenodo 20694762) | Redistribution | **Avoid** | Repackages CSpineSeg; likely conflicts with the MIDRC data use agreement |

---

## 2. Public spine-MRI tools our literature review missed

Level-aware vertebra and disc segmentation on sagittal T2 MRI is **already available off the shelf**. None of these tools has been validated against CSpineSeg's expert masks. That gap is what direction A targets.

| Tool | Output | Level IDs? | License | Year · venue | GitHub stars (2026-09-30) | Quality verdict |
|---|---|---|---|---|---:|---|
| [TotalSpineSeg](https://github.com/neuropoly/totalspineseg) | Whole vertebrae C1–sacrum, discs, cord, canal | Yes, anatomical | LGPL-3.0; also inside SCT | 2025 · ISMRM abstract + preprint | 117 | Keep: NeuroPoly; not peer reviewed. Its ISMRM abstracts report validation Dice 0.928, averaged over contrasts, classes and datasets (2024), and Dice 0.84 with labeling accuracy 0.99 (2025), on unnamed test sets (VERIFIED). The preprint's Dice 0.88 vertebrae / 0.80 discs and its lack of a cervical evaluation remain UNVERIFIED, because the preprint cannot be reached. SCT's `spine` task (SCT 7.3; 7.2 was withdrawn) runs only step 1 unless `-label-vert 1` is passed, which gives one label for all vertebrae, so run both steps. The newest weights, r20260730, kept the same training data, and no release used CSpineSeg ([audit](tool_training_data.md)) |
| [SPINEPS](https://github.com/Hendrik-code/spineps) + VERIDAH | Vertebra instances, discs (100+X), endplates (200+X); subregions including the **vertebral body (corpus)** | Yes, handles T13/L6 | Apache-2.0 | 2024 · Eur Radiol; VERIDAH arXiv 2601.14066 | 65 | Keep: TUM group. **Its body subregion maps closest to CSpineSeg's body-only protocol.** It trained on a random 179 of SPIDER's 218 public studies, so all public SPIDER counts as seen |
| [TotalSegmentator MRI](https://github.com/wasserth/TotalSegmentator) | `total_mr`: one vertebra class + one disc class; `vertebrae_mr`: per-level vertebrae, no per-level discs | Vertebrae only | Apache-2.0 | 2025 · Radiology | 3,030 | Keep: top venue. Whole vertebrae, not bodies. `total_mr`'s training data touch none of our datasets; `vertebrae_mr`'s are undocumented, so it is clean only on CSpineSeg, by date ([audit](tool_training_data.md)) |
| [nnU-Net](https://github.com/MIC-DKFZ/nnUNet) ResEnc (M/L) | Framework | — | Apache-2.0 | 2021 Nat Methods; "Revisited" MICCAI 2024 | 8,921 | Keep: the in-domain baseline to match |
| [SpineNetV2](https://github.com/rwindsor1/SpineNet) | Detects and labels vertebral bodies; lumbar grading | Yes | Non-commercial | 2022 tech report (V1 MICCAI 2020) | 59 | Older, established Oxford VGG group; optional |
| [nnInteractive](https://github.com/MIC-DKFZ/nnInteractive), MedSAM2, SAM-Med3D | Promptable segmentation | No | nnInteractive CC BY-NC-SA 4.0; MedSAM2 research and education use only; SAM-Med3D Apache-2.0 | 2024–25 | 502 / 725 / 963 | Useful for annotation and QC, not level-aware. nnInteractive trained on SPIDER, and MedSAM2's training list is unpublished |
| MRSegmentator, VIBESegmentator | MRSegmentator: one "spine" class, probably bodies only. VIBESegmentator: separate vertebral-body, posterior-element, disc, cord and canal classes | No (VIBE instances moved to SPINEPS) | Apache-2.0 / Apache-2.0 | 2025 · Radiol AI / Eur Radiol | 164 / 96 | MRSegmentator: a bodies-only check at most. **VIBESegmentator is worth adding to A**: its body and disc classes match CSpineSeg's protocol, it saw sagittal T2 spine images in training, and it has a sagittal model (ID 99). Both are clean on all our datasets |
| VISTA3D / NV-Segment-CTMR | Per-level vertebrae on CT; on MR only single vertebra and disc classes, learned from TotalSegmentator MR | CT only | NVIDIA non-commercial (NV-Segment-CTMR) | 2025 · CVPR | 298 | Low priority: on MR its errors will track `total_mr`'s |

---

## 3. Complementary datasets

### 3.1 Ranked shortlist

**Tier 1: use for A and B**

| Dataset | Size and scope | Labels | License | Quality verdict | Role |
|---|---|---|---|---|---|
| [spine-generic multi-subject](https://github.com/spine-generic/data-multi-subject) | 267 participants, **43 sites**, Siemens 180 / Philips 50 / GE 37 (repo-verified); 3D T2w at 0.8 mm isotropic, plus T1w, T2\*w, MT, DWI | Level-specific vertebra and disc masks (`label-spine_dseg`, **generated by TotalSpineSeg active learning** on 2025-09-11, with the T2w masks seeded by SPINEPS 1.3.0; newer than the last release tag, so pin a commit: our Kaggle copy is `1c7f204` of 2026-10-06), manual disc points (T2w and T1w; the T2\*w and MT points are warped from T2w), cord, canal, rootlets; `pathology` = 203 HC / 62 MildCompression / 2 DCM; free-text notes naming levels. The 64 non-healthy rows are about 53 people, some scanned at several sites | CC BY 4.0 (LICENSE and Zenodo; `dataset_description.json` says CC0) | Keep: Sci Data 2021 + Nat Protoc 2021, NeuroPoly; widely cited, mostly used in-house | Multi-site external test; level supervision; weak cervical pathology labels |
| [whole-spine, OpenNeuro ds005616](https://github.com/OpenNeuroDatasets/ds005616) | 62 participant rows, 59 with images (56 with T2w), in the copy we use: snapshot 1.1.6 (2026-10-21). 2 Siemens 3T sites, 3D T2 SPACE 1 mm whole spine + T1w. Do not use snapshot 1.1.5, which lost 9 subjects by mistake | Level-specific vertebra and disc masks, **manually corrected** (Warszawer & Molinier, 2024; repo-verified) from PAM50 registration and an early TotalSpineSeg model, per TotalSpineSeg's README; `stenosis` column for 23 rows, 6 of them with cervical levels (10 cervical levels in all) | CC0 | Keep with flag: credible group, dataset DOI only | Manually corrected level ground truth; test set for A |
| [SPIDER](https://spider.grand-challenge.org/) | Public release: 218 patients, 447 sagittal series (T1, T2, T2-SPACE), 4 Dutch hospitals. Another 39 patients form a hidden test set that is scored only on grand-challenge | Vertebrae, discs, canal with level IDs (numbered **bottom-up**, relative); per-disc grades from one radiologist: Pfirrmann, Modic, herniation, bulging, narrowing, spondylolisthesis, endplate/Schmorl | CC BY 4.0 | Keep: Sci Data 2024; 118 citations on 2026-10-01, 123 on 2026-10-23 (Semantic Scholar); public leaderboard, which still holds only the organisers' baselines | Label-protocol partner for B; **grading source for D** |
| [Multi-scanner lumbar vertebral-body/disc set](https://doi.org/10.1038/s41597-022-01222-8) | 34 patients, 12 scanners, 8 image types | Manual **vertebral bodies** and discs, the **same body-only protocol as CSpineSeg** | UNVERIFIED | Keep: Sci Data 2022, small | Protocol-consistent external test; **on hold**, out of B until its licence is confirmed (Section 5.3) |
| [ds004507 head positions](https://github.com/OpenNeuroDatasets/ds004507) | 10 healthy subjects × flexion / neutral / extension, sagittal T2w 0.6 mm | Cord masks from SCT, corrected by hand (29/30 scans); manual disc labels on 19/30, with complete flexion–neutral–extension triplets for only 4 subjects. SCT's rootlet models trained on it | CC0 | Keep: Sci Rep 2023, small | Robustness to neck posture |

**Tier 2: extra sources for D**

| Dataset | Size and scope | Labels | License | Quality verdict | Role |
|---|---|---|---|---|---|
| [RSNA 2024 Lumbar Spine Degenerative (LumbarDISC)](https://www.kaggle.com/competitions/rsna-2024-lumbar-spine-degenerative-classification) | 2,697 patients, 8,593 series (sagittal T1, sagittal T2/STIR, axial T2); multi-institution | Severity (normal/mild, moderate, severe) for canal, foraminal and subarticular stenosis at L1/2–L5/S1, with coordinates; **no masks** | **Non-commercial research, no redistribution** | Keep: 1,874 Kaggle teams (RSNA record); Radiology: AI paper; many follow-ups | Canal-stenosis severity source for D |
| [LSS-MRI AISSLab](https://github.com/AISSLab2025/LSS-MRI-AISSLab-Dataset) | 500 patients, single Turkish hospital, sagittal T2 | Foraminal stenosis boxes (4 grades); 2D **body-only** masks | Non-commercial | Keep with flag: Sci Data 2026; box counts differ between paper and repo | Optional grading and body-only data |

**Tier 3: CT and cross-modality (optional; links to the earlier AUBMC CT paper)**

| Dataset | Size and scope | Labels | License | Quality verdict |
|---|---|---|---|---|
| [RSNA 2022 Cervical Spine Fracture](https://www.kaggle.com/competitions/rsna-2022-cervical-spine-fracture-detection) | 2,019 public training CTs (3,112 total from 12 sites) | Fracture per level C1–C7; boxes on 235 studies; whole-vertebra masks on a subset (about 87, UNVERIFIED) | Non-commercial | Keep: 883 Kaggle teams; Radiology: AI 2023 |
| [VerSe '19/'20](https://github.com/anjany/verse) | 374 CTs | Whole-vertebra masks with levels, centroids, **Genant grades** | CC BY-SA 4.0 | Keep: MedIA 2021 challenge paper; classic benchmark |
| [SynthRAD2025](https://synthrad2025.grand-challenge.org/) head-and-neck | About 156 freely usable MR–CT pairs covering the neck (T1/bSSFP, not T2) | Registered CT; no spine labels | CC BY-NC, and centre D data must be deleted after the challenge | Keep with flag: Med Phys 2025; license caveats |
| [CTSpine1K](https://github.com/MIRACLE-Center/CTSpine1K) | 1,005 CTs; cervical cases come from the HNSCC subset | 25 vertebra classes | CC BY-NC-SA | Keep: MICCAI 2024 Open Data, MELBA 2025 |

### 3.2 Label-protocol differences B must handle

| Dataset | Vertebra definition | Discs | Level IDs | Label source |
|---|---|---|---|---|
| CSpineSeg | **Body only**; no posterior elements; C1 excluded; fusions as one block | Includes bulge/herniation and adjacent endplates | None | 491 expert + 764 model-generated |
| SPIDER | Whole vertebra, including posterior elements (confirmed on real scans) | Yes | Relative, counted from the bottom | Semi-automatic, expert-supervised |
| whole-spine | Whole vertebra, including posterior elements | Yes | Anatomical, in the legacy TotalSegMRI r20240220 numbering (C1 = 41 and C2-C3 disc = 224, counting down), not TotalSpineSeg's current one | Manually corrected (seeded by PAM50 registration and an early TotalSpineSeg model) |
| spine-generic | Whole vertebra (TotalSpineSeg-style) | Yes | Anatomical | TotalSpineSeg-generated (**silver**) |
| Multi-scanner lumbar | **Body only** | Yes | Unknown | Manual |

**Label quirks found in the real data (2026-10-01):**
- **whole-spine** uses the legacy TotalSegMRI r20240220 label map (C1 = 41 and the C2-C3 disc = 224, counting down; 92 = sacrum), not TotalSpineSeg's current one. The data matched it on all 20 subjects checked, and `sub-unfErssm020` has the sacrum value 92 below the L5-S disc. Section 3 of the [literature review](literature_review.md) has a table that converts it to TotalSpineSeg's values.
- **SPIDER** grades for patients 107 and 152 count discs from 0 instead of 1. Their grades must be shifted by one level to line up with the masks, or every grade lands on the wrong disc. The demo does this and flags it. The three Zenodo versions that include gradings carry the same grades (checked 2026-10-30; the first version, 8009680, has none): the newest record, 10159290, only renames the last column from `Pfirrman` to `Pfirrman grade`, so the shift is still needed, and the demo accepts either header.

**Leakage and circularity rules:**
- Never score a tool on data it was trained on. The checks below cover each tool's current weights, as of 2026-10-30; [tool_training_data.md](tool_training_data.md) has the full table, sources and version pins.
- **TotalSpineSeg** trained on all of spine-generic, 55 of whole-spine's 59 imaged subjects, and 176 public SPIDER studies, including 30 of the 39 in SPIDER's official validation split.
- **SPINEPS** trained on a random 179 of SPIDER's 218 public studies, with unpublished IDs, so all public SPIDER counts as seen.
- **SPIDER's hidden test** (39 studies, scored on grand-challenge) is therefore the only clean SPIDER test for these tools.
- **SCT:**
  - the cord, canal and rootlet models trained on spine-generic, and the rootlet models on the neck-positions set;
  - SCT 7.3's canal model (r20241126) trained on 7 whole-spine cases and never saw SPIDER, so public SPIDER canal masks are a clean test for it;
  - SCT master's canal model (r20260406) trained on all 218 public SPIDER studies.
  - Pin SCT 7.3.
- **Trained on public SPIDER:** nnInteractive, SLIP, CoM3eT, Gu et al.'s SAM fine-tunes, and every model trained on the CVPR 2025 BiomedSegFM challenge data (BiomedParse v2, SAM-Med3D's CVPR checkpoints, SegVol-for-SegFM).
- **Trained on CSpineSeg:** the descriptor's nnU-Net, False Confidence's models, a course project's public checkpoint (`vdorn5/aai-521-final-project`) and any model trained on MedSegMNIST's cubes. No general-purpose tool did.
- spine-generic masks were **produced by TotalSpineSeg**, so scoring TotalSpineSeg against them is circular. Their T2w vertebra and disc masks were also refined with SPINEPS 1.3.0 output (TotalSpineSeg's active-learning notes), so scoring SPINEPS against them is partly circular too. For spine-generic, use only its manual T2w and T1w disc points for level accuracy (the T2\*w and MT points are warped from T2w), and only for tools not trained on spine-generic.

### 3.3 Evaluated and dropped

- **Too small, old or saturated:**
  - MICCAI 2015 IVD (25 scans)
  - IVDM3Seg 2018
  - SCGM Challenge (cord grey matter only)
  - Akdeniz MS cord set (2D PNG, license unknown)
- **No spine labels:**
  - HNTS-MRG 2024
  - AAPM RT-MAC
  - OpenMind (114k volumes, mostly head)
- **No cervical coverage:** SynthRAD2023, Gold Atlas.
- **Uncertain access:** MRSpineSeg/SpineParseNet, BIMCV MIDAS lumbar subset.
- **Not public:**
  - NAKO
  - UK Biobank (application required)
  - AO Spine DCM trials
  - SCIseg multi-site
  - Oxford Genodisc
  - SPINEPS/VERIDAH training labels
  - RSNA hidden test labels
- **No public cervical MRI dataset with per-level degeneration or stenosis grades was found.** Large cervical cohorts exist (e.g., Rhee et al. 2025, 7,645 patients, Kang grades), but their data are private. That scarcity is the case for D.
- **Nearest public cervical set (found 2026-10-23):** [MMCSD](https://doi.org/10.1038/s41597-025-05403-z), Sci Data 2025. It has 250 surgical cervical spondylosis patients with sagittal T1w and T2w and axial T2w MRI, plus CT. Its labels are neck-pain VAS scores before and one year after surgery, diagnosis type and operated segments. It has no per-level grades or masks, so D's benchmark would still be the first, but D should cite MMCSD; its operated segments could serve as another weak external check. Its data are CC BY 4.0 on Synapse (syn63903115).
- **Other portals:** no other spine MRI collection on MIDRC; TCIA spine collections are CT only.

### 3.4 Data on Kaggle

CSpineSeg and five of the datasets above have private copies on Kaggle, so a notebook can attach them instead of downloading them. The README's [Kaggle copies](../README.md#kaggle-copies) section gives each copy's path in a notebook and how to unpack the packed ones.

- **Access (checked 2026-10-16, and for whole-spine again on 2026-10-23 after its update).** Every copy is private. The other four team members are collaborators: admins on CSpineSeg, readers on the rest. Anyone else must be added by the owner.
- **Conditions.** CSpineSeg users need their own MIDRC account with the Data Use Agreement accepted. RSNA LumbarDISC users must first accept the competition rules: non-commercial use only, and no sharing with anyone who has not accepted them.
- **Storage.** The copies take about 103 GB, and the two shared datasets made from them about 40 GB more, of the 200 GB a Kaggle account can keep private.
- **Shared datasets (2026-11-14).** B's combined data, [hatemmadi/spinebench-b-data](https://www.kaggle.com/datasets/hatemmadi/spinebench-b-data), and the 2D dataset, [hatemmadi/spinebench-2d](https://www.kaggle.com/datasets/hatemmadi/spinebench-2d), both made from the copies; private, the team are readers. Version 2 of both (2026-11-17) holds the data rebuilt with code version 33, CSpineSeg's labels fixed; version 3, the same day (code version 35), also sets aside the 4 CSpineSeg training exams of Section 5.1's exclusion criteria, and is the one models train on.

| Dataset | Kaggle copy | Size | Used for | Notes |
|---|---|---|---|---|
| CSpineSeg | [hatemmadi/duke-cspineseg-private](https://www.kaggle.com/datasets/hatemmadi/duke-cspineseg-private) | 22.5 GB | A (491 expert masks), B (training and the 76-exam gold test), D (the exams the radiologists grade) | All four MIDRC bundles, downloaded 2026-10-09. `CSpineSeg_mask_provenance.csv` marks each mask expert or model-generated, from MIDRC's `annotation_method` |
| spine-generic | [hatemmadi/spine-generic-multi-subject](https://www.kaggle.com/datasets/hatemmadi/spine-generic-multi-subject) | 17.2 GB, packed | A (manual disc points), B (silver levels; 43-site test), D5 | One `.tar.xz` archive of git commit `1c7f204` (2026-10-06); 17.9 GB unpacked |
| whole-spine (ds005616) | [hatemmadi/openneuro-ds005616-whole-spine](https://www.kaggle.com/datasets/hatemmadi/openneuro-ds005616-whole-spine) | 9.8 GB, packed | A and B (manually corrected levels), D5 (cervical stenosis levels) | Snapshot 1.1.6, complete (Section 3.1), since 2026-10-23; 10.0 GB unpacked. Version 1 of the Kaggle dataset held only the 50 subjects that 1.1.5 kept |
| SPIDER | [hatemmadi/spider-lumbar-spine-mri](https://www.kaggle.com/datasets/hatemmadi/spider-lumbar-spine-mri) | 3.8 GB | B (protocol partner; lumbar test), D (grader training) | Grades for patients 107 and 152 need the one-level shift (Section 3.2) |
| ds004507 head positions | [hatemmadi/openneuro-ds004507-neck-positions](https://www.kaggle.com/datasets/hatemmadi/openneuro-ds004507-neck-positions) | 4.3 GB | A and B (robustness to neck posture) | |
| RSNA LumbarDISC | [hatemmadi/rsna-2024-lumbar-spine-private](https://www.kaggle.com/datasets/hatemmadi/rsna-2024-lumbar-spine-private) | 35.3 GB | D (canal-stenosis severity) | The competition's own download, in the competition's layout |
| spine-generic source data | [hatemmadi/spine-generic-multi-subject-sourcedata](https://www.kaggle.com/datasets/hatemmadi/spine-generic-multi-subject-sourcedata) | 10.3 GB, packed | Not used by the plan, except to reproduce results published before February 2025 | Each site's own BIDS NIfTI and JSON files (no DICOM), before spine-generic's reorientation and resampling. They were the dataset's main images until PR #176 moved them in February 2025, so pre-2025 papers analysed them |

**Not on Kaggle yet.** Copying these is left for a later step.
- **Multi-scanner lumbar set** (Tier 1; on hold as B's protocol-consistent test). Its licence is still unverified (Section 7), and it stays out of B until that is confirmed.
- **LSS-MRI AISSLab** (Tier 2; optional for D).
- **Tier 3 CT sets** (optional): VerSe, SynthRAD2025 and CTSpine1K. RSNA 2022 cervical fracture is about 343 GB, more than the 200 GB limit; a notebook can attach the competition's own data instead, once its rules are accepted.

---

## 4. Candidate ideas scored

| Idea | Novelty | Feasibility | Closest prior work | Decision |
|---|---|---|---|---|
| **A.** Benchmark public spine tools on CSpineSeg expert masks | Medium–High | Very high | None on cervical expert labels. TotalSpineSeg reportedly left cervical segmentation unevaluated; SPINEPS found cervical weakest (NAKO internal test only) | **Recommended** |
| **B.** Level-aware model trained across datasets with conflicting label protocols | Medium | High | MultiTalent (MICCAI 2023, DKFZ; CT organs); annotation-style conditioning (MELBA 2022); TotalSpineSeg harmonizes by registration and correction, not conditioning. Nothing spine-specific for body-only vs whole-vertebra | **Recommended** |
| C. Provenance-aware training + anatomical QC of silver masks | Low–Medium | High | DTU group: False Confidence (2607.07852) on CSpineSeg, and a label-error method on other data (2605.06891, NeurIPS 2026); SegAE (JHU, 2026) | Optional add-on to B, not the headline |
| **D.** Degeneration grading on cervical MRI: lumbar-trained vs cervical-trained graders | **High** | Medium (needs radiologist grades) | Lumbar only: Monzon, Zisserman, Jamaludin et al., arXiv 2608.04810 (2026). Private-data cervical models: Hallinan (BMC Med Imaging 2024), Spine J 2024, and Rhee et al. (Skeletal Radiology 2025), whose Kang-grade weights are public. No lumbar → cervical transfer study and no public cervical grading benchmark found (MMCSD has cervical spondylosis MRI with neck-pain scores but no grades; Section 3.3) | **Optional**: runs only if radiologists commit the time (Section 5.4) |
| E. Unsupervised CT → MRI transfer of level labels | Low–Medium | Medium | MRI level labeling already solved (TotalSpineSeg, SPINEPS, TotalSegmentator); Graf et al. 2023 (MRI → CT translation) | Not now; revisit to link with fracture work |
| F. Cervical morphometry by age/sex | Low–Medium | High | Streckenbach et al. 2022 (10,215 NAKO spine MRIs); CSpineSeg is a clinical, not healthy, cohort | Not now; possible side analysis |
| G. Metric inflation from silver reference masks | Low | — | Done by False Confidence | Drop |

---

## 5. Recommended direction: one paper, B, with A inside it and D optional

**Revised 2026-11-06: one paper.** B is the paper and the goal of the work. A is no longer a separate paper: it is B's internal benchmark, run exactly as Section 5.2 describes and documented in full in B, with its own methods, results and failure analysis. The MIDL 2027 submission of A is dropped, and with it A's 13 November go/no-go and its 30 November and 4 December deadlines (Section 5.8).

**Revised 2026-10-30.** This section changed after an independent review of the plan and two team decisions: radiologist involvement is optional, and all compute runs on Kaggle.
- A and B no longer need a radiologist. Their level references are points placed by two trained team members (Section 5.5).
- D needs radiologist grades, so it runs only if radiologists commit the time.
- The headline claim now rests on level identification rather than Dice (Section 5.3).
- Smoke tests on Kaggle's CPUs and GPUs (2026-10-30) measured the training speed. nnU-Net's full schedule does not fit the quota, so every model trains for 250 epochs (Section 5.7; [runbook](kaggle_runbook.md), Section 8).

### 5.1 How the parts connect

```mermaid
flowchart LR
    P["Level points on the 76 test exams<br/>two team annotators; radiologist review optional"] --> A["A. Benchmark<br/>public tools on CSpineSeg expert masks"]
    P --> B["B. One model across label protocols<br/>level-identified bodies + discs"]
    A --> B
    T["TotalSpineSeg or SPINEPS levels<br/>(never trained on CSpineSeg)"] -->|"per-level crops"| D["D, optional. Degeneration grading<br/>lumbar-trained vs cervical-trained graders"]
    R["Optional radiologist grading<br/>76 test exams, double-read"] --> D
    B -.->|"ablation D3"| D
```

B is the paper, and A is the internal benchmark it reports in full: A's numbers are the baselines B must beat on level identification. D runs only if two radiologists commit the reading time in Section 5.5. D takes its crops from a public tool that never saw CSpineSeg, so it does not have to wait for B. The pattern still follows the earlier AUBMC CT paper: localize anatomy, assign levels, then make per-level predictions.

**Shared data and splits.** Every CSpineSeg subset is defined by patient ID, never by exam.
- **Test set:** the 76 expert exams of the False Confidence gold test split. All headline numbers in A, B and D come from these exams.
- **Test patients:** every exam of a test patient stays out of all training, tuning, pretraining and rule development. That would include any of the 83 expert exams outside the False Confidence files, and any silver exam. The split manifest found none: no test patient has another exam in CSpineSeg.
- **Development set:** all other expert exams, 414 of them, including the 10 practice exams for the annotators. Every rule (the body-only mapping, thresholds, post-processing) is fixed on these before any test score is read.
- **B's model choices (decided 2026-11-06):** ablations, the checkpoint and any rule of B's are judged only on CSpineSeg development exams (fold validation Dice, and the points on the 10 practice exams once placed) and on whole-spine's out-of-fold agreement. Nothing measured on spine-generic or the neck-positions set enters a choice, because those are B's tests (Section 5.3).
- **Silver pool:** the model-generated masks of non-test patients, all 764 of them, for B's semi-supervision only. They are never test truth.
- **Excluded:** the one localizer series, which leaves 1,254 usable exams. It is one of the 491 expert exams, so 490 expert exams are usable.
- **Set aside from training (supervisor's review, 2026-11-17):** the CSpineSeg training exams whose masks reach below T8, the end of CSpineSeg's level range in B, where B's labels cannot state them truthfully. Counted head first from C2-C3, where CSpineSeg's annotation starts, a mask with more than 14 discs (to T8-T9), or with a body under its 14th, reaches beyond. The rule was fixed from the masks alone, before any model scored these exams, and it agrees with TotalSpineSeg's levels on all 414 development exams. It sets aside 4 of the 1,178 training exams: 1 development exam, which reaches T10, and 3 silver. They are out of B's data, so out of every model trained on B's folds (B, baseline 4 and the in-domain references on B's split), for training and validation alike. The test set is untouched, and every other exam keeps its fold.
- **Manifest:** written by `python -m spinebench splits` on 2026-10-30, in the private Kaggle notebook `hatemmadi/spinebench-cspineseg-splits`, with every input check passing. It covers 1,255 exams from 1,232 patients, and its SHA-256 is `bec7acffef29aba86c45edd61b8cab948361e3c2737cb0606088ea35ed28d8db`. It lists patient-level IDs, so it stays in that notebook's output.
- **Descriptive set:** all 491 expert exams, for a secondary table that covers the public tools only.

### 5.2 A, B's internal benchmark: public tools on CSpineSeg expert masks

A is run in full, as below, and reported inside B's paper rather than as a paper of its own (Section 5). Nothing in its protocol changes: the same exams, tools, rules and metrics, fixed on development exams before any test score is read.

**Question.** How well do public spine-MRI tools segment the cervical spine and identify its levels on expert-labelled clinical MRI, and where do they fail?

**Data.**
- **Headline table:** the 76 test exams, with the team's level points (Section 5.5). Every tool and both in-domain references are scored on these same exams.
- **Secondary table:** all 491 expert exams, for the tools only and for Dice-type metrics only.
- **External level tests:**
  - spine-generic's manual T2w and T1w disc points, for tools not trained on spine-generic;
  - the neck-positions set's manual disc points, for robustness to posture;
  - whole-spine's labels, separately and only for tools not trained on them, because they are manually corrected TotalSpineSeg-pipeline output.

**Tools** (pins and training data in [tool_training_data.md](tool_training_data.md)):
- TotalSpineSeg, both steps (`sct_deepseg spine -label-vert 1` in SCT 7.3, or the standalone CLI)
- SPINEPS + VERIDAH
- TotalSegmentator `total_mr`; `vertebrae_mr` on CSpineSeg only, because its training data are undocumented
- VIBESegmentator: vertebral-body and disc classes; sagittal model ID 99
- MRSegmentator, as a bodies-only check
- **In-domain references:** nnU-Net retrained by the team on the False Confidence splits, reproducing M_gold (expert exams only) and M_mix (expert plus silver), because neither model's weights are released. M_mix is the model behind the public 0.897 baseline. **Cut on 2026-11-17 (supervisor's review):** M_gold and M_mix are not trained. The in-domain models on B's split, the same two models on B's folds, take their place as fold-0 models, tested on the same 76 test exams.
- No CSpineSeg-trained model, such as the public course-project checkpoint, in any role other than in-domain reference.

**Label mapping.**
- **Discs:** comparable across protocols; score them directly.
- **Vertebral bodies:** use each tool's own body output where it has one (SPINEPS's corpus subregion, VIBESegmentator's `vertebra_body`). For whole-vertebra tools, fix the cut that removes posterior elements on development exams before any test score is read. Report their body Dice as descriptive, not ranked.
- **Labels with no level name:** a tool's value whose level has no name in this scheme keeps its class but not a level. It counts toward Dice and scores "no level" at a level point. For SPINEPS this covers 101, a disc-labelled piece above C2's body that it numbers "below C1", and the endplates beside vertebrae it named L6 and S1 on cervical exams (225, 226). This was fixed from SPINEPS's source on 2026-11-07, before any of its scores was read.
- **Extent:** score the full annotated extent of each exam rather than cropping to C2–T1. One declared rule removes predictions outside the reference's craniocaudal extent, the same for every tool, and the exams where the rule fails are reported.

**Metrics.**
- **Primary:**
  - level-identification accuracy: the share of reference points that fall inside a predicted structure with the right level identity, per level and per exam (all levels right);
  - disc 3D Dice, and normalized surface Dice at a 2 mm tolerance.
- **Secondary:**
  - vertebral-body Dice;
  - the official slice-averaged Dice (repository function) beside 3D Dice;
  - HD95;
  - level-wise centroid error.
- **Subgroups:**
  - On the 76 test exams: the fusion, hardware and field-of-view flags from the annotation pass, plus scanner, field strength, age and sex from the metadata.
  - On the 491 exams: metadata subgroups only, since nobody flags the other 415.

**What B's paper reports from A.**
- The first cervical expert-label benchmark of these tools, with a reproducible evaluation script: its own methods and results sections in B, not a short baseline table.
- The contamination account in [tool_training_data.md](tool_training_data.md).
- A table that reports the official and the 3D Dice for every model on the public split, so the two published baselines can finally be compared.
- The baselines B must beat.

### 5.3 Direction B: one level-aware model across conflicting label protocols

**Question.** Can one model learn from datasets whose labels conflict, without inheriting the conflicts, and output level-identified cervical vertebral bodies and discs? The datasets are:
- CSpineSeg: bodies only, no levels;
- whole-spine and spine-generic: whole vertebrae, anatomical levels;
- SPIDER: whole vertebrae, relative levels.

**Label space.** B predicts one shared, fine-grained label set:
- a vertebral body for each level;
- the posterior elements for each level;
- a disc for each level;
- background.

Each dataset's labels are read as unions over that set, through a marginal loss, so no dataset's protocol has to be converted. A dataset token for protocol conditioning stays as an ablation.

| Dataset | Its labels | Read as | Levels supervised? |
|---|---|---|---|
| CSpineSeg (expert; silver at lower weight) | Vertebral body; disc; background | Union of bodies over all levels; union of discs; background = background or posterior elements | No: level identity is marginalized |
| whole-spine (manually corrected) | Whole vertebra per level; disc per level | Body or posterior elements of that level; that disc | Yes |
| spine-generic (TotalSpineSeg silver, lower weight) | Whole vertebra per level; disc per level | As whole-spine | Yes |
| SPIDER (public studies) | Whole vertebra; disc; IDs counted from the bottom | Unions over levels | No: relative IDs are masked out of the level loss |

- **Canal and cord** are not in B. D does not need them from B (Section 5.4). A SPIDER leaderboard entry would need a canal class, which is one reason that entry is optional.
- **Label quality:**
  - provenance weights, in the order expert, manually corrected, silver;
  - anatomical checks: vertebra count and order, and each disc between two bodies. This is idea C as a component.

**Where B's levels come from, and how they are scored.** B learns level identity only from whole-spine and spine-generic, whose level masks come from TotalSpineSeg's own pipeline. So B's level accuracy is reported only against references no tool produced:
- the team's level points on the 76 CSpineSeg test exams;
- spine-generic's manual T2w and T1w disc points;
- the neck-positions set's manual disc points.

**B learns from TotalSpineSeg's levels.** spine-generic's level masks are TotalSpineSeg output, and whole-spine's were corrected from an early TotalSpineSeg model. So on CSpineSeg, B against TotalSpineSeg is partly a student against its teacher, and B can inherit TotalSpineSeg's systematic naming errors. The paper says so, and the failure analysis checks for errors the two share. **From 2026-11-16, B also learns CSpineSeg's own levels from TotalSpineSeg:** on the expert development exams where TotalSpineSeg's levels are consistent (one level per body and disc, contiguous, head to foot; bodies that CSpineSeg's mask joins are cut apart at its own annotated discs), its bodies and discs carry those levels (`multidataset.tss_levels`; supervisor's review). That is about 60% of the expert exams (249 of 414 in a diagnostic of the rule). B2's audit had found that, with level-free CSpineSeg labels, B named no CSpineSeg level at all. Any claim that B identifies levels better than TotalSpineSeg must say this, and the paper reports it openly.

**Baselines.**
1. nnU-Net on CSpineSeg expert exams only (the M_gold reproduction; from 2026-11-17, the gold-only in-domain model on B's split, fold 0).
2. The same on expert plus silver exams (the M_mix reproduction; from 2026-11-17, the gold plus silver in-domain model on B's split, fold 0).
3. A two-stage pipeline: baseline 2's masks with levels from TotalSpineSeg. Each body or disc of M_mix takes the TotalSpineSeg level covering most of its voxels, so its Dice is M_mix's and only level identification differs (`spinebench/baselines.py`).
4. Naive pooling of all datasets after heuristic label mapping: B's cases and folds, but every label forced onto one class, trained as B is. The heuristics:
   - CSpineSeg's bodies are counted down from C2, and its background, posterior elements included, stays background;
   - whole-spine's and spine-generic's vertebrae are cut at the canal;
   - SPIDER's lowest vertebra is taken as L5.

   Against B, it shows what the label sets buy.
5. The public tools from A.

**Scoring the external level tests (fixed 2026-11-06, before any score).** Spine-generic's and neck positions' manual disc points are Spinal Cord Toolbox labels at each disc's posterior tip.
- **Matching:** a point takes the level of the nearest voxel the model labels as disc, within 5 mm; with no predicted disc that close, the point is missed.
- **Which points:** B is trained on T2 only, so it is scored on the T2w points.
- **Intervals:** clustered Wilson intervals, by site group for spine-generic and by subject for neck positions (`spinebench/external.py`).
- **The dataset-token ablation:** the network sees each image's dataset as one-hot input channels. The neck-positions images take spine-generic's token.

**Evaluation.**

| Test set | Role | What it measures |
|---|---|---|
| CSpineSeg test (76 exams) | Primary | Disc and body Dice and normalized surface Dice; level accuracy against the team's points. Reported for the 5-fold ensemble and for each fold model |
| spine-generic (43 sites, three vendors) | Held-out sites, out of fold: B trains on spine-generic, so each subject is scored by the fold model that never saw its site group | B's level accuracy against the manual disc points, by vendor and site, with a site-clustered bootstrap. B's robustness only, not a comparison with the tools: every site follows one harmonised protocol, so B is in-domain there and the tools are not |
| Neck positions (10 people, 3 postures) | External, small | Level stability across posture, against the manual disc points |
| whole-spine 1.1.6 | Internal, out of fold by subject: all 56 subjects | Agreement with manually corrected TotalSpineSeg-pipeline labels; an internal consistency check, not an external test |
| SPIDER hidden test (39 studies) | Optional | Lumbar performance. Needs lumbar output, a canal class and a Docker submission, limited to one a month and five in total |

The multi-scanner lumbar set is dropped from B until its licence is confirmed and a copy exists.

**Claim to aim for.** On the 76 expert-labelled test exams, B identifies cervical levels more accurately than every public tool, against references no tool produced. Its disc and body Dice is non-inferior to the in-domain nnU-Net (the comparator, fixed as M_mix on 2026-11-06 and, from 2026-11-17, the gold plus silver in-domain model on B's split), with a margin of 0.01 macro Dice (Section 5.6). Its level accuracy holds across spine-generic's 43 sites. That claim is about B's fold models, scored out of fold; the final ensemble has seen every site, so it is not scored on spine-generic. Dice against the public tools is reported but not used for a "beats" claim, because they were built for other label protocols.

**Compute.**
- ResEnc-M 3d_fullres, which fits Kaggle's 16 GB T4s. ResEnc-L, which needs about 24 GB, is out because all compute runs on Kaggle.
- Ablations run single-fold; only the final model gets five folds (Section 5.7).

**Implementation (2026-11-06).** `spinebench/multidataset.py`, `marginal.py` and `b_trainer.py` build B as described above; [spinebench.md](spinebench.md#bs-model) has the details. A full run with nnU-Net 2.8.1 on a CPU, on synthetic data, covered every step: planning, preprocessing, training, validation and prediction. On Kaggle (2026-11-13), B's data and baseline 4's were written in full, and the smoke test's validation ran out of memory, which code version 21 fixes ([runbook](kaggle_runbook.md), stage B2).

**Decided 2026-11-06, after an independent review of the code.**
- **spine-generic stays training data and is the 43-site test, scored out of fold.** Holding whole sites out instead would leave about 6 to 10 sites, too few for a claim about sites.
  - Fold groups are participants.tsv's 43 `institution_id` sites, joined where one person was scanned at several sites under different subject IDs (same sex, age, height and weight; Tokyo-01, for example, has three IDs). That makes 36 groups.
  - Folds are balanced over scanner vendors: on data-multi-subject@1c7f204, every fold holds GE, Philips and Siemens subjects, 44 to 60 subjects in all.
- **whole-spine holds nothing out.** All 56 subjects are scored out of fold, each by the fold model that never saw the subject. A fixed hold-out would have taken a fifth of B's only manually corrected level labels for a test on about 11 subjects, and a hash gives anywhere from about 6 to 17.
- **Loss weights are absolute.** The first version divided by the weights it applied, so in any batch of one protocol they cancelled. Now a voxel's cross-entropy is multiplied by its protocol's weight and averaged over all labelled voxels, and each protocol's Dice by its weight, averaged over the protocols present. The values stay at 1.0 for expert labels, 0.75 for manually corrected or expert-supervised ones and 0.5 for silver.
- **Sampling is square-root per protocol, not per dataset.**
  - CSpineSeg's expert exams then get about 24% of the draws rather than 17%.
  - whole-spine, with all 56 subjects, gets about one draw in twelve, against one in thirty under nnU-Net's uniform draw.
  - These shares use about 414 expert and 764 silver CSpineSeg exams, 267 spine-generic subjects and 218 SPIDER T2 series.
- **The first GPU session is an ablation.** It trains fold 0 with square-root sampling on one T4 and nnU-Net's uniform draw on the other (trainers `b` and `b-uniform`). Both are judged on CSpineSeg development Dice only (Section 5.1). B sees about half as many CSpineSeg exams as M_mix, so this tests the Dice non-inferiority risk before five folds are spent.
- **Later ablations:** sampling per dataset (`b-perdataset`), all weights 1 (`b-equalweights`), and the dataset token (`b-token`).

### 5.4 Direction D (optional): degeneration grading on cervical MRI

**D runs only if:**
- two radiologists commit the reading time in Section 5.5; and
- MIDRC has answered whether derived grades may be shared (Section 6).

Without radiologists, D shrinks to a feasibility note with no accuracy claims:
- lumbar-trained and cervical-trained graders run on CSpineSeg;
- their agreement with each other;
- the weak checks in D5.

**Question.** How well do existing graders grade cervical degeneration against a public, double-read cervical reference? One grader is trained on lumbar MRI and one on cervical MRI. How many cervical labels close the gap?

**Why it matters.**
- **No public cervical degeneration benchmark exists.** Existing cervical models use private data. The nearest public set, MMCSD (Sci Data 2025), has neck-pain scores but no per-level grades, and D should cite it.
- **D's lasting contribution is the double-read reference and the learning curve**, not a bet that lumbar transfer works. Brenzikofer et al. already show that a grading-scale shift keeps normal/mild and loses moderate. Rhee et al.'s cervical model will probably beat lumbar transfer at every k, so plan the write-up for that outcome.

**Grades per disc level (C2/3 to C7/T1) on sagittal T2:**

| Finding | Scale | Source it aligns with |
|---|---|---|
| Disc degeneration | Miyazaki (cervical scale) and Pfirrmann 1–5 | SPIDER Pfirrmann |
| Disc height narrowing | Present / absent | SPIDER narrowing |
| Central canal narrowing | RSNA-style three grades: normal/mild, moderate, severe | RSNA LumbarDISC canal severity |
| Central canal stenosis | Kang 0–3 | Rhee et al.'s cervical model |
| Cord signal change | Present / absent | — |
| Disc herniation / bulging | Present / absent | SPIDER herniation, bulging |
| Endplate change | Present / absent | SPIDER endplate |
| OPLL | Present / absent | — |
| Other finding (spondylolisthesis, Schmorl's node) | One present / absent flag | SPIDER; too rare in the neck to model |
| Level QC | Correct level, fused segment, hardware, not assessable | — |

- **Canal narrowing is graded on its own scale.** Kang 3 is cord signal change, a myelopathy sign, not "severe narrowing". So the RSNA-style grade and Kang are compared, not mapped onto each other.
- **Modic typing and foraminal stenosis are left out.** Modic typing needs T1, and foraminal stenosis needs axial views.
- **Scale definitions:** write them into the reading protocol, with RSNA's and SPIDER's written criteria where available. The scale papers, checked on Crossref on 2026-10-30, are Pfirrmann et al., Spine 2001;26(17):1873–8 ([doi](https://doi.org/10.1097/00007632-200109010-00011)); Kang et al., AJR 2011;197(1):W134–40 ([doi](https://doi.org/10.2214/AJR.10.5560)); and Miyazaki et al., J Spinal Disord Tech 2008;21(4):288–92 ([doi](https://doi.org/10.1097/BSD.0b013e31813c0e59)).

**Model.**
- **Crops:** per-level regions from TotalSpineSeg or SPINEPS levels, both clean on CSpineSeg. B's masks are an ablation (D3), so D does not wait for B.
- **Lumbar grader:** trained on SPIDER's sagittal T2 grades and on RSNA LumbarDISC's sagittal T2 series.
  - RSNA's "T2-like" series can be conventional T2, fat-saturated T2, STIR or Dixon.
  - Keep only non-fat-suppressed T2, identified from the images, and report how many studies remain.
- **Cervical grader:** Rhee et al.'s public Kang-grade ensemble ([Hugging Face](https://huggingface.co/rhee1998/snuh_c_spine_mr_t2sag_ccs)), zero-shot. Its weights carry no stated licence, so ask the authors before relying on it.

**Experiments.**
- **D1, zero-shot:** both graders on the 76 test exams.
- **D2, learning curve:** fine-tune the lumbar grader with k = 0, 25 and 100 graded cervical exams from non-test patients, with repeated subsampling. Compare it with:
  - training from scratch;
  - self-supervised pretraining on the 1,254 usable exams minus every test patient's.
- **D3, segmentation guidance:** crops from tool levels versus B's masks versus whole-image grading.
- **D4, agreement:** each model against the adjudicated reference, with the two readers' agreement as the ceiling.
- **D5, weak external check:** spine-generic `MildCompression` with its level-named notes, and the 6 whole-spine participants with 10 cervical stenosis levels.
  - Count people, not rows: spine-generic's 64 non-healthy rows are about 53 people.
  - Report kappa with bootstrap intervals by person.
  - Treat it as an unpowered sanity check, never a headline.

**Licensing.**
- **RSNA LumbarDISC:** non-commercial research only, and no redistribution of its data in any form. Its terms say nothing about trained weights, so confirm before releasing models trained on it.
- **What to publish:** code, but never images or crops.
- **Kaggle collaborators:** everyone on the private RSNA copy must have accepted the competition rules.

### 5.5 Annotation: team level points, with optional radiologist reading

**Required for A and B: level points, placed by the team.**
- **What:** on each of the 76 test exams, one point per vertebral body from C2 to the last body completely inside the field of view (T3 at most), and one per disc between two placed bodies, placed in 3D Slicer. Each exam also gets flags for fusion, hardware, a field of view that ends above T1, post-operative change and "not assessable". The [protocol](level_point_protocol.md) has the rules.
- **Confirmed on 2026-10-30:** annotators see the image only, not the expert mask, which is used afterwards to flag stray points. They place no disc point where no disc remains, at a fused segment or a cage.
- **Who:**
  - two trained team members, working independently: annotators `a1` and `a2`, any two (2026-11-07);
  - blinded to tool outputs and to each other, in randomized order;
  - a third member adjudicates disagreements.
- **Why points:** they survive fusion, and they match spine-generic's and the neck-positions set's manual disc points, so one metric serves all three datasets.
- **Training:** count down from C2, the dens. Practise on the 10 practice exams the split manifest picks from the development exams, and compare results before starting the test exams. Report inter-annotator agreement.
- **Time:** an estimated 3 to 5 minutes per exam per annotator, about 4 to 6 hours each for the 76 exams. Log the time actually spent.
- **Optional radiologist review:** if a radiologist can spare an hour or two, they adjudicate the annotators' disagreements and check the fused and post-operative exams. Otherwise the third team member adjudicates, and the paper says so.

**Optional for D: radiologist grading.**
- **Sample:**
  - all 76 test exams, read independently by two radiologists and adjudicated by consensus or by a third reader;
  - about 100 more expert exams from non-test patients, single-read, as D's training pool.
- **Blinding:** readers see only the images, never masks, tool outputs or each other's grades, and the order is randomized.
- **Time:** about 10 to 15 minutes per exam with the scales in Section 5.4. That is about 30 to 45 hours for the primary reader and 13 to 19 hours for the second.
- **Pilot:** read 10 exams first. Report the time per exam and the prevalence of Kang ≥ 2 and of Miyazaki or Pfirrmann ≥ 4, which decides whether D is powered.

**Before anyone opens an exam:**
- Every annotator and radiologist needs their own MIDRC account with the Data Use Agreement accepted.
- The team needs an IRB determination (Section 6). Hatem confirmed the IRB and MIDRC approvals on 2026-11-12.
- Keep points and grades out of Git, following the repository's data policy.
- Key the spreadsheet by `series_submitter_id` and by NIfTI file name, because the Kaggle copy stores some files as uncompressed `.nii`.

### 5.6 Statistical analysis plan

- **Unit and intervals:** the unit is the patient. Every metric gets a 95% confidence interval from a patient-level bootstrap with 2,000 resamples.
- **Primary comparisons, named in advance:**
  1. B's level-identification accuracy against each public tool on the 76 test exams, paired by exam.
  2. Non-inferiority of B's macro Dice to the in-domain nnU-Net M_mix (fixed as the comparator on 2026-11-06), with a margin of 0.01. From 2026-11-17 the comparator is the gold plus silver in-domain model on B's split. The confirmatory test compares B's fold 0 with that model's fold 0 (supervisor's review, 2026-11-18); its other four folds are trained too, so the five-fold ensembles can also be set side by side, descriptively. On 76 patients, if the true difference is zero, power is about 83% when the paired per-exam differences have an SD of 0.03, and over 99% at 0.02 (normal approximation, one-sided alpha 0.025; `spinebench.stats.noninferiority_power`).

  Holm's correction applies within this primary family. Everything else is exploratory.
- **Level accuracy:** per level and per exam, with Wilson intervals clustered by patient.
- **Agreement (D):**
  - quadratic-weighted kappa for Pfirrmann, Miyazaki, Kang and the RSNA-style grade;
  - Cohen's kappa with Gwet's AC1 for binary findings;
  - per-class sensitivity;
  - the RSNA weighted log-loss canal and any-severe terms, for comparison with the lumbar literature.
- **Power (D):**
  - The 76 test exams hold 456 disc levels, six per patient.
  - If severe findings are 3–5% of levels, their sensitivity rests on 14–23 levels, about ±20 points, so rare findings are reported descriptively.
  - Kappa on 76 double-read exams has a 95% interval of about ±0.09.
  - D5 is unpowered by design.

### 5.7 Compute on Kaggle

All compute runs on Kaggle (decided 2026-10-30). The [Kaggle runbook](kaggle_runbook.md) gives the steps, in one notebook with a stage per step.
- **Limits (checked 2026-10-30):**
  - about 30 GPU-hours a week per account, varying; Kaggle shows the current figure on the account's settings page;
  - sessions of up to 12 hours;
  - the GPU option is T4 x2, two 16 GB T4s; Kaggle's CLI says the P100 is retired;
  - 20 GB of saved output per notebook version;
  - at most 2 background GPU runs and 5 background CPU runs at once per account.
- **No 24 GB GPU, so no ResEnc-L.** Every nnU-Net model is ResEnc-M 3d_fullres. False Confidence's models were ResEnc-L, so our reproductions of M_gold and M_mix, the in-domain models, are ResEnc-M, and the paper says so.
- **A's tool inference:** one GPU run per tool on the 490 usable expert exams, test exams first, with one exam on each T4 at once. A run stops at 11 hours so Kaggle saves its output, and the next run continues where it stopped.
- **nnU-Net training:**
  - a CPU run writes and preprocesses each dataset once, and the GPU runs attach its output;
  - each GPU session trains up to two folds side by side, one per T4. The weekly quota counts session time, not GPUs, so this doubles the folds per GPU-hour. In the timing run on 2026-10-30, both GPUs stayed at 98–100%, so the session's 4 CPUs keep up.
  - spinebench's trainer saves a checkpoint every 10 epochs instead of nnU-Net's 50, and a session stops at 11 hours; the next session attaches its output and continues.
- **Quota:** spread runs across the team members' accounts. Each account needs access to the private copies and its own MIDRC account under the DUA.
- **Data rules:** CSpineSeg stays in private Kaggle datasets and private notebook outputs. RSNA data stay non-commercial and are not shared beyond its competition rules.
- **Sizing:** ResEnc-M, 3d_fullres only, with:
  - a single fold for ablations and for baselines 3–4;
  - five folds for the final B and for baselines 1–2.

  If five folds do not fit the quota, use nnU-Net's shorter schedule (`nnUNetTrainer_250epochs`) for every model alike, and report it.
- **Measured on Kaggle (2026-10-30), so 250 epochs:** a T4 trains ResEnc-M (patch 14 × 320 × 320, batch 2) at about 1.2 s per iteration, with both GPUs of a session at 98–100%.
  - nnU-Net's 1,000 epochs of 250 iterations would take about 85 hours per fold. Five folds for baselines 1–2 alone would then take about 850 fold-hours, or 425 session-hours with two folds per session, against about 120 a week for four accounts.
  - So every model uses the shorter schedule: about 21 hours per fold, which is two sessions. Five folds then take about 63 session-hours per model, since the fifth fold trains alone.
  - The `nnunet-train` stage defaults to it.
- **Annotation is the one step off Kaggle:** 3D Slicer needs a desktop, so annotators work on their own computers with a bundle of their exams' images (Section 5.5).

### 5.8 Sequencing from 2026-10-30

The schedule assumes the semester ends in mid-December (confirm the date) and that the project continues into Spring 2027. MICCAI 2027's deadline is expected in late February 2027 but is not yet announced.

**Decided on 2026-11-06: one paper, B, at MICCAI 2027, with A inside it.** This replaces the decision of 2026-10-30 to send A to MIDL 2027 on its own. B is the goal of the work, so A's benchmark goes into B's paper in full instead of a separate MIDL paper.
- **No MIDL deadlines:** the 13 November go/no-go, the 30 November abstract and the 4 December paper are dropped.
- **A still freezes first:** A's protocol and results are frozen on 11 December, before B's final numbers. B's comparison against the tools then cannot shape A's rules.
- **Before the test-exam points:** the IRB determination is recorded, every annotator has a MIDRC account with the Data Use Agreement accepted, and the practice round is done.
- **The cost:** A appears only when B does, so a cervical evaluation published by TotalSpineSeg's or SPINEPS's authors first would take some of A's novelty (Section 5.9).

| Dates | A (internal benchmark) | B (the paper) | D (optional) |
|---|---|---|---|
| Week 0: Oct 30 – Nov 6 | The week-0 actions in Section 6, above all the IRB determination and the annotators' MIDRC accounts; install and pin the tools on Kaggle; the practice round on the manifest's 10 practice exams | Data loaders and the label-space table; measure the time per epoch | Ask the radiologists; if they agree, write the protocol and start the IRB question |
| Nov 9 – Nov 20 | Run every tool on the 490 usable expert exams; fix the body-only rule on development exams; two annotators place points on the 76 test exams | Baselines 1–2, single fold; B's data on Kaggle | Pilot 10 exams, if the radiologists agreed |
| Nov 23 – Dec 11 | Adjudicate the points; compute the metrics; failure analysis; **freeze A on Dec 11** | Marginal-loss model; single-fold ablations; baselines 3–4 | Reading of the 76 test exams begins |
| Dec 11 – semester end | Write A's methods and results as B's benchmark sections: with B's code and single-fold results, the semester deliverable | Start the final five-fold runs on Kaggle, spread across the team's accounts | Reading continues |
| January 2027 | Done; revise only if a reviewer-style read finds a problem | External tests (spine-generic, neck positions); whole-spine internal test; optional SPIDER container dry run | Finish the double reads and adjudication; D1 |
| February 2027 | — | Submit A + B to MICCAI 2027; optional single SPIDER submission | D2–D4; a companion paper later (Radiology: AI or Medical Image Analysis) |

If the project ends in December, A's frozen benchmark and B's code and single-fold results are the hand-over; no paper goes out without B.

### 5.9 Risks and mitigations

| Risk | Mitigation |
|---|---|
| TotalSpineSeg or SPINEPS publish their own cervical evaluation | Accepted with the one-paper decision (Section 5.8): A is no longer rushed out alone. B's contribution, one model across conflicting protocols, does not depend on A being first, and A's unique assets stay CSpineSeg's expert masks and the team's level points |
| The IRB determination or the annotators' MIDRC accounts come late | The points move later, but A still freezes before B's final numbers; if the 11 December freeze slips, B's January external tests absorb the time before the February deadline (Section 5.8) |
| Reviewers object that the public tools follow other label protocols | The claim rests on level accuracy and on Dice non-inferiority to the in-domain model, not on beating the tools' Dice (Section 5.3) |
| Errors in the team's level points | Two independent annotators and a third adjudicator, with agreement reported; radiologist review if available |
| Radiologists unavailable | D stays optional; A and B do not depend on radiologists |
| Kaggle's quota or 12-hour sessions stall training | Checkpoints every 10 epochs and resume; two folds per T4 x2 session; spread runs across accounts; ResEnc-M; a shorter schedule if five folds do not fit |
| False Confidence releases its weights | Use them as the in-domain reference directly. The bar may rise, which the non-inferiority framing absorbs |
| The Duke authors never send the private split | Report the official metric on the public split, and call the descriptor's 0.916 roughly comparable |
| DTU publishes provenance-aware training or silver-mask QC | Keep C as a component of B, not the headline |
| MIDRC's provenance service changes | The Kaggle copy's `CSpineSeg_mask_provenance.csv` already records the field for every mask |
| All Kaggle copies belong to one account | Make a second team member an admin on every copy |
| MIDRC does not allow sharing derived points or grades | Contribute them back to MIDRC, the route its DUA encourages, and release code only |
| The AUB MRI-ReportGenerator project overlaps with A | Contact its authors and cite it |
| Licences of reused weights or code (Rhee et al.'s weights, Kaggle solution code) | Ask the authors, and record each licence before use |

---

## 6. Immediate action items

**Week 0 (by 6 November 2026):**
1. **Data use and ethics** (the IRB and MIDRC approvals were confirmed on 2026-11-12):
   - Every annotator, and any radiologist, creates a MIDRC account and accepts the Data Use Agreement.
   - Ask the IRB for a determination. The project is likely exempt as secondary use of de-identified data, but the board decides.
   - Ask MIDRC in writing whether derived level points and grades may be shared, or should be contributed back to MIDRC.
2. **Duke authors:** email them for the official 391/100 split and the trained weights, if that email has not gone out. No reply is recorded.
3. **Kaggle accounts:** everyone who runs a stage needs three things (runbook, Section 1): a phone-verified Kaggle account, for GPUs and internet; collaborator access to the private copies, including `hatemmadi/spinebench-code`; and their own MIDRC account under the DUA.
4. **Tools:** the Kaggle `tool` stage installs each tool at its pin and records every package version and weight-file hash ([pins](tool_training_data.md#version-pins-for-a), [runbook](kaggle_runbook.md)). The evaluation code, with the official Dice function reproduced and tested, is ready in [spinebench](spinebench.md). The pins are:
   - standalone TotalSpineSeg 20260730, the r20260730 weights, with nnU-Net 2.6.2 and kornia 0.8.2;
   - SPINEPS v2.1.3;
   - TotalSegmentator 2.18.0, tasks `vertebrae_mr` and `total_mr`;
   - MRSegmentator 2.0.0;
   - VIBESegmentator code v1.2.0, model 99.
5. **Splits and annotators:** the split manifest is written (2026-10-30; Section 5.1). The [level-point protocol](level_point_protocol.md) is at version 1, with its two open decisions confirmed on 2026-10-30: annotators see the image only, and place no disc point where no disc remains. Train the two annotators on the manifest's 10 practice exams.
6. **Kaggle:** make a second team member an admin on every copy, and have every collaborator on the RSNA copy confirm they accepted the competition rules.
7. **Outside groups:** ask Rhee et al. about their weights' licence, and contact the AUB MRI-ReportGenerator authors.
8. **D:** decide whether it runs, by asking the radiologists for the hours in Section 5.5.
9. **The paper:** B, with A's benchmark inside it, targets MICCAI 2027; A freezes on 11 December (Section 5.8). The MIDL plan for A is dropped (2026-11-06).

**Done:**
- CSpineSeg was downloaded with provenance on 2026-10-09, and the public datasets on 2026-10-16. All are on Kaggle (Section 3.4), and whole-spine was updated to snapshot 1.1.6 on 2026-10-23.
- [The literature review](literature_review.md) covers every dataset with a Kaggle copy (2026-10-23), and [the tool training-data audit](tool_training_data.md) is done (2026-10-30).
- The multi-scanner lumbar set is still not downloaded, and it stays out of B until its licence is confirmed.
- Both demos report each CSpineSeg mask as expert or model-generated from the MIDRC field (2026-10-30).

## 7. Items still to verify

- **Unconfirmed tool claims:**
  - TotalSpineSeg's preprint metrics (Dice 0.88 / 0.80) and its lack of a cervical evaluation. Its ISMRM figures are verified (Section 2)
  - VERIDAH's labeling accuracy
- **Undocumented training data** ([audit](tool_training_data.md)):
  - TotalSegmentator's `vertebrae_mr`;
  - MedSAM2;
  - SPINEPS's T1w model and its SPIDER study IDs;
  - whether MRI-CORE's Duke pre-training overlaps CSpineSeg, which only its Duke authors can check.
- **Weights and terms:** the licence of Rhee et al.'s weights, and whether RSNA's terms allow sharing weights trained on its data.
- **Descriptor's supplement:** its explanation for the 13 excluded per-level cases.
- **RSNA 2022 cervical CT:** the number of studies with segmentation masks.
- **Dataset licences:** the multi-scanner lumbar set. TotalSegmentator MRI's data are CC BY-NC-SA 2.0, and MMCSD's are CC BY 4.0 (both checked).
- **Venue dates:** MICCAI 2027's deadline, which is not yet announced; it sets the date of the one paper (Appendix A).

---

## Appendix A: venue reference

Checked 2026-10-30 ([MIDL 2027 dates](https://2027.midl.io/important-dates), [MIDL 2027 call](https://2027.midl.io/call-for-papers), [MICCAI 2027](https://conferences.miccai.org/2027/)).

| Venue | Deadline | Fit |
|---|---|---|
| ISBI 2027 | 4-page papers closed 26 Oct 2026; one-page abstracts 1 Feb 2027 | Not used: A is not published on its own (decided 2026-11-06) |
| IPMI 2027 | 7 Dec 2026 | A methods venue; too soon for B |
| MIDL 2027 | Abstract registration 30 Nov 2026; full papers 4 Dec 2026 (AoE). Porto, 14–16 July 2027 | Not used. It was A's target from 2026-10-30 until 2026-11-06, when A was folded into B |
| MICCAI 2027 | Not announced; expected late February 2027 (2026's was 26 Feb). Auckland, 27 Sep – 1 Oct 2027 | **Target for the paper:** B, with A's benchmark reported in full (Section 5.8) |
| SPIE Medical Imaging 2027 | Closed | — |

Journal options include Radiology: AI (≤3,000 words; suits D as a companion paper), Medical Image Analysis, European Radiology and Scientific Reports.

## Appendix B: citation counts and quality verdicts

Counts are from Semantic Scholar on 2026-10-01; OpenAlex was used where the two disagreed. Citations per year is the count divided by the time since publication, and is given only for work first posted in 2024 or earlier, on arXiv or in a journal. For newer work, venue and group matter more than the count.

**What the counts changed:**
- **Recommendation:** unchanged. Every core dataset and the closest prior work for A, B and D are either widely cited, or recent from a strong venue or group.
- **Two supporting test sets are only modestly cited:** the multi-scanner lumbar set and the neck-positions set (about 4 citations a year each). They stay on the list because they fill specific gaps: a body-only labelling protocol, and neck posture. The multi-scanner set is on hold until its licence is confirmed (Section 5.3).
- **Idea F (morphometry):** its closest prior work (Streckenbach et al., MDPI Healthcare, 5 citations) is weakly cited, so the space is a little more open than rated. F stays out of the recommendation because CSpineSeg is a clinical, not healthy, population.
- **CSpineSeg is still lightly cited:** 6 citations on 2026-10-01, eleven months after the descriptor appeared (2025-10-27). Citations undercount use: the [literature review](literature_review.md) found thirteen works that use the data by 2026-10-23.

**CSpineSeg and work on it**

| Work | Year · venue | Citations | Per year | Verdict |
|---|---|---:|---:|---|
| CSpineSeg descriptor (Zhou et al.) | 2025 · Sci Data | 6 | new | Keep: recent, reputable venue |
| False Confidence (arXiv 2607.07852) | 2026 · FAIMI workshop at MICCAI | 1 | new | Keep: established group; workshop level |
| Label bias in segmentation (arXiv 2605.06891) | 2026 · NeurIPS (per arXiv v2) | 2 | new | Keep as method prior art for C: same group; does not use CSpineSeg |
| Label bias and age disparities (arXiv 2511.00477) | 2025 · ISBI | 5 | new | Keep: peer reviewed |
| Single-slice-to-3D (arXiv 2602.09407) | 2026 · arXiv | 0 | new | Flag: preprint; only tangential |

**Tools and baselines**

| Work | Year · venue | Citations | Per year | Verdict |
|---|---|---:|---:|---|
| nnU-Net | 2020 · Nature Methods | 10,373 | 1,773 | Keep: field standard |
| TotalSegmentator (CT) | 2023 · Radiology: AI | 2,009 | 618 | Keep |
| nnU-Net Revisited | 2024 · MICCAI | 512 | 209 | Keep |
| SAM-Med3D | 2023 · ECCV workshop | 204 | 69 | Keep: highly cited despite workshop venue |
| TotalSegmentator MRI | 2025 · Radiology (arXiv 2024) | 157 | 85 | Keep |
| MedSAM2 | 2025 · arXiv | 157 | new | Keep: heavily cited preprint |
| VISTA3D | 2024 · CVPR | 102 | 43 | Keep |
| nnInteractive | 2025 · arXiv | 68 | new | Keep: strong group (DKFZ) |
| SPINEPS | 2024 · European Radiology | 36 | 20 | Keep |
| SpineNetV2 | 2024 · Scientific Reports | 24 | 11 | Keep |
| VIBESegmentator | 2025 · European Radiology (arXiv 2024) | 24 | 13 | Keep |
| MRSegmentator | 2025 · Radiology: AI (arXiv 2024) | 21 | 9 | Keep |
| VERIDAH (arXiv 2601.14066) | 2026 · arXiv | 1 | new | Keep with flag: preprint, strong group (TUM) |
| TotalSpineSeg | 2025 · ResearchGate preprint, ISMRM abstracts | not indexed | — | Keep with flag: credible group, 117 GitHub stars, not peer reviewed |

**Datasets**

| Work | Year · venue | Citations | Per year | Verdict |
|---|---|---:|---:|---|
| VerSe | 2020 · Medical Image Analysis | 399 | 60 | Keep |
| SPIDER | 2024 · Scientific Data (arXiv 2023) | 118 | 46 | Keep |
| CTSpine1K | 2021 · MELBA | 98 | 18 | Keep |
| spine-generic | 2021 · Scientific Data | 82 | 16 | Keep |
| SynthRAD2025 | 2025 · Medical Physics | 55 | new | Keep: well cited for its age |
| RSNA cervical fracture CT | 2023 · Radiology: AI | 35 | 12 | Keep; 883 Kaggle teams |
| Multi-scanner lumbar vertebral-body/disc set | 2022 · Scientific Data | 17 (OpenAlex; Semantic Scholar shows 0) | 4 | Flag: older with few citations; kept as the only body-only external test, on hold until its licence is confirmed |
| Neck positions (Bédard et al.) | 2023 · Scientific Reports | 12 | 4 | Flag: small and modestly cited; kept for posture robustness only |
| RSNA LumbarDISC | 2026 · Radiology: AI | 2 | new | Keep: reputable venue; 1,874 Kaggle teams |
| LSS-MRI AISSLab | 2026 · Scientific Data | not indexed | new | Keep with flag: brand new |
| whole-spine (OpenNeuro ds005616) | 2024 · dataset DOI only | no paper | — | Keep with flag: credible group, no descriptor paper |

**Prior art for the ideas**

| Work | Year · venue | Citations | Per year | Verdict |
|---|---|---:|---:|---|
| MultiTalent (closest to B) | 2023 · MICCAI | 70 | 20 | Keep: strong prior art |
| Graf et al., MRI→CT translation (E) | 2023 · European Radiology Experimental | 47 | 15 | Keep |
| Annotation-style conditioning (B) | 2022 · MELBA | 19 | 5 | Flag: older, modestly cited |
| Degenerative cervical spondylosis model (D) | 2024 · The Spine Journal | 19 | 10 | Keep |
| Hallinan et al., cervical stenosis (D) | 2024 · BMC Medical Imaging | 6 | 3 | Flag: modest venue and citations |
| Streckenbach et al., NAKO morphometry (F) | 2022 · Healthcare (MDPI) | 5 | 1 | Flag: older with few citations |
| SegAE (C) | 2026 · ISBI | 2 | new | Keep: peer reviewed, strong group |
| Monzon et al., lumbar degeneration pretraining (D) | 2026 · arXiv 2608.04810 | 0 | new | Keep with flag: preprint from ETH and Oxford VGG |

## Appendix C: primary sources checked

- CSpineSeg official code: https://github.com/JikaiZ/CSpineSeg (commit `daf7ddd`, 2026-02-14)
- False Confidence code and splits: https://github.com/linusjuni/false-confidence (commit `24c2a73`, 2026-09-27)
- MIDRC data dictionary: https://github.com/uc-cdis/midrc_dictionary
- spine-generic multi-subject: https://github.com/spine-generic/data-multi-subject (commit `718cbe8f3`, 2026-08-12)
- whole-spine: https://github.com/OpenNeuroDatasets/ds005616; neck positions: https://github.com/OpenNeuroDatasets/ds004507
- TotalSpineSeg: https://github.com/neuropoly/totalspineseg
- SPINEPS: https://github.com/Hendrik-code/spineps
- TotalSegmentator: https://github.com/wasserth/TotalSegmentator
- SPIDER: https://spider.grand-challenge.org/ and https://doi.org/10.1038/s41597-024-03090-w
- RSNA LumbarDISC: https://doi.org/10.1148/ryai.250480
- RSNA cervical fracture: https://doi.org/10.1148/ryai.230034
- VerSe: https://github.com/anjany/verse
- SynthRAD2025: https://synthrad2025.grand-challenge.org/
