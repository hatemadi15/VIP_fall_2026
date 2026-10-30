# Complementary datasets and suggested paper direction

**Step 3 of the CSpineSeg project.** Search date: 2026-09-30.
**Anchor dataset:** Duke CSpineSeg, MIDRC DOI [10.60701/H6K0-A61V](https://doi.org/10.60701/H6K0-A61V).
**Assumptions agreed with the team:** we have MIDRC access, we have GPU compute, and radiologist time is available.

## Recommendation in one paragraph

Pursue three linked directions:

- **A. Benchmark.** Test public spine-MRI segmentation tools against CSpineSeg's expert masks.
- **B. Multi-dataset model.** Build a level-aware cervical model trained across datasets that use conflicting label protocols.
- **D. Degeneration grading.** Transfer lumbar degeneration grading to cervical MRI, validated against new radiologist grades on CSpineSeg.

A and B together make the core paper. It needs only open data plus a short radiologist reading of the test set, and it supports a defensible "beats public state of the art on cervical expert labels" claim. D has the highest novelty. It reuses the same radiologist reading session and the same level-aware model from B, and it turns CSpineSeg from an anatomy-only resource into the first public cervical degeneration benchmark.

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
- The demo currently hard-codes provenance as unknown (`demo/cspineseg_demo.py:389`, `:418`). That can now be replaced with this field.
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

- The mid-cervical levels are hardest and differ significantly from C2/3 and C7/T1.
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
| [Multi-scanner lumbar vertebral-body/disc set](https://doi.org/10.1038/s41597-022-01222-8) | 34 patients, 12 scanners, 8 image types | Manual **vertebral bodies** and discs, the **same body-only protocol as CSpineSeg** | UNVERIFIED | Keep: Sci Data 2022, small | Protocol-consistent external test |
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
- **SPIDER** grades for patients 107 and 152 count discs from 0 instead of 1. Their grades must be shifted by one level to line up with the masks, or every grade lands on the wrong disc. The demo does this and flags it. All four Zenodo versions carry the same grades (checked 2026-10-30): the newest record, 10159290, only renames the last column from `Pfirrman` to `Pfirrman grade`, so the shift is still needed, and the demo accepts either header.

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
- **Storage.** The copies take about 103 GB of the 200 GB a Kaggle account can keep private.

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
- **Multi-scanner lumbar set** (Tier 1; B's protocol-consistent test). Its license is still unverified (Section 7).
- **LSS-MRI AISSLab** (Tier 2; optional for D).
- **Tier 3 CT sets** (optional): VerSe, SynthRAD2025 and CTSpine1K. RSNA 2022 cervical fracture is about 343 GB, more than the 200 GB limit; a notebook can attach the competition's own data instead, once its rules are accepted.

---

## 4. Candidate ideas scored

| Idea | Novelty | Feasibility | Closest prior work | Decision |
|---|---|---|---|---|
| **A.** Benchmark public spine tools on CSpineSeg expert masks | Medium–High | Very high | None on cervical expert labels. TotalSpineSeg reportedly left cervical segmentation unevaluated; SPINEPS found cervical weakest (NAKO internal test only) | **Recommended** |
| **B.** Level-aware model trained across datasets with conflicting label protocols | Medium | High | MultiTalent (MICCAI 2023, DKFZ; CT organs); annotation-style conditioning (MELBA 2022); TotalSpineSeg harmonizes by registration and correction, not conditioning. Nothing spine-specific for body-only vs whole-vertebra | **Recommended** |
| C. Provenance-aware training + anatomical QC of silver masks | Low–Medium | High | DTU group: False Confidence (2607.07852) on CSpineSeg, and a label-error method on other data (2605.06891, NeurIPS 2026); SegAE (JHU, 2026) | Optional add-on to B, not the headline |
| **D.** Lumbar → cervical degeneration grading | **High** | Medium (needs radiologist grades) | Lumbar only: Monzon, Zisserman, Jamaludin et al., arXiv 2608.04810 (2026). Private-data cervical models: Hallinan (BMC Med Imaging 2024), Spine J 2024, and Rhee et al. (Skeletal Radiology 2025), whose Kang-grade weights are public. No lumbar → cervical transfer study and no public cervical grading benchmark found (MMCSD has cervical spondylosis MRI with neck-pain scores but no grades; Section 3.3) | **Recommended** |
| E. Unsupervised CT → MRI transfer of level labels | Low–Medium | Medium | MRI level labeling already solved (TotalSpineSeg, SPINEPS, TotalSegmentator); Graf et al. 2023 (MRI → CT translation) | Not now; revisit to link with fracture work |
| F. Cervical morphometry by age/sex | Low–Medium | High | Streckenbach et al. 2022 (10,215 NAKO spine MRIs); CSpineSeg is a clinical, not healthy, cohort | Not now; possible side analysis |
| G. Metric inflation from silver reference masks | Low | — | Done by False Confidence | Drop |

---

## 5. Recommended direction: A + B + D

### 5.1 How the three connect

```mermaid
flowchart LR
    A["A. Benchmark<br/>public tools on CSpineSeg gold"] --> B["B. Multi-dataset model<br/>level-aware C2–T1 bodies + discs"]
    B -->|"per-level disc/canal crops"| D["D. Degeneration grading<br/>lumbar → cervical transfer"]
    R["One radiologist reading session<br/>levels + grades per disc"] --> A
    R --> B
    R --> D
```

This mirrors the pipeline pattern of the earlier AUBMC CT paper: localize anatomy, assign levels, then make per-level clinical predictions, with radiologist review. It is applied to cervical MRI, where no public per-level benchmark exists.

### 5.2 Direction A: benchmark public tools on CSpineSeg expert masks

**Question.** How well do public spine-MRI tools segment and label the cervical spine when scored against expert masks, and where do they fail?

**Data.**
- All **491 expert exams**, identified via MIDRC `annotation_method`. No training is involved, so the full gold set can be used.
- whole-spine: manually corrected level labels, only for tools not trained on it (not TotalSpineSeg or SCT's canal model).
- spine-generic: the manual T2w and T1w disc points only, for level accuracy, and only for tools not trained on spine-generic (not TotalSpineSeg or SCT's models).

**Tools.**
- TotalSpineSeg, run in both steps (`sct_deepseg spine -label-vert 1` in SCT 7.3, or the standalone CLI)
- SPINEPS + VERIDAH
- TotalSegmentator (`total_mr`; `vertebrae_mr` on CSpineSeg only, because its training data are undocumented)
- VIBESegmentator (vertebral-body and disc classes; sagittal model ID 99)
- In-domain reference: nnU-Net ResEnc-L trained on the False Confidence gold split
- Never a CSpineSeg-trained model, such as the public course-project checkpoint, except as an in-domain reference on held-out exams
- Pin every version and record weight hashes ([version pins](tool_training_data.md#version-pins-for-a))

**Label mapping.**
- Map each tool's output to {vertebral body, disc} over C2–T1.
- SPINEPS: use its vertebral-body subregion.
- Whole-vertebra tools: report both raw whole-vertebra overlap and a body-only version (derived via SPINEPS subregions, or clipping at the posterior body wall).
- Drop C1 and anything below T1.

**Metrics.**
- Official slice-averaged Dice, using the repo function
- 3D Dice, HD95, normalized surface Dice
- Level-identification accuracy: per vertebra, and per exam with all levels correct
- Failures by subgroup: fused segments, hardware, severe degeneration, field of view cut off above T1, scanner/field strength, age and sex

**Level ground truth on CSpineSeg.** Radiologists assign C2–T1 levels on the 76-exam gold test split and on all fused or flagged cases, during the shared reading session (Section 5.5).

**Output.** The first cervical expert-label benchmark of these tools, released as a reproducible evaluation script. It also sets the baselines B must beat.

### 5.3 Direction B: one level-aware model across conflicting label protocols

**Question.** Can one model learn from CSpineSeg (body-only, no levels), SPIDER (whole vertebra, relative levels), whole-spine (manual anatomical levels) and spine-generic (silver anatomical levels) without inheriting their conflicts? It should output C2–T1 level-identified vertebral bodies and discs.

**Method sketch.**
- **Backbone:** nnU-Net ResEnc-L, so gains come from label handling, not architecture.
- **Protocol conditioning:** tell the model which dataset's protocol applies, either through dataset-specific output heads (MultiTalent-style) or a conditioning input. At inference, the CSpineSeg protocol is requested.
- **Partial labels:** use a marginal loss so that CSpineSeg, which has no level IDs, supervises only the union of level classes. Level identity is learned from the datasets that have it.
- **Label quality:** carry provenance weights through training (CSpineSeg silver and spine-generic silver lower than manual), plus anatomical plausibility checks: vertebra count and order, each disc between two bodies. This is idea C as a component.

**Baselines.**
1. nnU-Net trained on CSpineSeg gold only.
2. The same, trained on gold + silver.
3. A two-stage pipeline: CSpineSeg nnU-Net with levels borrowed from TotalSpineSeg.
4. Naive pooling of all datasets after heuristic label mapping.
5. The zero-shot tools from A.

**Evaluation.**

| Test set | What it measures |
|---|---|
| CSpineSeg gold test (76 exams, False Confidence split) | Official and 3D Dice, HD95, level accuracy (radiologist levels) |
| whole-spine | Held out by subject; manual levels |
| spine-generic (43 sites) | Disc-point level accuracy; multi-vendor robustness |
| Multi-scanner lumbar set | Protocol-consistent generalization across body region |
| SPIDER | Official test / leaderboard, to show no loss on lumbar |
| Fused and degenerative subset | Where public tools and the official connected-component method fail |

**Claim to aim for.** Better than every public tool on cervical expert labels. Equal to in-domain nnU-Net on CSpineSeg Dice, while adding level identities and staying robust across 43 sites.

### 5.4 Direction D: transfer degeneration grading from lumbar to cervical MRI

**Question.** Do per-level degeneration graders trained on large lumbar datasets transfer to cervical sagittal T2 MRI? How many cervical labels close the gap?

**Why it matters.** There is no public cervical degeneration benchmark. Existing cervical models use private data. Our radiologist grades on CSpineSeg would create one, subject to MIDRC data use agreement and IRB checks before release.

**Cervical grades per disc level (C2/3 to C7/T1) on sagittal T2**, chosen to align with the lumbar source labels:

| Finding | Scale | Lumbar source it aligns with |
|---|---|---|
| Disc degeneration | Pfirrmann 1–5 (Miyazaki's cervical scale optional as a secondary field) | SPIDER Pfirrmann |
| Central canal stenosis | Kang grade 0–3; proposed mapping 0–1 = normal/mild, 2 = moderate, 3 = severe (to validate) | RSNA LumbarDISC canal severity |
| Disc herniation / bulging | Present / absent | SPIDER herniation, bulging |
| Endplate change / Schmorl's node | Present / absent | SPIDER endplate/Schmorl (links to the AUBMC Schmorl's-node work) |
| Spondylolisthesis | Present / absent | SPIDER |
| Level QC | Correct level, fused segment, hardware, not assessable | — |

- Modic *typing* needs T1. CSpineSeg is T2-only, so record only "endplate signal change present".
- Foraminal stenosis needs axial or oblique views, so leave it out.
- Scale references from memory, to verify: Pfirrmann et al., Spine 2001; Kang et al., AJR 2011; Miyazaki et al., 2008.

**Model.** Use B's level-identified disc and canal masks to crop per-level regions. Train a per-level grader on SPIDER (sagittal T2) and on RSNA LumbarDISC (sagittal T2 series only, to match cervical input). RSNA's sagittal "T2-like" series can be conventional T2, fat-saturated T2, STIR or Dixon. Keep only the non-fat-suppressed T2 series, identified from the images because the released headers may not say, and report how many studies remain.

**Experiments.**
- **D1, zero-shot transfer:** apply the lumbar-trained grader directly to cervical levels. Run Rhee et al.'s public cervical Kang-grade model ([Hugging Face](https://huggingface.co/rhee1998/snuh_c_spine_mr_t2sag_ccs)) zero-shot beside it, as a cervical-trained baseline for canal stenosis.
- **D2, learning curve:** fine-tune with k = 0 / 10 / 25 / 50 / 100 graded cervical exams. Compare against training from scratch on cervical data and against self-supervised pretraining on all 1,255 CSpineSeg exams.
- **D3, segmentation guidance:** compare level crops and shape features from B's masks with whole-image grading.
- **D4, agreement:** compare model vs each radiologist with inter-rater weighted kappa as the ceiling. This matches the earlier paper's point about "moderate" categories being ambiguous.
- **D5, weak external check:** use spine-generic `MildCompression`, its level-named radiology notes, and the 6 whole-spine participants with cervical stenosis levels (10 levels in all). Count people, not rows: spine-generic's 64 non-healthy rows are about 53 people, some scanned at several sites. So group repeat scans by person, and report kappa with bootstrap intervals by person rather than accuracy.

**Licensing.** RSNA LumbarDISC allows non-commercial research only and forbids redistribution. Publish code and models; do not redistribute its images or crops.

### 5.5 Shared radiologist reading session (serves A, B and D)

One pass per exam, per level (C2/3–C7/T1):
- level label
- the grades in Section 5.4
- QC flags

**Sample.**
- All 76 gold-test exams, for A/B level ground truth and the D test set.
- About 100 more exams sampled at random from the remaining gold exams, stratified by scanner and age, as D's training and cross-validation pool.
- A second radiologist independently reads about 50 exams to measure agreement.

**Workload (estimate).** About 5 minutes per exam gives roughly 15 hours for the primary reader and about 4 hours for the second reader. Pilot 10 exams first to fix the protocol and timing.

**Tooling.** 3D Slicer or ITK-SNAP, plus a per-level spreadsheet keyed by `series_submitter_id`. Keep grades out of Git, following the repository's data policy.

### 5.6 Suggested sequencing (about 11 weeks)

| Weeks | A | B | D | Radiologists |
|---|---|---|---|---|
| 1 | Download CSpineSeg + provenance; public datasets; email the Duke authors for split and weights | — | Finalize the grading protocol | Pilot 10 exams |
| 2–3 | Run the tools on 491 gold exams; label mapping; metrics | Data loaders, label maps, baselines 1–2 | Prepare the lumbar grader on SPIDER + RSNA | Read the 76 test exams (levels first) |
| 4–7 | Failure analysis; freeze the benchmark | Protocol-conditioned training and ablations | D1 zero-shot | Read the about 100 extra exams + 50 double reads |
| 8–9 | — | External tests (spine-generic, whole-spine, lumbar) | D2–D4 | Adjudicate disagreements |
| 10–11 | Writing | Writing | D5 and writing | — |

A + B is the core paper. D can be folded into the same paper, or it can become the companion paper if the grading timeline slips.

### 5.7 Risks and mitigations

| Risk | Mitigation |
|---|---|
| TotalSpineSeg or SPINEPS publish their own cervical evaluation | Speed on A. Our unique assets are CSpineSeg's expert masks and new radiologist level and grade labels |
| DTU group publishes provenance-aware training | Keep C as a component of B, not the headline |
| MIDRC provenance API changes or fails | Fall back to False Confidence's split files (408 gold exams) and ask the Duke authors |
| Body-only vs whole-vertebra mapping is imperfect | Report both raw and mapped metrics; validate the mapping visually on 20 exams |
| Cervical grading reliability is low | Report inter-rater kappa as the ceiling; collapse grades (e.g., Pfirrmann ≤3 vs ≥4) as a secondary endpoint |
| Data use limits on releasing derived labels | Check MIDRC DUA and IRB before promising a public release; offer labels back to MIDRC |

---

## 6. Immediate action items

1. Download CSpineSeg and pull `annotation_method` via the MIDRC API. Record provenance in every dataframe. **Download and provenance done 2026-10-09** (Kaggle copy, Section 3.4).
2. Email the CSpineSeg authors for the official 391/100 split and the trained weights.
3. Download spine-generic (git-annex, about 26 GB), whole-spine (ds005616), SPIDER (Zenodo), the multi-scanner lumbar set, and RSNA LumbarDISC (accept Kaggle terms). **Done by 2026-10-16 for all but the multi-scanner lumbar set**, which waits on its license (Section 7). The copies are on Kaggle (Section 3.4); whole-spine was updated to snapshot 1.1.6 on 2026-10-23.
4. Install TotalSpineSeg, SPINEPS and TotalSegmentator. Reproduce the official Dice function in our evaluation code.
5. Draft the radiologist protocol (Section 5.5) and run the 10-exam pilot.
6. Follow-up repo edits:
   - Update `docs/literature_review.md` with the missed tools and preprints. **Done 2026-10-23**: it now reviews every dataset with a Kaggle copy.
   - Replace "provenance unknown" in the demo with the MIDRC field.

## 7. Items still to verify

- **Unconfirmed tool claims:**
  - TotalSpineSeg's preprint metrics (Dice 0.88 / 0.80) and its lack of a cervical evaluation. Its ISMRM figures are verified (Section 2)
  - VERIDAH's labeling accuracy
- **Undocumented training data** ([audit](tool_training_data.md)):
  - TotalSegmentator's `vertebrae_mr`;
  - MedSAM2;
  - SPINEPS's T1w model and its SPIDER study IDs;
  - whether MRI-CORE's Duke pre-training overlaps CSpineSeg, which only its Duke authors can check.
- **Descriptor's supplement:** its explanation for the 13 excluded per-level cases.
- **RSNA 2022 cervical CT:** the number of studies with segmentation masks.
- **Dataset licenses:** the multi-scanner lumbar set and HaN-Seg. TotalSegmentator MRI's data are CC BY-NC-SA 2.0, and MMCSD's are CC BY 4.0 (both checked).
- **Grading-scale citations:** Pfirrmann, Kang, Miyazaki.

---

## Appendix A: venue reference (for later)

| Venue | Deadline | Status |
|---|---|---|
| ISBI 2027 | 26 Oct 2026, 4 pages | Verified |
| MIDL 2027 full paper | Early–mid Dec 2026 | Estimate from the 2026 cycle |
| IPMI 2027 | 7 Dec 2026 | Verified |
| MICCAI 2027 | Late Feb – early Mar 2027 | Estimate |
| SPIE Medical Imaging 2027 | Closed | — |

Journal options include Radiology: AI (≤3,000 words), Medical Image Analysis, European Radiology and Scientific Reports.

## Appendix B: citation counts and quality verdicts

Counts are from Semantic Scholar on 2026-10-01; OpenAlex was used where the two disagreed. Citations per year is the count divided by the time since publication, and is given only for work from 2024 or earlier. For newer work, venue and group matter more than the count.

**What the counts changed:**
- **Recommendation:** unchanged. Every core dataset and the closest prior work for A, B and D are either widely cited, or recent from a strong venue or group.
- **Two supporting test sets are only modestly cited:** the multi-scanner lumbar set and the neck-positions set (about 4 citations a year each). They stay because they fill specific gaps: a body-only labelling protocol, and neck posture.
- **Idea F (morphometry):** its closest prior work (Streckenbach et al., MDPI Healthcare, 5 citations) is weakly cited, so the space is a little more open than rated. F stays out of the recommendation because CSpineSeg is a clinical, not healthy, population.
- **CSpineSeg is still lightly used:** 6 citations about a year after release.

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
| TotalSegmentator MRI | 2024 · Radiology | 157 | 85 | Keep |
| MedSAM2 | 2025 · arXiv | 157 | new | Keep: heavily cited preprint |
| VISTA3D | 2024 · CVPR | 102 | 43 | Keep |
| nnInteractive | 2025 · arXiv | 68 | new | Keep: strong group (DKFZ) |
| SPINEPS | 2024 · European Radiology | 36 | 20 | Keep |
| SpineNetV2 | 2024 · Scientific Reports | 24 | 11 | Keep |
| VIBESegmentator | 2024 · European Radiology | 24 | 13 | Keep |
| MRSegmentator | 2024 · Radiology: AI | 21 | 9 | Keep |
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
| Multi-scanner lumbar vertebral-body/disc set | 2022 · Scientific Data | 17 (OpenAlex; Semantic Scholar shows 0) | 4 | Flag: older with few citations; kept as the only body-only external test |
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
