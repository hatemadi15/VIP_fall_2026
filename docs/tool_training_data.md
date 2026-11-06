# Which tools trained on which datasets

**Checked:** 2026-10-30, for the public weights available that day.
**Rule it serves:** never score a tool on data it was trained, fine-tuned or pretrained on, or against reference labels that it or its development pipeline produced ([paper-direction document](complementary_datasets_and_paper_direction.md), Section 3.2).
**Covers:** the spine tools, general MRI segmenters and promptable or foundation models that directions A, B and D might run, against the seven datasets the team uses: CSpineSeg, spine-generic, whole-spine (ds005616), SPIDER, neck positions (ds004507), RSNA LumbarDISC and MMCSD.
**How it was checked:** three audits read primary sources: repository files at pinned commits, release pages and asset lists, model cards, papers and supplements. No weights or images were downloaded; weight files were checked by header requests only. The SPIDER counts for TotalSpineSeg and SCT `canal` were re-counted from their training lists against SPIDER's `overview.csv`, and the new CSpineSeg checkpoint, the Rhee et al. weights, MMCSD's licence and the CVPR 2025 challenge data were re-checked by hand.

This updates the 2026-10-23 matrix in Section 7 of the [literature review](literature_review.md).

**Legend:**
- **T** trained, fine-tuned or pretrained on it.
- **L** labels: the tool or its development pipeline made or seeded that dataset's reference labels.
- **E** evaluated only.
- **N** not used: absent from a complete training list, or excluded by date because the weights predate the dataset.
- **U** unknown: no complete training list exists.
- **VERIFIED** and **UNVERIFIED** are used as in the paper-direction document. Every cell below is VERIFIED unless it is a U or says otherwise.

## Main findings

1. **No general-purpose tool trained on CSpineSeg.** Only CSpineSeg's own models did:
   - the descriptor's nnU-Net (on request);
   - False Confidence's models (not released);
   - a university course project with a **public** checkpoint;
   - anything trained on MedSegMNIST's `spine3d` cubes.

   So A can score every other tool on all 491 expert exams. MRI-CORE is the one open question (finding 5).
2. **Public SPIDER is contaminated for almost every spine tool, and so is its official validation split:**
   - TotalSpineSeg trained on 176 public studies, including 30 of the 39 official validation studies.
   - SPINEPS drew its own random 179 of the 218 and never published the IDs.
   - SCT's newest canal model trained on all 218.
   - Every model trained on the CVPR 2025 BiomedSegFM challenge data has seen all 447 public SPIDER series: BiomedParse v2, SAM-Med3D's CVPR checkpoints and SegVol-for-SegFM.

   Only SPIDER's 39 hidden-test studies, scored through grand-challenge, are clean for these tools.
3. **The SCT version changes the answer:**
   - SCT 7.3 ships canal model r20241126, which never saw SPIDER, so public SPIDER canal masks are a clean test for it.
   - SCT master ships r20260406, trained on all of public SPIDER.
   - The cord model and the TotalSpineSeg weights also differ between the two.
   - SCT 7.2 was withdrawn. In 7.3, `sct_deepseg spine` labels every vertebra 50 unless `-label-vert 1` is given.
4. **Several tools are clean everywhere:**
   - TotalSegmentator `total_mr`, MRSegmentator and VIBESegmentator;
   - NV-Segment-CTMR, SAT and BiomedParse v1;
   - SAM-Med3D-turbo, MedicoSAM and SegVol;
   - SpineNetV2's public weights.

   VIBESegmentator matters more than the plan assumed: it outputs vertebral bodies and discs as separate classes, which is CSpineSeg's protocol, and has a sagittal model (ID 99).
5. **Some training data are still unknown:**
   - TotalSegmentator's per-level `vertebrae_mr`;
   - MedSAM2, whose training list sits in an unpublished supplementary table;
   - SPINEPS's T1w and instance models;
   - whether MRI-CORE's Duke pre-training images include CSpineSeg exams. It excluded neck MRI, so overlap is unlikely but unconfirmed.
6. **For D, a cervical canal-stenosis grader now has public weights:** Rhee et al.'s Kang-grade ensemble on Hugging Face. It is a zero-shot cervical baseline once the radiologists' grades exist. It does not change the claim that no public cervical grading benchmark exists.
7. **Name collision:** NeuroPoly's "TotalSegMRI" (`totalsegmentator-mri` r20240220) is TotalSpineSeg's first release and trained on SPIDER, spine-generic and whole-spine. It is not Wasserthal's TotalSegmentator MRI.

## The matrix

| Tool and weights checked | CSpineSeg | spine-generic | whole-spine | SPIDER | Neck positions | RSNA | MMCSD | Where A may score it | Weights licence |
|---|---|---|---|---|---|---|---|---|---|
| TotalSpineSeg r20251124 (SCT 7.3 `spine`) and r20260730 (pip, SCT master; same data) | N | T+L | T+L | T (176 public studies, 30 of them official validation) | N | N | N | CSpineSeg, neck positions, SPIDER hidden test | LGPL-3.0 repository; no separate weights licence |
| SPINEPS `t2w` v1.0.9 + `instance` v1.2.0 (code v1.3.0 to v2.1.3) | N | L (these weights seeded the T2w masks) | N | T (random 179 of 218; treat all 218 as seen) | N | N | N | CSpineSeg, neck positions, whole-spine, spine-generic's manual T2w and T1w disc points, SPIDER hidden test | Apache-2.0 repository |
| SPINEPS `t1w` v1.0.9 | N | U | U | U (probably T) | U | U | N | CSpineSeg is T2 only; SPIDER hidden test | Apache-2.0 repository |
| VERIDAH `t2w_labeling` v1.4.0 (NAKO only) | N | N | N | N (it labels SPINEPS output) | N | N | N | As SPINEPS, when run in its pipeline | Apache-2.0 repository |
| SCT `spinalcord` v3.0 (SCT 7.3) and v4.0 (master; same data) | N | T+L | E+L (v3.0 made its T2w cord masks) | N (v4.0's cropping step: T) | N | N | N | Neck-positions cord masks; spine-generic's 49 frozen test subjects, against masks no contrast-agnostic model made | MIT repository |
| SCT `canal` r20241126 (SCT 7.3) | N | T+L | T | N | N | N | N | **Public SPIDER canal masks**; SPIDER hidden test | MIT repository |
| SCT `canal` r20260406 (SCT master) | N | T+L | T | T (all 218) | N | N | N | SPIDER hidden test only | MIT repository |
| SCT `rootlets` r20250318 | N | T+L | N | N | T+L | N | N | Nowhere with references | MIT repository |
| SpineNetV2 (2022 weights) | N | E (official tutorial) | N | N | N | E (third parties) | N | All seven for detection and labeling; lumbar grades for D | Non-commercial; covers outputs; forbids probing its training data |
| TotalSegmentator `total_mr` (v2.5.0 weights, code 2.18.0) | N | N | N | N | N | N | N | All seven | Apache-2.0 (training data CC BY-NC-SA 2.0) |
| TotalSegmentator `vertebrae_mr` (Dataset756, 1,076 subjects) | N (date) | U | U | U | U | U | N (date) | CSpineSeg; elsewhere only with a "training data undocumented" flag | Apache-2.0 |
| MRSegmentator (weights v1.2, package 2.0.0) | N | N | N | N | N | N | N | All seven | Apache-2.0 |
| VIBESegmentator (IDs 100 and 99, release v1.0.0) | N | N | N | N (pre-labels came from SPINEPS) | N | N | N | All seven; note the SPINEPS link on SPIDER | Apache-2.0 |
| NV-Segment-CTMR | N | N | N | N | N | N | N | All seven; its MR spine classes come from TotalSegmentator MR, so its errors correlate with `total_mr` | NVIDIA non-commercial |
| SAT (Pro, Nano and `cvpr25_v0`) | N | N | N | N | N | N | N | All seven; cervical MR prompts are outside its MR training | None found |
| BiomedParse v1 | N | N | N | N | N | N | N | All seven | CC BY-NC-SA 4.0 tag on the weights |
| BiomedParse v2 (2025-10-10) | N | N | N | **T** (CVPR 2025 challenge data) | N | N | N | Not public SPIDER | CC BY-NC-SA 4.0, gated |
| nnInteractive v1.0 (checkpoint 2025-03-10) | N | N | N | T (447 series) | N | N | N | Not public SPIDER | CC BY-NC-SA 4.0 |
| MedSAM2 (2025-04-01) | N (date) | U | U | U (plausibly T) | U | N | N | CSpineSeg; never public SPIDER | Research and education use only |
| SAM-Med3D-turbo | N | N | N | N | N | N | N | All seven | Apache-2.0 repository |
| SAM-Med3D `turbo_cvpr_coreset` and `turbo_cvpr_alldata` | N | N | N | T | N | N | N | Not public SPIDER | Apache-2.0 repository; data CC BY-NC-SA 4.0 |
| MedicoSAM | N | N | N | E | N | N | N | All seven | MIT repository |
| SegVol (official, CT only) | N | N | N | N | N | N | N | All seven | MIT |
| SegVol-for-SegFM | N | N | N | T | N | N | N | Not public SPIDER | Unstated |
| SLIP; CoM3eT; Gu et al.'s SAM fine-tunes (from the review) | — | — | — | T | — | — | — | Not public SPIDER | See the review |
| MRI-CORE (Duke-110K pre-training) | **U** (exam overlap unlikely) | N | N | E | N | N | N | All but CSpineSeg; CSpineSeg only once the authors rule out overlap. It needs fine-tuning anyway | README claims Apache-2.0; no LICENSE file |
| SegmentAnyBone (Duke, 2018 data) | N | N | N | E | N | N | N | All seven | CC BY-NC 4.0 |
| CSpineSeg's descriptor nnU-Net; False Confidence M_mix and M_gold | T | N | N | N | N | N | N | Only held-out expert exams, as in-domain references | On request; not released |
| B, the team's model (plan, Section 5.3) | T (development and silver exams; never a test patient's) | T, by site group: 5 folds over 36 groups of the 43 sites, joined where one person was scanned at several | T, by subject: 5 folds | T (public T2) | N | N | N | CSpineSeg test exams (ensemble and each fold model); spine-generic and whole-spine only out of fold, each subject by the fold model that never saw its site group or itself; neck positions; SPIDER hidden test | The team's |
| AAI-521 course 3D U-Net v1.7.2 (public since 2025-11-24) | T (gold and silver mixed) | N | N | N | N | N | N | Never CSpineSeg | MIT |
| Any model trained on MedSegMNIST `spine3d` (Zenodo or Hugging Face copy) | T | N | N | N | N | N | N | Never CSpineSeg | Data CC-BY-SA-4.0 |
| RSNA solutions pretrained on the Lumbar Coordinate Dataset (from the review) | — | — | — | T (keypoints on 209 T2 scans) | — | T | — | Not public SPIDER | See each solution |
| Rhee et al. cervical Kang-grade ensemble (Hugging Face) | N | N | N | N | N | N | N | D: zero-shot cervical baseline | Not stated on the card |

"—" in the two rows carried over from the literature review means those audits did not cover the dataset.

## Notes by tool family

**TotalSpineSeg.**
- **Releases:** the newest is r20260730. A maintainer wrote that it used the "Same training data but with elastic transformation in the data augmentations" ([issue #139](https://github.com/neuropoly/totalspineseg/issues/139)). No release ever added CSpineSeg.
- **Training list:** [`training_data.json`](https://github.com/neuropoly/totalspineseg/blob/4502d41bcb4a12e44f4be666411461ca81b02d89/totalspineseg/resources/data/training_data.json) holds three datasets:
  - all 267 spine-generic participants;
  - 55 of the 59 imaged whole-spine subjects;
  - 176 public SPIDER studies in TRAINING, 146 official training and 30 official validation, plus 24 in TESTING, 22 of which are also in TRAINING (re-counted).
- **Older weights:** they used a random 10% test split, so every public SPIDER study was a training candidate.
- **To run it:** use `sct_deepseg spine -label-vert 1` or the standalone CLI. Once the weights are installed, read the `dataset.txt` and `splits_final.json` inside each weight zip to confirm the exact case list.

**SPINEPS and VERIDAH.**
- **Split:** the paper says "A random test split of 18% (39/218) subjects from SPIDER was used" ([Möller et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC11836161/)). That is not SPIDER's official split, and the IDs are unpublished.
- **Current weights:** every code release from v1.3.0 to v2.1.3 downloads the same MRI weights, so the v1.3.0 run that seeded spine-generic's T2w masks used today's model.
- **VERIDAH** trained on NAKO T2w and in-house CT only ([arXiv 2601.14066](https://arxiv.org/abs/2601.14066)).

**Spinal Cord Toolbox.**

| Task | SCT 7.3 (stable) | SCT master |
|---|---|---|
| `spine` | TotalSpineSeg r20251124 | TotalSpineSeg r20260730 |
| `spinalcord` | v3.0 | v4.0, plus an `sc-crop` detector whose training list includes SPIDER, whole-spine and spine-generic |
| `canal` | r20241126: 86 cases, including 29 spine-generic and 7 whole-spine ([issue #20](https://github.com/ivadomed/model-canal-seg/issues/20)) | r20260406: all 218 public SPIDER studies, all 267 spine-generic participants and all 59 imaged whole-spine subjects (re-counted; [`canal.json`](https://github.com/ivadomed/model-canal-seg/blob/30a601f5e025ab0be8286258fa21d54c2e45fd40/ressources/canal.json)) |
| `rootlets` | r20250318: 7 neck-positions subjects (neutral and extension), 24 spine-generic subjects and a private 7T set | Same |

Whole-spine's T2w cord masks were made by SCT 7.3's own v3.0 model, so that circularity is exact. Pin SCT 7.3 in A's protocol.

**SpineNetV2.**
- **Training data:** private Oxford Whole Spine and Genodisc data ([arXiv 2205.01683](https://arxiv.org/abs/2205.01683)).
- **Licence:** it covers the outputs and forbids attempts to recover information about the training data, so no membership-inference probes on it.

**TotalSegmentator MRI.**
- **`total_mr`:** trained on 1,088 subjects, from Basel clinical MRI, Imaging Data Commons collections and TotalSegmentator CT. No spine model was used for pre-labels.
- **`vertebrae_mr`:** gives per-level vertebrae C1–L5 without discs. Its training data are undocumented, and [issue #588](https://github.com/wasserth/TotalSegmentator/issues/588) is unanswered.
- **Outputs:** `total_mr` gives one vertebra class and one disc class, probably whole vertebrae, so reduce to bodies before comparing with CSpineSeg.

**MRSegmentator.** Trained on UK Biobank, in-house MRI and TotalSegmentator CT. The distributed v1.2 weights added NAKO, the paper's external test set. Its single "spine" class looks like bodies only, with no discs (inferred from its figure).

**VIBESegmentator.** Trained on NAKO, UK Biobank and in-house MR and CT, including NAKO sagittal T2w spine images. Its vertebra pre-labels came from SPINEPS, which trained on SPIDER. It outputs `vertebra_body` (69), `IVD` (68), `vertebra_posterior_elements` (70), `spinal_channel` (71) and `spinal_cord` (52), without levels ([repository](https://github.com/robert-graf/VIBESegmentator)).

**The CVPR 2025 BiomedSegFM rule.** The challenge data contain SPIDER as `MR_Spider_Vertebrae`, `MR_Spider_IVD` and `MR_Spider_Spine`, in both the full set and the 10% coreset ([dataset](https://huggingface.co/datasets/junma/CVPR-BiomedSegFM)). Treat any model trained or fine-tuned on it as having seen all of public SPIDER.

**MedSAM2.** Its training list is in a "Supplementary Table 1" that has not been published, and a request for it is unanswered. Only CSpineSeg is excluded, by date.

**MRI-CORE.**
- **Duke-110K:** Duke University Medical Center MRI from 2016–2020, 107 protocols, 116,806 volumes. It excluded "brain, face, and neck MRIs" and has no cervical, thoracic or neck bin ([arXiv 2506.12186](https://arxiv.org/abs/2506.12186)).
- **Overlap with CSpineSeg:** CSpineSeg is Duke cervical MRI from December 2019 to November 2020, and two MRI-CORE authors also wrote CSpineSeg. Exam-level overlap is unlikely but undocumented, and only those authors can check accession numbers.
- **Duke sibling models:** SegmentAnyBone has no cervical data, and SegmentAnyMuscle excluded cervical spine MRI. Both are clean for CSpineSeg.

**CSpineSeg-trained models.** These are on top of the descriptor's and False Confidence's models.
- [vdorn5/aai-521-final-project](https://github.com/vdorn5/aai-521-final-project) (MIT): a University of San Diego course project. It trains a 3-class 3D U-Net on CSpineSeg without separating expert and model-generated masks. Its 22 MB checkpoint `weights/unet3d_weights_v1.7.2.pth` has been public since 2025-11-24.
- [SiavashShirzad/CSBA-MRI](https://github.com/SiavashShirzad/CSBA-MRI) (code from 2026-10-26): a cervical spine aging model trained on healthy controls from CSpineSeg, spine-generic and whole-spine. Its weights will be released with its paper. It is not a segmenter.
- [dmirei/repair-robust-spine-certification](https://github.com/dmirei/repair-robust-spine-certification) uses the 481 expert patients only for validation.
- A second copy of MedSegMNIST's CSpineSeg-derived data is on [Hugging Face](https://huggingface.co/datasets/toufiqmusah/test-medsegmnist), with no card or licence.

**Rhee et al. (D).** [`rhee1998/snuh_c_spine_mr_t2sag_ccs`](https://huggingface.co/rhee1998/snuh_c_spine_mr_t2sag_ccs) has published weights since 2025-03-10. It is a ResNet50, VGG16, MobileNetV3 and EfficientNetV2 ensemble that grades cervical canal stenosis (Kang) on mid-sagittal T2. It was trained on 7,645 patients from one Korean institution ([Skeletal Radiology 2025](https://doi.org/10.1007/s00256-025-04917-2)).

## Version pins for A

- **SCT 7.3:** `spine`, `spinalcord` v3.0, `canal` r20241126, `rootlets` r20250318.
  - SCT 7.3 installs the TotalSpineSeg package `20260429`, which has no git tag. It downloads the r20251124 weights and writes the same label values, but it already has the landmark rules shipped in r20260730, so its level assignments can differ from running tag r20251124 itself. Record it as "TotalSpineSeg 20260429 with r20251124 weights".
  - Alternatively, run standalone TotalSpineSeg r20260730, which has the same training data. spinebench's Kaggle `tool` stage does this, with `pip install totalspineseg==20260730 nnunetv2==2.6.2 kornia==0.8.2`. kornia is pinned because TotalSpineSeg's dependency auglab imports `kornia.core.Tensor`, which kornia removed in 0.8.3.
- **SPINEPS:** code v2.1.3, with `t2w` v1.0.9, `instance` v1.2.0 and VERIDAH v1.4.0. It accepts any TPTBox 1.x (1.1.0 on 2026-10-30), whose label tables are identical to 1.0.0's; record the installed version.
- **TotalSegmentator:** 2.18.0 with the v2.5.0 MR weights.
- **MRSegmentator:** package 2.0.0 with weights v1.2. The package has no git tag; its code matches commit `8fd7237`.
- **VIBESegmentator:** IDs 100 and 99, whose weights download from the GitHub release named v1.0.0. The code is at `robert-graf/VIBESegmentator`; tag v1.0.0 predates these models, so run code v1.1.0 or later (v1.2.0 was read for the labels).
- **nnInteractive:** v1.0. A new model was announced in May 2026, so re-check before running.
- **Record:** every weight file's hash after download. The Kaggle `tool` stage writes the hashes, and every installed package's version, to `provenance/` beside each tool's outputs.

## Still unknown, and how to close it

- **`vertebrae_mr`:** wait for [issue #588](https://github.com/wasserth/TotalSegmentator/issues/588), or flag every score outside CSpineSeg.
- **MedSAM2:** treat it as unknown everywhere except CSpineSeg until its supplementary table is published.
- **SPINEPS:** its SPIDER study IDs and its T1w and instance training data. Treat all public SPIDER as seen, or ask the authors.
- **MRI-CORE:** ask its Duke authors whether any cervical protocol was among the 107, and to check accession numbers against CSpineSeg.
- **TotalSpineSeg preprint:** a search snippet says it "lists CSpineSeg as a supplementary resource" (UNVERIFIED; ResearchGate blocks access). The README and training list show no CSpineSeg.
- **After installing the weights:** read TotalSpineSeg's and SCT canal's `dataset.txt` and `splits_final.json`, and SPINEPS's `inference_config.json`, to confirm the exact case lists.
