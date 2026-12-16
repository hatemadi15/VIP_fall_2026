# VIP Fall 2026 - Cervical Spine MRI

Research kickoff for the Duke University Cervical Spine MRI Segmentation Dataset (CSpineSeg), MIDRC DOI [10.60701/H6K0-A61V](https://doi.org/10.60701/H6K0-A61V).

## Run it locally (for a person or for Claude)

Run every step from the repository root, on Linux, macOS or Windows, with Python 3.10 to 3.14. Claude Code, or any coding assistant with a shell, can follow these steps as written. Nothing needs a Kaggle account or private data unless a step says so.

On 15 December 2026 these were checked in a Linux cloud session with Python 3.11:
- **Step 2,** the tests.
- **Step 3, the full run from Zenodo.** It took 46 minutes, nearly all of it downloading, and retried two server errors.
- **The demo app's page** (step 4).

**The results** are in [the semester report](docs/report/SpineBench_report.md) ([PDF](docs/report/SpineBench_report.pdf)), which has its figures and 25 references.

**1. Install.** It takes about 2 GB, mostly PyTorch, and 5 to 15 minutes.

```bash
git clone https://github.com/hatemadi15/VIP_fall_2026.git
cd VIP_fall_2026
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r spinebench/app/requirements.txt -r demo/requirements-dev.txt scikit-learn
```

For an NVIDIA GPU, install PyTorch for your CUDA version from pytorch.org first. Without one, everything runs on the CPU.

**2. Run the tests.** They take about a minute.

```bash
python -m pytest -q
```

Expect 247 passed and 18 skipped. The skipped tests need private data or a long nnU-Net run.

**3. Run the disc degeneration grading on public data.** It downloads 3.8 GB from Zenodo; give it 10 to 30 minutes in all.

```bash
python -m spinebench.disc_grading data/spider --download --out results_disc_grading
```

- **What it downloads:** SPIDER's public release (doi:10.5281/zenodo.10159290, CC BY 4.0), into `data/spider`.
- **What it does:** it measures every graded disc on the sagittal T2 scans (signal relative to the spinal canal fluid, height and volume). Then it cross-validates a logistic regression by patient.
- **What it prints:** accuracy, weighted kappa and the confusion matrix. `results_disc_grading/summary.json` holds the same.
- **What to expect:** 1,454 discs from 210 patients. On 15 December this local run gave accuracy 0.486 and quadratic weighted kappa 0.687, and the report's Kaggle run gave 0.482 and 0.686. The measurements are identical. scikit-learn's GroupKFold puts patients into folds differently from one version to the next, so the scores can move by a few thousandths.
- **To try it on a few scans first:** run `python demo/research_datasets_demo.py fetch spider --id 1_t2 --dest data/spider` for several IDs (1_t2, 2_t2, ...). Then run the command without `--download`, adding `--folds 2`.

**4. Run the demo app.**

- **Without the model:** `python -m spinebench.app serve --stub` opens the page at http://127.0.0.1:7860. It draws boxes, not predictions, so it only checks the page.
- **With B:**
  - **Get the model folder.** It is private: `spinebench_demo_model.zip` in the Output of the Kaggle notebook `hatemmadi/spinebench-demo-model`, for team members.
  - **Serve the page:** `python -m spinebench.app serve --model spinebench_demo_model --device cpu`. On a CPU a scan takes 3 to 4 minutes.
  - **One scan without the page:** `python -m spinebench.app predict --model spinebench_demo_model scan.nii.gz --out results/`.
- **The full guide:** [the demo app](docs/demo_app.md) and [running it on a laptop](docs/demo_on_your_laptop.md). Uploads stay on the computer.

**5. Rebuild the report's figures** with `python docs/report/make_figures.py`. It reads the aggregate tables in `docs/report/tables/`. To print the PDF, run `python docs/report/build_pdf.py out/`, which needs pandoc and Node with Playwright.

**What needs Kaggle or private data.**
- **Training on Kaggle:** B, its comparators and its ablations.
- **Scoring on CSpineSeg:** every score on CSpineSeg runs on Kaggle, in the team's private storage. CSpineSeg needs a MIDRC Data Use Agreement.
- **The steps for each stage** are in [the Kaggle runbook](docs/kaggle_runbook.md).
- **What the repository holds:** no images, masks, model weights or per-patient tables.

## Independent SPIDER grading replication

Youssuf independently ran the three-feature expert-mask grading experiment on local CPU: 210 patients, 1,454 discs, five patient-grouped folds, **47.04% exact-grade accuracy** and **0.6759 quadratic weighted kappa**. The [replication report and confusion matrix](runs_to_be_done/reports/2026-12-15_spider-disc-grading.md) include verification, exclusions and reproduction records. [Its protocol](docs/spider_disc_grading.md) differs from Hatem's primary experiment above (48.2%, kappa 0.686); the primary implementation and paper figures remain unchanged. Run the replication with `python -m spinebench.disc_grading_replication --root data/spider --output outputs/spider_disc_grading` after installing `requirements-disc-grading.txt`.

## 16 December pipeline extension

Youssuf prepared an experimental disc segmentation-to-grading pipeline and a patient-separated evaluator for cached B predictions. The [status report](runs_to_be_done/reports/2026-12-16_disc-pipeline.md) separates the completed expert-geometry feasibility run (45.19% accuracy, quadratic kappa 0.6581) from pending predicted-mask validation and lumbar-name retraining. [Run guide](docs/lumbar_disc_pipeline.md); [individual contribution record](docs/contributions/youssuf_karake.md). The frozen benchmark and primary grading results above remain unchanged.

## Current status

- Step 1: literature review completed (cutoff: 2026-09-18), then extended to every dataset with a Kaggle copy (cutoff: 2026-10-23).
- Step 2: lightweight dataset inspection and visualization demo implemented.
- Step 3: complementary-dataset search and paper direction completed (search date: 2026-09-30), revised 2026-10-30.
- Step 4: the CPU-side toolkit for A and B (`spinebench/`) and the level-point protocol are ready, ahead of any GPU work (2026-10-30).
- Step 5: all compute runs on Kaggle, through one notebook (`kaggle/spinebench_on_kaggle.ipynb`); the [runbook](docs/kaggle_runbook.md) gives every stage, each smoke-tested on Kaggle's CPUs and GPUs (2026-10-30).
- Step 6 (2026-11-06): one paper, B, with the benchmark A inside it. B's code is written and tested on a CPU; the first real runs of A began on 2026-11-05. The [run board](runs_to_be_done/README.md) tracks every run: done, running, ready and waiting.
- Demo (2026-11-21): a page on your own computer: upload a scan and B segments it at once, naming the levels ([demo app](docs/demo_app.md)). The model drops in as one folder made on Kaggle.
- Data: CSpineSeg and five of the complementary datasets have private Kaggle copies for the team (as of 2026-10-16; whole-spine updated to OpenNeuro snapshot 1.1.6 on 2026-10-23); see [Kaggle copies](#kaggle-copies).

## Read first

- [Literature review: what has been done with each dataset on Kaggle](docs/literature_review.md)
- [Which tools trained on which datasets (checked 2026-10-30)](docs/tool_training_data.md)
- [Dataset structure, labels, metadata, and linkage](docs/dataset_guide.md)
- [How the previous AUBMC CT paper connects](docs/previous_paper_notes.md)
- [Complementary datasets and suggested paper direction](docs/complementary_datasets_and_paper_direction.md)
- [Run board: which Kaggle runs are done, running, ready and waiting, and who has them](runs_to_be_done/README.md), with a [start sheet for each ready run](runs_to_be_done/handoffs/README.md) and [how to report back](runs_to_be_done/REPORTING.md)
- [Kaggle runbook: how to run every step of the work on Kaggle](docs/kaggle_runbook.md)
- [spinebench: splits, level points, metrics and statistics for A and B](docs/spinebench.md)
- [Level-point annotation protocol for the team annotators](docs/level_point_protocol.md)
- [Run the demo on your laptop: step-by-step setup for Windows, macOS and Linux](docs/demo_on_your_laptop.md)
- [Demo app: upload a spine MRI and see B's segmentation, on your own computer](docs/demo_app.md)

## The team on Kaggle

Use these usernames to share a notebook (the notebook's Share button, the username, Can view) or to add someone to a dataset.

| Name | Kaggle username |
|---|---|
| Hatem | [`hatemmadi`](https://www.kaggle.com/hatemmadi) |
| Youssuf | [`youssufkarake`](https://www.kaggle.com/youssufkarake) |
| Hadi | [`hadihasan`](https://www.kaggle.com/hadihasan) |
| Omar | [`omarelkaderi9`](https://www.kaggle.com/omarelkaderi9) |
| Fawzi | [`fawziaabed`](https://www.kaggle.com/fawziaabed) |
| Ranim | [`ranimtahmoush`](https://www.kaggle.com/ranimtahmoush) |

## Five-minute demo

The preview command needs only Python's standard library. It downloads the official published example image and inventories a public download manifest without downloading medical volumes:

```bash
python demo/cspineseg_demo.py --published-example
```

After downloading and unzipping CSpineSeg from MIDRC (`fetch cspineseg`, below, does both), install the small demo environment and inspect a real image/mask pair:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r demo/requirements.txt

python demo/cspineseg_demo.py \
  --data-root /path/to/Duke-CspineSeg \
  --output-dir outputs
```

The script recursively finds a matching NIfTI image and `*_SEG.nii.gz` mask, chooses the sagittal slice with the most labeled pixels, and creates:

- `outputs/cspineseg_demo.png`: MRI, mask, overlay, and metadata summary.
- `outputs/cspineseg_record.json`: machine-readable paths, geometry, label counts, metadata matches, and optional DICOM information.

Use `--case-id 593973-...` to select a specific case. The figure and record mark the mask expert (gold) or model-generated (silver) from `CSpineSeg_mask_provenance.csv` when it sits under `--data-root`, as in the Kaggle copy, or from `--expert-list FILE` or `--query-midrc`; otherwise provenance is reported as unknown. Run `python demo/cspineseg_demo.py --help` for all options.

## Research datasets demo (directions A, B, D)

`demo/research_datasets_demo.py` shows the datasets chosen in the [Step 3 document](docs/complementary_datasets_and_paper_direction.md). Each figure draws a sagittal slice with that dataset's labels translated into level names (C2, C2-C3, ...). That makes the labelling differences direction B has to reconcile visible, along with the grading labels direction D will use.

The four open datasets download one sample each, using only the standard library and never the full archives. That is about 9 MB (whole-spine), 27 MB (neck positions), 9 MB (spine-generic) and 2-7 MB (SPIDER):

```bash
python demo/research_datasets_demo.py catalog                 # every dataset: role, licence, how to get it
python demo/research_datasets_demo.py fetch whole-spine
python demo/research_datasets_demo.py fetch neck-positions
python demo/research_datasets_demo.py fetch spine-generic     # no git-annex needed
python demo/research_datasets_demo.py fetch spider --id 1_t2  # one scan pulled from the 3.7 GB Zenodo zip

pip install -r demo/requirements.txt
python demo/research_datasets_demo.py show whole-spine --root data/whole-spine
python demo/research_datasets_demo.py show spine-generic --root data/spine-generic
python demo/research_datasets_demo.py show spider --root data/spider
```

RSNA lumbar needs a Kaggle account that has accepted the [competition rules](https://www.kaggle.com/competitions/rsna-2024-lumbar-spine-degenerative-classification/rules), plus `pip install kaggle` and an API token (`KAGGLE_API_TOKEN` or `~/.kaggle/access_token`). `fetch` then downloads the label tables and only the slices the demo draws for one study, about 6 MB. The licence is non-commercial with no redistribution, so keep the files out of Git. `data/` is already ignored.

```bash
python demo/research_datasets_demo.py fetch rsna-lumbar --id 4003253
python demo/research_datasets_demo.py show rsna-lumbar --root data/rsna-lumbar --condition left_neural_foraminal_narrowing
```

CSpineSeg needs your own MIDRC account. Everyone who downloads it registers at [data.midrc.org](https://data.midrc.org) and accepts the [MIDRC Data Use Agreement](https://www.midrc.org/midrc-data-use-agreement) themselves, so do not share accounts, keys or data. To create an API key, open your profile page (https://data.midrc.org/identity) and click "Create API key", which downloads `credentials.json`. Pass that file with `--credentials`, or set `MIDRC_API_KEY` to its `api_key`. `fetch` then downloads the bundles you choose into `data/cspineseg`, checks each one's size and MD5 against MIDRC's index, resumes interrupted downloads and unzips them:

| `--bundles` name | MIDRC download | Size | Contents |
|---|---|---|---|
| `structured` | Structured Data TSVs | 1 MB | Six metadata tables |
| `segmentation` | Segmentation Files | 18 MB | All 1,255 `_SEG.nii.gz` masks, expert and model-generated |
| `annotation` | Annotation Files | 5.2 GB | The 1,255 MRI volumes as NIfTI (images, despite the name) |
| `imaging` | MRI Image Files | 8.4 GB | The original DICOM series, one zip per series |

```bash
python demo/research_datasets_demo.py fetch cspineseg --credentials ~/Downloads/credentials.json \
  --bundles structured,segmentation    # 19 MB, to check your access first
python demo/research_datasets_demo.py fetch cspineseg --credentials ~/Downloads/credentials.json  # all four, 13.6 GB

python demo/research_datasets_demo.py show cspineseg --root data/cspineseg --query-midrc

python demo/research_datasets_demo.py compare \
  --cspineseg data/cspineseg --whole-spine data/whole-spine \
  --spine-generic data/spine-generic --neck-positions data/neck-positions \
  --spider data/spider --rsna-lumbar data/rsna-lumbar
```

`show`, `compare` and `samples` need `segmentation` and `annotation`; `imaging` is only needed for DICOM headers. Rerun the same command to resume; finished bundles are skipped. Keep `credentials.json` and the data out of Git (`data/`, `*.zip` and `credentials.json` are already ignored).

To build a folder of hand-picked real cases (17 across the five open and Kaggle datasets, chosen to cover sites, vendors, field strengths, contrasts and findings), with a README and CSV giving each case's scanner, age and sex, findings or grades, labelled levels, licence, citation and source file paths:

```bash
python demo/research_datasets_demo.py samples                       # about 220 MB downloaded into data/
python demo/research_datasets_demo.py samples --cspineseg data/cspineseg --query-midrc
```

The folder (`samples/`) is not committed. It splits into `open/` (CC0 / CC BY, shareable with citation) and `restricted/` (RSNA and CSpineSeg, licensees only).

Outputs go to `outputs/`: a PNG and a JSON record of label values, level names, metadata and any warnings. Use `--id` to pick a subject, case, scan or study (`--id DATASET=ID` with `compare`). With `show`, `--full-fov` turns off the default crop to the neck.

For CSpineSeg, `--query-midrc` labels the mask expert (gold) or model-generated (silver) using MIDRC's public metadata. `--expert-list FILE` does the same from a saved list of expert mask names. Without either, the demo uses `CSpineSeg_mask_provenance.csv` if it sits under `--root`.

How far each dataset was checked:

| Dataset | Checked on | Label scheme source |
|---|---|---|
| whole-spine, neck-positions | Real downloads | whole-spine: the legacy TotalSegMRI r20240220 label map (C1 = 41, C2-C3 disc = 224, counting down; 92 = sacrum), which the data matched on 20 subjects. Neck positions: SCT disc points (3 = C2-C3), checked visually |
| spine-generic | Real downloads (2 subjects) | TotalSpineSeg's published label map; no other values in the files, and the masks agree with the manual disc points |
| SPIDER | Real downloads (5 patients; T1, T2 and T2-SPACE) | The dataset's README and loader. Graded discs match disc mask values 201 and up; patients 107 and 152 number grades from 0 and are shifted by one (the record says so), in every Zenodo version (checked 2026-10-30); vertebra masks include the posterior elements |
| RSNA lumbar | Real Kaggle files (one study, all three condition types), plus synthetic files in the MIRA spelling | RSNA's dataset wiki; plotted grades match `train.csv` |
| CSpineSeg | Real MIDRC download of all four bundles (sizes and MD5s match MIDRC's index), 5 cases shown (3 expert, 2 model-generated), plus synthetic files and a local mock of MIDRC's API | Data descriptor. Masks hold only values 1 and 2; they start at C2 and often run into the upper thoracic spine (7 to 9 discs in the 5 cases). `--query-midrc` finds all 491 expert masks among the 1,255. The bundled `annotation_file` table marks every mask `Retrospective_auto`, so use MIDRC's live metadata for provenance |

When a mask contains a value the expected scheme does not explain, the demo prints a warning instead of guessing.

## Kaggle copies

The datasets are also on Kaggle, so you can attach them to a Kaggle notebook instead of downloading them. Every copy is private, so ask the owner to add you as a collaborator. CSpineSeg collaborators also need their own MIDRC account with the Data Use Agreement accepted, and RSNA lumbar collaborators must first accept the [competition rules](https://www.kaggle.com/competitions/rsna-2024-lumbar-spine-degenerative-classification/rules).

| Dataset | On Kaggle | `--root` in a Kaggle notebook |
|---|---|---|
| CSpineSeg | [hatemmadi/duke-cspineseg-private](https://www.kaggle.com/datasets/hatemmadi/duke-cspineseg-private) | `/kaggle/input/duke-cspineseg-private` |
| SPIDER | [hatemmadi/spider-lumbar-spine-mri](https://www.kaggle.com/datasets/hatemmadi/spider-lumbar-spine-mri) | `/kaggle/input/spider-lumbar-spine-mri` |
| neck positions | [hatemmadi/openneuro-ds004507-neck-positions](https://www.kaggle.com/datasets/hatemmadi/openneuro-ds004507-neck-positions) | `/kaggle/input/openneuro-ds004507-neck-positions/ds004507` |
| whole-spine | [hatemmadi/openneuro-ds005616-whole-spine](https://www.kaggle.com/datasets/hatemmadi/openneuro-ds005616-whole-spine), packed | `/kaggle/temp/ds005616` once unpacked |
| spine-generic | [hatemmadi/spine-generic-multi-subject](https://www.kaggle.com/datasets/hatemmadi/spine-generic-multi-subject), packed | `/kaggle/temp/data-multi-subject` once unpacked |
| spine-generic source data | [hatemmadi/spine-generic-multi-subject-sourcedata](https://www.kaggle.com/datasets/hatemmadi/spine-generic-multi-subject-sourcedata), packed | Not used by the demo |
| RSNA lumbar | [hatemmadi/rsna-2024-lumbar-spine-private](https://www.kaggle.com/datasets/hatemmadi/rsna-2024-lumbar-spine-private) | `/kaggle/input/rsna-2024-lumbar-spine-private` |

Two shared datasets are made from these, for B and the 2D models (dropped on 2026-11-17) ([the board](runs_to_be_done/README.md)). Both are private; the team are readers.

| Dataset | On Kaggle | Use |
|---|---|---|
| B's combined data, preprocessed for nnU-Net | [hatemmadi/spinebench-b-data](https://www.kaggle.com/datasets/hatemmadi/spinebench-b-data) | Attach for `nnunet-train` with dataset 201, without CSpineSeg: a GPU run with more than 50 GB of inputs stays queued. Train on version 3 (2026-11-17): the fixed CSpineSeg labels, less the 4 CSpineSeg training exams set aside under the exclusion criteria; code version 33 or later. Version 2 is the same with those 4 exams; version 1 is B2's |
| The 2D dataset | [hatemmadi/spinebench-2d](https://www.kaggle.com/datasets/hatemmadi/spinebench-2d) | Built for the 2D models, which were dropped on 2026-11-17. Version 3 (2026-11-17) has the fixed CSpineSeg labels and leaves out the 4 set-aside exams |

Kaggle usually mounts a dataset at `/kaggle/input/` plus its name. In a session on 2026-10-30 it mounted them at `/kaggle/input/datasets/hatemmadi/` plus the name instead, so check with `ls /kaggle/input` or the notebook's Input panel.

[Section 3.4 of the Step 3 document](docs/complementary_datasets_and_paper_direction.md#34-data-on-kaggle) says which direction (A, B or D) each copy serves, and which planned datasets are not on Kaggle yet.

The RSNA lumbar copy is the competition's own download, which Kaggle unpacks into the competition's layout, so code written for the competition works with the copy's path. The rules allow non-commercial use only and forbid giving the data to anyone who has not accepted them. Once you have accepted them, you can also add the competition's data itself from the notebook's Input panel; it mounts at `/kaggle/input/rsna-2024-lumbar-spine-degenerative-classification`.

Each packed dataset is one `.tar.xz` archive. Kaggle stores the `.nii.gz` files of an unpacked upload uncompressed, which would make these three far more than the 200 GB a Kaggle account can keep private. Unpack the one you need outside `/kaggle/working`, whose contents Kaggle saves as notebook output (up to 20 GB). Unpacked, the three take 10.0, 17.9 and 10.3 GB.

```bash
mkdir -p /kaggle/temp
tar -xJf /kaggle/input/openneuro-ds005616-whole-spine/ds005616.tar.xz -C /kaggle/temp
tar -xJf /kaggle/input/spine-generic-multi-subject/data-multi-subject.tar.xz -C /kaggle/temp
```

The other copies were uploaded as zips, which Kaggle unpacks. It stores their `.nii.gz` files as uncompressed `.nii`, sometimes inside a folder named after the original file. The demo reads all of these forms. In a notebook without internet access, point `--root` at `/kaggle/input/duke-cspineseg-private` and the demo finds `CSpineSeg_mask_provenance.csv` there, so `--query-midrc` is not needed. If `--root` is a subfolder, pass `--expert-list /kaggle/input/duke-cspineseg-private/CSpineSeg_mask_provenance.csv`.

The whole-spine copy is OpenNeuro snapshot 1.1.6 (2026-10-21), the complete dataset: 62 participant rows, 59 of them with images. Do not use snapshot 1.1.5, which lost 9 subjects and the label folder by mistake. Version 1 of the Kaggle dataset held only the 50 subjects that 1.1.5 kept; a notebook that attached it keeps that version until you switch it to the latest. Each Kaggle dataset's card lists its sources, checksums and citations.

## Data policy

Raw CSpineSeg medical data is deliberately excluded from Git. Download it from [MIDRC](https://data.midrc.org/discovery/H6K0-A61V) with your own account (`fetch cspineseg`) and follow the MIDRC Data Use Agreement. Do not commit downloaded DICOM, NIfTI, TSV, credentials, API keys, or generated patient-level outputs.

## Bottom line

CSpineSeg is an anatomical cervical MRI segmentation resource, not a fracture-labeled dataset. After the Step 3 search, the recommended core is (A) benchmarking public spine-MRI tools against CSpineSeg expert masks and (B) a level-aware model trained across datasets with conflicting label protocols. Neither needs a radiologist: their level references are points placed by two trained team members, and both run on Kaggle. (D) degeneration grading on cervical MRI is optional, because it needs new radiologist grades; see [the Step 3 document](docs/complementary_datasets_and_paper_direction.md). Reproducing the attached AUBMC vertebral-compression-fracture classifier would require new pathology labels and is not supported by CSpineSeg alone.


