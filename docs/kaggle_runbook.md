# Running the CSpineSeg work on Kaggle

**For:** whoever runs the plan's computing steps. Everything runs on Kaggle, in one private notebook, `kaggle/spinebench_on_kaggle.ipynb`, with one **stage** per run. The only step off Kaggle is annotation in 3D Slicer ([protocol](level_point_protocol.md)).
**Written:** 2026-10-30. The stages are in `spinebench/kaggle.py`; [spinebench.md](spinebench.md) explains the metrics and the commands underneath.
**Covers:** all of direction A, and B with its baselines (plan, Section 5.3; B's stages are at the end of Section 3).
**Which run is yours:** the team's board, [runs_to_be_done/README.md](../runs_to_be_done/README.md), lists every run as done, running, ready or waiting, with its options and owner. Each ready run has a start sheet in [runs_to_be_done/handoffs/](../runs_to_be_done/handoffs/README.md), and [REPORTING.md](../runs_to_be_done/REPORTING.md) says how to report back. Update the board when you start or finish a run.

## Start here

The first batch below ran on 2026-11-05 (the board's "Done" list). From now on, take your next run from [the board](../runs_to_be_done/README.md).

1. **Set up once** (Section 1):
   - verify your phone number on Kaggle;
   - ask Hatem to add you to `hatemmadi/spinebench-code`;
   - accept the CSpineSeg Data Use Agreement on your own MIDRC account;
   - import the notebook.
2. **Start the first two GPU runs.** Choose GPU T4 x2, and give each run its own notebook copy (Section 2). An account runs at most two GPU runs at once.
   - `STAGE = "tool"`, `OPTIONS = {"tool": "totalspineseg"}`. It goes first, because `vertebrae_mr` and MRSegmentator borrow its canal when they are tuned and scored. About 6 GPU-hours, one session.
   - `STAGE = "tool"`, `OPTIONS = {"tool": "spineps"}`. The longest tool, about 21 GPU-hours: two sessions.
3. **Meanwhile, start these on CPU,** which costs no quota (Accelerator: None):
   - `STAGE = "nnunet-prepare"`, `OPTIONS = {"subset": "gold", "dataset_id": 101}`;
   - the same with `{"subset": "mix", "dataset_id": 102}`;
   - `STAGE = "annotation"` for annotators `a1` and `a2`, any two team members (stage 2 in Section 3).
4. **Check each log** as it finishes (the notes under Section 3). If a run reports exams left, continue it in a new notebook with its output attached (Section 4).
5. **Then work down Section 3's table** as GPU time allows:
   - the other four tools;
   - `nnunet-train` for 101 and for 102, folds `(0, 1)` first;
   - `tune` for each tool except VIBESegmentator, once its run has finished.

   Spread the GPU runs across the team's accounts; Section 8 gives the hours each needs.

## 1. One-time setup

Each person who runs stages needs:

1. **A Kaggle account with a verified phone number** (Kaggle settings, Phone verification). Without it, Kaggle allows neither GPUs nor internet.
2. **Access to two private datasets.** The owner (Hatem) adds you as a collaborator on each dataset's page, under Settings, then Sharing:
   - `hatemmadi/duke-cspineseg-private`: CSpineSeg. The four team members are already collaborators.
   - `hatemmadi/spinebench-code`: the toolkit (code only). Nobody but the owner is on it yet.
3. **Your own MIDRC account with the CSpineSeg Data Use Agreement accepted**, before you open anything from CSpineSeg.
4. **The notebook.** On kaggle.com choose Create, then New Notebook, then File, then Import Notebook, and upload `kaggle/spinebench_on_kaggle.ipynb` from the repository. Import it once per stage you want to run at the same time, and name each copy after its stage (`spinebench-tool-totalspineseg`, ...).

**Rules for every run:**
- Keep each notebook and its output **private**. The outputs hold patient-level IDs and CSpineSeg-derived images; never make them public or share them beyond the team.
- **Internet on.** Every stage installs what it needs, and checks the split manifest against the copy of False Confidence's split files it downloads.
- **Kaggle's limits** (checked 2026-10-30):
  - about 30 GPU-hours a week per account; your settings page shows the current figure;
  - 12 hours per session;
  - 20 GB of saved output per version;
  - at most 2 background GPU runs and 5 background CPU runs at once per account. A queued run counts too, and only the website can cancel it: the queued version's Cancel run;
  - a GPU run whose inputs add up to more than about 50 GB stays queued and never starts. On 2026-11-14, three of B2's runs with 55.7 GB of inputs waited for up to three hours, while runs with 52.4 GB, and the same training with 33 GB, started within seconds. A CPU run with 58.9 GB started at once.

  Spread GPU stages across the team's accounts.

## 2. How to run a stage

1. Open the stage's notebook copy. In the second cell, set `STAGE` and `OPTIONS` to the stage's line in Section 3, for example:
   ```python
   STAGE = "tool"
   OPTIONS = {"tool": "totalspineseg"}
   ```
2. **Inputs** (right panel, Add Input):
   - always `spinebench-code`, and `duke-cspineseg-private` for every stage but B's training (stage B2 and the runs that train like it), which does not read it and would pass 50 GB of inputs with it;
   - plus whatever earlier runs the stage lists: choose Notebooks, then the notebook, then its latest version.
3. **Settings:**
   - Accelerator: None for CPU stages, GPU T4 x2 for GPU stages;
   - Internet: on;
   - Persistence: off.
4. **Run it in the background:** choose Save Version, then Save & Run All (Commit). It keeps running after you close the browser.
5. **Results:** the version's Output tab has the files, and the Logs tab has the printed summary. Every stage prints counts and metrics only, never patient IDs.

**From the command line, instead (optional).** The smoke tests ran this way, with the [Kaggle CLI](https://github.com/Kaggle/kaggle-cli):
1. Make a folder holding:
   - a copy of `kaggle/spinebench_on_kaggle.ipynb` with `STAGE` and `OPTIONS` set;
   - `kaggle/kernel-metadata.example.json`, renamed `kernel-metadata.json`, with your username and the stage in `id` and `title`, and the earlier runs to attach in `kernel_sources` as `"<owner>/<notebook>"`. Keep `is_private` true.
2. Push it: `kaggle kernels push -p <folder>` for a CPU stage. For a GPU stage, set `enable_gpu` to true and add `--accelerator NvidiaTeslaT4`.
3. Watch it: `kaggle kernels status <owner>/<notebook>`. When it reads COMPLETE, print the stage's lines:
   ```bash
   kaggle kernels logs <owner>/<notebook> | python3 -c "import json, re, sys; [print(l) for e in json.load(sys.stdin) for l in e['data'].splitlines() if re.match(r'\d\d:\d\d:\d\d ', l)]"
   ```

## 3. The stages, in order

| # | Stage | Accelerator | Attach, besides the two datasets | `STAGE` and `OPTIONS` | Output |
|---|---|---|---|---|---|
| 1 | Checks, optional: every stage rebuilds and checks the manifest, and stage 5 checks every mask's header | None | — | `"splits"`, `{}`; `"geometry"`, `{}` | `splits/cspineseg_split_manifest.tsv`; `geometry/headers.csv` |
| 2 | Annotation bundles | None | — | `"annotation"`, `{"annotators": ("a1", "a2"), "roles": ("practice", "test")}`. `a1` and `a2` stand for any two team members, whoever takes each bundle | `annotation/<a1 or a2>_<role>.zip` |
| 3 | Tool runs, one notebook each, TotalSpineSeg first | GPU T4 x2 | To resume: the previous session's notebook (Section 4) | `"tool"`, `{"tool": "totalspineseg"}`; then `"spineps"`, `"totalsegmentator-vertebrae_mr"`, `"totalsegmentator-total_mr"`, `"mrsegmentator"`, `"vibesegmentator"` | `predictions/<tool>/` and `run_log.csv` |
| 4 | Body-rule tuning, one per tool except VIBESegmentator | None | That tool's run (stage 3). `vertebrae_mr` and MRSegmentator also need the TotalSpineSeg run, whose canal they borrow | `"tune"`, `{"tool": "totalspineseg"}` | `tuning/<tool>.json` |
| 5 | nnU-Net data, once per model | None | — | `"nnunet-prepare"`, `{"subset": "gold", "dataset_id": 101}`; for M_mix, `{"subset": "mix", "dataset_id": 102}` | `nnUNet_preprocessed/`, `nnUNet_raw/` |
| 6 | nnU-Net training, repeated until every fold reports finished | GPU T4 x2 | Stage 5's run; to resume, also the previous session's notebook (Section 4) | `"nnunet-train"`, `{"dataset_id": 101, "folds": (0, 1)}` until both report finished, about two sessions. Folds `(2, 3)` in another notebook at the same time, and fold 4 of both models together: `{"dataset_id": (101, 102), "folds": (4,)}` | `nnUNet_results/` |
| 7 | nnU-Net test predictions | GPU T4 x2 | Stage 5's run and every stage-6 notebook that holds one of the model's folds | `"nnunet-predict"`, `{"dataset_id": 101, "folds": (0, 1, 2, 3, 4)}` | `predictions/nnunet-cspineseggold/` |
| 8 | Points review, after both annotators upload | None | The points dataset (Section 5) | `"points-review"`, `{"annotators": ("a1", "a2")}`; for the practice round add `"role": "practice"` | `points_review/<role>/issues.csv`, `agreement.csv`, `adjudication.csv` |
| 9 | Final points, after adjudication | None | The points dataset, including its `adj/` folder | `"points-finalize"`, `{"annotators": ("a1", "a2")}` | `points_final/`, `points_still_open_test.csv` |
| 10 | Scores | None | Every stage-3, stage-4 and stage-7 run, and stage 9's run | `"score"`, `{}`; for the secondary table, `{"role": "development"}` as well | `results/<model>/exams.csv`, `points.csv`, `levels.csv` and `results/summary.csv`; `results_development/` |

**Notes on each stage:**
- **Stage 1:** `geometry` counts the exams by how far apart the image's and the mask's headers put a voxel. On 2026-10-30 no voxel of any of the 1,255 masks was more than 0.011 of a voxel off (Section 8).
- **Stage 2:**
  - Each zip holds the annotator's worklist, the Slicer template and their exams' images (image only, no masks).
  - Each annotator downloads their own two zips from the Output tab, to a computer the team lead approves under the DUA ([A8 start sheet](../runs_to_be_done/handoffs/A8-points.md)).
- **Stage 3:**
  - A run covers the 490 usable expert exams, the 76 test exams first.
  - It uses both T4s: one exam per GPU at once, after a first exam alone so the models download once. Add `"gpus": 1` to run one exam at a time.
  - Check the log for two lines: `label values not in the label map: none`, and `seconds per exam`. For TotalSpineSeg, SPINEPS and `vertebrae_mr`, whose full label lists are known, any other value of the first line means the tool wrote a label its map does not know: stop and report it. SPINEPS's 101, 225 and 226, first seen on 2026-11-06, are in its map from code version 17: they score as discs without a level ([review](../runs_to_be_done/reports/2026-11-07_A3-spineps-2_review.md)). The other three also label organs, which scoring ignores, so for them the line always reads `none`. The second gives the median, the fastest and the slowest exam; a session's first exam is slower, since it also downloads and loads the models.
  - If a run reports `N exams left`, continue it with its output attached (Section 4).
  - Each run also writes `provenance/<time>/`, beside the outputs: `environment.txt` lists every installed package's version, and `weights.csv` the SHA-256 of every model file. `weights.csv` also lists a few models Kaggle preinstalls, such as EasyOCR's. The paper's methods need these records; keep them with the outputs.
- **Stage 4:**
  - It fixes the body-only rule on the 414 development exams before any test score is read (plan, Section 5.2). For whole-vertebra tools that is the canal margin, and for SPINEPS whether endplates join the disc.
  - `score` refuses to score these tools without it.
- **Stage 5:**
  - Each mask is written with its image's header, because nnU-Net rejects headers that differ and CSpineSeg's differ by rounding.
  - A mask that is missing, has another shape, or is off its image's grid by a quarter of a voxel or more stops the stage. They are listed in `nnunet_problems.csv` in the version's output. None did on 2026-10-30.
- **Stage 6:**
  - Two folds per T4 x2 session, one per GPU.
  - From code version 17, a model's folds can train in separate notebooks at the same time, on different accounts: stage 7 merges every attached training output. Never train one fold in two notebooks.
  - `"dataset_id"` can name two datasets. `{"dataset_id": (101, 102), "folds": (4,)}` trains fold 4 of both models, one per T4, attaching both stage-5 runs; the log names the dataset on each fold's lines.
  - Every model trains for 250 epochs, nnU-Net's `nnUNetTrainer_250epochs`, the plan's shorter schedule. On a T4 an epoch takes about 5 minutes, so nnU-Net's usual 1,000 epochs would take about 85 hours per fold (Section 8). At 250 epochs a fold takes about 21 hours: two sessions.
  - For the full schedule, add `"base_trainer": "nnUNetTrainer"`, in every session of that model.
  - A session stops at 11 hours, with a checkpoint at most 10 epochs old.
  - A fold that crashes is started again from its last checkpoint, up to three times; the log then says `starting it again`.
  - Every 15 minutes the log prints each GPU's use and memory and the CPU load. Both GPUs should read near 100%.
  - At the end the log prints each fold's epochs this session and its last epoch's time.
- **Stage 7:**
  - Attach every training notebook that holds one of the model's folds. With more than one attached, the log lists each model's folds and which of them finished.
  - Name the folds that finished.
  - With `"checkpoint": "checkpoint_latest.pth"` it can also predict from an unfinished fold, for a first look only.
- **Stage 10:**
  - `{}` scores the 76 test exams: the primary results.
  - `{"role": "development"}` scores the 414 development exams, for the secondary table (plan, Section 5.2). Only the tools have outputs there, and there are no points, so it gives Dice-type metrics only.

### B's stages (built 2026-11-06, first run on Kaggle 2026-11-13)

B, the paper's model, has these stages, with its two extra baselines (plan, Section 5.3; [spinebench.md](spinebench.md#bs-model)). They passed full runs with nnU-Net 2.8.1 on a CPU on synthetic data. On Kaggle on 2026-11-13, B1 and B7 ran in full, and B's smoke test found one problem in B2's validation, fixed in code version 21 (stage B2, below). With the fix, the smoke test passed. On 2026-11-14, B2's first try ran out of GPU memory in B's loss, fixed in code version 22 (stage B2). Section 8 has the times. Smoke-test any changed stage first, as the rows say.

| # | Stage | Accelerator | Attach, besides the code | `STAGE` and `OPTIONS` | Output |
|---|---|---|---|---|---|
| B1 | B's data, in two parts | None | CSpineSeg, whole-spine, spine-generic, SPIDER and neck positions | `"b-prepare"`, `{"part": 1, "parts": 2}`; then, in a second notebook, `{"part": 2, "parts": 2}`. Smoke test: `{"limit": 3}` | `nnUNet_preprocessed/`; part 1 also `nnUNet_raw/` (test images and case mapping); `b_problems.csv` if any case was left out |
| B2 | B's training. The first session is the sampling ablation: `{"dataset_id": 201, "trainer": ("b", "b-uniform"), "folds": (0,)}`, fold 0 of both arms, one per T4 | GPU T4 x2 | Both B1 outputs and the code, but not CSpineSeg: B's training does not read it, and with it the inputs pass 50 GB (Section 1, Kaggle's limits). To resume, also the previous session's notebook (Section 4) | `"nnunet-train"`, then, for the arm that wins, `{"dataset_id": 201, "trainer": "b", "folds": (1, 2)}` and so on. Smoke test: add `"smoke": True` | `nnUNet_results/` |
| B3 | B's test predictions | GPU T4 x2 | B1's part 1 and every B2 notebook that holds one of the folds | `"nnunet-predict"`, `{"dataset_id": 201, "trainer": "b", "folds": (0, 1, 2, 3, 4)}` for the ensemble, and `{"dataset_id": 201, "trainer": "b", "folds": (k,), "name": "spinebench-b-fold<k>"}` for each fold k | `predictions/spinebench-b/`: CSpineSeg's test exams, and `neck-positions/` |
| B4 | B's out-of-fold predictions | None | Every B2 notebook that holds one of the folds, and B1's part 1 | `"b-collect"`, `{}` | `predictions/spinebench-b-oof/<dataset>/` and `folds.csv` |
| B5 | B on whole-spine; once B is final, on spine-generic and neck positions | None | B4's and B3's outputs, whole-spine, spine-generic, neck positions | `"score-external"`, `{}`; once every choice about B is made, `{"frozen": True}` | `results_external/spinebench-b/`: `whole_spine_dice.csv`; then `spine-generic/` and `neck-positions/`, each with `points.csv` and `summary.csv` |
| B6 | Baseline 3, two-stage | None | The gold plus silver in-domain model's test predictions, in place of M_mix's (2026-11-17), and TotalSpineSeg's tool run | `"baseline-two-stage"`, `{"masks": "nnunet-cspinesegdevsilverbfolds"}` | `predictions/two-stage/` |
| B7 | Baseline 4, naive pooling: data, then training and predictions as B's | None, then GPU T4 x2 | As B1; then as B2 and B3 | `"b-prepare"`, `{"naive": True, "part": 1, "parts": 2}` and part 2; then `"nnunet-train"` and `"nnunet-predict"` with `{"dataset_id": 202, "trainer": "b", ...}` | Dataset 202; `predictions/naive-pooling/` |
| B8 | The demo app's model folder ([demo app](demo_app.md)) | None | Every B2 notebook that holds one of the folds | `"demo-model"`, `{"trainer": "<arm>", "folds": (0,), "name": "B (<arm>), fold 0"}`; without `"folds"`, every fold that finished | `spinebench_demo_model.zip` |
| B8-scans | Scans to try the demo on: CSpineSeg development exams from B's fold 0 validation set, which fold 0's model never trained on, as CSpineSeg stores them (code version 40 or later) | None | `hatemmadi/duke-cspineseg-private` and the notebook `hatemmadi/spinebench-indomain-prepare-111` | `"demo-scans"`, `{}`: two exams with at most 30 sagittal slices; `{"count": 4}` for more | `demo_scans/demo_scan_<k>.nii.gz`, `which.json` naming each exam; the log gives counts only. Never a test exam |

- **Stage B1:**
  - It unpacks whole-spine and spine-generic into `/kaggle/temp`, which takes a few minutes, and writes every dataset in one voxel order (RAS), so head-to-foot is the same everywhere.
  - Each part writes and plans the whole dataset, then preprocesses half of the training cases, because all of it may not fit one notebook's 20 GB output. Planning is deterministic, and stage B2 refuses parts whose plans differ.
  - The two parts are joined into one private dataset, [hatemmadi/spinebench-b-data](https://www.kaggle.com/datasets/hatemmadi/spinebench-b-data), by `kaggle/shared_datasets.ipynb` (notebook `spinebench-b-join`), which uploads from inside Kaggle. Attach it instead of the two parts, with code version 24 or later: Kaggle stores a dataset's `.nii.gz` files uncompressed, as `.nii`, and from version 24 the stages compress them back as they copy them in.
  - Version 2 of both shared datasets (2026-11-17) holds the data rebuilt with code version 33 (`spinebench-bfix2-prepare-1` and `-2`, and `spinebench-bfix2-export-2d`, joined by the notebook `spinebench-bfix2-join`), with version 1's case list and folds. Version 3, the same day, holds the data rebuilt with code version 35 (`spinebench-bfix3-prepare-1` and `-2`, and `spinebench-bfix3-export-2d`), uploaded by `kaggle/shared_datasets_rebuild.ipynb` (notebook `spinebench-bfix3-join`): version 2's data less the 4 CSpineSeg training exams set aside (stage B2, below). It uploads nothing unless both parts planned the same, every case is there, the label sets are the rebuild's (143 label IDs), and B's case list and folds are version 2's less the set-aside exams, no other case moved. Version 1 stays as B2's record; train on version 3, with code version 33 or later.
  - The log prints the cases per dataset and how many were left out. `b_problems.csv` names them; it is patient-level, so keep it on Kaggle.
- **Stage B2:**
  - The log says `B: rotation within 15 degrees; mirroring on axes (0,) only (left-right)`. Any other axis list means the data's voxel order went wrong: stop and report it.
  - It also says how cases are drawn, for example `B: sampling by protocol, power 0.5; loss weights {...}`. The `b-uniform` arm says `power 1`.
  - "Pseudo dice" holds two numbers, bone and disc. At the end, ignore nnU-Net's "Mean Validation Dice": it compares label IDs with classes. `validation/summary_b.json` holds B's own Dice per dataset.
  - **Choosing between arms:** compare them only on `for_selection` in each arm's `fold_0/validation/summary_b.json`, which covers CSpineSeg's expert exams and whole-spine. Before the choice is recorded, run `"b-audit"`, `{}` on CPU, attaching both b-prepare outputs and the training output with the fold's validation (`spinebench/b_audit.py`). It checks the split patient by patient, and scores the fold's CSpineSeg expert exams and whole-spine subjects case by case, with level shifts.
  - **CSpineSeg's labels by region (code version 30, 2026-11-16).** B2's audit found that B, free to read every CSpineSeg background voxel as posterior bone, C1 or any lower body, painted bodies on posterior bone and named CSpineSeg's levels with placeholders (L2, T2 to T5), though it names whole-spine's levels in order. From version 30, B's writer (and the 2D export) splits each CSpineSeg exam's background by height: above the annotated range, background or C1; in its top 20 mm, also posterior elements; inside, background or posterior elements only; in its bottom 10 mm and below, also bodies from T1 down and discs from C7-T1 down. CSpineSeg's bodies may take levels C2 to T4 and its discs C2-C3 to T4-T5, as far as the masks reach (median craniocaudal extent 179 mm, 8 to 9 discs). B's data then has 115 label IDs, not 109: build it in new notebooks, so B2's data (`spinebench-b-prepare-1` and `-2`) stays as B2's record. Before any training, run `"b-label-check"`, `{}` on CPU, attaching every new b-prepare output: it prints each region's classes and heights on a few exams and whether every voxel keeps its region's rule.
  - **CSpineSeg's levels from TotalSpineSeg (code version 31, 2026-11-16).** With `"tss_levels": True`, b-prepare names each CSpineSeg expert training exam's bodies and discs with TotalSpineSeg's levels, attaching its tool run (`youssufkarake/spinebench-tool-totalspineseg`), on the exams where they are consistent: every piece mostly TotalSpineSeg's structure of the same kind, one level per piece, levels contiguous and head to foot within C2 to T4, each disc between its bodies. The other exams stay level-agnostic, and the dataset line counts both. With code version 31 only 39 of the 414 expert exams passed: CSpineSeg's masks often join neighbouring bodies into one piece, which then holds two or three levels. **From code version 33 (supervisor's review, 2026-11-16),** a body piece that holds several of TotalSpineSeg's levels is cut between them, each voxel to the nearest, but only where CSpineSeg's own disc of that level lies between the two bodies, so a cut never splits one body; a level holding less than a quarter of the piece's largest is spill and joins the nearest body. CSpineSeg's range is C2 to T8 (discs to T8-T9; 143 label IDs), as TotalSpineSeg puts the lowest annotated body at T5 to T7 in 68 of the 414 expert exams, and an exam whose bodies reach below T8 (one reaches T10) stays level-agnostic. A diagnostic of the rule on all 414 (`hatemmadi/spinebench-tss-levels-diagnose`, counts only) found 249 consistent, the top body C2 in every one. Per-level labels count in their plain label's Dice (label_sets.json's `"group"`), so the loss keeps two CSpineSeg Dice terms. Two arms train side by side on that one dataset: `"b"` reads the levels; `"b-agnostic"` reads them as plain body and disc (`label_sets_agnostic.json`), the fix without TotalSpineSeg. **From code version 35 (supervisor's review, 2026-11-17),** b-prepare sets aside the CSpineSeg training exams whose masks reach below the range (`multidataset.beyond_cspineseg_range`): counted head first from C2-C3, more than 14 discs, or a body under the 14th. A diagnostic on all 1,178 training exams (`hatemmadi/spinebench-cspineseg-reach`, counts only) found 4: 1 expert exam, which reaches T10, and 3 silver; on the 414 expert exams the count agrees with TotalSpineSeg's levels on every one. A set-aside exam is not written, and its `case_id_mapping.json` entry has split `"excluded"` and the reason; folds are dealt before that, so no other case's fold or case ID moves. B's data then holds 1,707 training cases, and every stage that reads B's training cases (export-2d, the in-domain data's `folds_from_b`, b-audit) leaves them out. Baseline 4's data (`"naive": True`) sets them aside too: `spinebench-naive-prepare-1` and `-2`, version 2. Check the new parts with `"b-label-check"` from code version 32: it reads the annotated range from the per-level pieces too, and prints the levels of each exam it checks, which must run unbroken head to foot (version 31's check finds no body or disc on such exams). The fixed fold 0: `"nnunet-train"`, `{"dataset_id": 201, "trainer": ("b", "b-agnostic"), "folds": (0,)}`, attaching `spinebench-b-data`'s version 3, and the B2 report's checks choose between them. B then learns CSpineSeg's levels partly from TotalSpineSeg: a level comparison with TotalSpineSeg must say so (plan, Section 5.3). The 2D export keeps CSpineSeg level-agnostic, with the background by region: the 3D gate, dropped on 2026-11-17, was to compare CSpineSeg's Dice without levels and whole-spine's own levels.
  - **In-domain models on B's split** (supervisor's review, 2026-11-16): nnU-Net on B's own CSpineSeg exams and folds, to set against B with the same scoring.
    - Data, on CPU with internet on, attaching the code, `duke-cspineseg-private` and `spinebench-b-data` (for B's folds): `"nnunet-prepare"` with `{"subset": "development", "dataset_id": 111, "folds_from_b": True}` (gold-only), then `{"subset": "development+silver", "dataset_id": 112, "folds_from_b": True}` (gold and silver), in two notebooks.
    - Training, on GPU T4 x2, attaching the code and both data notebooks: `"nnunet-train"` with `{"dataset_id": (111, 112), "folds": (0,)}`, one model per T4. Continue each session in a new notebook with `"resume": True` (Section 4). Never use the spine-generic or neck-positions numbers for any choice: those are B's tests (plan, Section 5.1).
    - Scoring, on CPU: `"b-audit"` with `{"trainers": ("b", "b-agnostic"), "indomain": (111, 112)}`, attaching B's b-prepare outputs and fold-0 training output, both data notebooks and the last training session's notebook. Each in-domain model is scored on fold 0's CSpineSeg expert exams with the score stage's Dice, B's "extent", and paired with each of B's arms exam by exam. Before B's fold 0 exists, `{"trainers": (), "indomain": (111, 112)}` scores the in-domain models alone; attach b-prepare's part 1 for B's case mapping.
  - Like every model, B trains for 250 epochs and resumes from its last checkpoint: from code version 25 B saves one every epoch, every 10 before. On two T4s, both arms at once, an epoch takes about 7.2 minutes, so a full B training takes three sessions, about 30 GPU-hours, and its validation can spill into a short fourth: B2's took 2.5 hours.
  - **A validation cut by the time budget after every case was exported** (code version 38, 2026-11-21): when a session's time runs out while B's summary is being computed, `validation/` holds every case's mask but no `summary_b.json`. Run `"b-summary"`, `{}` on CPU, attaching the code, `spinebench-b-data` and the training notebook. It copies the training output into its own, as a resumed session would, and writes each missing summary as the trainer does, with the arm's own label sets; later stages attach its output as the last session's. It takes no GPU time, where `nnunet-train` with `--val` would export all 338 cases again on a GPU. An arm with a case missing is left for that.
  - **The validation after training** exports each case one class at a time, at most two cases at once and, from code version 22, none waiting (`spinebench/nnunet_export.py`). nnU-Net's own export holds all 73 of B's classes in float64, 8.8 GB for one whole-spine case, for up to ten cases at once. It ran B's GPU smoke test out of memory on 2026-11-13 (exit code -9). The segmentations are the same as nnU-Net's, except where two classes tie at float16 precision: a few voxels in a million in the tests. Use code version 22 or later for every B training and prediction run. Two validations side by side can still run out of Kaggle's shared memory, which carries each case's prediction to its export: on 2026-11-15, B2's `b` arm failed this way (`RuntimeError: unable to allocate shared memory`) at its 339th of 340 cases, while both arms exported the same large cases. The stage starts a failed run again, up to twice, and alone it passed; but the rerun repeats the whole validation, about an hour of GPU.
  - **B's loss on the GPU:** from code version 22, B's Dice builds no array per label (`spinebench/marginal.py`), and nnU-Net runs with PyTorch's `expandable_segments`. With version 21, both arms of B2's first try ran out of a T4's memory at the first step: whole-spine and spine-generic have 48 labels each, and two such samples in one batch needed several 648 MiB arrays. On a CPU, the loss's peak at B's patch fell from 6.9 to 5.2 GB.
- **Stage B3:** it predicts through the same export, `python -m spinebench.nnunet_export` with nnUNetv2_predict's own arguments, two cases at a time.
- **Stage B4:** run it once all five folds of the chosen arm have finished. It copies each fold's validation predictions under their dataset's names.
- **Stage B5:**
  - Without `frozen` it scores whole-spine only, which model choices may use.
  - `{"frozen": True}` also scores B's tests: level accuracy against spine-generic's disc points (per vendor and site) and neck positions' (per posture). Run it only once nothing about B will change (plan, Section 5.1).
  - A disc point counts for the nearest predicted disc within 5 mm, because SCT puts its points on the disc's posterior edge.
- **Stage B8** (code version 37, 2026-11-21): the zip holds only `plans.json`, `dataset.json`, each fold's network weights and a model card, never the validation folders or the logs. Before zipping, it loads the package as the app does and segments a synthetic volume; the log then says `check passed` and the time on CPU. The card records the voxel order the model trained in, which the app turns each scan into: RAS for B. `"trainer": "spinebench"` with `"dataset_id": 111` or `112` packages an in-domain model; also attach its nnunet-prepare output, so the log's `voxel order of ... test images` line can record CSpineSeg's order.
- **Stages B6 and B7:** stage 10 (`score`) scores them with the other models, as `two-stage` and `naive-pooling`. It also scores B and each fold's predictions, `spinebench-b` and `spinebench-b-fold<k>`.
- **The 2D dataset** (`"export-2d"`, `{}`, Accelerator None) was built for the 2D models, which were dropped on 2026-11-17. Attach the code, B1-p1's notebook and B1's datasets. It writes `spinebench_2d/`: one `.npz` per case under `cases/`, then `index.csv`, `geometry.json`, `label_sets.json`, `splits_final.json` and `README.md`. Smoke test: `{"limit": 2}`, two cases per dataset. The same notebook as B's data uploaded the output as the private dataset [hatemmadi/spinebench-2d](https://www.kaggle.com/datasets/hatemmadi/spinebench-2d); its version 2 holds the export of the data rebuilt with code version 33, and its version 3 that of version 3's 1,707 training cases (code version 35).
- **The token arm** (`"trainer": "b-token"`) is an ablation like the others. To predict the neck-positions images with it, add `"token": "spine-generic"` to `nnunet-predict`.

## 4. Resuming after the 12-hour limit

The tool runs (stage 3) and training (stage 6) stop starting new work after 11 hours and exit normally, so Kaggle saves their output. Continue in a new notebook for each session, named after the first with the session's number (`…-s2`, `…-s3`):

1. give it the first notebook's inputs, plus the previous session's notebook (Add Input, Notebooks, its latest version);
2. for training, add `"resume": True` to `OPTIONS` (code version 25 or later): the session then stops before anything trains if a run would start afresh, because no attached output holds its checkpoint;
3. run it.

B2's second session ran this way on 2026-11-14 (`hatemmadi/spinebench-b-train-f0-s2`). The way first written here, the same notebook with its own output attached, has not been shown to work: B2's try at it stayed queued, with too many inputs (Section 1, Kaggle's limits). Keep the inputs under 50 GB either way.

The stage copies what is done and carries on: tool runs skip finished exams and retry failed ones, and training continues from `checkpoint_latest.pth`. A fold whose training finished but whose validation did not, because the time ran out during it, is validated alone: the log says `validating: … --val` (code version 22 or later; before that, such a fold was skipped as finished).

Attach only the previous session's notebook: it already holds everything before it. If several earlier sessions are attached anyway, training (and `b-summary`) takes each fold whole from the one that got furthest with it: validated, then trained, then the later `checkpoint_latest.pth` epoch. The log names the choice, as in `…/fold_0: from …-s2 (epoch 240), the furthest of the attached outputs (…: epoch 130)` (code version 39 or later). Before version 39, each file came from the first notebook by name, the oldest session, so attaching session 1 beside session 2 sent training back to session 1's epoch. A tool run that ends with a few failed exams can be run again the same way, to retry them. A run that Kaggle itself stops at 12 hours may save nothing, which is why the stages stop at 11.

## 5. The points dataset

The annotators' files go in one private Kaggle dataset, `hatemmadi/cspineseg-level-points`:

1. **It exists** since 2026-11-07, private, with every team member able to add files.
2. **Each annotator uploads,** once they have finished all their exams of a round: a folder `a1/` or `a2/`, holding their `<exam>_a1.mrk.json` (or `_a2`) files and their filled worklist. Use New Version to add files, keeping those already there.
3. **The adjudicator adds** a folder `adj/` with their `<exam>_adj.mrk.json` files, after stage 8.

Folder names do not matter to the stages; file names do.

## 6. If something fails

- **Read the log first:** its last lines name the problem, and stage 3 prints the last part of the failing tool's own output.
- **`Attach ...` messages:** an input the stage needs is missing.
- **`pip` errors:** internet is off, or the phone number is not verified.
- **`The rebuilt manifest's SHA-256 is ...`:** the CSpineSeg copy or False Confidence's files changed. Stop and tell the team; do not run on a different split.
- **`N exams could not be written`** (stage 5): masks nnU-Net cannot take, listed in `nnunet_problems.csv` in the version's output. Stop and tell the team.
- **A tool that ran before now fails as it starts, with an `ImportError` in its output:** one of its dependencies released an incompatible version. Pin that dependency in the tool's install line in `spinebench/tools.py` and upload a new code version. On 2026-10-30, TotalSpineSeg needed kornia pinned at 0.8.2.
- **`failed with exit code -9`:** the system ran out of memory and killed the process. For B's training and prediction, use code version 22 or later. Otherwise report it.
- **`torch.OutOfMemoryError: CUDA out of memory`:** the GPU's memory ran out. For B, use code version 22 or later. Otherwise report it, with the log's last lines.
- **nnU-Net finds no `.nii.gz` files** in an attached dataset's `gt_segmentations` or `imagesTs`: Kaggle stores a dataset's `.nii.gz` files uncompressed, as `.nii`. Use code version 24 or later, which compresses them back.
- **A run at 0 % GPU:** if the 15-minute GPU line reads 0 % twice in a row, the run is stuck. From code version 22 that line also gives the RAM in use, so a session near its memory limit shows before it fails. Cancel it on the website: the running version's Cancel run. A stuck run uses quota until its 12 hours are up. On 2026-11-13 the Kaggle command line could not cancel a run; deleting the notebook did stop it.
- **GPU quota exhausted:** continue on another team member's account. Attach the previous output there as usual; that member needs access to it, so share the notebook with them.
- **Code changes:** after any change to `spinebench/`, the dataset owner uploads a new version:
  ```bash
  kaggle datasets version -p <folder holding spinebench/> -m "<message>" -r zip
  ```
  Then check it is still private, then rerun.

## 7. What was tested before handing over

On 2026-10-30, every stage that does not need annotators' points ran on Kaggle through this notebook, each on two to six exams:
- every stage on CPU;
- each tool, and training two folds side by side, also on GPU T4 x2.

The two points stages need real points, so they have unit tests only. The practice round (stage 8 with `"role": "practice"`) is their first run on Kaggle. Section 8 lists the results.

## 8. Smoke-test results

All runs were private notebooks on Hatem's account, on 2026-10-30, through this notebook: `spinebench-smoke-*` on CPU and `spinebench-gpu-*` on GPU T4 x2. The figures come from their logs.

**Checks and data, on CPU:**

| Stage | Exams | Result | Time |
|---|---|---|---|
| `splits` | all 1,255 | Rebuilt manifest's SHA-256 matches the recorded one | 24 s |
| `geometry` | all 1,255: 491 expert, 764 silver | Every mask has its image's shape; no voxel is more than 0.0046 mm (0.011 voxel) from where the image's header puts it; 9 headers are identical | 3 min |
| `annotation` | the 10 practice exams | One zip, 35 MB, no image missing; the 76 test exams will make about 270 MB | 16 s |
| `nnunet-prepare` | 6 training and 2 test exams | nnU-Net's integrity check passes. Plans: ResEnc-M 3d_fullres, patch 14 × 320 × 320, batch 2, spacing 3.99 × 0.56 × 0.56 mm | 3 min |

**Tools.** Every run wrote masks for every exam. TotalSpineSeg, SPINEPS and `vertebrae_mr` wrote no value outside their full label lists; the other three also label organs, which scoring ignores. Seconds per exam:

| Tool | CPU, 2 exams | GPU T4 |
|---|---|---|
| TotalSpineSeg | still running after 1 h 45 min for 4 exams: use the GPU | 6 exams on both GPUs at once: median 82 s each, 63 to 111 |
| SPINEPS | at most 1,221 | 5 exams on both GPUs at once: median 320 s each, so about one exam per 150 s |
| TotalSegmentator `vertebrae_mr` | at most 108 | at most 46 |
| TotalSegmentator `total_mr` | at most 172 | at most 57 |
| MRSegmentator | at most 221, with `--fast` | 59 after a first exam of 128 |
| VIBESegmentator | at most 263, with one fold | 16 after a first exam of 294 |

A session's first exam also downloads and loads the models. On CPU, MRSegmentator and VIBESegmentator ran their quicker settings; the GPU runs used the real ones.

**Training and prediction:**
- **GPU T4 x2, timing run:** two folds side by side, 3 epochs of 50 iterations.
  - After the first epoch, each fold took 57 to 63 s per epoch, about 1.2 s per iteration. Both GPUs were at 98–100% with 7.9 GB used, and the CPU load was 2 to 5 on 4 CPUs.
  - A 250-iteration epoch therefore takes about 5 minutes: 250 epochs take about 21 hours per fold, and nnU-Net's usual 1,000 about 85.
  - With torch.compile on, nnU-Net's default, one fold's data workers crashed at start-up. With it off, both folds finished.
- **CPU:** training ran end to end, 2 epochs of 2 iterations and then validation, in 44 minutes. Prediction from that fold wrote the 2 test exams' masks, named after their exams, in 31 minutes.

**Tuning and scores, on CPU:**
- **`tune`, TotalSpineSeg on 2 development exams:** chose a margin of 1 mm. This checks the stage only; the real rule comes from the 414 development exams.
- **`score` with `{"role": "development", "allow_untuned": True}`, 2 development exams per tool:** this checks the label maps; the numbers are not results.
  - Where a tool has the structure, body Dice was 0.56 to 0.88 and disc Dice 0.79 to 0.87.
  - `vertebrae_mr` and MRSegmentator have no disc class, so their disc Dice was 0, as the plan expects.
- **`score` on test exams:** it scored TotalSpineSeg's 6 test exams, with the tuning output's margin, and the nnU-Net model's 2 predictions, and wrote the summary. Its metrics were not read, because no test score is read before every tool's rule is fixed.

**What this means for the GPU quota.** Estimates from these few exams; the first real session's log gives the true rate.
- The six tools on 490 exams, with both GPUs: about 21 session-hours for SPINEPS, 6 for TotalSpineSeg and a few each for the others, roughly 40 in all.
- Each nnU-Net model, five folds at 250 epochs: about 63 session-hours.
- The team's four accounts have about 120 session-hours a week. Give SPINEPS and each model's folds to different accounts.

**B, on 2026-11-13 and 14.** Private notebooks on Hatem's account, with code versions 18 to 21:

| Run | Cases | Result | Time |
|---|---|---|---|
| B0 (a), `b-prepare` with `{"limit": 3}` | 12 training, 2 test | The expected dataset line, 109 label IDs, 3 cases left out across the whole datasets | 36 min on CPU, 27 of them unpacking spine-generic |
| B0 (b), two tiny epochs, first try | 6 training, 6 validation | Trained on GPU; the validation then ran out of memory (exit -9) and later hung, so the notebook was deleted. Fixed in code version 21 (stage B2) | 2 h of GPU before it was stopped |
| B0 (b), again, with code version 21 | the same | Passed: all 6 validation masks, the largest case (54 × 819 × 339) included, and `summary_b.json` | 1 h 15 min on CPU: 12 min training, 62 min validation |
| B1, `b-prepare` in two parts | 1,711 training, 106 test | Both parts logged the same dataset line; 109 label IDs, none unwritten, 3 left out. Outputs of 15.29 and 14.58 GB: 29.86 GB together, too much for one notebook's 20 GB | 2 h 23 min and 2 h 24 min on CPU, 35 min of each unpacking |
| B7, the same with `"naive": True` | the same cases | 75 label IDs, none unwritten, 3 left out | 2 h 01 min and 1 h 52 min on CPU |
| `export-2d` with `{"limit": 2}` | 8 training | 284 slices, 16.3 MB | 26 min on CPU, 23 of them unpacking |
| `export-2d` | 1,711 training | 42,141 slices, 1,779 MB, none unwritten | 23 min on CPU, unpacking included |
| B2, first try, code version 21 | fold 0: 1,371 training, 340 validation | Both arms ran out of GPU memory at the first step, in B's Dice; fixed in code version 22 | 24 min of GPU, 17 of them installing nnU-Net and copying B's data |
| B2, session 1, code version 22 | the same | Both arms trained to the 11-hour budget: 89 and 90 epochs at 434 s each. GPUs at 96–100 %, 12.9 and 12.7 GB of their memory in use; RAM 7.8 of 31.3 GB; no error | 11 h of GPU; B's data copied in 3 min |

On GPU, the first try's second tiny epoch took 4.2 s for 2 training and 1 validation iteration. That fits the 1.2 s per iteration measured above, but it is too short to time B: B2's first session gives the real rate.

**Problems the smoke tests found, all fixed in the code:**
1. nnU-Net refused CSpineSeg's masks, whose headers differ from their images' by rounding. Masks now get their image's header (stage 5).
2. Scoring could empty the first or last slice of an output it moved onto another grid. Fixed, and scoring now uses the image's grid.
3. TotalSpineSeg did not start: it needs nnU-Net, which it does not declare, and its dependency auglab needs kornia 0.8.2. Both are pinned.
4. Training did not start: nnU-Net 2.8.1 requires a trainer's constructor to keep nnUNetTrainer's own signature. Fixed.
5. With torch.compile on, a fold could crash at start-up. Compile is off, and a crashed fold restarts from its last checkpoint.
6. 1,000 epochs do not fit the quota, so 250 is the default (stage 6).
