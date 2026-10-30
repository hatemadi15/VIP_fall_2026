# Running the CSpineSeg work on Kaggle

**For:** whoever runs the plan's computing steps. Everything runs on Kaggle, in one private notebook, `kaggle/spinebench_on_kaggle.ipynb`, with one **stage** per run. The only step off Kaggle is annotation in 3D Slicer ([protocol](level_point_protocol.md)).
**Written:** 2026-10-30. The stages are in `spinebench/kaggle.py`; [spinebench.md](spinebench.md) explains the metrics and the commands underneath.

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
  - at most 5 background CPU runs at once per account.

  Spread GPU stages across the team's accounts.

## 2. How to run a stage

1. Open the stage's notebook copy. In the second cell, set `STAGE` and `OPTIONS` to the stage's line in Section 3, for example:
   ```python
   STAGE = "tool"
   OPTIONS = {"tool": "totalspineseg"}
   ```
2. **Inputs** (right panel, Add Input):
   - always both datasets: `duke-cspineseg-private` and `spinebench-code`;
   - plus whatever earlier runs the stage lists: choose Notebooks, then the notebook, then its latest version.
3. **Settings:**
   - Accelerator: None for CPU stages, GPU T4 x2 for GPU stages;
   - Internet: on;
   - Persistence: off.
4. **Run it in the background:** choose Save Version, then Save & Run All (Commit). It keeps running after you close the browser.
5. **Results:** the version's Output tab has the files, and the Logs tab has the printed summary. Every stage prints counts and metrics only, never patient IDs.

## 3. The stages, in order

| # | Stage | Accelerator | Attach, besides the two datasets | `STAGE` and `OPTIONS` | Output |
|---|---|---|---|---|---|
| 1 | Split manifest (optional: every stage rebuilds and checks it) | None | — | `"splits"`, `{}` | `splits/cspineseg_split_manifest.tsv` |
| 2 | Annotation bundles | None | — | `"annotation"`, `{"annotators": ("ha", "rk"), "roles": ("practice", "test")}`, with the two annotators' initials | `annotation/<initials>_<role>.zip` |
| 3 | Tool runs, one notebook each, TotalSpineSeg first | GPU T4 x2 | To resume: this notebook's previous output | `"tool"`, `{"tool": "totalspineseg"}`; then `"spineps"`, `"totalsegmentator-vertebrae_mr"`, `"totalsegmentator-total_mr"`, `"mrsegmentator"`, `"vibesegmentator"` | `predictions/<tool>/` and `run_log.csv` |
| 4 | Body-rule tuning, one per tool except VIBESegmentator | None | That tool's run (stage 3). `vertebrae_mr` and MRSegmentator also need the TotalSpineSeg run, whose canal they borrow | `"tune"`, `{"tool": "totalspineseg"}` | `tuning/<tool>.json` |
| 5 | nnU-Net data, once per model | None | — | `"nnunet-prepare"`, `{"subset": "gold", "dataset_id": 101}`; for M_mix, `{"subset": "mix", "dataset_id": 102}` | `nnUNet_preprocessed/`, `nnUNet_raw/` |
| 6 | nnU-Net training, repeated until every fold reports finished | GPU T4 x2 | Stage 5's run; to resume, also this notebook's previous output | `"nnunet-train"`, `{"dataset_id": 101, "folds": (0, 1)}`; next sessions `(2, 3)`, then `(4,)` | `nnUNet_results/` |
| 7 | nnU-Net test predictions | GPU T4 x2 | Stage 5's and stage 6's runs | `"nnunet-predict"`, `{"dataset_id": 101, "folds": (0, 1, 2, 3, 4)}` | `predictions/nnunet-cspineseggold/` |
| 8 | Points review, after both annotators upload | None | The points dataset (Section 5) | `"points-review"`, `{"annotators": ("ha", "rk")}`; for the practice round add `"role": "practice"` | `points_review/<role>/issues.csv`, `agreement.csv`, `adjudication.csv` |
| 9 | Final points, after adjudication | None | The points dataset, including its `adj/` folder | `"points-finalize"`, `{"annotators": ("ha", "rk")}` | `points_final/`, `points_still_open_test.csv` |
| 10 | Scores | None | Every stage-3, stage-4 and stage-7 run, and stage 9's run | `"score"`, `{}` | `results/<model>/exams.csv`, `points.csv`, `levels.csv` and `results/summary.csv` |

**Notes on each stage:**
- **Stage 2:**
  - Each zip holds the annotator's worklist, the Slicer template and their exams' images (image only, no masks).
  - Download each annotator's two zips from the Output tab and pass them on under the DUA. They go only to a computer the team lead approves.
- **Stage 3:**
  - A run covers the 490 usable expert exams, the 76 test exams first.
  - Check the log for two lines: `label values not in the label map: none`, and the median seconds per exam. Any other value of the first line means a tool wrote labels its map does not know: stop and report it.
  - If a run reports `N exams left`, run it again with its previous output attached.
- **Stage 4:**
  - It fixes the body-only rule on the 414 development exams before any test score is read (plan, Section 5.2). For whole-vertebra tools that is the canal margin, and for SPINEPS whether endplates join the disc.
  - `score` refuses to score these tools without it.
- **Stage 6:**
  - Two folds per T4 x2 session, one per GPU.
  - A session stops at 11 hours, with a checkpoint at most 10 epochs old.
  - The log prints the epochs done and the time per epoch. Use the first session's time per epoch to plan the rest (plan, Section 5.7).
  - For a shorter schedule, add `"base_trainer": "nnUNetTrainer_250epochs"`, and use it for every model alike.
- **Stage 7:**
  - Name the folds that finished.
  - With `"checkpoint": "checkpoint_latest.pth"` it can also predict from an unfinished fold, for a first look only.

## 4. Resuming after the 12-hour limit

The tool runs (stage 3) and training (stage 6) stop starting new work after 11 hours and exit normally, so Kaggle saves their output. To continue:

1. open the same notebook;
2. Add Input, then its own latest version's output;
3. run it again unchanged.

The stage copies what is done and carries on: tool runs skip finished exams, and training continues from `checkpoint_latest.pth`. A run that Kaggle itself stops at 12 hours may save nothing, which is why the stages stop at 11.

## 5. The points dataset

The annotators' files go in one private Kaggle dataset named `cspineseg-level-points`:

1. **Create it once.** One annotator, or the person running stage 8, creates it: Datasets, then New Dataset, then Private. Add the other annotator, the adjudicator and the people running stages 8 to 10 as collaborators.
2. **Each annotator uploads,** once they have finished all their exams: a folder named with their initials, holding their `<exam>_<initials>.mrk.json` files. Use New Version to add files.
3. **The adjudicator adds** a folder `adj/` with their `<exam>_adj.mrk.json` files, after stage 8.

Folder names do not matter to the stages; file names do.

## 6. If something fails

- **Read the log first:** its last lines name the problem, and stage 3 prints the last part of the failing tool's own output.
- **`Attach ...` messages:** an input the stage needs is missing.
- **`pip` errors:** internet is off, or the phone number is not verified.
- **`The rebuilt manifest's SHA-256 is ...`:** the CSpineSeg copy or False Confidence's files changed. Stop and tell the team; do not run on a different split.
- **GPU quota exhausted:** continue on another team member's account. Attach the previous output there as usual; that member needs access to it, so share the notebook with them.
- **Code changes:** after any change to `spinebench/`, the dataset owner uploads a new version:
  ```bash
  kaggle datasets version -p <folder holding spinebench/> -m "<message>" -r zip
  ```
  Then check it is still private, then rerun.

## 7. What was tested before handing over

On 2026-10-30, every stage that does not need annotators' points was run on Kaggle on CPU, on two exams per role, through this notebook. Section 8 lists the results.

## 8. Smoke-test results

(Filled in after the runs.)
