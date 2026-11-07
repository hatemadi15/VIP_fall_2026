# Runs: done, running and to be done

The team's board for every Kaggle run. Check it before starting a run and update it as soon as a run starts or finishes. The [runbook](../docs/kaggle_runbook.md) says how to run a stage; this board says which runs to do, in what order, and who is doing them.

**Last updated:** 2026-11-07, after Youssuf's SPINEPS and TotalSpineSeg-tuning runs ([his report](reports/done_report.md), [review](reports/2026-11-07_A3-spineps-2_review.md)). SPINEPS's labels are mapped, A4-spineps is ready, and folds 2 to 4 of both CSpineSeg models can start now. The annotation bundles are ready to make, for annotators `a1` and `a2`: any two team members.

## Pick up a run

Every run here can start today. Click its ID for its start sheet, then move its row to "Running now".

| ID | What | Runs on | Before you start | Suggested owner |
|---|---|---|---|---|
| [A4-spineps](handoffs/A4-spineps.md) | SPINEPS's endplate rule, on development exams | CPU, under 1 h | Code version 17 | Youssuf |
| [A2-annotation](handoffs/A2-annotation.md) | The annotation bundles, for annotators `a1` and `a2` | CPU, a few minutes | — | Anyone |
| [A3-total_mr](handoffs/A3-tools.md), [A3-mrsegmentator](handoffs/A3-tools.md) | Two tool runs, side by side | GPU, ~4 h each | — | Hadi |
| [A3-vertebrae_mr](handoffs/A3-tools.md), [A3-vibesegmentator](handoffs/A3-tools.md) | Two more tool runs, once the first two finish | GPU, ~3 h and ~1 h | — | Hadi |
| [A6-mix-f01](handoffs/A6-train-f01.md) | M_mix, folds 0 and 1 | GPU, ~22 h, two sessions | Youssuf shares `spinebench-prepare-mix` | Fawzi |
| [A6-gold-f01](handoffs/A6-train-f01.md) | M_gold, folds 0 and 1 | GPU, ~22 h, two sessions | Youssuf shares `spinebench-prepare-gold` | Ranim |
| [A6-mix-f23](handoffs/A6-train-f234.md) | M_mix, folds 2 and 3 | GPU, ~22 h, two sessions | Youssuf shares `spinebench-prepare-mix`; code version 17 | Omar |
| [A6-gold-f23](handoffs/A6-train-f234.md) | M_gold, folds 2 and 3 | GPU, ~22 h, two sessions | Code version 17; his own data notebook | Youssuf |
| [A6-f4](handoffs/A6-train-f234.md) | Fold 4 of both models, side by side | GPU, ~22 h, two sessions | Youssuf shares both data notebooks; code version 17 | Hadi, after the tools, on next week's quota |
| [B0-smoke](handoffs/B0-smoke.md) | B's smoke test | CPU, then GPU ~0.5 h | — | Omar |
| [B1-p1, B1-p2](handoffs/B-data.md), [B7-p1, B7-p2](handoffs/B-data.md) | B's and baseline 4's data, two halves each | CPU, 2 to 5 h each (estimate) | B0 passed | Omar |

**Take an annotation role:** three roles, any three different people. Write your name on one, then follow [A8-points.md](handoffs/A8-points.md). They start once A2's bundles exist.

| Role | What | Time | Taken by |
|---|---|---|---|
| A8-a1 | Annotator 1: level points on 10 practice exams, then the 76 test exams | ~1 h, then 4 to 6 h | |
| A8-a2 | Annotator 2: the same, on your own | ~1 h, then 4 to 6 h | |
| A8-adj | Adjudicator: settles where `a1` and `a2` disagree, after the test round | probably 1 to 2 h | |

**Shares to do first (Youssuf):**
- `spinebench-prepare-mix` with Fawzi (`fawziaabed`), Omar (`omarelkaderi9`) and Hadi (`hadihasan`);
- `spinebench-prepare-gold` with Ranim (`ranimtahmoush`) and Hadi (`hadihasan`);
- `spinebench-tune-totalspineseg` with Hatem (`hatemmadi`).

On Kaggle: the notebook's Share button, the Kaggle username, Can view. [handoffs/README.md](handoffs/README.md#sharing-a-notebooks-output) lists everyone's username.

## How to use it

1. **Pick a run** from the list above. The suggested owner is only a suggestion: write your own name over it.
2. **Start it from its handoff:** each run ID links to a sheet in [handoffs/](handoffs/README.md) with everything needed to start it cold: what to attach, the two lines to type, the settings, and what the log should say.
3. **Report back** as [REPORTING.md](REPORTING.md) says:
   - when you start, move the row to "Running now", with the date and the notebook (`owner/slug`, version);
   - when it finishes, move it to "Done" with one line of result: counts, times and checks, never a test score or a patient ID;
   - for anything longer, add a report in [reports/](reports/README.md) from the [template](report_template.md);
   - if the log says `N exams left` or a fold stopped at the time budget, put the continuation under "Running now" or "Ready now".
4. **Share what others attach.** A run that attaches another person's notebook output needs that notebook shared with its runner (Kaggle: the notebook's Share button). The "Attach" column says whose output it is.

**Rules for every run:**
- **Code:** attach the latest `hatemmadi/spinebench-code`, version 17 or later. Runs already started on version 16 can finish on it, but A4-spineps, A6-mix-f23, A6-gold-f23, A6-f4 and every prediction need 17.
- **Quota:** an account has about 30 GPU-hours a week and runs at most two GPU sessions at once. CPU runs (Accelerator: None) cost no quota.
- **One notebook per fold:** never train the same fold of a model in two notebooks. Folds of one model may train in different notebooks at once; prediction merges them.
- **No early test scores:** a run that reads test scores is started only when this board puts it under "Ready now". That means stage 10 (`score`) on the test exams, and `score-external` with `{"frozen": True}` (plan, Section 5.1).
- **Unexpected labels:** if a tool's log shows a label value not in its map, stop and report it. SPINEPS's 101, 225 and 226 are in its map from code version 17.

## Running now

| ID | Run | Who | Started | Notebook | Expect |
|---|---|---|---|---|---|
| — | Nothing reported yet: move your row here when you start | | | | |

## Ready now

Nothing here waits on another run. GPU runs use T4 x2.

**A: the internal benchmark**

| ID | Run | Accelerator | `STAGE`, `OPTIONS` | Attach, besides the code | GPU-h | Suggested owner |
|---|---|---|---|---|---|---|
| [A4-spineps](handoffs/A4-spineps.md) | SPINEPS's endplate option, tuned on development exams | None | `"tune"`, `{"tool": "spineps"}` | CSpineSeg; SPINEPS run (`youssufkarake/spinebench-tool-spineps`, version 2) | 0 | Youssuf |
| [A2-annotation](handoffs/A2-annotation.md) | Image bundles for annotators `a1` and `a2`, practice and test rounds | None | `"annotation"`, `{"annotators": ("a1", "a2"), "roles": ("practice", "test")}` | CSpineSeg | 0 | Anyone |
| [A3-vertebrae_mr](handoffs/A3-tools.md) | TotalSegmentator `vertebrae_mr` tool run | GPU | `"tool"`, `{"tool": "totalsegmentator-vertebrae_mr"}` | CSpineSeg | ~3 | Hadi |
| [A3-total_mr](handoffs/A3-tools.md) | TotalSegmentator `total_mr` tool run | GPU | `"tool"`, `{"tool": "totalsegmentator-total_mr"}` | CSpineSeg | ~4 | Hadi |
| [A3-mrsegmentator](handoffs/A3-tools.md) | MRSegmentator tool run | GPU | `"tool"`, `{"tool": "mrsegmentator"}` | CSpineSeg | ~4 | Hadi |
| [A3-vibesegmentator](handoffs/A3-tools.md) | VIBESegmentator tool run | GPU | `"tool"`, `{"tool": "vibesegmentator"}` | CSpineSeg | ~1 | Hadi |
| [A6-mix-f01](handoffs/A6-train-f01.md) | M_mix training, folds 0 and 1 (the non-inferiority comparator) | GPU | `"nnunet-train"`, `{"dataset_id": 102, "folds": (0, 1)}` | CSpineSeg; mix data (`youssufkarake/spinebench-prepare-mix`); in session 2, also this notebook's output | ~22, two sessions | Fawzi |
| [A6-gold-f01](handoffs/A6-train-f01.md) | M_gold training, folds 0 and 1 | GPU | `"nnunet-train"`, `{"dataset_id": 101, "folds": (0, 1)}` | CSpineSeg; gold data (`youssufkarake/spinebench-prepare-gold`); in session 2, also this notebook's output | ~22, two sessions | Ranim |
| [A6-mix-f23](handoffs/A6-train-f234.md) | M_mix training, folds 2 and 3 | GPU | `"nnunet-train"`, `{"dataset_id": 102, "folds": (2, 3)}` | CSpineSeg; mix data; in session 2, also this notebook's output | ~22, two sessions | Omar |
| [A6-gold-f23](handoffs/A6-train-f234.md) | M_gold training, folds 2 and 3 | GPU | `"nnunet-train"`, `{"dataset_id": 101, "folds": (2, 3)}` | CSpineSeg; gold data; in session 2, also this notebook's output | ~22, two sessions | Youssuf |
| [A6-f4](handoffs/A6-train-f234.md) | Fold 4 of M_gold and of M_mix, one per T4 | GPU | `"nnunet-train"`, `{"dataset_id": (101, 102), "folds": (4,)}` | CSpineSeg; gold and mix data; in session 2, also this notebook's output | ~22, two sessions | Hadi |

The four tools are about 12 GPU-hours together, two at a time on one account.

**B: the paper's model (none of these waits on A)**

| ID | Run | Accelerator | `STAGE`, `OPTIONS` | Attach, besides the code | GPU-h | Suggested owner |
|---|---|---|---|---|---|---|
| [B0-smoke](handoffs/B0-smoke.md) | B's smoke test: (a) a few cases of each dataset, then (b) two tiny epochs | (a) None, (b) GPU | (a) `"b-prepare"`, `{"limit": 3}`; (b) `"nnunet-train"`, `{"dataset_id": 201, "trainer": "b", "smoke": True}` | (a) CSpineSeg, whole-spine, spine-generic, SPIDER, neck positions; (b) (a)'s output | ~0.5 | Omar |
| [B1-p1, B1-p2](handoffs/B-data.md) | B's data, in two parts, one notebook each; start once B0 passes | None | `"b-prepare"`, `{"part": 1, "parts": 2}` and `{"part": 2, "parts": 2}` | As B0 (a) | 0 | Omar |
| [B7-p1, B7-p2](handoffs/B-data.md) | Baseline 4's data (naive pooling), in two parts; start once B0 passes | None | `"b-prepare"`, `{"naive": True, "part": 1, "parts": 2}` and `{"naive": True, "part": 2, "parts": 2}` | As B0 (a) | 0 | Omar |

**B0's checks:**
- (a) logs the cases per dataset, with none or almost none left out.
- (b) logs `B: rotation within 15 degrees; mirroring on axes (0,) only (left-right)` and `B: sampling by protocol, power 0.5`.
- Any other mirroring axes: stop and report. The smoke output is for checking only; never train on it.

## Waiting

| ID | Run | Waits on | Then (stage, options) |
|---|---|---|---|
| A4-total_mr | `total_mr`'s body rule | A3-total_mr | `"tune"`, `{"tool": "totalsegmentator-total_mr"}`, CPU, attaching its tool run |
| A4-mrsegmentator | MRSegmentator's body rule | A3-mrsegmentator | `"tune"`, `{"tool": "mrsegmentator"}`, CPU, attaching its tool run and TotalSpineSeg's, whose canal it borrows |
| A4-vertebrae_mr | `vertebrae_mr`'s body rule | A3-vertebrae_mr | `"tune"`, `{"tool": "totalsegmentator-vertebrae_mr"}`, CPU, attaching its tool run and TotalSpineSeg's, whose canal it borrows |
| A8-a1, A8-a2, A8-adj | The level points, in 3D Slicer ([A8-points.md](handoffs/A8-points.md)) | A2's bundles, and Hatem confirming the approvals | Practice round, then the test round, then adjudication |
| A8-review-practice | Check and compare the practice points | Both practice rounds uploaded | `"points-review"`, `{"annotators": ("a1", "a2"), "role": "practice"}`, CPU |
| A8-review-test | Check and compare the test points, and list what to adjudicate | Both test rounds uploaded | `"points-review"`, `{"annotators": ("a1", "a2")}`, CPU |
| A9-finalize | The final level points | Adjudication uploaded | `"points-finalize"`, `{"annotators": ("a1", "a2")}`, CPU |
| A7-mix, A7-gold | Test predictions of M_mix and M_gold | That model's five folds (A6) | `"nnunet-predict"`, `{"dataset_id": 102 or 101, "folds": (0, 1, 2, 3, 4)}`, GPU, attaching the model's data notebook and all three of its training notebooks ([A6-train-f234.md](handoffs/A6-train-f234.md), last step) |
| A10-dev | Secondary table: tools on the development exams, Dice only | Every tool run and its tuning | `"score"`, `{"role": "development"}`, CPU |
| A10-test | The headline scores on the 76 test exams | Everything in A, the final points, and A frozen (plan, Section 5.8) | `"score"`, `{}`, CPU |
| B2-ablation | B's first training: fold 0 of `b` and of `b-uniform`, side by side | B1-p1 and B1-p2 | `"nnunet-train"`, `{"dataset_id": 201, "trainer": ("b", "b-uniform"), "folds": (0,)}`, two sessions, ~22 GPU-h |
| B3-folds | The chosen arm's other folds | B2's choice, judged on `for_selection` only (runbook, stage B2) | `{"dataset_id": 201, "trainer": "<arm>", "folds": (1, 2)}` and `(3, 4)`, in two notebooks at once |
| B-ablations | Fold 0 of `b-perdataset`, `b-equalweights`, `b-token` | B2 | As B2, two arms per session |
| B7-train | Baseline 4's training, fold 0 | B7-p1 and B7-p2 | `"nnunet-train"`, `{"dataset_id": 202, "trainer": "b", "folds": (0,)}` |
| B6-two-stage | Baseline 3: M_mix's masks with TotalSpineSeg's levels | A7-mix | `"baseline-two-stage"`, `{}`, CPU |
| B4-collect, B5-external | B's out-of-fold predictions, then its whole-spine agreement | B's five final folds | `"b-collect"`, `{}`; `"score-external"`, `{}`, attaching every training notebook of B's folds |
| B5-frozen | B's level accuracy on spine-generic and neck positions | B final: no choice about B left | `"score-external"`, `{"frozen": True}` |

**Owed to the board:**
- **Youssuf:** A4-tss's chosen margin. Add the `best` line and its mean body and disc Dice to its "Done" row; they are development numbers. Then share `spinebench-tune-totalspineseg` with `hatemmadi`.
- **Hatem:**
  - confirm the approvals (IRB, MIDRC access) before the annotators open the images;
  - add Fawzi to the GitHub repository (Settings, Collaborators), so he can update this board.
- **Decided on 2026-11-07:**
  - SPINEPS's 101, 225 and 226 score as discs without a level ([review](reports/2026-11-07_A3-spineps-2_review.md));
  - the annotators are `a1` and `a2`, any two team members, and the adjudicator `adj`, a third. The points go in the private dataset `hatemmadi/cspineseg-level-points`, which every team member can add to.

## Done

| ID | Run | Who | When | Notebook | Result |
|---|---|---|---|---|---|
| A0-smoke | Smoke tests of every stage, CPU and GPU | Hatem | 2026-10-30 | `hatemmadi/spinebench-smoke-*`, `hatemmadi/spinebench-gpu-*` | All stages ran; six problems found and fixed ([runbook](../docs/kaggle_runbook.md), Section 8) |
| A1-splits | Split manifest | Hatem | 2026-10-30 | `hatemmadi/spinebench-cspineseg-splits` | 1,255 exams, 1,232 patients; SHA-256 recorded in the plan, Section 5.1 |
| A1-geometry | Image and mask headers | Hatem | 2026-10-30 | `hatemmadi/spinebench-geometry` | Every mask on its image's grid (within 0.011 of a voxel) |
| A3-tss | TotalSpineSeg tool run | Youssuf | 2026-11-05 | `youssufkarake/spinebench-tool-totalspineseg`, version 1 | 490 of 490 exams, none failed; median 81 s per exam; no unknown labels |
| A3-spineps-1 | SPINEPS tool run, first session | Youssuf | 2026-11-05 | `youssufkarake/spinebench-tool-spineps`, version 1 | 254 of 490 exams, none failed; stopped at 11 hours as designed; label 101 not in the map (a disc above C2's body) |
| A5-gold | nnU-Net data, gold (dataset 101) | Youssuf | 2026-11-05 | `youssufkarake/spinebench-prepare-gold`, version 1 | 332 training exams (all expert) and 76 test exams; integrity check passed; 4.37 GB |
| A5-mix | nnU-Net data, mixed (dataset 102) | Youssuf | 2026-11-05 | `youssufkarake/spinebench-prepare-mix`, version 1 | 914 training exams (365 expert) and 76 test exams; integrity check passed; 11.56 GB |
| A3-spineps-2 | SPINEPS tool run, second session | Youssuf | 2026-11-06 | `youssufkarake/spinebench-tool-spineps`, version 2 | 490 of 490 exams, none failed, none left (236 this session, in 610.7 min); median 311 s per exam; 69.48 MB. Labels 101, 225 and 226 were not in the map; mapped in code version 17 ([review](reports/2026-11-07_A3-spineps-2_review.md)) |
| A4-tss | TotalSpineSeg's body rule, tuned on development exams | Youssuf | 2026-11-06 | `youssufkarake/spinebench-tune-totalspineseg`, version 1 | Ran in 19 minutes on CPU; 307.73 kB saved ([report](reports/done_report.md)). Chosen margin: not on the board yet |
