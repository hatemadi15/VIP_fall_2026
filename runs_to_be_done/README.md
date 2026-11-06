# Runs: done, running and to be done

The team's board for every Kaggle run. Check it before starting a run and update it as soon as a run starts or finishes. The [runbook](../docs/kaggle_runbook.md) says how to run a stage; this board says which runs to do, in what order, and who is doing them.

**Last updated:** 2026-11-06, after Youssuf's first batch ([report](../kaggle/VIP_KAGGLE_RESULTS.md)); handoffs added for every run in "Ready now".

## How to use it

1. **Pick a run** from "Ready now". The suggested owner is only a suggestion: write your own name over it.
2. **Start it from its handoff:** each run ID in "Ready now" links to a sheet in [handoffs/](handoffs/README.md) with everything needed to start it cold: what to attach, the two lines to type, the settings, and what the log should say.
3. **Report back** as [REPORTING.md](REPORTING.md) says:
   - when you start, move the row to "Running now", with the date and the notebook (`owner/slug`, version);
   - when it finishes, move it to "Done" with one line of result: counts, times and checks, never a test score or a patient ID;
   - for anything longer, add a report in [reports/](reports/README.md) from the [template](report_template.md);
   - if the log says `N exams left` or a fold stopped at the time budget, put the continuation under "Running now" or "Ready now".
4. **Share what others attach.** A run that attaches another person's notebook output needs that notebook shared with its runner (Kaggle: the notebook's Share button). The "Attach" column says whose output it is.

**Rules for every run:**
- **Code:** attach `hatemmadi/spinebench-code` version 16 or later; B's stages exist only from version 15.
- **Quota:** an account has about 30 GPU-hours a week and runs at most two GPU sessions at once. CPU runs (Accelerator: None) cost no quota.
- **No early test scores:** a run that reads test scores is started only when this board puts it under "Ready now". That means stage 10 (`score`) on the test exams, and `score-external` with `{"frozen": True}` (plan, Section 5.1).
- **Unexpected labels:** if a tool's log shows a label value not in its map, other than `main:101` for SPINEPS (below), stop and report it.

## Running now

| ID | Run | Who | Started | Notebook | Expect |
|---|---|---|---|---|---|
| A3-spineps-2 | SPINEPS tool run, second session: the 236 exams left | Youssuf | 2026-11-06 | `youssufkarake/spinebench-tool-spineps`, version 2 | About 10.5 GPU-hours. The log should start with `resuming: copied … files` and end with no exams left. `main:101` will show again; it is known, so do not stop for it |

## Ready now

Nothing here waits on another run. GPU runs use T4 x2.

**A: the internal benchmark (none of these waits on SPINEPS)**

| ID | Run | Accelerator | `STAGE`, `OPTIONS` | Attach, besides the code | GPU-h | Suggested owner |
|---|---|---|---|---|---|---|
| [A3-vertebrae_mr](handoffs/A3-tools.md) | TotalSegmentator `vertebrae_mr` tool run | GPU | `"tool"`, `{"tool": "totalsegmentator-vertebrae_mr"}` | CSpineSeg | ~3 | Hadi |
| [A3-total_mr](handoffs/A3-tools.md) | TotalSegmentator `total_mr` tool run | GPU | `"tool"`, `{"tool": "totalsegmentator-total_mr"}` | CSpineSeg | ~4 | Hadi |
| [A3-mrsegmentator](handoffs/A3-tools.md) | MRSegmentator tool run | GPU | `"tool"`, `{"tool": "mrsegmentator"}` | CSpineSeg | ~4 | Hadi |
| [A3-vibesegmentator](handoffs/A3-tools.md) | VIBESegmentator tool run | GPU | `"tool"`, `{"tool": "vibesegmentator"}` | CSpineSeg | ~1 | Hadi |
| [A4-tss](handoffs/A4-tss.md) | TotalSpineSeg's body rule, tuned on development exams | None | `"tune"`, `{"tool": "totalspineseg"}` | CSpineSeg; TotalSpineSeg run (`youssufkarake/spinebench-tool-totalspineseg`) | 0 | Youssuf |
| [A6-mix-f01](handoffs/A6-train-f01.md) | M_mix training, folds 0 and 1 (the non-inferiority comparator) | GPU | `"nnunet-train"`, `{"dataset_id": 102, "folds": (0, 1)}` | CSpineSeg; mix data (`youssufkarake/spinebench-prepare-mix`); in session 2, also this notebook's output | ~22, two sessions | Fawzi |
| [A6-gold-f01](handoffs/A6-train-f01.md) | M_gold training, folds 0 and 1 | GPU | `"nnunet-train"`, `{"dataset_id": 101, "folds": (0, 1)}` | CSpineSeg; gold data (`youssufkarake/spinebench-prepare-gold`); in session 2, also this notebook's output | ~22, two sessions | Ranim |

The four tools are about 12 GPU-hours together, two at a time on one account. Youssuf shares `spinebench-prepare-mix` with Fawzi and `spinebench-prepare-gold` with Ranim before their training can start.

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
| A4-spineps | SPINEPS's endplate option, tuned on development exams | A3-spineps-2, and Hatem's decision on SPINEPS's label 101 | `"tune"`, `{"tool": "spineps"}`, attaching SPINEPS's version 2 output, which holds all 490 exams |
| A4-total_mr | `total_mr`'s body rule | A3-total_mr | `"tune"`, `{"tool": "totalsegmentator-total_mr"}`, CPU, attaching its tool run |
| A4-mrsegmentator | MRSegmentator's body rule | A3-mrsegmentator | `"tune"`, `{"tool": "mrsegmentator"}`, CPU, attaching its tool run and TotalSpineSeg's, whose canal it borrows |
| A4-vertebrae_mr | `vertebrae_mr`'s body rule | A3-vertebrae_mr | `"tune"`, `{"tool": "totalsegmentator-vertebrae_mr"}`, CPU, attaching its tool run and TotalSpineSeg's, whose canal it borrows |
| A2-annotation | Image bundles for the two annotators (practice and test exams) | Hatem choosing the two annotators | `"annotation"`, `{"annotators": ("<initials>", "<initials>"), "roles": ("practice", "test")}`, CPU |
| A8-points | Level points: the practice round on 10 exams, then the 76 test exams, review, adjudication and final points | A2, the IRB determination and every annotator's MIDRC account | Annotators in 3D Slicer, then stages 8 and 9 |
| A6-mix-f234, A6-gold-f234 | The other three folds of each model | A6-mix-f01 and A6-gold-f01 | Folds `(2, 3)` (two sessions), then `(4,)`, same options |
| A7-mix, A7-gold | Test predictions of M_mix and M_gold | Their training | `"nnunet-predict"`, `{"dataset_id": 102 or 101, "folds": (0, 1)}` first, all five when done |
| A10-dev | Secondary table: tools on the development exams, Dice only | Every tool run and its tuning | `"score"`, `{"role": "development"}`, CPU |
| A10-test | The headline scores on the 76 test exams | Everything in A, the final points, and A frozen (plan, Section 5.8) | `"score"`, `{}`, CPU |
| B2-ablation | B's first training: fold 0 of `b` and of `b-uniform`, side by side | B1-p1 and B1-p2 | `"nnunet-train"`, `{"dataset_id": 201, "trainer": ("b", "b-uniform"), "folds": (0,)}`, two sessions, ~22 GPU-h |
| B3-folds | The chosen arm's other folds | B2's choice, judged on `for_selection` only (runbook, stage B2) | `{"dataset_id": 201, "trainer": "<arm>", "folds": (1, 2)}`, then `(3, 4)` |
| B-ablations | Fold 0 of `b-perdataset`, `b-equalweights`, `b-token` | B2 | As B2, two arms per session |
| B7-train | Baseline 4's training, fold 0 | B7-p1 and B7-p2 | `"nnunet-train"`, `{"dataset_id": 202, "trainer": "b", "folds": (0,)}` |
| B6-two-stage | Baseline 3: M_mix's masks with TotalSpineSeg's levels | A7-mix | `"baseline-two-stage"`, `{}`, CPU |
| B4-collect, B5-external | B's out-of-fold predictions, then its whole-spine agreement | B's five final folds | `"b-collect"`, `{}`; `"score-external"`, `{}` |
| B5-frozen | B's level accuracy on spine-generic and neck positions | B final: no choice about B left | `"score-external"`, `{"frozen": True}` |

**Decisions Hatem owes the board:**
- **SPINEPS's label 101:** before A4-spineps. SPINEPS gives that number to a disc it finds above the C2 body. The recommendation is to score it as a disc with no level; it needs a small code change.
- **The two annotators:** before A2.
- **IRB and MIDRC:** the IRB determination and the annotators' MIDRC accounts, before A8.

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
