# Runs: done, running and to be done

The team's board for every Kaggle run. "Ready now" lists only runs nobody has taken. The [runbook](../docs/kaggle_runbook.md) explains the stages; each run's start sheet in [handoffs/](handoffs/README.md) says exactly how to start it.

**Last updated:** 2026-11-13.
- **Done:** TotalSpineSeg's and SPINEPS's tool runs and tuning, M_gold folds 2 and 3, and the annotation bundles.
- **Still to do in A:** M_gold has 2 of 5 folds and M_mix 0 of 5. Four of the six tools have not run. The annotation bundles are made (2026-11-13), so three people can start annotating as soon as Hatem shares the notebook that holds them.
- **B:** not started.

## Ready now: take one

First come, first served. To take a run, move its row to "Running now" with your name and the date, and commit before you start, so nobody else starts it too. Then follow its start sheet: click its ID. The top rows unblock the most work.

| ID | What | Runs on | Needs first |
|---|---|---|---|
| [B0-smoke](handoffs/B0-smoke.md) | B's smoke test, before any of B's real runs | CPU, then GPU ~0.5 h | — |
| [A6-mix-f01](handoffs/A6-train-f01.md) | M_mix training, folds 0 and 1. M_mix is B's comparator | GPU, ~22 h, two sessions | `spinebench-prepare-mix`, shared with the team |
| [A6-mix-f23](handoffs/A6-train-f234.md) | M_mix training, folds 2 and 3 | GPU, ~22 h, two sessions | `spinebench-prepare-mix`, shared with the team |
| [A6-gold-f01](handoffs/A6-train-f01.md) | M_gold training, folds 0 and 1 | GPU, ~22 h, two sessions | `spinebench-prepare-gold`, shared with the team |
| [A6-f4](handoffs/A6-train-f234.md) | Fold 4 of M_gold and of M_mix, one per GPU | GPU, ~22 h, two sessions | Both data notebooks, shared with the team |
| [A3-total_mr](handoffs/A3-tools.md) | TotalSegmentator `total_mr` tool run | GPU, ~4 h | — |
| [A3-mrsegmentator](handoffs/A3-tools.md) | MRSegmentator tool run | GPU, ~4 h | — |
| [A3-vertebrae_mr](handoffs/A3-tools.md) | TotalSegmentator `vertebrae_mr` tool run | GPU, ~3 h | — |
| [A3-vibesegmentator](handoffs/A3-tools.md) | VIBESegmentator tool run | GPU, ~1 h | — |
| [B1-p1, B1-p2](handoffs/B-data.md) | B's training data, two halves, one notebook each | CPU, 2 to 5 h each (estimate) | B0 passed |
| [B7-p1, B7-p2](handoffs/B-data.md) | Baseline 4's training data, two halves | CPU, 2 to 5 h each (estimate) | B0 passed |

A GPU run of about 22 hours takes most of an account's weekly quota, so take one per account per week. One account can run two GPU sessions at once, so two tool runs can go side by side.

**Annotation roles: open now.** Any three different people: write your name on a role and commit, then follow [A8-points.md](handoffs/A8-points.md). The bundles are in the private notebook `hatemmadi/spinebench-annotation`. Hatem shares it with you (Can view), and you download your own two zips from its Output tab.

| Role | What | Time | Taken by |
|---|---|---|---|
| A8-a1 | Annotator 1: level points on 10 practice exams, then on the 76 test exams | ~1 h, then 4 to 6 h | |
| A8-a2 | Annotator 2: the same, on your own | ~1 h, then 4 to 6 h | |
| A8-adj | Adjudicator: settles where `a1` and `a2` disagree, after the test round | probably 1 to 2 h | |

## Running now

| ID | Run | Who | Started | Notebook | Expect |
|---|---|---|---|---|---|
| — | Nothing reported. If you have started a run, move its row here now | | | | |

## How to use the board

1. **Take a run:** move its row from "Ready now" to "Running now", with your name and the date, and commit. When you start it on Kaggle, add the notebook (`owner/slug`, version).
2. **Start it from its sheet:** what to attach, the two lines to type, the settings and what the log should say.
3. **When it finishes**, move it to "Done" with one line of result: counts, times and checks, never a test score or a patient ID. A run that stops at 11 hours goes back to "Running now" for its next session. [REPORTING.md](REPORTING.md) has the details.
4. **Share what others attach:** a run that attaches someone else's notebook output needs that notebook shared with its runner (the notebook's Share button, Can view). The [README](../README.md#the-team-on-kaggle) lists everyone's Kaggle username.

**Rules for every run:**
- **Code:** attach the latest `hatemmadi/spinebench-code`, version 17 or later.
- **Quota:** an account has about 30 GPU-hours a week and runs at most two GPU sessions at once. CPU runs (Accelerator: None) cost no quota.
- **One notebook per fold:** never train the same fold of a model in two notebooks. A model's folds may train in different notebooks at once; prediction merges them.
- **No early test scores:** a run that reads test scores starts only when this board lists it under "Ready now". That means stage 10 (`score`) on the test exams, and `score-external` with `{"frozen": True}` (plan, Section 5.1).
- **Unexpected labels:** if a tool's log shows a label value not in its map, stop and report it.

## Waiting

| ID | Run | Waits on | Then (stage, options) |
|---|---|---|---|
| A4-total_mr | `total_mr`'s body rule | A3-total_mr | `"tune"`, `{"tool": "totalsegmentator-total_mr"}`, CPU, attaching its tool run |
| A4-mrsegmentator | MRSegmentator's body rule | A3-mrsegmentator | `"tune"`, `{"tool": "mrsegmentator"}`, CPU, attaching its tool run and TotalSpineSeg's, whose canal it borrows |
| A4-vertebrae_mr | `vertebrae_mr`'s body rule | A3-vertebrae_mr | `"tune"`, `{"tool": "totalsegmentator-vertebrae_mr"}`, CPU, attaching its tool run and TotalSpineSeg's, whose canal it borrows |
| A8-review-practice | Check and compare the practice points | Both practice rounds uploaded | `"points-review"`, `{"annotators": ("a1", "a2"), "role": "practice"}`, CPU |
| A8-review-test | Check and compare the test points, and list what to adjudicate | Both test rounds uploaded | `"points-review"`, `{"annotators": ("a1", "a2")}`, CPU |
| A9-finalize | The final level points | Adjudication uploaded | `"points-finalize"`, `{"annotators": ("a1", "a2")}`, CPU |
| A7-mix | M_mix's test predictions | M_mix's five folds: A6-mix-f01, A6-mix-f23, A6-f4 | `"nnunet-predict"`, `{"dataset_id": 102, "folds": (0, 1, 2, 3, 4)}`, GPU, attaching the mix data notebook and the three training notebooks ([A6-train-f234.md](handoffs/A6-train-f234.md), last step) |
| A7-gold | M_gold's test predictions | M_gold's folds 0, 1 and 4: A6-gold-f01, A6-f4. Folds 2 and 3 are done | As A7-mix with `"dataset_id": 101`, attaching the gold data notebook, `youssufkarake/spinebench-train-gold-f23` and the other two training notebooks |
| A10-dev | Secondary table: tools on the development exams, Dice only | Every tool run and its tuning | `"score"`, `{"role": "development"}`, CPU |
| A10-test | The headline scores on the 76 test exams | Everything in A, the final points, and A frozen (plan, Section 5.8) | `"score"`, `{}`, CPU |
| B2-ablation | B's first training: fold 0 of `b` and of `b-uniform`, side by side | B1-p1 and B1-p2 | `"nnunet-train"`, `{"dataset_id": 201, "trainer": ("b", "b-uniform"), "folds": (0,)}`, two sessions, ~22 GPU-h |
| B3-folds | The chosen arm's other folds | B2's choice, judged on `for_selection` only (runbook, stage B2) | `{"dataset_id": 201, "trainer": "<arm>", "folds": (1, 2)}` and `(3, 4)`, in two notebooks at once |
| B-ablations | Fold 0 of `b-perdataset`, `b-equalweights`, `b-token` | B2 | As B2, two arms per session |
| B7-train | Baseline 4's training, fold 0 | B7-p1 and B7-p2 | `"nnunet-train"`, `{"dataset_id": 202, "trainer": "b", "folds": (0,)}` |
| B6-two-stage | Baseline 3: M_mix's masks with TotalSpineSeg's levels | A7-mix | `"baseline-two-stage"`, `{}`, CPU |
| B4-collect, B5-external | B's out-of-fold predictions, then its whole-spine agreement | B's five final folds | `"b-collect"`, `{}`; `"score-external"`, `{}`, attaching every training notebook of B's folds |
| B5-frozen | B's level accuracy on spine-generic and neck positions | B final: no choice about B left | `"score-external"`, `{"frozen": True}` |

**Owed:**
- **Youssuf:** share `spinebench-train-gold-f23` with the team; A7-gold attaches it. On 2026-11-13 it was still not shared with `hatemmadi`: there was no Kaggle share email for it, and Kaggle refused access. Youssuf reports that the data notebooks, `spinebench-prepare-mix` and `spinebench-prepare-gold`, are shared with the team (2026-11-13). If Add Input cannot find one, tell Youssuf.
- **Hatem:**
  - share `hatemmadi/spinebench-annotation`, which holds the annotation bundles, with whoever takes an annotation role, or with the whole team now. On the Kaggle website: Share, then each Kaggle username, Can view. The Kaggle command line cannot share notebooks;
  - add Fawzi to the GitHub repository (Settings, Collaborators), so Fawzi can update this board.

**Decisions on record:**
- 2026-11-12: the IRB and MIDRC approvals are confirmed (Hatem).
- 2026-11-07: SPINEPS's 101, 225 and 226 score as discs without a level ([review](reports/2026-11-07_A3-spineps-2_review.md)).
- 2026-11-07: the annotators are `a1` and `a2`, any two team members, and the adjudicator is `adj`, a third. The points go in the private dataset `hatemmadi/cspineseg-level-points`, which every team member can add to.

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
| A4-tss | TotalSpineSeg's body rule, tuned on development exams | Youssuf | 2026-11-06 | `youssufkarake/spinebench-tune-totalspineseg`, version 1 | Margin 2 mm chosen: mean body Dice 0.773 on 414 development exams (0.772 at 1 mm, 0.762 at 3 mm), inside the -4 to 4 mm range tried; disc Dice 0.750 at every margin. Ran in 19 minutes on CPU; 307.73 kB saved ([report](reports/done_report.md)) |
| A4-spineps | SPINEPS endplate tuning on development exams | Youssuf | 2026-11-08 | `youssufkarake/spinebench-tune-spineps`, version 1 | Endplates join the disc: development disc Dice 0.805, against 0.755 dropping them; body Dice 0.830 either way; 414 exams. Split check passed; 290.13 kB saved ([report](reports/2026-11-08_A4-spineps_A6-gold-f23.md)) |
| A2-annotation | Annotation bundles for annotators `a1` and `a2` | Hatem | 2026-11-13 | `hatemmadi/spinebench-annotation`, version 1 | Four bundles: practice, 10 images each (35 MB); test, 76 images each (293 MB); none missing. Split check passed; ran in about a minute on CPU |
| A6-gold-f23 | M_gold training, folds 2 and 3 | Youssuf | 2026-11-11 | `youssufkarake/spinebench-train-gold-f23`, version 3 | Both folds finished, 250 epochs each, over three sessions. Mean validation Dice 0.879 (fold 2) and 0.866 (fold 3), on development exams; 4.4 GB saved ([report](reports/2026-11-08_A4-spineps_A6-gold-f23.md)) |
