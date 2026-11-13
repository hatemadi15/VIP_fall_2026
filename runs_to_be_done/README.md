# Runs: done, running and to be done

The team's board for every Kaggle run. "Ready now" lists only runs nobody has taken. The [runbook](../docs/kaggle_runbook.md) explains the stages; each run's start sheet in [handoffs/](handoffs/README.md) says exactly how to start it.

**Last updated:** 2026-11-13.
- **Done:** TotalSpineSeg's and SPINEPS's tool runs and tuning, M_gold folds 2 and 3, and the annotation bundles.
- **Still to do in A:** M_gold has 2 of 5 folds and M_mix 0 of 5. Four of the six tools have not run. The annotation bundles are made (2026-11-13), so three people can start annotating as soon as Hatem shares the notebook that holds them.
- **B:** its smoke test started on 2026-11-13; the combined data comes next.
- **New (2026-11-13):** every teammate has jobs to 11 December (below). Two or three 2D U-Nets are added, plus an optional YOLO26, all on one shared ~2–3 GB 2D export of B's data. Every run reports the same metrics: [METRICS.md](METRICS.md).

## Ready now: this week's jobs

Each run has an owner for this week, from the plan to 11 December below. Start yours, move its row to "Running now" with the date and your notebook, and commit. If you cannot, say so on the team chat, and whoever is free takes it. Click a run's ID for its start sheet.

| ID | What | Runs on | Needs first | Who |
|---|---|---|---|---|
| [A6-gold-f01](handoffs/A6-train-f01.md) | M_gold training, folds 0 and 1 | GPU, ~22 h, two sessions | `spinebench-prepare-gold`, shared with the team | Youssuf |
| [A6-mix-f01](handoffs/A6-train-f01.md) | M_mix training, folds 0 and 1. M_mix is B's comparator | GPU, ~22 h, two sessions | `spinebench-prepare-mix`, shared with the team | Hadi |
| [A6-mix-f23](handoffs/A6-train-f234.md) | M_mix training, folds 2 and 3 | GPU, ~22 h, two sessions | `spinebench-prepare-mix`, shared with the team | Omar |
| [A6-f4](handoffs/A6-train-f234.md) | Fold 4 of M_gold and of M_mix, one per GPU | GPU, ~22 h, two sessions | Both data notebooks, shared with the team | Fawzi |
| [A3-total_mr](handoffs/A3-tools.md) | TotalSegmentator `total_mr` tool run | GPU, ~4 h | — | Ranim |
| [A3-mrsegmentator](handoffs/A3-tools.md) | MRSegmentator tool run | GPU, ~4 h | — | Ranim |
| [A3-vertebrae_mr](handoffs/A3-tools.md) | TotalSegmentator `vertebrae_mr` tool run | GPU, ~3 h | — | Ranim |
| [A3-vibesegmentator](handoffs/A3-tools.md) | VIBESegmentator tool run | GPU, ~1 h | — | Ranim |
| [B1-p1, B1-p2](handoffs/B-data.md) | B's training data, two halves, one notebook each. The 2D export is cut from it | CPU, 2 to 5 h each (estimate) | B0 passed | Hatem |
| [B7-p1, B7-p2](handoffs/B-data.md) | Baseline 4's training data, two halves | CPU, 2 to 5 h each (estimate) | B0 passed | Hatem |

A GPU run of about 22 hours takes most of an account's weekly quota, so take one per account per week. One account can run two GPU sessions at once, so two tool runs can go side by side.

**Annotation roles** (assigned 2026-11-13; swap if you need to). Follow [A8-points.md](handoffs/A8-points.md). The bundles are in the private notebook `hatemmadi/spinebench-annotation`. Hatem shares it with you (Can view), and you download your own two zips from its Output tab.

| Role | What | Time | Taken by |
|---|---|---|---|
| A8-a1 | Annotator 1: level points on 10 practice exams, then on the 76 test exams | ~1 h, then 4 to 6 h | Omar |
| A8-a2 | Annotator 2: the same, on your own | ~1 h, then 4 to 6 h | Fawzi |
| A8-adj | Adjudicator: settles where `a1` and `a2` disagree, after the test round | probably 1 to 2 h | Ranim |

## Running now

| ID | Run | Who | Started | Notebook | Expect |
|---|---|---|---|---|---|
| [B0-smoke](handoffs/B0-smoke.md) | B's smoke test: (a) the data step on CPU, then (b) two tiny epochs on GPU | Hatem | 2026-11-13 | `hatemmadi/spinebench-b-smoke-prepare`, version 1 | (a) under an hour; then (b) ~0.5 GPU-h |

## Plan to 11 December, by person

Agreed on 2026-11-13 after an independent review (Fable). The critical path comes first: the remaining reference-model folds, the four tool runs, B's data and first training, and the annotation. The 2D models use what is left. No 2D job starts on an account that still owes a critical-path run that week. Hours are Kaggle GPU-hours, against about 30 per account a week.

| Person | Week 1 (13–20 Nov) | Week 2 (20–27 Nov) | Week 3 (27 Nov–4 Dec) | Week 4 (4–11 Dec) |
|---|---|---|---|---|
| Hatem | B0 smoke test (running); B1 and B7 data (CPU). Claude writes the 2D export and training code | B2-ablation (~22 h) | `b-token` ablation (~22 h) | Freeze A; A10-test |
| Youssuf | A6-gold-f01 (~22 h) | A7 predictions of both models (~6 h, estimate); B7-train (~22 h) | Reserve for reruns | Buffer |
| Hadi | A6-mix-f01 (~22 h) | 2D U-Net, ResNet-34 encoder, fold 0 (~6–8 h) | B3 folds 1 and 2 (~22 h) | Buffer |
| Omar | A6-mix-f23 (~22 h); annotator `a1` | 2D U-Nets, EfficientNet-B3 and MobileNetV3 encoders, fold 0 (~12 h) | B3 folds 3 and 4 (~22 h) | Buffer |
| Fawzi | A6-f4 (~22 h); annotator `a2` | `b-perdataset` and `b-equalweights` ablations (~22 h) | YOLO26, optional (6 h at most) | Buffer |
| Ranim | The four A3 tool runs (~12 h) and their A4 tunings (CPU) | The 2D export (CPU); adjudicator `adj` | Scoring the 2D models on development folds (CPU) | A10-dev |

**The new models, and why only these:**
- **2D U-Nets** with ResNet-34, EfficientNet-B3 and MobileNetV3 encoders (segmentation_models_pytorch, MIT licence). They train with B's own marginal loss, which already works on 2D slices, so they show the loss works beyond nnU-Net and give a 2D-against-3D comparison. ResNet-34 is the paper's row; the other two go to the supplement at most.
- **YOLO26**, optional: Ultralytics' 2026 model family, which includes instance segmentation ([launch](https://www.ultralytics.com/news/ultralytics-redefines-state-of-the-art-vision-ai-with-yolo26), [GitHub](https://github.com/ultralytics/yolo26)). It cannot learn from labels that leave levels unnamed, so it trains on whole-spine and spine-generic only, as a level detector on mid-sagittal slices. Its code is AGPL-3.0, so it runs in its own notebook and never enters this repository.
- **Not run:** EfficientNet, ResNet or MobileNet as classifiers without a decoder (they cannot segment), and a separate "CNN" (nnU-Net already is one).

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
- **Metrics:** every run is scored by the `score` stage with the protocol in [METRICS.md](METRICS.md). Never report voxel accuracy or voxel specificity.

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
| 2D-export | One shared ~2–3 GB dataset of 2D sagittal slices at 1 mm, cut from B's data: training cases only, B's label IDs and folds | B1, and the export code (Claude is writing it) | New stage `export-2d`, CPU; teammates attach its output |
| 2D-resnet34 | 2D U-Net, ResNet-34 encoder, fold 0, B's marginal loss | 2D-export and the 2D training code | ~6–8 GPU-h |
| 2D-effnet-b3, 2D-mobilenetv3 | The same with EfficientNet-B3 and MobileNetV3 encoders | 2D-export and the 2D training code | ~12 GPU-h together |
| YOLO26-levels | Optional: YOLO26 as a level detector on mid-sagittal slices, trained on whole-spine and spine-generic only | 2D-export | 6 GPU-h at most; its own notebook, AGPL code kept out of the repository |
| 2D-score | 2D predictions stacked into volumes, then scored on development folds | The 2D runs, and a `predict-2d` stage | CPU |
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
