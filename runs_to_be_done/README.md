# Runs: done, running and to be done

The team's board for every Kaggle run. "Ready now" lists only runs nobody has taken. The [runbook](../docs/kaggle_runbook.md) explains the stages; each run's start sheet in [handoffs/](handoffs/README.md) says exactly how to start it.

**Last updated:** 2026-11-17.
- **New today:** Hadi approved the cuts that fit the time and the GPU quota (decisions, below). M_gold and M_mix are dropped, and the in-domain models on B's split take their place. The 2D models are dropped, and the 3D gate with them. The four tool runs and the annotation stay. The team takes B3's folds, B7-train and the tool runs, each from its start sheet. Every model is scored the same way ([METRICS.md](METRICS.md)), AUC and ROC included.
- **Done:** TotalSpineSeg's and SPINEPS's tool runs and tuning, M_gold folds 2 and 3, and the annotation bundles.
- **Still to do in A:**
  - four of the six tools have not run;
  - the annotation can start: Hatem shared the notebook that holds the bundles on 2026-11-14;
  - the in-domain models' test predictions, in place of M_gold's and M_mix's.
- **B:** its smoke test and its four data runs passed on 2026-11-13: B's data and baseline 4's, 1,711 training cases each. The smoke test's first GPU try ran out of memory in nnU-Net's validation; with the fix, code version 21, it passed on CPU. The 2D dataset is built: 1,711 cases, 42,141 slices, 1.8 GB. B2, B's first training, started on 14 November at 00:00 UTC. Its first try ran out of GPU memory at the first step, in B's loss, fixed in code version 22. Its first session then trained both arms for 11 hours, about 90 epochs each at 7.2 minutes an epoch. The second session, from 15:38 UTC, three and a half hours late because Kaggle keeps a GPU run with more than about 50 GB of inputs queued (below), trained `b` to epoch 169 and `b-uniform` to 173. The third, from 02:57 UTC on 15 November, trained both arms to 250 epochs, and the 11-hour budget cut their validation short, so a fourth session ran just the validation. B2 is done: both arms validated all 340 of fold 0's validation cases by 16:45 UTC; their `for_selection` numbers are in the [report](reports/2026-11-15_B2-ablation.md). `b` is chosen provisionally (2026-11-16). The checks found no leakage, but on CSpineSeg B painted bodies on posterior bone and named no level C2 to T1. The fix is in code versions 30 to 33. Both shared datasets were rebuilt with it on 2026-11-17, as their version 2; their version 3, the same day, sets aside the 4 CSpineSeg training exams whose masks reach below T8 (code 35), leaving 1,707 training cases. B3-folds waits until a fold 0 trained on version 3 passes the same checks ([report](reports/2026-11-15_B2-ablation.md)).
- **GPU quota:** Hatem's Kaggle page shows 45 GPU-hours a week; Kaggle's API reported 21, which was wrong. Check your own quota on your Kaggle page before a long run: if it is shorter than the run, the run's last session waits for the next week. A B training takes about 30 GPU-hours, not the 22 first planned: an epoch takes 7.2 minutes on two T4s. B2 used about 36 in all: three sessions of training and a fourth of 2.5 hours for the validation, after a 24-minute first try.
- **Inputs under 50 GB:** a GPU run whose inputs add up to more than about 50 GB stays queued and never starts (runbook, Section 1). B's training does not read CSpineSeg: leave `hatemmadi/duke-cspineseg-private` out of every B training run, since B's data alone takes 37.7 GB as Kaggle stores it. A queued run still holds one of the account's two GPU runs, and only the website can cancel it. Continue each session in a new notebook with `"resume": True` (runbook, Section 4).

## Models: one owner each

**Dropped on 2026-11-17 (Hadi):** the five 2D models, and the 3D gate with them. nnU-Net stays.

| Model | Owner | What it is | Its own runs |
|---|---|---|---|
| [nnU-Net](MODELS.md#nnu-net-hatem) | Hatem | 3D: B, the paper's model, its baselines, and the in-domain models on B's split, the reference models in place of M_gold and M_mix | B's runs, spread over the team (below) |
| [ResNet](MODELS.md#resnet-hadi) | Hadi | 2D U-Net with a ResNet-34 encoder: the paper's 2D row | Dropped on 2026-11-17 |
| [EfficientNet](MODELS.md#efficientnet-omar) | Omar | 2D U-Net with an EfficientNet-B3 encoder | Dropped on 2026-11-17 |
| [MobileNet](MODELS.md#mobilenet-fawzi) | Fawzi | 2D U-Net with a MobileNetV3 encoder | Dropped on 2026-11-17 |
| [CNN](MODELS.md#cnn-ranim) | Ranim | The classic 2D U-Net, trained from scratch | Dropped on 2026-11-17 |
| [YOLO26](MODELS.md#yolo26-youssuf) | Youssuf | YOLO26-seg on whole-spine and spine-generic: discs and vertebrae, named by level | Dropped on 2026-11-17 |

Owning a model meant, until the 2D models were dropped:
- you build it, its training and its prediction code, on the shared 2D dataset;
- you train its fold 0 on your account;
- you write its report and keep its card in [MODELS.md](MODELS.md) up to date;
- you present its row.

Runs may be swapped by agreement. If a run's owner is blocked, Ranim takes over first, then Youssuf.

**The two shared datasets, for everyone to work from.** Both are private Kaggle datasets, made on 2026-11-14 from Hatem's data runs by the notebook `spinebench-b-join`, which uploads from inside Kaggle. Version 2 of each, made on 2026-11-17 by `spinebench-bfix2-join` from the data rebuilt with code 33, holds the fixed CSpineSeg labels. Version 3, made the same day by `spinebench-bfix3-join` from the data rebuilt with code 35, is version 2 less the 4 CSpineSeg training exams set aside under the exclusion criteria (plan, Section 5.1); every other case keeps its case ID and fold. Train on version 3, with code version 33 or later. Version 1 is B2's data, kept as its record. Add Input attaches the latest version; a notebook that already holds an earlier one keeps it until you update it in its input panel. The whole team can read them; attach them with Add Input:
- **B's combined data, preprocessed for nnU-Net: [hatemmadi/spinebench-b-data](https://www.kaggle.com/datasets/hatemmadi/spinebench-b-data).** CSpineSeg, whole-spine, spine-generic and SPIDER in one set with one label scheme: 1,707 training cases in version 3 (1,711 before), and 106 test images in `nnUNet_raw`. Versions 2 and 3 have 143 label IDs: CSpineSeg's background read by region and, on the 249 expert exams where TotalSpineSeg's levels are consistent (of 413 in version 3's training), its bodies and discs named with them ([runbook](../docs/kaggle_runbook.md), stage B2). B1 saved it in two halves, since one notebook saves at most 20 GB; the dataset joins them. Kaggle stored its `.nii.gz` files uncompressed, as `.nii`, so it shows 37.7 GB, and code version 24 or later compresses them back as a stage copies them in. For nnU-Net, and for a 3D run if one is needed. Attach it without CSpineSeg: with it, a GPU run's inputs pass 50 GB and the run never leaves Kaggle's queue.
- **The 2D dataset: [hatemmadi/spinebench-2d](https://www.kaggle.com/datasets/hatemmadi/spinebench-2d).** The same training cases as sagittal slices at 1 mm, with B's label IDs and folds: 1,707 case files, 42,069 slices, 1.78 GB in version 3. CSpineSeg stays level-agnostic in it, with its background read by region. Every 2D model trains on version 3.

## Ready now: this week's jobs

Each run has an owner for this week, from the plan below. Start yours, move its row to "Running now" with the date and your notebook, and commit. If you cannot, say so on the team chat, and whoever is free takes it. Click a run's ID for its start sheet.

| ID | What | Runs on | Needs first | Who |
|---|---|---|---|---|
| [A3-total_mr](handoffs/A3-tools.md) | TotalSegmentator `total_mr` tool run | GPU, ~4 h | — | Ranim |
| [A3-mrsegmentator](handoffs/A3-tools.md) | MRSegmentator tool run | GPU, ~4 h | — | Ranim |
| [A3-vertebrae_mr](handoffs/A3-tools.md) | TotalSegmentator `vertebrae_mr` tool run | GPU, ~3 h | — | Ranim |
| [A3-vibesegmentator](handoffs/A3-tools.md) | VIBESegmentator tool run | GPU, ~1 h | — | Ranim |
| [B7-train](handoffs/B-train.md) | Baseline 4's training, fold 0: naive pooling, dataset 202 | GPU, ~30 h: three sessions | `hatemmadi/spinebench-naive-prepare-1` and `-2`, version 2 of each, shared with Youssuf | Youssuf |
| [B-indomain-112-f12](handoffs/B-train.md#the-in-domain-models-other-folds) | The gold plus silver in-domain model (dataset 112), folds 1 and 2, one per T4 | GPU, ~23 h: two sessions and a short third | `hatemmadi/spinebench-indomain-prepare-112`, shared by Hatem with its runners | Fawzi, this week, before B3 |
| [B-indomain-112-f34](handoffs/B-train.md#the-in-domain-models-other-folds) | The same model, folds 3 and 4 | GPU, ~23 h, as above | As above | Omar, this week, before B3 |

A GPU run of about 30 hours takes an account's weekly quota, so take one per account per week. One account can run two GPU sessions at once, so two tool runs can go side by side.

**Annotation roles** (assigned 2026-11-13; swap if you need to). Follow [A8-points.md](handoffs/A8-points.md). The bundles are in the private notebook `hatemmadi/spinebench-annotation`, shared with Omar, Fawzi and Ranim (Can view) on 2026-11-14, and you download your own two zips from its Output tab.

| Role | What | When | Time | Taken by |
|---|---|---|---|---|
| A8-a1 | Annotator 1: level points on 10 practice exams, then on the 76 test exams | Practice in week 1, test round in week 2 | ~1 h, then 4 to 6 h | Omar |
| A8-a2 | Annotator 2: the same, on your own | As `a1` | ~1 h, then 4 to 6 h | Fawzi |
| A8-adj | Adjudicator: settles where `a1` and `a2` disagree | Week 3, after both test rounds | probably 1 to 2 h | Ranim |

## Running now

| ID | Run | Who | Started | Notebook | Expect |
|---|---|---|---|---|---|
| B-fix-f0, session 1 | Fold 0 of `b` and of `b-agnostic` on version 3, side by side | Hatem | 2026-11-17, 13:22 UTC | `hatemmadi/spinebench-bfix-train-f0`, version 1 | Session 1 stopped at its 8-hour budget at 21:22 UTC: `b` 67 epochs, `b-agnostic` 65, about 7 minutes each. Sessions 2 to 4 from 21 Nov, when the quota resets; done about 22 Nov |

## Plan to 11 December, by person

Agreed on 2026-11-13 after an independent review (Fable), and cut on 2026-11-17 (Hadi) to fit the time and the GPU quota. The critical path comes first:
- the fixed fold 0, then B3's folds;
- the in-domain models;
- the four tool runs;
- the annotation.

Each person's main run is in bold. Hours are Kaggle GPU-hours, against the quota each account's Kaggle page shows: about 30 a week, and 45 for Hatem's. A B training takes about 30.

| Person | Owns | Week 1 (13–20 Nov) | Week 2 (20–27 Nov) | Week 3 (27 Nov–4 Dec) | Week 4 (4–11 Dec) |
|---|---|---|---|---|---|
| Hatem | nnU-Net | B1 and B7 data, the B0 smoke test, the 2D export and both shared datasets (all done). **B2, B's first training (~32 h)**, from 14 Nov. The fixed fold 0's first session (8 h), 17 Nov | **The fixed fold 0 (~24 h more)**, from 21 Nov; b-audit picks the arm; the in-domain models (~21 h of their ~23) | The in-domain models' last hours and their test predictions; **the ablations (~33 h)** | `b-token` if time (~30 h); B4-collect and B5-external; freeze A on 11 Dec; A10-test |
| Youssuf | — | A6-gold-f01 (dropped on 17 Nov); **B7-train (~30 h)**, from 18 Nov | B7-train's last session, if the quota needs it | Buffer | Buffer |
| Hadi | — | A6-mix-f01 (dropped on 17 Nov) | — | — | — |
| Omar | — | A6-mix-f23 (dropped on 17 Nov); the gold plus silver model's folds 3 and 4 (~23 h), from 18 Nov; annotator `a1`, practice round | **B3 folds 3 and 4 (~33 h)**, from about 22 Nov; `a1` test round | B3's last session, if the quota needs it | Buffer |
| Fawzi | — | A6-f4 (dropped on 17 Nov); the gold plus silver model's folds 1 and 2 (~23 h), from 18 Nov; annotator `a2`, practice round | **B3 folds 1 and 2 (~33 h)**, from about 22 Nov; `a2` test round | B3's last session, if the quota needs it | Buffer |
| Ranim | — | **The four A3 tool runs (~12 h)** and their tunings (CPU) | Any tool runs left | Adjudicator `adj` | A10-dev |

- **Buffer weeks** are for reruns.
- **Hatem's account** has 45 GPU-hours a week, reset every Saturday at 00:00 UTC: the fixed fold 0, then the in-domain models, then the ablations, which are dropped if time runs short.

**Why the cuts** (2026-11-17): one account's 30 to 45 GPU-hours a week could not hold every run before 11 December. The in-domain models on B's split are the same two models as M_gold and M_mix, on B's folds and tested on the same 76 exams, but as fold-0 models, not five-fold ensembles. The 2D models had no code yet.

## The 3D fallback: dropped

Dropped on 2026-11-17 with the 2D models (Hadi). Its rule, fixed on 2026-11-13 before any 2D result, is in this file's history.

## How to use the board

1. **Take a run:** move its row from "Ready now" to "Running now", with your name and the date, and commit. When you start it on Kaggle, add the notebook (`owner/slug`, version).
2. **Start it from its sheet:** what to attach, the two lines to type, the settings and what the log should say.
3. **When it finishes**, move it to "Done" with one line of result: counts, times and checks, never a test score or a patient ID. A run that stops at 11 hours goes back to "Running now" for its next session. [REPORTING.md](REPORTING.md) has the details.
4. **Share what others attach:** a run that attaches someone else's notebook output needs that notebook shared with its runner (the notebook's Share button, Can view). The [README](../README.md#the-team-on-kaggle) lists everyone's Kaggle username.

**Rules for every run:**
- **Code:** attach the latest `hatemmadi/spinebench-code`: version 25 or later for B's training and prediction (B2, B3, B7-train, the ablations), 17 or later for the rest.
- **Quota:** an account has up to 30 GPU-hours a week (Hatem's had 21 in the week to 13 November) and runs at most two GPU sessions at once. CPU runs (Accelerator: None) cost no quota.
- **A stuck run:** every 15 minutes a GPU run's log prints each GPU's use. If it reads 0 % twice in a row, the run is stuck: cancel it (the running version's Cancel run) and tell Hatem. A stuck run keeps using quota until its 12 hours are up.
- **One notebook per fold:** never train the same fold of a model in two notebooks. A model's folds may train in different notebooks at once; prediction merges them.
- **No early test scores:** a run that reads test scores starts only when this board lists it under "Ready now". That means stage 10 (`score`) on the test exams, and `score-external` with `{"frozen": True}` (plan, Section 5.1).
- **Unexpected labels:** if a tool's log shows a label value not in its map, stop and report it.
- **Metrics:** every run is scored by the `score` stage with the protocol in [METRICS.md](METRICS.md). Never report voxel accuracy or voxel specificity.

## Waiting

| ID | Run | Who, week | Waits on | Then (stage, options) |
|---|---|---|---|---|
| A4-total_mr | `total_mr`'s body rule | Ranim, 1 | A3-total_mr | `"tune"`, `{"tool": "totalsegmentator-total_mr"}`, CPU, attaching its tool run |
| A4-mrsegmentator | MRSegmentator's body rule | Ranim, 1 | A3-mrsegmentator | `"tune"`, `{"tool": "mrsegmentator"}`, CPU, attaching its tool run and TotalSpineSeg's, whose canal it borrows |
| A4-vertebrae_mr | `vertebrae_mr`'s body rule | Ranim, 1 | A3-vertebrae_mr | `"tune"`, `{"tool": "totalsegmentator-vertebrae_mr"}`, CPU, attaching its tool run and TotalSpineSeg's, whose canal it borrows |
| A8-review-practice | Check and compare the practice points | Anyone, 1 | Both practice rounds uploaded | `"points-review"`, `{"annotators": ("a1", "a2"), "role": "practice"}`, CPU |
| A8-review-test | Check and compare the test points, and list what to adjudicate | Anyone, 2 | Both test rounds uploaded | `"points-review"`, `{"annotators": ("a1", "a2")}`, CPU |
| A9-finalize | The final level points | Anyone, 3 | Adjudication uploaded | `"points-finalize"`, `{"annotators": ("a1", "a2")}`, CPU |
| A7-indomain | The in-domain models' test predictions, in place of M_gold's and M_mix's | Hatem, 3 and 4 | B-indomain-train, then B-indomain-112-f12 and -f34 | `"nnunet-predict"`, `{"dataset_id": 111, "folds": (0,)}`; for 112, `{"dataset_id": 112, "folds": (0,), "name": "nnunet-cspinesegdevsilverbfolds-fold0"}` for the confirmatory test, then `{"dataset_id": 112, "folds": (0, 1, 2, 3, 4)}` once its five folds are done. GPU, attaching the code, the model's data notebook and every training notebook that holds one of its folds |
| B-indomain-train | In-domain nnU-Net on B's own split, fold 0: gold-only (dataset 111) and gold plus silver (112), one per T4. B's comparator with the same scoring ([runbook](../docs/kaggle_runbook.md), stage B2) | Hatem, 2 and 3 | The fixed fold 0's last session (about 22 Nov): the data is done (`hatemmadi/spinebench-indomain-prepare-111` and `-112`) | `"nnunet-train"`, `{"dataset_id": (111, 112), "folds": (0,)}`, attaching the code and both data notebooks; ~23 GPU-h in sessions (runbook, Section 4) |
| B-ablations | Fold 0 of `b-perdataset` and of `b-equalweights`, one per GPU | Hatem, 3; dropped if time runs short (2026-11-16) | Only B's data, [hatemmadi/spinebench-b-data](https://www.kaggle.com/datasets/hatemmadi/spinebench-b-data) (shared), version 3: these arms build on B's default arm, not on B2's choice. Code 33 or later | `"nnunet-train"`, `{"dataset_id": 201, "trainer": ("b-perdataset", "b-equalweights"), "folds": (0,)}`, ~30 GPU-h |
| B-token | Fold 0 of `b-token` | Hatem, 4, if time | After B3, and dropped if time runs short (2026-11-16); B's data, version 3 (code 33 or later) | `"nnunet-train"`, `{"dataset_id": 201, "trainer": "b-token", "folds": (0,)}` |
| [B3-folds](handoffs/B-train.md) | The chosen arm's other folds | Fawzi (folds 1 and 2) and Omar (3 and 4), 2 | A fold 0 trained on B's rebuilt data that passes the [B2 report](reports/2026-11-15_B2-ablation.md)'s checks; then the chosen arm, `b` or `b-agnostic`, is recorded under the decisions. Attach [hatemmadi/spinebench-b-data](https://www.kaggle.com/datasets/hatemmadi/spinebench-b-data), version 3; code 33 or later | `{"dataset_id": 201, "trainer": "<arm>", "folds": (1, 2)}` and `(3, 4)`, on two accounts at once |
| B6-two-stage | Baseline 3: the gold plus silver in-domain model's masks, in place of M_mix's, with TotalSpineSeg's levels | Anyone, 3 | A7-indomain | `"baseline-two-stage"`, `{"masks": "nnunet-cspinesegdevsilverbfolds"}`, CPU, attaching its predictions and TotalSpineSeg's tool run |
| A10-dev | Secondary table: tools on the development exams, Dice only | Ranim, 4 | Every tool run and its tuning | `"score"`, `{"role": "development"}`, CPU |
| A10-test | The headline scores on the 76 test exams | Hatem, 4 | Everything in A, the final points, and A frozen (plan, Section 5.8) | `"score"`, `{}`, CPU |
| B4-collect, B5-external | B's out-of-fold predictions, then its whole-spine agreement | Hatem, after B3 | B's five final folds | `"b-collect"`, `{}`; `"score-external"`, `{}`, attaching every training notebook of B's folds |
| B5-frozen | B's level accuracy on spine-generic and neck positions | Hatem, once B is final | No choice about B left | `"score-external"`, `{"frozen": True}` |

**Owed:**
- **Hatem:**
  - add Fawzi to the GitHub repository (Settings, Collaborators), so Fawzi can update this board.

**Decisions on record:**
- 2026-11-16 (Hadi's review of B2): `b` provisionally. B's CSpineSeg background is read by region and its bodies by level range (code 30). B3 starts only when a fold 0 trained with it passes the B2 report's checks. The order: the fixed fold 0, in-domain models on B's split, B3, then the ablations, dropped if time runs short.
- 2026-11-16 (Hadi's second answer): the level range is C2 to T4, as far as the masks reach. The fixed run's second version takes CSpineSeg's levels from TotalSpineSeg, only on exams where they are consistent; the others stay level-agnostic (code 31, runbook, stage B2). Counting from C2 and a C2 anchor are out: the top body looks like C2 in only half the exams. The 3D gate waits for the fixed fold 0 and a 2D model on the fixed data. The in-domain models run on a teammate's account, as Hadi's quota is used up.
- 2026-11-16 (Hadi's third answer): CSpineSeg's masks often join neighbouring bodies, so only 39 of 414 expert exams passed one level per piece. A body piece holding several of TotalSpineSeg's levels is cut between them, only where CSpineSeg's own disc lies between the two bodies; CSpineSeg's range is C2 to T8, discs to T8-T9; the exam that reaches T10 stays level-agnostic (code 33). B's data and the 2D dataset are rebuilt with it. Hadi also suggested setting the challenging scans aside from training, under the exclusion criteria: which ones is to be confirmed.
- 2026-11-17 (Hadi's fourth answer): the challenging MRIs, such as the exam that reaches T10, are set aside from training under the exclusion criteria (plan, Section 5.1). The rule: a CSpineSeg training mask that reaches below T8, counted in discs from C2-C3. It sets aside 4 of 1,178 training exams (1 expert, 3 silver); every other case keeps its fold (code 35).
- 2026-11-18 (Hadi's sixth answer): the confirmatory test compares B's fold 0 with the gold plus silver in-domain model's fold 0 (plan, Section 5.6). That model's other four folds are then trained too, so it has five folds, as B does.
- 2026-11-17 (Hadi's fifth answer): the cuts, to fit the time and the GPU quota. M_gold and M_mix are dropped: the in-domain models on B's split, gold-only and gold plus silver, take their place as fold-0 models on the same 76 test exams, for A's reference rows and as B's comparator. The four remaining tool runs stay. The 2D models are dropped, and the 3D gate with them. The teammates take B3's folds, B7-train, the tool runs and the annotation; Hatem's account runs the fixed fold 0, the in-domain models and the ablations.
- 2026-11-17 (Hatem; superseded the same day by Hadi's fifth answer): B's remaining GPU runs on Hatem's account.
- **Flag: B learns CSpineSeg's levels partly from TotalSpineSeg** (from 2026-11-16). No claim that B beats TotalSpineSeg on level accuracy without saying so; the paper reports it openly (plan, Section 5.3).
- 2026-11-13: one owner per model ([MODELS.md](MODELS.md)); each owner builds their own. Hatem and Claude do nnU-Net, the shared datasets and the scoring (Hatem).
- 2026-11-13: the 3D gate's rule, fixed before any 2D result exists (Fable review).
- 2026-11-13: AUC and ROC are reported, for level presence ([METRICS.md](METRICS.md); Hatem).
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
| B0-smoke (a) | B's data step on 14 cases | Hatem | 2026-11-13 | `hatemmadi/spinebench-b-smoke-prepare`, version 2 | The dataset line as expected: 12 training and 2 test cases, 109 label IDs, none unwritten. 3 cases left out across the whole datasets. Split check passed. 36 min on CPU, 27 of them unpacking spine-generic. Version 1 stopped while saving the test images, because no test case has labels; fixed in code version 18 |
| B0-smoke (b), first try | Two tiny epochs of B on GPU | Hatem | 2026-11-13 | `hatemmadi/spinebench-b-smoke-train`, version 1 (deleted) | Training passed: both `B:` lines as expected, mirroring on axis (0,) only. nnU-Net's validation then ran out of memory exporting B's 73 classes: exit -9 on a whole-spine case of 54 × 819 × 339 voxels, then an error, then a third try that hung at 0 % GPU. It was deleted after 2 hours to stop it, 11 minutes past Hatem's weekly quota. Fixed in code version 21: `spinebench/nnunet_export.py` exports one class at a time, two cases at once |
| B1-p1, B1-p2 | B's training data, two halves | Hatem | 2026-11-13 | `hatemmadi/spinebench-b-prepare-1` and `-2`, version 1 | Both halves logged the same dataset line: 1,711 training and 106 test cases (CSpineSeg 1,178 and 76, SPIDER 210, spine-generic 267, whole-spine 56, neck positions 30 test), 109 label IDs, none unwritten. 3 cases left out, as in B0. Parts of 856 and 855 cases; outputs of 15.29 and 14.58 GB. 2 h 23 min and 2 h 24 min on CPU, 35 min of each unpacking |
| B7-p1, B7-p2 | Baseline 4's training data, two halves | Hatem | 2026-11-13 | `hatemmadi/spinebench-naive-prepare-1` and `-2`, version 1 | The same cases per dataset as B1, so naive pooling lost none; 75 label IDs, none unwritten; 3 left out. Both halves logged the same line. Parts of 856 and 855 cases. 2 h 01 min and 1 h 52 min on CPU |
| 2D-export, trial | The 2D dataset's build on B0's cases, to test the stage | Hatem | 2026-11-13 | `hatemmadi/spinebench-smoke-export-2d`, version 1 | 8 cases, 2 per dataset; 284 sagittal slices; 16.3 MB; none unwritten. 26 min on CPU, 23 of them unpacking spine-generic |
| B0-smoke (b) | Two tiny epochs of B and the validation, again, with code version 21, on CPU as the GPU quota was used up | Hatem | 2026-11-13 | `hatemmadi/spinebench-b-smoke-train`, version 1 of a new notebook | Passed: both `B:` lines as expected, mirroring on axis (0,) only. The validation wrote all 6 cases' masks, the 54 × 819 × 339 whole-spine case included, with no exit -9, then B's summary line and `fold_0/validation/summary_b.json`; `fold 0: finished`, `done`. 1 h 15 min on CPU: 12 min of training, 62 of validation |
| 2D-export | The shared 2D dataset: all of B's training cases | Hatem | 2026-11-13 | `hatemmadi/spinebench-export-2d`, version 1 | 1,711 cases, as in B1: CSpineSeg 1,178, SPIDER 210, spine-generic 267, whole-spine 56. 42,141 sagittal slices: 17,911, 4,631, 16,742 and 2,857. 1,779 MB, in 1,711 case files and 5 shared files; none unwritten. 23 min on CPU, unpacking included |
| B-join | B1's two halves joined into one output, for a single dataset | Hatem | 2026-11-13 | `hatemmadi/spinebench-b-join`, version 1 | Stopped before copying, as designed: joined, the halves would be 29.86 GB in 6,966 files, over the 20 GB a notebook can save. Version 2 uploaded them instead (B-dataset). 1 min on CPU |
| B-dataset | The two shared datasets | Hatem | 2026-11-14 | `hatemmadi/spinebench-b-join`, version 2 | Uploaded from inside Kaggle with kagglehub, signed in with the notebook's own Kaggle token: nothing downloaded, no clicks. `hatemmadi/spinebench-2d`: 1.78 GB, 2.7 min. `hatemmadi/spinebench-b-data`: the 1,711 cases' 6,966 files joined, 29.86 GB uploaded in 24.6 min, plus a README and B1-p1's own notebook files at its top level. Kaggle stored its 1,817 `.nii.gz` files as `.nii` (37.7 GB in all); code version 24 compresses them back. Both private; the five teammates are readers |
| B2, first try | Fold 0 of `b` and of `b-uniform`, side by side | Hatem | 2026-11-14 | `hatemmadi/spinebench-b-train-f0`, version 1 | Failed at the first training step: both arms ran out of GPU memory in B's Dice, which built an array per label, 48 for whole-spine and spine-generic: 12.2 GiB in use and 2 GiB more held but fragmented, of the T4's 14.6. 0 epochs; 24 min of GPU, 17 of them installing nnU-Net and copying B's data. Fixed in code version 22 |
| B2, session 1 | Fold 0 of `b` and of `b-uniform`, side by side | Hatem | 2026-11-14 | `hatemmadi/spinebench-b-train-f0`, version 2 | Both arms trained until the 11-hour budget: `b` 89 epochs and `b-uniform` 90, at 434 s an epoch. Both T4s at 96–100 %, with 12.9 and 12.7 GB of GPU memory in use; RAM 7.8 of 31.3 GB; no error. B's 30 GB copied in 3 minutes. A checkpoint every 10 epochs, so `b` resumes from epoch 80; session 2 saves every epoch |
| B2, session 2's tries | Session 2, three times | Hatem | 2026-11-14 | `hatemmadi/spinebench-b-train-f0`, version 3; then `…-s2` and `…-s2b`, deleted | None started. Each attached CSpineSeg, B1's two halves and session 1's checkpoints, 55.7 GB of inputs, and stayed queued, the first for three hours, while test runs with 52.4 GB, and the training itself with 33 GB, started within seconds. Version 3 was cancelled on the website, the other two deleted. On the way, a CPU notebook, `hatemmadi/spinebench-b-train-f0-s1-copy`, copied session 1's checkpoints (16 files, 3.26 GB, every size checked); session 2 attaches it. No GPU time but two test runs of about a minute each |
| B2, session 2 | Fold 0 of `b` and of `b-uniform`, side by side | Hatem | 2026-11-14 | `hatemmadi/spinebench-b-train-f0-s2`, version 1 | Resumed from session 1's checkpoints, all 16 files copied, and trained until the 11-hour budget: `b` 89 epochs, from 80 to 169, and `b-uniform` 83, from 90 to 173, at about 440 and 470 s an epoch. Both T4s at 87–100 %, with 12.9 GB of GPU memory each; RAM 6.8–8.5 of 31.3 GB; no error. 11.0 GPU-hours |
| B2, session 3 | Fold 0 of `b` and of `b-uniform`, side by side | Hatem | 2026-11-15 | `hatemmadi/spinebench-b-train-f0-s3`, version 1 | Resumed from session 2's checkpoints, all 18 files copied, and trained both arms to 250 epochs: `b` 81 epochs, from 169, and `b-uniform` 77, from 173, at about 439 and 455 s an epoch, until 12:52 and 12:44 UTC. Their validation, about 12 s a case, was then cut by the 11-hour budget at 13:57, with 327 and 336 of the 340 cases done. RAM up to 16.8 of 31.3 GB; no error. 11.0 GPU-hours |
| B2, session 4 | The validation of both arms | Hatem | 2026-11-15 | `hatemmadi/spinebench-b-train-f0-s4`, version 1 | Copied session 3's 683 files and validated both arms on all 340 cases, with each arm's `summary_b.json`; `b-uniform` finished at 15:41 UTC. `b` failed at its 339th case at 15:28: Kaggle's shared memory ran out while both arms exported the same large cases (`unable to allocate shared memory`). The stage started it again, and alone it validated all 340 cases by 16:45, at about 13 s a case. RAM up to 15.6 of 31.3 GB. 2.5 GPU-hours, about one of them for the rerun ([report](reports/2026-11-15_B2-ablation.md)) |
| B-fix data | B's training data rebuilt with the fixed CSpineSeg labels, two halves | Hatem | 2026-11-16 | `hatemmadi/spinebench-bfix2-prepare-1` and `-2`, version 1 | Code 33. Both halves logged the same dataset line: 1,711 training and 106 test cases, as in B1; 143 label IDs; none unwritten; 3 left out, as in B1. TotalSpineSeg's levels on 249 of the 414 expert exams. The other 165 stay level-agnostic: a disc mostly outside TotalSpineSeg's discs (92), a body mostly outside its vertebrae (38), a piece across levels with no disc between them (16), a body across two levels (8), levels not contiguous (8), a body outside C2 to T8 (2, one of them reaching T10), a disc not between its bodies (1). Parts of 856 and 855 cases; 2 h 24 min and 1 h 37 min on CPU |
| B-fix label check | The rebuilt labels, region by region, on 8 expert and 8 silver CSpineSeg exams | Hatem | 2026-11-16 | `hatemmadi/spinebench-bfix2-label-check`, version 1 | Code 33. Every region keeps its rule on all 16 exams. 6 of the 8 expert exams carry TotalSpineSeg's levels, unbroken from C2 down to T3 or T4; the other 2, and the silver exams, are level-agnostic. Under a minute on CPU |
| 2D-export, rebuilt | The 2D dataset from the rebuilt data | Hatem | 2026-11-16 | `hatemmadi/spinebench-bfix2-export-2d`, version 1 | Code 33. The same 1,711 cases and 42,141 slices as the first export, per dataset too; 1,785.7 MB; none unwritten. 37 min on CPU, unpacking included |
| B-dataset, rebuilt | Version 2 of both shared datasets | Hatem | 2026-11-17 | `hatemmadi/spinebench-bfix2-join`, version 2 | Every check passed before uploading: both halves planned the same; all 1,711 cases (5,133 preprocessed files) and 106 test images; 143 label IDs, 28 of them CSpineSeg's per-level bodies and discs; B's case list and folds the same as version 1's, no case different. `hatemmadi/spinebench-2d`, version 2: uploaded in 2.5 min. `hatemmadi/spinebench-b-data`, version 2: 6,966 files, 32.42 GB, uploaded in 24.4 min. Both private. The notebook's version 1 stopped before uploading: it looked for the preprocessed data under the plans' name instead of nnU-Net's data identifier, `nnUNetPlans_3d_fullres` |
| CSpineSeg reach | How far CSpineSeg's training masks reach, against B's level range | Hatem | 2026-11-17 | `hatemmadi/spinebench-cspineseg-reach`, version 1 | Counts only. Counted head first from C2-C3, where CSpineSeg's annotation starts (TotalSpineSeg names the top annotated disc C2-C3 in 409 of the 414 expert exams), a mask with more than 14 discs, or with 200 or more body voxels under its 14th, reaches below T8: 4 of the 1,178 training exams, 1 of the 414 expert exams, whose lowest body TotalSpineSeg puts at T10, and 3 of the 764 silver. On the 414 expert exams the count agrees with TotalSpineSeg's levels on every one. 2 min of work on CPU |
| B data, version 3 | B's training data rebuilt with code 35, two halves | Hatem | 2026-11-17 | `hatemmadi/spinebench-bfix3-prepare-1` and `-2`, version 1 | Code 35. Both halves logged the same dataset line: 1,707 training and 106 test cases; set aside, the 4 CSpineSeg training exams the diagnostic found (1 expert, 3 silver); 143 label IDs; none unwritten; 3 left out, as in B1. TotalSpineSeg's levels on 249 expert exams, as in version 2; the other 164 stay level-agnostic, for version 2's reasons less the exam that reaches T10. Parts of 854 and 853 cases; 2 h 35 min and 2 h 38 min on CPU |
| B label check, version 3 | The rebuilt labels, region by region, on 8 expert and 8 silver CSpineSeg exams | Hatem | 2026-11-17 | `hatemmadi/spinebench-bfix3-label-check`, version 1 | Code 35. As in version 2: every region keeps its rule on all 16 exams; 6 of the 8 expert exams carry TotalSpineSeg's levels, unbroken from C2 down to T3 or T4; the other 2, and the silver exams, are level-agnostic. Under a minute on CPU |
| 2D-export, version 3 | The 2D dataset from version 3's data | Hatem | 2026-11-17 | `hatemmadi/spinebench-bfix3-export-2d`, version 1 | Code 35. 1,707 cases: CSpineSeg 1,174, SPIDER 210, spine-generic 267, whole-spine 56. 42,069 slices: version 2's less 72 CSpineSeg slices, those of the 4 set-aside exams; the other datasets' unchanged. 1,780.5 MB; none unwritten. 35 min on CPU, unpacking included |
| B-dataset, version 3 | Version 3 of both shared datasets | Hatem | 2026-11-17 | `hatemmadi/spinebench-bfix3-join`, version 1 | Every check passed before uploading: both halves planned the same; all 1,707 cases (5,121 preprocessed files) and 106 test images; 143 label IDs, 28 of them CSpineSeg's per-level bodies and discs; against version 2, only the 4 set-aside exams left, and every other case kept its case ID and fold, none different. 2 of the 4 were in fold 0 and 1 each in folds 2 and 3, so fold 0 has 1,369 training and 338 validation cases (B2's: 1,371 and 340). `hatemmadi/spinebench-2d`, version 3: uploaded in 2.9 min. `hatemmadi/spinebench-b-data`, version 3: 6,950 files, 32.29 GB, uploaded in 39.1 min. Both private |
| B7 data, version 2 | Baseline 4's training data rebuilt with code 35, two halves | Hatem | 2026-11-17 | `hatemmadi/spinebench-naive-prepare-1` and `-2`, version 2 | Code 35. Both halves logged the same dataset line, per dataset B's version 3: 1,707 training and 106 test cases; set aside, the same 4 CSpineSeg exams (1 expert, 3 silver); 75 label IDs; none unwritten; 3 left out. Parts of 854 and 853 cases; 2 h 06 min and 1 h 56 min on CPU. Both private |
| B-indomain data | The in-domain data on B's split: gold-only (dataset 111) and gold plus silver (112) | Hatem | 2026-11-17 | `hatemmadi/spinebench-indomain-prepare-111` and `-112`, version 1 | Code 35, with B's folds from `spinebench-b-data` version 3 (1,174 CSpineSeg exams). 111: 413 expert training exams and 76 test, the set-aside expert exam left out. 112: 1,174 training exams (413 expert, 761 silver) and 76 test, all 4 set-aside exams left out. 14 and 31 min on CPU. Both private |
