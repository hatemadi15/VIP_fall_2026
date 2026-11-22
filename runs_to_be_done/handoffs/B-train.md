# B3, B7 and the in-domain model: B's other folds, baseline 4, and the gold plus silver model's folds

**What:**
- **B3-folds:** folds 1 to 4 of B's chosen arm, `b` or `b-agnostic`, on B's combined data, version 3. With Hatem's fold 0 they make B's five folds, which B4 and B5 collect (plan, Section 5.3).
- **B7-train:** fold 0 of baseline 4, naive pooling (dataset 202). It has the same cases and folds as B, with every dataset's labels forced onto single classes. Set against B, it shows what B's loss adds.

**Board rows:** B3-folds, folds 1 and 2 and folds 3 and 4, one pair per person; B7-train; B-indomain-112-f12 and -f34 ([below](#the-in-domain-models-other-folds)).
**Accelerator:** GPU T4 x2. B3 trains its two folds side by side, one per GPU. B7-train trains one fold, on one GPU.
**Time:** 250 epochs of about 7 minutes: about 30 GPU-hours, in three 11-hour sessions, the last one shorter. At the end each fold validates on its own validation cases, about 340, in about 1.2 hours.
**Quota:** about 33 GPU-hours, more than the 30 that most accounts get in a week, so the last session may wait for the next week. Check what is left on your Kaggle settings page before each session. If less than 11 hours are left, add `"hours"` to `OPTIONS`, set to what is left less half an hour, for example `"hours": 6.5`. The session then stops and saves its output before the quota runs out.
**Start:** B7-train at any time. B3 now: the arm, `b`, was recorded on 22 November.

## Session 1

Follow the [common steps](README.md#every-run-step-by-step):

| Board ID | Notebook name | `STAGE` | `OPTIONS` | Attach, besides the code |
|---|---|---|---|---|
| B3-folds, folds 1 and 2 | `spinebench-b3-f12` | `"nnunet-train"` | `{"dataset_id": 201, "trainer": "b", "folds": (1, 2)}` | Dataset `hatemmadi/spinebench-b-data`, version 3 |
| B3-folds, folds 3 and 4 | `spinebench-b3-f34` | `"nnunet-train"` | `{"dataset_id": 201, "trainer": "b", "folds": (3, 4)}` | Dataset `hatemmadi/spinebench-b-data`, version 3 |
| B7-train | `spinebench-b7-train` | `"nnunet-train"` | `{"dataset_id": 202, "trainer": "b", "folds": (0,)}` | Notebooks `hatemmadi/spinebench-naive-prepare-1` and `-2`, version 2 of each |

The arm is `"b"`, in quotes: Hadi chose it on 22 November (the board's decisions).

- **Attach:** `hatemmadi/spinebench-code`, latest version (35 or later), and the table's inputs. Do not attach `hatemmadi/duke-cspineseg-private`. B's training does not read it, and with it the inputs pass 50 GB, so the run never leaves Kaggle's queue.
- **Version 2 of the B7 notebooks:** version 1 still holds the 4 set-aside CSpineSeg exams. If Add Input does not find them, ask Hatem to share them with you.
- **Settings:** GPU T4 x2; Internet on; Persistence off.

**The log should show:**
- `training: nnUNetv2_train 201 3d_fullres 1 -p nnUNetResEncUNetMPlans -tr nnUNetTrainer_spinebenchB on GPU 0`, and fold 2 on GPU 1. For `b-agnostic` the trainer is `nnUNetTrainer_spinebenchB_agnostic`. For B7-train it is one line, `202 3d_fullres 0`, on GPU 0;
- every 15 minutes, `GPU (index, use, memory): 0, 85 %, 10799 MiB; 1, …`. The fixed fold 0 ran at 70 to 90 %. If a GPU reads 0 % twice in a row, the run is stuck: cancel it and tell Hatem;
- after 11 hours, for each fold: `fold 1: stopped at the time budget; attach this version's output and run again to continue`, then `fold 1: N epochs this session`. Expect about 90 epochs per fold.

A fold that crashes is restarted from its last checkpoint, up to three times. The log then says `command 1 failed with exit code …; starting it again`. Training goes on, but report it.

## Sessions 2 and 3

Each session continues the last one in a new notebook ([runbook](../../docs/kaggle_runbook.md), Section 4):
1. make a new notebook the same way, named with `-s2`, then `-s3`;
2. type the same two lines, with `"resume": True` added: for example `{"dataset_id": 201, "trainer": "b", "folds": (1, 2), "resume": True}`;
3. attach the same inputs, plus the previous session's notebook (Add Input, Notebooks, its latest version).

**The log should show** `resuming: copied … files of earlier training` near the start. The session that reaches 250 epochs then validates each fold and says `fold 1: finished`. If the time runs out during the validation, one more short session finishes it, and its log says `validating: … --val`. If the validation had exported every case and only B's summary was cut (no `summary_b.json`, but all of the fold's validation masks), run `"b-summary"`, `{"trainer": "b", "fold": 1}` on CPU instead, attaching the code, `spinebench-b-data` and that session: it takes no GPU time ([runbook](../../docs/kaggle_runbook.md), stage B2).

## When the folds finish

1. Report it on the board ([REPORTING.md](../REPORTING.md)): each fold's state line, its epochs per session and the last epoch's time. nnU-Net's "Mean Validation Dice" is on the fold's own validation cases: it can go in the report as a check that training worked, never as a test score.
2. Share every session's notebook with Hatem (`hatemmadi`). B4 and B5 attach the last session of each pair.
3. Never train the same fold in two notebooks.

## The in-domain model's other folds

**What:** folds 1 to 4 of the gold plus silver in-domain model on B's split (dataset 112), so that it has five folds, as B does (Hadi, 2026-11-18). Hatem trains its fold 0, beside the gold-only model's.
**Time:** nnU-Net's own trainer, 250 epochs: about 23 GPU-hours for a pair of folds side by side, in two 11-hour sessions and a short third. It can start now.

| Board ID | Notebook name | `STAGE` | `OPTIONS` | Attach, besides the code |
|---|---|---|---|---|
| B-indomain-112-f12 | `spinebench-indomain-112-f12` | `"nnunet-train"` | `{"dataset_id": 112, "folds": (1, 2)}` | Notebook `hatemmadi/spinebench-indomain-prepare-112`, latest version |
| B-indomain-112-f34 | `spinebench-indomain-112-f34` | `"nnunet-train"` | `{"dataset_id": 112, "folds": (3, 4)}` | As above |

- **Attach:** `hatemmadi/spinebench-code`, latest version, and the data notebook, which Hatem shares with each pair's runner. If Add Input cannot find it, ask Hatem. Not `hatemmadi/spinebench-b-data`, and not CSpineSeg: the data notebook holds everything this run reads.
- **The log should show** `training: nnUNetv2_train 112 3d_fullres 1 …` on GPU 0 and fold 2 on GPU 1, then the same lines as above. Sessions 2 and 3 continue in new notebooks, with `"resume": True`, as above.
- **When both folds finish:** report them, and share every session's notebook with Hatem: the model's test predictions (A7-indomain on the board) attach them all.
