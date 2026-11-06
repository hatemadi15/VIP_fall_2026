# A6: M_mix and M_gold, folds 0 and 1 (suggested: Fawzi and Ranim)

**What:** the first two of five folds of A's two in-domain nnU-Net models (plan, Section 5.2):
- **M_mix** (dataset 102) trains on CSpineSeg's expert and silver masks. It is also B's comparator: B must be non-inferior to it in Dice (plan, Section 5.3).
- **M_gold** (dataset 101) trains on the expert masks only.

**Board rows:** A6-mix-f01 (Fawzi), A6-gold-f01 (Ranim).
**Accelerator:** GPU T4 x2, one fold per GPU. Every fold trains for 250 epochs, about 21 hours, so each run takes two 11-hour sessions, sometimes with a short third for the end of training and the fold's validation.
**Quota:** about 22 GPU-hours of the account's 30 a week. Run nothing else on that account's GPU until both sessions are done.

## Before you start

Youssuf shares his data notebook with you: `youssufkarake/spinebench-prepare-mix` with Fawzi, `youssufkarake/spinebench-prepare-gold` with Ranim. Send him your Kaggle username. Until he shares it, Add Input will not find it.

## Session 1

Follow the [common steps](README.md#every-run-step-by-step):

| Who | Notebook name | `STAGE` | `OPTIONS` | Attach, besides the code and CSpineSeg |
|---|---|---|---|---|
| Fawzi | `spinebench-train-mix` | `"nnunet-train"` | `{"dataset_id": 102, "folds": (0, 1)}` | Notebooks: `youssufkarake/spinebench-prepare-mix`, latest version |
| Ranim | `spinebench-train-gold` | `"nnunet-train"` | `{"dataset_id": 101, "folds": (0, 1)}` | Notebooks: `youssufkarake/spinebench-prepare-gold`, latest version |

For example, Fawzi's second cell reads:
```python
STAGE = "nnunet-train"
OPTIONS = {"dataset_id": 102, "folds": (0, 1)}
```

- **Attach, each:** `hatemmadi/spinebench-code` (version 16 or later), `hatemmadi/duke-cspineseg-private`, and the data notebook in the table.
- **Settings:** GPU T4 x2; Internet on; Persistence off.

**The log should show:**
- one `training: nnUNetv2_train 102 3d_fullres 0 ... on GPU 0` line, and one for fold 1 on GPU 1 (101 for M_gold);
- every 15 minutes, `GPU (index, use, memory): 0, 100 %, …; 1, 100 %, …; CPU load …`. Both GPUs should read near 100%. If one reads near 0 for an hour, report it;
- after 11 hours, for each fold: `fold 0: stopped at the time budget; attach this version's output and run again to continue`, then `fold 0: N epochs this session; last: …`. Expect about 125 epochs per fold.

A fold that crashes is restarted from its last checkpoint, up to three times; the log then says `command 1 failed with exit code …; starting it again`. Training goes on, but report it.

## Session 2

Start it as soon as session 1 ends, if your quota allows (Kaggle settings show what is left):
1. open the same notebook and choose Edit;
2. Add Input: Notebooks, this same notebook, its latest version. Keep the data notebook attached;
3. change nothing else, and Save Version, Save & Run All (Commit).

**The log should show** `resuming: copied … files of earlier training` near the start, and at the end `fold 0: finished` and `fold 1: finished`. If a fold still says `stopped at the time budget`, a third session continues it the same way.

## When both folds finish

1. Report it ([REPORTING.md](../REPORTING.md)): each fold's state line, its epochs per session, and the last epoch's time. nnU-Net's "Mean Validation Dice", printed when a fold finishes, is on that fold's development exams, not a test score: it can go in the report as a check that training worked.
2. Share the notebook with Hatem (`hatemmadi`).
3. **Keep this notebook for folds 2 to 4** (board: A6-mix-f234, A6-gold-f234). Prediction reads one training output, so all five folds must end up in one notebook's latest version. For each later session, change `"folds"` to `(2, 3)`, then `(4,)`, and attach this notebook's own latest version as in session 2: it copies the finished folds forward.
