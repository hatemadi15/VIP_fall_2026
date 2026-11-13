# A6: M_mix and M_gold, folds 0 and 1

**What:** the first two of five folds of A's two in-domain nnU-Net models (plan, Section 5.2):
- **M_mix** (dataset 102) trains on CSpineSeg's expert and silver masks. It is also B's comparator: B must be non-inferior to it in Dice (plan, Section 5.3).
- **M_gold** (dataset 101) trains on the expert masks only.

**Board rows:** A6-mix-f01 and A6-gold-f01, one person each.
**Accelerator:** GPU T4 x2, one fold per GPU. Every fold trains for 250 epochs, about 21 hours, so each run takes two 11-hour sessions and usually a short third for the end of training and the fold's validation. M_gold's folds 2 and 3 took 23.3 hours over three sessions. Start session 1 by Sunday 15 November.
**Quota:** about 23 GPU-hours of the account's 30 a week. Run nothing else on that account's GPU until both sessions are done.

## Before you start

Youssuf shares the data notebook with you: `youssufkarake/spinebench-prepare-mix` for M_mix, `youssufkarake/spinebench-prepare-gold` for M_gold. Send Youssuf your Kaggle username. Until Youssuf shares it, Add Input will not find it.

## Session 1

Follow the [common steps](README.md#every-run-step-by-step):

| Board ID | Notebook name | `STAGE` | `OPTIONS` | Attach, besides the code and CSpineSeg |
|---|---|---|---|---|
| A6-mix-f01 | `spinebench-train-mix` | `"nnunet-train"` | `{"dataset_id": 102, "folds": (0, 1)}` | Notebooks: `youssufkarake/spinebench-prepare-mix`, latest version |
| A6-gold-f01 | `spinebench-train-gold` | `"nnunet-train"` | `{"dataset_id": 101, "folds": (0, 1)}` | Notebooks: `youssufkarake/spinebench-prepare-gold`, latest version |

For example, A6-mix-f01's second cell reads:
```python
STAGE = "nnunet-train"
OPTIONS = {"dataset_id": 102, "folds": (0, 1)}
```

- **Attach, each:** `hatemmadi/spinebench-code` (version 17 or later), `hatemmadi/duke-cspineseg-private`, and the data notebook in the table.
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
3. **Folds 2 to 4 train in other notebooks,** at the same time as these ([A6-train-f234.md](A6-train-f234.md)): from code version 17, prediction merges every training notebook of a model. Do not train them in this notebook. Share this one with whoever predicts the model's test exams (A7 on the board).
