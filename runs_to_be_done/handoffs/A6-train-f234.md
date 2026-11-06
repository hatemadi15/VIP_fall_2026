# A6: M_mix and M_gold, folds 2 to 4 (suggested: Omar, Youssuf, Hadi)

**What:** the other three folds of A's two in-domain nnU-Net models, M_mix (dataset 102) and M_gold (dataset 101). [A6-train-f01.md](A6-train-f01.md) says what the models are. From code version 17, a model's folds can train in separate notebooks at the same time, on different accounts, and prediction merges them. So these runs need not wait for folds 0 and 1.
**Board rows:** A6-mix-f23, A6-gold-f23, A6-f4.
**Accelerator:** GPU T4 x2. Each run takes two 11-hour sessions, sometimes with a short third, about 22 GPU-hours on one account. Check your quota first (Kaggle settings).

## The three notebooks

| Board ID | Notebook name | `STAGE` | `OPTIONS` | Attach, besides the code and CSpineSeg | Suggested owner |
|---|---|---|---|---|---|
| A6-mix-f23 | `spinebench-train-mix-f23` | `"nnunet-train"` | `{"dataset_id": 102, "folds": (2, 3)}` | Notebooks: `youssufkarake/spinebench-prepare-mix` | Omar |
| A6-gold-f23 | `spinebench-train-gold-f23` | `"nnunet-train"` | `{"dataset_id": 101, "folds": (2, 3)}` | Notebooks: `youssufkarake/spinebench-prepare-gold` | Youssuf |
| A6-f4 | `spinebench-train-f4` | `"nnunet-train"` | `{"dataset_id": (101, 102), "folds": (4,)}` | Notebooks: both of the above | Hadi, after the tool runs, on next week's quota |

A6-f4 trains fold 4 of both models in one session, one per T4, instead of fold 4 alone on one T4 and leaving the other idle.

For example, A6-f4's second cell reads:
```python
STAGE = "nnunet-train"
OPTIONS = {"dataset_id": (101, 102), "folds": (4,)}
```

- **Attach, each:** `hatemmadi/spinebench-code` (version 17 or later), `hatemmadi/duke-cspineseg-private`, and the data notebooks in the table. Youssuf shares his data notebooks with each runner first.
- **Settings:** GPU T4 x2; Internet on; Persistence off.

## Sessions

Session 1 and session 2 work as for folds 0 and 1: follow [A6-train-f01.md](A6-train-f01.md#session-1), with your own notebook and options. In session 2, attach your notebook's own latest version beside the data notebooks.

**The log should show:**
- one `training:` line per fold, on GPU 0 and GPU 1. In A6-f4: `nnUNetv2_train 101 3d_fullres 4 …` on one GPU and `nnUNetv2_train 102 3d_fullres 4 …` on the other;
- every 15 minutes, both GPUs near 100%;
- at the end of each session, a state line per fold. In A6-f4 these name the dataset, as in `dataset 102 fold 4: stopped at the time budget; …`. After the last session, every fold reads `finished`.

**Never train the same fold in two notebooks:** check the board before starting, and move your row to "Running now" as soon as you start.

## When they finish

1. Report each run ([REPORTING.md](../REPORTING.md)) as for folds 0 and 1.
2. Share the notebook with Hatem (`hatemmadi`), and with whoever predicts that model's test exams (A7-mix, A7-gold on the board). Prediction attaches every training notebook of the model:
   - **M_mix:** `spinebench-train-mix`, `spinebench-train-mix-f23` and `spinebench-train-f4`;
   - **M_gold:** `spinebench-train-gold`, `spinebench-train-gold-f23` and `spinebench-train-f4`.
