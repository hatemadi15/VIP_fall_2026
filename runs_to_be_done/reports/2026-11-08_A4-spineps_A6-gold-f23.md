# Done Report — SPINEPS tuning and completed Gold folds 2–3

Updated 2026-11-11, Asia/Beirut (UTC+02:00). Youssuf Karake.

## SPINEPS development tuning completed

Notebook `youssufkarake/spinebench-tune-spineps`, version 1. Stage `tune`, options `{"tool":"spineps"}`. Accelerator None. Code version 17 was pinned and the complete SPINEPS tool output attached.

Kaggle reports a successful 1438.4-second session and 290.13 kB saved. The log confirms the rebuilt split manifest SHA-256 matches the recorded hash (`bec7acffef29...`). Both candidates evaluated 414 development exams.

| Endplate option | Mean disc Dice | Mean body Dice | Exams |
|---|---|---|---|
| disc | 0.8053635148534517 | 0.8300963819240773 | 414 |
| background | 0.7545726139956174 | 0.8300963819240773 | 414 |

Selected `spineps_endplates = "disc"`. These are development selection metrics.

[Private tuning logs](https://www.kaggle.com/code/youssufkarake/spinebench-tune-spineps/log) · [Private tuning output](https://www.kaggle.com/code/youssufkarake/spinebench-tune-spineps/output)

## Gold folds 2–3 session 1 saved

Notebook `youssufkarake/spinebench-train-gold-f23`, version 1. Stage `nnunet-train`, options `{"dataset_id":101,"folds":(2,3)}`. GPU T4 x2, code version 17 and Gold preparation output attached.

Kaggle reports a successful 39653.7-second session and 4.4 GB saved. Both GPUs showed sustained high utilization. Both folds stopped at the planned time budget and require continuation.

| Fold | Epochs completed this session | Last reported epoch duration | State |
|---|---|---|---|
| 2 | 144 | 270.06 seconds | stopped at the time budget |
| 3 | 122 | 321.24 seconds | stopped at the time budget |

## Gold sessions 2 and 3 completed

Version 2 copied 13 files from earlier training and saved 4.4 GB after 39,632.2 seconds. Fold 2 finished and fold 3 reached the session time limit. Version 3 copied 83 files from Version 2, skipped the completed fold 2, and finished fold 3. Kaggle saved 4.4 GB after 4,470.3 seconds in Version 3.

| Fold | Session 1 epochs logged | Session 2 epochs logged | Session 3 epochs logged | Mean validation Dice |
|---|---:|---:|---:|---:|
| 2 | 144 | 110 | Already finished | 0.8793959814031871 |
| 3 | 122 | 123 | 10 | 0.8660767883063369 |

Epoch counts are the session summaries reported by the logs. The Dice values are from each fold's final validation. The Gold split hash and individual checkpoint files were not independently checked.

[Private Version 2 logs](https://www.kaggle.com/code/youssufkarake/spinebench-train-gold-f23/log?scriptVersionId=366915239)

[Private training notebook and logs](https://www.kaggle.com/code/youssufkarake/spinebench-train-gold-f23/log) · [Private saved outputs](https://www.kaggle.com/code/youssufkarake/spinebench-train-gold-f23/output)

## Handoff

Share tuning and training notebooks privately with `hatemmadi` for review and the later prediction runner. New notebook sharing has yet to be verified. Gold test prediction waits for all five folds across the team's training notebooks. Per-exam tables, images, masks and model artifacts remain in private Kaggle storage.
