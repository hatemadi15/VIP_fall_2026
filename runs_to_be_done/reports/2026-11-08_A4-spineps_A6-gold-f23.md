# Done Report — SPINEPS tuning and Gold training progress

Verified 2026-11-08, Asia/Beirut (UTC+02:00). Youssuf Karake.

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

The downloaded session log provides these fold summaries. A successful Kaggle session does not establish completed model training. Final validation metrics are pending completion.

## Gold session 2 submitted

On 2026-11-08 the same notebook was submitted as version 2 with its previous saved training output attached, keeping stage and options unchanged. GPU T4 x2 was selected. Kaggle displayed 11 of 30 quota hours used, approximately 19 hours remaining before submission. Active Events then reported Running.

The resume-copy log, restored epochs, split check, final fold states and saved model files still need verification. Continue any unfinished fold from its latest checkpoint if another session is required and quota permits.

[Private training notebook and logs](https://www.kaggle.com/code/youssufkarake/spinebench-train-gold-f23/log) · [Private saved outputs](https://www.kaggle.com/code/youssufkarake/spinebench-train-gold-f23/output)

## Handoff

Share tuning and training notebooks privately with `hatemmadi` for review and the later prediction runner. New notebook sharing has yet to be verified. Gold test prediction waits for all five folds across the team's training notebooks. Per-exam tables, images, masks and model artifacts remain in private Kaggle storage.
