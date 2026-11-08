# Done Report

Reported 2026-11-07. Run timestamps use Beirut time (UTC+02:00).

| Run | Stage and options | Accelerator | Start | End | Result |
|---|---|---|---|---|---|
| A3-spineps-2, version 2 | `tool`, `{"tool":"spineps"}` | T4 ×2 | 2026-11-06 11:39:10 | 2026-11-06 21:51:02 | 511 files copied from version 1. Reused 254 exams and processed 236 more. 490 total, zero failed, zero left. Kaggle saved 69.48 MB. Label review required. |
| A4-tss, version 1 | `tune`, `{"tool":"totalspineseg"}` | None | 2026-11-06 11:47:21 | 2026-11-06 12:05:59 | Development tuning completed using the saved TotalSpineSeg output. Kaggle saved 307.73 kB. |

SPINEPS flagged `main:225` and `main:226` in addition to the expected `main:101`. The saved masks need label review before downstream tuning. The pinned split hash has yet to be verified for this continuation. The board's SPINEPS tuning dependency stays pending Hatem's decision.

The first four runs are recorded in the [first-batch report](../../kaggle/VIP_KAGGLE_RESULTS.md).

- [Private SPINEPS logs](https://www.kaggle.com/code/youssufkarake/spinebench-tool-spineps/log) and [saved output](https://www.kaggle.com/code/youssufkarake/spinebench-tool-spineps/output).
- [Private TotalSpineSeg tuning logs](https://www.kaggle.com/code/youssufkarake/spinebench-tune-totalspineseg/log) and [saved output](https://www.kaggle.com/code/youssufkarake/spinebench-tune-totalspineseg/output).


## 2026-11-08 update

SPINEPS tuning completed on 414 development exams, selecting disc. Gold folds 2–3 saved session 1 checkpoints and version 2 is running. Full metrics and continuation details are in the [progress report](2026-11-08_A4-spineps_A6-gold-f23.md).
