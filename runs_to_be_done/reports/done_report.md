# Done Report

Reported 2026-11-07. Run timestamps use Beirut time (UTC+02:00).

| Run | Stage and options | Accelerator | Start | End | Result |
|---|---|---|---|---|---|
| A3-spineps-2, version 2 | `tool`, `{"tool":"spineps"}` | T4 ×2 | 2026-11-06 11:39:10 | 2026-11-06 21:51:02 | 511 files copied from version 1. Reused 254 exams and processed 236 more. 490 total, zero failed, zero left. Kaggle saved 69.48 MB. Label review required. |
| A4-tss, version 1 | `tune`, `{"tool":"totalspineseg"}` | None | 2026-11-06 11:47:21 | 2026-11-06 12:05:59 | Development tuning completed using the saved TotalSpineSeg output. Kaggle saved 307.73 kB. |

SPINEPS flagged `main:225` and `main:226` in addition to the expected `main:101`. The [label review](2026-11-07_A3-spineps-2_review.md) resolved these values in code version 17. The split hash for this inference continuation remains unverified. The later development tuning run verified its split hash.

The first four runs are recorded in the [first-batch report](../../kaggle/VIP_KAGGLE_RESULTS.md).

- [Private SPINEPS logs](https://www.kaggle.com/code/youssufkarake/spinebench-tool-spineps/log) and [saved output](https://www.kaggle.com/code/youssufkarake/spinebench-tool-spineps/output).
- [Private TotalSpineSeg tuning logs](https://www.kaggle.com/code/youssufkarake/spinebench-tune-totalspineseg/log) and [saved output](https://www.kaggle.com/code/youssufkarake/spinebench-tune-totalspineseg/output).


## 2026-11-11 update

SPINEPS tuning selected `disc` on 414 development exams. M_gold folds 2 and 3 finished with mean validation Dice of 0.8794 and 0.8661, respectively. The [final run report](2026-11-08_A4-spineps_A6-gold-f23.md) includes the tuning comparison, training sessions, and private Kaggle links.
