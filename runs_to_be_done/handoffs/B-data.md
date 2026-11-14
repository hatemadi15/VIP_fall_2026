# B1 and B7: B's data and baseline 4's data

**What:** write and preprocess the full training data of B, dataset 201 (plan, Section 5.3), and of baseline 4, naive pooling, dataset 202. Both datasets hold the same cases and folds; baseline 4 forces every label onto one of B's classes by heuristics instead of keeping each protocol's own label sets. Each dataset is made in two halves, one notebook each, because all of it may not fit one notebook's 20 GB output. Each half writes and plans the whole dataset, which gives the same plan every time, then preprocesses its half of the training cases.
**Start:** once B0 has passed ([B0-smoke.md](B0-smoke.md)).
**Board rows:** B1-p1, B1-p2, B7-p1, B7-p2.
**Accelerator:** None: CPU, no GPU quota. An account runs up to five CPU sessions at once, so all four can run together. Nobody has timed them yet: an estimated 2 to 5 hours each, so note the times.

## The four notebooks

Follow the [common steps](README.md#every-run-step-by-step) once per row:

| Board ID | Notebook name | `STAGE` | `OPTIONS` |
|---|---|---|---|
| B1-p1 | `spinebench-b-prepare-1` | `"b-prepare"` | `{"part": 1, "parts": 2}` |
| B1-p2 | `spinebench-b-prepare-2` | `"b-prepare"` | `{"part": 2, "parts": 2}` |
| B7-p1 | `spinebench-naive-prepare-1` | `"b-prepare"` | `{"naive": True, "part": 1, "parts": 2}` |
| B7-p2 | `spinebench-naive-prepare-2` | `"b-prepare"` | `{"naive": True, "part": 2, "parts": 2}` |

For example, B7-p2's second cell reads:
```python
STAGE = "b-prepare"
OPTIONS = {"naive": True, "part": 2, "parts": 2}
```

- **Attach, each:** the same six datasets as B0 (a): `hatemmadi/spinebench-code` (version 18 or later: earlier versions stop while saving the test images), `hatemmadi/duke-cspineseg-private`, `hatemmadi/openneuro-ds005616-whole-spine`, `hatemmadi/spine-generic-multi-subject`, `hatemmadi/spider-lumbar-spine-mri` and `hatemmadi/openneuro-ds004507-neck-positions`. No notebook outputs.
- **Settings:** Accelerator None; Internet on; Persistence off.

## What the log should say

- `unpacking ds005616.tar.xz` and `unpacking data-multi-subject.tar.xz`, as in B0.
- One `dataset:` line: `'dataset': 'Dataset201_SpineB'` and `'label_ids': 109` for B1, `'dataset': 'Dataset202_SpineNaive'` and `'label_ids': 75` for B7, with the cases per dataset and `'not_written'`. It may end with `| N cases left out, listed in b_problems.csv`.
- `part 1 of 2: N of M training cases`, with N about half of M.
- nnU-Net's preprocessing output, then `preprocessed Dataset201_SpineB, part 1 of 2, into /kaggle/working/nnUNet_preprocessed/Dataset201_SpineB` (part 2, and 202, alike) and `done`.

**Checks:**
- **Both halves of a dataset** must log the same `dataset:` line. Training refuses halves planned differently.
- **B7 against B1:** the same cases per dataset. A difference means some cases could not be converted naively: report how many.
- **Left out:** the count should match B0's.
- **Output size,** in the version's Output tab: under 20 GB. If Kaggle fails to save an output because it is too big, report it: the fix is three parts, `{"part": k, "parts": 3}` for k = 1, 2 and 3, in three notebooks.
- **Time:** a CPU session also ends at 12 hours, and this stage has no 11-hour stop. If a run is still going after 11 hours, tell Hatem.
- **`No space left on device`:** report it, and do not retry.

## When they finish

1. Report them, all four in one report if you like ([REPORTING.md](../REPORTING.md)): each `dataset:` line, its left-out count, the `part` line, the output size and the time taken.
2. Share the four notebooks with Hatem (`hatemmadi`) and with whoever trains next: B2-ablation attaches both B1 halves, and B7-train both B7 halves. B1's two halves were joined into the shared dataset [hatemmadi/spinebench-b-data](https://www.kaggle.com/datasets/hatemmadi/spinebench-b-data) on 2026-11-14 (the board, "The two shared datasets"); B7's stay notebooks.
3. On the board, move B2-ablation from "Waiting" to "Ready now" once both B1 halves are done, and B7-train once both B7 halves are.
