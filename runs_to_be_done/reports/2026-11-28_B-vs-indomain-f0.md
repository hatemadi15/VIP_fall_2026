# B against the in-domain models: fold 0 against fold 0

- **Who:** Hatem
- **Asked by:** Hadi, 22 November: B's chosen arm is compared with the in-domain models trained on B's own folds.
- **Notebook:** `hatemmadi/spinebench-b-audit-indomain`, version 1 (28 Nov, CPU, private).
- **Stage and options:** "b-audit", {"trainers": ("b",), "indomain": (111, 112)}, code version 40.
- **Inputs:**
  - `hatemmadi/spinebench-b-data`, version 3, and `hatemmadi/spinebench-bfix-train-f0-s4`: B's arm `b`, fold 0;
  - `hatemmadi/spinebench-indomain-prepare-111` and `-112`, and `hatemmadi/spinebench-indomain-train-f0-s3`: the in-domain models' fold 0.
- **Time:** 12 minutes, no errors. About 65 GB of inputs, and the CPU run did not wait in the queue.

## Result

On fold 0's 82 CSpineSeg expert exams, B matches the gold-only in-domain model and is 0.005 below the gold-plus-silver one. B also names the levels, which the in-domain models do not: they have two classes, vertebral body and disc.

Every model is scored with the same Dice: the score stage's "extent" Dice, per exam, on the same 82 exams.

| Model | Mean | SD | Median | 5th percentile | Lowest | Body | Disc |
|---|---|---|---|---|---|---|---|
| In-domain, gold plus silver (dataset 112) | 0.8927 | 0.0418 | 0.9011 | 0.8453 | 0.6081 | 0.9229 | 0.8625 |
| B, arm `b` | 0.8875 | 0.0414 | 0.8945 | 0.8443 | 0.6096 | 0.9169 | 0.8581 |
| In-domain, gold only (dataset 111) | 0.8870 | 0.0433 | 0.8984 | 0.8391 | 0.5987 | 0.9156 | 0.8584 |

Exam by exam:

| Pair | Mean difference | Median difference | B higher in |
|---|---|---|---|
| B minus gold only (111) | +0.0004 | -0.0014 | 33 of 82 exams |
| B minus gold plus silver (112) | -0.0052 | -0.0058 | 17 of 82 exams |

- **Against 111,** the two are level: the mean difference is under a thousandth, and B is higher in 33 of the 82 exams.
- **Against 112,** the gap is small but steady: B is lower in 65 of the 82 exams. 112 also trained on CSpineSeg's silver exams, from the same dataset as these exams.
- **These are development numbers from one fold, not tests.** The test exams are scored once A is frozen (plan, Section 5.8).

## Checks run again

- **The split:** in every dataset, no group is on both sides of fold 0, as on 22 November ([report](2026-11-22_B-fix-f0.md)).
- **B's own numbers** are those of 22 November: `summary_b.json`'s marginal Dice 0.8923, extent Dice 0.8875, and whole-spine's per-label mean 0.6343.

## Next

- **A7-indomain,** the in-domain models' test predictions:
  - 111's fold 0 and 112's fold 0 are done (`hatemmadi/spinebench-indomain-predict-111` and `-112-f0`), each with 76 of 76 test exams;
  - 112's five folds are done too (`hatemmadi/spinebench-indomain-predict-112`), with 76 of 76 test exams.
- **The test scores** wait for A's freeze on 11 December.
