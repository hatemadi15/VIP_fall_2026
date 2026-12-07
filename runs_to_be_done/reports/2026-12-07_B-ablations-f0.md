# B's ablations: per-dataset sampling and equal weights, fold 0

- **Who:** Hatem
- **Why:** the plan's ablations, after B3 (Hadi's review of B2, 16 November). Each arm changes one thing in B's arm `b`:
  - `b-perdataset`: square-root sampling over datasets, where `b` samples over protocols;
  - `b-equalweights`: every protocol weight 1, where `b` weights silver at 0.5.
- **Training:** `hatemmadi/spinebench-b-ablations-f0`, then `-s2` and `-s3` (3 to 7 December, private), on two T4s with one arm on each, 250 epochs each:
  - session 1: 107 and 100 epochs;
  - session 2: 103 and 100;
  - session 3: 40 and 50, then the validation of fold 0's 340 cases.
- **Audit notebook:** `hatemmadi/spinebench-b-ablations-audit`, version 1 (7 December, CPU, private).
- **Stage and options:** "b-audit", {"trainers": ("b", "b-perdataset", "b-equalweights")}, code version 45.
- **Inputs:**
  - `hatemmadi/spinebench-b-data`, version 3;
  - `hatemmadi/spinebench-bfix-train-f0-s4`: B's arm `b`, fold 0;
  - `hatemmadi/spinebench-b-ablations-f0-s3`: the two arms' fold 0.
- **Time:** 50 minutes, no errors.

## Result

On CSpineSeg the three arms are level. On whole-spine, per-dataset sampling is higher, and equal weights are level with `b`.

**CSpineSeg's 82 expert exams in fold 0.** Marginal Dice is `summary_b.json`'s. The rest is the score stage's "extent" Dice, per exam.

| Arm | Marginal Dice | Extent: mean | SD | Median | Lowest | Body | Disc | Bodies named as TotalSpineSeg does |
|---|---|---|---|---|---|---|---|---|
| `b` | 0.8923 | 0.8875 | 0.0414 | 0.8945 | 0.6096 | 0.9169 | 0.8581 | 460 of 460 |
| `b-perdataset` | 0.8917 | 0.8870 | 0.0413 | 0.8945 | 0.6115 | 0.9157 | 0.8582 | 457 of 460 |
| `b-equalweights` | 0.8914 | 0.8881 | 0.0414 | 0.8941 | 0.6088 | 0.9174 | 0.8588 | 457 of 460 |

**whole-spine's 12 subjects in fold 0.**

| Arm | Per-label mean | Per-subject mean | Level-agnostic | Subjects with a shifted vertebra |
|---|---|---|---|---|
| `b` | 0.6343 | 0.6837 | 0.8445 | 10 of 12 |
| `b-perdataset` | 0.6884 | 0.7363 | 0.8591 | 9 of 12 |
| `b-equalweights` | 0.6377 | 0.6869 | 0.8483 | 10 of 12 |

- **On CSpineSeg,** every Dice of the three arms is within 0.001 of the others. All three put the levels head to foot in all 82 exams. `b` names all 460 bodies that carry a TotalSpineSeg level as TotalSpineSeg does, and the two ablations name 457.
- **On whole-spine,** per-dataset sampling is 0.054 higher per label and 0.053 per subject, with one subject fewer with a shifted vertebra. That is about where B2 was before the label fix (0.683; [report](2026-11-22_B-fix-f0.md)), with no loss on CSpineSeg. But it rests on 12 subjects from one fold.
- **Equal weights** change nothing measurable: weighting silver at half neither helps nor hurts on fold 0.
- **These are development numbers from one fold, not tests.** B's arm stays `b`, as decided on 22 November; the ablations are reported as ablations.

## Checks run again

- **The split:** in every dataset, no group is on both sides of fold 0, as on 22 and 28 November.
- **B's own numbers** are those of 22 November: marginal Dice 0.8923, extent Dice 0.8875, and whole-spine's per-label mean 0.6343.

## Next

- **B-token,** the dataset-token arm: its fold 0 has been training since 21:17 UTC on 6 December (`hatemmadi/spinebench-b-token-f0`, private). It needs about three 11-hour sessions and finishes around 12 to 13 December, after the freeze. It then gets the same audit, with all four arms.
