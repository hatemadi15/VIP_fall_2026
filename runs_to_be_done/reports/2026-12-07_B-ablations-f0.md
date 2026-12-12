# B's ablations: per-dataset sampling, equal weights and the dataset token, fold 0

- **Who:** Hatem
- **Why:** the plan's ablations, after B3 (Hadi's review of B2, 16 November). Each arm changes one thing in B's arm `b`:
  - `b-perdataset`: square-root sampling over datasets, where `b` samples over protocols;
  - `b-equalweights`: every protocol weight 1, where `b` weights silver at 0.5;
  - `b-token`: the network also sees each image's dataset, as one-hot input channels (a dataset token), where `b` sees only the image. Each validation case takes its own dataset's token.
- **Training,** 250 epochs for each arm, private:
  - `b-perdataset` and `b-equalweights`: `hatemmadi/spinebench-b-ablations-f0`, then `-s2` and `-s3` (3 to 7 December), on two T4s with one arm on each. Session 1: 107 and 100 epochs; session 2: 103 and 100; session 3: 40 and 50, then the validation of fold 0's 338 cases.
  - `b-token`: `hatemmadi/spinebench-b-token-f0`, then `-s2` and `-s3` (6 to 12 December), on one T4: 108, 104 and 38 epochs, then the validation of the same 338 cases.
- **Audit notebooks,** on CPU, private:
  - `hatemmadi/spinebench-b-ablations-audit`, version 1 (7 December): the first three arms;
  - `hatemmadi/spinebench-b-ablations-audit-4arms`, version 1 (12 December): all four arms.
- **Stage and options:** "b-audit", with {"trainers": ("b", "b-perdataset", "b-equalweights")} on 7 December and {"trainers": ("b", "b-perdataset", "b-equalweights", "b-token")} on 12 December; code version 45 both times.
- **Inputs:**
  - `hatemmadi/spinebench-b-data`, version 3;
  - `hatemmadi/spinebench-bfix-train-f0-s4`: B's arm `b`, fold 0;
  - `hatemmadi/spinebench-b-ablations-f0-s3`: the per-dataset and equal-weights arms' fold 0;
  - `hatemmadi/spinebench-b-token-f0-s3`: the token arm's fold 0 (12 December only).
- **Time:** 50 minutes on 7 December and 45 on 12 December, no errors.

## Result

On CSpineSeg the four arms are level. On whole-spine, per-dataset sampling is highest, the dataset token is second at 0.018 above `b` per label, and equal weights are level with `b`.

**CSpineSeg's 82 expert exams in fold 0.** The marginal Dice column is taken from `summary_b.json`. The other Dice columns are the score stage's "extent" Dice, per exam.

| Arm | Marginal Dice | Extent: mean | SD | Median | Lowest | Body | Disc | Bodies named as TotalSpineSeg does |
|---|---|---|---|---|---|---|---|---|
| `b` | 0.8923 | 0.8875 | 0.0414 | 0.8945 | 0.6096 | 0.9169 | 0.8581 | 460 of 460 |
| `b-perdataset` | 0.8917 | 0.8870 | 0.0413 | 0.8945 | 0.6115 | 0.9157 | 0.8582 | 457 of 460 |
| `b-equalweights` | 0.8914 | 0.8881 | 0.0414 | 0.8941 | 0.6088 | 0.9174 | 0.8588 | 457 of 460 |
| `b-token` | 0.8915 | 0.8874 | 0.0414 | 0.8943 | 0.6111 | 0.9166 | 0.8582 | 457 of 460 |

**whole-spine's 12 subjects in fold 0.**

| Arm | Per-label mean | Per-subject mean | Level-agnostic | Subjects with a shifted vertebra |
|---|---|---|---|---|
| `b` | 0.6343 | 0.6837 | 0.8445 | 10 of 12 |
| `b-perdataset` | 0.6884 | 0.7363 | 0.8591 | 9 of 12 |
| `b-equalweights` | 0.6377 | 0.6869 | 0.8483 | 10 of 12 |
| `b-token` | 0.6522 | 0.7018 | 0.8564 | 9 of 12 |

- **On CSpineSeg,** the four arms' mean Dice are within 0.002 of each other, and their marginal Dice within 0.001. All four put the levels head to foot in all 82 exams. `b` names all 460 bodies that carry a TotalSpineSeg level as TotalSpineSeg does, and each of the three ablations names 457.
- **On whole-spine,** per-dataset sampling is 0.054 higher per label and 0.053 per subject, with one subject fewer with a shifted vertebra. It is higher than `b` in 11 of the 12 subjects. That is about where B2 was before the label fix (0.683; [report](2026-11-22_B-fix-f0.md)), with no loss on CSpineSeg. But it rests on 12 subjects from one fold.
- **The dataset token** is 0.018 higher than `b` per label and per subject, and 0.012 higher level-agnostic. It is higher than `b` in 8 of the 12 subjects. It has one subject fewer with a shifted vertebra, but it shifts more vertebrae in total: 34 of the 267, against 31 for `b` and 28 for per-dataset sampling. Per label and per subject, its gain is about a third of per-dataset sampling's. Level-agnostic, the two gains are close: 0.012 for the token and 0.015 for per-dataset sampling.
- **Equal weights** change nothing measurable: weighting silver at half neither helps nor hurts on fold 0.
- **These are development numbers from one fold, not tests.** B's arm stays `b`, as decided on 22 November; the ablations are reported as ablations. As the plan says, ablations run on one fold, and only the final model gets five.

## Checks run again

- **The split:** in every dataset, no group is on both sides of fold 0, as on 22 and 28 November and 7 and 12 December.
- **B's own numbers** are those of 22 November: marginal Dice 0.8923, extent Dice 0.8875, and whole-spine's per-label mean 0.6343.
- **The 12 December audit** gives the first two ablations the same numbers as on 7 December, to the fourth decimal.
- **The token arm's** marginal Dice and whole-spine per-label mean are those of its own `summary_b.json`: 0.8915 and 0.6522.

## Next

- **The ablations are complete:** all three arms are trained, validated and audited on fold 0. As planned, they stay on one fold. Only `b`, the final model, has five folds, and nothing more is queued for the ablations.
