# A10-test against human level references: Omar's points alone, and merged with the AI candidates

- **Who:** Hatem
- **Asked by:** Hatem, 12 December. He asked for "everything else" to be done for him, then for the disagreements between the two reads to be fixed, "and we will note that AI made that check for us".
- **Why:** A10-test (11 December) and its paired tests scored level accuracy against an AI-assisted reference only. The plan's level claim needs references that no tool produced (Section 5.3).
- **Code:** version 45 for every run below. Every notebook is private.

## The two reads, and the two new references

**The reads.** Omar's annotator-1 test points are a human read. Ranim's AI-generated candidates are TotalSegmentator `vertebrae_mr` bodies and `total_mr` discs, reviewed and approved by Hatem.

**A8-review-test** (`hatemmadi/spinebench-points-review-a1-airef`) compared the two:
- 76 exams compared, with 0 errors in either set.
- 343 of 1,280 labels are flagged, but the two name the same level for 1,173 labels: 937 within 5 mm and 236 farther apart (median 6.2 mm).
- They conflict on 19 labels, in 10 exams, where Omar's point lies within 5 mm of a different level's candidate: 14 one level apart, and 5 a body against a disc.
- Omar alone placed 66 points, 53 of them at T2-T3 and T3. The candidates alone placed 22.
- Omar placed no points in one test exam.

These totals come from a counts-only notebook (`hatemmadi/spinebench-review-a1-airef-summary`). The per-exam tables name exams and stay on Kaggle.

**Reference 1, a single human read** (`hatemmadi/spinebench-points-final-a1only`): Omar's points on their own, passed through unchanged. 76 exams final, 1,258 points. One exam has no points, so level accuracy covers 75 exams. No tool produced this reference, but it has one reader and no adjudication.

**Reference 2, merged** (`hatemmadi/spinebench-points-final-merged`): both reads, with the disagreements resolved by a rule. No person adjudicated. At Hatem's request an AI assistant (Claude) wrote and applied the rule, with no image viewed, and the paper says so:
- **Where the two agree** (same level within 5 mm), the final point is their mean, as in A9-finalize.
- **Wherever they disagree,** Omar's point stands.
- **A point only the candidates placed** is dropped.

The merge produced 76 exams final: 937 points averaged, Omar's point kept for 321 (236 positions, 19 level conflicts, 66 points only he placed), and 22 candidate points dropped. Its levels are exactly Omar's, so it differs from reference 1 only in where the agreed points sit, each by at most 2.5 mm.

**The 19 level conflicts, checked against the expert masks** (`hatemmadi/spinebench-points-final-checked`). At Hatem's request, an AI assistant (Claude) wrote and ran a check, with no image viewed and no person adjudicating:
- **How it counts:** it finds each conflict's structure, a body or a disc, in CSpineSeg's expert mask, which people drew. It then counts the mask's discs from the nearest levels both reads agree on.
- **When it declines:** a count is not used when the mask looks incomplete between the two structures. That is when more separate bodies lie between them than the discs between them allow.
- **When an exam switches:** only if every conflict in it counts to the candidates' label and the nearest sits within two levels of an agreed level. This rule was fixed before the check ran on real data.

| Outcome for the 19 conflicts | Conflicts |
|---|---|
| The count names Omar's level | 7 |
| The count names the candidates' level | 1 |
| The count names neither | 6 |
| The counts from above and below disagree | 5 |

So where the masks decide, they side with Omar in 7 of 8. The other 11 the masks cannot settle. No exam met the rule to switch, so all 10 exams with a conflict keep Omar's read. The check's final points are therefore the merged reference's, and the scores against it stand.

## Notebooks

| Run | Notebook | Inputs | Time |
|---|---|---|---|
| Scoring against reference 1 | `hatemmadi/spinebench-a10-test-a1ref`, version 2 | A10-test's 23 inputs, with reference 1 in place of the AI-assisted points | 19:57 to about 21:30 UTC, no errors |
| Paired tests on it | `hatemmadi/spinebench-paired-tests-a1ref`, version 1 | That run's per-exam tables | Minutes, no errors |
| Scoring against reference 2 | `hatemmadi/spinebench-a10-test-merged`, version 1 | The same, with reference 2 | 21:34 to 23:10 UTC, no errors |
| Paired tests on it | `hatemmadi/spinebench-paired-tests-merged`, version 1 | That run's per-exam tables | Minutes, no errors |

**A naming problem.** The scoring against reference 1 was meant to be a new notebook. It was built from a pulled copy of A10-test's settings, which carried that notebook's numeric ID. So the push became version 2 of A10-test's notebook and renamed it from `spinebench-a10-test-airef` to `spinebench-a10-test-a1ref`.
- **What is unchanged:** version 1 is still the 11 December run against the AI-assisted reference, with its output.
- **What changed:** anything that attaches the notebook now gets version 2's output.

## Result: level accuracy on the test exams

Dice does not use the level points, so it is unchanged: every Dice-type number is A10-test's ([report](2026-12-11_A10-test-airef.md)).

| Model | Against Omar's points (75 exams, 1,258 points) | Off by one level | Level macro-F1 | Against the AI-assisted reference (76 exams, 1,210 points) |
|---|---|---|---|---|
| TotalSpineSeg | 0.997 [0.993, 1.000] | 0.000 | 0.998 | 0.973 [0.954, 0.988] |
| B, five folds | 0.992 [0.984, 0.998] | 0.001 | 0.992 | 0.971 [0.953, 0.986] |
| B, fold 0 | 0.992 [0.984, 0.998] | 0.001 | 0.992 | 0.973 [0.955, 0.987] |
| SPINEPS | 0.984 [0.974, 0.993] | 0.002 | 0.985 | 0.967 [0.947, 0.984] |
| TotalSegmentator `total_mr` | 0.911 [0.855, 0.956] | 0.073 | 0.918 | 0.902 [0.845, 0.951] |
| Baseline 3, two-stage | 0.909 [0.882, 0.933] | 0.048 | 0.911 | 0.882 [0.851, 0.912] |
| In-domain, gold plus silver, fold 0 | 0.590 [0.507, 0.678] | 0.157 | 0.584 | 0.590 [0.512, 0.672] |
| In-domain, gold plus silver, five folds | 0.587 [0.505, 0.674] | 0.180 | 0.579 | 0.588 [0.508, 0.670] |
| In-domain, gold only, fold 0 | 0.563 [0.482, 0.651] | 0.214 | 0.553 | 0.576 [0.496, 0.658] |
| Baseline 4, naive pooling | 0.536 [0.463, 0.612] | 0.206 | 0.516 | 0.549 [0.474, 0.622] |
| TotalSegmentator `vertebrae_mr` | 0.514 [0.502, 0.523] | 0.013 | 0.496 | 0.537 [0.533, 0.541] |
| VIBESegmentator | 0.222 [0.181, 0.267] | 0.135 | 0.167 | 0.231 [0.190, 0.279] |
| MRSegmentator | 0.010 [0.002, 0.021] | 0.023 | 0.017 | 0.009 [0.001, 0.019] |

B's folds 1 to 4, each alone, score 0.991 to 0.992 against Omar's points.

**Against the merged reference** (75 exams, 1,258 points; `hatemmadi/spinebench-a10-test-merged`, 21:34 to 23:10 UTC, no errors):

| Model | Level accuracy | Off by one level | Level macro-F1 |
|---|---|---|---|
| TotalSpineSeg | 0.998 [0.995, 1.000] | 0.000 | 0.998 |
| B, five folds | 0.993 [0.986, 0.998] | 0.000 | 0.993 |
| B, fold 0 | 0.993 [0.986, 0.998] | 0.000 | 0.993 |
| SPINEPS | 0.985 [0.976, 0.993] | 0.002 | 0.986 |
| TotalSegmentator `total_mr` | 0.914 [0.858, 0.959] | 0.073 | 0.921 |
| Baseline 3, two-stage | 0.909 [0.882, 0.933] | 0.048 | 0.911 |
| In-domain, gold plus silver, fold 0 | 0.590 [0.507, 0.678] | 0.157 | 0.584 |
| In-domain, gold plus silver, five folds | 0.587 [0.505, 0.674] | 0.180 | 0.579 |
| In-domain, gold only, fold 0 | 0.563 [0.482, 0.651] | 0.214 | 0.553 |
| Baseline 4, naive pooling | 0.535 [0.464, 0.609] | 0.207 | 0.514 |
| TotalSegmentator `vertebrae_mr` | 0.514 [0.502, 0.523] | 0.013 | 0.496 |
| VIBESegmentator | 0.222 [0.181, 0.267] | 0.135 | 0.167 |
| MRSegmentator | 0.010 [0.002, 0.021] | 0.024 | 0.017 |

These are within 0.003 of the numbers against Omar's points alone, because the two references carry the same levels and differ only in where the agreed points sit. B's folds 1 to 4 score 0.991 each.

## Result: the paired tests against Omar's points

These are the plan's primary family (Section 5.6), Holm-adjusted together, with B as the five-fold model in the level rows.

| B against | Metric | B minus the other | 95% interval | p | Holm p | Exams where B is higher, lower, equal |
|---|---|---|---|---|---|---|
| TotalSpineSeg | Level accuracy | -0.005 | -0.011 to 0.000 | 0.12 | 0.20 | 1, 5, 69 |
| SPINEPS | Level accuracy | +0.008 | -0.002 to +0.018 | 0.10 | 0.20 | 7, 1, 67 |
| TotalSegmentator `total_mr` | Level accuracy | +0.081 | +0.039 to +0.132 | 0.001 | 0.004 | 12, 0, 63 |
| TotalSegmentator `vertebrae_mr` | Level accuracy | +0.478 | +0.466 to +0.492 | 0.0005 | 0.0035 | 75, 0, 0 |
| VIBESegmentator | Level accuracy | +0.771 | +0.726 to +0.812 | 0.0005 | 0.0035 | 73, 0, 2 |
| MRSegmentator | Level accuracy | +0.982 | +0.969 to +0.992 | 0.0005 | 0.0035 | 75, 0, 0 |
| B's fold 0 against the gold plus silver in-domain fold 0 | Macro Dice, non-inferiority, margin 0.01 | -0.0061 | -0.0094 to -0.0033 | 0.0025, one-sided | 0.0075 | 12, 64, 0 |

**Exploratory, outside the family:** the five-fold Dice comparison is unchanged, at -0.0062 [-0.0106, -0.0030], which does not meet the margin.

**Against the merged reference** (`hatemmadi/spinebench-paired-tests-merged`, no errors):

| B against | Metric | B minus the other | 95% interval | p | Holm p | Exams where B is higher, lower, equal |
|---|---|---|---|---|---|---|
| TotalSpineSeg | Level accuracy | -0.0055 | -0.0118 to -0.0008 | 0.054 | 0.11 | 0, 5, 70 |
| SPINEPS | Level accuracy | +0.0079 | +0.0008 to +0.0165 | 0.054 | 0.11 | 7, 1, 67 |
| TotalSegmentator `total_mr` | Level accuracy | +0.079 | +0.037 to +0.131 | 0.002 | 0.006 | 12, 0, 63 |
| TotalSegmentator `vertebrae_mr` | Level accuracy | +0.479 | +0.468 to +0.492 | 0.0005 | 0.0035 | 75, 0, 0 |
| VIBESegmentator | Level accuracy | +0.771 | +0.726 to +0.812 | 0.0005 | 0.0035 | 73, 0, 2 |
| MRSegmentator | Level accuracy | +0.983 | +0.971 to +0.992 | 0.0005 | 0.0035 | 75, 0, 0 |
| B's fold 0 against the gold plus silver in-domain fold 0 | Macro Dice, non-inferiority, margin 0.01 | -0.0061 | -0.0094 to -0.0033 | 0.0025, one-sided | 0.0075 | 12, 64, 0 |

**How to read the two closest rows.** Against TotalSpineSeg and SPINEPS, the 95% intervals just exclude zero, in opposite directions. But the planned test gives p 0.054 for each, which is 0.11 after Holm's correction, so neither difference is significant. The intervals do suggest an order, with TotalSpineSeg about 0.005 ahead of B and B about 0.008 ahead of SPINEPS. TotalSpineSeg is never below B in any exam, and B is below it in 5.

## What the results show

- **The picture does not change with the reference.** Against Omar's human points, as against the AI-assisted ones:
  - B is level with TotalSpineSeg and SPINEPS, and better than the other four tools after Holm's correction.
  - Its Dice is non-inferior to the in-domain model's, narrowly.
- **Against the human read, the three leading models all score higher.** TotalSpineSeg goes from 0.973 to 0.997, B from 0.971 to 0.992 and SPINEPS from 0.967 to 0.984. `vertebrae_mr`, which made the candidates' bodies, scores lower: 0.514 against 0.537. The two references also differ in coverage: Omar placed 48 more points, most at T2-T3 and T3, over one exam fewer.
- **TotalSpineSeg is ahead of B by about 0.005 on average.**
  - Against Omar's points the interval reaches zero. B is lower in 5 of the 75 exams and higher in 1.
  - Against the merged reference the interval just excludes zero, with B lower in 5 exams and higher in none.
  - After Holm's correction neither difference is significant. There is no evidence that B is better, and TotalSpineSeg may be slightly ahead.
- **The headline claim is not supported.** It says "B identifies cervical levels more accurately than every public tool, against references no tool produced". Against a reference no tool produced, B ties the two best tools rather than beating them.
- **The narrower claim now rests on a human read:** B names cervical levels as accurately as the two best public tools and better than the other four, with Dice within 0.01 of an in-domain nnU-Net trained on CSpineSeg alone, fold 0 against fold 0. That read has one reader, and no person adjudicated.

## What these runs can and cannot support

- **Reference 1** is a single human read. It is the closest the project has to "references no tool produced", but the plan asked for two independent reads and adjudication (Section 5.5).
- **Reference 2** adds the AI candidates only where they agree with Omar, and resolves every disagreement by a rule in his favour. So it shows that the result does not depend on where the agreed points sit. It is not an independent check of Omar's levels.
- **The 19 level conflicts** were settled for Omar by the rule, not by anyone looking at the images. Hatem can still settle them by eye; with today's code that means adjudication files for those exams.

## Next

- **The claim:** Hatem and Hadi decide on the narrower claim.
- **The write-up:** the semester draft gets these results in place of its placeholder.
