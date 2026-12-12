# Paired tests: the plan's primary family, on the 76 test exams

- **Who:** Hatem
- **Asked by:** Hatem, 12 December: run the paired tests now, with level accuracy against the AI-assisted reference and labelled as such.
- **Notebook:** `hatemmadi/spinebench-paired-tests-airef`, version 1 (12 December, CPU, private).
- **What it runs:** spinebench's own `compare` command (`python -m spinebench compare`, code version 45), twice, on A10-test's per-exam tables. The seven p-values are then Holm-adjusted together, as the plan's primary family (Section 5.6).
- **Method:**
  - Each comparison is paired by exam, with a patient-level bootstrap of 2,000 resamples (seed 0).
  - Level accuracy uses a two-sided test of no difference.
  - Dice uses a one-sided non-inferiority test with a margin of 0.01. It passes when the lower end of the 95% interval is above -0.01.
- **Inputs:**
  - `hatemmadi/spinebench-code`, version 45;
  - `hatemmadi/spinebench-a10-test-airef`, whose output holds the 17 per-exam tables. That notebook is now `hatemmadi/spinebench-a10-test-a1ref`, and this run used its version 1.
- **Time:** under a minute of computation, under 10 minutes from push to finish; no errors.

## The level reference

The reference is the same as A10-test's: Ranim's AI-generated candidates, with bodies from TotalSegmentator `vertebrae_mr` and discs from `total_mr`. Hatem reviewed and approved them on 11 December. This makes it an AI-assisted reference, not an independent a2 set, and it was not adjudicated. It favours both TotalSegmentator tasks ([A10-test report](2026-12-11_A10-test-airef.md)). The Dice test does not use it.

## Result

| Comparison | Metric | B minus the other | 95% interval | p | Holm p | Exams where B is higher, lower, equal |
|---|---|---|---|---|---|---|
| B against TotalSpineSeg | Level accuracy | -0.002 | -0.010 to +0.006 | 0.58 | 0.76 | 3, 6, 67 |
| B against SPINEPS | Level accuracy | +0.004 | -0.004 to +0.013 | 0.38 | 0.76 | 4, 2, 70 |
| B against TotalSegmentator `total_mr` | Level accuracy | +0.069 | +0.027 to +0.122 | 0.005 | 0.015 | 10, 2, 64 |
| B against TotalSegmentator `vertebrae_mr` | Level accuracy | +0.434 | +0.414 to +0.451 | 0.0005 | 0.0035 | 76, 0, 0 |
| B against VIBESegmentator | Level accuracy | +0.740 | +0.690 to +0.785 | 0.0005 | 0.0035 | 74, 0, 2 |
| B against MRSegmentator | Level accuracy | +0.962 | +0.943 to +0.979 | 0.0005 | 0.0035 | 76, 0, 0 |
| B's fold 0 against the gold plus silver in-domain fold 0 | Macro Dice, non-inferiority, margin 0.01 | -0.0061 | -0.0094 to -0.0033 | 0.0025, one-sided | 0.0100 | 12, 64, 0 |

B in the level rows is the five-fold model, the final B. A p of 0.0005 is the floor of a 2,000-resample bootstrap.

**Exploratory, outside the family:** B's five folds against the gold plus silver model's five folds, macro Dice: -0.0062, interval -0.0106 to -0.0030, one-sided p 0.012. The lower end is below -0.01, so this side-by-side comparison does not meet the margin.

- **Dice is non-inferior, narrowly.**
  - B's fold 0 is 0.006 below the in-domain model's fold 0 and lower in 64 of the 76 exams. The interval excludes zero, so B is reliably a little lower.
  - The interval's lower end, -0.0094, clears the margin by 0.0006.
  - The SD of the paired differences is 0.0138, below the 0.018 that the A10-test report estimated a 0.006 gap would need.
- **The five-fold ensembles** show the same gap, -0.0062, but with a wider interval that crosses the margin. The plan names fold 0 against fold 0 as the confirmatory test (supervisor's review, 18 November), so the primary result stands. The paper should still show the five-fold comparison next to it.
- **Level accuracy:**
  - **Better than four tools:** after Holm's correction, B is better than both TotalSegmentator tasks, VIBESegmentator and MRSegmentator. `vertebrae_mr` labels no discs, so it misses every disc point.
  - **Level with the best two:** B shows no difference from TotalSpineSeg or SPINEPS. It names the levels exactly as they do in 67 and 70 of the 76 exams.

## The headline claim

The plan's claim (Section 5.3) is that "B identifies cervical levels more accurately than every public tool, against references no tool produced". These results do not support it, for two reasons:
- B is level with TotalSpineSeg and SPINEPS, not ahead of them.
- The reference was produced by tools (TotalSegmentator) and reviewed by one person, so it is not a reference that no tool produced.

The board's flag also applies: B learns CSpineSeg's levels partly from TotalSpineSeg.

On this reference, the results support a narrower claim:
- B names cervical levels as accurately as the two best public tools, and better than the other four.
- B's Dice stays within 0.01 of an in-domain nnU-Net trained on CSpineSeg alone, with fold 0 against fold 0.

Choosing between that claim and waiting for the human reference is for Hatem and Hadi.

## What this run can and cannot support

- **Dice:** the result stands on its own, because it does not use the level reference.
- **Level accuracy:** the results hold for this AI-assisted reference only.

## Next

- **The claim:** Hatem and Hadi decide between the narrower claim above and waiting for the human reference.
- **A human reference:** once Ranim's a2 test round is uploaded and Hatem has adjudicated, A9-finalize and A10-test run again on CPU, about 1.5 hours. This notebook then runs again on the new tables, in a few minutes.
- **Saved output:** `paired_tests/paired_tests.csv` and the `compare` tables, aggregates only. They stay on Kaggle with the rest.
