# A4-spineps: SPINEPS's endplate rule (done 2026-11-08; kept for reference)

**What:** CSpineSeg's disc label includes the endplates next to each disc. SPINEPS labels endplates separately. This run decides, on the 414 development exams and before any test score is read (plan, Section 5.2), whether SPINEPS's endplates join their disc or are dropped. It keeps the option with the higher mean disc Dice; a tie goes to "disc". Stage 10 (`score`) refuses to score SPINEPS without it.
**Board row:** A4-spineps. **Accelerator:** None: CPU, no GPU quota. TotalSpineSeg's tuning took 19 minutes; this one should take under an hour.
**Needs code version 17 or later:** from 17, SPINEPS's values 101, 225 and 226 score as discs without a level ([review](../reports/2026-11-07_A3-spineps-2_review.md)). Version 16 would count them as background.

## The notebook

Follow the [common steps](README.md#every-run-step-by-step):

| Notebook name | `STAGE` | `OPTIONS` |
|---|---|---|
| `spinebench-tune-spineps` | `"tune"` | `{"tool": "spineps"}` |

```python
STAGE = "tune"
OPTIONS = {"tool": "spineps"}
```

- **Attach:**
  - `hatemmadi/spinebench-code`: check in the Input panel that it is version 17 or later;
  - `hatemmadi/duke-cspineseg-private`;
  - your SPINEPS run: Notebooks, `youssufkarake/spinebench-tool-spineps`, version 2, which holds all 490 exams. Not version 1, which holds only 254.
- **Settings:** Accelerator None; Internet on; Persistence off.

## What the log should say

A `split manifest: ...` line, then a block of JSON, then `done`:
```text
{
  "tool": "spineps",
  "parameter": "spineps_endplates",
  "best": "disc" or "background",
  "results": [
    {"spineps_endplates": "disc", "mean_disc_dice": …, "mean_body_dice": …, "exams": …},
    {"spineps_endplates": "background", "mean_disc_dice": …, "mean_body_dice": …, "exams": …}
  ]
}
```

**Checks:**
- **`exams`:** about 414 for both options. Far fewer means predictions or masks were not found: report it.
- These are development numbers, not test scores, so the whole JSON block can go in the report. The output's `tuning/spineps_exams.csv` is per exam: it stays on Kaggle.

## When it finishes

1. Report it ([REPORTING.md](../REPORTING.md)): the JSON block.
2. Share the notebook with Hatem (`hatemmadi`). Stage 10 attaches it later.
