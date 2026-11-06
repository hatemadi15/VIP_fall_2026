# A4-tss: TotalSpineSeg's body rule (suggested: Youssuf)

**What:** TotalSpineSeg labels whole vertebrae, while CSpineSeg's masks hold vertebral bodies. Scoring keeps the bone in front of the spinal canal's front wall, shifted by a margin, as the body. This run fixes that margin on the 414 development exams, before any test score is read (plan, Section 5.2). It tries nine margins, from -4 to 4 mm, and keeps the one with the highest mean body Dice. Stage 10 (`score`) refuses to score TotalSpineSeg without it.
**Board row:** A4-tss. **Accelerator:** None: CPU, no GPU quota. An estimated hour or two.

## The notebook

Follow the [common steps](README.md#every-run-step-by-step):

| Notebook name | `STAGE` | `OPTIONS` |
|---|---|---|
| `spinebench-tune-totalspineseg` | `"tune"` | `{"tool": "totalspineseg"}` |

```python
STAGE = "tune"
OPTIONS = {"tool": "totalspineseg"}
```

- **Attach:** `hatemmadi/spinebench-code` (version 16 or later), `hatemmadi/duke-cspineseg-private`, and your TotalSpineSeg run: Notebooks, `youssufkarake/spinebench-tool-totalspineseg`, latest version (version 1).
- **Settings:** Accelerator None; Internet on; Persistence off.

## What the log should say

A block of JSON, then `done`:
```text
{
  "tool": "totalspineseg",
  "parameter": "margin_mm",
  "best": …,
  "results": [
    {"margin_mm": -4.0, "mean_body_dice": …, "mean_disc_dice": …, "exams": …},
    …
  ]
}
done
```

**Checks:**
- **`exams`:** about 414 for every margin. Far fewer means predictions or masks were not found: report it.
- **`best`:** one of the nine margins. If it is -4 or 4, the best margin may lie outside the range tried: report it, and Hatem decides whether to widen the range.
- These are development numbers, not test scores, so the whole JSON block can go in the report. The output's `tuning/totalspineseg_exams.csv` is per exam: it stays on Kaggle.

## When it finishes

1. Report it ([REPORTING.md](../REPORTING.md)): the JSON block, or at least `best` and its mean body and disc Dice.
2. Share the notebook with Hatem (`hatemmadi`). Stage 10 attaches it later.

## Also, before Fawzi and Ranim start A6

Share your data notebooks: `spinebench-prepare-mix` with Fawzi and `spinebench-prepare-gold` with Ranim (Share, their Kaggle usernames, Can view). Their training cannot start without it ([A6-train-f01.md](A6-train-f01.md)).
