# A4-vertebrae_mr: totalsegmentator-vertebrae_mr development body-rule tuning

- **Who:** Ranim.
- **Notebook:** `ranimtahmoush/spinebench-tune-vertebrae-mr`, version 1 (private).
- **Stage and options:** `tune`, `{"tool": "totalsegmentator-vertebrae_mr"}`.
- **Accelerator:** None (CPU).
- **Attached:** latest `hatemmadi/spinebench-code`; `hatemmadi/duke-cspineseg-private`; source notebooks ranimtahmoush/spinebench-tool-vertebrae-mr/2, youssufkarake/spinebench-tool-totalspineseg/1.
- **Submitted / completion observed (UTC):** 2026-11-21T18:16:45.003812+00:00 / 2026-11-21T18:38:03.193019+00:00.

## Result

Development-only tuning on 414 exams: chosen margin_mm=2.0; body Dice 0.6821, disc Dice 0.0000; 1.91 kB saved.

Aggregate result:
```json
{
  "parameter": "margin_mm",
  "best": 2.0,
  "exams": 414,
  "mean_body_dice": 0.6820648112500443,
  "mean_disc_dice": 0.0
}
```

## Problems

Private Can view sharing with `hatemmadi` was saved and verified on 21 November 2026. No test scores, patient-level files or raw errors are included here.

## Next

Hatem can review the private output; no early test scoring was run.
