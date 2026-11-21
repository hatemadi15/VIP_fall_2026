# A4-mrsegmentator: mrsegmentator development body-rule tuning

- **Who:** Ranim.
- **Notebook:** `ranimtahmoush/spinebench-tune-mrsegmentator`, version 1 (private).
- **Stage and options:** `tune`, `{"tool": "mrsegmentator"}`.
- **Accelerator:** None (CPU).
- **Attached:** latest `hatemmadi/spinebench-code`; `hatemmadi/duke-cspineseg-private`; source notebooks ranimtahmoush/spinebench-tool-mrsegmentator/2, youssufkarake/spinebench-tool-totalspineseg/1.
- **Submitted / completion observed (UTC):** 2026-11-18T20:07:00.637346+00:00 / 2026-11-21T18:16:34.486694+00:00.

## Result

Development-only tuning on 414 exams: chosen margin_mm=0.0; body Dice 0.2658, disc Dice 0.0000; 1.82 kB saved.

Aggregate result:
```json
{
  "parameter": "margin_mm",
  "best": 0.0,
  "exams": 414,
  "mean_body_dice": 0.2657613367909734,
  "mean_disc_dice": 0.0
}
```

## Problems

Private Can view sharing with `hatemmadi` was saved and verified on 21 November 2026. No test scores, patient-level files or raw errors are included here.

## Next

Hatem can review the private output; no early test scoring was run.
