# A3-spineps-2: review of the result, and SPINEPS's three unmapped labels

- **Who:** Hatem, reviewing Youssuf's run ([Youssuf's report](done_report.md))
- **Notebook:** `youssufkarake/spinebench-tool-spineps`, version 2
- **Stage and options:** `"tool"`, `{"tool": "spineps"}`
- **Accelerator:** GPU T4 x2
- **Attached:** spinebench-code (the version current that morning, before 16); CSpineSeg; this notebook's version 1
- **Started and ended:** 09:39:10 to 19:51:02 in the log (UTC), on 2026-11-06

## Result
- `resuming: copied 511 files from the attached output`, so version 1's 254 exams were saved and carried forward.
- `spineps on cuda, 2 GPUs at once: {'ok': 236, 'failed': 0, 'done_before': 254, 'not_started': 0} in 610.7 min`.
- `run log: 490 exams ok, 0 failed`. Seconds per exam: median 311, min 198, max 400, so 41.88 exam-hours over both sessions, with two exams at once.
- Provenance: 956 package versions and 8 model files recorded.
- **Saved output:** 69.48 MB.
- **Split check:** every stage stops if the split manifest's SHA-256 differs from the recorded one, so a run that finishes has passed it. From code version 17 the log also says so, on a `split manifest: ...` line.

## The three labels
`label values not in the label map: ['main:101', 'main:225', 'main:226']`. SPINEPS 2.1.3's own code (`spineps/phase_post.py`, `add_ivd_ep_vert_label`) explains them:
- **101:** SPINEPS numbers each disc after the vertebra whose body centre lies just above it. A disc-labelled piece above every vertebra's centre gets the top vertebra's number minus one. It never labelled C1 here (value 1 never appears), so a disc-labelled piece above C2's body centre becomes 101, "the disc below C1". There is no C1-C2 disc.
- **225 and 226:** on MRI, both endplates around disc 100 + X get 200 + X (a FIXME in that function says so). These are endplates beside vertebrae that SPINEPS named L6 (25) and S1 (26).

**Decision (2026-11-07):** all three score as discs without a level, by what SPINEPS says they are:
- For Dice they are disc voxels.
- At a level point they score "no level".
- 225 and 226, being endplates, follow the endplate option like every other endplate. That option is still tuned on development exams (A4-spineps).

The same holds for 125, 126 and 128, which SPINEPS can write but did not. The decision was taken from SPINEPS's source, before any of its scores was read; per-exam counts were not looked at either, since they include test exams. Code version 17 carries it (`spinebench/labelmaps.py`).

**What the values also show:** in these cervical exams, SPINEPS named some vertebrae L1 to L6 and S1 (values 20 to 26). Its level numbering therefore fails on some exams. Level accuracy will measure how often.

## Problems
- None in the run.
- A4-tss finished (Youssuf's report), but its chosen margin is not on the board yet. Its notebook is not shared with `hatemmadi`.

## Next
- A4-spineps is ready: [handoffs/A4-spineps.md](../handoffs/A4-spineps.md).
- Youssuf adds A4-tss's `best` line and shares its notebook with `hatemmadi`.
