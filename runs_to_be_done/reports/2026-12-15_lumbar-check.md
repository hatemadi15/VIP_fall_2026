# The lumbar check: why B fails below the thoracic spine

- **Who:** Hatem.
- **Asked by:** Hadi, 15 December. His question: is it only neck discs? B trained on whole-spine and lumbar data, yet every evaluation covers C2 to T3, and on whole-spine L3 scores 0.119 and L4 to S1 close to 0.
- **B is frozen.** This check reads B's existing out-of-fold predictions and trains nothing.
- **Notebook:** `hatemmadi/spinebench-lumbar-check`, version 1 (15 December, CPU, private). Its own functions are in the notebook, and spinebench came from code version 45.
- **Inputs:**
  - `hatemmadi/spinebench-b-collect`, B's out-of-fold predictions (arm `b`, each case predicted by the fold model that never saw it);
  - `hatemmadi/openneuro-ds005616-whole-spine`;
  - `hatemmadi/spider-lumbar-spine-mri`;
  - `hatemmadi/spinebench-code`.
- **Time:** 19:21 to 19:45 UTC, 12 minutes of it unpacking whole-spine. No errors.
- **Output:** counts and aggregates only, in `docs/report/tables/lumbar_check_summary.json`.

## What it measures

- **whole-spine** (56 subjects, anatomical levels):
  - **The name:** for every labelled vertebra and disc, the level B names it, by most voxels, against the truth.
  - **Coverage:** the share of the structure B segments as any vertebra or disc.
  - **Level-agnostic Dice** for each region, within that region's head-to-foot extent.
- **SPIDER** (210 lumbar T2 scans, levels numbered from the bottom):
  - **Level-agnostic Dice** of vertebrae and of discs, within the labels' head-to-foot extent;
  - **B's names** for the lowest three discs and vertebrae;
  - **The geometry:** whether the lowest disc lies below the lowest vertebra.

## Result

**B segments the lumbar spine well.**

| Level-agnostic Dice (mean) | Cervical | Thoracic | Lumbar |
|---|---|---|---|
| whole-spine, vertebrae (56 subjects) | 0.766 | 0.857 | 0.832 |
| whole-spine, discs | 0.784 | 0.842 | 0.824 (53 subjects) |

On SPIDER's 210 scans, level-agnostic Dice is 0.927 for vertebrae (median 0.932) and 0.901 for discs (median 0.913).

**B names the lumbar spine wrong.** On whole-spine, out of fold:

| Vertebra | Named right | Subjects with it labelled | Most common error |
|---|---|---|---|
| C1 to T3 | All | 56 each | None |
| T4 to T12 | 45 to 55 of 56 | 56 each | One level off, either way |
| L1 | 42 | 56 | One level off (7 up, 7 down) |
| L2 | 38 | 53 | One level higher up (13) |
| L3 | 5 | 38 | One level higher up (31) |
| L4 | 0 | 22 | Two levels higher up (14) |
| L5 | 0 | 11 | Three or more higher up (7) |
| S1 | 0 | 4 | Three or more higher up (4) |

- **Where the first wrong name falls,** per subject:
  - none in 11 subjects;
  - L3 in 19;
  - L2 in 6;
  - T5 in 6;
  - elsewhere in 14.
- **The discs follow the vertebrae.** C2-C3 to T3-T4 are named right in every subject. L3-L4, L4-L5 and L5-S1 are never named right.
- **On SPIDER the names are arbitrary.**
  - **The lowest disc** is called "C7-T1" in 68 of the 210 scans, "C6-C7" in 56, "T4-T5" in 42 and "L2-L3" in 37.
  - **The lowest vertebra** is called "L1" in 85, "L2" in 80, "T12" in 42 and "L3" in 3.
- **SPIDER's lowest disc lies below its lowest vertebra in all 210 scans.** Its numbering therefore starts at L5-S1 and L5 in the usual anatomy.

## What it means

- **The failure is in naming, not in segmentation.** B finds and outlines lumbar vertebrae and discs about as well as cervical ones.
- **B was almost never taught the lumbar names.**
  - Its level names come from whole-spine and spine-generic only.
  - spine-generic is cervical and upper thoracic.
  - whole-spine's labels reach L4 in 22 subjects, L5 in 11 and S1 in 4.
  - SPIDER's numbers are relative and masked out of the level loss. On SPIDER any name cost nothing, so B learnt none.
- **This is consistent with the scope.** Every test and the level range (C2 to T4, decided on 16 November) are cervical. The claim says "names cervical levels".

## The fix, not done

- **Anchor SPIDER's numbering at L5-S1:** disc 1 becomes L5-S1 and vertebra 1 becomes L5, with a check for transitional vertebrae.
- **Retrain B** so that 210 lumbar scans teach the lumbar names.
- **The cost:** about 30 GPU-hours per fold. That is a new model, not a change to the frozen B.
