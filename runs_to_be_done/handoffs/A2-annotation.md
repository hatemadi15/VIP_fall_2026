# A2: the annotation bundles (done 2026-11-13; kept for reference)

The bundles are in `hatemmadi/spinebench-annotation`, version 1.

**What:** one bundle per annotator for each round: the practice round (10 development exams chosen by the split manifest) and the test round (the 76 test exams). Each bundle holds:
- that annotator's worklist, in their own fixed order;
- the 3D Slicer point template;
- the images only, never masks or tool outputs.

They feed A8, the level points ([A8-points.md](A8-points.md)).
**The annotators are `a1` and `a2`, not names.** Any two team members can annotate: whoever takes bundle `a1` is annotator 1 and uses `a1` in every file name, and the same for `a2`. A third person adjudicates, as `adj`.
**Board row:** A2-annotation. **Accelerator:** None: CPU, no GPU quota. A few minutes: the smoke test made the 10-exam bundle in 16 seconds.

## The notebook

Follow the [common steps](README.md#every-run-step-by-step):

| Notebook name | `STAGE` | `OPTIONS` |
|---|---|---|
| `spinebench-annotation` | `"annotation"` | `{"annotators": ("a1", "a2"), "roles": ("practice", "test")}` |

```python
STAGE = "annotation"
OPTIONS = {"annotators": ("a1", "a2"), "roles": ("practice", "test")}
```

- **Attach:** `hatemmadi/spinebench-code` (version 17 or later) and `hatemmadi/duke-cspineseg-private`. Nothing else.
- **Settings:** Accelerator None; Internet on; Persistence off.

## What the log should say

A `split manifest: ...` line, then these four lines, then `done`. Sizes are approximate: the practice bundle was 35 MB in the smoke test.
```text
a1 practice: 10 images, 35 MB, missing 0
a2 practice: 10 images, 35 MB, missing 0
a1 test: 76 images, … MB, missing 0
a2 test: 76 images, … MB, missing 0
```

**Check:** 10 and 76 images, and `missing 0` on every line. Anything else: report it.

The Output tab then holds `annotation/a1_practice.zip`, `a1_test.zip`, `a2_practice.zip` and `a2_test.zip`. They contain CSpineSeg images: they stay in this private notebook, and only the annotators download them ([A8-points.md](A8-points.md)).

## When it finishes

1. Report it ([REPORTING.md](../REPORTING.md)): the four lines.
2. Share the notebook (Can view) with Hatem (`hatemmadi`) and with the people who take `a1`, `a2` and `adj`. If nobody has taken them yet, share it with the whole team ([usernames](README.md#sharing-a-notebooks-output)).
3. Tell the people who took the annotation roles on the board that the bundles are ready: their roles can start.
