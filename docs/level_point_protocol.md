# Level-point annotation protocol

**For:** the two team annotators and the adjudicator who build the level reference for directions A and B ([plan, Section 5.5](complementary_datasets_and_paper_direction.md#55-annotation-team-level-points-with-optional-radiologist-reading)).
**Status:** version 1, 2026-10-30. Two rules are confirmed: annotators see the image only (Blinding), and place no disc point where no disc remains (Special cases). The practice round may refine the other rules before anyone opens a test exam; record each change and its date here.
**Tools:** 3D Slicer 5.x (record the exact version you use) and `python -m spinebench points` ([toolkit guide](spinebench.md)).

## What the points are for

Each of the 76 test exams gets one point per vertebral body and one per disc, each named by its level. These points are the only level reference that no segmentation tool produced. They are used to:
- score whether a tool or model names each level correctly (a point counts as right when it falls inside a predicted structure of the right kind and level);
- give CSpineSeg's level-less expert masks level names, so Dice can be reported per level.

A wrong level name costs more than an imprecise position. Count carefully; positions only need to be well inside the structure.

## Before you start

- Create your own MIDRC account and accept the CSpineSeg Data Use Agreement. Open exams only where the team keeps the data (the private Kaggle copy or AUB storage), never on a personal device.
- Wait until the IRB determination is recorded (plan, Section 6).
- Points files and the flags sheet are derived data: keep them with the data, never in Git.
- Use your own short initials (for example `ha`) in every file name.

## Blinding

- Annotate on your own. Do not look at the other annotator's points or discuss exams until both of you have finished all 76.
- Load the **image only**: not the expert mask, and never a tool's output. The check step afterwards uses the mask to flag points that land outside the expert structures, and the adjudicator reviews those flags.
- Work through the exams in the order of your own worklist. Each annotator's order is different and fixed.

## Setting up

1. Get your worklist (the exams, your order, the file names and the flag columns):
   `python -m spinebench points worklist --manifest cspineseg_split_manifest.tsv --annotator ha --output worklist_ha.csv`
2. Get the point template once:
   `python -m spinebench points template level_points_template.mrk.json`
   It holds the labels C2, C2-C3, C3, C3-C4, ... T2-T3, T3, all unplaced.

## Per exam

1. Load the exam's image (the `nifti_file` in the worklist) into Slicer, then the template (drag and drop both). Note the start time.
2. Find the **mid-sagittal slice**: the one showing the spinal cord, the spinous processes and the dens. Scroll a few slices either side whenever a structure is unclear.
3. **Find C2.** C2 (the axis) carries the dens, the peg that rises behind the small anterior arch of C1. C1 has no body and gets no point. Never count upward from the bottom of the image, because the field of view varies.
4. **Count down.** C3, C4, C5, C6, C7, T1, ... Cross-check C7, whose spinous process is usually the longest in the neck. If you lose count, go back to C2 and count again.
5. **Place the points.** In the Markups module, select the point list; each unplaced label in the control-point table can be placed by clicking its place button and then the image. If your Slicer version does not show unplaced points, place points one at a time and rename each one to its template label.
   - **Body point:** the centre of the vertebral body on the mid-sagittal slice, well inside the cortex.
   - **Disc point:** the centre of the disc space, midway between the two endplates.
   - Place every body that lies completely inside the field of view, from C2 down to T3 at most, and every disc between two placed bodies.
   - Leave unplaced any label the exam does not show. Do not delete template points.
6. **Special cases.**
   - **Fused segments (block vertebrae):** place a body point in the part belonging to each level, using the remnant disc line or the waist of the block to divide it. Place no disc point where no disc tissue remains. Tick `fusion` and name the levels in `notes`.
   - **Surgery:** where a cage or graft replaces a disc, place no disc point there; still place the body points. Tick `hardware` and `postoperative`.
   - **The image ends above T1:** place what is visible and tick `fov_ends_above_T1`.
   - **You cannot find C2 with confidence**, or the image cannot be read: place nothing, tick `not_assessable` and say why in `notes`.
7. **Save** the point list as a `.mrk.json` file under the `points_file` name in your worklist (`<exam>_<initials>.mrk.json`). Fill in the flags and notes in your worklist copy and log the minutes spent.

## Practice round

Before the test exams, both annotators label the 10 practice exams. These are development exams chosen by the split manifest, never test exams:
`python -m spinebench points worklist --manifest cspineseg_split_manifest.tsv --annotator ha --role practice`

Compare each practice exam (next section), meet, go through every disagreement together, and settle any rule this protocol leaves open. Then start the test exams.

## Checks, comparison and adjudication

- **Check every file** as soon as it is saved. Errors (an unknown or duplicate label, a point outside the image) must be fixed; warnings go to the adjudicator:
  `python -m spinebench points check <exam>_ha.mrk.json --image <exam>.nii.gz --reference <exam>_SEG.nii.gz`
- **Compare** the two annotators' files for each exam after both have finished everything:
  `python -m spinebench points compare <exam>_ha.mrk.json <exam>_rk.mrk.json --output <exam>_compare.csv`
  Each label comes out as `agree` (same label within 5 mm), `position` (same label, farther apart), `shift` (a different label sits where the first annotator put this one, which is the off-by-one counting error), `only_a` or `only_b`.
- **Adjudicate.** The third team member opens each exam with any status other than `agree`, looks at both annotators' points, and places only the disputed labels in `<exam>_adj.mrk.json`, following this protocol. A radiologist may do this instead if one is available, and checks the fused and post-operative exams.
- **Merge** into the final points:
  `python -m spinebench points merge <exam>_ha.mrk.json <exam>_rk.mrk.json --adjudicated <exam>_adj.mrk.json --output <exam>_final.mrk.json`
  Agreed labels take the mean of the two positions, and the adjudicator's labels override. The command exits with an error while any disagreement is unresolved.
- **Report** inter-annotator agreement before adjudication: the counts per status, and the median and 95th-percentile distance (the compare command prints them).

## Time

Expect about 3 to 5 minutes per exam per annotator, so about 4 to 6 hours each for the 76 exams. Log the real times: the paper reports them.
