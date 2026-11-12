# Level-point annotation protocol

**For:** the two team annotators and the adjudicator who build the level reference for directions A and B ([plan, Section 5.5](complementary_datasets_and_paper_direction.md#55-annotation-team-level-points-with-optional-radiologist-reading)).
**Status:** version 1.1, 2026-11-07: the annotators are `a1` and `a2`, not initials, so any two team members can take the bundles. Version 1, 2026-10-30. Two rules are confirmed: annotators see the image only (Blinding), and place no disc point where no disc remains (Special cases). The practice round may refine the other rules before anyone opens a test exam; record each change and its date here.
**Tools:** 3D Slicer 5.x (record the exact version you use) and `python -m spinebench points` ([toolkit guide](spinebench.md)).

## What the points are for

Each of the 76 test exams gets one point per vertebral body and one per disc, each named by its level. These points are the only level reference that no segmentation tool produced. They are used to:
- score whether a tool or model names each level correctly (a point counts as right when it falls inside a predicted structure of the right kind and level);
- give CSpineSeg's level-less expert masks level names, so Dice can be reported per level.

A wrong level name costs more than an imprecise position. Count carefully; positions only need to be well inside the structure.

## Before you start

- Create your own MIDRC account and accept the CSpineSeg Data Use Agreement.
- Annotation is the one step that runs off Kaggle, because 3D Slicer needs a desktop. Keep your bundle (below) only on a computer the team lead has approved under the DUA, share it with no one, and delete the images once adjudication is done.
- The IRB and MIDRC approvals were confirmed on 2026-11-12 (plan, Section 6).
- Points files and the flags sheet are derived data: keep them in the team's private Kaggle points dataset, never in Git.
- Use your annotator ID in every file name: `a1` or `a2`, the bundle you took. The adjudicator uses `adj`.

## Blinding

- Annotate on your own. Do not look at the other annotator's points or discuss exams until both of you have finished all 76.
- Load the **image only**: not the expert mask, and never a tool's output. The check step afterwards uses the mask to flag points that land outside the expert structures, and the adjudicator reviews those flags.
- Work through the exams in the order of your own worklist. Each annotator's order is different and fixed.

## Setting up

1. Get your bundles from the `annotation` stage's notebook ([runbook](kaggle_runbook.md); [start sheet](../runs_to_be_done/handoffs/A2-annotation.md)): `a1_practice.zip` and `a1_test.zip`, or `a2_...`. Each holds:
   - your worklist: the exams in your own fixed order, the points file names and the flag columns;
   - the point template, `level_points_template.mrk.json`, with the labels C2, C2-C3, C3, C3-C4, ... T2-T3, T3, all unplaced;
   - your exams' images, in `images/`.
2. Unzip them on your approved computer.

## Per exam

1. Load the exam's image (`images/<nifti_file>` from your bundle) into Slicer, then the template (drag and drop both). Note the start time.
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
7. **Save** the point list as a `.mrk.json` file under the `points_file` name in your worklist (`<exam>_a1.mrk.json` or `<exam>_a2.mrk.json`). Fill in the flags and notes in your worklist copy and log the minutes spent.

## Practice round

Before the test exams, both annotators label the 10 practice exams in their `_practice.zip`. These are development exams chosen by the split manifest, never test exams. Upload the points and run the review (next section) with `"role": "practice"`. Then meet, go through every disagreement together, and settle any rule this protocol leaves open. Then start the test exams.

## Checks, comparison and adjudication

- **Check as you go (optional, on your computer):** with the repository and `pip install -r spinebench/requirements.txt`, check each file as you save it:
  `python -m spinebench points check <exam>_a1.mrk.json --image images/<exam>.nii.gz`
  It finds unknown or duplicate labels, levels out of order, gaps, and points outside the image. The check against the expert mask runs on Kaggle.
- **Upload** your `.mrk.json` files and your filled worklist to the team's private Kaggle dataset `hatemmadi/cspineseg-level-points`, in a folder `a1/` or `a2/` ([runbook](kaggle_runbook.md)). Upload only when you have finished all your exams, so neither annotator sees the other's work early.
- **Review on Kaggle.** The `points-review` stage checks every file against its image and expert mask, and compares the two annotators. It writes three tables:
  - `issues.csv`: errors to fix and warnings for the adjudicator;
  - `agreement.csv`: one row per exam;
  - `adjudication.csv`: every label that needs a decision.

  Each label's status is one of:
  - `agree`: the same label within 5 mm;
  - `position`: the same label, farther apart;
  - `shift`: a different label sits where the first annotator put this one, which is the off-by-one counting error;
  - `only_a` or `only_b`: placed by one annotator only.
- **Adjudicate.** The third team member opens each exam in `adjudication.csv`, starting from the template, and looks at both annotators' points. They place each disputed label that exists, following this protocol, and leave unplaced any disputed label they reject. Save the file as `<exam>_adj.mrk.json` and upload it to the points dataset's `adj` folder. A radiologist may do this instead if one is available, and checks the fused and post-operative exams.
- **Finalize on Kaggle.** The `points-finalize` stage writes `<exam>_final.mrk.json` for every exam:
  - agreed labels take the mean of the two positions;
  - adjudicated labels override;
  - disputed labels the adjudicator left unplaced are dropped.

  An exam with a disagreement nobody adjudicated gets no final file and is listed in `points_still_open_test.csv`.
- **Report** inter-annotator agreement before adjudication, from `agreement.csv`: the counts per status, and the median and 95th-percentile distance.

For a single exam, `python -m spinebench points compare` and `points merge` do the same steps by hand.

## Time

Expect about 3 to 5 minutes per exam per annotator, so about 4 to 6 hours each for the 76 exams. Log the real times: the paper reports them.
