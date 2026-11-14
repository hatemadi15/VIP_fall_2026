# A8: the level points (annotators `a1` and `a2`, and the adjudicator)

**What:** CSpineSeg's expert masks mark bodies and discs but not their levels. These points are the level reference that A's headline score, and B's, are measured against (plan, Section 5.5). Two annotators each place one named point per vertebral body and per disc on the 76 test exams. A third person settles their disagreements. The [protocol](../../docs/level_point_protocol.md) has every rule; this sheet is the order of the steps.
**Three roles, any three different people:** annotator 1 (`a1`), annotator 2 (`a2`) and the adjudicator (`adj`). Nobody adjudicates their own points.
**Time:**
- each annotator: about an hour for the practice round, then 4 to 6 hours for the 76 test exams;
- the adjudicator: depends on the disagreements, probably an hour or two.

**Board rows:**
- the roles: A8-a1, A8-a2 and A8-adj;
- the Kaggle runs: A8-review-practice, A8-review-test and A9-finalize.

## Before you start (all three)

1. **Take your role** on the board: write your name on A8-a1, A8-a2 or A8-adj.
2. **Access:** the IRB and MIDRC approvals are in place (Hatem, 2026-11-12). The protocol's [Before you start](../../docs/level_point_protocol.md#before-you-start) lists the rest.
3. **3D Slicer 5.x** on your own computer. Note the version; the paper reports it.
4. **Read the protocol** once, all of it. It takes about ten minutes.
5. **The bundles:** they are in `hatemmadi/spinebench-annotation` (made 2026-11-13), shared with Omar, Fawzi and Ranim (Can view) on 2026-11-14. If you take a role later, ask Hatem to share it with you.

## Annotators `a1` and `a2`

1. **Download your two bundles** from the A2 notebook's Output tab: `a1_practice.zip` and `a1_test.zip`, or `a2_...`. Unzip them on your own computer only, and share them with no one.
2. **Practice round, 10 exams.**
   - Work in your worklist's order and follow the protocol's "Per exam" steps.
   - Save each point list under the name in the worklist's `points_file` column, for example `<exam>_a1.mrk.json`.
   - Fill in the flags and the minutes in the worklist.
3. **Upload the practice round** when all 10 are done:
   - on Kaggle, open `hatemmadi/cspineseg-level-points` and choose New Version;
   - add your 10 `.mrk.json` files and `worklist_a1_practice.csv` (or `a2`'s), in a folder `a1/` (or `a2/`);
   - keep the files already there, and save.
4. **Practice review:** once both annotators have uploaded, anyone runs A8-review-practice (below).
5. **Meet, all three:** go through every disagreement in its `adjudication.csv` and settle any rule the protocol leaves open. Record each change, with its date, in the protocol's status line.
6. **Test round, 76 exams:** the same steps, on your own. Do not discuss exams with anyone until both annotators have uploaded.
7. **Upload the test round** the same way: 76 `.mrk.json` files and `worklist_a1_test.csv`.
8. **Fix errors:** if A8-review-test's `issues.csv` lists errors in your files, fix them and upload again before adjudication starts.

## The Kaggle runs (anyone, CPU)

Follow the [common steps](README.md#every-run-step-by-step):

| When | Board ID | Notebook name | `STAGE` | `OPTIONS` |
|---|---|---|---|---|
| Both practice rounds uploaded | A8-review-practice | `spinebench-points-review-practice` | `"points-review"` | `{"annotators": ("a1", "a2"), "role": "practice"}` |
| Both test rounds uploaded | A8-review-test | `spinebench-points-review` | `"points-review"` | `{"annotators": ("a1", "a2")}` |
| Adjudication uploaded | A9-finalize | `spinebench-points-finalize` | `"points-finalize"` | `{"annotators": ("a1", "a2")}` |

- **Attach, each:** `hatemmadi/spinebench-code` (version 17 or later), `hatemmadi/duke-cspineseg-private`, and `hatemmadi/cspineseg-level-points` (latest version).
- **Settings:** Accelerator None; Internet on; Persistence off.
- **The log:**
  - a review ends with `N exams compared; N errors; N labels to adjudicate (points_review/<role>/adjudication.csv)`;
  - finalize ends with `N exams final; N still open`.
- **The tables** (`issues.csv`, `agreement.csv`, `adjudication.csv`) are in the version's Output tab, where Kaggle shows them. They name exams: they stay on Kaggle. Share each review notebook with the three of you.

## Adjudicator `adj`

1. **After A8-review-test,** open its `adjudication.csv`: the exams and labels that need a decision.
2. **Images:** download `a1_test.zip` from the A2 notebook, for its images and template; ignore its worklist.
3. **Points:** download both annotators' files for those exams from `hatemmadi/cspineseg-level-points`.
4. **For each listed exam:**
   - load the image, both annotators' files and the template;
   - place each disputed label that exists, following the protocol, and leave unplaced any you reject;
   - save the file as `<exam>_adj.mrk.json`.
5. **Upload** all your `_adj` files in a folder `adj/`: New Version, keeping the files already there.
6. **Then** anyone runs A9-finalize.

Everyone deletes the images from their computer once adjudication is done.

## What to report

[REPORTING.md](../REPORTING.md) as for any run, counts only:
- **each annotator:** the median minutes per exam, the Slicer version, and how many exams got each flag;
- **each review run:** its last log line;
- **A9-finalize:** its last log line.

Never report an exam's name, a screenshot of an image, or the tables themselves.
