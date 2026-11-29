# Reporting a run back

Every run is reported here in the repository, on the [board](README.md), so that anyone can see what ran, what it gave and what comes next. Kaggle keeps the outputs; the repository keeps counts, times and checks only. Your run's sheet in [handoffs/](handoffs/README.md) says which log lines to look for.

## 1. When you start a run

Edit the board on GitHub: open `runs_to_be_done/README.md`, choose the pencil (Edit this file), and move the run's row from "Ready now" to "Running now". Fill in:
- **Who:** your name;
- **Started:** the date;
- **Notebook:** `<your Kaggle username>/<notebook name>`, version 1;
- **Expect:** the time and the end lines from your sheet.

Change the board's "Last updated" line, then choose Commit changes and "Commit directly to the main branch", with a message such as `Board: A3-total_mr started`. If GitHub says the file changed since you opened it, reload the page and make your edit again.

## 2. When it finishes

1. **Check the log** against your sheet's "What the log should say".
2. **Copy the stage's lines:** the version's Logs, the lines that start with a time (`14:21:29 ...`), plus any lines your sheet names, such as B's `B: ...` lines. Copy counts, times and checks only (below).
3. **Share the notebook** with Hatem (`hatemmadi`, Can view) and with whoever attaches it next; your sheet says who.
4. **Write a report** when the result needs more than one line: on GitHub, open `runs_to_be_done/reports/`, choose Add file, then Create new file, name it `<date>_<run ID>.md` (for example `2026-11-07_A3-total_mr.md`), paste in the [template](report_template.md) and fill it in. A batch of runs can share one report.
5. **Update the board,** in the same commit or the next: move the row to "Done" with the date, the notebook and its last version, and one line of result, for example `490 of 490 exams, none failed; median 70 s per exam; no unknown labels`. Link the report, if there is one, from that line.
6. **Move what comes next:**
   - A run that stopped at 11 hours (`N exams left`, or a fold `stopped at the time budget`): put its continuation under "Running now" if you start it right away, or under "Ready now" if not.
   - A "Waiting" row that waited only on your run: move it to "Ready now", and say so in the commit message.
   - Rows that wait on a decision of Hatem's stay where they are.

## 3. When a run fails

- Leave the row under "Running now", and add `failed: <what went wrong>` to its Expect column.
- Write a report with what the log says, under "Problems", and tell Hatem.
- Do not rerun with changed options or code. The [runbook, Section 6](../docs/kaggle_runbook.md#6-if-something-fails), lists the fixes that need no change, such as attaching a missing input.

## What never goes in the repository

- **Test scores of any kind,** until the board says a run that reads them is ready (plan, Section 5.1). None of the runs ready now produces one. Later, for B's training runs, report only the `for_selection` numbers: the per-protocol ones include spine-generic, one of B's tests.
- **Patient-level names:** patient IDs, exam, series or subject names, and file names or paths that contain them. A tool's error output often holds a file name, and so does the line `first failure, last part of the tool's output:`. Describe the error in your own words instead of pasting it, for example "CUDA out of memory on one exam".
- **Patient-level files** from the outputs: `run_log.csv`, `*_exams.csv`, `b_problems.csv`, `nnunet_problems.csv`, the split manifest, `case_id_mapping.json`, images and masks. They stay on Kaggle.
- **Screenshots** of the Output tab or of an image viewer: they show exam names.
- **Credentials:** Kaggle API tokens and passwords. Kaggle usernames and notebook names are fine.

## If you cannot edit the repository

Every team member, Fawzi included, can edit the repository (checked 2026-11-29). If you cannot, send your filled-in report and board change to Hatem or to a teammate who has access, who commits them with your name in the message.
