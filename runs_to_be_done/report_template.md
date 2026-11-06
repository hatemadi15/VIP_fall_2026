# Run report template

Copy this into `runs_to_be_done/reports/<date>_<run ID>.md`, fill it in, and link it from the board's "Done" row. Counts, times and checks only: never a test score, a patient ID, an exam name or anything else patient-level.

```markdown
# <run ID>: <what ran>

- **Who:** <name>
- **Notebook:** <owner/slug>, version <n>
- **Stage and options:** "<stage>", {...}
- **Accelerator:** GPU T4 x2 / None
- **Attached:** spinebench-code version <n>; <datasets and notebook outputs, with versions>
- **Started and ended:** <from the log, with the time zone>

## Result
- <the stage's summary lines from the log: exams ok, failed and left; seconds per exam; label check; dataset counts; folds finished>
- **Saved output:** <size, from the notebook's Output tab>

## Problems
- <none, or what went wrong and what the log said>

## Next
- <a continuation, a follow-up run, or a decision someone owes>
```
