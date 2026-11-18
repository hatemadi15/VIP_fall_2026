# Handoffs: how to start a run

Each sheet here holds everything needed to start one run, or one set of runs, cold: what to attach, the two lines to type, the settings, what the log should say and what to send back. The [board](../README.md) says which runs are ready and who has them. [REPORTING.md](../REPORTING.md) says how to report back.

Anyone can take any ready run: the board's "Ready now" lists the ones nobody has taken. The 2D models, one per person ([MODELS.md](../MODELS.md)), were dropped on 2026-11-17 with the 3D gate, so they have no start sheets.

| Sheet | Runs (board IDs) | Accelerator |
|---|---|---|
| [A8-points.md](A8-points.md) | A8-a1, A8-a2, A8-adj, A8-review-practice, A8-review-test, A9-finalize | None (3D Slicer on your own computer) |
| [B0-smoke.md](B0-smoke.md) | B0-smoke (a) and (b) | None, then GPU |
| [B-data.md](B-data.md) | B1-p1, B1-p2, B7-p1, B7-p2 | None |
| [B-train.md](B-train.md) | B3-folds (folds 1 and 2; folds 3 and 4), B7-train, B-indomain-112-f12 and -f34 | GPU |
| [A3-tools.md](A3-tools.md) | A3-total_mr, A3-mrsegmentator, A3-vertebrae_mr, A3-vibesegmentator | GPU |
| [A2-annotation.md](A2-annotation.md), [A4-spineps.md](A4-spineps.md), [A4-tss.md](A4-tss.md) | Done; kept for reference | None |
| [A6-train-f01.md](A6-train-f01.md), [A6-train-f234.md](A6-train-f234.md) | Dropped on 2026-11-17 (Hadi): the in-domain models on B's split replace M_gold and M_mix. Kept for reference | GPU |

## Once per person

1. **Kaggle:** verify your phone number (Kaggle settings, Phone verification). Without it, Kaggle allows neither GPUs nor internet.
2. **Datasets:** open each dataset your sheet lists while signed in. If a page says it is not found, Hatem has not added you yet: ask Hatem. Every team member is on all the project datasets, `hatemmadi/spinebench-code` and the points dataset `hatemmadi/cspineseg-level-points`.
3. **CSpineSeg:** your own MIDRC account with the CSpineSeg Data Use Agreement accepted ([runbook](../../docs/kaggle_runbook.md), Section 1).
4. **GitHub:** write access to `hatemadi15/VIP_fall_2026`, to update the board. Hadi, Omar, Ranim and Youssuf have it. Fawzi does not yet; [REPORTING.md](../REPORTING.md) says what to do until then.

## Every run, step by step

1. **Make the notebook,** one per run. On kaggle.com choose Create, then New Notebook, then File, then Import Notebook, and upload `kaggle/spinebench_on_kaggle.ipynb` from the repository (on GitHub, open the file and choose Download raw file). Before saving it the first time, rename it (click the title, top left) to the name your sheet gives. Other runs and the board find it by that name.
2. **Type the two lines.** In the second cell, replace `STAGE` and `OPTIONS` with your sheet's two lines. Change nothing else.
3. **Attach the inputs** (right panel, Add Input):
   - **Datasets:** search for each by name and add it. For `spinebench-code`, check that it is the latest version: 24 or later for B's runs, 17 or later for the rest.
   - **Another notebook's output:** choose Notebooks, find the notebook by its owner and name, and add its latest version. Someone else's notebook shows up only once they have shared it with you (below).
4. **Settings** (the Settings menu, or the right panel's session options):
   - Accelerator: what the sheet says, GPU T4 x2 or None;
   - Internet: on;
   - Persistence: off.
5. **Start it:** choose Save Version (top right), then Save & Run All (Commit), then Save. It runs in the background, so you can close the browser.
6. **Record it:** move its row to "Running now" on the board ([REPORTING.md](../REPORTING.md), step 1).
7. **Watch it:** open the notebook's page, then the running version, then its Logs. The lines that start with a time, such as `14:21:29 ...`, are the stage's own. The rest are installs and the tools' own output.
8. **A stuck run:** on GPU, the log prints each GPU's use every 15 minutes. If it reads 0 % twice in a row, the run is stuck: choose Cancel run on the running version and tell Hatem. A stuck run keeps using quota until its 12 hours are up.

## Sharing a notebook's output

A run that attaches another person's notebook needs that notebook shared with its runner. The owner opens the notebook, chooses Share, adds the runner's Kaggle username with "Can view", and leaves the notebook Private. Never make a notebook or its output public: outputs hold CSpineSeg-derived data and patient-level IDs.

When a run finishes, share its notebook the same way with Hatem (`hatemmadi`), so Hatem can check the log, and with whoever attaches it next (your sheet says who).

The team's Kaggle usernames (also in the [README](../../README.md#the-team-on-kaggle)):

| Name | Kaggle username |
|---|---|
| Hatem | `hatemmadi` |
| Youssuf | `youssufkarake` |
| Hadi | `hadihasan` |
| Omar | `omarelkaderi9` |
| Fawzi | `fawziaabed` |
| Ranim | `ranimtahmoush` |

## Continuing a run that stopped at 11 hours

Tool runs and training stop starting new work after 11 hours and save what they have; at 12 hours Kaggle stops a session itself and may save nothing. The log then says `N exams left` (a tool run) or `stopped at the time budget` (training). To continue:
1. open the same notebook, and choose Edit;
2. Add Input: Notebooks, this same notebook, its latest version;
3. change nothing else, then Save Version, Save & Run All (Commit) again.

The new version's log starts with `resuming: copied ... files`. Write the new version's number on the board.

## If it fails

Read the log's last lines first. The [runbook, Section 6](../../docs/kaggle_runbook.md#6-if-something-fails), lists the usual causes:
- `Attach ...`: an input is missing. Add it and run again.
- `pip` errors: Internet is off, or the phone number is not verified.
- `The rebuilt manifest's SHA-256 is ...`: stop and tell Hatem. Never run on a different split.

For anything else, stop, note the error on the board's row and tell Hatem ([REPORTING.md](../REPORTING.md), "When a run fails"). Do not change the code or the options to get past an error.
