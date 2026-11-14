# B0: B's smoke test

**What:** B's stages have passed full runs on synthetic data but have never run on Kaggle (runbook, Section 3, "B's stages"). This test runs them on a few real cases first: (a) writes B's dataset from three training cases of each dataset, then (b) trains it for two tiny epochs. Its outputs are for checking only: never train or score on them.
**Board row:** B0-smoke. **Quota:** (a) none; (b) under an hour of GPU.
**Then:** once both pass, B's data runs can start ([B-data.md](B-data.md)).
**Done:** both steps passed on 2026-11-13, (b) on its second try (the board's Done rows). Run it again only after a change to B's stages.

## (a) The data, on CPU

Follow the [common steps](README.md#every-run-step-by-step):

| Notebook name | `STAGE` | `OPTIONS` |
|---|---|---|
| `spinebench-b-smoke-prepare` | `"b-prepare"` | `{"limit": 3}` |

```python
STAGE = "b-prepare"
OPTIONS = {"limit": 3}
```

- **Attach these six datasets** (B's data):
  - `hatemmadi/spinebench-code` (version 17 or later);
  - `hatemmadi/duke-cspineseg-private` (CSpineSeg);
  - `hatemmadi/openneuro-ds005616-whole-spine` (whole-spine);
  - `hatemmadi/spine-generic-multi-subject` (spine-generic; not the `-sourcedata` one);
  - `hatemmadi/spider-lumbar-spine-mri` (SPIDER);
  - `hatemmadi/openneuro-ds004507-neck-positions` (neck positions).
- **Settings:** Accelerator None; Internet on; Persistence off.

**The log should show:**
- `unpacking ds005616.tar.xz`, then `unpacking data-multi-subject.tar.xz`. They unpack to about 28 GB, which can take half an hour or more. Note how long, from the lines' times: every B data run repeats it.
- One `dataset:` line. If nothing was left out, it reads:
  ```text
  dataset: {'dataset': 'Dataset201_SpineB', 'training': 12, 'test': 2, 'cases': {'cspineseg test': 1, 'cspineseg train': 3, 'neck-positions test': 1, 'spider train': 3, 'spine-generic train': 3, 'whole-spine train': 3}, 'label_ids': 109, 'not_written': 0}
  ```
  It may end with `| N cases left out, listed in b_problems.csv`. That count is for the whole datasets, not the 14 cases, so report it. `b_problems.csv` names subjects and exams: it stays on Kaggle.
- nnU-Net's fingerprint, plan and preprocessing output, then `preprocessed Dataset201_SpineB into /kaggle/working/nnUNet_preprocessed/Dataset201_SpineB` and `done`.

**Stop and report if:**
- a dataset is missing from `cases`, above all `neck-positions test`: the stage skips neck positions without an error when that dataset is not attached;
- `not_written` is above 0;
- the log ends with `No space left on device`.

## (b) Two tiny epochs, on GPU

Once (a) has finished, make a second notebook:

| Notebook name | `STAGE` | `OPTIONS` |
|---|---|---|
| `spinebench-b-smoke-train` | `"nnunet-train"` | `{"dataset_id": 201, "trainer": "b", "smoke": True}` |

```python
STAGE = "nnunet-train"
OPTIONS = {"dataset_id": 201, "trainer": "b", "smoke": True}
```

- **Attach:** `hatemmadi/spinebench-code` (version 22 or later: with earlier versions the validation after training, or B's first training step, can run out of memory), `hatemmadi/duke-cspineseg-private`, and (a)'s output: Notebooks, your `spinebench-b-smoke-prepare`, latest version.
- **Settings:** GPU T4 x2; Internet on; Persistence off. It also runs with Accelerator None, using no quota: on 2026-11-13 it took 1 h 15 min on CPU, 62 min of it the validation.

**The log should show:**
- `training: nnUNetv2_train 201 3d_fullres 0 … on GPU 0`, or `… -device cpu on CPU` without a GPU;
- among nnU-Net's own lines, which carry its own date and time:
  - `B: rotation within 15 degrees; mirroring on axes (0,) only (left-right)`;
  - `B: sampling by protocol, power 0.5; loss weights {…}`;
  - after two epochs and the validation, `B: nnU-Net's 'Mean Validation Dice' above compares label IDs with fine classes and means nothing. For model choices: …`. After two tiny epochs the numbers mean nothing: do not report them;
- `fold 0: finished`, then `done`.
- In the version's Output tab, under `nnUNet_results/`, a `fold_0/validation/summary_b.json`.

**Stop and report if:**
- the mirroring line names any axes but `(0,)`: the data's voxel order went wrong;
- the log shows `failed with exit code -9`: the session ran out of memory;
- the 15-minute GPU line reads 0 % twice in a row: the run is stuck, so cancel it.

## When both finish

1. Report both in one report ([REPORTING.md](../REPORTING.md)): (a)'s `dataset:` line and left-out count, the unpacking time and the total time; (b)'s two `B:` lines and its last line.
2. Share both notebooks with Hatem (`hatemmadi`).
3. If both passed, start B's data runs ([B-data.md](B-data.md)).
