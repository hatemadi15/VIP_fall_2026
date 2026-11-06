# A3: four tool runs (suggested: Hadi)

**What:** run four public segmentation tools on CSpineSeg's 490 usable expert exams, the 76 test exams first, and save their masks. These are benchmark A's last tool runs (plan, Section 5.2). TotalSpineSeg is done, and SPINEPS is running.
**Board rows:** A3-total_mr, A3-mrsegmentator, A3-vertebrae_mr, A3-vibesegmentator.
**Quota:** about 12 GPU-hours in all. An account runs at most two GPU sessions at once, so start the two longest, then the other two when those finish.

## The four notebooks

Follow the [common steps](README.md#every-run-step-by-step) once per row:

| Order | Notebook name | `STAGE` | `OPTIONS` | About |
|---|---|---|---|---|
| 1 | `spinebench-tool-total-mr` | `"tool"` | `{"tool": "totalsegmentator-total_mr"}` | 4 h |
| 1 | `spinebench-tool-mrsegmentator` | `"tool"` | `{"tool": "mrsegmentator"}` | 4 h |
| 2 | `spinebench-tool-vertebrae-mr` | `"tool"` | `{"tool": "totalsegmentator-vertebrae_mr"}` | 3 h |
| 2 | `spinebench-tool-vibesegmentator` | `"tool"` | `{"tool": "vibesegmentator"}` | 1 h |

For example, the first notebook's second cell reads:
```python
STAGE = "tool"
OPTIONS = {"tool": "totalsegmentator-total_mr"}
```

- **Attach, each:** `hatemmadi/spinebench-code` (version 16 or later) and `hatemmadi/duke-cspineseg-private`. Nothing else.
- **Settings:** GPU T4 x2; Internet on; Persistence off.

## What the log should say

Near the end, these lines, with your own times where `…` stands:
```text
totalsegmentator-total_mr on cuda, 2 GPUs at once: {'ok': 490, 'failed': 0, 'done_before': 0, 'not_started': 0} in … min
run log: 490 exams ok, 0 failed
seconds per exam: median …, min …, max …; … h in all
label values written: {…}
label values not in the label map: none
done
```

**Checks:**
- **The label line, for `vertebrae_mr`:** its full label list is known, so any value but `none` means it wrote a label its map does not know. Stop and report it. For the other three the line always reads `none`: they also label organs, which scoring ignores.
- **`N exams left`:** continue the run ([common steps](README.md#continuing-a-run-that-stopped-at-11-hours)). Not expected at these times.
- **Failed exams:** a run that ends with a few failed exams can be run again the same way, to retry them. The line `first failure, last part of the tool's output:` says why. Do not paste that line into the repository: it can hold an exam's file name ([REPORTING.md](../REPORTING.md)).
- **Provenance:** the output also holds `predictions/<tool>/provenance/`, the package versions and model hashes the paper's methods need. Nothing to do; it stays with the output.

## When each finishes

1. Report it ([REPORTING.md](../REPORTING.md)): the lines above and the output's size.
2. Share the notebook with Hatem (`hatemmadi`) and with whoever runs that tool's tuning (A4-total_mr, A4-mrsegmentator, A4-vertebrae_mr on the board's "Waiting" list). VIBESegmentator has no tuning.
3. On the board, move that tool's A4 row from "Waiting" to "Ready now": its tool run was all it waited on, since TotalSpineSeg's run, whose canal two of them borrow, is done.
