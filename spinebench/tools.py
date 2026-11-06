"""Run the public tools on CSpineSeg exams one at a time, resumably (Section 5.2 of the plan).

Each exam's image is copied to a scratch folder as sub-x<NNNN>_T2w.nii.gz, a BIDS-style name every tool
accepts, and the tool runs on it there. Its output goes to <out>/<stem>.nii.gz, named after the exam's image,
which is what python -m spinebench evaluate looks for by default; SPINEPS's subregion mask goes to
<out>/<stem>_spine.nii.gz. Exams whose outputs already exist are skipped, so a run stopped by Kaggle's
session limit continues where it stopped. Every exam's outcome goes to <out>/run_log.csv with the label values
found, so a value missing from the tool's label map shows at once.

Commands, flags and output locations were read from each tool's code at its pinned version (2026-10-30).
"""

from __future__ import annotations

import csv
import os
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from .labelmaps import (SPINEPS_BODY, SPINEPS_DISCS, SPINEPS_ENDPLATES, SPINEPS_POSTERIOR, SPINEPS_UNNAMED_DISCS,
                        SPINEPS_VERTEBRAE, TOTALSEGMENTATOR_VERTEBRAE_MR, TOTALSPINESEG)
from .nnunet import copy_as_nii_gz, nifti_index

LOG_COLUMNS = ("series_submitter_id", "stem", "role", "status", "seconds", "values", "unknown_values", "message")


@dataclass(frozen=True)
class Tool:
    name: str
    install: str
    command: tuple[str, ...]  # placeholders: {input}, {work}, {code}
    outputs: dict[str, str]  # output suffix -> glob under the scratch folder
    gpu_args: tuple[str, ...] = ()
    cpu_args: tuple[str, ...] = ()
    quick_args: tuple[str, ...] = ()  # for smoke tests only: a faster model with the same labels
    known: dict[str, frozenset[int]] = field(default_factory=dict)  # every value a complete map allows


_SPINEPS_DISC_VALUES = (*SPINEPS_DISCS, *SPINEPS_UNNAMED_DISCS)  # and their endplates, 100 higher
_SPINEPS_INSTANCE = frozenset({0, *SPINEPS_VERTEBRAE, *_SPINEPS_DISC_VALUES, *(v + 100 for v in _SPINEPS_DISC_VALUES)})
_SPINEPS_SEMANTIC = frozenset({0, *SPINEPS_BODY, *SPINEPS_POSTERIOR, *SPINEPS_ENDPLATES, 26, 60, 61, 62, 100})

TOOL_RUNS: dict[str, Tool] = {
    "totalspineseg": Tool(
        # TotalSpineSeg does not declare nnU-Net; its README pins the tested version. Its dependency auglab imports
        # kornia.core.Tensor, which kornia removed in 0.8.3; 0.8.2 is the last release with it.
        "totalspineseg", "pip install totalspineseg==20260730 nnunetv2==2.6.2 kornia==0.8.2",
        ("totalspineseg", "{input}", "{work}/out", "-k", "step2_output"),
        {"": "out/step2_output/*.nii.gz"},
        gpu_args=("--device", "cuda"), cpu_args=("--device", "cpu"),
        known={"": frozenset({0, *TOTALSPINESEG.labels})},
    ),
    "spineps": Tool(
        "spineps", "pip install spineps==2.1.3",
        ("spineps", "sample", "-i", "{input}", "-ms", "t2w", "-mi", "instance"),
        {"": "**/*_seg-vert_msk.nii.gz", "_spine": "**/*_seg-spine_msk.nii.gz"},
        cpu_args=("--cpu",),
        known={"": _SPINEPS_INSTANCE, "_spine": _SPINEPS_SEMANTIC},
    ),
    "totalsegmentator-vertebrae_mr": Tool(
        "totalsegmentator-vertebrae_mr", "pip install TotalSegmentator==2.18.0",
        ("TotalSegmentator", "-i", "{input}", "-o", "{work}/seg.nii.gz", "--task", "vertebrae_mr", "--ml"),
        {"": "seg.nii.gz"},
        gpu_args=("--device", "gpu"), cpu_args=("--device", "cpu"),
        known={"": frozenset({0, *TOTALSEGMENTATOR_VERTEBRAE_MR.labels})},
    ),
    "totalsegmentator-total_mr": Tool(
        "totalsegmentator-total_mr", "pip install TotalSegmentator==2.18.0",
        ("TotalSegmentator", "-i", "{input}", "-o", "{work}/seg.nii.gz", "--task", "total_mr", "--ml"),
        {"": "seg.nii.gz"},
        gpu_args=("--device", "gpu"), cpu_args=("--device", "cpu"),
    ),
    "mrsegmentator": Tool(
        "mrsegmentator", "pip install mrsegmentator==2.0.0",
        ("mrsegmentator", "-i", "{input}", "-o", "{work}/out"),
        {"": "out/*_seg.nii.gz"},
        cpu_args=("--cpu_only",), quick_args=("--fast",),
    ),
    "vibesegmentator": Tool(
        "vibesegmentator",
        "git clone -q https://github.com/robert-graf/VIBESegmentator {code} && git -C {code} checkout -q v1.2.0 "
        "&& pip install TPTBox ruamel.yaml configargparse nnunetv2",
        ("python", "{code}/run_VIBESegmentator.py", "--img", "{input}", "--out_path", "{work}/seg.nii.gz",
         "--dataset_id", "99"),
        {"": "seg.nii.gz"},
        gpu_args=("--ddevice", "cuda"), cpu_args=("--ddevice", "cpu"), quick_args=("--max_folds", "1"),
    ),
}


def exam_stem(row: dict[str, str]) -> str:
    return Path(row["image_file"]).name.split(".nii")[0]


def ordered_exams(manifest: list[dict[str, str]], roles: tuple[str, ...] = ("test", "development")) -> list[dict]:
    """The exams to run, role by role in the order given (test first by default), by series ID within a role."""

    return [r for role in roles for r in sorted((m for m in manifest if m["role"] == role),
                                                key=lambda m: m["series_submitter_id"])]


def output_values(path: Path) -> set[int]:
    import nibabel as nib
    import numpy as np

    return {int(v) for v in np.unique(np.rint(np.asarray(nib.load(str(path)).dataobj)))}


_LOG_LOCK = threading.Lock()  # run_tool_on_gpus appends from several threads


def append_log(path: Path, row: dict) -> None:
    with _LOG_LOCK:
        new = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=LOG_COLUMNS, lineterminator="\n", extrasaction="ignore")
            if new:
                writer.writeheader()
            writer.writerow(row)


def run_tool(name: str, exams: list[dict[str, str]], data_root: Path, out_dir: Path, device: str = "cuda",
             code_dir: Path | None = None, limit: int | None = None, timeout: int = 3600, quick: bool = False,
             scratch: Path | None = None, stop_at: float | None = None, env: dict[str, str] | None = None
             ) -> dict[str, int]:
    """Run one tool on the exams in order and return counts of ok, failed and already-done exams.
    limit stops after that many exams have been attempted in this call (for smoke tests); stop_at, a
    time.time() value, stops before starting an exam after it, so a Kaggle run ends inside its session.
    env is the tool's environment (default: this process's)."""

    tool = TOOL_RUNS[name]
    index = nifti_index(data_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = out_dir / "run_log.csv"
    counts = {"ok": 0, "failed": 0, "done_before": 0, "not_started": 0}
    for number, row in enumerate(exams, start=1):
        if (limit is not None and counts["ok"] + counts["failed"] >= limit) or (stop_at and time.time() > stop_at):
            counts["not_started"] = sum(1 for r in exams[number - 1:]
                                        if not all((out_dir / f"{exam_stem(r)}{s}.nii.gz").exists() for s in tool.outputs))
            break
        stem = exam_stem(row)
        targets = {suffix: out_dir / f"{stem}{suffix}.nii.gz" for suffix in tool.outputs}
        if all(path.exists() for path in targets.values()):
            counts["done_before"] += 1
            continue
        entry = {"series_submitter_id": row["series_submitter_id"], "stem": stem, "role": row["role"],
                 "status": "failed", "seconds": "", "values": "", "unknown_values": "", "message": ""}
        source = index.get(stem)
        if source is None:
            entry["message"] = "image not found under the data root"
            append_log(log, entry)
            counts["failed"] += 1
            continue
        work = Path(tempfile.mkdtemp(prefix="spinebench-", dir=scratch))
        try:
            image = work / f"sub-x{number:04d}_T2w.nii.gz"
            copy_as_nii_gz(source, image)
            command = [part.format(input=image, work=work, code=code_dir) for part in tool.command]
            command += list(tool.gpu_args if device == "cuda" else tool.cpu_args) + list(tool.quick_args if quick else ())
            start = time.time()
            try:
                result = subprocess.run(command, cwd=work, capture_output=True, text=True, timeout=timeout, env=env)
                output_tail = (result.stdout + result.stderr)[-1500:].replace("\n", " | ")
            except subprocess.TimeoutExpired:
                result, output_tail = None, f"timed out after {timeout} s"
            entry["seconds"] = f"{time.time() - start:.1f}"
            found = {suffix: sorted(work.glob(pattern)) for suffix, pattern in tool.outputs.items()}
            if result is None or any(not files for files in found.values()):
                code = "" if result is None else f"exit {result.returncode}; "
                entry["message"] = f"{code}no output: {output_tail}"
                counts["failed"] += 1
            else:
                values, unknown = [], []
                for suffix, files in found.items():
                    shutil.move(str(files[0]), targets[suffix])
                    present = output_values(targets[suffix])
                    values.append(f"{suffix or 'main'}:{' '.join(map(str, sorted(present)))}")
                    if suffix in tool.known:
                        unknown += [f"{suffix or 'main'}:{v}" for v in sorted(present - tool.known[suffix])]
                entry.update({"status": "ok", "values": "; ".join(values), "unknown_values": " ".join(unknown)})
                counts["ok"] += 1
        finally:
            shutil.rmtree(work, ignore_errors=True)
        append_log(log, entry)
    return counts


def run_tool_on_gpus(name: str, exams: list[dict[str, str]], data_root: Path, out_dir: Path, gpus: int,
                     code_dir: Path | None = None, timeout: int = 3600, quick: bool = False, scratch: Path | None = None,
                     stop_at: float | None = None) -> dict[str, int]:
    """run_tool with one tool process per GPU at once, as a Kaggle session's quota counts time, not GPUs. The
    first exam still to do runs alone, so the tool downloads its models once; the rest alternate between GPUs."""

    tool = TOOL_RUNS[name]
    pending = [r for r in exams if not all((out_dir / f"{exam_stem(r)}{s}.nii.gz").exists() for s in tool.outputs)]
    counts = {"ok": 0, "failed": 0, "done_before": len(exams) - len(pending), "not_started": 0}

    def run(batch: list[dict[str, str]], gpu: int) -> dict[str, int]:
        return run_tool(name, batch, data_root, out_dir, "cuda", code_dir, None, timeout, quick, scratch, stop_at,
                        env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)})

    results = [run(pending[:1], 0)] if pending else []
    rest = pending[1:]
    with ThreadPoolExecutor(gpus) as pool:
        results += list(pool.map(lambda gpu: run(rest[gpu::gpus], gpu), range(gpus)))
    for result in results:
        for key in ("ok", "failed", "not_started"):
            counts[key] += result[key]
    return counts
