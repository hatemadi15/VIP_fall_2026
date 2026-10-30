"""The plan's steps as Kaggle notebook runs. docs/kaggle_runbook.md says which inputs each stage needs.

A notebook attaches the spinebench-code dataset, imports spinebench from it and calls run(stage, **options).
Every stage finds its inputs under /kaggle/input by what they contain, not by mount path, because Kaggle has
mounted datasets both at /kaggle/input/<name> and at /kaggle/input/datasets/<owner>/<name>. Outputs go to
/kaggle/working, which Kaggle saves with the notebook version; scratch files go to /kaggle/temp, which it does
not save. Patient-level files stay in the saved output; the printed log holds counts and metrics only.

Stages:
  splits           rebuild the split manifest and check it is the recorded one
  annotation       one zip per annotator of the practice or test images, for 3D Slicer
  tool             run one public tool on the 490 usable expert exams, test exams first, resumably
  tune             fix a tool's body-only rule on the development exams
  nnunet-prepare   write an nnU-Net dataset and preprocess it (CPU)
  nnunet-train     train folds, stopping inside the session and resuming from the last checkpoint
  nnunet-predict   predict the 76 test exams with trained folds
  points-review    check every annotator's points and compare the two annotators
  points-finalize  merge the points with the adjudications into the final level reference
  score            score every tool and model on the test exams and summarize them
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

INPUT = Path("/kaggle/input")
WORKING = Path("/kaggle/working")
SCRATCH = Path("/kaggle/temp")
MANIFEST = "cspineseg_split_manifest.tsv"
MANIFEST_SHA256 = "bec7acffef29aba86c45edd61b8cab948361e3c2737cb0606088ea35ed28d8db"
NNUNET = "nnunetv2==2.8.1"
PLANS, PLANNER, CONFIGURATION = "nnUNetResEncUNetMPlans", "nnUNetPlannerResEncM", "3d_fullres"
TRAINER = "nnUNetTrainer_spinebench"
SESSION_HOURS = 11.0  # stop starting work after this, inside Kaggle's 12-hour session, so the output is saved
POINTS_DATASET = "cspineseg-level-points"


def log(*parts: object) -> None:
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


SKIP = ("DukeCSpineSeg_",)  # CSpineSeg's bundle folders hold thousands of files; nothing a stage looks for


def folders(root: Path | None = None, depth: int = 5):
    """Folders under root, breadth first, at most depth levels down, skipping hidden and SKIP folders."""

    level = [INPUT if root is None else root]
    for _ in range(depth + 1):
        yield from level
        below = []
        for folder in level:
            try:
                entries = sorted(os.scandir(folder), key=lambda e: e.name)
            except OSError:
                continue
            below += [Path(e.path) for e in entries
                      if e.is_dir() and not e.name.startswith(".") and not e.name.startswith(SKIP)]
        level = below


def find_all(pattern: str, root: Path | None = None, depth: int = 5) -> list[Path]:
    """Every path matching a glob pattern (which may hold slashes) relative to some folder under root."""

    return [match for folder in folders(root, depth) for match in sorted(folder.glob(pattern))]


def first(pattern: str, root: Path | None = None, depth: int = 5) -> Path | None:
    """The shallowest match of find_all, without searching further than needed."""

    for folder in folders(root, depth):
        matches = sorted(folder.glob(pattern))
        if matches:
            return matches[0]
    return None


def copy_missing(source: Path, destination: Path) -> int:
    """Copy every file of source into destination that destination lacks; returns the number copied."""

    copied = 0
    for path in sorted(source.rglob("*")):
        target = destination / path.relative_to(source)
        if path.is_file() and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            copied += 1
    return copied


def pip(*requirements: str) -> None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *requirements], check=True)


def has_gpu() -> int:
    """Number of visible NVIDIA GPUs."""

    if not shutil.which("nvidia-smi"):
        return 0
    result = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
    return sum(1 for line in result.stdout.splitlines() if line.startswith("GPU "))


def cspineseg_root() -> Path:
    from .splits import PROVENANCE_TABLE

    table = first(PROVENANCE_TABLE, depth=4)
    if table is None:
        raise SystemExit("Attach hatemmadi/duke-cspineseg-private: no CSpineSeg_mask_provenance.csv under /kaggle/input.")
    return table.parent


def manifest() -> list[dict[str, str]]:
    """The split manifest: an attached copy if one matches the recorded SHA-256, else rebuilt (24 seconds,
    with internet on to fetch False Confidence's split files) and checked against it."""

    from . import splits

    attached = first(MANIFEST, depth=6)
    if attached is not None and splits.sha256_file(attached) == MANIFEST_SHA256:
        return splits.read_manifest(attached)
    out = WORKING / "splits"
    summary = splits.build(cspineseg_root(), None, None, None, None, SCRATCH / "cache", out, 10)
    if summary["manifest_sha256"] != MANIFEST_SHA256:
        raise SystemExit(f"The rebuilt manifest's SHA-256 is {summary['manifest_sha256']}, not the recorded "
                         f"{MANIFEST_SHA256}: an input changed. Stop and compare the summary in {out}.")
    return splits.read_manifest(out / MANIFEST)


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row)) or ["empty"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


# --- stages ---------------------------------------------------------------------------------------------------

def stage_splits() -> None:
    rows = manifest()
    roles = {}
    for row in rows:
        roles[row["role"]] = roles.get(row["role"], 0) + 1
    log(f"manifest OK ({MANIFEST_SHA256[:12]}...): {len(rows)} exams;", roles)


def stage_annotation(annotators: tuple[str, ...] = ("A", "B"), roles: tuple[str, ...] = ("practice", "test")) -> None:
    from .annotation import package

    rows, root = manifest(), cspineseg_root()
    for role in roles:
        for annotator in annotators:
            summary = package(rows, root, annotator, role, WORKING / "annotation" / f"{annotator}_{role}.zip")
            size = Path(summary["zip"]).stat().st_size / 2 ** 20
            log(f"{annotator} {role}: {summary['exams']} images, {size:.0f} MB, missing {len(summary['missing'])}")


def stage_tool(tool: str, device: str | None = None, roles: tuple[str, ...] = ("test", "development"),
               limit: int | None = None, quick: bool = False, timeout: int = 3600, hours: float = SESSION_HOURS) -> None:
    from . import tools

    started = time.time()
    spec = tools.TOOL_RUNS[tool]
    code = SCRATCH / "code" / tool
    install = spec.install.format(code=code).replace("pip install", f"{sys.executable} -m pip install -q")
    log("installing:", install)
    subprocess.run(install, shell=True, check=True)
    device = device or ("cuda" if has_gpu() else "cpu")
    out = WORKING / "predictions" / tool
    previous = first(f"predictions/{tool}", depth=6)
    if previous is not None:
        log(f"resuming: copied {copy_missing(previous, out)} files from the attached output")
    rows = manifest()
    # limit (smoke tests) takes that many exams of each role, so a test run covers test and development exams.
    exams = [r for role in roles for r in tools.ordered_exams(rows, (role,))[:limit]]
    SCRATCH.mkdir(parents=True, exist_ok=True)
    counts = tools.run_tool(tool, exams, cspineseg_root(), out, device, code, None, timeout, quick, SCRATCH,
                            stop_at=started + hours * 3600)
    log(f"{tool} on {device}:", counts)
    report_run_log(out / "run_log.csv")
    if counts["not_started"]:
        log(f"{counts['not_started']} exams left: run this stage again with this version's output attached.")


def report_run_log(path: Path) -> None:
    if not path.exists():
        return
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    ok = [r for r in rows if r["status"] == "ok"]
    seconds = [float(r["seconds"]) for r in ok if r["seconds"]]
    unknown = sorted({v for r in rows for v in r["unknown_values"].split()})
    seen: dict[str, set[int]] = {}
    for row in ok:
        for part in filter(None, row["values"].split("; ")):
            name, _, values = part.partition(":")
            seen.setdefault(name, set()).update(int(v) for v in values.split())
    log(f"run log: {len(ok)} ok, {len(rows) - len(ok)} failed"
        + (f", median {sorted(seconds)[len(seconds) // 2]:.0f} s per exam" if seconds else ""))
    log("label values written:", {name: sorted(values) for name, values in seen.items()} or "none")
    log("label values not in the label map:", unknown or "none")
    for row in rows:
        if row["status"] != "ok":
            log("first failure, last part of the tool's output:", row["message"][-900:])
            break


def canal_options(tool: str) -> tuple[str | None, list[int] | None]:
    """vertebrae_mr and MRSegmentator have no canal or cord, so they borrow TotalSpineSeg's (1 cord, 2 canal)."""

    if tool not in ("totalsegmentator-vertebrae_mr", "mrsegmentator"):
        return None, None
    borrowed = first("predictions/totalspineseg", depth=6)
    if borrowed is None:
        raise SystemExit(f"{tool} borrows TotalSpineSeg's canal: attach the TotalSpineSeg tool run's output.")
    return str(borrowed / "{stem}.nii.gz"), [1, 2]


def stage_tune(tool: str, limit: int | None = None) -> None:
    from .evaluate import tune_body_rule

    predictions = first(f"predictions/{tool}", depth=6)
    if predictions is None:
        raise SystemExit(f"Attach the output of the {tool} tool run.")
    canal_pattern, canal_values = canal_options(tool)
    development = [r for r in manifest() if r["role"] == "development"][:limit]
    result = tune_body_rule(tool, development, cspineseg_root(), predictions,
                            semantic_pattern="{stem}_spine.nii.gz" if tool == "spineps" else None,
                            canal_pattern=canal_pattern, canal_values=canal_values)
    per_exam = result.pop("per_exam", [])
    out = WORKING / "tuning"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{tool}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    write_csv(per_exam, out / f"{tool}_exams.csv")
    log(json.dumps(result, indent=2))


def nnunet_env(raw: Path, preprocessed: Path, results: Path, processes: int | None = None) -> dict[str, str]:
    env = {**os.environ, "nnUNet_raw": str(raw), "nnUNet_preprocessed": str(preprocessed), "nnUNet_results": str(results)}
    if processes:
        env["nnUNet_n_proc_DA"] = str(processes)
    return env


def stage_nnunet_prepare(subset: str = "gold", dataset_id: int = 101, limit: int | None = None) -> None:
    from .nnunet import SUBSETS, select, write_dataset

    pip(NNUNET)
    rows = manifest()
    if limit:  # smoke test: a few training exams and two test exams
        train, test = select(rows, subset)
        keep = {r["series_submitter_id"] for r in train[:limit] + test[:2]}
        rows = [r for r in rows if r["series_submitter_id"] in keep]
    raw = SCRATCH / "nnUNet_raw"
    summary = write_dataset(rows, cspineseg_root(), raw, subset, dataset_id)
    log("dataset:", summary)
    preprocessed = WORKING / "nnUNet_preprocessed"
    env = nnunet_env(raw, preprocessed, WORKING / "nnUNet_results")
    subprocess.run(["nnUNetv2_plan_and_preprocess", "-d", str(dataset_id), "-pl", PLANNER, "-c", CONFIGURATION,
                    "-np", "4", "--verify_dataset_integrity"], check=True, env=env)
    name = f"Dataset{dataset_id:03d}_{SUBSETS[subset]}"
    shutil.copy2(raw / name / "splits_final.json", preprocessed / name / "splits_final.json")
    keep = WORKING / "nnUNet_raw" / name  # for nnunet-predict: the test images and the case mapping
    shutil.copytree(raw / name / "imagesTs", keep / "imagesTs", dirs_exist_ok=True)
    for file in ("dataset.json", "case_id_mapping.json", "splits_final.json"):
        shutil.copy2(raw / name / file, keep / file)
    log(f"preprocessed into {preprocessed / name}")


def trainer_source(base: str = "nnUNetTrainer") -> str:
    """A trainer that saves checkpoint_latest every SPINEBENCH_SAVE_EVERY epochs (default 10, not nnU-Net's
    50), so a session that ends loses less work. SPINEBENCH_EPOCHS, SPINEBENCH_ITERATIONS and
    SPINEBENCH_VAL_ITERATIONS shorten training, for smoke tests only."""

    module = ("nnunetv2.training.nnUNetTrainer.nnUNetTrainer" if base == "nnUNetTrainer"
              else "nnunetv2.training.nnUNetTrainer.variants.training_length.nnUNetTrainer_Xepochs")
    return f'''"""Written by spinebench.kaggle: {TRAINER} = {base}, checkpointing more often."""
import os

from {module} import {base} as _Base


class {TRAINER}(_Base):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.save_every = int(os.environ.get("SPINEBENCH_SAVE_EVERY", "10"))
        for variable, attribute in (("SPINEBENCH_EPOCHS", "num_epochs"),
                                    ("SPINEBENCH_ITERATIONS", "num_iterations_per_epoch"),
                                    ("SPINEBENCH_VAL_ITERATIONS", "num_val_iterations_per_epoch")):
            if os.environ.get(variable):
                setattr(self, attribute, int(os.environ[variable]))
'''


def install_trainer(base: str = "nnUNetTrainer") -> Path:
    result = subprocess.run([sys.executable, "-c", "import nnunetv2, os; print(os.path.dirname(nnunetv2.__file__))"],
                            capture_output=True, text=True, check=True)
    path = Path(result.stdout.strip()) / "training" / "nnUNetTrainer" / "spinebench_trainer.py"
    path.write_text(trainer_source(base), encoding="utf-8")
    return path


def fold_dir(results: Path, dataset_id: int, fold: int) -> Path | None:
    matches = sorted(results.glob(f"Dataset{dataset_id:03d}_*/{TRAINER}__{PLANS}__{CONFIGURATION}/fold_{fold}"))
    return matches[0] if matches else None


def run_until(commands: list[tuple[list[str], dict[str, str]]], stop_at: float, poll: float = 30.0) -> list[int | None]:
    """Run the commands side by side; stop them all at stop_at. Returns each exit code, None if stopped."""

    processes = [subprocess.Popen(command, env=env) for command, env in commands]
    while any(p.poll() is None for p in processes) and time.time() < stop_at:
        time.sleep(poll)
    codes: list[int | None] = []
    for process in processes:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=120)
            except subprocess.TimeoutExpired:
                process.kill()
            codes.append(None)
        else:
            codes.append(process.returncode)
    return codes


def stage_nnunet_train(dataset_id: int = 101, folds: tuple[int, ...] = (0,), base_trainer: str = "nnUNetTrainer",
                       hours: float = SESSION_HOURS, smoke: bool = False) -> None:
    started = time.time()
    pip(NNUNET)
    install_trainer(base_trainer)
    attached = first("nnUNet_preprocessed", depth=5)
    if attached is None:
        raise SystemExit("Attach the output of the nnunet-prepare run.")
    preprocessed = SCRATCH / "nnUNet_preprocessed"  # nnU-Net unpacks the data next to it, so it must be writable
    copy_missing(attached, preprocessed)
    results = WORKING / "nnUNet_results"
    previous = first("nnUNet_results", depth=5)
    if previous is not None:
        log(f"resuming: copied {copy_missing(previous, results)} files of earlier training")
    gpus = has_gpu()
    if smoke:
        os.environ.update({"SPINEBENCH_EPOCHS": "2", "SPINEBENCH_ITERATIONS": "2", "SPINEBENCH_VAL_ITERATIONS": "1",
                           "SPINEBENCH_SAVE_EVERY": "1"})
    commands = []
    for slot, fold in enumerate(folds):
        existing = fold_dir(results, dataset_id, fold)
        if existing is not None and (existing / "checkpoint_final.pth").exists():
            log(f"fold {fold} already finished")
            continue
        command = ["nnUNetv2_train", str(dataset_id), CONFIGURATION, str(fold), "-p", PLANS, "-tr", TRAINER]
        if existing is not None and (existing / "checkpoint_latest.pth").exists():
            command.append("--c")
        env = nnunet_env(SCRATCH / "nnUNet_raw", preprocessed, results, processes=2 if len(folds) > 1 else None)
        if gpus:
            env["CUDA_VISIBLE_DEVICES"] = str(slot % gpus)
        else:
            command += ["-device", "cpu"]
        commands.append((command, env))
        log("training:", " ".join(command), f"on {'GPU ' + env['CUDA_VISIBLE_DEVICES'] if gpus else 'CPU'}")
    if len(commands) > max(gpus, 1):
        raise SystemExit(f"{len(commands)} folds but {max(gpus, 1)} device(s): train at most one fold per GPU at once.")
    codes = run_until(commands, started + hours * 3600)
    for (command, _), code in zip(commands, codes):
        fold = command[3]
        state = ("stopped at the time budget; attach this version's output and run again to continue" if code is None
                 else "finished" if code == 0 else f"failed with exit code {code}")
        log(f"fold {fold}: {state}")
        progress = fold_dir(results, dataset_id, int(fold))
        if progress is not None:
            logs = sorted(progress.glob("training_log_*.txt"))
            if logs:
                epochs = [line for line in logs[-1].read_text(errors="ignore").splitlines() if "Epoch time" in line]
                log(f"fold {fold}: {len(epochs)} epochs this session; last: {epochs[-1].strip() if epochs else 'none'}")


def stage_nnunet_predict(dataset_id: int = 101, folds: tuple[int, ...] = (0,), name: str | None = None,
                         checkpoint: str = "checkpoint_final.pth") -> None:
    pip(NNUNET)
    install_trainer()
    results = first("nnUNet_results", depth=5)
    test_images = first(f"nnUNet_raw/Dataset{dataset_id:03d}_*/imagesTs", depth=6)
    if results is None or test_images is None:
        raise SystemExit("Attach the nnunet-train output (nnUNet_results) and the nnunet-prepare output (nnUNet_raw).")
    mapping = json.loads((test_images.parent / "case_id_mapping.json").read_text())
    raw_name = test_images.parent.name
    name = name or f"nnunet-{raw_name.split('_', 1)[1].lower()}"
    scratch_out = SCRATCH / "nnunet_predictions"
    env = nnunet_env(SCRATCH / "nnUNet_raw", SCRATCH / "nnUNet_preprocessed", results)
    command = ["nnUNetv2_predict", "-i", str(test_images), "-o", str(scratch_out), "-d", str(dataset_id),
               "-c", CONFIGURATION, "-p", PLANS, "-tr", TRAINER, "-f", *map(str, folds), "-chk", checkpoint]
    if not has_gpu():
        command += ["-device", "cpu"]
    log("predicting:", " ".join(command))
    subprocess.run(command, check=True, env=env)
    out = WORKING / "predictions" / name
    out.mkdir(parents=True, exist_ok=True)
    moved = 0
    for entry in mapping:
        source = scratch_out / f"{entry['case_id']}.nii.gz"
        if entry["split"] == "test" and source.exists():
            shutil.copy2(source, out / f"{Path(entry['image_file']).name.split('.nii')[0]}.nii.gz")
            moved += 1
    log(f"{moved} test predictions in {out} (score them with --tool cspineseg)")


def points_root() -> Path:
    root = first(POINTS_DATASET, depth=3)
    if root is None:
        raise SystemExit(f"Attach the private points dataset ({POINTS_DATASET}) with the annotators' .mrk.json files.")
    return root


def stage_points_review(annotators: tuple[str, str] = ("A", "B"), role: str = "test") -> None:
    from .annotation import review

    tables = review(manifest(), cspineseg_root(), points_root(), list(annotators), role)
    for table, rows in tables.items():
        write_csv(rows, WORKING / "points_review" / role / f"{table}.csv")
    errors = sum(1 for i in tables["issues"] if i["severity"] == "error")
    log(f"{len(tables['agreement'])} exams compared; {errors} errors; {len(tables['adjudication'])} labels to "
        f"adjudicate (points_review/{role}/adjudication.csv)")


def stage_points_finalize(annotators: tuple[str, str] = ("A", "B"), role: str = "test") -> None:
    from .annotation import finalize

    out = WORKING / "points_final" if role == "test" else WORKING / f"points_final_{role}"
    still_open = finalize(manifest(), points_root(), list(annotators), out, role)
    write_csv(still_open, WORKING / f"points_still_open_{role}.csv")
    log(f"{len(list(out.glob('*_final.mrk.json')))} exams final; {len(still_open)} still open")


SCORED_TOOLS = ("totalspineseg", "spineps", "totalsegmentator-vertebrae_mr", "totalsegmentator-total_mr",
                "mrsegmentator", "vibesegmentator")


def stage_score(allow_untuned: bool = False, role: str = "test") -> None:
    """Score every attached run on the test exams. role="development" (with allow_untuned) is for checks
    of the label maps only, never for reported numbers."""

    from . import stats
    from .evaluate import evaluate_tool

    rows = [r for r in manifest() if r["role"] == role]
    final_points = first("points_final", depth=6)
    if final_points is None:
        log("no final points attached: level accuracy is skipped")
    out = WORKING / ("results" if role == "test" else f"results_{role}")
    summary: list[dict] = []
    runs = [(tool, first(f"predictions/{tool}", depth=6)) for tool in SCORED_TOOLS]
    runs += [(path.name, path) for path in find_all("predictions/nnunet-*", depth=6)]
    for name, predictions in runs:
        if predictions is None:
            log(f"{name}: no predictions attached, skipped")
            continue
        tool = name if name in SCORED_TOOLS else "cspineseg"
        options: dict = {}
        tuning = first(f"tuning/{tool}.json", depth=6)
        if tuning is not None:
            best = json.loads(tuning.read_text())
            options = {"spineps_endplates": best["best"]} if best["parameter"] == "spineps_endplates" else \
                {"margin_mm": best["best"]} if best["parameter"] == "margin_mm" else {}
        elif tool in ("totalspineseg", "spineps", "totalsegmentator-vertebrae_mr", "totalsegmentator-total_mr",
                      "mrsegmentator") and not allow_untuned:
            raise SystemExit(f"{tool}: attach its tune output; the body-only rule is fixed on development exams first.")
        canal_pattern, canal_values = canal_options(tool)
        tables = evaluate_tool(tool, rows, cspineseg_root(), predictions,
                               semantic_pattern="{stem}_spine.nii.gz" if tool == "spineps" else None,
                               points_dir=final_points, canal_pattern=canal_pattern, canal_values=canal_values,
                               **options)
        for table, table_rows in tables.items():
            if table_rows:
                write_csv(table_rows, out / name / f"{table}.csv")
        exams = tables["exams"]
        for metric in ("macro_dice", "disc_dice", "body_dice", "disc_surface_dice", "level_accuracy"):
            pairs = [(float(r[metric]), r["patient_id"]) for r in exams if r.get(metric) not in (None, "")]
            if pairs:
                values, patients = zip(*pairs)
                summary.append({"model": name, "metric": metric, **stats.bootstrap_ci(values, patients)})
        log(f"{name}: {len(exams)} exams scored, {len(tables['skipped'])} skipped", options or "")
    write_csv(summary, out / "summary.csv")
    for row in summary:
        log(f"{row['model']:32} {row['metric']:18} {row['estimate']:.3f} [{row['low']:.3f}, {row['high']:.3f}] n={row['n']}")


STAGES = {
    "splits": stage_splits, "annotation": stage_annotation, "tool": stage_tool, "tune": stage_tune,
    "nnunet-prepare": stage_nnunet_prepare, "nnunet-train": stage_nnunet_train,
    "nnunet-predict": stage_nnunet_predict, "points-review": stage_points_review,
    "points-finalize": stage_points_finalize, "score": stage_score,
}


def run(stage: str, **options: object) -> None:
    if stage not in STAGES:
        raise SystemExit(f"Unknown stage {stage!r}; choose from {', '.join(STAGES)}")
    log(f"stage {stage}", options or "")
    STAGES[stage](**options)
    log("done")
