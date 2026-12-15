"""The plan's steps as Kaggle notebook runs. docs/kaggle_runbook.md says which inputs each stage needs.

A notebook attaches the spinebench-code dataset, imports spinebench from it and calls run(stage, **options).
Every stage finds its inputs under /kaggle/input by what they contain, not by mount path, because Kaggle has
mounted datasets both at /kaggle/input/<name> and at /kaggle/input/datasets/<owner>/<name>. Outputs go to
/kaggle/working, which Kaggle saves with the notebook version; scratch files go to /kaggle/temp, which it does
not save. Patient-level files stay in the saved output; the printed log holds counts and metrics only.

Stages:
  splits           rebuild the split manifest and check it is the recorded one
  geometry         compare every exam's image and mask headers
  annotation      one zip per annotator of the practice or test images, for 3D Slicer
  tool             run one public tool on the 490 usable expert exams, test exams first, resumably
  tune             fix a tool's body-only rule on the development exams
  nnunet-prepare   write an nnU-Net dataset and preprocess it (CPU)
  b-prepare        write and preprocess B's four-dataset nnU-Net dataset, optionally in parts (CPU)
  export-2d        the shared 2D dataset: B's training cases as sagittal slices, with B's labels and folds (CPU)
  nnunet-train     train folds, stopping inside the session and resuming from the last checkpoint;
                   "trainer": "b" trains B; several datasets or trainers can share a session
  nnunet-predict   predict the test images with trained folds, merging every attached training output;
                   "trainer": "b" for B
  b-collect        gather B's out-of-fold predictions (spine-generic, whole-spine, CSpineSeg development)
  baseline-two-stage  baseline 3: M_mix's test masks with TotalSpineSeg's levels
  score-external   B on whole-spine, and, once B is final, spine-generic's and neck positions' disc points
  points-review    check every annotator's points and compare the two annotators
  points-finalize  merge the points with the adjudications into the final level reference
  score            score every tool and model on the test exams and summarize them
  findings-check   the demo app's findings on B's out-of-fold predictions: how often each check fires (CPU)
"""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path

INPUT = Path("/kaggle/input")
WORKING = Path("/kaggle/working")
SCRATCH = Path("/kaggle/temp")
MANIFEST = "cspineseg_split_manifest.tsv"
MANIFEST_SHA256 = "bec7acffef29aba86c45edd61b8cab948361e3c2737cb0606088ea35ed28d8db"
NNUNET = "nnunetv2==2.8.1"
PLANS, PLANNER, CONFIGURATION = "nnUNetResEncUNetMPlans", "nnUNetPlannerResEncM", "3d_fullres"
TRAINER = "nnUNetTrainer_spinebench"
# B's trainer and its ablation arms (spinebench/b_trainer.py), by the name a stage's "trainer" option takes.
B_TRAINERS = {"b": "nnUNetTrainer_spinebenchB", "b-agnostic": "nnUNetTrainer_spinebenchB_agnostic",
              "b-uniform": "nnUNetTrainer_spinebenchB_uniform",
              "b-perdataset": "nnUNetTrainer_spinebenchB_perdataset",
              "b-equalweights": "nnUNetTrainer_spinebenchB_equalweights",
              "b-token": "nnUNetTrainer_spinebenchB_token"}
B_TRAINER = B_TRAINERS["b"]
B_DATASET_ID = 201
NAIVE_DATASET_ID = 202  # baseline 4, naive pooling: b-prepare with "naive": True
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


def copy_missing(source: Path, destination: Path, workers: int = 8, gzip_nii: bool = False,
                 skip: Callable[[Path], bool] | None = None) -> int:
    """Copy every file of source into destination that destination lacks, several at once: B's data is 30 GB in
    7,000 files, which one copy at a time took a GPU session's first 15 minutes to copy (2026-11-14). With gzip_nii,
    a .nii file is written compressed, as .nii.gz: a Kaggle dataset stores the .nii.gz files it is given
    uncompressed, as .nii (hatemmadi/spinebench-b-data, 2026-11-14), while nnU-Net looks for the .nii.gz its
    dataset.json names. skip, given a file of source, leaves out the files it is true for. Returns the number
    copied."""

    import gzip
    from concurrent.futures import ThreadPoolExecutor

    def target_of(path: Path) -> Path:
        target = destination / path.relative_to(source)
        return target.with_name(target.name + ".gz") if gzip_nii and path.name.endswith(".nii") else target

    def copy(pair: tuple[Path, Path]) -> None:
        path, target = pair
        if target.name.endswith(".nii.gz") and path.name.endswith(".nii"):
            with open(path, "rb") as raw, gzip.open(target, "wb", compresslevel=1) as packed:
                shutil.copyfileobj(raw, packed, 16 * 2**20)
        else:
            shutil.copy2(path, target)

    pairs = [(path, target_of(path)) for path in sorted(source.rglob("*"))
             if path.is_file() and not (skip is not None and skip(path))]
    pairs = [(path, target) for path, target in pairs if not target.exists()]
    for folder in sorted({target.parent for _, target in pairs}):
        folder.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        list(pool.map(copy, pairs))
    return len(pairs)


def checkpoint_epoch(path: Path) -> int:
    """The epoch an nnU-Net checkpoint continues from (its current_epoch), or -1 if the file is missing or cannot
    be read. The file is memory-mapped, so its weights, 1 GB for the in-domain models, are not read in."""

    if not path.is_file():
        return -1
    import torch

    failure = None
    for mmap in (True, False):  # on a file system that cannot memory-map, the whole file is read
        try:
            return int(torch.load(path, map_location="cpu", weights_only=False, mmap=mmap)["current_epoch"])
        except Exception as error:  # whatever the reason, an unreadable checkpoint ranks below every readable one
            failure = error
    log(f"cannot read the epoch of {path} ({type(failure).__name__})")
    return -1


def fold_progress(fold: Path) -> tuple[bool, bool, int]:
    """How far a training output got with a fold, for comparing outputs: whether its validation finished, whether
    its training did (checkpoint_final.pth), and the epoch its checkpoint_latest.pth continues from."""

    trainer = fold.parent.name.split("__")[0]
    return (validated(fold, trainer), (fold / "checkpoint_final.pth").exists(),
            checkpoint_epoch(fold / "checkpoint_latest.pth"))


def copy_results(sources: list[Path], destination: Path) -> int:
    """Copy earlier training, attached nnUNet_results folders, into destination, which keeps what it already has:
    each model's own files from every source, and each fold whole from the one source that got furthest with it
    (fold_progress; the first source on a tie). A fold is in several sources when several earlier sessions of it
    are attached. Copied file by file from each source in turn, as before, a fold took checkpoint_latest.pth from
    the first source by name, the oldest session, and training went back to that session's epoch (2026-11-23).
    Returns the number of files copied."""

    folds: dict[Path, list[tuple[Path, Path]]] = {}
    copied = 0
    for source in sources:
        own = {fold for fold in source.glob("*/*/fold_*") if fold.is_dir()}
        for fold in sorted(own):
            folds.setdefault(fold.relative_to(source), []).append((source, fold))
        copied += copy_missing(source, destination, skip=lambda path, own=own: not own.isdisjoint(path.parents))

    def described(progress: tuple[bool, bool, int]) -> str:
        done, trained, epoch = progress
        return "validated" if done else "trained" if trained else f"epoch {epoch}" if epoch >= 0 else "no checkpoint"

    for relative, candidates in folds.items():
        source, best = candidates[0]
        if len(candidates) > 1:
            progress = {fold: fold_progress(fold) for _, fold in candidates}
            source, best = max(candidates, key=lambda candidate: progress[candidate[1]])
            others = "; ".join(f"{s.parent.name}: {described(progress[f])}" for s, f in candidates if f != best)
            log(f"{relative}: from {source.parent.name} ({described(progress[best])}), the furthest of the "
                f"attached outputs ({others})")
        copied += copy_missing(best, destination / relative)
    return copied


def with_nii_gz(folder: Path, scratch: Path) -> Path:
    """folder itself, or, if a Kaggle dataset stored its images uncompressed as .nii, a copy in scratch with the
    .nii.gz names nnU-Net expects."""

    if not any(folder.glob("*.nii")):
        return folder
    copied = copy_missing(folder, scratch, gzip_nii=True)
    log(f"{folder.name}: {copied} files compressed back to .nii.gz, as the Kaggle dataset stored them as .nii")
    return scratch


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
        log(f"split manifest: the attached copy's SHA-256 matches the recorded one ({MANIFEST_SHA256[:12]}...)")
        return splits.read_manifest(attached)
    out = WORKING / "splits"
    summary = splits.build(cspineseg_root(), None, None, None, None, SCRATCH / "cache", out, 10)
    if summary["manifest_sha256"] != MANIFEST_SHA256:
        raise SystemExit(f"The rebuilt manifest's SHA-256 is {summary['manifest_sha256']}, not the recorded "
                         f"{MANIFEST_SHA256}: an input changed. Stop and compare the summary in {out}.")
    log(f"split manifest: rebuilt; its SHA-256 matches the recorded one ({MANIFEST_SHA256[:12]}...)")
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


def stage_geometry(roles: tuple[str, ...] = ("test", "development", "excluded", "silver")) -> None:
    """Compare every exam's image and mask headers and count the exams, per role, by how far apart the two
    headers put a voxel, in voxels. Masks under nnunet.ON_GRID are taken to be on their image's grid."""

    from .nnunet import ON_GRID, geometry_difference, nifti_index

    index = nifti_index(cspineseg_root())
    rows = [r for r in manifest() if r["role"] in roles]
    table: list[dict] = []
    counts: dict[str, dict[str, int]] = {role: {} for role in roles}
    for row in rows:
        image = index.get(Path(row["image_file"]).name.split(".nii")[0])
        mask = index.get(Path(row["mask_file"]).name.split(".nii")[0])
        if image is None or mask is None:
            bucket, diff = "missing file", {}
        else:
            diff = geometry_difference(image, mask)
            voxels = diff["shift_mm"] / diff["voxel_mm"]
            bucket = ("shape differs" if not diff["same_shape"] else "identical" if diff["shift_mm"] == 0 else
                      "< 0.01 voxel" if voxels < 0.01 else "< 0.1 voxel" if voxels < 0.1 else
                      f"< {ON_GRID} voxel" if voxels < ON_GRID else f">= {ON_GRID} voxel: refused")
            diff["shift_voxels"] = voxels
        counts[row["role"]][bucket] = counts[row["role"]].get(bucket, 0) + 1
        table.append({"series_submitter_id": row["series_submitter_id"], "role": row["role"], "bucket": bucket, **diff})
    write_csv(table, WORKING / "geometry" / "headers.csv")
    for role, buckets in counts.items():
        log(f"{role}: {sum(buckets.values())} exams:", buckets)
    measured = [r for r in table if "shift_voxels" in r]
    for row in sorted(measured, key=lambda r: (r["same_shape"], -r["shift_voxels"]))[:5]:
        log(f"  {row['role']}: voxels up to {row['shift_mm']:.3g} mm apart ({row['shift_voxels']:.3f} voxel); "
            f"origin {row['origin_mm']:.3g} mm, block {row['block_mm']:.3g} mm per voxel; shapes {row['shapes']}")


def stage_annotation(annotators: tuple[str, ...] = ("A", "B"), roles: tuple[str, ...] = ("practice", "test")) -> None:
    from .annotation import package

    rows, root = manifest(), cspineseg_root()
    for role in roles:
        for annotator in annotators:
            summary = package(rows, root, annotator, role, WORKING / "annotation" / f"{annotator}_{role}.zip")
            size = Path(summary["zip"]).stat().st_size / 2 ** 20
            log(f"{annotator} {role}: {summary['exams']} images, {size:.0f} MB, missing {len(summary['missing'])}")


def stage_tool(tool: str, device: str | None = None, roles: tuple[str, ...] = ("test", "development"),
               limit: int | None = None, quick: bool = False, timeout: int = 3600, hours: float = SESSION_HOURS,
               gpus: int | None = None) -> None:
    """Run a tool on the exams. On a GPU session it runs one exam per GPU at once (gpus=1 for one at a time)."""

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
    gpus = (has_gpu() if gpus is None else gpus) if device == "cuda" else 0
    began = time.time()
    if gpus > 1:
        counts = tools.run_tool_on_gpus(tool, exams, cspineseg_root(), out, gpus, code, timeout, quick, SCRATCH,
                                        stop_at=started + hours * 3600)
    else:
        counts = tools.run_tool(tool, exams, cspineseg_root(), out, device, code, None, timeout, quick, SCRATCH,
                                stop_at=started + hours * 3600)
    log(f"{tool} on {device}" + (f", {gpus} GPUs at once" if gpus > 1 else "") + ":", counts,
        f"in {(time.time() - began) / 60:.1f} min")
    record_environment(out / "provenance" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()),
                       [Path.home(), code, *package_dirs(WEIGHT_PACKAGES.get(tool, ()))])
    report_run_log(out / "run_log.csv")
    if counts["not_started"]:
        log(f"{counts['not_started']} exams left: run this stage again with this version's output attached.")


# Packages a tool may download its weights into, besides the home folder and its code folder.
WEIGHT_PACKAGES = {"totalspineseg": ("totalspineseg",), "spineps": ("spineps", "TPTBox"),
                   "totalsegmentator-vertebrae_mr": ("totalsegmentator",), "totalsegmentator-total_mr": ("totalsegmentator",),
                   "mrsegmentator": ("mrsegmentator",), "vibesegmentator": ("TPTBox",)}
WEIGHT_SUFFIXES = (".pth", ".pt", ".ckpt", ".safetensors")


def package_dirs(names: tuple[str, ...]) -> list[Path]:
    import importlib.util

    importlib.invalidate_caches()
    found = []
    for name in names:
        spec = importlib.util.find_spec(name)
        if spec is not None and spec.submodule_search_locations:
            found += [Path(p) for p in spec.submodule_search_locations]
    return found


def record_environment(out: Path, roots: list[Path]) -> None:
    """For the methods section: every installed package's version (environment.txt) and the SHA-256 of every
    model file over 1 MB under roots (weights.csv). Tools download weights at run time, and the files can
    change while the package version stays the same."""

    from .splits import sha256_file

    out.mkdir(parents=True, exist_ok=True)
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True)
    (out / "environment.txt").write_text(freeze.stdout, encoding="utf-8")
    files = sorted({p.resolve() for root in roots if root.is_dir() for p in root.rglob("*")
                    if p.suffix in WEIGHT_SUFFIXES and p.is_file() and p.stat().st_size > 2 ** 20})
    write_csv([{"file": str(p), "bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in files], out / "weights.csv")
    log(f"recorded {len(freeze.stdout.splitlines())} package versions and {len(files)} model files in {out.relative_to(WORKING)}")


def report_run_log(path: Path) -> None:
    if not path.exists():
        return
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    latest = {r["stem"]: r for r in rows}  # a failed exam is retried by the next session; its last row counts
    ok = [r for r in latest.values() if r["status"] == "ok"]
    seconds = [float(r["seconds"]) for r in ok if r["seconds"]]
    unknown = sorted({v for r in ok for v in r["unknown_values"].split()})
    seen: dict[str, set[int]] = {}
    for row in ok:
        for part in filter(None, row["values"].split("; ")):
            name, _, values = part.partition(":")
            seen.setdefault(name, set()).update(int(v) for v in values.split())
    retried = len(rows) - len(latest)
    log(f"run log: {len(ok)} exams ok, {len(latest) - len(ok)} failed" + (f", {retried} {'retry' if retried == 1 else 'retries'}" if retried else ""))
    if seconds:  # a session's first exam also downloads and loads the models
        log(f"seconds per exam: median {statistics.median(seconds):.0f}, min {min(seconds):.0f}, max {max(seconds):.0f};"
            f" {sum(seconds) / 3600:.2f} h in all")
    log("label values written:", {name: sorted(values) for name, values in seen.items()} or "none")
    log("label values not in the label map:", unknown or "none")
    for row in latest.values():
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
    # B's first training ran out of GPU memory with 2 GB of the T4's 15 held free but fragmented (2026-11-14).
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("PYTHONUNBUFFERED", "1")  # nnU-Net's epoch lines reach the log as they happen, not in batches
    if processes:
        env["nnUNet_n_proc_DA"] = str(processes)
    return env


def stage_nnunet_prepare(subset: str = "gold", dataset_id: int = 101, limit: int | None = None,
                         folds_from_b: bool = False) -> None:
    """An in-domain CSpineSeg dataset for nnU-Net: subset picks the exams (nnunet.SUBSETS). folds_from_b takes the
    folds, and the training exams, from B's case mapping instead (attach spinebench-b-data or b-prepare's part 1),
    for in-domain models on B's split: subset "development" (expert exams, gold-only) or "development+silver" (B's
    CSpineSeg exams, gold and silver), with their own dataset IDs, such as 111 and 112."""

    from .nnunet import SUBSETS, select, write_dataset

    pip(NNUNET)
    rows = manifest()
    folds = None
    if folds_from_b:
        mapping_path = first(f"nnUNet_raw/Dataset{B_DATASET_ID:03d}_*/case_id_mapping.json", depth=6)
        if mapping_path is None:
            raise SystemExit("Attach B's data (spinebench-b-data, or b-prepare's part 1): its case_id_mapping.json "
                             "holds B's folds.")
        folds = {m["source_id"]: int(m["fold"]) for m in json.loads(mapping_path.read_text(encoding="utf-8"))
                 if m["dataset"] == "cspineseg" and m["split"] == "train"}
        log(f"folds from B's case mapping: {len(folds)} CSpineSeg exams")
    if limit:  # smoke test: a few training exams and two test exams
        train, test = select(rows, subset)
        keep = {r["series_submitter_id"] for r in train[:limit] + test[:2]}
        rows = [r for r in rows if r["series_submitter_id"] in keep]
    raw = SCRATCH / "nnUNet_raw"
    try:
        summary = write_dataset(rows, cspineseg_root(), raw, subset, dataset_id,
                                name=f"{SUBSETS[subset]}BFolds" if folds_from_b else None, folds=folds)
    except SystemExit as error:  # it names the exams; keep them out of the log
        write_csv([{"problem": line.strip()} for line in str(error).splitlines()[1:]], WORKING / "nnunet_problems.csv")
        raise SystemExit(f"{str(error).splitlines()[0]} They are listed in nnunet_problems.csv in this version's output.") from None
    log("dataset:", summary)
    preprocessed = WORKING / "nnUNet_preprocessed"
    env = nnunet_env(raw, preprocessed, WORKING / "nnUNet_results")
    subprocess.run(["nnUNetv2_plan_and_preprocess", "-d", str(dataset_id), "-pl", PLANNER, "-c", CONFIGURATION,
                    "-np", "4", "--verify_dataset_integrity"], check=True, env=env)
    name = f"Dataset{dataset_id:03d}_{SUBSETS[subset]}{'BFolds' if folds_from_b else ''}"
    shutil.copy2(raw / name / "splits_final.json", preprocessed / name / "splits_final.json")
    keep = WORKING / "nnUNet_raw" / name  # for nnunet-predict: the test images and the case mapping
    shutil.copytree(raw / name / "imagesTs", keep / "imagesTs", dirs_exist_ok=True)
    for file in ("dataset.json", "case_id_mapping.json", "splits_final.json"):
        shutil.copy2(raw / name / file, keep / file)
    log(f"preprocessed into {preprocessed / name}")


def unpack(archive: str, folder: str) -> Path:
    """A packed dataset (one .tar.xz archive, see the README) unpacked into SCRATCH, once per session."""

    target = SCRATCH / folder
    if target.is_dir():
        return target
    path = first(archive, depth=6)
    if path is None:
        raise SystemExit(f"Attach the dataset that holds {archive}.")
    SCRATCH.mkdir(parents=True, exist_ok=True)
    log(f"unpacking {path.name}")
    subprocess.run(["tar", "-xJf", str(path), "-C", str(SCRATCH)], check=True)
    if not target.is_dir():
        raise SystemExit(f"{path.name} did not unpack into {target}")
    return target


def spider_root() -> Path:
    """The folder holding SPIDER's images/ and masks/ (each nested once more in Kaggle's copy)."""

    match = first("masks/masks", depth=5) or first("masks/*.mha", depth=5)
    if match is None:
        raise SystemExit("Attach hatemmadi/spider-lumbar-spine-mri: no SPIDER masks under /kaggle/input.")
    return match.parent.parent


def b_cases(heldout: float = 0.0, spider_series: tuple[str, ...] = ("t2",), limit: int | None = None):
    """Every case B trains or is tested on, from the attached datasets, and the problems met finding them."""

    from . import multidataset as md

    cases, problems = md.cspineseg_cases(manifest(), cspineseg_root())
    for found, missing in (md.bids_spine_cases(unpack("ds005616.tar.xz", "ds005616"), "whole-spine", heldout),
                           md.bids_spine_cases(unpack("data-multi-subject.tar.xz", "data-multi-subject"),
                                               "spine-generic", by_site=True),
                           md.spider_cases(spider_root(), tuple(spider_series))):
        cases += found
        problems += missing
    neck = first("ds004507", depth=5)
    if neck is not None:
        cases += md.neck_positions_cases(neck)
    if limit:  # smoke test: a few training cases and one test case of each dataset
        kept, taken = [], {}
        for case in cases:
            key = (case.dataset, case.split)
            if taken.get(key, 0) < (limit if case.split == "train" else 1):
                kept.append(case)
                taken[key] = taken.get(key, 0) + 1
        cases = kept
    return cases, problems


def keep_test_files(folder: Path, keep: Path) -> list[str]:
    """Copy into the saved output what nnunet-predict and b-collect need from a raw dataset: the test images, the
    held-out labels and the case mapping. labelsTs exists only when a held-out set has labels, which B's default
    (nothing held out) never has, so a missing folder is skipped. Returns the folders copied."""

    keep.mkdir(parents=True, exist_ok=True)
    copied = []
    for sub in ("imagesTs", "labelsTs"):
        if (folder / sub).is_dir():
            shutil.copytree(folder / sub, keep / sub, dirs_exist_ok=True)
            copied.append(sub)
    for file in ("dataset.json", "case_id_mapping.json", "splits_final.json", "label_sets.json", "label_sets_agnostic.json"):
        if (folder / file).exists():
            shutil.copy2(folder / file, keep / file)
    return copied


def stage_b_prepare(part: int = 1, parts: int = 1, dataset_id: int | None = None, heldout: float = 0.0,
                    spider_series: tuple[str, ...] = ("t2",), limit: int | None = None, workers: int = 4,
                    naive: bool = False, tss_levels: bool = False) -> None:
    """B's nnU-Net data (plan, Section 5.3; spinebench.multidataset): CSpineSeg's development and silver exams,
    whole-spine (folds by subject), spine-generic (folds by site group, balanced over vendors) and SPIDER's public T2
    studies; CSpineSeg's 76 test exams and the neck-positions images as test images. B is scored on whole-spine and
    spine-generic out of fold (b-collect), so nothing is held out unless heldout says so.

    Attach CSpineSeg, the code, whole-spine, spine-generic, SPIDER and neck positions. The preprocessed data may
    not fit one notebook's 20 GB output, so it can be made in parts: run this stage once per part, with
    {"part": 1, "parts": 2} and then {"part": 2, "parts": 2}. Each run writes the whole raw dataset and plans it,
    which is deterministic, then preprocesses only its share of the training cases. Training attaches every part.

    naive writes baseline 4 instead, naive pooling (spinebench.baselines), as dataset 202: the same cases and
    folds, every label forced onto one of B's classes by heuristics. Train it with "trainer": "b".

    tss_levels names each CSpineSeg expert training exam's bodies and discs with TotalSpineSeg's levels where they
    are consistent (multidataset.tss_levels; a supervisor's review, 2026-11-16): attach TotalSpineSeg's tool run.
    The "b" arm then learns CSpineSeg's levels partly from TotalSpineSeg, which the paper must say; "b-agnostic"
    reads the same labels as plain body and disc."""

    from . import multidataset as md

    if not 1 <= part <= parts:
        raise SystemExit(f"part must be between 1 and parts ({parts})")
    dataset_id = dataset_id or (NAIVE_DATASET_ID if naive else B_DATASET_ID)
    pip(NNUNET)
    cases, problems = b_cases(heldout, tuple(spider_series), limit)
    levels_dir = None
    if tss_levels:
        levels_dir = first("predictions/totalspineseg", depth=6)
        if levels_dir is None:
            raise SystemExit("tss_levels needs TotalSpineSeg's tool run attached: its predictions/totalspineseg folder.")
        log(f"TotalSpineSeg's levels from {sum(1 for _ in levels_dir.glob('*.nii*'))} of its outputs")
    raw = SCRATCH / "nnUNet_raw"
    summary = md.write_b_dataset(cases, raw, dataset_id, workers=workers, naive=naive, levels_dir=levels_dir)
    problems += summary.pop("problems")
    if problems:  # they name exams and subjects; keep them out of the log
        write_csv([{"problem": p} for p in problems], WORKING / "b_problems.csv")
    log("dataset:", summary, f"| {len(problems)} cases left out, listed in b_problems.csv" if problems else "")
    name = summary["dataset"]
    folder = raw / name
    preprocessed = WORKING / "nnUNet_preprocessed"
    env = nnunet_env(raw, preprocessed, WORKING / "nnUNet_results")
    subprocess.run(["nnUNetv2_extract_fingerprint", "-d", str(dataset_id), "-np", str(workers),
                    "--verify_dataset_integrity"], check=True, env=env)
    subprocess.run(["nnUNetv2_plan_experiment", "-d", str(dataset_id), "-pl", PLANNER], check=True, env=env)
    if parts > 1:  # nnU-Net preprocesses whatever the raw folder holds, so give it a view of this part's cases
        cases_here = sorted(p.name.removesuffix("_0000.nii.gz") for p in (folder / "imagesTr").glob("*_0000.nii.gz"))
        mine = cases_here[part - 1::parts]
        view = SCRATCH / f"nnUNet_raw_part{part}" / name
        for sub in ("imagesTr", "labelsTr"):
            (view / sub).mkdir(parents=True, exist_ok=True)
        for case in mine:
            for source, target in ((folder / "imagesTr" / f"{case}_0000.nii.gz", view / "imagesTr" / f"{case}_0000.nii.gz"),
                                   (folder / "labelsTr" / f"{case}.nii.gz", view / "labelsTr" / f"{case}.nii.gz")):
                if not target.exists():
                    target.symlink_to(source)
        dataset = json.loads((folder / "dataset.json").read_text(encoding="utf-8"))
        (view / "dataset.json").write_text(json.dumps({**dataset, "numTraining": len(mine)}, indent=2), encoding="utf-8")
        env = nnunet_env(view.parent, preprocessed, WORKING / "nnUNet_results")
        log(f"part {part} of {parts}: {len(mine)} of {len(cases_here)} training cases")
    subprocess.run(["nnUNetv2_preprocess", "-d", str(dataset_id), "-plans_name", PLANS, "-c", CONFIGURATION,
                    "-np", str(workers)], check=True, env=env)
    for file in ("dataset.json", "splits_final.json", "label_sets.json", "label_sets_agnostic.json"):  # in every part
        if (folder / file).exists():
            shutil.copy2(folder / file, preprocessed / name / file)
    if part == 1:
        keep_test_files(folder, WORKING / "nnUNet_raw" / name)
    log(f"preprocessed {name}" + (f", part {part} of {parts}," if parts > 1 else "") + f" into {preprocessed / name}")


def stage_export_2d(spacing_mm: float = 1.0, limit: int | None = None, workers: int = 4) -> None:
    """The shared 2D dataset every 2D model trains on (runs_to_be_done/MODELS.md; spinebench.slices2d): B's
    training cases as sagittal slices at about spacing_mm in-plane, with B's label IDs and folds. B's case list,
    case IDs and folds come from B1's part-1 output, whose nnUNet_raw holds case_id_mapping.json, so they are B's
    exactly. Each case is read again from B1's datasets and checked as B1 checks it.

    Attach the code, B1-p1's notebook and B1's datasets. Writes /kaggle/working/spinebench_2d: cases/<case_id>.npz,
    index.csv, geometry.json, label_sets.json, splits_final.json and README.md. Then make it a private Kaggle
    dataset for the team: the notebook's Output tab, New Dataset. case_id_mapping.json, which names subjects,
    stays in B1's output. limit keeps that many cases of each dataset, for a smoke test."""

    from .slices2d import export_cases

    mapping_path = first(f"nnUNet_raw/Dataset{B_DATASET_ID:03d}_*/case_id_mapping.json", depth=6)
    if mapping_path is None:
        raise SystemExit("Attach B1-p1's notebook: its output's nnUNet_raw folder holds B's case list and folds.")
    folder = mapping_path.parent
    entries = [m for m in json.loads(mapping_path.read_text(encoding="utf-8")) if m["split"] == "train"]
    if limit:
        kept, taken = [], {}
        for entry in entries:
            if taken.get(entry["dataset"], 0) < limit:
                kept.append(entry)
                taken[entry["dataset"]] = taken.get(entry["dataset"], 0) + 1
        entries = kept
    log(f"B's case list: {len(entries)} training cases from {folder.name}")
    cases, _ = b_cases()
    summary = export_cases(entries, cases, WORKING / "spinebench_2d", folder / "label_sets.json",
                           folder / "splits_final.json", spacing_mm, workers)
    problems = summary.pop("problems")
    if problems:  # B's case IDs only, but keep them with the output
        write_csv([{"problem": p} for p in problems], WORKING / "export_2d_problems.csv")
    log("2D dataset:", summary, f"| {len(problems)} cases not written, listed in export_2d_problems.csv" if problems else "")


def trainer_source(base: str = "nnUNetTrainer") -> str:
    """A trainer that saves checkpoint_latest every SPINEBENCH_SAVE_EVERY epochs (default 10, not nnU-Net's
    50), so a session that ends loses less work. SPINEBENCH_EPOCHS, SPINEBENCH_ITERATIONS and
    SPINEBENCH_VAL_ITERATIONS shorten training, for smoke tests only."""

    module = ("nnunetv2.training.nnUNetTrainer.nnUNetTrainer" if base == "nnUNetTrainer"
              else "nnunetv2.training.nnUNetTrainer.variants.training_length.nnUNetTrainer_Xepochs")
    return f'''"""Written by spinebench.kaggle: {TRAINER} = {base}, checkpointing more often."""
import os

import torch

from {module} import {base} as _Base


class {TRAINER}(_Base):
    # nnU-Net records a trainer's arguments by reading this signature, so it must be nnUNetTrainer's own.
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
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


def b_trainer_shim(package_parent: Path) -> str:
    """The module that makes B's trainer visible in nnU-Net's trainer folder. nnU-Net runs training and prediction
    in fresh processes, so it puts the folder holding spinebench on the path first."""

    folder = str(package_parent)
    return (f'"""Written by spinebench.kaggle: B\'s trainers live in spinebench.b_trainer."""\n'
            "import sys\n\n"
            f"if {folder!r} not in sys.path:\n    sys.path.insert(0, {folder!r})\n\n"
            f"from spinebench.b_trainer import {', '.join(B_TRAINERS.values())}  # noqa: E402,F401\n")


def install_b_trainer() -> Path:
    result = subprocess.run([sys.executable, "-c", "import nnunetv2, os; print(os.path.dirname(nnunetv2.__file__))"],
                            capture_output=True, text=True, check=True)
    path = Path(result.stdout.strip()) / "training" / "nnUNetTrainer" / "spinebench_b_trainer.py"
    path.write_text(b_trainer_shim(Path(__file__).resolve().parent.parent), encoding="utf-8")
    return path


def nnunet_trainer(trainer: str, base_trainer: str = "nnUNetTrainer") -> str:
    """Install a trainer and return its class name: "spinebench" for the in-domain references, "b" for B, or one
    of B's ablation arms (B_TRAINERS)."""

    if trainer in B_TRAINERS:
        install_b_trainer()
        return B_TRAINERS[trainer]
    if trainer == "spinebench":
        install_trainer(base_trainer)
        return TRAINER
    raise SystemExit(f"Unknown trainer {trainer!r}; choose spinebench, {', '.join(B_TRAINERS)}")


def fold_dir(results: Path, dataset_id: int, fold: int, trainer: str = TRAINER) -> Path | None:
    matches = sorted(results.glob(f"Dataset{dataset_id:03d}_*/{trainer}__{PLANS}__{CONFIGURATION}/fold_{fold}"))
    return matches[0] if matches else None


def latest_training_log(fold: Path) -> Path | None:
    """The newest of nnU-Net's training logs in a fold folder; a resumed session holds every earlier session's log
    too. Their names carry unpadded dates (training_log_2026_12_7_08_37_53.txt), so they are ordered by those
    numbers: as text, 12 December's log sorts before 7 December's."""

    logs = sorted(fold.glob("training_log_*.txt"), key=lambda path: [int(n) for n in re.findall(r"\d+", path.name)])
    return logs[-1] if logs else None


def validated(fold: Path, trainer: str = TRAINER) -> bool:
    """Whether a trained fold's validation finished. nnU-Net writes validation/summary.json last; B's trainers then
    rename it and write summary_b.json (spinebench/b_trainer.py)."""

    return (fold / "validation" / ("summary_b.json" if trainer in B_TRAINERS.values() else "summary.json")).exists()


def merged_results() -> Path | None:
    """Every attached nnUNet_results folder, as one. A model's folds may train in separate notebooks, side by side
    on different accounts, so prediction and b-collect attach all of them. With one attached, that folder; with
    several, a folder in SCRATCH that links each model's files and each fold, taking a fold trained in more than
    one from the first output that finished it (checkpoint_final.pth). None if nothing is attached."""

    attached = find_all("nnUNet_results", depth=5)
    if len(attached) <= 1:
        return attached[0] if attached else None
    merged = SCRATCH / "nnUNet_results_merged"
    for root in attached:
        for model in sorted(root.glob("Dataset*/*__*__*")):
            target_model = merged / model.relative_to(root)
            target_model.mkdir(parents=True, exist_ok=True)
            for item in sorted(model.iterdir()):
                target = target_model / item.name
                if item.name == "plans.json" and target.exists() and target.read_bytes() != item.read_bytes():
                    raise SystemExit(f"The attached training outputs of {model.parent.name} used different plans: "
                                     "train every fold on the same nnU-Net data.")
                finished = (item / "checkpoint_final.pth").exists()
                if (item.name.startswith("fold_") and target.is_symlink() and finished
                        and not (target / "checkpoint_final.pth").exists()):
                    target.unlink()
                if not target.exists():
                    target.symlink_to(item, target_is_directory=item.is_dir())
    for model in sorted(merged.glob("Dataset*/*__*__*")):
        folds = sorted(f.name.removeprefix("fold_") for f in model.glob("fold_*"))
        done = sorted(f.name.removeprefix("fold_") for f in model.glob("fold_*") if (f / "checkpoint_final.pth").exists())
        log(f"{model.parent.name}/{model.name}: folds {', '.join(folds)} from {len(attached)} training outputs; "
            f"finished: {', '.join(done) or 'none'}")
    return merged


def merge_preprocessed(destination: Path) -> int:
    """Copy every attached nnUNet_preprocessed folder into destination. B's data may come in parts, each the output
    of one nnU-Net preparation run; parts must share their plans. Returns the number of folders merged."""

    attached = find_all("nnUNet_preprocessed", depth=5)
    if not attached:
        raise SystemExit("Attach the output of the nnunet-prepare run (or every part of the b-prepare run).")
    plans: dict[str, str] = {}
    for folder in attached:
        for path in sorted(folder.glob(f"Dataset*/{PLANS}.json")):
            text = path.read_text(encoding="utf-8")
            if plans.setdefault(path.parent.name, text) != text:
                raise SystemExit(f"The attached parts of {path.parent.name} were planned differently; prepare them again.")
        copy_missing(folder, destination, gzip_nii=True)  # a Kaggle dataset's .nii.gz files arrive as .nii
    return len(attached)


def usage() -> str:
    """GPU utilization and memory, the CPU load and the RAM in use, for the log: whether the CPUs keep the GPUs
    fed, and how close a session is to running out of memory."""

    gpus = "no GPU"
    if shutil.which("nvidia-smi"):
        query = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader"],
                               capture_output=True, text=True)
        gpus = query.stdout.strip().replace("\n", "; ")
    memory = ""
    try:  # Linux only: the RAM in use, for the exports at the end of training
        info = {line.split(":")[0]: int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()}
        memory = f"; RAM {(info['MemTotal'] - info['MemAvailable']) / 2**20:.1f} of {info['MemTotal'] / 2**20:.1f} GB in use"
    except (OSError, KeyError, ValueError, IndexError):
        pass
    return f"GPU (index, use, memory): {gpus}; CPU load {os.getloadavg()[0]:.1f} on {os.cpu_count()} CPUs{memory}"


def run_until(commands: list[tuple[list[str], dict[str, str]]], stop_at: float, poll: float = 30.0,
              restarts: list[tuple[list[str], dict[str, str]]] | None = None, tries: int = 1,
              report_every: float | None = None) -> list[int | None]:
    """Run the commands side by side; stop them all at stop_at. A command that fails is replaced by its restart
    command, up to tries - 1 times. Logs usage() every report_every seconds. Returns each command's last exit
    code, None if stopped."""

    processes = [subprocess.Popen(command, env=env) for command, env in commands]
    left = [tries - 1] * len(commands)
    reported = time.time()
    while any(p.poll() is None for p in processes) and time.time() < stop_at:
        time.sleep(poll)
        for i, process in enumerate(processes):
            if process.poll() not in (None, 0) and left[i] > 0 and time.time() < stop_at:
                left[i] -= 1
                log(f"command {i + 1} failed with exit code {process.returncode}; starting it again")
                command, env = (restarts or commands)[i]
                processes[i] = subprocess.Popen(command, env=env)
        if report_every and time.time() - reported >= report_every:
            log(usage())
            reported = time.time()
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


def stage_nnunet_train(dataset_id: int | tuple[int, ...] = 101, folds: tuple[int, ...] = (0,),
                       base_trainer: str = "nnUNetTrainer_250epochs", hours: float = SESSION_HOURS, smoke: bool = False,
                       torch_compile: bool = False, tries: int = 3, report_minutes: float = 15.0,
                       trainer: str | tuple[str, ...] = "spinebench", resume: bool = False) -> None:
    """Train the folds side by side, one per GPU. A fold that fails is started again from its last checkpoint,
    up to tries times in all. trainer may name several trainers, and dataset_id several datasets, which train side
    by side too: every dataset with every trainer and every fold, at most one run per GPU. So {"dataset_id":
    (101, 102), "folds": (4,)} trains fold 4 of both CSpineSeg models in one session, attaching both
    nnunet-prepare outputs. A model's folds may also train in separate notebooks at once: prediction merges them.

    Every model trains for 250 epochs unless base_trainer says otherwise (plan, Section 5.7): on a T4, ResEnc-M
    takes about 1.2 s per iteration, so nnU-Net's 1,000 epochs of 250 would take about 85 hours per fold. Use the
    same base_trainer in every session of a model. torch_compile turns on torch.compile, nnU-Net's default on
    CUDA. It is off here: in the first two-fold run on Kaggle (2026-10-30), with it on, one fold's data workers
    crashed at start-up; with it off, both folds trained with the GPUs at 100%.

    trainer "b" trains B (spinebench/b_trainer.py, which sets its own 250 epochs) on the b-prepare data, dataset 201:
    attach every part of that run. Its ablation arms ("b-uniform", "b-perdataset", "b-equalweights") have their
    own model folders, so ("b", "b-uniform") with folds (0,) trains both arms of fold 0, one per T4.

    resume=True is for a session that continues earlier ones: it stops before training if a run would start afresh,
    with no checkpoint to continue from in the attached outputs. Without it, a session whose earlier output was
    not attached would spend its 11 hours repeating the first epochs. With several earlier sessions attached, each
    fold continues from the one that got furthest with it (copy_results)."""

    started = time.time()
    pip(NNUNET)
    names = [nnunet_trainer(t, base_trainer) for t in ((trainer,) if isinstance(trainer, str) else trainer)]
    preprocessed = SCRATCH / "nnUNet_preprocessed"  # nnU-Net unpacks the data next to it, so it must be writable
    merge_preprocessed(preprocessed)
    results = WORKING / "nnUNet_results"
    previous = find_all("nnUNet_results", depth=5)
    if previous:
        log(f"resuming: copied {copy_results(previous, results)} files of earlier training")
    gpus = has_gpu()
    if smoke:
        os.environ.update({"SPINEBENCH_EPOCHS": "2", "SPINEBENCH_ITERATIONS": "2", "SPINEBENCH_VAL_ITERATIONS": "1",
                           "SPINEBENCH_SAVE_EVERY": "1"})
    datasets = (dataset_id,) if isinstance(dataset_id, int) else tuple(dataset_id)
    commands, restarts, launched, afresh = [], [], [], []
    runs = [(dataset, name, fold) for dataset in datasets for name in names for fold in folds]

    def label(dataset: int, name: str, fold: int) -> str:
        return " ".join([*([f"dataset {dataset}"] if len(datasets) > 1 else []), *([name] if len(names) > 1 else []),
                         f"fold {fold}"])

    for slot, (dataset, name, fold) in enumerate(runs):
        existing = fold_dir(results, dataset, fold, name)
        trained = existing is not None and (existing / "checkpoint_final.pth").exists()
        if trained and validated(existing, name):
            log(f"{label(dataset, name, fold)} already finished")
            continue
        command = ["nnUNetv2_train", str(dataset), CONFIGURATION, str(fold), "-p", PLANS, "-tr", name]
        if not gpus:
            command += ["-device", "cpu"]
        env = nnunet_env(SCRATCH / "nnUNet_raw", preprocessed, results, processes=2 if len(runs) > 1 else None)
        env["nnUNet_compile"] = "t" if torch_compile else "f"
        if gpus:
            env["CUDA_VISIBLE_DEVICES"] = str(slot % gpus)
        if trained:  # trained, but its validation did not finish, as when a session's time ran out during it
            commands.append((command + ["--val"], env))
            restarts.append((command + ["--val"], env))
        else:  # --c continues from the latest checkpoint, and starts afresh if there is none yet.
            continues = existing is not None and (existing / "checkpoint_latest.pth").exists()
            if not continues:
                afresh.append(label(dataset, name, fold))
            commands.append((command + ["--c"] if continues else command, env))
            restarts.append((command + ["--c"], env))
        launched.append((dataset, name, fold))
        log("validating:" if trained else "training:", " ".join(commands[-1][0]),
            f"on {'GPU ' + env['CUDA_VISIBLE_DEVICES'] if gpus else 'CPU'}")
    if resume and afresh:
        raise SystemExit(f"resume is set, but {', '.join(afresh)} would start afresh: no attached output holds its "
                         "checkpoint_latest.pth. Attach the previous session's notebook.")
    if len(commands) > max(gpus, 1):
        raise SystemExit(f"{len(commands)} runs but {max(gpus, 1)} device(s): train at most one fold per GPU at once.")
    codes = run_until(commands, started + hours * 3600, restarts=restarts, tries=tries,
                      report_every=report_minutes * 60 if gpus else None)
    for (dataset, name, fold), code in zip(launched, codes):
        state = ("stopped at the time budget; attach this version's output and run again to continue" if code is None
                 else "finished" if code == 0 else f"failed with exit code {code}")
        log(f"{label(dataset, name, fold)}: {state}")
        progress = fold_dir(results, dataset, fold, name)
        if progress is not None:
            latest = latest_training_log(progress)
            if latest is not None:
                epochs = [line for line in latest.read_text(errors="ignore").splitlines() if "Epoch time" in line]
                log(f"{label(dataset, name, fold)}: {len(epochs)} epochs this session; "
                    f"last: {epochs[-1].strip() if epochs else 'none'}")


def stage_nnunet_predict(dataset_id: int = 101, folds: tuple[int, ...] = (0,), name: str | None = None,
                         checkpoint: str = "checkpoint_final.pth", trainer: str = "spinebench",
                         token: str | None = None) -> None:
    """Predict the test images. For B (trainer "b", dataset 201), CSpineSeg's test exams go to predictions/<name>/
    as for every model, and the other test sets (neck positions; whole-spine's held-out subjects, if b-prepare held
    any out) to subfolders. B is reported per fold beside the ensemble, so for B run this once per fold,
    {"folds": (k,), "name": "spinebench-b-fold<k>"}, and once with all five. token names the dataset token the
    b-token arm gives the test images (default cspineseg). Attach every training notebook that holds one of the
    folds: their outputs are merged (merged_results)."""

    from .nnunet_export import EXPORT_WORKERS

    pip(NNUNET)
    trainer_name = nnunet_trainer(trainer)
    results = merged_results()
    test_images = first(f"nnUNet_raw/Dataset{dataset_id:03d}_*/imagesTs", depth=6)
    if results is None or test_images is None:
        raise SystemExit("Attach every nnunet-train output of the model (nnUNet_results) and the nnunet-prepare "
                         "output (nnUNet_raw).")
    mapping = json.loads((test_images.parent / "case_id_mapping.json").read_text())
    raw_name = test_images.parent.name
    test_images = with_nii_gz(test_images, SCRATCH / "imagesTs")
    name = name or ("naive-pooling" if dataset_id == NAIVE_DATASET_ID else f"spinebench-{trainer}"
                    if trainer in B_TRAINERS else f"nnunet-{raw_name.split('_', 1)[1].lower()}")
    scratch_out = SCRATCH / "nnunet_predictions"
    env = nnunet_env(SCRATCH / "nnUNet_raw", SCRATCH / "nnUNet_preprocessed", results)
    if token:
        env["SPINEBENCH_B_TOKEN"] = token
    arguments = ["-i", str(test_images), "-o", str(scratch_out), "-d", str(dataset_id), "-c", CONFIGURATION,
                 "-p", PLANS, "-tr", trainer_name, "-f", *map(str, folds), "-chk", checkpoint]
    if trainer in B_TRAINERS:  # 73 classes: the lighter export (spinebench.nnunet_export), two cases at a time
        command = [sys.executable, "-m", "spinebench.nnunet_export", *arguments,
                   "-npp", str(EXPORT_WORKERS), "-nps", str(EXPORT_WORKERS)]
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(Path(__file__).resolve().parent.parent),
                                                          env.get("PYTHONPATH")]))
    else:
        command = ["nnUNetv2_predict", *arguments]
    if not has_gpu():
        command += ["-device", "cpu"]
    log("predicting:", " ".join(command))
    subprocess.run(command, check=True, env=env)
    out = WORKING / "predictions" / name
    out.mkdir(parents=True, exist_ok=True)
    moved: dict[str, int] = {}
    for entry in mapping:
        source = scratch_out / f"{entry['case_id']}.nii.gz"
        if entry["split"] != "test" or not source.exists():
            continue
        stem = entry.get("output_name") or Path(entry["image_file"]).name.split(".nii")[0]
        test_set = entry.get("test_set", "")
        folder = out if test_set in ("", "cspineseg-test") else out / test_set
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, folder / f"{stem}.nii.gz")
        moved[test_set or "cspineseg-test"] = moved.get(test_set or "cspineseg-test", 0) + 1
    tool = "spinebench-b" if trainer in B_TRAINERS else "cspineseg"
    log(f"test predictions in {out}: {moved} (score them with --tool {tool})")


def stage_b_summary(dataset_id: int = B_DATASET_ID, trainer: str | tuple[str, ...] = ("b", "b-agnostic"),
                    fold: int = 0) -> None:
    """B's validation summary, validation/summary_b.json, for an arm whose validation exported every case but whose
    session ended before the summary was written: on 2026-11-21 the fixed fold 0's b-agnostic exported all 338
    cases and was stopped by the time budget while B's summary was being computed. It needs no GPU: it copies the
    attached training output into this notebook's output, as a resumed session would, then writes each missing
    summary as B's trainer does (multidataset.validation_summary), from the validation masks and the ground truth
    in B's data, with the arm's own label sets. An arm with a validation case missing is left for a GPU session:
    nnunet-train with resume. Attach the code, B's data (spinebench-b-data) and the training notebook. CPU."""

    from concurrent.futures import ThreadPoolExecutor

    pip(NNUNET)
    from . import b_trainer
    from . import multidataset as md

    previous = find_all("nnUNet_results", depth=5)
    data = first(f"nnUNet_preprocessed/Dataset{dataset_id:03d}_*/splits_final.json", depth=6)
    if not previous or data is None:
        raise SystemExit("Attach the training notebook (nnUNet_results) and B's data (spinebench-b-data).")
    data = data.parent
    results = WORKING / "nnUNet_results"
    log(f"copied {copy_results(previous, results)} files of the training output")
    expected = sorted(json.loads((data / "splits_final.json").read_text(encoding="utf-8"))[fold]["val"])
    references = SCRATCH / "gt_segmentations"
    references.mkdir(parents=True, exist_ok=True)

    def reference(case: str) -> None:  # B's data holds the ground truth as .nii; the summary reads .nii.gz names
        target = references / f"{case}.nii.gz"
        source = next((p for p in (data / "gt_segmentations" / f"{case}.nii.gz",
                                   data / "gt_segmentations" / f"{case}.nii") if p.is_file()), None)
        if source is None:
            raise SystemExit(f"B's data has no ground truth for validation case {case}.")
        if not target.exists():
            if source.name.endswith(".nii.gz"):
                shutil.copy2(source, target)
            else:
                import gzip

                with open(source, "rb") as raw, gzip.open(target, "wb", compresslevel=1) as packed:
                    shutil.copyfileobj(raw, packed, 16 * 2**20)

    for name in (trainer,) if isinstance(trainer, str) else trainer:
        arm = B_TRAINERS[name]
        folder = fold_dir(results, dataset_id, fold, arm)
        if folder is None or not (folder / "checkpoint_final.pth").exists():
            log(f"{arm} fold {fold}: not trained to the end; train it with nnunet-train")
            continue
        validation = folder / "validation"
        if (validation / "summary_b.json").exists():
            log(f"{arm} fold {fold}: already has its summary")
            continue
        exported = {p.name.removesuffix(".nii.gz") for p in validation.glob("*.nii.gz")}
        missing = [case for case in expected if case not in exported]
        if missing:
            log(f"{arm} fold {fold}: {len(missing)} of {len(expected)} validation cases not exported; finish them "
                "with nnunet-train and resume, on GPU")
            continue
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(reference, expected))
        sets = json.loads((data / getattr(b_trainer, arm).sets_name).read_text(encoding="utf-8"))
        if (validation / "summary.json").exists():
            (validation / "summary.json").replace(validation / "summary_nnunet_label_ids.json")
        started = time.time()
        summary = md.validation_summary(validation, references, sets)
        if summary["cases"] != len(expected):
            raise SystemExit(f"{arm} fold {fold}: the summary read {summary['cases']} of {len(expected)} cases.")
        (validation / "summary_b.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        log(f"{arm} fold {fold}: summary_b.json written from {summary['cases']} cases in "
            f"{(time.time() - started) / 60:.0f} min; for model choices: {summary['for_selection']}")


def stage_b_collect(dataset_id: int = B_DATASET_ID, trainer: str = "b") -> None:
    """Gather B's out-of-fold predictions: each fold's validation cases, predicted by the fold model that never saw
    them (nor, for spine-generic, their site group), from nnU-Net's fold_<k>/validation exports. They go to
    predictions/spinebench-<trainer>-oof/<dataset>/<name>.nii.gz, with folds.csv giving each case's fold. These
    are B's spine-generic and whole-spine results, and its CSpineSeg development predictions. Attach every training
    output that holds one of the folds (they are merged) and the part-1 output of b-prepare (for the case mapping)."""

    results = merged_results()
    raw = first(f"nnUNet_raw/Dataset{dataset_id:03d}_*/case_id_mapping.json", depth=6)
    if results is None or raw is None:
        raise SystemExit("Attach the training outputs (nnUNet_results) and b-prepare's part 1 (nnUNet_raw).")
    entries = {m["case_id"]: m for m in json.loads(raw.read_text(encoding="utf-8"))}
    model = f"{B_TRAINERS[trainer]}__{PLANS}__{CONFIGURATION}"
    out = WORKING / "predictions" / f"spinebench-{trainer}-oof"
    rows, counts = [], {}
    for prediction in sorted(results.glob(f"Dataset{dataset_id:03d}_*/{model}/fold_*/validation/*.nii.gz")):
        entry = entries.get(prediction.name.removesuffix(".nii.gz"))
        if entry is None:
            continue
        fold = prediction.parent.parent.name.removeprefix("fold_")
        target = out / entry["dataset"] / f"{entry['output_name']}.nii.gz"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(prediction, target)
        rows.append({"dataset": entry["dataset"], "name": entry["output_name"], "fold": fold})
        counts[f"{entry['dataset']} fold {fold}"] = counts.get(f"{entry['dataset']} fold {fold}", 0) + 1
    if not rows:
        raise SystemExit(f"No validation predictions of {model} found: did every fold finish training?")
    write_csv(rows, out / "folds.csv")
    log(f"out-of-fold predictions in {out}:", dict(sorted(counts.items())))


def stage_b_audit(dataset_id: int = B_DATASET_ID, fold: int = 0, trainers: tuple[str, ...] = ("b", "b-uniform"),
                  min_voxels: int = 500, indomain: tuple[int, ...] = ()) -> None:
    """Checks of one fold of B before its numbers are used (spinebench/b_audit.py; a supervisor's review of B2,
    2026-11-16), on CPU. Attach every b-prepare output (part 1 holds the case mapping and label sets; each part
    holds some of the references, nnU-Net's gt_segmentations) and the training output that holds the fold's
    validation: for B2, spinebench-b-train-f0-s4.

    1. The split: per dataset, the groups of the fold's validation, its training and the test set, and how many any
       two share; for CSpineSeg, repeat exams and the silver exams of validation patients.
    2. CSpineSeg's expert exams in the fold, each trainer scored with marginal, plain and plain C2-T1 Dice.
    3. whole-spine's subjects in the fold, each trainer's per-level and level-agnostic Dice and level shifts.
    4. With indomain, such as (111, 112): in-domain nnU-Nets trained on B's folds (nnunet-prepare's folds_from_b),
       scored on the same CSpineSeg expert exams with the same Dice as B's "extent", the score stage's, and paired
       with each trainer exam by exam. Attach their nnunet-prepare and training outputs too. trainers=() scores the
       in-domain models alone, without B's references or training output.

    The log gets counts and aggregates, and whole-spine subjects by number only. b_audit/ in the output gets the
    per-case tables, by B's case IDs: like the case mapping, they stay on Kaggle."""

    import nibabel as nib
    import numpy as np

    from . import b_audit as audit
    from .multidataset import existing_nifti

    raw = first(f"nnUNet_raw/Dataset{dataset_id:03d}_*/case_id_mapping.json", depth=6)
    references = find_all(f"nnUNet_preprocessed/Dataset{dataset_id:03d}_*/gt_segmentations", depth=6)
    results = merged_results()
    if raw is None or results is None or (trainers and not references):
        raise SystemExit("Attach every b-prepare output and the training output that holds the fold's validation.")
    mapping = json.loads(raw.read_text(encoding="utf-8"))
    sets = json.loads((raw.parent / "label_sets.json").read_text(encoding="utf-8"))
    out = WORKING / "b_audit"
    out.mkdir(parents=True, exist_ok=True)
    models = {t: f"{B_TRAINERS[t]}__{PLANS}__{CONFIGURATION}" for t in trainers}

    split = audit.split_audit(mapping, fold)
    (out / "split_audit.json").write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")
    for dataset, entry in split.items():
        if dataset != "clean":
            log(f"split, {dataset}:", json.dumps(entry))
    log("split: every group is on one side" if split["clean"] else "split: SOME GROUPS ARE ON TWO SIDES, above")

    def reference_of(case_id: str) -> Path | None:
        for folder in references:
            found = existing_nifti(folder / f"{case_id}.nii.gz")
            if found is not None:
                return found
        return None

    def prediction_of(trainer: str, case_id: str) -> Path | None:
        found = sorted(results.glob(f"Dataset{dataset_id:03d}_*/{models[trainer]}/fold_{fold}/validation/{case_id}.nii.gz"))
        return found[0] if found else None

    def pairs(rows: list[dict]):
        """Each case's reference and every trainer's prediction, as arrays; cases missing one are counted."""
        missing = 0
        for row in rows:
            reference = reference_of(row["case_id"])
            predictions = {t: prediction_of(t, row["case_id"]) for t in trainers}
            if reference is None or None in predictions.values():
                missing += 1
                continue
            image = nib.load(str(reference))
            target = np.asarray(image.dataobj)
            arrays = {t: np.asarray(nib.load(str(p)).dataobj) for t, p in predictions.items()}
            if any(a.shape != target.shape for a in arrays.values()):
                missing += 1
                continue
            yield row, target, arrays, image.affine
        if missing:
            log(f"{missing} cases left out: a reference or a prediction missing, or of another shape")

    def f(value: float | None, digits: int = 4) -> str:
        return "n/a" if value is None else f"{value:.{digits}f}"

    validation = [m for m in mapping if m["split"] == "train" and m["fold"] == fold]
    official = {}
    for trainer, model in models.items():
        found = sorted(results.glob(f"Dataset{dataset_id:03d}_*/{model}/fold_{fold}/validation/summary_b.json"))
        official[trainer] = json.loads(found[0].read_text(encoding="utf-8"))["for_selection"] if found else {}

    expert = [m for m in validation if m["dataset"] == "cspineseg" and m["protocol"] == "cspineseg-expert"]
    orders: dict[str, dict[str, list]] = {"CSpineSeg": {t: [] for t in trainers}, "whole-spine": {t: [] for t in trainers}}
    b_extent: dict[tuple[str, str], float | None] = {}
    indomain_rows: list[dict] = []
    if trainers:
        rows, marginal = [], {t: [] for t in trainers}
        classes = {t: {"bodies": np.zeros(len(sets["fine_classes"]), dtype=np.int64),
                       "discs": np.zeros(len(sets["fine_classes"]), dtype=np.int64)} for t in trainers}
        body_ids = audit.structure_ids(sets, "cspineseg-expert", "body")
        disc_ids = audit.structure_ids(sets, "cspineseg-expert", "disc")
        agreement = {t: [0, 0] for t in trainers}
        with_levels = 0
        for row, target, arrays, affine in pairs(expert):
            bodies, discs = np.isin(target, body_ids), np.isin(target, disc_ids)
            named = False
            for trainer, prediction in arrays.items():
                agreed, checked = audit.level_agreement(prediction, target, sets)
                agreement[trainer][0] += agreed
                agreement[trainer][1] += checked
                named = named or checked > 0
                scores = audit.cspineseg_scores(prediction, target, sets, affine=affine)
                classes[trainer]["bodies"] += audit.class_counts(prediction, bodies)
                classes[trainer]["discs"] += audit.class_counts(prediction, discs)
                orders["CSpineSeg"][trainer].append(audit.level_order(prediction, bodies))
                rows.append({"case_id": row["case_id"], "trainer": trainer, **scores,
                             "level order": orders["CSpineSeg"][trainer][-1], "levels agreed": agreed,
                             "levels checked": checked})
                marginal[trainer].append({k.removeprefix("marginal "): v for k, v in scores.items()
                                          if k in ("marginal body", "marginal disc") and v is not None})
            with_levels += named
        write_csv(rows, out / "cspineseg_expert.csv")
        log(f"CSpineSeg expert exams in fold {fold}: {len(expert)}; scored: {len(rows) // max(len(trainers), 1)}; "
            f"with TotalSpineSeg's levels: {with_levels}")
        for trainer, (agreed, checked) in agreement.items():
            if checked:
                log(f"{trainer}: bodies named with TotalSpineSeg's level: {agreed} of {checked} ({100 * agreed / checked:.1f}%)")
        for trainer in trainers:
            mine = [r for r in rows if r["trainer"] == trainer]
            log(f"{trainer}: marginal Dice, as summary_b.json: {f(audit.per_label_mean(marginal[trainer]))} "
                f"(summary_b.json: {f(official[trainer].get('cspineseg-expert'))})")
            for name in ("marginal", "plain", "plain C2-T1", "extent"):
                macro = audit.summary([r[f"{name} macro"] for r in mine])
                parts = {p: audit.summary([r[f"{name} {p}"] for r in mine])["mean"] for p in ("body", "disc")}
                below = sum(r[f"{name} macro"] is not None and r[f"{name} macro"] < 0.8 for r in mine)
                log(f"{trainer}, {name} Dice per exam: mean {f(macro['mean'])}, SD {f(macro['sd'])}, median "
                    f"{f(macro['median'])}, 5th percentile {f(macro['p05'])}, min {f(macro['min'])}; body "
                    f"{f(parts['body'])}, disc {f(parts['disc'])}; {below} of {macro['n']} exams under 0.80")
            for structure, counts in classes[trainer].items():
                total = max(int(counts.sum()), 1)
                groups = ", ".join(f"{group} {100 * n / total:.1f}%" for group, n in audit.class_groups(counts).items() if n)
                top = ", ".join(f"{sets['fine_classes'][c]} {100 * counts[c] / total:.1f}%"
                                for c in np.argsort(counts)[::-1][:8] if counts[c])
                log(f"{trainer}, what B called CSpineSeg's reference {structure}: {groups}; most: {top}")
        b_extent = {(r["case_id"], r["trainer"]): r["extent macro"] for r in rows}

    for dataset in indomain:  # in-domain nnU-Nets on B's folds (nnunet-prepare's folds_from_b): the same exams and Dice
        name = f"in-domain {dataset}"
        indomain_raw = first(f"nnUNet_raw/Dataset{dataset:03d}_*/case_id_mapping.json", depth=6)
        indomain_references = find_all(f"nnUNet_preprocessed/Dataset{dataset:03d}_*/gt_segmentations", depth=6)
        if indomain_raw is None or not indomain_references:
            log(f"{name}: not scored; attach its nnunet-prepare output, which holds its case mapping and references")
            continue
        by_series = {m["series_submitter_id"]: m["case_id"] for m in json.loads(indomain_raw.read_text(encoding="utf-8"))
                     if m["split"] == "train"}
        model, scored, missing = f"{TRAINER}__{PLANS}__{CONFIGURATION}", [], 0
        for row in expert:
            case = by_series.get(row["source_id"])
            reference = next((p for folder in indomain_references if case and (p := existing_nifti(folder / f"{case}.nii.gz"))), None)
            found = sorted(results.glob(f"Dataset{dataset:03d}_*/{model}/fold_{fold}/validation/{case}.nii.gz")) if case else []
            if reference is None or not found:
                missing += 1
                continue
            image = nib.load(str(reference))
            target, prediction = np.asarray(image.dataobj), np.asarray(nib.load(str(found[0])).dataobj)
            if prediction.shape != target.shape:
                missing += 1
                continue
            scored.append({"case_id": row["case_id"], "model": name, **audit.extent_dice(prediction, target, image.affine)})
        indomain_rows += scored
        macro = audit.summary([r["extent macro"] for r in scored])
        parts = {p: audit.summary([r[f"extent {p}"] for r in scored])["mean"] for p in ("body", "disc")}
        log(f"{name}, extent Dice per exam: mean {f(macro['mean'])}, SD {f(macro['sd'])}, median {f(macro['median'])}, "
            f"5th percentile {f(macro['p05'])}, min {f(macro['min'])}; body {f(parts['body'])}, disc {f(parts['disc'])}; "
            f"{macro['n']} of {len(expert)} exams" + (f"; {missing} without a reference or prediction" if missing else ""))
        for trainer in trainers:
            differences = [b_extent[(r["case_id"], trainer)] - r["extent macro"] for r in scored
                           if r["extent macro"] is not None and b_extent.get((r["case_id"], trainer)) is not None]
            if differences:
                log(f"{trainer} minus {name}, extent Dice per exam: mean {f(float(np.mean(differences)))}, median "
                    f"{f(float(np.median(differences)))}; {trainer} higher in {sum(d > 0 for d in differences)} of "
                    f"{len(differences)} exams")
    if indomain_rows:
        write_csv(indomain_rows, out / "indomain_expert.csv")

    if trainers:
        whole = [m for m in validation if m["dataset"] == "whole-spine"]
        rows, labels = [], {t: [] for t in trainers}
        vertebra_ids = sorted(e["id"] for e in sets["ids"] if e["protocol"] == "whole-spine"
                              and e["name"].split(":", 1)[1] in audit.VERTEBRAE)
        for number, (row, target, arrays, _) in enumerate(pairs(whole), start=1):
            line = []
            for trainer, prediction in arrays.items():
                scores = audit.whole_spine_scores(prediction, target, sets, min_voxels=min_voxels)
                orders["whole-spine"][trainer].append(audit.level_order(prediction, np.isin(target, vertebra_ids)))
                labels[trainer].append(scores.pop("labels"))
                rows.append({"case_id": row["case_id"], "subject": number, "trainer": trainer, **scores})
                line.append(f"{trainer} per-level {f(scores['per-level dice'], 3)}, agnostic {f(scores['agnostic dice'], 3)}, "
                            f"{scores['shifted']} of {scores['vertebrae checked']} vertebrae shifted"
                            + (f" by {scores['offsets']}" if scores["offsets"] else "")
                            + (f", {scores['missed']} missed" if scores["missed"] else ""))
            log(f"whole-spine subject {number}:", "; ".join(line))
        write_csv(rows, out / "whole_spine.csv")
        subjects = len(rows) // max(len(trainers), 1)
        log(f"whole-spine subjects in fold {fold}: {len(whole)}; scored: {subjects}")
        for trainer in trainers:
            mine = [r for r in rows if r["trainer"] == trainer]
            log(f"{trainer}: per-label mean, as summary_b.json: {f(audit.per_label_mean(labels[trainer]))} "
                f"(summary_b.json: {f(official[trainer].get('whole-spine'))}); per-subject mean "
                f"{f(audit.summary([r['per-level dice'] for r in mine])['mean'])}; level-agnostic "
                f"{f(audit.summary([r['agnostic dice'] for r in mine])['mean'])}; subjects with a shifted vertebra: "
                f"{sum(r['shifted'] > 0 for r in mine)} of {len(mine)}; with a missed one: {sum(r['missed'] > 0 for r in mine)}")
        if len(trainers) == 2 and subjects:
            first_arm, second_arm = trainers
            by_subject = {(r["subject"], r["trainer"]): r["per-level dice"] for r in rows}
            differences = [by_subject[(s, first_arm)] - by_subject[(s, second_arm)] for s in range(1, subjects + 1)
                           if by_subject[(s, first_arm)] is not None and by_subject[(s, second_arm)] is not None]
            log(f"whole-spine, {first_arm} minus {second_arm} per subject: higher in {sum(d > 0 for d in differences)} "
                f"of {len(differences)}; mean gap {f(float(np.mean(differences)))}; without the 1, 2 and 3 largest gaps: "
                + ", ".join(f"{d:.4f}" for d in audit.dropping_largest(differences)[1:]))
        for dataset, by_trainer in orders.items():
            for trainer, values in by_trainer.items():
                known = [v for v in values if v is not None]
                log(f"{dataset}, {trainer}: B's vertebra levels run head to foot (r < -0.5) in "
                    f"{sum(v < -0.5 for v in known)}, foot to head (r > 0.5) in {sum(v > 0.5 for v in known)}, neither in "
                    f"{sum(-0.5 <= v <= 0.5 for v in known)}, of {len(values)} cases; fewer than three levels in "
                    f"{len(values) - len(known)}; median r {f(float(np.median(known)) if known else None, 2)}")


def stage_b_label_check(dataset_id: int = B_DATASET_ID, cases: int = 4) -> None:
    """The CPU sanity check of B's labels before any GPU time (a supervisor's review, 2026-11-16). Attach every
    b-prepare output. Prints how whole-spine, spine-generic and SPIDER read a vertebra and their background, from
    the written label_sets.json; then, for the first cases CSpineSeg exams of each provenance, each region's
    voxels, its heights from the annotated range's top and the classes it allows, and whether every voxel keeps
    its region's rule. On exams that carry TotalSpineSeg's levels (b-prepare's tss_levels), the levels their bodies
    and discs take, which must run unbroken head to foot. Exams are numbered, not named."""

    import nibabel as nib
    import numpy as np

    from . import b_audit as audit
    from .labelmaps import world_axis
    from .levels import DISCS, VERTEBRAE
    from .multidataset import BOTTOM_MM, REGIONS, TOP_MM, existing_nifti

    raw = first(f"nnUNet_raw/Dataset{dataset_id:03d}_*/case_id_mapping.json", depth=6)
    references = find_all(f"nnUNet_preprocessed/Dataset{dataset_id:03d}_*/gt_segmentations", depth=6)
    if raw is None or not references:
        raise SystemExit("Attach every b-prepare output: part 1 holds the case mapping and label sets.")
    sets = json.loads((raw.parent / "label_sets.json").read_text(encoding="utf-8"))
    fine, by_name = sets["fine_classes"], {e["name"]: e for e in sets["ids"]}
    log(f"label_sets.json: {len(sets['ids'])} label IDs, {len(fine)} fine classes")
    for name in ("whole-spine:C5", "whole-spine:background", "spine-generic:C5", "spine-generic:background",
                 "spider:vertebra", "spider:background"):
        if name in by_name:
            log(f"{name} may be: {audit.describe_classes(by_name[name]['fine'], fine)}")
    mapping = json.loads(raw.read_text(encoding="utf-8"))
    broken_total, named_total = 0, 0

    def span(levels: list[str]) -> str:
        return f"{levels[0]} to {levels[-1]} ({len(levels)})" if levels else "none"

    for protocol in ("cspineseg-expert", "cspineseg-silver"):
        regions = {label: by_name[f"{protocol}:{label}"]["id"] for label in ("body", "disc", *REGIONS)}
        structures = audit.structure_ids(sets, protocol, "body") + audit.structure_ids(sets, protocol, "disc")
        for label in ("body", "disc", *REGIONS):
            log(f"{protocol}:{label} may be: {audit.describe_classes(by_name[f'{protocol}:{label}']['fine'], fine)}")
        rows = [m for m in mapping if m["dataset"] == "cspineseg" and m["split"] == "train" and m["protocol"] == protocol]
        for number, row in enumerate(rows[:cases], start=1):
            path = next((p for folder in references if (p := existing_nifti(folder / f"{row['case_id']}.nii.gz"))), None)
            if path is None:
                log(f"{protocol} exam {number}: reference not found")
                continue
            image = nib.load(str(path))
            values = np.asarray(image.dataobj)
            height = np.broadcast_to(world_axis(values.shape, image.affine, 2), values.shape)
            seen, broken = audit.region_heights(values, height, regions, TOP_MM, BOTTOM_MM, structures)
            bodies = audit.reference_levels(values, height, sets, protocol, "body")
            discs = audit.reference_levels(values, height, sets, protocol, "disc")
            if bodies or discs:  # TotalSpineSeg's levels (b-prepare's tss_levels): one unbroken run, head to foot
                named_total += 1
                if not (audit.levels_in_order(bodies, VERTEBRAE) and audit.levels_in_order(discs, DISCS)):
                    broken.append("levels out of order")
            broken_total += len(broken)
            parts = [f"{name} {count} voxels at {low:.0f} to {high:.0f} mm" for name, (count, low, high) in seen.items()]
            named = f"bodies {span(bodies)}, discs {span(discs)}" if bodies or discs else "level-agnostic"
            log(f"{protocol} exam {number}:", "; ".join(parts), f"| {named}",
                "| rules hold" if not broken else f"| RULES BROKEN: {broken}")
    log("every region keeps its rule" if broken_total == 0 else f"{broken_total} region rules broken, above",
        f"| {named_total} exams checked carry TotalSpineSeg's levels")


def stage_baseline_two_stage(masks: str = "nnunet-cspinesegmix", levels: str = "totalspineseg",
                             name: str = "two-stage") -> None:
    """Baseline 3 (plan, Section 5.3; spinebench.baselines.two_stage): M_mix's test masks with levels from
    TotalSpineSeg. Attach M_mix's nnunet-predict output and TotalSpineSeg's tool run. Writes predictions/<name>/,
    scored by the score stage with labelmaps.TWO_STAGE."""

    import nibabel as nib
    import numpy as np

    from .baselines import two_stage
    from .evaluate import on_grid

    mask_dir, level_dir = first(f"predictions/{masks}", depth=6), first(f"predictions/{levels}", depth=6)
    if mask_dir is None or level_dir is None:
        raise SystemExit(f"Attach the {masks} predictions (nnunet-predict) and the {levels} tool run.")
    out = WORKING / "predictions" / name
    out.mkdir(parents=True, exist_ok=True)
    done = missing = 0
    for path in sorted(mask_dir.glob("*.nii.gz")):
        level_path = level_dir / path.name
        if not level_path.is_file():
            missing += 1
            continue
        mask_image, level_image = nib.load(str(path)), nib.load(str(level_path))
        levels_here, _ = on_grid(np.rint(np.asarray(level_image.dataobj)).astype(np.int64), level_image.affine,
                                 mask_image.shape[:3], mask_image.affine)
        result = nib.Nifti1Image(two_stage(np.asarray(mask_image.dataobj), levels_here), mask_image.affine,
                                 mask_image.header)
        result.set_data_dtype(np.uint8)
        nib.save(result, str(out / path.name))
        done += 1
    log(f"baseline 3: {done} exams in {out}; {missing} without a {levels} output (score them with --tool two-stage)")


def stage_score_external(frozen: bool = False, trainer: str = "b", radius_mm: float | None = None) -> None:
    """B's tests beyond CSpineSeg (spinebench.external), from b-collect's out-of-fold predictions and
    nnunet-predict's neck-positions predictions: whole-spine's agreement, and level accuracy against spine-generic's
    and neck positions' manual disc points. whole-spine is scored always, since model choices may use it.
    spine-generic and neck positions are B's tests: they are scored only with frozen=True, once every choice about
    B is final (plan, Section 5.1). Attach those outputs, whole-spine, spine-generic and neck positions."""

    from . import external
    from .labelmaps import TOOLS

    radius = external.RADIUS_MM if radius_mm is None else radius_mm
    out = WORKING / "results_external" / f"spinebench-{trainer}"
    oof = first(f"predictions/spinebench-{trainer}-oof", depth=6)
    if oof is None:
        raise SystemExit(f"Attach the b-collect output (predictions/spinebench-{trainer}-oof).")
    if (oof / "whole-spine").is_dir():
        rows = external.whole_spine_agreement(oof / "whole-spine", unpack("ds005616.tar.xz", "ds005616"))
        write_csv(rows, out / "whole_spine_dice.csv")
        by_label: dict[str, list[float]] = {}
        for row in rows:
            by_label.setdefault(row["label"], []).append(row["dice"])
        means = {label: round(sum(v) / len(v), 3) for label, v in by_label.items()}
        log(f"whole-spine, out of fold: {len({r['subject'] for r in rows})} subjects; mean Dice per label: {means}")
    if not frozen:
        log("spine-generic and neck positions are B's tests: score them with {\"frozen\": True} once B is final")
        return
    labelmap = TOOLS["spinebench-b"]
    tests = []
    if (oof / "spine-generic").is_dir():
        root = unpack("data-multi-subject.tar.xz", "data-multi-subject")
        tests.append(("spine-generic", external.spine_generic_cases(oof / "spine-generic", root), ("vendor", "site")))
    predictions = first(f"predictions/spinebench-{trainer}/neck-positions", depth=6)
    neck = first("ds004507", depth=5)
    if predictions is not None and neck is not None:
        tests.append(("neck-positions", external.neck_positions_cases(predictions, neck), ("posture",)))
    for test, cases, by in tests:
        rows = external.score_points(cases, labelmap, radius)
        summary = external.summarize_points(rows, by)
        write_csv(rows, out / test / "points.csv")
        write_csv(summary, out / test / "summary.csv")
        for row in summary:
            if row["group"] in ("all", "vendor", "posture"):
                log(f"{test} {row['group']} {row['value']}: level accuracy {row['estimate']:.3f} "
                    f"[{row['low']:.3f}, {row['high']:.3f}], {row['points']} points, {row['clusters']} clusters")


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


def scored_labelmap(name: str) -> str:
    """The label map that scores a predictions folder: a tool's own, B's (B, its arms and folds, and baseline 4),
    baseline 3's, or CSpineSeg's for the nnU-Net references."""

    if name in SCORED_TOOLS:
        return name
    if name.startswith(("spinebench-b", "naive-pooling")):
        return "spinebench-b"
    if name.startswith("two-stage"):
        return "two-stage"
    return "cspineseg"


# Every per-exam number the score stage summarizes, with a patient-level bootstrap (runs_to_be_done/METRICS.md).
SCORED_METRICS = ("macro_dice", "body_dice", "disc_dice", "disc_surface_dice",
                  "body_precision", "body_recall", "disc_precision", "disc_recall",
                  "body_detection_precision", "body_detection_recall", "disc_detection_precision",
                  "disc_detection_recall", "level_accuracy", "off_by_one_rate", "level_presence_specificity")


def stage_score(allow_untuned: bool = False, role: str = "test") -> None:
    """Score every attached run on the test exams. role="development" scores the development exams, which with
    the test exams make the plan's secondary table (Section 5.2: tools only, Dice-type metrics only). With
    allow_untuned it checks the label maps before tuning, and those numbers are never reported."""

    from . import stats
    from .evaluate import evaluate_tool, pooled_level_metrics

    if allow_untuned and role == "test":
        raise SystemExit("allow_untuned is for development exams only: no test score is read before every tool's "
                         "rule is fixed on development exams (plan, Section 5.2).")
    rows = [r for r in manifest() if r["role"] == role]
    final_points = first("points_final", depth=6)
    if final_points is None:
        log("no final points attached: level accuracy is skipped")
    out = WORKING / ("results" if role == "test" else f"results_{role}")
    summary: list[dict] = []
    runs = [(tool, first(f"predictions/{tool}", depth=6)) for tool in SCORED_TOOLS]
    for pattern in ("predictions/nnunet-*", "predictions/spinebench-b*", "predictions/naive-pooling*",
                    "predictions/two-stage*"):
        runs += [(path.name, path) for path in find_all(pattern, depth=6) if not path.name.endswith("-oof")]
    for name, predictions in runs:
        if predictions is None:
            log(f"{name}: no predictions attached, skipped")
            continue
        tool = scored_labelmap(name)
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
        for metric in SCORED_METRICS:
            pairs = [(float(r[metric]), r["patient_id"]) for r in exams if r.get(metric) not in (None, "")]
            if pairs:
                values, patients = zip(*pairs)
                summary.append({"model": name, "metric": metric, **stats.bootstrap_ci(values, patients)})
        pooled = pooled_level_metrics(tables)  # macro-F1 over levels; level presence's AUC and ROC curve
        roc = pooled.pop("roc", None)
        if roc:
            write_csv(roc, out / name / "level_presence_roc.csv")
        summary += [{"model": name, "metric": metric, **result} for metric, result in pooled.items()]
        log(f"{name}: {len(exams)} exams scored, {len(tables['skipped'])} skipped", options or "")
    write_csv(summary, out / "summary.csv")
    for row in summary:
        log(f"{row['model']:32} {row['metric']:18} {row['estimate']:.3f} [{row['low']:.3f}, {row['high']:.3f}] n={row['n']}")


def stored_voxel_order(dataset_id: int, limit: int = 50) -> str | None:
    """The voxel order of an attached nnU-Net dataset's test images (nnUNet_raw/Dataset<id>_*/imagesTs), when the
    first limit of them share one: for a model whose data kept each file's voxel order, as the in-domain models'
    did, the order it trained in. None if no test images are attached or their orders differ; the log gives the
    counts."""

    import nibabel as nib

    folder = first(f"nnUNet_raw/Dataset{dataset_id:03d}_*/imagesTs", depth=6)
    images = sorted(folder.glob("*.nii*"))[:limit] if folder else []
    if not images:
        log(f"no test images of dataset {dataset_id} attached: the app will pass scans to the model as stored")
        return None
    counts = Counter("".join(nib.aff2axcodes(nib.load(str(path)).affine)) for path in images)
    log(f"voxel order of {len(images)} of dataset {dataset_id}'s test images: {dict(counts)}")
    return next(iter(counts)) if len(counts) == 1 else None


def stage_demo_model(dataset_id: int = B_DATASET_ID, trainer: str = "b", folds: tuple[int, ...] | None = None,
                     checkpoint: str = "checkpoint_final.pth", name: str | None = None, notes: str = "",
                     check: bool = True) -> None:
    """The demo app's model folder (spinebench.app, docs/demo_app.md), zipped as spinebench_demo_model.zip:
    plans.json, dataset.json, each fold's network weights and a model card. Nothing else leaves the training
    output: not the validation folders, which hold patients' predicted masks, nor the logs. Attach the training
    notebooks that hold the folds; they are merged, as for nnunet-predict. trainer is "b", one of B's arms, or
    "spinebench" for an in-domain model. The card records the voxel order the model trained in: RAS for B, whose
    writer stores every image so; for an in-domain model, its test images' order, if its nnunet-prepare output is
    attached (stored_voxel_order). check runs the packaged model once through the app's predictor, as the app
    loads it, on a synthetic volume: no patient's data. Runs on CPU."""

    from .app.package import package_model

    pip(NNUNET)
    trainer_name = B_TRAINERS.get(trainer) or (TRAINER if trainer == "spinebench" else None)
    if trainer_name is None:
        raise SystemExit(f"Unknown trainer {trainer!r}; choose spinebench, {', '.join(B_TRAINERS)}")
    results = merged_results()
    models = sorted(results.glob(f"Dataset{dataset_id:03d}_*/{trainer_name}__{PLANS}__{CONFIGURATION}")) if results else []
    if not models:
        raise SystemExit(f"Attach the training output that holds {trainer_name} on dataset {dataset_id} (nnUNet_results).")
    card = {"notes": notes, "source": f"{models[0].parent.name}/{models[0].name}", **({"name": name} if name else {})}
    if trainer not in B_TRAINERS and (order := stored_voxel_order(dataset_id)):
        card["voxel_order"] = order
    out = package_model(models[0], SCRATCH / "spinebench_demo_model", folds, checkpoint, card)
    card = json.loads((out / "model_card.json").read_text(encoding="utf-8"))
    log(f"packaged {card['name']}: {card['classes']} classes, epochs {card['epochs']}, voxel order {card['voxel_order']}")
    if check:
        import nibabel as nib
        import numpy as np

        from .app.predictors import NnUNetPredictor

        work = SCRATCH / "demo_model_check"
        work.mkdir(parents=True, exist_ok=True)
        volume = np.random.default_rng(0).normal(100, 20, (20, 256, 256)).astype(np.float32)
        nib.save(nib.Nifti1Image(volume, np.diag([3.5, 0.6, 0.6, 1.0])), str(work / "scan.nii.gz"))
        started = time.time()
        predictor = NnUNetPredictor(out, device="cpu")
        mask = np.asarray(nib.load(str(predictor.predict(work / "scan.nii.gz", work / "output"))).dataobj)
        if mask.shape != volume.shape or mask.max() > max(predictor.labels):
            raise SystemExit(f"The packaged model's check failed: a mask of shape {mask.shape} with values up to "
                             f"{mask.max()}, for a volume of shape {volume.shape} and {len(predictor.labels)} classes.")
        log(f"check passed: the app's predictor loaded the package (folds {list(predictor.folds)}) and segmented a "
            f"synthetic {' x '.join(map(str, volume.shape))} volume in {time.time() - started:.0f} s on CPU")
    archive = Path(shutil.make_archive(str(WORKING / "spinebench_demo_model"), "zip", root_dir=out.parent,
                                       base_dir=out.name))
    log(f"{archive.name}: {archive.stat().st_size / 2**20:.0f} MB with {', '.join(sorted(p.name for p in out.iterdir()))}"
        "; download it from the notebook's Output, unzip it and run python -m spinebench.app serve --model "
        "spinebench_demo_model (docs/demo_app.md)")


def stage_demo_scans(count: int = 2, fold: int = 0, dataset_id: int = 111, max_slices: int = 30) -> None:
    """Scans to try the demo app on (docs/demo_on_your_laptop.md): CSpineSeg development exams from B's fold `fold`
    validation set, which that fold's model never trained on, as CSpineSeg stores them, images only. The exams come
    from the in-domain data on B's folds (dataset 111: CSpineSeg's expert exams), each checked against the split
    manifest so that a test exam is never taken. Those with at most max_slices sagittal slices are taken, spread
    over the set, so each segments in minutes on a laptop. They land in demo_scans/ in the Output, which is private
    like every output, as demo_scan_<k>.nii.gz; which.json there names each exam, and the log gives counts only.
    Attach the code, hatemmadi/duke-cspineseg-private and the notebook spinebench-indomain-prepare-111. CPU."""

    import gzip

    import nibabel as nib

    from .nnunet import nifti_index

    splits_file = first(f"nnUNet_preprocessed/Dataset{dataset_id:03d}_*/splits_final.json", depth=6)
    mapping_file = first(f"nnUNet_raw/Dataset{dataset_id:03d}_*/case_id_mapping.json", depth=6)
    if splits_file is None or mapping_file is None:
        raise SystemExit(f"Attach the in-domain data on B's folds: hatemmadi/spinebench-indomain-prepare-{dataset_id}.")
    validation = sorted(json.loads(splits_file.read_text(encoding="utf-8"))[fold]["val"])
    series = {m["case_id"]: m["series_submitter_id"] for m in json.loads(mapping_file.read_text(encoding="utf-8"))}
    rows = {row["series_submitter_id"]: row for row in manifest()}
    index = nifti_index(cspineseg_root())
    candidates = []
    for case in validation:
        row = rows.get(series.get(case, ""))
        if row is None or row["role"] != "development":  # never a test exam, nor one the manifest does not know
            continue
        image = index.get(Path(row["image_file"]).name.split(".nii")[0])
        if image is None:
            continue
        header = nib.load(str(image)).header
        shape, spacing = header.get_data_shape()[:3], header.get_zooms()[:3]
        if len(shape) == 3 and min(shape) <= max_slices:
            candidates.append({"case_id": case, "series_submitter_id": row["series_submitter_id"], "image": image,
                               "shape": [int(n) for n in shape], "spacing_mm": [round(float(s), 3) for s in spacing]})
    if len(candidates) < count:
        raise SystemExit(f"Only {len(candidates)} of fold {fold}'s {len(validation)} validation exams qualify.")
    step = len(candidates) / count
    picked = [candidates[int(k * step)] for k in range(count)]
    out = WORKING / "demo_scans"
    out.mkdir(parents=True, exist_ok=True)
    which = []
    for k, scan in enumerate(picked, start=1):
        target = out / f"demo_scan_{k}.nii.gz"
        with open(scan["image"], "rb") as raw:
            if raw.read(2) == b"\x1f\x8b":  # already gzipped: copy as it is
                shutil.copyfile(scan["image"], target)
            else:
                raw.seek(0)
                with gzip.open(target, "wb", compresslevel=6) as packed:
                    shutil.copyfileobj(raw, packed, 16 * 2**20)
        which.append({"file": target.name, **{key: value for key, value in scan.items() if key != "image"}})
    (out / "which.json").write_text(json.dumps(which, indent=2) + "\n", encoding="utf-8")
    (out / "README.txt").write_text(
        f"CSpineSeg development exams from B's fold {fold} validation set, which fold {fold}'s model never trained on,\n"
        "as CSpineSeg stores them. For trying the demo app (docs/demo_on_your_laptop.md).\n"
        "Under the MIDRC Data Use Agreement: keep them on your own computer, never in the repository, a chat or an email.\n",
        encoding="utf-8")
    log(f"demo scans: {len(picked)} of the {len(candidates)} fold {fold} validation exams with at most {max_slices} "
        f"sagittal slices (of {len(validation)}), in demo_scans/ with which.json")


def _findings_of(path: str) -> dict:
    """The demo app's findings on one of B's predicted masks (a worker of stage_findings_check)."""

    import nibabel as nib
    import numpy as np

    from .app.findings import analyze
    from .app.report import Case
    from .labelmaps import B_CLASSES

    image = nib.as_closest_canonical(nib.load(path))
    mask = np.rint(np.asarray(image.dataobj)).astype(np.int16)
    labels = {value: name for value, name in enumerate(B_CLASSES) if value}
    zooms = tuple(float(z) for z in image.header.get_zooms()[:3])
    analysis = analyze(Case(np.zeros((1, 1, 1), np.float32), mask, zooms, labels, (0.0, 1.0)))
    arch = [value for value, name in labels.items() if name.startswith("posterior_")]
    return {"name": Path(path).name.split(".nii")[0], "alignment": analysis.alignment,
            "posterior_voxels": int(np.isin(mask, arch).sum()),
            "findings": [(f.kind, f.level, f.severity) for f in analysis.findings],
            "measurements": analysis.measurements}


def stage_findings_check(trainer: str = "b", dataset: str = "cspineseg", workers: int = 4) -> None:
    """The demo app's findings (spinebench/app/findings.py) on B's out-of-fold predictions, each made by a fold model
    that never saw the exam: how often each check fires, and the spread of each measurement, to see that the limits
    are sensible on real segmentations. Attach the code and the b-collect output. CPU. The log gives counts and
    quartiles only; findings_check/exams.csv, which names exams, stays in the output."""

    from concurrent.futures import ProcessPoolExecutor

    import numpy as np

    from .app.findings import CHECK, ORDER, POSSIBLE

    oof = first(f"predictions/spinebench-{trainer}-oof", depth=6)
    if oof is None or not (oof / dataset).is_dir():
        raise SystemExit(f"Attach the b-collect output (predictions/spinebench-{trainer}-oof/{dataset}).")
    files = sorted(str(p) for p in (oof / dataset).glob("*.nii*"))
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(_findings_of, files, chunksize=8))
    exams = len(results)
    severities = [{s for _, _, s in r["findings"]} for r in results]
    log(f"findings on {exams} {dataset} exams: no issue flagged on {sum(1 for s in severities if not s)}; a possible "
        f"finding on {sum(1 for s in severities if POSSIBLE in s)}; a problem with the result on "
        f"{sum(1 for s in severities if CHECK in s)}")
    by_kind = Counter(kind for r in results for kind in {k for k, _, _ in r["findings"]})
    log("exams flagged by each check: " + "; ".join(f"{kind} {n} ({100 * n / max(exams, 1):.0f} %)"
                                                     for kind, n in by_kind.most_common()))
    by_level = Counter((kind, level) for r in results for kind, level, _ in r["findings"])
    for kind, _ in by_kind.most_common():
        levels = sorted(((level, n) for (k, level), n in by_level.items() if k == kind),
                        key=lambda item: ORDER.get(item[0].split("-")[0], len(ORDER)))
        log(f"{kind}, by level: " + ", ".join(f"{level} {n}" for level, n in levels))

    def spread(values: list[float]) -> str:
        if not values:
            return "none"
        low, mid, high = np.quantile(values, (0.25, 0.5, 0.75))
        return f"{mid:.2f} [{low:.2f}-{high:.2f}], n={len(values)}"

    def tails(values: list[float], cuts: tuple[float, ...], below: bool) -> str:
        """Percentiles, and the share past each cut: under it when below, else at or over it."""

        if not values:
            return "none"
        marks = (5, 10, 25, 50) if below else (50, 75, 90, 95)
        share = [f"{'<' if below else '>='}{cut:g}: {100 * np.mean([(v < cut) if below else (v >= cut) for v in values]):.0f} %"
                 for cut in cuts]
        return (", ".join(f"p{m} {np.percentile(values, m):.2f}" for m in marks) + "; " + ", ".join(share)
                + f"; n={len(values)}")

    rows = [m for r in results for m in r["measurements"] if m["level"] in ("C3", "C4", "C5", "C6", "C7")]
    pick = lambda key: [m[key] for m in rows if m.get(key) is not None]  # noqa: E731
    discs = [m for r in results for m in r["measurements"] if m.get("disc_ratio") is not None]
    arch = [r["posterior_voxels"] for r in results]
    log(f"posterior elements: segmented on {sum(1 for n in arch if n)} of {exams} exams; voxels per exam, median "
        f"{float(np.median(arch)) if arch else 0:.0f}")
    log(f"C3 to C7: {len(rows)} bodies named, {sum(1 for m in rows if m['cut_by_the_image_edge'])} cut by the image's "
        f"edge, {len(pick('body_anterior_mm'))} measured, {len(pick('canal_mm'))} with a canal measured")
    log("body heights, median [quartiles], mm: anterior " + spread(pick("body_anterior_mm")) + "; middle "
        + spread(pick("body_middle_mm")) + "; posterior " + spread(pick("body_posterior_mm")) + "; depth "
        + spread(pick("body_depth_mm")))
    log("disc height against the other cervical discs: " + tails([m["disc_ratio"] for m in discs], (0.5, 0.6, 0.7),
                                                                 below=True)
        + "; disc height mm " + spread([m["disc_height_mm"] for m in discs]))
    log("disc behind the bodies, mm: " + tails([m["disc_bulge_mm"] for m in discs if m.get("disc_bulge_mm") is not None],
                                               (2.0, 3.0, 4.0, 5.0), below=False))
    log("Torg-Pavlov ratio: " + tails(pick("torg_pavlov"), (0.7, 0.8), below=True) + "; canal mm "
        + spread(pick("canal_mm")))
    log("cervical curve, degrees: " + tails([r["alignment"]["degrees"] for r in results if r["alignment"]],
                                            (-15.0, -10.0, -5.0), below=True))
    write_csv([{"name": r["name"], "findings": "; ".join(f"{k} {lvl} ({s})" for k, lvl, s in r["findings"]),
                "curve_degrees": r["alignment"]["degrees"] if r["alignment"] else ""} for r in results],
              WORKING / "findings_check" / "exams.csv")


def stage_disc_grading(folds: int = 5, series: str = "t2") -> None:
    """Automatic disc degeneration grading (Hadi, 15 December 2026; spinebench.disc_grading): on SPIDER's sagittal
    T2 scans, each graded disc's signal relative to the spinal canal, its height and its volume, from the image and
    the expert mask; a logistic regression predicts the Pfirrmann grade, cross-validated by patient. Writes
    results_disc_grading/disc_features.csv (one row per disc: it stays on Kaggle) and summary.json (aggregates).
    Attach SPIDER (hatemmadi/spider-lumbar-spine-mri). CPU; scikit-learn as Kaggle has it."""

    from . import disc_grading as dg

    root = spider_root()
    gradings = first("radiological_gradings.csv", depth=5)
    if gradings is None:
        raise SystemExit("SPIDER's radiological_gradings.csv is not under /kaggle/input.")
    out = WORKING / "results_disc_grading"
    started = time.time()
    rows, problems = dg.spider_rows(root, gradings, (series,))
    write_csv(rows, out / "disc_features.csv")
    log(f"measured {len(rows)} graded discs from {len({r['scan'] for r in rows})} {series} scans "
        f"in {time.time() - started:.0f} s; {len(problems)} problems")
    for problem in problems:
        log(f"  {problem}")
    summary = dg.evaluate(rows, folds=folds)
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    model, base = summary["model"], summary["majority_baseline"]
    log(f"{summary['discs']} discs from {summary['patients']} patients; grades {summary['grades']}; "
        f"left out (a measurement missing): {summary['left_out']}; shifted patients {summary['shifted_patients']}")
    log(f"classifier, out of fold: accuracy {model['accuracy']} {model['accuracy_95ci']}; weighted kappa linear "
        f"{model['kappa_linear']} {model['kappa_linear_95ci']}, quadratic {model['kappa_quadratic']} "
        f"{model['kappa_quadratic_95ci']}")
    log(f"majority grade, out of fold: accuracy {base['accuracy']}; quadratic kappa {base['kappa_quadratic']}")
    log(f"confusion matrix (rows true 1-5, columns predicted 1-5): {summary['confusion_matrix']['counts']}")
    log(f"per fold: {summary['per_fold']}")
    log(f"median by grade: {summary['median_by_grade']}")
    log(f"Spearman with grade: {summary['spearman_with_grade']}; canal reference: {summary['canal_reference']}")


STAGES = {
    "splits": stage_splits, "geometry": stage_geometry, "annotation": stage_annotation, "tool": stage_tool, "tune": stage_tune,
    "nnunet-prepare": stage_nnunet_prepare, "b-prepare": stage_b_prepare, "export-2d": stage_export_2d,
    "nnunet-train": stage_nnunet_train,
    "nnunet-predict": stage_nnunet_predict, "b-collect": stage_b_collect, "b-audit": stage_b_audit,
    "b-summary": stage_b_summary,
    "b-label-check": stage_b_label_check,
    "baseline-two-stage": stage_baseline_two_stage, "score-external": stage_score_external,
    "points-review": stage_points_review,
    "points-finalize": stage_points_finalize, "score": stage_score, "demo-model": stage_demo_model,
    "demo-scans": stage_demo_scans, "findings-check": stage_findings_check, "disc-grading": stage_disc_grading,
}


def run(stage: str, **options: object) -> None:
    if stage not in STAGES:
        raise SystemExit(f"Unknown stage {stage!r}; choose from {', '.join(STAGES)}")
    log(f"stage {stage}", options or "")
    STAGES[stage](**options)
    log("done")
