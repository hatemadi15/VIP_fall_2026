"""The shared 2D dataset (runs_to_be_done/MODELS.md): B's training cases as sagittal slices, for every 2D model.

Every case is read in RAS voxel order (multidataset.to_ras), so in every dataset axis 0 runs left to right, axis 1
posterior to anterior and axis 2 inferior to superior. Each sagittal slice, one index along axis 0, is resampled
in-plane to about spacing_mm: the image linearly, the labels to the nearest voxel. The slice axis is never
resampled. Images are kept as 8 bits after a per-case window, from the 0.5th to the 99.5th percentile; labels are
B's label IDs (label_sets.json), whose sets let a 2D model train with B's own loss (spinebench.marginal).

from_slices undoes to_slices for predictions: each voxel of the case's grid takes the slice pixel its centre falls
in. So a 2D model predicts slices, write_volume puts them back on the exam's grid, and the score stage reads the
NIfTI like any other model's. slices_of cuts any image, a test exam for instance, exactly as the export cut the
training cases.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

SPACING_MM = 1.0
WINDOW_PERCENTILES = (0.5, 99.5)


def in_plane_size(voxels: int, voxel_mm: float, spacing_mm: float = SPACING_MM) -> int:
    """The number of pixels of about spacing_mm that span the same extent as the given voxels."""

    return max(1, int(round(voxels * voxel_mm / spacing_mm)))


def window(image: np.ndarray) -> tuple[float, float]:
    """The intensity window: the 0.5th and 99.5th percentiles of the voxels above zero (of all voxels when fewer
    than 100 are above zero), so a black border outside the field of view does not set the window."""

    image = np.asarray(image, dtype=np.float32)
    inside = image[image > 0]
    values = inside if inside.size >= 100 else image.ravel()
    low, high = (float(v) for v in np.percentile(values, WINDOW_PERCENTILES))
    return low, high if high > low else low + 1.0


def to_uint8(image: np.ndarray, low: float, high: float) -> np.ndarray:
    return np.rint(np.clip((np.asarray(image, dtype=np.float32) - low) / (high - low), 0.0, 1.0) * 255).astype(np.uint8)


def nearest_index(cells_out: int, cells_in: int) -> np.ndarray:
    """For each of cells_out cells spanning the same extent as cells_in cells, the input cell holding its centre."""

    return np.clip(np.floor((np.arange(cells_out) + 0.5) * cells_in / cells_out).astype(np.int64), 0, cells_in - 1)


def to_slices(image: np.ndarray, affine: np.ndarray, labels: np.ndarray | None = None,
              spacing_mm: float = SPACING_MM) -> dict:
    """{"image": (slices, height, width) uint8, "labels": the same shape in uint8, or None, "geometry": what
    from_slices and write_volume need}. image and labels are RAS arrays on one grid, as multidataset.to_ras
    returns them, and affine is their RAS affine."""

    from scipy import ndimage

    from .metrics import spacing_from_affine

    image = np.asarray(image)
    if image.ndim != 3:
        raise ValueError(f"expected a 3D image, got shape {image.shape}")
    voxel = spacing_from_affine(affine)
    slices, rows, columns = image.shape
    height, width = in_plane_size(rows, voxel[1], spacing_mm), in_plane_size(columns, voxel[2], spacing_mm)
    low, high = window(image)
    resampled = ndimage.zoom(image.astype(np.float32), (1.0, height / rows, width / columns), order=1,
                             grid_mode=True, mode="nearest")
    if resampled.shape != (slices, height, width):  # zoom rounds the output size; it should land on ours exactly
        raise ValueError(f"resampling gave {resampled.shape}, expected {(slices, height, width)}")
    result = {
        "image": to_uint8(resampled, low, high),
        "labels": None,
        "geometry": {"shape": [slices, rows, columns], "affine": np.asarray(affine, dtype=float).tolist(),
                     "height": height, "width": width,
                     "pixel_mm": [rows * voxel[1] / height, columns * voxel[2] / width],
                     "slice_mm": voxel[0], "window": [low, high]},
    }
    if labels is not None:
        labels = np.asarray(labels)
        if labels.shape != image.shape:
            raise ValueError(f"labels {labels.shape} and image {image.shape} differ")
        if labels.min() < 0 or labels.max() > 255:
            raise ValueError("labels must lie in 0..255 to be stored as 8 bits")
        result["labels"] = labels[:, nearest_index(height, rows)[:, None], nearest_index(width, columns)[None, :]
                                  ].astype(np.uint8)
    return result


def from_slices(slices: np.ndarray, geometry: dict) -> np.ndarray:
    """Slice predictions, (slices, height, width), back on the case's RAS grid: each voxel takes the pixel its
    centre falls in."""

    count, rows, columns = geometry["shape"]
    slices = np.asarray(slices)
    if slices.shape != (count, geometry["height"], geometry["width"]):
        raise ValueError(f"predictions have shape {slices.shape}; this case's slices are "
                         f"{(count, geometry['height'], geometry['width'])}")
    return slices[:, nearest_index(rows, geometry["height"])[:, None], nearest_index(columns, geometry["width"])[None, :]]


def slices_of(path: Path | str, spacing_mm: float = SPACING_MM) -> dict:
    """An image file (NIfTI, or MetaImage for SPIDER) cut into slices the way the export cut the training cases:
    for predicting test exams. Returns to_slices's dictionary, without labels."""

    from .multidataset import load_image, to_ras

    data, _, affine = to_ras(load_image(Path(path)))
    if not np.issubdtype(data.dtype, np.integer):
        data = data.astype(np.float32)
    return to_slices(data, affine, None, spacing_mm)


def write_volume(slices: np.ndarray, geometry: dict, path: Path | str) -> Path:
    """Write slice predictions as a NIfTI on the case's grid, in RAS voxel order with its RAS affine. The score
    stage reads it like any model's prediction; it maps RAS order back to the exam's stored order exactly."""

    from .multidataset import save_nifti

    volume = from_slices(slices, geometry)
    if volume.min() < 0 or volume.max() > 255:
        raise ValueError("predicted classes must lie in 0..255")
    save_nifti(volume.astype(np.uint8), np.asarray(geometry["affine"], dtype=float), Path(path))
    return Path(path)


def read_case(path: Path | str) -> tuple[np.ndarray, np.ndarray]:
    """One case of the 2D dataset: (image, labels), each (slices, height, width) uint8."""

    with np.load(Path(path)) as data:
        return data["image"], data["labels"]


# ---------------------------------------------------------------------------------------------------------
# Writing the dataset
# ---------------------------------------------------------------------------------------------------------

README = """# spinebench 2D dataset

B's training cases as sagittal slices, for every 2D model (runs_to_be_done/MODELS.md in the team repository).
Private: CSpineSeg is under the MIDRC Data Use Agreement, so never share this dataset outside the team.

- `cases/<case_id>.npz`: `image` and `labels`, each (slices, height, width), uint8. Slices run left to right,
  rows posterior to anterior, columns inferior to superior; pixels are about {spacing} mm (index.csv has each
  case's exact size). Images are windowed per case from the 0.5th to the 99.5th percentile. Labels are B's
  label IDs. When you pad a crop, pad the image with 0 and the labels with 0, the ID for outside the image.
- `index.csv`: one row per case: its dataset and protocol, its fold (B's), its size, voxel size and window.
- `label_sets.json`: which of B's fine classes each label ID may stand for, per protocol. A model outputs the
  fine classes; `spinebench.marginal.MarginalLoss(label_sets)` from `hatemmadi/spinebench-code` is B's loss and
  works on 2D batches.
- `splits_final.json`: B's five folds, the training and validation case IDs of each.
- `geometry.json`: for each case, what `spinebench.slices2d.from_slices` needs to put slice predictions back on
  the case's grid.

Read a case: `image, labels = spinebench.slices2d.read_case("cases/B_0001.npz")`.
Predict an exam: `cut = slices_of(image_path)`, predict each slice of `cut["image"]`, then
`write_volume(predicted, cut["geometry"], "predictions/spinebench-b-2d-<model>/<exam>.nii.gz")`.
The score stage then scores it like any other model (runs_to_be_done/METRICS.md).
"""

INDEX_FIELDS = ("case_id", "dataset", "protocol", "fold", "slices", "height", "width", "pixel_mm_ap", "pixel_mm_si",
                "slice_mm", "window_low", "window_high")


def _export_job(job: tuple) -> tuple[dict | None, dict | None, str | None]:
    """One case: (index row, geometry, None), or (None, None, why it could not be written)."""

    entry, case, table, cases_dir, spacing_mm, regions = job
    try:
        from .multidataset import cspineseg_regions, load_image, to_label_ids, to_ras
        from .nnunet import same_grid

        image, label = load_image(case.image), load_image(case.label)
        if image.shape[:3] != label.shape[:3]:
            return None, None, f"shape {image.shape[:3]} vs {label.shape[:3]}"
        if not same_grid(image.affine, label.affine, image.shape[:3]):
            return None, None, "the label's header puts it off the image's grid"
        data, labels, affine = to_ras(image, label)
        if not np.issubdtype(data.dtype, np.integer):
            data = data.astype(np.float32)
        values = to_label_ids(labels, table)
        if regions is not None:  # CSpineSeg's background by region, exactly as B's own data
            values = cspineseg_regions(values, affine, regions)
        cut = to_slices(data, affine, values, spacing_mm)
        np.savez_compressed(cases_dir / f"{entry['case_id']}.npz", image=cut["image"], labels=cut["labels"])
        geometry = cut["geometry"]
        row = {"case_id": entry["case_id"], "dataset": entry["dataset"], "protocol": entry["protocol"],
               "fold": entry["fold"], "slices": geometry["shape"][0], "height": geometry["height"],
               "width": geometry["width"], "pixel_mm_ap": round(geometry["pixel_mm"][0], 4),
               "pixel_mm_si": round(geometry["pixel_mm"][1], 4), "slice_mm": round(geometry["slice_mm"], 4),
               "window_low": round(geometry["window"][0], 3), "window_high": round(geometry["window"][1], 3)}
        return row, geometry, None
    except Exception as error:  # one unreadable file should not stop the other 1,700
        return None, None, f"{type(error).__name__}: {error}"


def export_cases(entries: list[dict], cases: list, out: Path, label_sets_path: Path, splits_path: Path,
                 spacing_mm: float = SPACING_MM, workers: int = 1) -> dict:
    """Write the 2D dataset into out for B's training entries: case_id_mapping.json's rows whose split is "train".
    cases are the attached datasets' cases (multidataset.Case); each entry finds its case by dataset and source
    ID, so the case IDs, protocols and folds are B's own. Returns a summary; its "problems" name B's case IDs only."""

    import csv
    import json
    import shutil
    from concurrent.futures import ProcessPoolExecutor

    from . import multidataset as md

    sets = json.loads(Path(label_sets_path).read_text(encoding="utf-8"))
    ids = md.label_ids()
    if [i.name for i in ids] != [entry["name"] for entry in sorted(sets["ids"], key=lambda e: e["id"])]:
        raise SystemExit("label_sets.json does not match this code's label IDs: use the code version B1 ran with.")
    tables = {name: md.value_table(protocol, ids) for name, protocol in md.PROTOCOLS.items()}
    regions = md.region_ids(ids)
    by_key = {(c.dataset, c.source_id): c for c in cases}
    out = Path(out)
    cases_dir = out / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    problems, jobs = [], []
    for entry in entries:
        case = by_key.get((entry["dataset"], entry["source_id"]))
        if case is None or case.label is None:
            problems.append(f"{entry['case_id']}: not in the attached datasets")
        elif entry["protocol"] not in tables:
            problems.append(f"{entry['case_id']}: unknown protocol {entry['protocol']!r}")
        else:
            jobs.append((entry, case, tables[entry["protocol"]], cases_dir, spacing_mm, regions.get(entry["protocol"])))
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            outcomes = list(pool.map(_export_job, jobs, chunksize=4))
    else:
        outcomes = [_export_job(job) for job in jobs]
    rows, geometry = [], {}
    for job, (row, shape, problem) in zip(jobs, outcomes):
        if problem:
            problems.append(f"{job[0]['case_id']}: {problem}")
        else:
            rows.append(row)
            geometry[row["case_id"]] = shape
    rows.sort(key=lambda r: r["case_id"])
    with open(out / "index.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=INDEX_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (out / "geometry.json").write_text(json.dumps(dict(sorted(geometry.items()))) + "\n", encoding="utf-8")
    shutil.copy2(label_sets_path, out / "label_sets.json")
    shutil.copy2(splits_path, out / "splits_final.json")
    (out / "README.md").write_text(README.format(spacing=f"{spacing_mm:g}"), encoding="utf-8")
    slices: dict[str, int] = {}
    count: dict[str, int] = {}
    for row in rows:
        slices[row["dataset"]] = slices.get(row["dataset"], 0) + int(row["slices"])
        count[row["dataset"]] = count.get(row["dataset"], 0) + 1
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    return {"cases": len(rows), "per_dataset": dict(sorted(count.items())), "slices": dict(sorted(slices.items())),
            "size_mb": round(size / 1e6, 1), "not_written": len(problems), "problems": problems}
