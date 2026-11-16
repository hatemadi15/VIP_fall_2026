"""nnU-Net v2 raw datasets for the in-domain references (Sections 5.2 and 5.3 of the plan).

Subsets, all scored on the 76 test exams in imagesTs/labelsTs:
- gold: False Confidence's gold train and val exams, reproducing M_gold;
- mix: its mixed train and val exams (expert plus silver), reproducing M_mix, the model behind the public
  0.897 baseline;
- development: every expert exam of a non-test patient (the split manifest's development role);
- development+silver: those plus the silver exams of non-test patients.

Case IDs are CSPINE_0001, CSPINE_0002, ... in series-ID order; case_id_mapping.json links them back to the
series and patient IDs. splits_final.json holds five folds that never split a patient: copy it into the
dataset's nnUNet_preprocessed folder after planning and before training. The folds are drawn from a hash of
the patient ID, not False Confidence's stratified folds, so fold-level numbers will differ from theirs.

The output holds CSpineSeg images, so it stays where the data may live (for example /kaggle/temp) and is
never committed.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import shutil
from pathlib import Path

SUBSETS = {"gold": "CSpineSegGold", "mix": "CSpineSegMix", "development": "CSpineSegDev",
           "development+silver": "CSpineSegDevSilver"}
LABELS = {"background": 0, "vertebral_body": 1, "intervertebral_disc": 2}
FOLDS = 5


def nifti_index(root: Path) -> dict[str, Path]:
    """NIfTI stem -> path under root. Kaggle unpacks some .nii.gz files into a folder named after the
    original file, holding a file with another name; such a file is indexed under the folder's name."""

    index: dict[str, Path] = {}
    # In the CSpineSeg copy, only the image and mask bundles hold NIfTI files; skip the DICOM bundle's tree.
    roots = [root / name for name in ("DukeCSpineSeg_annotation", "DukeCSpineSeg_segmentation") if (root / name).is_dir()]
    for path in sorted({p for base in roots or [root] for p in (*base.rglob("*.nii"), *base.rglob("*.nii.gz"))}):
        if not path.is_file():
            continue
        name = path.parent.name if path.parent.name.endswith((".nii", ".nii.gz")) else path.name
        stem = name[:-7] if name.endswith(".nii.gz") else name[:-4]
        index.setdefault(stem, path)
    return index


def select(manifest: list[dict[str, str]], subset: str) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """(training exams, test exams) for a subset."""

    if subset not in SUBSETS:
        raise SystemExit(f"Unknown subset {subset!r}; choose from {', '.join(SUBSETS)}")
    test = [r for r in manifest if r["role"] == "test"]
    if subset == "gold":
        train = [r for r in manifest if r["fc_gold_split"] in ("train", "val")]
    elif subset == "mix":
        train = [r for r in manifest if r["fc_mix_split"] in ("train", "val")]
    elif subset == "development":
        train = [r for r in manifest if r["role"] == "development"]
    else:
        train = [r for r in manifest if r["role"] in ("development", "silver")]
    leaked = [r["series_submitter_id"] for r in train if r["role"] in ("test", "test_patient", "excluded")]
    if leaked:
        raise SystemExit(f"{len(leaked)} training exams are test, test-patient or excluded exams: {leaked[:3]}")
    return sorted(train, key=lambda r: r["series_submitter_id"]), sorted(test, key=lambda r: r["series_submitter_id"])


def patient_folds(rows: list[dict[str, str]], folds: int = FOLDS) -> list[dict[str, list[str]]]:
    """nnU-Net folds over case IDs (rows need a case_id), keeping each patient's exams in one fold."""

    patients = sorted({r["patient_id"] for r in rows}, key=lambda p: hashlib.sha256(f"fold:{p}".encode()).hexdigest())
    fold_of = {patient: i % folds for i, patient in enumerate(patients)}
    result = []
    for fold in range(folds):
        val = sorted(r["case_id"] for r in rows if fold_of[r["patient_id"]] == fold)
        train = sorted(r["case_id"] for r in rows if fold_of[r["patient_id"]] != fold)
        result.append({"train": train, "val": val})
    return result


def copy_as_nii_gz(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.name.endswith(".gz"):
        shutil.copyfile(source, destination)
        return
    with source.open("rb") as raw, gzip.open(destination, "wb", compresslevel=1) as packed:
        shutil.copyfileobj(raw, packed, length=1 << 20)


# CSpineSeg's mask headers differ from their images' by rounding. All 1,255 masks (491 expert, 764 silver) have
# their image's shape, and the two headers put no voxel more than 0.0046 mm apart, about a hundredth of a voxel
# (the geometry stage, 2026-10-30). Grids that close are taken as one; masks are written with their image's header.
ON_GRID = 0.25  # of the smallest voxel; see same_grid


def smallest_voxel_mm(affine) -> float:
    import numpy as np

    return float(np.sqrt((np.asarray(affine, dtype=float)[:3, :3] ** 2).sum(axis=0)).min())


def corner_shift_mm(affine_a, affine_b, shape) -> float:
    """The farthest apart (mm) two affines put the same voxel of a grid of the given shape. The difference is
    linear in the voxel index, so the farthest voxel is a corner."""

    import numpy as np

    corners = np.array([[i, j, k, 1.0] for i in (0, shape[0] - 1) for j in (0, shape[1] - 1) for k in (0, shape[2] - 1)])
    shift = (np.asarray(affine_a, dtype=float) - np.asarray(affine_b, dtype=float)) @ corners.T
    return float(np.sqrt((shift[:3] ** 2).sum(axis=0)).max())


def same_grid(affine_a, affine_b, shape) -> bool:
    """Whether two affines describe one voxel grid up to rounding: no voxel moves by ON_GRID of the smallest
    voxel or more, so nearest-neighbour resampling from one to the other would move no label."""

    return corner_shift_mm(affine_a, affine_b, shape) < ON_GRID * smallest_voxel_mm(affine_a)


def geometry_difference(image: Path, label: Path) -> dict:
    """How an image's and its mask's headers differ: whether the shapes match, the largest difference in the
    direction-and-spacing block (mm per voxel) and in the origin (mm), the farthest apart the two put a voxel
    (mm) and the smallest voxel (mm)."""

    import nibabel as nib
    import numpy as np

    a, b = nib.load(str(image)), nib.load(str(label))
    shape = a.shape[:3]
    delta = np.abs(np.asarray(a.affine, dtype=float) - np.asarray(b.affine, dtype=float))
    return {"same_shape": shape == b.shape[:3], "shapes": f"{shape} vs {b.shape[:3]}",
            "block_mm": float(delta[:3, :3].max()), "origin_mm": float(delta[:3, 3].max()),
            "shift_mm": corner_shift_mm(a.affine, b.affine, shape), "voxel_mm": smallest_voxel_mm(a.affine)}


def check_geometry(image: Path, label: Path) -> str | None:
    """Why a mask is not on its image's voxel grid, read from the headers only, or None if it is, up to rounding
    (same_grid)."""

    diff = geometry_difference(image, label)
    if not diff["same_shape"]:
        return f"shape {diff['shapes']}"
    if diff["shift_mm"] >= ON_GRID * diff["voxel_mm"]:
        return (f"the headers put the mask up to {diff['shift_mm']:.3g} mm from the image, which is not rounding "
                f"(smallest voxel {diff['voxel_mm']:.3g} mm)")
    return None


def write_on_image_grid(label: Path, image: Path, destination: Path) -> None:
    """Write a mask with its image's header, so that nnU-Net, which compares the two, and every reader (qform or
    sform) see one grid. Only for masks on that grid up to rounding (check_geometry)."""

    import nibabel as nib
    import numpy as np

    mask, grid = nib.load(str(label)), nib.load(str(image))
    dtype = mask.get_data_dtype() if np.issubdtype(mask.get_data_dtype(), np.integer) else np.uint8
    out = nib.Nifti1Image(np.rint(np.asarray(mask.dataobj)).astype(dtype), None, header=grid.header)
    out.set_data_dtype(dtype)
    destination.parent.mkdir(parents=True, exist_ok=True)
    nib.save(out, str(destination))


def write_dataset(manifest: list[dict[str, str]], data_root: Path, out_root: Path, subset: str,
                  dataset_id: int, name: str | None = None, check: bool = True,
                  folds: dict[str, int] | None = None) -> dict[str, object]:
    """Write DatasetNNN_<name> under out_root (nnU-Net's nnUNet_raw) and return a summary. folds, series ->
    fold, replaces the patient-level folds with given ones, such as B's (an in-domain model on B's split): then
    only the training exams it holds are written, so the dataset has exactly those exams."""

    train, test = select(manifest, subset)
    left_out = 0
    if folds is not None:
        kept = [r for r in train if r["series_submitter_id"] in folds]
        left_out, train = len(train) - len(kept), kept
    index = nifti_index(data_root)
    name = name or SUBSETS[subset]
    folder = out_root / f"Dataset{dataset_id:03d}_{name}"
    mapping: list[dict[str, str]] = []
    problems: list[str] = []
    for split, rows in (("Tr", train), ("Ts", test)):
        for row in rows:
            case = f"CSPINE_{len(mapping) + 1:04d}"
            mask_stem = Path(row["mask_file"]).name.split(".nii")[0]
            image_stem = Path(row["image_file"]).name.split(".nii")[0] or mask_stem.removesuffix("_SEG")
            image, label = index.get(image_stem), index.get(mask_stem)
            if image is None or label is None:
                problems.append(f"{row['series_submitter_id']}: {'image' if image is None else 'mask'} not found")
                continue
            if check and (problem := check_geometry(image, label)):
                problems.append(f"{row['series_submitter_id']}: {problem}")
                continue
            copy_as_nii_gz(image, folder / f"images{split}" / f"{case}_0000.nii.gz")
            if check:
                write_on_image_grid(label, image, folder / f"labels{split}" / f"{case}.nii.gz")
            else:
                copy_as_nii_gz(label, folder / f"labels{split}" / f"{case}.nii.gz")
            mapping.append({"case_id": case, "split": "train" if split == "Tr" else "test",
                            "series_submitter_id": row["series_submitter_id"], "patient_id": row["patient_id"],
                            "provenance": row["provenance"], "image_file": row["image_file"]})
    if problems:
        raise SystemExit(f"{len(problems)} exams could not be written:\n  " + "\n  ".join(problems[:20]))
    training = [m for m in mapping if m["split"] == "train"]
    (folder / "dataset.json").write_text(json.dumps({
        "channel_names": {"0": "T2"}, "labels": LABELS, "numTraining": len(training), "file_ending": ".nii.gz",
        "name": name, "description": f"CSpineSeg, subset {subset}, test = the 76 gold test exams",
        "licence": "MIDRC Data Use Agreement: do not redistribute",
    }, indent=2) + "\n", encoding="utf-8")
    (folder / "case_id_mapping.json").write_text(json.dumps(mapping, indent=2) + "\n", encoding="utf-8")
    if folds is None:
        splits = patient_folds(training)
    else:
        of = {m["case_id"]: folds[m["series_submitter_id"]] for m in training}
        splits = [{"train": [c for c, f in of.items() if f != k], "val": [c for c, f in of.items() if f == k]}
                  for k in range(max(of.values()) + 1)]
    (folder / "splits_final.json").write_text(json.dumps(splits, indent=2) + "\n", encoding="utf-8")
    summary = {"dataset": folder.name, "training": len(training), "test": len(mapping) - len(training),
               "expert_training": sum(m["provenance"] == "expert" for m in training)}
    if folds is not None:
        summary["folds"] = "given"
        summary["training exams without a given fold, left out"] = left_out
    return summary
