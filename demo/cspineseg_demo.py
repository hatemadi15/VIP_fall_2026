#!/usr/bin/env python3
"""Minimal, reproducible CSpineSeg inspection demo.

Two modes are intentionally supported:

1. ``--published-example`` uses only the Python standard library. It downloads
   the official published example image and summarizes a public download
   manifest without downloading medical volumes.
2. ``--data-root`` inspects one real downloaded NIfTI image/mask pair, links it
   to any TSV metadata under the root, and optionally reads DICOM ZIP headers.

Raw medical data is never uploaded or committed by this script.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Iterable


OFFICIAL_EXAMPLE_URL = (
    "https://raw.githubusercontent.com/JikaiZ/CSpineSeg/"
    "daf7ddd51b7d0cfa5a44732df5e42dbc36ff83fc/assets/example.png"
)
PUBLIC_MANIFEST_URL = (
    "https://raw.githubusercontent.com/MhmdEsml/"
    "The-Duke-University-Cervical-Spine-MRI-Segmentation/"
    "main/MIDRC_data_files_manifest.json"
)
LABELS = {0: "background", 1: "vertebral_body", 2: "intervertebral_disc"}
MIDRC_GUPPY_URL = "https://data.midrc.org/guppy/graphql"
MIDRC_PROJECT = "Open-Duke-CSpineSeg"
# Ships at the root of the team's Kaggle copy; one row per mask, from MIDRC's annotation_method field.
PROVENANCE_TABLE = "CSpineSeg_mask_provenance.csv"


def strip_nii_suffix(path_or_name: str | Path) -> str:
    """Return a NIfTI basename without .nii or .nii.gz."""

    name = Path(path_or_name).name
    if name.endswith(".nii.gz"):
        return name[:-7]
    if name.endswith(".nii"):
        return name[:-4]
    return Path(name).stem


def normalized_pair_key(path_or_name: str | Path) -> tuple[str, bool]:
    """Return (pair key, is_mask) using the CSpineSeg _SEG convention."""

    stem = strip_nii_suffix(path_or_name)
    is_mask = stem.endswith("_SEG")
    return (stem[:-4] if is_mask else stem, is_mask)


def find_pairs(paths: Iterable[Path]) -> list[tuple[str, Path, Path]]:
    """Find exact image/mask basename pairs, independent of directory order."""

    images: dict[str, Path] = {}
    masks: dict[str, Path] = {}
    for path in paths:
        # Kaggle unpacks a .nii.gz that stores another file name into a folder named after the
        # original file (CSpineSeg's 491 expert masks), so pair on that folder's name.
        key, is_mask = normalized_pair_key(path.parent.name if path.parent.name.endswith(".nii") else path)
        (masks if is_mask else images).setdefault(key, path)

    return [(key, images[key], masks[key]) for key in sorted(images.keys() & masks.keys())]


def nifti_paths(root: Path) -> list[Path]:
    return sorted(path for path in {*root.rglob("*.nii"), *root.rglob("*.nii.gz")} if path.is_file())


def extract_case_id(pair_key: str) -> str:
    """Extract the de-identified Patient_ID prefix when present."""

    match = re.match(r"^(\d+-\d+)", pair_key)
    if match:
        return match.group(1)
    return pair_key.split("_Study-")[0]


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "VIP-Fall-2026-demo/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        destination.write_bytes(response.read())


def read_expert_list(path: Path) -> set[str]:
    """One expert mask file name per line, a CSV/TSV with a file_name column, or the team Kaggle dataset's
    CSpineSeg_mask_provenance.csv (mask_file and mask_source columns)."""

    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if lines and "mask_source" in lines[0]:
        rows = csv.DictReader(lines, delimiter="\t" if "\t" in lines[0] else ",")
        return {row["mask_file"].strip() for row in rows if row["mask_source"].strip() == "expert"}
    if lines and "file_name" in lines[0]:
        delimiter = "\t" if "\t" in lines[0] else ","
        return {row["file_name"].strip() for row in csv.DictReader(lines, delimiter=delimiter)}
    return {Path(line).name for line in lines}


def query_midrc_expert_files() -> set[str]:
    """Expert (gold) mask file names from MIDRC's public metadata API; no login needed."""

    body = {
        "query": "query ($filter: JSON) { data_file(first: 10000, filter: $filter) { file_name } }",
        "variables": {"filter": {"AND": [
            {"eq": {"project_id": MIDRC_PROJECT}},
            {"eq": {"annotation_method": "Retrospective_expert"}},
        ]}},
    }
    request = urllib.request.Request(
        MIDRC_GUPPY_URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = json.load(response)
    if "errors" in payload:
        raise SystemExit(f"MIDRC query failed: {payload['errors']}")
    return {row["file_name"] for row in payload["data"]["data_file"]}


def find_provenance_table(root: Path) -> Path | None:
    """The Kaggle copy's provenance table, if it sits anywhere under root."""

    return next(iter(sorted(root.rglob(PROVENANCE_TABLE))), None)


def mask_provenance(pair_key: str, experts: set[str] | None) -> str:
    """expert, model-generated or unknown. Matches on the case key, not the file name, because
    Kaggle's copy stores the masks as .nii while MIDRC names the .nii.gz."""

    if experts is None:
        return "unknown"
    return "expert" if pair_key in {normalized_pair_key(name)[0] for name in experts} else "model-generated"


def run_published_example(output_dir: Path) -> int:
    """Download the authors' preview and inventory an openly indexed manifest."""

    output_dir.mkdir(parents=True, exist_ok=True)
    preview_path = output_dir / "cspineseg_official_example.png"
    manifest_path = output_dir / "public_manifest.json"
    summary_path = output_dir / "public_manifest_summary.json"

    print("Downloading the official CSpineSeg preview...")
    download(OFFICIAL_EXAMPLE_URL, preview_path)
    print("Downloading a public community download manifest...")
    download(PUBLIC_MANIFEST_URL, manifest_path)

    records = json.loads(manifest_path.read_text(encoding="utf-8"))
    images: dict[str, dict[str, Any]] = {}
    masks: dict[str, dict[str, Any]] = {}
    for record in records:
        key, is_mask = normalized_pair_key(record["file_name"])
        (masks if is_mask else images)[key] = record

    paired_keys = sorted(images.keys() & masks.keys())
    total_bytes = sum(int(record.get("file_size", 0)) for record in records)
    examples = [
        {
            "pair_key": key,
            "image_file": images[key]["file_name"],
            "mask_file": masks[key]["file_name"],
            "image_object_id": images[key].get("object_id"),
            "mask_object_id": masks[key].get("object_id"),
        }
        for key in paired_keys[:5]
    ]
    summary = {
        "source": PUBLIC_MANIFEST_URL,
        "source_note": (
            "Community download manifest used only to demonstrate file pairing; "
            "the MIDRC record and data descriptor remain the authoritative sources."
        ),
        "records": len(records),
        "images": len(images),
        "masks": len(masks),
        "paired": len(paired_keys),
        "unpaired_images": len(images.keys() - masks.keys()),
        "unpaired_masks": len(masks.keys() - images.keys()),
        "total_manifest_bytes": total_bytes,
        "example_pairs": examples,
        "labels": LABELS,
        "provenance_warning": (
            "_SEG means segmentation, not expert ground truth. Verify gold versus "
            "silver provenance from an authoritative split before modeling."
        ),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Official example: {preview_path}")
    print(f"Manifest summary: {summary_path}")
    print(
        f"Manifest records={len(records)}, images={len(images)}, masks={len(masks)}, "
        f"exact pairs={len(paired_keys)}"
    )
    for example in examples[:3]:
        print(f"  {example['image_file']}  <->  {example['mask_file']}")
    print("Reminder: the preview is illustrative; use --data-root for voxel-level inspection.")
    return 0


def require_real_data_dependencies() -> tuple[Any, Any, Any, Any, Any]:
    try:
        import matplotlib.pyplot as plt
        import nibabel as nib
        import numpy as np
        import pandas as pd
        from matplotlib.colors import ListedColormap
    except ImportError as exc:
        raise SystemExit(
            "Real-data mode needs the demo dependencies. Run: "
            "pip install -r demo/requirements.txt"
        ) from exc
    return nib, np, pd, plt, ListedColormap


def choose_pair(
    pairs: list[tuple[str, Path, Path]], case_id: str | None
) -> tuple[str, Path, Path]:
    if not pairs:
        raise SystemExit(
            "No exact NIfTI image/_SEG mask pairs were found under --data-root. "
            "Confirm that both Annotation Files and Segmentation Files are unzipped."
        )
    if not case_id:
        return pairs[0]
    matches = [pair for pair in pairs if case_id in pair[0]]
    if not matches:
        sample = ", ".join(pair[0] for pair in pairs[:5])
        raise SystemExit(f"No pair matched --case-id {case_id!r}. First keys: {sample}")
    return matches[0]


def json_safe_records(frame: Any, limit: int = 3) -> list[dict[str, Any]]:
    """Convert pandas rows to JSON-native values without leaking full tables."""

    return json.loads(frame.head(limit).to_json(orient="records"))


def metadata_matches(root: Path, case_id: str, pd: Any) -> list[dict[str, Any]]:
    """Find case references across TSVs for a transparent first-look demo."""

    matches: list[dict[str, Any]] = []
    for tsv in sorted(root.rglob("*.tsv")):
        try:
            frame = pd.read_csv(tsv, sep="\t", low_memory=False)
        except Exception as exc:  # malformed optional table should not kill image demo
            matches.append({"table": str(tsv), "error": str(exc)})
            continue

        selected = frame.iloc[0:0]
        matching_columns: list[str] = []
        for column in frame.columns:
            series = frame[column].astype("string")
            mask = series.str.contains(re.escape(case_id), regex=True, na=False)
            if bool(mask.any()):
                matching_columns.append(str(column))
                selected = frame.loc[mask] if selected.empty else pd.concat([selected, frame.loc[mask]])
        if matching_columns:
            selected = selected.drop_duplicates()
            matches.append(
                {
                    "table": str(tsv),
                    "matching_columns": matching_columns,
                    "match_count": int(len(selected)),
                    "sample_rows": json_safe_records(selected),
                }
            )
    return matches


def find_dicom_zip(root: Path, case_id: str) -> Path | None:
    # The MIDRC bundle archives that fetch cspineseg keeps (DukeCSpineSeg_*.zip) are not DICOM series.
    candidates = sorted(path for path in root.rglob("*.zip") if not path.name.startswith("DukeCSpineSeg_"))
    case_matches = [path for path in candidates if case_id in str(path)]
    return (case_matches or candidates or [None])[0]


def inspect_dicom_zip(zip_path: Path | None) -> dict[str, Any] | None:
    if zip_path is None:
        return None
    try:
        import pydicom
    except ImportError:
        return {"zip_path": str(zip_path), "note": "Install pydicom to inspect headers."}

    with zipfile.ZipFile(zip_path) as archive:
        members = [name for name in archive.namelist() if not name.endswith("/")]
        if not members:
            return {"zip_path": str(zip_path), "instances": 0}
        with archive.open(members[0]) as handle:
            dataset = pydicom.dcmread(io.BytesIO(handle.read()), stop_before_pixels=True)

    fields = [
        "Modality",
        "SeriesDescription",
        "Manufacturer",
        "ManufacturerModelName",
        "MagneticFieldStrength",
        "Rows",
        "Columns",
        "PixelSpacing",
        "SliceThickness",
        "SpacingBetweenSlices",
        "EchoTime",
        "RepetitionTime",
    ]
    result: dict[str, Any] = {
        "zip_path": str(zip_path),
        "instances": len(members),
        "first_member": members[0],
    }
    for field in fields:
        value = getattr(dataset, field, None)
        if value is not None:
            result[field] = str(value)
    return result


def compact_metadata_text(matches: list[dict[str, Any]], dicom: dict[str, Any] | None) -> str:
    preferred = {
        "age_at_index",
        "age_at_index_gt89",
        "sex",
        "race",
        "ethnicity",
        "manufacturer",
        "manufacturer_model_name",
        "magnetic_field_strength",
        "echo_time",
        "repetition_time",
        "pixel_spacing",
        "slice_thickness",
        "spacing_between_slices",
        "number_of_instances",
    }
    values: dict[str, Any] = {}
    for table in matches:
        for row in table.get("sample_rows", [])[:1]:
            for key, value in row.items():
                if key in preferred and value is not None and key not in values:
                    values[key] = value
    if dicom:
        values.setdefault("DICOM instances", dicom.get("instances"))
        for key in ("Manufacturer", "MagneticFieldStrength", "SliceThickness"):
            if key in dicom:
                values.setdefault(key, dicom[key])
    if not values:
        return "No matching TSV/DICOM metadata found under the selected root."
    return "\n".join(f"{key}: {value}" for key, value in list(values.items())[:15])


def run_real_data(
    data_root: Path,
    output_dir: Path,
    case_id_filter: str | None,
    explicit_image: Path | None,
    explicit_mask: Path | None,
    expert_list: Path | None = None,
    query_midrc: bool = False,
) -> int:
    nib, np, pd, plt, ListedColormap = require_real_data_dependencies()
    if not data_root.exists():
        raise SystemExit(f"--data-root does not exist: {data_root}")

    provenance_source: str | None = None
    experts: set[str] | None = None
    if expert_list:
        experts, provenance_source = read_expert_list(expert_list), str(expert_list)
    elif query_midrc:
        experts, provenance_source = query_midrc_expert_files(), MIDRC_GUPPY_URL
    elif (table := find_provenance_table(data_root)) is not None:
        experts, provenance_source = read_expert_list(table), str(table)

    if explicit_image or explicit_mask:
        if not (explicit_image and explicit_mask):
            raise SystemExit("Use --image and --mask together.")
        key, _ = normalized_pair_key(explicit_image)
        pair = (key, explicit_image, explicit_mask)
        pair_count = 1
    else:
        pairs = find_pairs(nifti_paths(data_root))
        pair = choose_pair(pairs, case_id_filter)
        pair_count = len(pairs)

    pair_key, image_path, mask_path = pair
    case_id = extract_case_id(pair_key)
    provenance = mask_provenance(pair_key, experts)
    provenance_text = {
        "expert": "expert (gold)",
        "model-generated": "model-generated (silver)",
        "unknown": "UNKNOWN - verify gold vs silver",
    }[provenance]
    image_nifti = nib.load(str(image_path))
    mask_nifti = nib.load(str(mask_path))
    image = np.asarray(image_nifti.dataobj, dtype=np.float32)
    mask = np.rint(np.asarray(mask_nifti.dataobj)).astype(np.int16)

    if image.shape != mask.shape:
        raise SystemExit(f"Image/mask shape mismatch: {image.shape} versus {mask.shape}")
    if image.ndim != 3:
        raise SystemExit(f"Expected a 3D NIfTI pair; got shape {image.shape}")

    slice_axis = int(np.argmin(image.shape))
    mask_by_slice = np.moveaxis(mask, slice_axis, 0)
    foreground = (mask_by_slice > 0).reshape(mask_by_slice.shape[0], -1).sum(axis=1)
    slice_index = int(np.argmax(foreground)) if int(foreground.max()) else image.shape[slice_axis] // 2
    image_slice = np.rot90(np.take(image, slice_index, axis=slice_axis))
    mask_slice = np.rot90(np.take(mask, slice_index, axis=slice_axis))

    finite = image_slice[np.isfinite(image_slice)]
    if finite.size:
        low, high = np.percentile(finite, [1, 99])
        if high <= low:
            low, high = float(finite.min()), float(finite.max()) + 1.0
    else:
        low, high = 0.0, 1.0

    unique, counts = np.unique(mask, return_counts=True)
    label_counts = {str(int(value)): int(count) for value, count in zip(unique, counts)}
    unknown_labels = sorted(int(value) for value in unique if int(value) not in LABELS)
    metadata = metadata_matches(data_root, case_id, pd)
    dicom = inspect_dicom_zip(find_dicom_zip(data_root, case_id))

    output_dir.mkdir(parents=True, exist_ok=True)
    figure_path = output_dir / "cspineseg_demo.png"
    record_path = output_dir / "cspineseg_record.json"

    mask_cmap = ListedColormap(["black", "#ef4444", "#22c55e"])
    overlay_cmap = ListedColormap(["#ef4444", "#22c55e"])
    overlay = np.ma.masked_where(mask_slice == 0, mask_slice)

    figure, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
    axes[0, 0].imshow(image_slice, cmap="gray", vmin=low, vmax=high)
    axes[0, 0].set_title("Sagittal T2 MRI")
    axes[0, 1].imshow(mask_slice, cmap=mask_cmap, vmin=0, vmax=2, interpolation="nearest")
    axes[0, 1].set_title("Mask: red=vertebra, green=disc")
    axes[1, 0].imshow(image_slice, cmap="gray", vmin=low, vmax=high)
    axes[1, 0].imshow(overlay, cmap=overlay_cmap, vmin=1, vmax=2, alpha=0.45, interpolation="nearest")
    axes[1, 0].set_title("Image + segmentation overlay")
    axes[1, 1].axis("off")
    axes[1, 1].text(
        0,
        1,
        (
            f"Case: {case_id}\n"
            f"Pair: {pair_key}\n"
            f"Shape: {tuple(int(v) for v in image.shape)}\n"
            f"Voxel size: {tuple(round(float(v), 3) for v in image_nifti.header.get_zooms()[:3])}\n"
            f"Slice axis/index: {slice_axis}/{slice_index}\n"
            f"Mask values: {label_counts}\n"
            f"Provenance: {provenance_text}\n\n"
            f"{compact_metadata_text(metadata, dicom)}"
        ),
        va="top",
        family="monospace",
        fontsize=9,
        wrap=True,
    )
    for axis in (axes[0, 0], axes[0, 1], axes[1, 0]):
        axis.axis("off")
    figure.suptitle("CSpineSeg record linkage demo", fontsize=16)
    figure.savefig(figure_path, dpi=180)
    plt.close(figure)

    summary = {
        "dataset": "Duke University CSpineSeg",
        "pair_key": pair_key,
        "case_id": case_id,
        "image_path": str(image_path),
        "mask_path": str(mask_path),
        "pairs_found_under_root": pair_count,
        "shape": [int(value) for value in image.shape],
        "voxel_size": [float(value) for value in image_nifti.header.get_zooms()[:3]],
        "affines_match": bool(np.allclose(image_nifti.affine, mask_nifti.affine)),
        "slice_axis": slice_axis,
        "displayed_slice_index": slice_index,
        "label_counts": label_counts,
        "unknown_mask_values": unknown_labels,
        "label_meanings": LABELS,
        "mask_provenance": provenance,
        "provenance_source": provenance_source,
        "provenance_warning": (
            "CSpineSeg mixes expert gold masks with model-generated silver masks. "
            "Resolve provenance from an authoritative split before training/evaluation."
        ) if provenance == "unknown" else None,
        "metadata_matches": metadata,
        "dicom": dicom,
    }
    record_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Selected pair: {image_path.name} <-> {mask_path.name}")
    print(f"Found {pair_count} exact image/mask pairs under {data_root}")
    print(f"Mask values/counts: {label_counts}")
    print(f"Visualization: {figure_path}")
    print(f"Record summary: {record_path}")
    if unknown_labels:
        print(f"WARNING: unexpected mask values: {unknown_labels}", file=sys.stderr)
    if provenance == "unknown":
        print("WARNING: mask provenance is unknown until verified as expert gold or model silver.")
    else:
        print(f"Mask provenance: {provenance_text} (from {provenance_source})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--published-example",
        action="store_true",
        help="Download the official preview and summarize a public file manifest.",
    )
    mode.add_argument(
        "--data-root",
        type=Path,
        help="Root of the unzipped MIDRC bundles; searched recursively.",
    )
    parser.add_argument("--case-id", help="Substring used to select a specific de-identified case.")
    parser.add_argument("--image", type=Path, help="Explicit NIfTI image path (use with --mask).")
    parser.add_argument("--mask", type=Path, help="Explicit NIfTI mask path (use with --image).")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    provenance = parser.add_mutually_exclusive_group()
    provenance.add_argument(
        "--expert-list",
        type=Path,
        help=f"Expert mask names (one per line, a file_name column, or {PROVENANCE_TABLE}). "
        f"By default {PROVENANCE_TABLE} is used if it sits under --data-root.",
    )
    provenance.add_argument(
        "--query-midrc",
        action="store_true",
        help="Look up expert masks in MIDRC's public metadata API (needs internet).",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.published_example:
        if args.image or args.mask or args.case_id or args.expert_list or args.query_midrc:
            raise SystemExit(
                "--image, --mask, --case-id, --expert-list and --query-midrc apply only to --data-root mode."
            )
        return run_published_example(args.output_dir)
    return run_real_data(
        data_root=args.data_root,
        output_dir=args.output_dir,
        case_id_filter=args.case_id,
        explicit_image=args.image,
        explicit_mask=args.mask,
        expert_list=args.expert_list,
        query_midrc=args.query_midrc,
    )


if __name__ == "__main__":
    raise SystemExit(main())

