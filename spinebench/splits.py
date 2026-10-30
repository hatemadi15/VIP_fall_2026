"""Patient-level split file for CSpineSeg (Section 5.1 of the paper-direction plan).

Every exam gets one role:

- test: the 76 expert exams of False Confidence's gold test split. All headline numbers come from these.
- test_patient: any other exam of a test patient. Like the test exams, it stays out of training, tuning,
  pretraining and rule development.
- development: every other expert exam. Rules such as the body-only mapping are fixed on these.
- silver: the model-generated exams of every other patient, for semi-supervision only, never test truth.
- excluded: the localizer series that False Confidence also excludes.

Inputs:
- False Confidence's split_gold.tsv and split_mix.tsv (public, MIT licence), fetched at a pinned commit and
  checked against their SHA-256 unless given locally;
- the Kaggle copy's CSpineSeg_mask_provenance.csv (mask_file, image_file, patient_id, mask_source), which
  records MIDRC's annotation_method for every mask;
- MIDRC's annotation_file table from the structured bundle, which maps file names to series IDs. Its own
  annotation_method column marks every mask Retrospective_auto, so it is used only for the mapping.

The manifest lists patient-level IDs, so it stays with the data under outputs/, which Git ignores. Record
its SHA-256 instead; the summary JSON holds counts and hashes only.
"""

from __future__ import annotations

import csv
import fnmatch
import hashlib
import json
import os
import urllib.request
from collections import Counter
from pathlib import Path

FC_COMMIT = "24c2a73db27ffead237afa5580bca63fabb80271"
FC_URL = "https://raw.githubusercontent.com/linusjuni/false-confidence/{commit}/splits/{name}"
FC_SHA256 = {
    "split_gold.tsv": "44527461d2719891f65ed248540693c851297f1247cac495a3881b0236ecdc68",
    "split_mix.tsv": "0aeb6a68ec1573aeca9f3fc053645c58d9b33c576e6dfccf1f247b6d30cfb35c",
}
FC_GOLD_TEST_EXAMS = 76
# False Confidence's src/false_confidence/data/exclusions.py: a localizer of 56 x 512 x 512 voxels.
EXCLUDED_SERIES = {"1.2.826.0.1.3680043.10.474.593973.22529": "localizer"}
PROVENANCE_TABLE = "CSpineSeg_mask_provenance.csv"
ROLES = ("test", "test_patient", "development", "silver", "excluded")
MANIFEST_COLUMNS = (
    "series_submitter_id", "patient_id", "image_file", "mask_file", "provenance", "role",
    "fc_gold_split", "fc_mix_split", "practice",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_table(path: Path) -> list[dict[str, str]]:
    """Rows of a TSV or CSV file, with the delimiter taken from the header line."""

    with path.open(newline="", encoding="utf-8-sig") as handle:
        header = handle.readline()
        handle.seek(0)
        rows = csv.DictReader(handle, delimiter="\t" if "\t" in header else ",")
        return [{key.strip(): (value or "").strip() for key, value in row.items() if key} for row in rows]


def nifti_stem(name: str) -> str:
    """File name without directories and without .nii or .nii.gz."""

    name = Path(name).name
    for suffix in (".nii.gz", ".nii"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def fc_split_file(name: str, fc_dir: Path | None, cache_dir: Path) -> Path:
    """A False Confidence split file: from fc_dir if given, else downloaded once into cache_dir.
    Either way it must match the pinned SHA-256."""

    if fc_dir is not None:
        path = fc_dir / name
    else:
        path = cache_dir / f"false-confidence-{FC_COMMIT[:7]}" / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            request = urllib.request.Request(FC_URL.format(commit=FC_COMMIT, name=name),
                                             headers={"User-Agent": "spinebench/0.1"})
            with urllib.request.urlopen(request, timeout=60) as response:
                path.write_bytes(response.read())
    digest = sha256_file(path)
    if digest != FC_SHA256[name]:
        raise SystemExit(f"{path} has SHA-256 {digest}, not the pinned {FC_SHA256[name]} "
                         f"(False Confidence commit {FC_COMMIT[:7]}).")
    return path


def normalized_source(value: str) -> str:
    value = value.strip().lower()
    if value in ("expert", "gold", "retrospective_expert"):
        return "expert"
    if value in ("model", "model-generated", "silver", "auto", "retrospective_auto"):
        return "model-generated"
    raise SystemExit(f"Unexpected mask_source value in the provenance table: {value!r}")


def series_lookup(annotation_rows: list[dict[str, str]]) -> dict[str, str]:
    """NIfTI stem (images and _SEG masks) -> series submitter ID, from MIDRC's annotation_file table."""

    lookup: dict[str, str] = {}
    for row in annotation_rows:
        stem, series = nifti_stem(row.get("file_name", "")), row.get("mr_series_files.submitter_id", "")
        if not stem or not series:
            continue
        if lookup.setdefault(stem, series) != series:
            raise SystemExit(f"annotation_file maps {stem} to two series: {lookup[stem]} and {series}")
    return lookup


def patient_lookup(series_rows: list[dict[str, str]]) -> dict[str, str]:
    """Series submitter ID -> patient ID, from MIDRC's mr_series table (submitter_id, case_ids)."""

    return {row["submitter_id"]: row["case_ids"] for row in series_rows if row.get("submitter_id") and row.get("case_ids")}


def read_exams(
    provenance_rows: list[dict[str, str]],
    lookup: dict[str, str] | None,
    patients: dict[str, str] | None = None,
) -> list[dict[str, str]]:
    """One exam per mask, with its series ID, patient ID, file names and provenance. Patient IDs come from
    the provenance table and, where it has none, from MIDRC's mr_series table; the two must agree."""

    exams: list[dict[str, str]] = []
    missing: list[str] = []
    for row in provenance_rows:
        mask, image = row["mask_file"], row.get("image_file", "")
        series = row.get("series_submitter_id", "")
        if not series and lookup is not None:
            from_mask, from_image = lookup.get(nifti_stem(mask), ""), lookup.get(nifti_stem(image), "")
            if from_mask and from_image and from_mask != from_image:
                raise SystemExit(f"{mask} and {image} map to different series: {from_mask}, {from_image}")
            series = from_mask or from_image
        if not series:
            missing.append(mask)
            continue
        patient, from_series = row.get("patient_id", ""), (patients or {}).get(series, "")
        if patient and from_series and patient != from_series:
            raise SystemExit(f"Series {series}: the provenance table says patient {patient}, mr_series {from_series}")
        exams.append({
            "series_submitter_id": series,
            "patient_id": patient or from_series,
            "image_file": image,
            "mask_file": mask,
            "provenance": normalized_source(row["mask_source"]),
        })
    if missing:
        raise SystemExit(f"{len(missing)} masks have no series ID (first: {missing[:3]}). Pass MIDRC's "
                         "annotation_file table with --annotation-file or --data-root.")
    duplicates = [s for s, n in Counter(e["series_submitter_id"] for e in exams).items() if n > 1]
    if duplicates:
        raise SystemExit(f"{len(duplicates)} series appear more than once (first: {duplicates[:3]})")
    return exams


def assign_roles(
    exams: list[dict[str, str]],
    gold_rows: list[dict[str, str]],
    mix_rows: list[dict[str, str]],
    practice: int = 10,
) -> tuple[list[dict[str, str]], dict[str, object]]:
    """The manifest rows, sorted by series ID, and a summary of counts with no IDs in it."""

    by_series = {e["series_submitter_id"]: e for e in exams}
    problems: list[str] = []
    for name, rows in (("split_gold", gold_rows), ("split_mix", mix_rows)):
        for row in rows:
            exam = by_series.get(row["series_submitter_id"])
            if exam is None:
                problems.append(f"{name}: series {row['series_submitter_id']} is not in the provenance table")
            elif exam["patient_id"] and exam["patient_id"] != row["patient_id"]:
                problems.append(f"{name}: series {row['series_submitter_id']} has patient {row['patient_id']} "
                                f"but the provenance table says {exam['patient_id']}")
            elif row["series_submitter_id"] in EXCLUDED_SERIES:
                problems.append(f"{name}: lists the excluded series {row['series_submitter_id']}")
            elif name == "split_gold" and exam["provenance"] != "expert":
                problems.append(f"split_gold: series {row['series_submitter_id']} is not an expert mask")
    if problems:
        raise SystemExit("The inputs disagree:\n  " + "\n  ".join(problems[:20])
                         + (f"\n  ... and {len(problems) - 20} more" if len(problems) > 20 else ""))

    gold_split = {r["series_submitter_id"]: r["split"] for r in gold_rows}
    mix_split = {r["series_submitter_id"]: r["split"] for r in mix_rows}
    test_series = {s for s, split in gold_split.items() if split == "test"}
    if len(test_series) != FC_GOLD_TEST_EXAMS:
        raise SystemExit(f"split_gold has {len(test_series)} test exams, not {FC_GOLD_TEST_EXAMS}")
    patient_of = {r["series_submitter_id"]: r["patient_id"] for r in gold_rows + mix_rows}
    patient_of.update({e["series_submitter_id"]: e["patient_id"] for e in exams if e["patient_id"]})
    test_patients = {patient_of[s] for s in test_series}

    manifest: list[dict[str, str]] = []
    for exam in sorted(exams, key=lambda e: e["series_submitter_id"]):
        series = exam["series_submitter_id"]
        patient = patient_of.get(series, "")
        if series in EXCLUDED_SERIES:
            role = "excluded"
        elif series in test_series:
            role = "test"
        elif patient and patient in test_patients:
            role = "test_patient"
        else:
            role = "development" if exam["provenance"] == "expert" else "silver"
        manifest.append({**exam, "patient_id": patient, "role": role, "fc_gold_split": gold_split.get(series, ""),
                         "fc_mix_split": mix_split.get(series, ""), "practice": ""})

    # Annotator training exams (Section 5.5): a fixed, reproducible draw from the development exams.
    development = [row for row in manifest if row["role"] == "development"]
    ranked = sorted(development, key=lambda r: hashlib.sha256(f"practice:{r['series_submitter_id']}".encode()).hexdigest())
    for row in ranked[:practice]:
        row["practice"] = "yes"

    unknown_patient = sum(1 for row in manifest if not row["patient_id"])
    expert_outside_gold = [r for r in manifest if r["provenance"] == "expert" and not r["fc_gold_split"]]
    summary: dict[str, object] = {
        "exams": len(manifest),
        "patients": len({r["patient_id"] for r in manifest if r["patient_id"]}),
        "exams_without_patient_id": unknown_patient,
        "roles": {role: sum(r["role"] == role for r in manifest) for role in ROLES},
        "provenance": dict(sorted(Counter(r["provenance"] for r in manifest).items())),
        "test_patients": len(test_patients),
        "other_exams_of_test_patients": dict(sorted(Counter(
            r["provenance"] for r in manifest if r["role"] == "test_patient").items())),
        "expert_exams_outside_fc_gold": len(expert_outside_gold),
        "expert_exams_outside_fc_gold_of_test_patients": sum(r["role"] == "test_patient" for r in expert_outside_gold),
        "practice_exams": sum(r["practice"] == "yes" for r in manifest),
        "fc_commit": FC_COMMIT,
        "fc_sha256": FC_SHA256,
    }
    return manifest, summary


def write_manifest(rows: list[dict[str, str]], path: Path) -> str:
    """Write the manifest TSV and return its SHA-256."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS, delimiter="\t", lineterminator="\n",
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return sha256_file(path)


def read_manifest(path: Path) -> list[dict[str, str]]:
    rows = read_table(path)
    if rows and set(MANIFEST_COLUMNS) - set(rows[0]):
        raise SystemExit(f"{path} is not a split manifest; it lacks {sorted(set(MANIFEST_COLUMNS) - set(rows[0]))}")
    return rows


def find_tables(root: Path, patterns: list[str]) -> dict[str, Path | None]:
    """For each file-name pattern, the last match by name under root, so the newest dated MIDRC export wins.
    Looks two folder levels deep first; only patterns still missing cost one walk of the whole tree, which is
    slow on Kaggle's mounted datasets."""

    found: dict[str, Path | None] = {}
    for pattern in patterns:
        matches = sorted([*root.glob(pattern), *root.glob(f"*/{pattern}"), *root.glob(f"*/*/{pattern}")])
        found[pattern] = matches[-1] if matches else None
    missing = [p for p in patterns if found[p] is None]
    if missing:
        matches: dict[str, list[Path]] = {p: [] for p in missing}
        for folder, _, files in os.walk(root):
            for name in files:
                for pattern in missing:
                    if fnmatch.fnmatch(name, pattern):
                        matches[pattern].append(Path(folder) / name)
        found.update({p: sorted(m)[-1] if m else None for p, m in matches.items()})
    return found


def find_one(root: Path, pattern: str) -> Path | None:
    return find_tables(root, [pattern])[pattern]


def build(
    data_root: Path | None,
    provenance: Path | None,
    annotation_file: Path | None,
    mr_series: Path | None,
    fc_dir: Path | None,
    cache_dir: Path,
    out_dir: Path,
    practice: int,
) -> dict[str, object]:
    if data_root is not None:
        wanted = [name for name, given in ((PROVENANCE_TABLE, provenance), ("annotation_file_*.tsv", annotation_file),
                                           ("mr_series_*.tsv", mr_series)) if given is None]
        tables = find_tables(data_root, wanted) if wanted else {}
        provenance = provenance or tables.get(PROVENANCE_TABLE)
        annotation_file = annotation_file or tables.get("annotation_file_*.tsv")
        mr_series = mr_series or tables.get("mr_series_*.tsv")
    if provenance is None:
        raise SystemExit(f"Pass --provenance or a --data-root that contains {PROVENANCE_TABLE}.")
    provenance_rows = read_table(provenance)
    if "series_submitter_id" in provenance_rows[0]:
        annotation_file = None
    lookup = series_lookup(read_table(annotation_file)) if annotation_file else None
    patients = patient_lookup(read_table(mr_series)) if mr_series else None
    exams = read_exams(provenance_rows, lookup, patients)
    gold = read_table(fc_split_file("split_gold.tsv", fc_dir, cache_dir))
    mix = read_table(fc_split_file("split_mix.tsv", fc_dir, cache_dir))
    manifest, summary = assign_roles(exams, gold, mix, practice)
    manifest_path = out_dir / "cspineseg_split_manifest.tsv"
    summary["manifest_sha256"] = write_manifest(manifest, manifest_path)
    summary["inputs"] = {"provenance_sha256": sha256_file(provenance),
                         "annotation_file_sha256": sha256_file(annotation_file) if annotation_file else None,
                         "mr_series_sha256": sha256_file(mr_series) if mr_series else None}
    (out_dir / "cspineseg_split_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
