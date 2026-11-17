"""Direction B's data (plan, Section 5.3): one fine label set, every training dataset's labels read as sets of
it, and one nnU-Net dataset that mixes the datasets.

B predicts labelmaps.B_CLASSES: background; C1, which has no body; and for each vertebra from C2 to S1 its body,
its posterior elements and the disc below it. A dataset's label is read as the set of fine classes it may stand
for, so no protocol is converted into another; the marginal loss (spinebench.marginal) only asks the model to
put its probability inside that set.

- CSpineSeg labels bodies (1) and discs (2), from C2 down; the masks reach about T2-T4 (a 2026-11-16 check of all
  1,178 training exams: median craniocaudal extent 179 mm, 8-9 discs), and T5 to T7 in a sixth of the expert exams
  (TotalSpineSeg's levels). Its bodies and discs may take levels C2 to CSPINESEG_LAST only. Its background is
  read by where it lies (cspineseg_regions): above the annotated range,
  background or C1; in its top TOP_MM, also posterior elements, as C1's arch lies beside the dens; inside, only
  background or posterior elements, never a body; in its bottom BOTTOM_MM and below, also lower bodies and discs,
  left unlabelled there. Before that fix (B2, 2026-11-16), every background voxel could be any lower body, and B
  painted bodies on posterior bone and named CSpineSeg's levels with placeholders (spinebench/b_audit.py). A
  training mask that reaches below CSPINESEG_LAST (beyond_cspineseg_range; 4 of the 1,178, one reaching T10) is
  set aside from B's training, under the plan's exclusion criteria (a supervisor's review, 2026-11-17).
- whole-spine and spine-generic label each vertebra and disc by level. A vertebra is its body or its posterior
  elements. Cord and canal are background, which B does not split.
- SPIDER numbers vertebrae and discs from the bottom of the image, so its labels are "a vertebra" and "a disc",
  with no level. Its background may also be the sacrum, which SPIDER leaves unlabelled.

Each protocol (a dataset and, for CSpineSeg, a provenance) has its own label IDs, so the loss knows which protocol
a voxel follows and how much to trust it (Protocol.weight, in the plan's order: expert, then manually corrected,
then silver). Two IDs are shared: 0, outside the image (nnU-Net pads and crops with it), is background; 1, a value
its protocol does not list, may be any class. The table is written to label_sets.json beside dataset.json.

Images and labels are put in RAS voxel order first. nnU-Net keeps each file's voxel order, so without this the
head-to-foot direction, which level identity depends on, would differ between datasets.

The written dataset holds CSpineSeg images, and case_id_mapping.json holds patient-level IDs, so the dataset stays
where the data may live (for example /kaggle/temp) and is never committed.
"""

from __future__ import annotations

import hashlib
import json
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .labelmaps import B_CLASSES, SPIDER, SPINE_GENERIC, WHOLE_SPINE, LabelMap
from .levels import DISCS, VERTEBRAE

FINE = B_CLASSES
INDEX = {name: value for value, name in enumerate(FINE)}
BACKGROUND, C1 = INDEX["background"], INDEX["C1"]
BODY = {v: INDEX[f"body_{v}"] for v in VERTEBRAE[1:]}
POSTERIOR = {v: INDEX[f"posterior_{v}"] for v in VERTEBRAE[1:]}
DISC = {d: INDEX[f"disc_{d}"] for d in DISCS}
BONE = frozenset({C1, *BODY.values(), *POSTERIOR.values()})
ALL_DISCS = frozenset(DISC.values())

OUTSIDE, UNKNOWN = 0, 1  # label IDs shared by every protocol
B_DATASET_NAME = "SpineB"


def vertebra(name: str) -> frozenset[int]:
    """A whole vertebra: its body or its posterior elements. C1 is one class."""

    return frozenset({C1}) if name == "C1" else frozenset({BODY[name], POSTERIOR[name]})


@dataclass(frozen=True)
class Protocol:
    name: str
    dataset: str
    weight: float  # loss weight, for how far the labels can be trusted
    sets: dict[str, frozenset[int]]  # label -> the fine classes it may stand for; the first is the background
    values: dict[int, str]  # the dataset's label value -> label; values not listed are unknown
    source: str = ""

    @property
    def background(self) -> str:
        return next(iter(self.sets))


CSPINESEG_LAST = "T8"  # the lowest level a CSpineSeg body may take; its disc below is the lowest disc (a supervisor's
# review, 2026-11-16: TotalSpineSeg puts the lowest annotated body at T5 to T7 in 68 of the 414 expert exams)
TOP_MM, BOTTOM_MM = 20.0, 10.0  # the margins of the annotated range where C1, or lower bodies, may lie
CSPINESEG_BODIES = tuple(VERTEBRAE[VERTEBRAE.index("C2"):VERTEBRAE.index(CSPINESEG_LAST) + 1])
CSPINESEG_DISCS = tuple(DISCS[:DISCS.index(f"{CSPINESEG_LAST}-{VERTEBRAE[VERTEBRAE.index(CSPINESEG_LAST) + 1]}") + 1])
REGIONS = ("background", "background above", "background top", "background bottom")  # inside first


def _cspineseg(name: str, weight: float, levels: bool = False) -> Protocol:
    posterior = frozenset(POSTERIOR.values())
    lower = frozenset({*(BODY[v] for v in VERTEBRAE[VERTEBRAE.index("T1"):]), *(DISC[d] for d in DISCS[DISCS.index("C7-T1"):])})
    sets = {"background": frozenset({BACKGROUND}) | posterior,  # inside the annotated range
            "background above": frozenset({BACKGROUND, C1}),
            "background top": frozenset({BACKGROUND, C1}) | posterior,
            "background bottom": frozenset({BACKGROUND}) | posterior | lower,
            "body": frozenset(BODY[v] for v in CSPINESEG_BODIES),
            "disc": frozenset(DISC[d] for d in CSPINESEG_DISCS)}
    if levels:  # written by tss_levels on exams where TotalSpineSeg's levels are consistent
        sets.update({f"body {v}": frozenset({BODY[v]}) for v in CSPINESEG_BODIES})
        sets.update({f"disc {d}": frozenset({DISC[d]}) for d in CSPINESEG_DISCS})
    return Protocol(name, "cspineseg", weight, sets, {0: "background", 1: "body", 2: "disc"},
                    f"CSpineSeg descriptor: 1 body, 2 disc, from C2; read as C2 to {CSPINESEG_LAST}, background by region")


def _per_level(name: str, weight: float, labelmap: LabelMap) -> Protocol:
    sets = {"background": frozenset({BACKGROUND}), **{v: vertebra(v) for v in VERTEBRAE},
            **{f"disc {d}": frozenset({DISC[d]}) for d in DISCS}}
    values = {0: "background"}
    for value, structure in labelmap.labels.items():
        if structure.kind in ("cord", "canal"):
            values[value] = "background"
        elif structure.kind == "vertebra" and structure.level in VERTEBRAE:
            values[value] = structure.level
        elif structure.kind == "disc" and structure.level in DISCS:
            values[value] = f"disc {structure.level}"
        # Anything else, such as TotalSpineSeg's L6 and L5-L6, stays unknown: it may be any class.
    return Protocol(name, name, weight, sets, values, labelmap.source)


def _spider(weight: float) -> Protocol:
    sets = {"background": frozenset({BACKGROUND}) | vertebra("S1"),
            "vertebra": frozenset().union(*(vertebra(v) for v in VERTEBRAE[:-1])), "disc": ALL_DISCS}
    kinds = {"vertebra": "vertebra", "disc": "disc", "canal": "background"}
    values = {0: "background", **{value: kinds[s.kind] for value, s in SPIDER.labels.items()}}
    return Protocol("spider", "spider", weight, sets, values, SPIDER.source)


# Weights follow the plan's order of label quality: expert, then manually corrected (whole-spine) or semi-automatic
# and expert-supervised (SPIDER), then silver. They are starting values; fix them by ablation on development data.
PROTOCOLS: dict[str, Protocol] = {p.name: p for p in (
    _cspineseg("cspineseg-expert", 1.0, levels=True),
    _cspineseg("cspineseg-silver", 0.5),
    _per_level("whole-spine", 0.75, WHOLE_SPINE),
    _per_level("spine-generic", 0.5, SPINE_GENERIC),
    _spider(0.75),
)}

# Baseline 4, naive pooling (spinebench.baselines.naive_classes): one protocol whose labels are single classes,
# every weight 1. With singleton sets the marginal loss is nnU-Net's own cross-entropy and Dice.
NAIVE_PROTOCOLS: dict[str, Protocol] = {"naive": Protocol(
    "naive", "all", 1.0, {name: frozenset({value}) for value, name in enumerate(FINE)}, {},
    "baseline 4: every dataset's labels mapped to single classes by heuristics")}


@dataclass(frozen=True)
class LabelID:
    id: int
    name: str
    protocol: str | None
    fine: frozenset[int]
    background: bool = False


def label_ids(protocols: dict[str, Protocol] | None = None) -> list[LabelID]:
    """The label IDs nnU-Net sees: the two shared ones, then each protocol's labels in order."""

    protocols = PROTOCOLS if protocols is None else protocols
    ids = [LabelID(OUTSIDE, "outside", None, frozenset({BACKGROUND})),
           LabelID(UNKNOWN, "unknown", None, frozenset(range(len(FINE))))]
    for protocol in protocols.values():
        for label, fine in protocol.sets.items():
            ids.append(LabelID(len(ids), f"{protocol.name}:{label}", protocol.name, fine,
                               label == protocol.background or label.startswith("background")))
    if len(ids) > 255:
        raise ValueError(f"{len(ids)} label IDs do not fit the uint8 label files")
    return ids


def value_table(protocol: Protocol, ids: list[LabelID]) -> dict[int, int]:
    """The protocol's label value -> label ID."""

    id_of = {i.name: i.id for i in ids}
    return {value: id_of[f"{protocol.name}:{label}"] for value, label in protocol.values.items()}


def to_label_ids(labels: np.ndarray, table: dict[int, int]) -> np.ndarray:
    """A dataset's label array as label IDs; a value the table does not list becomes UNKNOWN."""

    values = np.rint(np.asarray(labels, dtype=np.float64)).astype(np.int64)
    top = max(table)
    lookup = np.full(top + 1, UNKNOWN, dtype=np.uint8)
    lookup[list(table)] = list(table.values())
    inside = (values >= 0) & (values <= top)
    return np.where(inside, lookup[np.clip(values, 0, top)], UNKNOWN).astype(np.uint8)


def _per_level_cspineseg(i: LabelID, protocols: dict[str, Protocol]) -> bool:
    """Whether a label ID is one of CSpineSeg's per-level bodies or discs (written from TotalSpineSeg's levels)."""

    label = i.name.split(":", 1)[-1]
    return bool(i.protocol) and protocols[i.protocol].dataset == "cspineseg" and label.startswith(("body ", "disc "))


def label_sets(ids: list[LabelID], protocols: dict[str, Protocol], case_datasets: dict[str, str],
               case_protocols: dict[str, str] | None = None, agnostic: bool = False) -> dict:
    """label_sets.json: what B's trainer and loss need, and nothing patient-level. The trainer samples by
    case_protocols (or, for that ablation, case_datasets). agnostic reads every per-level CSpineSeg label as its
    protocol's plain body or disc (label_sets_agnostic.json, for the b-agnostic arm), so one dataset serves both."""

    def fine(i: LabelID) -> frozenset[int]:
        label = i.name.split(":", 1)[-1]
        if agnostic and _per_level_cspineseg(i, protocols):
            return protocols[i.protocol].sets[label.split(" ", 1)[0]]
        return i.fine

    id_of = {i.name: i.id for i in ids}

    def group(i: LabelID) -> int:  # a per-level CSpineSeg label counts in its plain label's Dice
        if _per_level_cspineseg(i, protocols):
            return id_of[f"{i.protocol}:{i.name.split(':', 1)[1].split(' ', 1)[0]}"]
        return i.id

    return {
        "fine_classes": list(FINE),
        "protocols": {p.name: {"dataset": p.dataset, "weight": p.weight, "source": p.source}
                      for p in protocols.values()},
        "ids": [{"id": i.id, "name": i.name, "protocol": i.protocol, "background": i.background,
                 "fine": sorted(fine(i)), "group": group(i)} for i in ids],
        "levels": "agnostic" if agnostic else "as labelled",
        "case_datasets": case_datasets,
        "case_protocols": case_protocols or {},
    }


# ---------------------------------------------------------------------------------------------------------
# Cases: where each dataset keeps its images and labels
# ---------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Case:
    dataset: str
    source_id: str  # series, subject, session or scan
    group: str  # folds never split a group: a patient, a subject or, for spine-generic, a group of sites
    image: Path
    label: Path | None = None
    protocol: str | None = None  # None: B never trains on the case
    split: str = "train"  # "train", or "test" for cases B is only scored on
    test_set: str = ""
    output_name: str = ""  # the file name B's prediction gets; source_id if empty
    stratum: str = ""  # folds are balanced over strata: scanner vendor for spine-generic, provenance for CSpineSeg


# B's model choices (ablations, which checkpoint, any rule) are judged only on these protocols' out-of-fold numbers:
# CSpineSeg's development exams and whole-spine. Never on spine-generic or neck positions, which are B's tests.
SELECTION_PROTOCOLS = ("cspineseg-expert", "whole-spine")


def fraction(key: str) -> float:
    """A fixed pseudo-random number in [0, 1) for a key."""

    return int(hashlib.sha256(key.encode()).hexdigest()[:12], 16) / 16 ** 12


def existing_nifti(path: Path) -> Path | None:
    """A .nii.gz file, or Kaggle's copy of it: Kaggle stores uploaded .nii.gz files as .nii, sometimes inside a
    folder named after the original file."""

    for candidate in (path, path.with_name(path.name.removesuffix(".gz"))):
        if candidate.is_file():
            return candidate
        if candidate.is_dir():
            inner = sorted(candidate.glob("*.nii"))
            if len(inner) == 1:
                return inner[0]
    return None


def cspineseg_cases(manifest: list[dict[str, str]], data_root: Path) -> tuple[list[Case], list[str]]:
    """Training: every development and silver exam (never a test patient's); test: the 76 test exams."""

    from .nnunet import nifti_index, select

    train, test = select(manifest, "development+silver")
    index = nifti_index(data_root)
    cases, problems = [], []
    for split, rows in (("train", train), ("test", test)):
        for row in rows:
            mask_stem = Path(row["mask_file"]).name.split(".nii")[0]
            image_stem = Path(row["image_file"]).name.split(".nii")[0] or mask_stem.removesuffix("_SEG")
            image, label = index.get(image_stem), index.get(mask_stem)
            if image is None or (split == "train" and label is None):
                problems.append(f"cspineseg {row['series_submitter_id']}: {'image' if image is None else 'mask'} not found")
                continue
            protocol = "cspineseg-expert" if row["provenance"] == "expert" else "cspineseg-silver"
            cases.append(Case("cspineseg", row["series_submitter_id"], f"patient:{row['patient_id']}", image,
                              label if split == "train" else None, protocol if split == "train" else None, split,
                              "cspineseg-test" if split == "test" else "", image_stem, row["provenance"]))
    return cases, problems


def site_of(subject: str) -> str:
    """spine-generic's scanner, from its subject ID: sub-amu01 -> amu. participants.tsv's institution_id is the
    site where the table has one (it joins mniPilot and mniS into mni: 43 sites)."""

    return re.sub(r"\d+$", "", subject.removeprefix("sub-")) or subject


def read_participants(root: Path) -> list[dict[str, str]]:
    import csv

    path = root / "participants.tsv"
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def site_groups(rows: list[dict[str, str]]) -> dict[str, tuple[str, str]]:
    """spine-generic subject -> (fold group, vendor stratum).

    Some people were scanned on several scanners, each its own site, under different subject IDs (Tokyo-01 is
    sub-tokyo750w01, sub-tokyoIngenia01 and sub-tokyoSkyra01). Rows with the same sex, age, height and weight are
    taken as one person, and the sites they join form one group, so no person is on both sides of a fold. A chance
    match between two people only merges two sites into one fold. On data-multi-subject@1c7f204 this turns 43 sites
    into 36 groups."""

    site = {r["participant_id"]: r.get("institution_id") or site_of(r["participant_id"]) for r in rows}
    parent = {s: s for s in site.values()}

    def root_of(s: str) -> str:
        while parent[s] != s:
            parent[s] = parent[parent[s]]
            s = parent[s]
        return s

    first_site: dict[tuple[str, ...], str] = {}
    for r in rows:
        person = tuple((r.get(k) or "").strip() for k in ("sex", "age", "height", "weight"))
        if all(person) and "n/a" not in person:
            other = first_site.setdefault(person, site[r["participant_id"]])
            parent[root_of(site[r["participant_id"]])] = root_of(other)
    members: dict[str, set[str]] = {}
    vendors: dict[str, set[str]] = {}
    for r in rows:
        top = root_of(site[r["participant_id"]])
        members.setdefault(top, set()).add(site[r["participant_id"]])
        vendors.setdefault(top, set()).add((r.get("manufacturer") or "").strip() or "unknown")
    return {subject: ("sites:" + "+".join(sorted(members[root_of(s)])), "+".join(sorted(vendors[root_of(s)])))
            for subject, s in site.items()}


def bids_spine_cases(root: Path, dataset: str, heldout: float = 0.0, by_site: bool = False
                     ) -> tuple[list[Case], list[str]]:
    """whole-spine and spine-generic: each subject's T2w image and its label-spine_dseg mask.

    B is scored on both out of fold, so by default nothing is held out: each subject's validation prediction
    comes from the fold model that never saw the subject. heldout keeps that fraction of subjects, picked by a
    hash of the ID, out of training altogether. by_site (spine-generic) groups the folds by site, joining sites
    that share a person (site_groups), and balances the folds over scanner vendors."""

    groups = site_groups(read_participants(root)) if by_site else {}
    cases, problems = [], []
    for subject_dir in sorted(p for p in root.glob("sub-*") if p.is_dir()):
        subject = subject_dir.name
        image = existing_nifti(subject_dir / "anat" / f"{subject}_T2w.nii.gz")
        label = existing_nifti(root / "derivatives" / "labels" / subject / "anat" / f"{subject}_T2w_label-spine_dseg.nii.gz")
        if image is None or label is None:
            problems.append(f"{dataset} {subject}: no {'T2w image' if image is None else 'T2w spine labels'}")
            continue
        test = fraction(f"heldout:{dataset}:{subject}") < heldout
        group, stratum = groups.get(subject, (f"sites:{site_of(subject)}", "")) if by_site else (f"subject:{subject}", "")
        cases.append(Case(dataset, subject, group, image, label, None if test else dataset,
                          "test" if test else "train", f"{dataset}-heldout" if test else "", stratum=stratum))
    return cases, problems


def spider_folder(root: Path, name: str) -> Path:
    """SPIDER's zips hold images/ and masks/ folders, so Kaggle's unpacked copy has images/images and masks/masks."""

    folder = root / name
    return folder / name if (folder / name).is_dir() else folder


def spider_cases(root: Path, series: tuple[str, ...] = ("t2",)) -> tuple[list[Case], list[str]]:
    """SPIDER's public studies of the given series (t1, t2, t2_SPACE), grouped by patient."""

    images, masks = spider_folder(root, "images"), spider_folder(root, "masks")
    cases, problems = [], []
    for mask in sorted(masks.glob("*.mha")):
        scan = mask.stem
        patient, _, kind = scan.partition("_")
        if kind not in series:
            continue
        image = images / f"{scan}.mha"
        if not image.is_file():
            problems.append(f"spider {scan}: no image")
            continue
        cases.append(Case("spider", scan, f"patient:{patient}", image, mask, "spider"))
    return cases, problems


def neck_positions_cases(root: Path) -> list[Case]:
    """The neck-positions set's T2w images, test only: B is scored on its manual disc points."""

    cases = []
    for path in sorted(root.glob("sub-*/ses-*/anat/*_T2w.nii*")):
        name = path.name.split(".nii")[0]
        image = existing_nifti(path.with_name(f"{name}.nii.gz"))
        if image is not None and name not in {c.source_id for c in cases}:
            cases.append(Case("neck-positions", name, f"subject:{name.split('_')[0]}", image, None, None, "test",
                              "neck-positions"))
    return cases


def assign_folds(cases: list[Case], folds: int = 5) -> list[int | None]:
    """Each case's fold (None for test cases). Within each dataset, groups are dealt to the folds stratum by stratum
    (a group's stratum joins its cases'), each in a fixed pseudo-random order and carrying on where the last one
    stopped. So every fold holds about a fifth of every dataset and of every stratum, and no group is split."""

    fold_of: dict[tuple[str, str], int] = {}
    for dataset in sorted({c.dataset for c in cases if c.split == "train"}):
        strata: dict[str, set[str]] = {}
        for c in cases:
            if c.split == "train" and c.dataset == dataset:
                strata.setdefault(c.group, set()).add(c.stratum)
        by_stratum: dict[str, list[str]] = {}
        for group, values in strata.items():
            by_stratum.setdefault("+".join(sorted(values)), []).append(group)
        dealt = 0
        for stratum in sorted(by_stratum):
            for group in sorted(by_stratum[stratum],
                                key=lambda g: hashlib.sha256(f"fold:{dataset}:{g}".encode()).hexdigest()):
                fold_of[(dataset, group)] = dealt % folds
                dealt += 1
    return [fold_of[(c.dataset, c.group)] if c.split == "train" else None for c in cases]


def sampling_weights(case_groups: dict[str, str], power: float = 0.5) -> dict[str, float]:
    """Per-case sampling weights that give each group of cases (a protocol or a dataset) a share of the draws
    proportional to its size to the given power: 0.5 is square-root sampling, 1.0 nnU-Net's uniform draw."""

    counts: dict[str, int] = {}
    for group in case_groups.values():
        counts[group] = counts.get(group, 0) + 1
    return {case: counts[group] ** (power - 1.0) for case, group in case_groups.items()}


def left_right_axis(transpose_forward: list[int]) -> int:
    """The left-right axis of the arrays nnU-Net trains on. Files are written in RAS voxel order (i to the right),
    SimpleITK reads them as (k, j, i), so left-right is axis 2 before nnU-Net's transpose_forward."""

    return list(transpose_forward).index(2)


# ---------------------------------------------------------------------------------------------------------
# Writing the nnU-Net dataset
# ---------------------------------------------------------------------------------------------------------

def load_image(path: Path):
    """A NIfTI or MetaImage (.mha, SPIDER) file as a nibabel image with a RAS affine."""

    import nibabel as nib

    if path.suffix != ".mha":
        return nib.load(str(path))
    import SimpleITK as sitk

    image = sitk.ReadImage(str(path))
    array = sitk.GetArrayFromImage(image)
    if array.ndim != 3:
        raise ValueError(f"{path.name}: expected a 3D image, got shape {array.shape}")
    affine = np.eye(4)
    affine[:3, :3] = np.asarray(image.GetDirection(), dtype=float).reshape(3, 3) * np.asarray(image.GetSpacing())
    affine[:3, 3] = image.GetOrigin()
    affine = np.diag([-1.0, -1.0, 1.0, 1.0]) @ affine  # ITK's LPS to NIfTI's RAS
    return nib.Nifti1Image(np.ascontiguousarray(array.transpose(2, 1, 0)), affine)


def _volume(image) -> np.ndarray:
    data = np.asanyarray(image.dataobj)
    if data.ndim == 4 and data.shape[3] == 1:
        data = data[..., 0]
    if data.ndim != 3:
        raise ValueError(f"expected a 3D volume, got shape {data.shape}")
    return data


def to_ras(image, label=None) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """The image, and its label on the same grid, in RAS voxel order: nibabel's closest canonical orientation,
    which only swaps and flips axes, so no voxel is resampled. Returns (image, label, affine)."""

    import nibabel as nib

    transform = nib.orientations.ornt_transform(nib.orientations.io_orientation(image.affine),
                                                nib.orientations.axcodes2ornt("RAS"))
    data = _volume(image)
    affine = image.affine @ nib.orientations.inv_ornt_aff(transform, data.shape)
    oriented = nib.orientations.apply_orientation(data, transform)
    labels = None if label is None else nib.orientations.apply_orientation(_volume(label), transform)
    return np.ascontiguousarray(oriented), None if labels is None else np.ascontiguousarray(labels), affine


def save_nifti(array: np.ndarray, affine: np.ndarray, path: Path) -> None:
    import nibabel as nib

    image = nib.Nifti1Image(array, affine)
    image.set_qform(affine, code=1)  # both forms, so every reader, nnU-Net's SimpleITK included, sees one grid
    image.set_sform(affine, code=1)
    image.set_data_dtype(array.dtype)
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(image, str(path))


def region_ids(ids: list[LabelID], protocols: dict[str, Protocol] | None = None) -> dict[str, dict[str, int]]:
    """For each CSpineSeg protocol, the label IDs cspineseg_regions needs: body, disc and each of REGIONS."""

    protocols = PROTOCOLS if protocols is None else protocols
    id_of = {i.name: i.id for i in ids}
    return {name: {label: id_of[f"{name}:{label}"] for label in ("body", "disc", *REGIONS)}
            for name, protocol in protocols.items() if protocol.dataset == "cspineseg"}


def cspineseg_regions(values: np.ndarray, affine: np.ndarray, ids: dict[str, int], top_mm: float = TOP_MM,
                      bottom_mm: float = BOTTOM_MM) -> np.ndarray:
    """A CSpineSeg exam's label IDs with its background split by height (the module docstring): ids maps
    "body", "disc" and each of REGIONS to the protocol's label ID. Height is the world superior coordinate, so it
    does not depend on the voxel order. An exam with no body or disc keeps no rule: its background becomes
    "background bottom", the most permissive."""

    from .labelmaps import world_axis

    values = np.asarray(values).copy()
    background = values == ids["background"]
    foreground = (values == ids["body"]) | (values == ids["disc"])
    if not foreground.any():
        values[background] = ids["background bottom"]
        return values
    height = np.broadcast_to(world_axis(values.shape, affine, 2), values.shape)
    top, bottom = float(height[foreground].max()), float(height[foreground].min())
    values[background & (height > top)] = ids["background above"]
    values[background & (height <= top) & (height > top - top_mm)] = ids["background top"]
    values[background & (height < bottom + bottom_mm)] = ids["background bottom"]
    return values


def level_ids(ids: list[LabelID], protocol: str = "cspineseg-expert") -> dict[str, int]:
    """The protocol's body and disc label IDs, plain and per level, by label: what tss_levels writes."""

    prefix = f"{protocol}:"
    return {i.name.removeprefix(prefix): i.id for i in ids
            if i.name.startswith(prefix) and i.name.removeprefix(prefix).split(" ", 1)[0] in ("body", "disc")}


def tss_levels(values: np.ndarray, tss: np.ndarray, affine: np.ndarray, ids: dict[str, int], coverage: float = 0.5,
               purity: float = 0.9, min_voxels: int = 50, spill: float = 0.25) -> tuple[np.ndarray, str | None]:
    """One CSpineSeg expert exam's body and disc pieces named with TotalSpineSeg's levels, on the same grid, when
    the exam is consistent (a supervisor's review, 2026-11-16); else the labels unchanged and why not. Consistent:
    - every piece of at least min_voxels is mostly TotalSpineSeg's structure of the same kind (coverage);
    - a disc piece holds one level, with at least purity of it;
    - a body piece holds one body per level, as CSpineSeg's masks often join neighbouring bodies into one piece:
      each level that holds at least `spill` of the piece's largest level is one of its bodies, and the piece is
      cut between them, each voxel going to the nearest; the smaller levels are spill and join the nearest body.
      Its bodies hold at least purity of it together, their levels are contiguous, and CSpineSeg's own disc of
      each level between two of them is there, so the cut follows an annotated disc, not a split in one body;
    - the levels lie in CSpineSeg's range, C2 to T8 (bodies) or C2-C3 to T8-T9 (discs), and no body reaches below
      it, even as spill: an exam whose masks reach further, such as the one that reaches T10, stays level-agnostic;
    - each kind's levels are contiguous and run head to foot; pieces share a level only at the same height, as
      halves of one body do;
    - each disc lies between its two bodies.
    Smaller pieces keep the plain label."""

    from scipy import ndimage

    from .labelmaps import TOTALSPINESEG, world_axis

    height = np.broadcast_to(world_axis(values.shape, affine, 2), values.shape)
    spacing = np.linalg.norm(np.asarray(affine, dtype=np.float64)[:3, :3], axis=0)
    structure = ndimage.generate_binary_structure(3, 1)
    plan, cuts = [], []

    def below(level: str) -> bool:  # a vertebra below CSpineSeg's range, such as T10, L6 or the sacrum
        return level not in VERTEBRAE or VERTEBRAE.index(level) > VERTEBRAE.index(CSPINESEG_LAST)

    for kind, label, names in (("vertebra", "body", CSPINESEG_BODIES), ("disc", "disc", CSPINESEG_DISCS)):
        named = {v: s.level for v, s in TOTALSPINESEG.labels.items() if s.kind == kind and s.level}
        pieces, count = ndimage.label(values == ids[label], structure=structure)
        sizes = np.bincount(pieces.ravel(), minlength=count + 1)
        for piece, box in enumerate(ndimage.find_objects(pieces), start=1):
            if box is None or sizes[piece] < min_voxels:
                continue
            inside, local = pieces[box] == piece, tss[box]
            hits = local[inside]
            hits = hits[np.isin(hits, list(named))]
            if hits.size < coverage * sizes[piece]:
                return values, f"a {label} mostly outside TotalSpineSeg's {kind}s"
            found, counts = np.unique(hits, return_counts=True)
            if label == "disc":
                bodies = [int(found[np.argmax(counts)])]
            else:
                bodies = [int(v) for v, c in zip(found, counts) if c >= max(spill * counts.max(), min_voxels)]
            if counts[np.isin(found, bodies)].sum() < purity * hits.size:
                return values, f"a {label} across two levels"
            if any(named[v] not in names for v in bodies):
                return values, f"a {label} outside C2 to {CSPINESEG_LAST}"
            if label == "body" and any(c >= min_voxels and below(named[int(v)]) for v, c in zip(found, counts)):
                return values, f"a body reaching below {CSPINESEG_LAST}"
            index = sorted(names.index(named[v]) for v in bodies)
            if index != list(range(index[0], index[0] + len(index))):
                return values, "a body across levels not contiguous"
            cuts += [f"{names[i]}-{names[i + 1]}" for i in index[:-1]]
            if len(bodies) == 1:
                parts = {bodies[0]: inside}
            else:  # cut the piece between its bodies: each voxel to the nearest voxel of one of them
                seed = np.zeros(inside.shape, dtype=np.int64)
                for k, v in enumerate(bodies, start=1):
                    seed[inside & (local == v)] = k
                _, nearest = ndimage.distance_transform_edt(seed == 0, sampling=spacing, return_indices=True)
                cut = seed[tuple(nearest)]
                parts = {v: inside & (cut == k) for k, v in enumerate(bodies, start=1)}
            for v, part in parts.items():
                h = height[box][part]
                plan.append((box, part, label, named[v], float(h.max()), float(h.min()), float(h.mean())))
    if not any(p[2] == "body" for p in plan):
        return values, "no body"
    if not set(cuts) <= {p[3] for p in plan if p[2] == "disc"}:
        return values, "a body piece across levels with no disc between them"
    for label, order in (("body", VERTEBRAE), ("disc", DISCS)):
        mine = sorted((p for p in plan if p[2] == label), key=lambda p: -p[6])  # head first
        index = [order.index(p[3]) for p in mine]
        if index and sorted(set(index)) != list(range(min(index), max(index) + 1)):
            return values, f"{label} levels not contiguous"
        for (*_, a, a_top, a_bottom, _), (*_, b, b_top, b_bottom, _) in zip(mine, mine[1:]):
            if order.index(b) < order.index(a):
                return values, f"{label} levels out of head-to-foot order"
            if b == a and not (b_top >= a_bottom and a_top >= b_bottom):
                return values, f"one {label} level at two heights"
    bodies_at: dict[str, list[float]] = {}
    for *_, label, level, _, _, mean in plan:
        if label == "body":
            bodies_at.setdefault(level, []).append(mean)
    for *_, label, level, _, _, mean in plan:
        if label == "disc":
            upper, lower = level.split("-")
            if (upper in bodies_at and mean >= min(bodies_at[upper])) or (lower in bodies_at and mean <= max(bodies_at[lower])):
                return values, "a disc not between its bodies"
    out = np.asarray(values).copy()
    for box, part, label, level, *_ in plan:
        out[box][part] = ids[f"{label} {level}"]
    return out, None


def discs_head_first(disc: np.ndarray, height: np.ndarray, min_voxels: int = 50) -> list[tuple[float, float]]:
    """A mask's discs, head first, as (top, bottom) heights in mm: its disc pieces of min_voxels or more, where
    pieces that share at least half the height span of the smaller are pieces of one disc, as when the annotation
    leaves a slice out. Adjacent discs share less, even tilted."""

    from scipy import ndimage

    pieces, count = ndimage.label(disc, structure=ndimage.generate_binary_structure(3, 1))
    sizes = np.bincount(pieces.ravel(), minlength=count + 1)
    spans = []
    for piece, box in enumerate(ndimage.find_objects(pieces), start=1):
        if box is None or sizes[piece] < min_voxels:
            continue
        h = height[box][pieces[box] == piece]
        spans.append((float(h.max()), float(h.min())))
    discs: list[list[float]] = []
    for top, bottom in sorted(spans, key=lambda span: -span[0]):
        if discs:
            shared = min(discs[-1][0], top) - max(discs[-1][1], bottom)
            if shared >= 0.5 * max(min(discs[-1][0] - discs[-1][1], top - bottom), 1e-6):
                discs[-1][1] = min(discs[-1][1], bottom)
                continue
        discs.append([top, bottom])
    return [(top, bottom) for top, bottom in discs]


def beyond_cspineseg_range(labels: np.ndarray, affine: np.ndarray, mass: int = 200, margin_mm: float = 2.0) -> bool:
    """Whether a CSpineSeg mask (1 body, 2 disc, in RAS voxel order) reaches below CSpineSeg's level range in B,
    C2 to T8, where B's labels cannot state it truthfully: counted head first from C2-C3, where CSpineSeg's
    annotation starts, more discs than the range holds (14, to T8-T9), or, with exactly 14, `mass` body voxels or
    more lying margin_mm or more under the last one, as T9's body does. Such exams are set aside from B's training (a supervisor's
    review, 2026-11-17: the exam that reaches T10 is one)."""

    from .labelmaps import world_axis

    labels = np.rint(np.asarray(labels)).astype(np.int16)
    height = np.broadcast_to(world_axis(labels.shape, affine, 2), labels.shape)
    discs = discs_head_first(labels == 2, height)
    if len(discs) > len(CSPINESEG_DISCS):
        return True
    if len(discs) == len(CSPINESEG_DISCS):
        return int((height[labels == 1] < discs[-1][1] - margin_mm).sum()) >= mass
    return False


def write_case(case: Case, case_id: str, folder: Path, table: dict[int, int] | None, naive: bool = False,
               regions: dict[str, int] | None = None, levels: Path | None = None,
               levels_ids: dict[str, int] | None = None) -> tuple[str | None, str | None, str | None]:
    """Write one case in RAS voxel order. Returns (why it could not be written or None, the outcome of
    TotalSpineSeg's levels or None, why it is set aside or None). Training labels become label IDs (naive:
    baseline 4's single classes, as IDs of NAIVE_PROTOCOLS); a test case's label keeps its own values, for scoring.
    With levels, TotalSpineSeg's output for the exam, a CSpineSeg expert exam's pieces take its levels where they
    are consistent (tss_levels). A CSpineSeg training exam whose mask reaches below CSpineSeg's level range
    (beyond_cspineseg_range) is set aside: nothing of it is written."""

    from .nnunet import same_grid

    image = load_image(case.image)
    label = load_image(case.label) if case.label is not None else None
    if label is not None:
        if image.shape[:3] != label.shape[:3]:
            return f"shape {image.shape[:3]} vs {label.shape[:3]}", None, None
        if not same_grid(image.affine, label.affine, image.shape[:3]):
            return "the label's header puts it off the image's grid", None, None
    data, labels, affine = to_ras(image, label)
    if case.split == "train" and case.dataset == "cspineseg" and labels is not None \
            and beyond_cspineseg_range(labels, affine):
        return None, None, f"a mask reaching below {CSPINESEG_LAST}"
    outcome = None
    if not np.issubdtype(data.dtype, np.integer):
        data = data.astype(np.float32)
    split = "Tr" if case.split == "train" else "Ts"
    save_nifti(data, affine, folder / f"images{split}" / f"{case_id}_0000.nii.gz")
    if labels is not None:
        if case.split == "train" and naive:
            from .baselines import naive_classes

            fine = naive_classes(labels, affine, case.protocol)
            values = np.where(fine >= 0, fine + 2, UNKNOWN).astype(np.uint8)  # NAIVE IDs: 2 + class
        elif case.split == "train":
            values = to_label_ids(labels, table)
            if regions is not None:
                values = cspineseg_regions(values, affine, regions)
            if levels is not None and levels_ids is not None:
                tss_image = load_image(levels)
                if tss_image.shape[:3] != image.shape[:3] or not same_grid(image.affine, tss_image.affine, image.shape[:3]):
                    outcome = "TotalSpineSeg's output on another grid"
                else:
                    _, tss, _ = to_ras(image, tss_image)
                    values, reason = tss_levels(values, np.rint(tss).astype(np.int64), affine, levels_ids)
                    outcome = reason or "levels"
        else:
            values = np.rint(np.asarray(labels, dtype=np.float64)).astype(np.int16)
        save_nifti(values, affine, folder / f"labels{split}" / f"{case_id}.nii.gz")
    return None, outcome, None


def _write_job(job: tuple) -> tuple[str | None, str | None, str | None]:
    try:
        return write_case(*job)
    except Exception as error:  # one unreadable file should not stop the other 1,700
        return f"{type(error).__name__}: {error}", None, None


def write_b_dataset(cases: list[Case], out_root: Path, dataset_id: int = 201, name: str | None = None,
                    folds: int = 5, workers: int = 1, protocols: dict[str, Protocol] | None = None,
                    naive: bool = False, levels_dir: Path | None = None) -> dict:
    """Write DatasetNNN_<name> under out_root (nnU-Net's nnUNet_raw) and return a summary. Training cases go to
    imagesTr and labelsTr with label IDs, test cases to imagesTs (and labelsTs, with their own values, when they
    have labels). Also writes label_sets.json, splits_final.json (copy both into the preprocessed folder) and
    case_id_mapping.json (patient-level; keep it with the data). naive writes baseline 4 instead: the same cases
    and folds, every label forced onto one class (baselines.naive_classes), under one protocol.

    A CSpineSeg training exam whose mask reaches below CSpineSeg's level range is set aside (write_case): its
    mapping entry has split "excluded" and the reason, and nothing of it is written. Folds are dealt before that,
    over every case written or set aside, so setting an exam aside moves no other case's fold or case ID."""

    protocols = PROTOCOLS if protocols is None else protocols
    unknown = sorted({c.protocol for c in cases if c.protocol and c.protocol not in protocols})
    if unknown:
        raise SystemExit(f"Cases name protocols that do not exist: {unknown}")
    id_protocols = NAIVE_PROTOCOLS if naive else protocols
    name = name or ("SpineNaive" if naive else B_DATASET_NAME)
    ids = label_ids(id_protocols)
    tables = {p: value_table(protocol, ids) for p, protocol in protocols.items()} if not naive else {}
    folder = out_root / f"Dataset{dataset_id:03d}_{name}"
    cases = sorted(cases, key=lambda c: (c.split != "train", c.dataset, c.source_id))
    case_ids = [f"B_{n + 1:04d}" for n in range(len(cases))]
    regions = {} if naive else region_ids(ids, protocols)
    expert_levels = level_ids(ids) if levels_dir is not None and not naive else None

    def levels_of(c: Case) -> Path | None:
        if expert_levels is None or c.protocol != "cspineseg-expert" or c.split != "train":
            return None
        return existing_nifti(Path(levels_dir) / f"{c.output_name or c.source_id}.nii.gz")  # None: stays level-agnostic

    jobs = [(c, case_id, folder, tables.get(c.protocol), naive, regions.get(c.protocol), levels_of(c),
             expert_levels) for c, case_id in zip(cases, case_ids)]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            outcomes = list(pool.map(_write_job, jobs, chunksize=4))
    else:
        outcomes = [_write_job(job) for job in jobs]
    level_outcomes = [levels for _, levels, _ in outcomes]
    excluded = [aside for _, _, aside in outcomes]
    outcomes = [problem for problem, _, _ in outcomes]
    problems = [f"{c.dataset} {c.source_id}: {outcome}" for c, outcome in zip(cases, outcomes) if outcome]
    written = [(c, case_id, aside) for c, case_id, outcome, aside in zip(cases, case_ids, outcomes, excluded)
               if not outcome]
    fold_of = assign_folds([c for c, _, _ in written], folds)  # set-aside exams included: no other fold moves
    mapping = [{"case_id": case_id, "dataset": c.dataset, "source_id": c.source_id, "group": c.group,
                "stratum": c.stratum, "protocol": c.protocol or "", "split": "excluded" if aside else c.split,
                "test_set": c.test_set, "fold": fold, "output_name": c.output_name or c.source_id,
                **({"exclusion": aside} if aside else {})}
               for (c, case_id, aside), fold in zip(written, fold_of)]
    training = [m for m in mapping if m["split"] == "train"]
    splits = [{"train": [m["case_id"] for m in training if m["fold"] != f],
               "val": [m["case_id"] for m in training if m["fold"] == f]} for f in range(folds)]
    labels = {"background": OUTSIDE, **{i.name: i.id for i in ids[1:]}}
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "dataset.json").write_text(json.dumps({
        "channel_names": {"0": "T2"}, "labels": labels, "numTraining": len(training), "file_ending": ".nii.gz",
        "name": name, "description": ("Baseline 4, naive pooling: " if naive else "B: ") +
                                     "CSpineSeg, whole-spine, spine-generic and SPIDER, labels as label IDs "
                                     "(label_sets.json); test = CSpineSeg's 76 test exams and held-out sets",
        "licence": "Mixed; CSpineSeg is under the MIDRC Data Use Agreement: do not redistribute",
    }, indent=2) + "\n", encoding="utf-8")
    for file, agnostic in (("label_sets.json", False), ("label_sets_agnostic.json", True)):
        (folder / file).write_text(json.dumps(label_sets(
            ids, id_protocols, {m["case_id"]: m["dataset"] for m in training},
            {m["case_id"]: "naive" if naive else m["protocol"] for m in training}, agnostic=agnostic),
            indent=2) + "\n", encoding="utf-8")
    (folder / "splits_final.json").write_text(json.dumps(splits, indent=2) + "\n", encoding="utf-8")
    (folder / "case_id_mapping.json").write_text(json.dumps(mapping, indent=2) + "\n", encoding="utf-8")
    count: dict[str, int] = {}
    for m in mapping:
        key = f"{m['dataset']} {m['split']}"
        count[key] = count.get(key, 0) + 1
    summary = {"dataset": folder.name, "training": len(training), "test": sum(m["split"] == "test" for m in mapping),
               "cases": dict(sorted(count.items())), "label_ids": len(ids), "not_written": len(problems),
               "problems": problems}
    aside: dict[str, int] = {}
    for m in mapping:
        if m["split"] == "excluded":
            key = f"{m['protocol']}: {m['exclusion']}"
            aside[key] = aside.get(key, 0) + 1
    summary["set aside"] = dict(sorted(aside.items()))
    if expert_levels is not None:
        tally: dict[str, int] = {}
        for c, outcome, problem, why in zip(cases, level_outcomes, outcomes, excluded):
            if c.protocol == "cspineseg-expert" and c.split == "train" and not problem and not why:
                key = outcome or "no TotalSpineSeg output"
                tally[key] = tally.get(key, 0) + 1
        summary["TotalSpineSeg levels"] = dict(sorted(tally.items()))
    return summary


# ---------------------------------------------------------------------------------------------------------
# Reading B's output back through each protocol
# ---------------------------------------------------------------------------------------------------------

def membership(sets: dict) -> np.ndarray:
    """label ID x fine class -> whether the label may stand for the class, from label_sets.json."""

    ids = sorted(sets["ids"], key=lambda i: i["id"])
    table = np.zeros((len(ids), len(sets["fine_classes"])), dtype=bool)
    for entry in ids:
        table[entry["id"], entry["fine"]] = True
    return table


def marginal_dice(prediction: np.ndarray, target: np.ndarray, sets: dict) -> dict[str, float]:
    """Dice of each label in target, reading B's prediction (fine classes) through the label's set. A voxel of
    another label counts as a false positive only when its own label rules the predicted class out, so B is not
    penalised for an unlabelled T3 body below a CSpineSeg exam's annotated range. Background labels are left out.
    CSpineSeg's per-level bodies and discs count in their plain label's Dice (label_sets.json's "group"): a voxel
    of "body C5" is a true positive only as body_C5, and the result keeps the plain label's name."""

    member = membership(sets)
    prediction, target = np.asarray(prediction, dtype=np.int64), np.asarray(target, dtype=np.int64)
    allowed = member[target, prediction]
    names = {entry["id"]: entry["name"] for entry in sets["ids"]}
    groups: dict[int, list[int]] = {}  # a per-level CSpineSeg label counts in its plain label's Dice
    for entry in sets["ids"]:
        if entry["protocol"] is not None and not entry["background"]:
            groups.setdefault(entry.get("group", entry["id"]), []).append(entry["id"])
    result = {}
    for head, members in groups.items():
        own = np.isin(target, members)
        if not own.any():
            continue
        classes = member[members].any(0)  # the group's classes
        tp = int((allowed & own).sum())  # on the group's voxels, inside each voxel's own set
        fn = int((~allowed & own).sum())
        fp = int((classes[prediction] & ~own & ~allowed).sum())
        result[names[head]] = 2 * tp / (2 * tp + fp + fn)
    return result


def validation_summary(predictions: Path, references: Path, sets: dict) -> dict:
    """Mean marginal Dice per label and per protocol over nnU-Net's exported validation cases."""

    import nibabel as nib

    per_label: dict[str, list[float]] = {}
    cases = 0
    for path in sorted(predictions.glob("*.nii.gz")):
        reference = references / path.name
        if not reference.is_file():
            continue
        dice = marginal_dice(np.asarray(nib.load(str(path)).dataobj), np.asarray(nib.load(str(reference)).dataobj), sets)
        for label, value in dice.items():
            per_label.setdefault(label, []).append(value)
        cases += 1
    labels = {label: float(np.mean(values)) for label, values in sorted(per_label.items())}
    protocols: dict[str, list[float]] = {}
    for label, value in labels.items():
        protocols.setdefault(label.split(":", 1)[0], []).append(value)
    means = {p: float(np.mean(v)) for p, v in sorted(protocols.items())}
    return {"cases": cases, "for_selection": {p: means[p] for p in SELECTION_PROTOCOLS if p in means},
            "protocols": means, "labels": labels,
            "note": "Judge model choices on for_selection only; spine-generic is a test (plan, Section 5.3)"}
