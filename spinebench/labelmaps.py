"""Label maps of the tools and datasets, read into one vocabulary of structures (Sections 5.2 and 5.3).

A structure is a kind and, where the protocol names one, a level:
- body: a vertebral body only, CSpineSeg's protocol;
- vertebra: a whole vertebra, body and posterior elements together;
- posterior: the posterior elements only;
- disc, canal, cord.

Each map cites the file its values come from. Values a map does not list count as background.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .levels import DISCS, VERTEBRAE, bodies_from, vertebra_rank

BONE = ("body", "vertebra")


@dataclass(frozen=True)
class Structure:
    kind: str
    level: str | None = None


@dataclass(frozen=True)
class LabelMap:
    name: str
    labels: dict[int, Structure]
    source: str
    relative_levels: bool = False  # level IDs count from the bottom of the image, not from C1 (SPIDER)

    def values(self, kinds: tuple[str, ...]) -> list[int]:
        return sorted(v for v, s in self.labels.items() if s.kind in kinds)

    def has_levels(self) -> bool:
        return not self.relative_levels and any(s.level for s in self.labels.values())

    def mask(self, labels: np.ndarray, kinds: tuple[str, ...]) -> np.ndarray:
        return np.isin(labels, self.values(kinds))


CSPINESEG = LabelMap(
    "cspineseg",
    {1: Structure("body"), 2: Structure("disc")},
    "CSpineSeg descriptor (Zhou et al., Sci Data 2025): 1 vertebral body, 2 intervertebral disc",
)


def world_axis(shape: tuple[int, ...], affine: np.ndarray, axis: int) -> np.ndarray:
    """World coordinate along RAS axis 0 (R), 1 (A) or 2 (S) of every voxel, in mm."""

    i, j, k = np.ogrid[:shape[0], :shape[1], :shape[2]]
    row = np.asarray(affine, dtype=float)[axis]
    return row[0] * i + row[1] * j + row[2] * k + row[3]


def body_from_vertebrae(vertebrae: np.ndarray, canal: np.ndarray, affine: np.ndarray,
                        margin_mm: float = 0.0, bin_mm: float = 1.0) -> np.ndarray:
    """The vertebral bodies of a whole-vertebra mask: the bone anterior to the canal's front wall plus
    margin_mm. The wall's position is taken per 1 mm band along the superior axis and interpolated where the
    canal is missing. Fix margin_mm on development exams before any test score is read (Section 5.2)."""

    if not canal.any() or not vertebrae.any():
        return np.zeros_like(vertebrae, dtype=bool)
    anterior = world_axis(vertebrae.shape, affine, 1)
    superior = world_axis(vertebrae.shape, affine, 2)
    anterior, superior = np.broadcast_to(anterior, vertebrae.shape), np.broadcast_to(superior, vertebrae.shape)
    bands = np.floor(superior[canal] / bin_mm).astype(int)
    order = np.argsort(bands)
    bands, front = bands[order], anterior[canal][order]
    unique, starts = np.unique(bands, return_index=True)
    wall = np.maximum.reduceat(front, starts)
    bone_bands = np.floor(superior[vertebrae] / bin_mm)
    limit = np.interp(bone_bands, unique.astype(float), wall)
    body = np.zeros(vertebrae.shape, dtype=bool)
    body[vertebrae] = anterior[vertebrae] > limit + margin_mm
    return body


def to_cspineseg(labels: np.ndarray, labelmap: LabelMap, affine: np.ndarray | None = None,
                 vertebra_rule: str = "canal", margin_mm: float = 0.0, canal: np.ndarray | None = None) -> np.ndarray:
    """A tool's labels in CSpineSeg's protocol: 1 vertebral body, 2 disc, 0 everything else.

    Whole-vertebra labels need a rule: "canal" keeps the bone anterior to the canal, taken from the tool's own
    canal and cord labels or from the canal mask passed in (for tools with neither); "whole" counts the whole
    vertebra as body, for a descriptive score only."""

    out = np.zeros(labels.shape, dtype=np.uint8)
    out[labelmap.mask(labels, ("body",))] = 1
    vertebrae = labelmap.mask(labels, ("vertebra",))
    if vertebrae.any():
        if vertebra_rule == "whole":
            out[vertebrae] = 1
        elif vertebra_rule == "canal":
            canal = labelmap.mask(labels, ("canal", "cord")) if canal is None else canal.astype(bool)
            if not canal.any():
                raise ValueError(f"{labelmap.name}: the canal rule needs a canal or cord label, or a canal mask")
            if affine is None:
                raise ValueError("the canal rule needs the image affine")
            out[body_from_vertebrae(vertebrae, canal, affine, margin_mm)] = 1
        else:
            raise ValueError(f"Unknown vertebra rule: {vertebra_rule!r}")
    out[labelmap.mask(labels, ("disc",))] = 2
    return out


def assign_levels_top_down(cspine: np.ndarray, affine: np.ndarray, first_body: str = "C2",
                           min_voxels: int = 20) -> tuple[np.ndarray, LabelMap]:
    """Level names for a level-less body/disc mask, counted down from first_body.

    Bodies (1) are ordered by the superior coordinate of their centres and named C2, C3, ...; each disc (2)
    takes the names of the bodies directly above and below it. A fused block counts as one body, so the
    levels below it shift, as they would for any counting rule. Components smaller than min_voxels are
    dropped. Returns a label array (bodies 1..n, discs 101..) and its map."""

    structure = ndimage.generate_binary_structure(3, 1)
    superior = np.broadcast_to(world_axis(cspine.shape, affine, 2), cspine.shape)
    found: dict[int, list[tuple[float, np.ndarray]]] = {}
    for value in (1, 2):
        components, count = ndimage.label(cspine == value, structure=structure)
        found[value] = []
        for component in range(1, count + 1):
            mask = components == component
            if int(mask.sum()) >= min_voxels:
                found[value].append((float(superior[mask].mean()), mask))
    bodies = sorted(found[1], key=lambda item: -item[0])
    names = bodies_from(first_body, min(len(bodies), len(VERTEBRAE) - VERTEBRAE.index(first_body)))
    out = np.zeros(cspine.shape, dtype=np.uint16)
    entries: dict[int, Structure] = {}
    for value, (name, (_, mask)) in enumerate(zip(names, bodies), start=1):
        out[mask] = value
        entries[value] = Structure("body", name)
    heights = [height for height, _ in bodies[: len(names)]]
    for value, (height, mask) in enumerate(sorted(found[2], key=lambda item: -item[0]), start=101):
        above = [n for n, h in zip(names, heights) if h > height]
        below = [n for n, h in zip(names, heights) if h < height]
        if above:
            upper = above[-1]
            lower_index = VERTEBRAE.index(upper) + 1
            name = f"{upper}-{VERTEBRAE[lower_index]}" if lower_index < len(VERTEBRAE) else None
        elif below and vertebra_rank(below[0]) > 1:
            name = f"{VERTEBRAE[VERTEBRAE.index(below[0]) - 1]}-{below[0]}"
        else:
            name = None
        out[mask] = value
        entries[value] = Structure("disc", name if name in DISCS else None)
    return out, LabelMap(f"top-down from {first_body}", entries, "assign_levels_top_down")



# ---------------------------------------------------------------------------------------------------------
# Tool and dataset maps. Values were read from each tool's code at the pinned version (checked 2026-10-30);
# docs/tool_training_data.md has the version pins.
# ---------------------------------------------------------------------------------------------------------

def _named(kind: str, values: dict[int, str]) -> dict[int, Structure]:
    return {value: Structure(kind, name) for value, name in values.items()}


def _run(first_value: int, names: list[str]) -> dict[int, str]:
    return {first_value + i: name for i, name in enumerate(names)}


_C = [f"C{i}" for i in range(1, 8)]
_T = [f"T{i}" for i in range(1, 13)]
_L = [f"L{i}" for i in range(1, 6)]

# TotalSpineSeg step-2 output, the same in r20251124, 20260429 (inside SCT 7.3, with -label-vert 1) and
# r20260730: resources/labels_maps/tss_map.json and the iterative labelling in inference.py, which can also
# write L6 (46) and an L5-L6 disc (96). 100 is the lumbosacral disc, whatever the last lumbar vertebra is.
TOTALSPINESEG = LabelMap(
    "totalspineseg",
    {1: Structure("cord"), 2: Structure("canal"),
     **_named("vertebra", {**_run(11, _C), **_run(21, _T), **_run(41, [*_L, "L6"]), 50: "S1"}),
     **_named("disc", {**_run(63, ["C2-C3", "C3-C4", "C4-C5", "C5-C6", "C6-C7"]),
                       **_run(71, ["C7-T1", *[f"T{i}-T{i + 1}" for i in range(1, 12)]]),
                       **_run(91, ["T12-L1", "L1-L2", "L2-L3", "L3-L4", "L4-L5", "L5-L6"]), 100: "L5-S1"})},
    "github.com/neuropoly/totalspineseg@be78ad4 (r20251124) totalspineseg/resources/labels_maps/tss_map.json",
)

# SPINEPS v2.1.3 writes two masks. combine_spineps folds them into these values: 1000 + X is the body of
# vertebra X, 2000 + X its posterior elements, 100 + X the disc below X (as SPINEPS writes it), 60 cord and
# 61 canal. Vertebra IDs are TPTBox's (TPTBox/core/vert_constants.py, identical in 1.0.0 and 1.1.0).
SPINEPS_VERTEBRAE = {**_run(1, _C), **_run(8, _T), 28: "T13", **_run(20, [*_L, "L6"]), 26: "S1"}
SPINEPS_BODY = (49, 50)  # Vertebra_Corpus_border ("actual corpus body") and Vertebra_Corpus
SPINEPS_POSTERIOR = (41, 42, 43, 44, 45, 46, 47, 48)  # arcus, spinous, costal and articular processes
SPINEPS_ENDPLATES = (52, 53)  # vertebral-body endplates; in the instance mask they are 200 + X
SPINEPS_DISCS = {**{100 + x: f"{_C[x - 1]}-{([*_C, 'T1'])[x]}" for x in range(2, 8)},
                  **{107 + i: f"T{i}-T{i + 1}" for i in range(1, 12)}, 119: "T12-L1",
                  **{119 + i: f"L{i}-L{i + 1}" for i in range(1, 5)}, 124: "L5-S1"}
# Discs SPINEPS can write that no level name fits. spineps/phase_post.py (add_ivd_ep_vert_label) numbers each
# disc after the vertebra whose body centre lies just above it, and a disc above every vertebra's centre after
# the top vertebra minus one: with no C1 instance, a disc-labelled piece above C2's body centre becomes 101,
# "below C1", though there is no C1-C2 disc. 125, 126 and 128 follow vertebrae it names L6, S1 and T13. On
# CSpineSeg (2026-11-06) it wrote 101, and endplates 225 and 226 beside vertebrae it named L6 and S1. They score
# as discs without a level: disc voxels for Dice, "no level" at a level point.
SPINEPS_UNNAMED_DISCS = (101, 125, 126, 128)
SPINEPS = LabelMap(
    "spineps",
    {60: Structure("cord"), 61: Structure("canal"),
     **{1000 + x: Structure("body", name) for x, name in SPINEPS_VERTEBRAE.items()},
     **{2000 + x: Structure("posterior", name) for x, name in SPINEPS_VERTEBRAE.items()},
     **_named("disc", SPINEPS_DISCS), **{value: Structure("disc") for value in SPINEPS_UNNAMED_DISCS}},
    "github.com/Hendrik-code/spineps@201f35f (v2.1.3) with TPTBox 1.x core/vert_constants.py; combine_spineps "
    "folds its seg-vert and seg-spine masks into one array. With T13 or L6 present, 119 and 124 name the discs "
    "above them (lumbar only). 101, 125, 126 and 128 are discs without a level.",
)


def combine_spineps(instance: np.ndarray, semantic: np.ndarray, endplates: str = "disc") -> np.ndarray:
    """SPINEPS's instance (seg-vert) and subregion (seg-spine) masks as one array in the SPINEPS map's values.

    Endplates: CSpineSeg's disc label includes the adjacent endplates, so by default SPINEPS's endplates
    (200 + X in the instance mask) join the disc 100 + X they bound; "background" drops them. Fix the choice
    on development exams. On MRI, SPINEPS gives both endplates around disc 100 + X the number 200 + X (the
    FIXME in add_ivd_ep_vert_label), so each joins the disc it touches. Its sacrum (subregion 26) has no body
    subregion, so it counts as background."""

    out = np.zeros(instance.shape, dtype=np.uint16)
    for x in SPINEPS_VERTEBRAE:
        vertebra = instance == x
        if vertebra.any():
            out[vertebra & np.isin(semantic, SPINEPS_BODY)] = 1000 + x
            out[vertebra & np.isin(semantic, SPINEPS_POSTERIOR)] = 2000 + x
    for value in (*SPINEPS_DISCS, *SPINEPS_UNNAMED_DISCS):
        out[instance == value] = value
        if endplates == "disc":
            out[instance == value + 100] = value
        elif endplates != "background":
            raise ValueError(f"Unknown endplates option: {endplates!r}")
    out[semantic == 61] = 61
    out[semantic == 60] = 60
    return out


# TotalSegmentator 2.18.0, totalsegmentator/map_to_binary.py: vertebrae_mr has per-level vertebrae and no
# discs, cord or canal; total_mr has one vertebra class, one disc class and the cord, and no canal.
TOTALSEGMENTATOR_VERTEBRAE_MR = LabelMap(
    "totalsegmentator-vertebrae_mr",
    _named("vertebra", {1: "S1", **_run(2, _L[::-1]), **_run(7, _T[::-1]), **_run(19, _C[::-1])}),
    "github.com/wasserth/TotalSegmentator@184fa47 (v2.18.0) totalsegmentator/map_to_binary.py, vertebrae_mr",
)
TOTALSEGMENTATOR_TOTAL_MR = LabelMap(
    "totalsegmentator-total_mr",
    {18: Structure("vertebra"), 19: Structure("vertebra"), 20: Structure("disc"), 21: Structure("cord")},
    "github.com/wasserth/TotalSegmentator@184fa47 (v2.18.0) totalsegmentator/map_to_binary.py, total_mr "
    "(18 sacrum, 19 vertebrae, 20 intervertebral discs, 21 spinal cord)",
)

# MRSegmentator 2.0.0 (README label table): 25 spine, meaning whole vertebrae, and 26 sacrum; no discs.
MRSEGMENTATOR = LabelMap(
    "mrsegmentator",
    {25: Structure("vertebra"), 26: Structure("vertebra")},
    "github.com/hhaentze/MRSegmentator@8fd7237 (2.0.0) README.md label table",
)

# VIBESegmentator models 99 (sagittal) and 100, code v1.2.0 README: no level IDs.
VIBESEGMENTATOR = LabelMap(
    "vibesegmentator",
    {23: Structure("vertebra"), 52: Structure("cord"), 68: Structure("disc"), 69: Structure("body"),
     70: Structure("posterior"), 71: Structure("canal")},
    "github.com/robert-graf/VIBESegmentator@514377c (v1.2.0) README.md label table (23 sacrum, 52 spinal cord, "
    "68 IVD, 69 vertebra body, 70 posterior elements, 71 spinal canal)",
)

# SPIDER masks (Zenodo 10159290): vertebrae 1, 2, ... and discs 201, 202, ... numbered from the bottom of the
# image, 100 the canal, no sacrum. The numbers are relative, so the map carries no level names.
SPIDER = LabelMap(
    "spider",
    {**{v: Structure("vertebra") for v in range(1, 26)}, 100: Structure("canal"),
     **{v: Structure("disc") for v in range(201, 226)}},
    "spider.grand-challenge.org/data and github.com/DIAGNijmegen/SPIDER-Evaluation@052300b evaluation.py",
    relative_levels=True,
)

# whole-spine (OpenNeuro ds005616) uses the legacy TotalSegMRI r20240220 map: README.md of
# github.com/neuropoly/totalspineseg@0300574. Vertebrae count down from C1 = 41 and discs from C2-C3 = 224.
WHOLE_SPINE = LabelMap(
    "whole-spine",
    {200: Structure("cord"), 201: Structure("canal"), 92: Structure("vertebra", "S1"),
     **_named("vertebra", {41 - i: name for i, name in enumerate([*_C, *_T, *_L])}),
     **_named("disc", {224 - i: name for i, name in enumerate(
         ["C2-C3", "C3-C4", "C4-C5", "C5-C6", "C6-C7", "C7-T1", *[f"T{i}-T{i + 1}" for i in range(1, 12)],
          "T12-L1", "L1-L2", "L2-L3", "L3-L4", "L4-L5", "L5-S1"])})},
    "github.com/neuropoly/totalspineseg@0300574 (r20240220) README.md",
)

# spine-generic's label-spine_dseg files were made by TotalSpineSeg's active-learning pipeline, in its map.
SPINE_GENERIC = LabelMap("spine-generic", TOTALSPINESEG.labels,
                         "data-multi-subject@1c7f204 sidecars: generated by TotalSpineSeg", )

def _b_classes() -> tuple[str, ...]:
    names = ["background", "C1"]  # the atlas has no body, so C1 is one class
    for vertebra in VERTEBRAE[1:]:  # C2 ... S1, each followed by the disc below it
        names += [f"body_{vertebra}", f"posterior_{vertebra}"]
        names += [f"disc_{disc}" for disc in DISCS if disc.startswith(f"{vertebra}-")]
    return tuple(names)


# B's fine label set (plan, Section 5.3), in craniocaudal order: background; C1; then for C2 ... S1 the body, the
# posterior elements and the disc below. spinebench.multidataset reads every training dataset's labels as sets
# of these classes. B writes them as they are, so this map scores B directly.
B_CLASSES = _b_classes()
SPINEBENCH_B = LabelMap(
    "spinebench-b",
    {value: (Structure("posterior", "C1") if name == "C1" else Structure(name.split("_")[0], name.split("_", 1)[1]))
     for value, name in enumerate(B_CLASSES) if name != "background"},
    "spinebench.labelmaps.B_CLASSES: B's own output classes",
)
# Baseline 3 (spinebench.baselines.two_stage): B's classes, plus a body and a disc TotalSpineSeg gave no level.
TWO_STAGE = LabelMap(
    "two-stage",
    {**SPINEBENCH_B.labels, len(B_CLASSES): Structure("body"), len(B_CLASSES) + 1: Structure("disc")},
    "spinebench.baselines.two_stage: B's classes, then a body and a disc without a level",
)

# Maps for the outputs A scores, keyed by the --tool name of python -m spinebench evaluate. Use cspineseg for
# any model in CSpineSeg's protocol, such as the nnU-Net references; spinebench-b for B.
TOOLS: dict[str, LabelMap] = {
    "cspineseg": CSPINESEG,
    "totalspineseg": TOTALSPINESEG,
    "spineps": SPINEPS,
    "totalsegmentator-vertebrae_mr": TOTALSEGMENTATOR_VERTEBRAE_MR,
    "totalsegmentator-total_mr": TOTALSEGMENTATOR_TOTAL_MR,
    "mrsegmentator": MRSEGMENTATOR,
    "vibesegmentator": VIBESEGMENTATOR,
    "spinebench-b": SPINEBENCH_B,
    "two-stage": TWO_STAGE,
}
DATASETS: dict[str, LabelMap] = {"cspineseg": CSPINESEG, "spider": SPIDER, "whole-spine": WHOLE_SPINE,
                                 "spine-generic": SPINE_GENERIC}
