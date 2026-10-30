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
                 vertebra_rule: str = "canal", margin_mm: float = 0.0) -> np.ndarray:
    """A tool's labels in CSpineSeg's protocol: 1 vertebral body, 2 disc, 0 everything else.

    Whole-vertebra labels need a rule: "canal" keeps the bone anterior to the tool's own canal label (see
    body_from_vertebrae); "whole" counts the whole vertebra as body, for a descriptive score only."""

    out = np.zeros(labels.shape, dtype=np.uint8)
    out[labelmap.mask(labels, ("body",))] = 1
    vertebrae = labelmap.mask(labels, ("vertebra",))
    if vertebrae.any():
        if vertebra_rule == "whole":
            out[vertebrae] = 1
        elif vertebra_rule == "canal":
            canal = labelmap.mask(labels, ("canal",))
            if not canal.any():
                raise ValueError(f"{labelmap.name}: the canal rule needs a canal label in the output")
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


# Maps for the tools A runs, keyed by the --tool name of python -m spinebench evaluate.
TOOLS: dict[str, LabelMap] = {"cspineseg": CSPINESEG}
