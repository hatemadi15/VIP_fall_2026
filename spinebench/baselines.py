"""B's baselines 3 and 4 (plan, Section 5.3).

Baseline 3, two-stage: M_mix's body and disc masks with level names from TotalSpineSeg. Each connected body or
disc of M_mix takes the TotalSpineSeg level that covers most of its voxels; a component TotalSpineSeg does not
overlap keeps no level. The masks are M_mix's exactly, so the Dice is M_mix's, and only level identification
differs. labelmaps.TWO_STAGE scores the output.

Baseline 4, naive pooling: every training dataset's labels forced onto B's classes, one class per voxel, by
heuristics instead of label sets, then trained the same way as B (naive_classes, used by
multidataset.write_b_dataset with naive=True). The heuristics:
- CSpineSeg: bodies named by counting down from C2 (labelmaps.assign_levels_top_down), discs by the bodies around
  them. Its background stays background, posterior elements and unlabelled levels included: the conflict B's
  label sets avoid.
- whole-spine and spine-generic: each vertebra cut into body and posterior elements by the canal rule A uses for
  whole-vertebra tools (labelmaps.body_from_vertebrae, margin 0); cord and canal are background.
- SPIDER: the lowest vertebra taken as L5 and the rest counted up from it, the lowest disc as L5-S1; vertebrae cut
  by the same canal rule.
A voxel no heuristic can name is unknown (-1) and carries no loss.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .labelmaps import (B_CLASSES, SPIDER, SPINE_GENERIC, TOTALSPINESEG, WHOLE_SPINE, LabelMap,
                        assign_levels_top_down, body_from_vertebrae)
from .levels import DISCS, VERTEBRAE

INDEX = {name: value for value, name in enumerate(B_CLASSES)}
NO_LEVEL_BODY, NO_LEVEL_DISC = len(B_CLASSES), len(B_CLASSES) + 1  # baseline 3's components without a level
UNKNOWN = -1


def two_stage(masks: np.ndarray, levels: np.ndarray, level_map: LabelMap = TOTALSPINESEG) -> np.ndarray:
    """Baseline 3 on one exam: masks in CSpineSeg's protocol (1 body, 2 disc) and a level-labelled segmentation
    (TotalSpineSeg's) on the same grid. Returns B's classes, plus NO_LEVEL_BODY and NO_LEVEL_DISC."""

    masks = np.rint(np.asarray(masks)).astype(np.int64)
    levels = np.rint(np.asarray(levels)).astype(np.int64)
    out = np.zeros(masks.shape, dtype=np.uint8)
    structure = ndimage.generate_binary_structure(3, 1)
    for value, kind, fallback in ((1, "vertebra", NO_LEVEL_BODY), (2, "disc", NO_LEVEL_DISC)):
        named = {v: s.level for v, s in level_map.labels.items() if s.kind == kind and s.level}
        components, count = ndimage.label(masks == value, structure=structure)
        for component in range(1, count + 1):
            inside = components == component
            hits = levels[inside]
            hits = hits[np.isin(hits, list(named))]
            out[inside] = fallback
            if hits.size:
                values, counts = np.unique(hits, return_counts=True)
                level = named[int(values[np.argmax(counts)])]
                name = f"body_{level}" if kind == "vertebra" else f"disc_{level}"
                if name in INDEX:
                    out[inside] = INDEX[name]
    return out


def _cut_vertebrae(labels: np.ndarray, affine: np.ndarray, vertebra_levels: dict[int, str],
                   canal: np.ndarray, out: np.ndarray) -> None:
    """Write each vertebra's body and posterior elements into out by the canal rule; C1 is one class. Without a
    canal, vertebrae stay unknown."""

    bone = np.isin(labels, list(vertebra_levels))
    if not bone.any():
        return
    if not canal.any():
        out[bone] = UNKNOWN
        return
    body = body_from_vertebrae(bone, canal, np.asarray(affine, dtype=float))
    for value, level in vertebra_levels.items():
        vertebra = labels == value
        if not vertebra.any():
            continue
        if level == "C1":
            out[vertebra] = INDEX["C1"]
        elif f"body_{level}" in INDEX:
            out[vertebra & body] = INDEX[f"body_{level}"]
            out[vertebra & ~body] = INDEX[f"posterior_{level}"]
        else:
            out[vertebra] = UNKNOWN


def naive_classes(labels: np.ndarray, affine: np.ndarray, protocol: str) -> np.ndarray:
    """Baseline 4's heuristic mapping of one training case (in RAS voxel order) onto B's classes; -1 is unknown."""

    values = np.rint(np.asarray(labels, dtype=np.float64)).astype(np.int64)
    if protocol.startswith("cspineseg"):
        return _naive_cspineseg(values, affine)
    out = np.full(values.shape, UNKNOWN, dtype=np.int16)
    out[values == 0] = INDEX["background"]
    if protocol in ("whole-spine", "spine-generic"):
        labelmap = WHOLE_SPINE if protocol == "whole-spine" else SPINE_GENERIC
        vertebrae = {v: s.level for v, s in labelmap.labels.items() if s.kind == "vertebra" and s.level in VERTEBRAE}
        discs = {v: s.level for v, s in labelmap.labels.items() if s.kind == "disc" and s.level in DISCS}
        canal_values = [v for v, s in labelmap.labels.items() if s.kind in ("canal", "cord")]
    elif protocol == "spider":
        lowest_vertebra, lowest_disc = VERTEBRAE.index("L5"), DISCS.index("L5-S1")
        vertebrae = {v: VERTEBRAE[lowest_vertebra - (v - 1)] for v, s in SPIDER.labels.items()
                     if s.kind == "vertebra" and lowest_vertebra - (v - 1) >= 0}
        discs = {v: DISCS[lowest_disc - (v - 201)] for v, s in SPIDER.labels.items()
                 if s.kind == "disc" and lowest_disc - (v - 201) >= 0}
        canal_values = [v for v, s in SPIDER.labels.items() if s.kind == "canal"]
    else:
        raise ValueError(f"No naive mapping for protocol {protocol!r}")
    canal = np.isin(values, canal_values)
    out[canal] = INDEX["background"]
    for value, level in discs.items():
        out[values == value] = INDEX[f"disc_{level}"]
    _cut_vertebrae(values, affine, vertebrae, canal, out)
    return out


def _naive_cspineseg(values: np.ndarray, affine: np.ndarray) -> np.ndarray:
    out = np.full(values.shape, UNKNOWN, dtype=np.int16)
    out[values == 0] = INDEX["background"]
    named, level_map = assign_levels_top_down((np.isin(values, (1, 2)) * values).astype(np.uint8),
                                              np.asarray(affine, dtype=float), "C2")
    for value, structure in level_map.labels.items():
        name = f"{'body' if structure.kind == 'body' else 'disc'}_{structure.level}" if structure.level else ""
        if name in INDEX:
            out[named == value] = INDEX[name]
    return out
