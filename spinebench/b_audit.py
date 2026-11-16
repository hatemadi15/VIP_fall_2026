"""Checks of B's out-of-fold numbers before anyone uses them (a supervisor's review of B2, 2026-11-16).

- split_audit: whether a fold keeps every group (a patient, a subject or, for spine-generic, a group of sites) on
  one side, per dataset, and whether a test patient has any training exam. For CSpineSeg it also counts the
  validation patients with more than one exam, and where the silver exams of validation patients are.
- cspineseg_scores: one CSpineSeg exam scored three ways. Marginal Dice is B's own (validation_summary). Plain
  Dice collapses B's classes to body and disc at every level, so a vertebra CSpineSeg left unlabelled, such as a
  T2 body, counts against B as it would against a model that knows no levels: that is the scoring to use for both
  when comparing B with such a model. "Plain C2-T1" counts only CSpineSeg's annotated range, C2 to T1.
- whole_spine_scores: one whole-spine subject's mean per-level Dice, its level-agnostic Dice (every vertebra one
  class, every disc another) and, for each vertebra, the level B gave most of it, so a level shift shows as a high
  level-agnostic and a low per-level Dice.
- class_counts, class_groups and level_order: which of B's classes fill a reference structure, and whether the
  vertebra levels B gives run head to foot, so a wrong naming of CSpineSeg's levels, which marginal Dice cannot see
  (CSpineSeg's labels are a body or a disc of any level), shows up.

Every function takes arrays and label_sets.json's dict and returns numbers: no names, so the caller decides what
is printed. Run them on Kaggle with the b-audit stage; per-case tables stay in the notebook's output.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from .levels import DISCS, VERTEBRAE
from .multidataset import ALL_DISCS, BODY, DISC, FINE, UNKNOWN, marginal_dice

ALL_BODIES = frozenset(BODY.values())
CSPINESEG_BODIES = frozenset(BODY[v] for v in VERTEBRAE[VERTEBRAE.index("C2"):VERTEBRAE.index("T1") + 1])
CSPINESEG_DISCS = frozenset(DISC[d] for d in DISCS[:DISCS.index("T1-T2")])


def _levels() -> tuple[np.ndarray, np.ndarray]:
    """Each fine class's vertebra index in VERTEBRAE, and its disc index in DISCS; -1 where it has none."""

    vertebra, disc = np.full(len(FINE), -1, dtype=np.int64), np.full(len(FINE), -1, dtype=np.int64)
    for value, name in enumerate(FINE):
        if name == "C1":
            vertebra[value] = VERTEBRAE.index("C1")
        elif name.startswith(("body_", "posterior_")):
            vertebra[value] = VERTEBRAE.index(name.split("_", 1)[1])
        elif name.startswith("disc_"):
            disc[value] = DISCS.index(name.split("_", 1)[1])
    return vertebra, disc


VERTEBRA_INDEX, DISC_INDEX = _levels()


def _provenance(row: dict) -> str:
    """"expert" or "silver" for a CSpineSeg case. The split manifest calls silver masks "model-generated", and a
    training case's protocol says cspineseg-expert or cspineseg-silver."""

    value = row.get("stratum") or row.get("protocol", "").removeprefix("cspineseg-")
    return "expert" if value == "expert" else "silver"


def split_audit(mapping: list[dict], fold: int = 0) -> dict:
    """Patient-level checks of one fold of case_id_mapping.json: per dataset, the cases and groups of the fold's
    validation, of its training and of the test set, and how many groups any two of them share. "clean" is True
    when they share none."""

    report: dict = {}
    for dataset in sorted({m["dataset"] for m in mapping}):
        rows = [m for m in mapping if m["dataset"] == dataset]
        parts = {"validation": [m for m in rows if m["split"] == "train" and m["fold"] == fold],
                 "training": [m for m in rows if m["split"] == "train" and m["fold"] != fold],
                 "test": [m for m in rows if m["split"] == "test"]}
        groups = {name: {m["group"] for m in part} for name, part in parts.items()}
        entry = {"cases": {name: len(part) for name, part in parts.items()},
                 "groups": {name: len(g) for name, g in groups.items()},
                 "shared groups": {"validation and training": len(groups["validation"] & groups["training"]),
                                   "test and training": len(groups["test"] & groups["training"]),
                                   "test and validation": len(groups["test"] & groups["validation"])}}
        if dataset == "cspineseg":
            exams = Counter(m["group"] for m in parts["validation"])
            of_validation = [m for m in rows if m["group"] in groups["validation"]]
            entry["validation patients"] = {
                "expert exams": sum(_provenance(m) == "expert" for m in parts["validation"]),
                "silver exams": sum(_provenance(m) == "silver" for m in parts["validation"]),
                "patients": len(exams),
                "patients with more than one exam": sum(n > 1 for n in exams.values()),
                "their exams": sum(n for n in exams.values() if n > 1),
                "silver exams of validation patients in training": sum(
                    _provenance(m) == "silver" and m["split"] == "train" and m["fold"] != fold for m in of_validation),
                "exams of validation patients in training or test": sum(
                    not (m["split"] == "train" and m["fold"] == fold) for m in of_validation),
            }
        report[dataset] = entry
    report["clean"] = all(all(v == 0 for v in e["shared groups"].values()) for e in report.values())
    return report


def plain_dice(predicted: np.ndarray, reference: np.ndarray, keep: np.ndarray | None = None) -> float | None:
    """3D Dice of two boolean masks over the voxels in keep (all if None); None when both are empty."""

    if keep is not None:
        predicted, reference = predicted & keep, reference & keep
    total = int(predicted.sum()) + int(reference.sum())
    return None if total == 0 else 2 * int((predicted & reference).sum()) / total


def _mean(values: list[float | None]) -> float | None:
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def cspineseg_scores(prediction: np.ndarray, target: np.ndarray, sets: dict, protocol: str = "cspineseg-expert",
                     affine: np.ndarray | None = None) -> dict[str, float | None]:
    """One CSpineSeg exam: body, disc and macro Dice, marginal, plain and plain C2-T1 (module docstring), and with
    affine, "extent": the score stage's own Dice (spinebench/evaluate.py), B's output in CSpineSeg's protocol with
    everything outside the reference's craniocaudal extent removed, the scoring every model in the paper gets.
    prediction holds B's fine classes, target the exam's label IDs. Reference voxels of the unknown label are left
    out of the plain Dice, as marginal Dice lets them be anything."""

    prediction, target = np.asarray(prediction, dtype=np.int64), np.asarray(target, dtype=np.int64)
    reference = {part: np.isin(target, structure_ids(sets, protocol, part)) for part in ("body", "disc")}
    marginal = marginal_dice(prediction, target, sets)
    keep = target != UNKNOWN
    scores: dict[str, float | None] = {}
    for part in ("body", "disc"):
        scores[f"marginal {part}"] = marginal.get(f"{protocol}:{part}")
    for name, bodies, discs in (("plain", ALL_BODIES, ALL_DISCS), ("plain C2-T1", CSPINESEG_BODIES, CSPINESEG_DISCS)):
        scores[f"{name} body"] = plain_dice(np.isin(prediction, sorted(bodies)), reference["body"], keep)
        scores[f"{name} disc"] = plain_dice(np.isin(prediction, sorted(discs)), reference["disc"], keep)
    names = ["marginal", "plain", "plain C2-T1"]
    if affine is not None:
        from .labelmaps import SPINEBENCH_B, to_cspineseg

        reference_values = np.where(reference["body"], 1, np.where(reference["disc"], 2, 0)).astype(np.uint8)
        scores.update(extent_dice(to_cspineseg(prediction, SPINEBENCH_B, affine), reference_values, affine))
        names.append("extent")
    for name in names:
        pair = [scores[f"{name} body"], scores[f"{name} disc"]]
        scores[f"{name} macro"] = None if None in pair else float(np.mean(pair))
    return scores


def extent_dice(output: np.ndarray, reference: np.ndarray, affine: np.ndarray) -> dict[str, float | None]:
    """The score stage's Dice (spinebench/evaluate.py) for one CSpineSeg exam, both in CSpineSeg's protocol (1 body,
    2 disc): the output cropped to the reference's craniocaudal extent, then body, disc and their mean. Every model
    gets this scoring: B through to_cspineseg, an in-domain nnU-Net as it predicts."""

    from . import metrics
    from .evaluate import crop_to_reference

    reference = np.asarray(reference, dtype=np.uint8)
    output = crop_to_reference(np.asarray(output), reference, affine)
    scores: dict[str, float | None] = {}
    for part, value in (("body", 1), ("disc", 2)):
        dice = metrics.dice(output == value, reference == value)
        scores[f"extent {part}"] = None if np.isnan(dice) else float(dice)
    pair = [scores["extent body"], scores["extent disc"]]
    scores["extent macro"] = None if None in pair else float(np.mean(pair))
    return scores


def whole_spine_scores(prediction: np.ndarray, target: np.ndarray, sets: dict, protocol: str = "whole-spine",
                       min_voxels: int = 500) -> dict:
    """One whole-spine subject (module docstring). "per-level dice" is the mean of the marginal Dice of every
    vertebra and disc in the reference; "labels" holds them by name, for the caller's per-label means. For the
    level check, each vertebra of at least min_voxels (smaller ones are slivers at the image's edge) gets the
    vertebra level B gave most of its voxels: "shifted" counts the vertebrae whose level differs, by "offsets"
    (positive: B named a lower vertebra), and "missed" those where B put no vertebra at all."""

    prediction, target = np.asarray(prediction, dtype=np.int64), np.asarray(target, dtype=np.int64)
    entries = {e["id"]: e["name"].split(":", 1)[1] for e in sets["ids"]
               if e["protocol"] == protocol and not e["background"]}
    vertebrae = {i: name for i, name in entries.items() if name in VERTEBRAE}
    discs = [i for i, name in entries.items() if name.startswith("disc ")]
    labels = {name.split(":", 1)[1]: dice for name, dice in marginal_dice(prediction, target, sets).items()
              if name.startswith(f"{protocol}:")}
    keep = target != UNKNOWN
    agnostic = [plain_dice(VERTEBRA_INDEX[prediction] >= 0, np.isin(target, sorted(vertebrae)), keep),
                plain_dice(DISC_INDEX[prediction] >= 0, np.isin(target, sorted(discs)), keep)]
    offsets: dict[str, int | None] = {}
    for label_id, level in vertebrae.items():
        own = target == label_id
        if int(own.sum()) < min_voxels:
            continue
        given = VERTEBRA_INDEX[prediction[own]]
        given = given[given >= 0]
        offsets[level] = None if given.size == 0 else int(np.bincount(given).argmax()) - VERTEBRAE.index(level)
    shifted = {level: offset for level, offset in offsets.items() if offset not in (0, None)}
    return {"per-level dice": _mean(list(labels.values())), "labels": labels, "agnostic dice": _mean(agnostic),
            "vertebrae checked": len(offsets), "shifted": len(shifted),
            "missed": sum(offset is None for offset in offsets.values()),
            "offsets": sorted(set(shifted.values()))}


def summary(values: list[float | None]) -> dict[str, float | int | None]:
    """n, mean, SD, median, 5th percentile and minimum of the values that are not None."""

    kept = np.asarray([v for v in values if v is not None], dtype=np.float64)
    if kept.size == 0:
        return {"n": 0, "mean": None, "sd": None, "median": None, "p05": None, "min": None}
    return {"n": int(kept.size), "mean": float(kept.mean()), "sd": float(kept.std(ddof=1)) if kept.size > 1 else 0.0,
            "median": float(np.median(kept)), "p05": float(np.percentile(kept, 5)), "min": float(kept.min())}


def per_label_mean(rows: list[dict[str, float]]) -> float | None:
    """validation_summary's aggregate: each label's mean over the cases that hold it, then the mean of those."""

    per_label: dict[str, list[float]] = {}
    for labels in rows:
        for label, dice in labels.items():
            per_label.setdefault(label, []).append(dice)
    return _mean([float(np.mean(v)) for v in per_label.values()])


def dropping_largest(differences: list[float], most: int = 3) -> list[float]:
    """The mean of paired differences, then again without the 1, 2, ... most largest ones: how much of a gap a few
    subjects carry."""

    ordered = sorted(differences, reverse=True)
    return [float(np.mean(ordered[k:])) for k in range(0, min(most, len(ordered) - 1) + 1)]


def class_counts(prediction: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """How many voxels inside mask B gave each fine class."""

    return np.bincount(np.asarray(prediction, dtype=np.int64)[mask], minlength=len(FINE))[:len(FINE)]


def class_groups(counts: np.ndarray) -> dict[str, int]:
    """Fine-class voxel counts by kind: background, C1, posterior elements, bodies of C2 to T1 (CSpineSeg's
    annotated range), of T2 to T12 and of L1 to S1, discs from C2-C3 to C7-T1 and below."""

    groups: dict[str, int] = {}
    for value, name in enumerate(FINE):
        if name in ("background", "C1"):
            group = name
        elif name.startswith("posterior_"):
            group = "posterior elements"
        elif name.startswith("body_"):
            level = name.removeprefix("body_")
            group = ("bodies C2-T1" if BODY[level] in CSPINESEG_BODIES else
                     "bodies T2-T12" if level.startswith("T") else "bodies L1-S1")
        else:
            group = "discs C2-C3 to C7-T1" if DISC[name.removeprefix("disc_")] in CSPINESEG_DISCS else "discs below T1"
        groups[group] = groups.get(group, 0) + int(counts[value])
    return groups


def level_order(prediction: np.ndarray, mask: np.ndarray, min_voxels: int = 100) -> float | None:
    """Whether the vertebra levels B gives inside mask run head to foot: the correlation between each level's index
    (C1 = 0, counting down) and its mean height on the third voxel axis, which RAS order makes superior. Named in
    the right order, lower levels sit lower and the correlation is near -1; near +1, B names them upside down.
    None with fewer than three levels of min_voxels voxels."""

    levels = VERTEBRA_INDEX[np.asarray(prediction, dtype=np.int64)]
    inside = mask & (levels >= 0)
    if not inside.any():
        return None
    height = np.nonzero(inside)[2]
    named = levels[inside]
    counts = np.bincount(named, minlength=len(VERTEBRAE))
    sums = np.bincount(named, weights=height, minlength=len(VERTEBRAE))
    present = np.nonzero(counts >= min_voxels)[0]
    if present.size < 3:
        return None
    heights = sums[present] / counts[present]
    if np.ptp(heights) == 0:  # every level at one height: no order to read
        return None
    return float(np.corrcoef(present, heights)[0, 1])


def describe_classes(indices, fine: list[str] | tuple[str, ...]) -> str:
    """A set of fine classes in words, kind by kind with its first and last level and how many, for example
    "background, C1, posterior C2 to S1 (23)". Fine classes run head to foot, so first and last bound the levels."""

    names = [fine[i] for i in sorted(indices)]
    parts = [name for name in ("background", "C1") if name in names]
    for prefix, word in (("posterior_", "posterior"), ("body_", "bodies"), ("disc_", "discs")):
        levels = [n.removeprefix(prefix) for n in names if n.startswith(prefix)]
        if levels:
            parts.append(f"{word} {levels[0]} to {levels[-1]} ({len(levels)})")
    return ", ".join(parts) or "nothing"


def region_heights(values: np.ndarray, height: np.ndarray, regions: dict[str, int], top_mm: float,
                   bottom_mm: float, structures: list[int] | None = None) -> tuple[dict[str, tuple[int, float, float]], list[str]]:
    """For one CSpineSeg exam's label IDs: each region's voxel count and lowest and highest height, in mm from the
    annotated range's top, and the rules any voxel breaks (above the top; within top_mm of it; between the
    margins; within bottom_mm of the bottom or below). Empty lists mean every rule holds. structures are the IDs
    whose voxels make the annotated range (structure_ids: the per-level bodies and discs too); by default the
    plain body and disc."""

    foreground = np.isin(values, structures if structures is not None else [regions["body"], regions["disc"]])
    if not foreground.any():
        return {}, ["no body or disc"]
    top, bottom = float(height[foreground].max()), float(height[foreground].min())
    seen, broken = {}, []
    for name, label_id in regions.items():
        inside = values == label_id
        if inside.any():
            h = height[inside]
            seen[name] = (int(inside.sum()), float(h.min()) - top, float(h.max()) - top)
    eps = 1e-6
    rules = {"background above": lambda h: h > top, "background top": lambda h: (h <= top + eps) & (h > top - top_mm - eps),
             "background": lambda h: (h >= bottom + bottom_mm - eps) & (h <= top - top_mm + eps),
             "background bottom": lambda h: h < bottom + bottom_mm + eps}
    for name, rule in rules.items():
        inside = values == regions[name]
        if inside.any() and not bool(np.all(rule(height[inside]))):
            broken.append(name)
    return seen, broken


def structure_ids(sets: dict, protocol: str, part: str) -> list[int]:
    """A CSpineSeg protocol's label IDs for its bodies or its discs: the plain label and, where TotalSpineSeg's
    levels named them (multidataset.tss_levels), the per-level ones."""

    prefix = f"{protocol}:{part}"
    return [e["id"] for e in sets["ids"] if e["name"] == prefix or e["name"].startswith(prefix + " ")]


def reference_levels(values: np.ndarray, height: np.ndarray, sets: dict, protocol: str, part: str) -> list[str]:
    """The levels a CSpineSeg reference's per-level labels give its bodies or its discs, head first by mean height:
    empty for an exam left level-agnostic (multidataset.tss_levels)."""

    prefix = f"{protocol}:{part} "
    found = []
    for entry in sets["ids"]:
        if entry["name"].startswith(prefix):
            inside = values == entry["id"]
            if inside.any():
                found.append((-float(height[inside].mean()), entry["name"][len(prefix):]))
    return [level for _, level in sorted(found)]


def levels_in_order(levels: list[str], order: tuple[str, ...] | list[str]) -> bool:
    """Whether levels, head first, are one unbroken run of order (VERTEBRAE or DISCS), each level once."""

    index = [list(order).index(level) for level in levels]
    return index == list(range(index[0], index[0] + len(index))) if index else True


def level_agreement(prediction: np.ndarray, target: np.ndarray, sets: dict, protocol: str = "cspineseg-expert",
                    min_voxels: int = 50) -> tuple[int, int]:
    """On an exam whose bodies carry TotalSpineSeg's levels: how many of its per-level bodies B names with the same
    vertebra level, by the level B gives most of the body's voxels, and how many there are. (0, 0) when the exam
    has none."""

    prediction, target = np.asarray(prediction, dtype=np.int64), np.asarray(target, dtype=np.int64)
    prefix = f"{protocol}:body "
    agreed = checked = 0
    for entry in sets["ids"]:
        if not entry["name"].startswith(prefix):
            continue
        own = target == entry["id"]
        if int(own.sum()) < min_voxels:
            continue
        given = VERTEBRA_INDEX[prediction[own]]
        given = given[given >= 0]
        checked += 1
        if given.size and VERTEBRAE[int(np.bincount(given).argmax())] == entry["name"].removeprefix(prefix):
            agreed += 1
    return agreed, checked
