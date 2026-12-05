"""What the app says about a segmented scan: each level's measurements, and the possible issues they point to.

These are automatic measurements on the model's segmentation, checked against simple published limits, to point
a reader at a level. They are not a diagnosis: a wrong segmentation gives wrong measurements, and every flag
needs a look at the image.

Each structure is measured in its own mid-sagittal plane, the sagittal slice where it is largest, in the scan
turned to RAS (report.Case): axis 0 runs left to right, axis 1 posterior to anterior, axis 2 inferior to superior.
A vertebral body's heights are taken across its own axes, so a tilted body is not read as a taller one.

The checks, head to foot:
- disc narrowing: a disc under DISC_NARROW of the median height of the scan's other discs;
- vertebral body height loss: anterior, middle or posterior height at least BODY_LOSS under the body's own
  tallest height, or its neighbours' (Genant's semiquantitative grades start at 20 %);
- no disc between two neighbouring bodies (possible fusion), or nothing at all between them (a segmentation miss);
- a disc reaching PROTRUSION_MM or more behind the line joining the posterior corners of the bodies around it;
- a narrow bony canal: its depth, from the back of the body to the front of the posterior elements, under
  TORG_PAVLOV of the body's depth (the Torg-Pavlov ratio, which does not depend on the scan's scale);
- kyphosis: the cervical curve reversed by more than KYPHOSIS_DEG between the highest and lowest of C3 to C7;
- the result itself: a level missing between two others, levels out of order, a structure in separate pieces.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage

from spinebench.levels import VERTEBRAE

from .report import Case, kind_and_level, pretty

DISC_NARROW = 0.70
BODY_LOSS = 0.20
PROTRUSION_MM = 3.0
TORG_PAVLOV = 0.80
KYPHOSIS_DEG = -5.0
FUSION_GAP_MM = 2.0
SPLIT_SHARE = 0.25
MIN_VOXELS = 10
ORDER = {level: i for i, level in enumerate(VERTEBRAE)}
POSSIBLE, CHECK = "possible finding", "check the result"
CHECKED = ("disc heights", "vertebral body heights", "a disc between every two bodies", "discs bulging behind the "
           "bodies", "the spinal canal's depth", "the cervical curve", "the order of the level names")


@dataclass
class Finding:
    """One flagged issue: what kind, at which level, how sure the check can be, and what it measured."""

    kind: str
    level: str
    severity: str
    title: str
    detail: str
    labels: tuple[int, ...] = ()

    def as_dict(self) -> dict:
        return {**asdict(self), "labels": list(self.labels)}


@dataclass
class Analysis:
    findings: list[Finding]
    measurements: list[dict]
    alignment: dict | None
    note: str = ""

    @property
    def flagged(self) -> set[int]:
        return {value for finding in self.findings for value in finding.labels}

    def as_dict(self) -> dict:
        return {"findings": [f.as_dict() for f in self.findings], "measurements": self.measurements,
                "alignment": self.alignment, "checked": list(CHECKED), "note": self.note}


# --- Geometry in one sagittal slice, in millimetres ---------------------------------------------------------------

def _mid_slice(part: np.ndarray) -> int:
    return int(part.reshape(part.shape[0], -1).sum(axis=1).argmax())


def _points(plane: np.ndarray, dy: float, dz: float) -> np.ndarray:
    ys, zs = np.nonzero(plane)
    return np.column_stack([ys * dy, zs * dz]).astype(float)


def _frame(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A structure's own axes in the sagittal plane: ap, the principal axis nearer the anterior direction, pointing
    anterior; up, perpendicular to it, pointing superior; and the centre."""

    centre = points.mean(axis=0)
    if len(points) < 3:
        return np.array([1.0, 0.0]), np.array([0.0, 1.0]), centre
    _, vectors = np.linalg.eigh(np.cov((points - centre).T))
    ap = vectors[:, int(np.argmax(np.abs(vectors[0])))]
    ap = ap if ap[0] >= 0 else -ap
    return ap, np.array([-ap[1], ap[0]]), centre


def _wall_frame(plane: np.ndarray, dy: float, dz: float) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """A vertebral body's axes from its posterior wall, the line through the back of each row in the middle 60 % of
    its height: up runs along the wall, pointing superior; ap is perpendicular to it, pointing anterior. The wall
    keeps its line when the front of the body collapses, where a near-square body's principal axes swing; lines
    along the posterior walls are also how a cervical curve is measured (Harrison's posterior tangents)."""

    rows = np.flatnonzero(plane.any(axis=0))
    if rows.size < 3:
        return None
    low, high = np.quantile(rows, (0.2, 0.8))
    rows = rows[(rows >= low) & (rows <= high)]
    if rows.size < 2:
        return None
    backs = np.array([np.flatnonzero(plane[:, z]).min() for z in rows]) * dy
    slope = np.polyfit(rows * dz, backs, 1)[0]  # mm of y per mm of z
    up = np.array([slope, 1.0]) / math.hypot(slope, 1.0)
    return np.array([up[1], -up[0]]), up, _points(plane, dy, dz).mean(axis=0)


def _profile(points: np.ndarray, step: float, frame: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Along the structure's ap axis, in bins of one pixel: each bin's position and the structure's height across
    it. Also returns the ap axis. frame defaults to the structure's principal axes."""

    ap, up, centre = frame or _frame(points)
    u, v = (points - centre) @ ap, (points - centre) @ up
    bins = np.floor((u - u.min()) / step).astype(int)
    order = np.argsort(bins)
    bins, v, u = bins[order], v[order], u[order]
    starts = np.flatnonzero(np.r_[True, bins[1:] != bins[:-1]])
    ends = np.r_[starts[1:], len(bins)]
    where = np.array([u[s:e].mean() for s, e in zip(starts, ends)])
    heights = np.array([v[s:e].max() - v[s:e].min() + step for s, e in zip(starts, ends)])
    return where, heights, ap


def _zone(where: np.ndarray, heights: np.ndarray, low: float, high: float) -> float:
    """The median height between fractions low and high of the ap extent, posterior (0) to anterior (1)."""

    span = where.max() - where.min()
    if span <= 0:
        return float(np.median(heights))
    fraction = (where - where.min()) / span
    chosen = heights[(fraction >= low) & (fraction <= high)]
    return float(np.median(chosen)) if chosen.size else float(np.median(heights))


def _angle(ap: np.ndarray) -> float:
    """How far a body's anterior end is raised above its posterior end, in degrees."""

    return math.degrees(math.atan2(ap[1], ap[0]))


# --- The measurements ---------------------------------------------------------------------------------------------

class _Scan:
    """The mask's structures by kind and level, with lazily computed geometry."""

    def __init__(self, case: Case, min_voxels: int):
        self.case, self.mask = case, case.mask
        self.dy, self.dz = case.zooms[1], case.zooms[2]
        self.step = max(self.dy, self.dz)
        counts = np.bincount(self.mask.ravel().clip(0), minlength=max(case.labels, default=0) + 1)
        self.values: dict[tuple[str, str], int] = {}
        for value, name in case.labels.items():
            kind, level = kind_and_level(name)
            if level and value < len(counts) and counts[value] >= min_voxels:
                self.values[(kind, level)] = value
        self._part: dict[int, np.ndarray] = {}

    def value(self, kind: str, level: str) -> int | None:
        return self.values.get((kind, level))

    def part(self, value: int) -> np.ndarray:
        if value not in self._part:
            self._part[value] = self.mask == value
        return self._part[value]

    def plane(self, value: int, x: int) -> np.ndarray:
        return self.part(value)[x]

    def centroid_z(self, value: int) -> float:
        return float(np.nonzero(self.part(value))[2].mean() * self.dz)

    def body(self, level: str) -> dict | None:
        value = self.value("body", level)
        if value is None:
            return None
        x = _mid_slice(self.part(value))
        plane = self.plane(value, x)
        points = _points(plane, self.dy, self.dz)
        frame = _wall_frame(plane, self.dy, self.dz)
        if len(points) < 6 or frame is None:
            return None
        where, heights, ap = _profile(points, self.step, frame)
        return {"value": value, "x": x, "anterior": _zone(where, heights, 2 / 3, 0.9),
                "middle": _zone(where, heights, 5 / 12, 7 / 12), "posterior": _zone(where, heights, 0.1, 1 / 3),
                "depth": float(where.max() - where.min() + self.step), "angle": _angle(ap)}

    def disc(self, name: str) -> dict | None:
        value = self.value("disc", name)
        if value is None:
            return None
        x = _mid_slice(self.part(value))
        points = _points(self.plane(value, x), self.dy, self.dz)
        if len(points) < 3:
            return None
        where, heights, _ = _profile(points, self.step)
        return {"value": value, "x": x, "height": _zone(where, heights, 0.2, 0.8)}

    def canal(self, level: str, body: dict) -> tuple[float, float] | None:
        """The bony canal's depth and the body's, in mm, along the rows of the body's mid-sagittal plane that also
        hold its posterior elements behind it: None when under a third of the body's rows do."""

        behind = self.value("posterior", level)
        if behind is None:
            return None
        bone, arch = self.plane(body["value"], body["x"]), self.plane(behind, body["x"])
        canals, depths, rows = [], [], np.flatnonzero(bone.any(axis=0))
        for z in rows:
            ys = np.flatnonzero(bone[:, z])
            back = ys.min()
            arch_ys = np.flatnonzero(arch[:back, z])
            if arch_ys.size:
                canals.append((back - arch_ys.max() - 1) * self.dy)
                depths.append((ys.max() - back + 1) * self.dy)
        if len(canals) < max(2, len(rows) / 3):
            return None
        return float(np.median(canals)), float(np.median(depths))

    def bulge(self, above: str, below: str, disc_value: int) -> float | None:
        """How far the disc reaches behind the line joining the posterior-inferior corner of the body above and the
        posterior-superior corner of the body below, in mm, in the disc's mid-sagittal plane."""

        upper, lower = self.value("body", above), self.value("body", below)
        if upper is None or lower is None:
            return None
        x = _mid_slice(self.part(disc_value))
        corners = []
        for value, end in ((upper, "low"), (lower, "high")):
            points = _points(self.plane(value, x), self.dy, self.dz)
            if len(points) < 6:
                return None
            z = points[:, 1]
            cut = np.quantile(z, 0.25) if end == "low" else np.quantile(z, 0.75)
            edge = points[z <= cut] if end == "low" else points[z >= cut]
            corners.append(np.array([np.quantile(edge[:, 0], 0.05), edge[:, 1].mean()]))
        direction = corners[1] - corners[0]
        length = float(np.hypot(*direction))
        if length == 0:
            return None
        normal = np.array([direction[1], -direction[0]]) / length
        normal = normal if normal[0] < 0 else -normal  # pointing posterior
        disc = _points(self.plane(disc_value, x), self.dy, self.dz)
        return float(np.quantile((disc - corners[0]) @ normal, 0.98)) if len(disc) else None

    def gap(self, above: str, below: str) -> float | None:
        """The space between two bodies, in mm, in the upper body's mid-sagittal plane."""

        upper, lower = self.value("body", above), self.value("body", below)
        x = _mid_slice(self.part(upper))
        top = np.flatnonzero(self.plane(upper, x).any(axis=0))
        bottom = np.flatnonzero(self.plane(lower, x).any(axis=0))
        if not top.size or not bottom.size:
            return None
        return float(max(0, top.min() - bottom.max() - 1) * self.dz)

    def pieces(self, value: int) -> float:
        """The share of a structure outside its largest connected piece."""

        labelled, count = ndimage.label(self.part(value))
        if count < 2:
            return 0.0
        sizes = np.bincount(labelled.ravel())[1:]
        return float(1 - sizes.max() / sizes.sum())


def _mm(value: float | None) -> float | None:
    return None if value is None else round(value, 1)


def _percent(fraction: float) -> str:
    return f"{round(100 * fraction)} %"


def _grade(loss: float) -> str:
    return ("severe (Genant grade 3)" if loss >= 0.40 else "moderate (Genant grade 2)" if loss >= 0.25
            else "mild (Genant grade 1)")


def analyze(case: Case, min_voxels: int = MIN_VOXELS) -> Analysis:
    """The measurements of every level the model named, and the possible issues, head to foot."""

    scan = _Scan(case, min_voxels)
    bodies = sorted({level for kind, level in scan.values if kind == "body" and level in ORDER}, key=ORDER.get)
    if not bodies:
        names_levels = any(kind_and_level(name)[1] for name in case.labels.values())
        return Analysis([], [], None, "No vertebral bodies were found, so nothing could be measured." if names_levels
                        else "This model does not name vertebral levels, so the level checks were not made.")
    findings: list[Finding] = []
    measured = {level: scan.body(level) for level in bodies}

    # The result itself: levels missing between two others, out of order, or in pieces.
    for upper, lower in zip(bodies, bodies[1:]):
        missing = VERTEBRAE[ORDER[upper] + 1:ORDER[lower]]
        if missing:
            findings.append(Finding(
                "levels", f"{upper}-{lower}", CHECK, f"No {', '.join(missing)} between {upper} and {lower}",
                f"The model named the bodies {upper} and {lower} but none between them, so the names from {lower} "
                "down may be off by one. Count the levels on the image.",
                (scan.value("body", upper), scan.value("body", lower))))
        if scan.centroid_z(scan.value("body", lower)) >= scan.centroid_z(scan.value("body", upper)):
            findings.append(Finding(
                "levels", f"{upper}-{lower}", CHECK, f"{upper} and {lower} out of order",
                f"The body named {lower} sits level with or above the one named {upper}: the level names here are "
                "unreliable.", (scan.value("body", upper), scan.value("body", lower))))
    for (kind, level), value in sorted(scan.values.items(), key=lambda item: item[1]):
        apart = scan.pieces(value) if kind in ("body", "disc") else 0.0
        if apart >= SPLIT_SHARE:
            name = case.labels[value]
            findings.append(Finding(
                "levels", level, CHECK, f"{pretty(name)} in separate pieces",
                f"{_percent(apart)} of what the model named the {pretty(name)} lies apart from the rest: part of it "
                "may belong to another level.", (value,)))

    # Discs: narrowing, a missing disc between two neighbouring bodies, a disc reaching behind the bodies.
    pairs = [(upper, lower) for upper, lower in zip(bodies, bodies[1:]) if ORDER[lower] == ORDER[upper] + 1]
    discs = {f"{upper}-{lower}": scan.disc(f"{upper}-{lower}") for upper, lower in pairs}
    heights = {name: disc["height"] for name, disc in discs.items() if disc is not None}
    bulges: dict[str, float | None] = {}
    for upper, lower in pairs:
        name = f"{upper}-{lower}"
        disc = discs[name]
        if disc is None:
            gap = scan.gap(upper, lower)
            if gap is not None and gap <= FUSION_GAP_MM:
                findings.append(Finding(
                    "no disc", name, POSSIBLE, f"No {name.replace('-', '–')} disc: {upper} and {lower} touch",
                    f"The {upper} and {lower} bodies are {gap:.1f} mm apart with no disc between them. Possible "
                    "fusion: a congenital block vertebra, or surgery. Or the model missed a thin disc.",
                    (scan.value("body", upper), scan.value("body", lower))))
            elif gap is not None:
                findings.append(Finding(
                    "no disc", name, CHECK, f"Nothing found between {upper} and {lower}",
                    f"The {upper} and {lower} bodies are {gap:.1f} mm apart, but the model segmented nothing between "
                    "them: the result is incomplete at this level.",
                    (scan.value("body", upper), scan.value("body", lower))))
            continue
        others = [height for other, height in heights.items() if other != name]
        if len(others) >= 2:
            reference = float(np.median(others))
            if reference > 0 and disc["height"] < DISC_NARROW * reference:
                findings.append(Finding(
                    "disc height", name, POSSIBLE, f"{name.replace('-', '–')} disc narrowed",
                    f"{disc['height']:.1f} mm tall at its middle, {_percent(1 - disc['height'] / reference)} less than "
                    f"the other discs (median {reference:.1f} mm). Possible disc degeneration (disc space narrowing).",
                    (disc["value"],)))
        bulges[name] = bulge = scan.bulge(upper, lower, disc["value"])
        if bulge is not None and bulge >= PROTRUSION_MM:
            findings.append(Finding(
                "disc bulge", name, POSSIBLE, f"{name.replace('-', '–')} disc reaches behind the bodies",
                f"The disc extends {bulge:.1f} mm behind the line joining the back of the {upper} and {lower} bodies. "
                "Possible disc bulge or protrusion toward the spinal canal: look at the canal on the image.",
                (disc["value"],)))

    # Vertebral bodies: height loss and the bony canal. C2's dens makes its shape its own, so it is not graded.
    canals: dict[str, tuple[float, float] | None] = {}
    for i, level in enumerate(bodies):
        body = measured[level]
        if body is None:
            continue
        canals[level] = canal = scan.canal(level, body)
        if canal is not None:
            depth, ratio = canal[0], canal[0] / canal[1] if canal[1] else 0.0
            if ratio < TORG_PAVLOV:
                findings.append(Finding(
                    "canal", level, POSSIBLE, f"Narrow spinal canal at {level}",
                    f"The bony canal is {depth:.1f} mm deep behind the {level} body, {ratio:.2f} of the body's depth "
                    f"(a Torg-Pavlov ratio under {TORG_PAVLOV:.2f} suggests a narrow canal). Possible spinal "
                    "stenosis: look at the cord on the image.", (body["value"], scan.value("posterior", level))))
        if level in ("C1", "C2"):
            continue
        tallest = max(body["anterior"], body["posterior"])
        losses = {"anterior": 1 - body["anterior"] / tallest if tallest else 0.0,
                  "posterior": 1 - body["posterior"] / tallest if tallest else 0.0,
                  "middle": 1 - body["middle"] / tallest if tallest else 0.0}
        neighbours = [max(measured[n]["anterior"], measured[n]["posterior"]) for n in bodies[max(0, i - 1):i + 2]
                      if n != level and n not in ("C1", "C2") and measured.get(n) is not None]
        if neighbours and np.mean(neighbours) > 0:
            losses["whole body"] = 1 - tallest / float(np.mean(neighbours))
        where, loss = max(losses.items(), key=lambda item: item[1])
        if loss >= BODY_LOSS:
            shape = {"anterior": "wedge", "posterior": "reverse wedge", "middle": "biconcave",
                     "whole body": "crush"}[where]
            heights_text = (f"anterior {body['anterior']:.1f}, middle {body['middle']:.1f}, posterior "
                            f"{body['posterior']:.1f} mm")
            compared = (f"the neighbouring bodies' {np.mean(neighbours):.1f} mm" if where == "whole body"
                        else "its tallest height")
            findings.append(Finding(
                "body height", level, POSSIBLE, f"{level} vertebral body height loss",
                f"{heights_text}: the {where} height is {_percent(loss)} under {compared}. Possible {shape} "
                f"compression deformity, {_grade(loss)}.", (body["value"],)))

    # The cervical curve, from the tilt of the highest and lowest of C3 to C7.
    cervical = [level for level in ("C3", "C4", "C5", "C6", "C7") if measured.get(level) is not None]
    alignment = None
    if len(cervical) >= 3:
        top, bottom = cervical[0], cervical[-1]
        degrees = measured[top]["angle"] - measured[bottom]["angle"]
        shape = "lordosis" if degrees > 5 else "straight" if degrees >= KYPHOSIS_DEG else "kyphosis"
        alignment = {"from": top, "to": bottom, "degrees": round(degrees, 1), "shape": shape}
        if degrees < KYPHOSIS_DEG:
            findings.append(Finding(
                "alignment", f"{top}-{bottom}", POSSIBLE, "Kyphotic cervical curve",
                f"From {top} to {bottom} the curve bends {abs(degrees):.0f} degrees the wrong way (kyphosis), where a "
                "neck normally curves forward (lordosis). Possible loss of lordosis: it can also come from how the "
                "patient lay in the scanner.", tuple(measured[level]["value"] for level in (top, bottom))))

    measurements = []
    for level in bodies:
        body, below = measured[level], VERTEBRAE[ORDER[level] + 1] if ORDER[level] + 1 < len(VERTEBRAE) else ""
        disc_name = f"{level}-{below}"
        canal = canals.get(level)
        measurements.append({
            "level": level,
            "body_anterior_mm": _mm(body and body["anterior"]), "body_middle_mm": _mm(body and body["middle"]),
            "body_posterior_mm": _mm(body and body["posterior"]), "body_depth_mm": _mm(body and body["depth"]),
            "canal_mm": _mm(canal and canal[0]),
            "torg_pavlov": None if not canal or not canal[1] else round(canal[0] / canal[1], 2),
            "disc_below": disc_name if disc_name in heights else "",
            "disc_height_mm": _mm(heights.get(disc_name)), "disc_bulge_mm": _mm(bulges.get(disc_name))})
    findings.sort(key=lambda f: (ORDER.get(f.level.split("-")[0], len(ORDER)), f.severity != POSSIBLE))
    return Analysis(findings, measurements, alignment)


def headline(analysis: Analysis) -> str:
    """One line for the page: how many possible issues, and what they are."""

    if analysis.note and not analysis.measurements:
        return analysis.note
    possible = [f for f in analysis.findings if f.severity == POSSIBLE]
    checks = [f for f in analysis.findings if f.severity == CHECK]
    if not analysis.findings:
        return "No issue flagged."
    parts = []
    if possible:
        parts.append(f"{len(possible)} possible issue{'s' if len(possible) > 1 else ''}: "
                     + "; ".join(f.title for f in possible))
    if checks:
        parts.append(f"{len(checks)} problem{'s' if len(checks) > 1 else ''} with the result: "
                     + "; ".join(f.title for f in checks))
    return ". ".join(parts) + "."


def markdown(analysis: Analysis) -> str:
    """The page's findings panel."""

    lines = ["### What it found", f"**{headline(analysis)}**", ""]
    if not analysis.measurements:
        return "\n".join(lines)
    for severity, heading in ((POSSIBLE, "Possible issues"), (CHECK, "Problems with the result")):
        chosen = [f for f in analysis.findings if f.severity == severity]
        if chosen:
            lines.append(f"**{heading}:**")
            lines += [f"- **{f.title}.** {f.detail}" for f in chosen]
            lines.append("")
    if analysis.alignment:
        a = analysis.alignment
        lines.append(f"Cervical curve {a['from']} to {a['to']}: {a['degrees']:+.0f} degrees ({a['shape']}).")
    lines.append(f"Checked: {', '.join(CHECKED)}. Flagged structures are outlined in red on the view.")
    lines.append("*Automatic measurements on the segmentation, not a diagnosis: check every flag on the image.*")
    return "\n".join(lines)


MEASUREMENT_COLUMNS = ("level", "body_anterior_mm", "body_middle_mm", "body_posterior_mm", "body_depth_mm",
                       "canal_mm", "torg_pavlov", "disc_below", "disc_height_mm", "disc_bulge_mm")
MEASUREMENT_HEADERS = ["Level", "Body height, anterior (mm)", "Middle (mm)", "Posterior (mm)", "Body depth (mm)",
                       "Canal depth (mm)", "Torg–Pavlov ratio", "Disc below", "Disc height (mm)",
                       "Disc reaches behind the bodies (mm)"]
