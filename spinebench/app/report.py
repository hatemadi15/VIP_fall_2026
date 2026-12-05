"""What the app shows for a segmented scan: each structure's name, size and place, and a sagittal view.

Names come from the model folder's dataset.json. B writes its fine classes (spinebench.labelmaps.B_CLASSES):
"C1", then for each vertebra from C2 down "body_<level>", "posterior_<level>" and the disc below,
"disc_<level>-<level>". Any other nnU-Net model's labels show under their own names.

The view is a sagittal slice of the scan turned to RAS: superior at the top, anterior on the left, with pixels
scaled to the voxel spacing so the spine keeps its shape.
"""

from __future__ import annotations

import colorsys
import json
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

KINDS = {"body": "vertebral body", "posterior": "posterior elements", "disc": "disc"}


def kind_and_level(name: str) -> tuple[str, str]:
    """('body', 'C2') for 'body_C2'; ('vertebra', 'C1') for B's single C1 class; (name, '') otherwise."""

    if name == "C1":
        return "vertebra", "C1"
    kind, _, level = name.partition("_")
    return (kind, level) if level and kind in KINDS else (name, "")


def pretty(name: str) -> str:
    kind, level = kind_and_level(name)
    if kind == "vertebra":
        return "C1 (atlas)"
    if kind == "disc":
        return f"{level.replace('-', '–')} disc"
    if kind in KINDS:
        return f"{level} {KINDS[kind]}"
    return name.replace("_", " ")


def color(value: int, name: str) -> tuple[int, int, int]:
    """Bodies in hues that differ from level to level, discs in light blues, posterior elements in one muted
    violet, C1 in orange."""

    kind, _ = kind_and_level(name)
    turn = (value * 0.618033988749895) % 1.0
    h, s, v = {"body": (turn, 0.75, 0.95), "disc": (0.53, 0.3 + 0.35 * turn, 1.0),
               "posterior": (0.78, 0.3, 0.72), "vertebra": (0.08, 0.85, 1.0)}.get(kind, (turn, 0.6, 0.9))
    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return int(r * 255), int(g * 255), int(b * 255)


@dataclass
class Case:
    """A scan and its predicted mask, both turned to RAS."""

    image: np.ndarray
    mask: np.ndarray
    zooms: tuple[float, float, float]
    labels: dict[int, str]
    window: tuple[float, float]
    highlight: frozenset[int] = frozenset()  # structures a finding flagged, outlined in red

    @property
    def slices(self) -> int:
        return int(self.image.shape[0])


def load_case(scan: Path, mask: Path, labels: dict[int, str]) -> Case:
    image = nib.as_closest_canonical(nib.load(str(scan)))
    segmentation = nib.as_closest_canonical(nib.load(str(mask)))
    data = np.asarray(image.dataobj, dtype=np.float32)
    values = np.rint(np.asarray(segmentation.dataobj)).astype(np.int16)
    if values.shape != data.shape:
        raise ValueError(f"The mask's shape {values.shape} is not the scan's {data.shape}.")
    finite = data[np.isfinite(data)]
    low, high = np.percentile(finite, (0.5, 99.5)) if finite.size else (0.0, 1.0)
    zooms = tuple(float(z) for z in image.header.get_zooms()[:3])
    return Case(np.nan_to_num(data), values, zooms, labels, (float(low), float(high)))


def summarize(case: Case, min_voxels: int = 10) -> list[dict]:
    """One row per structure the model found, in label order: B's classes run head to foot."""

    voxel_ml = float(np.prod(case.zooms)) / 1000.0
    counts = np.bincount(case.mask.ravel().clip(0), minlength=max(case.labels, default=0) + 1)
    boxes = ndimage.find_objects(case.mask.clip(0))
    rows = []
    for value in range(1, len(counts)):
        if counts[value] < min_voxels or value > len(boxes) or boxes[value - 1] is None:
            continue
        name = case.labels.get(value, f"label {value}")
        kind, level = kind_and_level(name)
        x = boxes[value - 1][0]
        rows.append({"label": value, "name": name, "structure": pretty(name), "kind": kind, "level": level,
                     "voxels": int(counts[value]), "volume_ml": round(float(counts[value]) * voxel_ml, 2),
                     "sagittal_slices": f"{x.start}-{x.stop - 1}"})
    return rows


def levels_line(rows: list[dict]) -> str:
    bodies = [r["level"] for r in rows if r["kind"] == "body" and r["level"]]
    discs = [r["level"] for r in rows if r["kind"] == "disc" and r["level"]]
    parts = ["C1"] if any(r["kind"] == "vertebra" for r in rows) else []
    if bodies:
        parts.append(f"vertebral bodies {bodies[0]} to {bodies[-1]} ({len(bodies)})")
    if discs:
        parts.append(f"discs {discs[0]} to {discs[-1]} ({len(discs)})")
    others = [r for r in rows if not r["level"] and r["kind"] != "vertebra"]
    if others:
        parts.append(f"{len(others)} structure{'s' if len(others) > 1 else ''} without a level")
    return ("Found " + "; ".join(parts) + ".") if parts else "No spine structures found."


def default_slice(case: Case) -> int:
    """The sagittal slice holding most of the segmentation, or the middle one."""

    per_slice = (case.mask.reshape(case.slices, -1) > 0).sum(axis=1)
    return int(per_slice.argmax()) if per_slice.any() else case.slices // 2


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow before 10.1
        return ImageFont.load_default()


def render(case: Case, x: int, overlay: bool = True, alpha: float = 0.45, width: int = 640) -> Image.Image:
    """Sagittal slice x: rows run superior to inferior, columns anterior to posterior."""

    x = int(np.clip(x, 0, case.slices - 1))
    picture = np.flipud(case.image[x].T)[:, ::-1]  # (y, z) to (z, y); superior up, anterior left
    labels = np.flipud(case.mask[x].T)[:, ::-1]
    low, high = case.window
    gray = (np.clip((picture - low) / max(high - low, 1e-6), 0.0, 1.0) * 255).astype(np.uint8)
    height_mm, width_mm = picture.shape[0] * case.zooms[2], picture.shape[1] * case.zooms[1]
    size = (width, max(1, round(width * height_mm / width_mm)))
    if size[1] > 2 * width:
        size = (max(1, round(2 * width * width_mm / height_mm)), 2 * width)
    rgb = np.asarray(Image.fromarray(gray).resize(size, Image.Resampling.BILINEAR).convert("RGB"), dtype=np.float32)
    shown = np.asarray(Image.fromarray(labels.astype(np.int32)).resize(size, Image.Resampling.NEAREST))
    if overlay and shown.any():
        lut = np.zeros((max(int(shown.max()), max(case.labels, default=0)) + 1, 3), dtype=np.float32)
        for value, name in case.labels.items():
            if 0 < value < len(lut):
                lut[value] = color(value, name)
        inside = shown > 0
        rgb[inside] = (1 - alpha) * rgb[inside] + alpha * lut[shown[inside]]
        for value in case.highlight:
            part = shown == value
            if part.any():
                edge = ndimage.binary_dilation(part & ~ndimage.binary_erosion(part), iterations=2)
                rgb[edge] = (255.0, 40.0, 40.0)
    image = Image.fromarray(rgb.clip(0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    font = _font(max(12, width // 45))
    if overlay:
        for value in np.unique(shown):
            name = case.labels.get(int(value), "")
            kind, level = kind_and_level(name)
            if kind not in ("body", "vertebra") or not level:
                continue
            rows, cols = np.nonzero(shown == value)
            left = int(cols.min()) - 6  # in front of the body, unless it is too near the edge
            spot, anchor = (((left, int(rows.mean())), "rm") if left > size[0] // 12
                            else ((int(cols.mean()), int(rows.mean())), "mm"))
            draw.text(spot, level, fill=(255, 255, 255), font=font, anchor=anchor, stroke_width=2,
                      stroke_fill=(0, 0, 0))
    edge = 6
    for text, spot, anchor in (("S", (size[0] // 2, edge), "mt"), ("I", (size[0] // 2, size[1] - edge), "mb"),
                               ("A", (edge, size[1] // 2), "lm"), ("P", (size[0] - edge, size[1] // 2), "rm")):
        draw.text(spot, text, fill=(255, 235, 120), font=font, anchor=anchor, stroke_width=2, stroke_fill=(0, 0, 0))
    return image


def write_outputs(case: Case, rows: list[dict], info: dict, folder: Path, analysis: dict | None = None) -> list[Path]:
    """summary.json and overlay.png beside the mask, for the download list. analysis is findings.Analysis.as_dict()
    with its headline: what the checks found."""

    folder.mkdir(parents=True, exist_ok=True)
    summary = folder / "summary.json"
    summary.write_text(json.dumps({**info, "levels": levels_line(rows), **(analysis or {}), "structures": rows},
                                  indent=2) + "\n", encoding="utf-8")
    overlay = folder / "overlay.png"
    render(case, default_slice(case)).save(overlay)
    return [summary, overlay]
