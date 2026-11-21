"""Uploaded scans: check them and turn them into one 3D NIfTI file for the model.

Accepted: NIfTI (.nii, .nii.gz), MetaImage (.mha, .mhd with its raw file zipped beside it), NRRD (.nrrd), and a .zip
of one DICOM series (the series with the most slices is used). Uploads are untrusted, so a zip is opened member by
member: no absolute paths, no "..", no links, and limits on members and on bytes. Nothing is ever executed.
"""

from __future__ import annotations

import shutil
import stat
import zipfile
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np

ENDINGS = (".nii.gz", ".nii", ".mha", ".mhd", ".nrrd", ".zip")
MAX_VOXELS = 400_000_000  # about 1.6 GB as float32: larger uploads are refused, not cropped
MAX_ZIP_MEMBERS = 5000
MAX_ZIP_BYTES = 4 * 1024**3


class ScanError(ValueError):
    """An upload that cannot be used; the message says why, for the person who uploaded it."""


@dataclass(frozen=True)
class Scan:
    """A checked upload: path is a 3D .nii.gz the model reads; the rest describes it."""

    path: Path
    shape: tuple[int, int, int]
    spacing_mm: tuple[float, float, float]
    orientation: str
    source: str

    def describe(self) -> str:
        spacing = " x ".join(f"{s:.2f}" for s in self.spacing_mm)
        return (f"{self.source}: {' x '.join(map(str, self.shape))} voxels, {spacing} mm, "
                f"orientation {self.orientation}")


def ending(name: str) -> str:
    lower = name.lower()
    return next((e for e in ENDINGS if lower.endswith(e)), Path(lower).suffix)


def safe_extract(archive: Path, destination: Path) -> list[Path]:
    """Extract a zip into destination and return the files, refusing anything that could write outside it."""

    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    try:
        bundle = zipfile.ZipFile(archive)
    except zipfile.BadZipFile as error:
        raise ScanError("The .zip file could not be opened.") from error
    with bundle:
        members = [m for m in bundle.infolist() if not m.is_dir()]
        if len(members) > MAX_ZIP_MEMBERS:
            raise ScanError(f"The .zip holds {len(members)} files; at most {MAX_ZIP_MEMBERS} are accepted.")
        if sum(m.file_size for m in members) > MAX_ZIP_BYTES:
            raise ScanError("The .zip unpacks to more than 4 GB.")
        files = []
        for member in members:
            name = member.filename.replace("\\", "/")
            if name.startswith("/") or ".." in Path(name).parts or (len(name) > 1 and name[1] == ":"):
                raise ScanError("The .zip holds a file with an unsafe path.")
            if stat.S_ISLNK(member.external_attr >> 16):
                raise ScanError("The .zip holds a link, which is not accepted.")
            target = (destination / name).resolve()
            if destination not in target.parents:
                raise ScanError("The .zip holds a file with an unsafe path.")
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(member) as source, open(target, "wb") as out:
                shutil.copyfileobj(source, out)
            files.append(target)
    return files


def _dicom_series(folder: Path, out: Path) -> Path:
    import SimpleITK as sitk

    best: list[str] = []
    for directory in sorted({p.parent for p in folder.rglob("*") if p.is_file()}):
        for series in sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(directory)) or ():
            names = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(directory), series)
            if len(names) > len(best):
                best = list(names)
    if not best:
        raise ScanError("The .zip holds no DICOM series.")
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(best)
    sitk.WriteImage(reader.Execute(), str(out))
    return out


def _with_simpleitk(path: Path, out: Path) -> Path:
    import SimpleITK as sitk

    try:
        sitk.WriteImage(sitk.ReadImage(str(path)), str(out))
    except RuntimeError as error:
        raise ScanError(f"The {ending(path.name)} file could not be read.") from error
    return out


def to_nifti(upload: Path, workdir: Path) -> Scan:
    """Check an upload and write it as workdir/scan.nii.gz, one 3D volume."""

    upload, workdir = Path(upload), Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    kind = ending(upload.name)
    out = workdir / "scan.nii.gz"
    if kind not in ENDINGS:
        what = f"Files ending {kind}" if kind else "Files without an ending"
        raise ScanError(f"{what} are not accepted: upload one of {', '.join(ENDINGS)}.")
    if kind == ".zip":
        files = safe_extract(upload, workdir / "unzipped")
        images = [f for f in files if ending(f.name) in (".nii.gz", ".nii", ".mha", ".mhd", ".nrrd")]
        if len(images) == 1:  # a zipped image, such as an .mhd with its .raw
            return to_nifti(images[0], workdir)
        source = _dicom_series(workdir / "unzipped", out)
        label = "DICOM series"
    elif kind in (".mha", ".mhd", ".nrrd"):
        source = _with_simpleitk(upload, out)
        label = kind.lstrip(".").upper()
    else:
        source = upload
        label = "NIfTI"
    try:
        image = nib.load(str(source))
        shape = image.shape
    except Exception as error:  # any unreadable upload is the uploader's to fix
        raise ScanError("The file could not be read as an image.") from error
    squeezed = len(shape) == 4 and shape[3] == 1
    if squeezed:
        image = nib.Nifti1Image(np.asarray(image.dataobj)[..., 0], image.affine, image.header)
        shape = image.shape
    if len(shape) != 3:
        raise ScanError(f"One 3D volume per upload: this image has shape {tuple(shape)}.")
    if int(np.prod(shape)) > MAX_VOXELS:
        raise ScanError(f"The image has {int(np.prod(shape)):,} voxels; at most {MAX_VOXELS:,} are accepted.")
    if min(shape) < 4:
        raise ScanError(f"The image is too thin to segment: shape {tuple(shape)}.")
    if source != out or squeezed:
        nib.save(image, str(out))
    zooms = tuple(float(z) for z in image.header.get_zooms()[:3])
    return Scan(out, tuple(int(s) for s in shape), zooms, "".join(nib.aff2axcodes(image.affine)), label)
