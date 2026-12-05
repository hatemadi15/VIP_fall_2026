"""The model behind the app. Any trained nnU-Net v2 model folder plugs in, B's included:

    model folder/
        dataset.json, plans.json          nnU-Net's own, from the training output
        fold_0/checkpoint_final.pth       one folder per fold to ensemble
        model_card.json                   optional: name, folds, notes (written by spinebench.app.package)

spinebench.app.package and the Kaggle stage "demo-model" write such a folder from a training output, keeping only
these files. B's trainers live in spinebench.b_trainer: they are found by name here, in-process, so nothing is
written into the installed nnU-Net. Models with many classes, such as B's 73, export one class at a time
(spinebench.nnunet_export), as the Kaggle stages do.

nnU-Net reads a file's voxels in the order they are stored, and a model knows only the order it was trained in. B's
writer stores every training image in RAS voxel order (spinebench.multidataset.to_ras), so a scan stored in another
order, as a sagittal DICOM series usually is, would reach B turned and flipped, and B would name the wrong levels.
So the app turns each scan into the model's voxel order first, by swapping and flipping axes only, and puts the
mask back on the scan's own grid: RAS for B's trainers, or the model card's "voxel_order".

StubPredictor draws boxes where a cervical spine might be, under B's class names, to try the app with no model.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Protocol

import nibabel as nib
import numpy as np


class Predictor(Protocol):
    name: str
    labels: dict[int, str]  # output value -> class name, from the model folder's dataset.json

    def info(self) -> dict: ...

    def predict(self, image: Path, workdir: Path) -> Path:
        """Segment image (a 3D .nii.gz) and return the mask's path, on the image's own grid."""


B_TRAINER_PREFIX = "nnUNetTrainer_spinebenchB"
STORED = "stored"  # a voxel_order that passes scans to the model as they are stored, as nnUNetv2_predict does


def check_voxel_order(axcodes: str | None) -> str | None:
    """"RAS"-style axis codes, upper case, or None for "stored"."""

    if axcodes is None or str(axcodes).lower() == STORED:
        return None
    codes = str(axcodes).upper()
    axes = sorted(next((pair for pair in ("LR", "AP", "SI") if code in pair), "?") for code in codes)
    if axes != ["AP", "LR", "SI"]:
        raise ValueError(f"A voxel order names one end of each axis, such as RAS or LPS; not {axcodes!r}.")
    return codes


def reorient(image: Path, axcodes: str, out: Path) -> Path:
    """image in the voxel order axcodes, by swapping and flipping axes only (nothing is resampled), with both of
    the header's forms set, as B's writer stores its training images (spinebench.multidataset)."""

    source = nib.load(str(image))
    data = np.asanyarray(source.dataobj)
    transform = nib.orientations.ornt_transform(nib.io_orientation(source.affine),
                                                nib.orientations.axcodes2ornt(tuple(axcodes)))
    affine = source.affine @ nib.orientations.inv_ornt_aff(transform, data.shape)
    written = nib.Nifti1Image(np.ascontiguousarray(nib.orientations.apply_orientation(data, transform)), affine)
    written.set_qform(affine, code=1)
    written.set_sform(affine, code=1)
    nib.save(written, str(out))
    return out


def restore(mask: Path, image: Path, axcodes: str, out: Path) -> Path:
    """A mask predicted in the voxel order axcodes, back on image's own grid, with image's affine."""

    source = nib.load(str(image))
    predicted = np.asanyarray(nib.load(str(mask)).dataobj)
    back = nib.orientations.ornt_transform(nib.orientations.axcodes2ornt(tuple(axcodes)),
                                           nib.io_orientation(source.affine))
    restored = nib.orientations.apply_orientation(predicted, back)
    if restored.shape != source.shape[:3]:
        raise ValueError(f"The model's mask has shape {predicted.shape}, which is not the scan's {source.shape}.")
    kind = np.uint8 if predicted.max() < 256 else np.int16
    nib.save(nib.Nifti1Image(np.ascontiguousarray(restored).astype(kind), source.affine), str(out))
    return out


def predict_in_voxel_order(run, image: Path, workdir: Path, axcodes: str | None, file_ending: str = ".nii.gz") -> Path:
    """Segment image with run(model input, output stem), which writes <output stem><file_ending>, feeding it the
    image in the voxel order axcodes (None: as stored). Returns workdir/mask.nii.gz, on image's own grid."""

    workdir.mkdir(parents=True, exist_ok=True)
    model_input = reorient(image, axcodes, workdir / "model_input.nii.gz") if axcodes else image
    run(model_input, workdir / "model_output")
    predicted = workdir / f"model_output{file_ending}"
    mask = workdir / "mask.nii.gz"
    if axcodes:
        restore(predicted, image, axcodes, mask)
        predicted.unlink()
        model_input.unlink()
    else:
        predicted.replace(mask)
    return mask


def resolve_device(name: str = "auto"):
    import torch

    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("No CUDA GPU is visible here: use --device cpu.")
    if name == "mps" and not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
        raise ValueError("Apple's MPS is not available here: use --device cpu.")
    return torch.device(name)


@contextlib.contextmanager
def trainer_lookup(module):
    """While open, module (nnU-Net's predict_from_raw_data) finds B's trainers in spinebench.b_trainer, and
    spinebench's in-domain trainer as nnU-Net's own, whose network it shares."""

    original = module.recursive_find_trainer_class_by_name

    def find(name: str):
        if name.startswith("nnUNetTrainer_spinebenchB"):
            from spinebench import b_trainer

            found = getattr(b_trainer, name, None)
            if found is not None:
                return found
        try:
            return original(name)
        except RuntimeError:
            if name.startswith("nnUNetTrainer_spinebench"):  # kaggle.install_trainer's subclass: nnU-Net's network
                from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

                return nnUNetTrainer
            raise

    module.recursive_find_trainer_class_by_name = find
    try:
        yield
    finally:
        module.recursive_find_trainer_class_by_name = original


def model_folder(path: Path) -> Path:
    """path, or the one folder in it that holds a model (dataset.json and plans.json): Windows' Extract All unzips
    spinebench_demo_model.zip into spinebench_demo_model\\spinebench_demo_model."""

    def holds_model(folder: Path) -> bool:
        return (folder / "dataset.json").is_file() and (folder / "plans.json").is_file()

    if path.is_dir() and not holds_model(path):
        inside = [folder for folder in path.iterdir() if folder.is_dir() and holds_model(folder)]
        if len(inside) == 1:
            return inside[0]
    return path


def model_labels(dataset: dict) -> dict[int, str]:
    labels = {}
    for name, value in dataset.get("labels", {}).items():
        if isinstance(value, int) and value > 0:
            labels[value] = name
    return labels


class NnUNetPredictor:
    """A trained nnU-Net v2 model folder: its folds' ensemble, as nnUNetv2_predict would run it."""

    def __init__(self, model: Path, folds: tuple[int, ...] | None = None, checkpoint: str = "checkpoint_final.pth",
                 device: str = "auto", tta: bool = False, threads: int | None = None, voxel_order: str | None = None):
        """voxel_order: the voxel order the model was trained in, such as RAS, or "stored" to pass scans as they are
        stored. By default the model card's, else RAS for B's trainers, else as stored."""

        model = model_folder(Path(model))
        missing = [f for f in ("dataset.json", "plans.json") if not (model / f).is_file()]
        if missing:
            raise ValueError(f"{model} is not an nnU-Net model folder: it lacks {', '.join(missing)}.")
        card_file = model / "model_card.json"
        self.card = json.loads(card_file.read_text(encoding="utf-8")) if card_file.is_file() else {}
        found = sorted(int(p.parent.name.removeprefix("fold_")) for p in model.glob(f"fold_*/{checkpoint}")
                       if p.parent.name.removeprefix("fold_").isdigit())
        self.folds = tuple(folds if folds is not None else self.card.get("folds") or found)
        absent = [f for f in self.folds if f not in found]
        if not self.folds or absent:
            raise ValueError(f"{model} has no {checkpoint} for fold(s) {absent or 'any'}.")
        dataset = json.loads((model / "dataset.json").read_text(encoding="utf-8"))
        self.labels = model_labels(dataset)
        self.file_ending = dataset.get("file_ending", ".nii.gz")
        if self.file_ending not in (".nii.gz", ".nii"):
            raise ValueError(f"The app reads and writes NIfTI; this model's files end {self.file_ending}.")
        self.name = self.card.get("name") or model.name
        self.checkpoint, self.tta = checkpoint, tta
        for variable in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"):  # unused; set so nnU-Net is quiet
            os.environ.setdefault(variable, str(Path(tempfile.gettempdir()) / "spinebench-app-nnunet"))

        import torch
        from nnunetv2.inference import predict_from_raw_data

        self.device = resolve_device(device)
        if self.device.type == "cpu":
            torch.set_num_threads(threads or os.cpu_count() or 1)
        self._module = predict_from_raw_data
        self._predictor = predict_from_raw_data.nnUNetPredictor(
            tile_step_size=0.5, use_gaussian=True, use_mirroring=tta,
            perform_everything_on_device=self.device.type == "cuda", device=self.device, verbose=False,
            verbose_preprocessing=False, allow_tqdm=False)
        with trainer_lookup(predict_from_raw_data), contextlib.redirect_stdout(io.StringIO()):
            self._predictor.initialize_from_trained_model_folder(str(model), use_folds=self.folds,
                                                                 checkpoint_name=checkpoint)
        self.trainer = str(self._predictor.trainer_name)
        chosen = voxel_order if voxel_order is not None else self.card.get("voxel_order", "")
        if chosen == "":  # neither given nor on the card
            chosen = "RAS" if self.trainer.startswith(B_TRAINER_PREFIX) else STORED
        self.voxel_order = check_voxel_order(chosen)
        self._lock = threading.Lock()

    def info(self) -> dict:
        return {"model": self.name, "folds": list(self.folds), "checkpoint": self.checkpoint,
                "device": str(self.device), "mirroring": self.tta, "classes": len(self.labels), "trainer": self.trainer,
                "voxel_order": self.voxel_order or STORED,
                **{k: v for k, v in self.card.items() if k in ("epochs", "notes", "created")}}

    def predict(self, image: Path, workdir: Path) -> Path:
        from spinebench.nnunet_export import MANY_CLASSES, light_exports

        def run(model_input: Path, stem: Path) -> None:
            export = light_exports(self._module) if len(self.labels) + 1 > MANY_CLASSES else contextlib.nullcontext()
            with self._lock, export, contextlib.redirect_stdout(io.StringIO()):
                self._predictor.predict_from_files_sequential([[str(model_input)]], [str(stem)],
                                                              save_probabilities=False, overwrite=True)

        return predict_in_voxel_order(run, image, workdir, self.voxel_order, self.file_ending)


class StubPredictor:
    """Not a model: boxes down the middle of the scan under B's class names, to try the app."""

    name = "Stub (no model): boxes only, to try the app"

    def __init__(self, delay_s: float = 0.0):
        from spinebench.labelmaps import B_CLASSES

        self.labels = {value: name for value, name in enumerate(B_CLASSES) if value}
        self.delay_s = delay_s

    def info(self) -> dict:
        return {"model": self.name, "device": "none", "classes": len(self.labels)}

    def predict(self, image: Path, workdir: Path) -> Path:
        workdir.mkdir(parents=True, exist_ok=True)
        source = nib.load(str(image))
        canonical = nib.as_closest_canonical(source)
        nx, ny, nz = canonical.shape[:3]
        mask = np.zeros((nx, ny, nz), dtype=np.int16)
        by_name = {name: value for value, name in self.labels.items()}
        x0, x1 = nx // 2 - max(1, nx // 10), nx // 2 + max(1, nx // 10) + 1
        y0, y1 = ny // 2 - max(2, ny // 10), ny // 2 + max(2, ny // 10)
        top, step = int(nz * 0.85), max(2, nz // 14)
        for level, below in (("C2", "C2-C3"), ("C3", "C3-C4"), ("C4", "C4-C5"), ("C5", "C5-C6"), ("C6", "C6-C7"),
                             ("C7", "C7-T1")):
            body_low = top - step
            if body_low < 1:
                break
            mask[x0:x1, y0:y1, body_low:top] = by_name[f"body_{level}"]
            canal, arch = max(1, round(0.9 * (y1 - y0))), max(1, (y1 - y0) // 2)  # behind the body, past a canal
            mask[x0:x1, max(0, y0 - canal - arch):max(0, y0 - canal), body_low:top] = by_name[f"posterior_{level}"]
            disc_low = max(0, body_low - max(1, step // 3))
            mask[x0:x1, y0:y1, disc_low:body_low] = by_name[f"disc_{below}"]
            top = disc_low
        back = nib.orientations.ornt_transform(nib.io_orientation(canonical.affine), nib.io_orientation(source.affine))
        out = workdir / "mask.nii.gz"
        restored = nib.orientations.apply_orientation(mask, back).astype(np.int16)
        nib.save(nib.Nifti1Image(restored, source.affine), str(out))
        if self.delay_s:
            time.sleep(self.delay_s)
        return out


def load_predictor(model: str | Path | None, **options) -> Predictor:
    """The model folder's predictor, or the stub when model is None or "stub"."""

    if model is None or str(model) == "stub":
        return StubPredictor()
    return NnUNetPredictor(Path(model), **options)
