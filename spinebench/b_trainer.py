"""B's nnU-Net trainer (plan, Section 5.3), written against nnU-Net 2.8.1. spinebench.kaggle installs a two-line
module in nnU-Net's trainer folder that imports it, so nnUNetv2_train and nnUNetv2_predict find it by name.

What it changes, and why:
- The network outputs B's fine classes (labelmaps.B_CLASSES), not the dataset's label IDs, which stand for sets
  of them (label_sets.json). The model folder's dataset.json lists the fine classes, so nnUNetv2_predict writes
  them.
- The loss is spinebench.marginal.MarginalLoss.
- Level identity depends on which way is up. nnU-Net mirrors on every axis by default and, for thick-slice data
  such as CSpineSeg, rotates in the sagittal plane by up to 180 degrees, which would turn C2 into a lower level.
  Here mirroring is left-right only, in training and at inference, and rotations stay within 15 degrees.
- Cases are drawn so that each protocol's share of the draws grows with the square root of its size: CSpineSeg's
  expert and silver exams are two protocols, so the expert exams keep about a quarter of the draws, and the small
  sets that carry level labels are seen more often than in nnU-Net's uniform draw over cases.
- The running validation Dice (nnU-Net's green line) is over two groups, bone and disc, counted only where a
  voxel's label says which. After training, validation/summary_b.json gives each protocol's label Dice
  (multidataset.validation_summary); judge model choices on its for_selection part only. nnU-Net's own summary
  compares label IDs with fine classes, so it is renamed summary_nnunet_label_ids.json; it means nothing.
- 250 epochs, a checkpoint every SPINEBENCH_SAVE_EVERY epochs (default 10), and SPINEBENCH_EPOCHS,
  SPINEBENCH_ITERATIONS and SPINEBENCH_VAL_ITERATIONS for smoke tests, as spinebench's other trainer.

Each ablation arm is a subclass, so it gets its own model folder and can train beside the main arm, one per GPU:
_uniform (nnU-Net's uniform draw), _perdataset (square-root sampling over datasets, not protocols) and
_equalweights (every protocol's loss weight 1).
"""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from nnunetv2.training.data_augmentation.compute_initial_patch_size import get_patch_size
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.helpers import dummy_context
from torch import autocast

from .marginal import MarginalLoss
from .multidataset import left_right_axis, sampling_weights, validation_summary

ROTATION_DEGREES = 15.0


class nnUNetTrainer_spinebenchB(nnUNetTrainer):
    sampling_by = "protocol"  # or "dataset": the groups whose shares of the draws are set by sampling_power
    sampling_power = 0.5  # square-root sampling; 1.0 is nnU-Net's uniform draw over cases
    equal_weights = False  # True gives every protocol loss weight 1

    # nnU-Net records a trainer's arguments by reading this signature, so it must be nnUNetTrainer's own.
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 250
        self.save_every = int(os.environ.get("SPINEBENCH_SAVE_EVERY", "10"))
        for variable, attribute in (("SPINEBENCH_EPOCHS", "num_epochs"),
                                    ("SPINEBENCH_ITERATIONS", "num_iterations_per_epoch"),
                                    ("SPINEBENCH_VAL_ITERATIONS", "num_val_iterations_per_epoch")):
            if os.environ.get(variable):
                setattr(self, attribute, int(os.environ[variable]))
        sets_file = Path(self.preprocessed_dataset_folder_base) / "label_sets.json"
        if not sets_file.is_file():
            raise RuntimeError(f"B's trainer needs {sets_file}: copy label_sets.json from the raw dataset folder")
        self.label_sets = json.loads(sets_file.read_text(encoding="utf-8"))
        if self.equal_weights:
            for protocol in self.label_sets["protocols"].values():
                protocol["weight"] = 1.0
        fine = {name: value for value, name in enumerate(self.label_sets["fine_classes"])}
        self.dataset_json = {**self.dataset_json, "labels": fine}  # also what the model folder's dataset.json says
        self.label_manager = self.plans_manager.get_label_manager(self.dataset_json)
        self.b_loss = None

    def _build_loss(self):
        self.b_loss = MarginalLoss(self.label_sets, batch_dice=self.configuration_manager.batch_dice).to(self.device)
        if not self.enable_deep_supervision:
            return self.b_loss
        weights = np.array([1 / (2 ** i) for i in range(len(self._get_deep_supervision_scales()))])
        weights[-1] = 0  # as nnU-Net: the lowest resolution does not count
        return DeepSupervisionWrapper(self.b_loss, weights / weights.sum())

    def configure_rotation_dummyDA_mirroring_and_inital_patch_size(self):
        _, do_dummy_2d_data_aug, _, _ = super().configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        patch_size = self.configuration_manager.patch_size
        dim = len(patch_size)
        limit = ROTATION_DEGREES / 360 * 2 * np.pi
        rotation = (-limit, limit)
        initial_patch_size = get_patch_size(patch_size[-dim:], rotation, rotation, rotation, (0.85, 1.25))
        if do_dummy_2d_data_aug:
            initial_patch_size[0] = patch_size[0]
        axis = left_right_axis(self.plans_manager.transpose_forward)
        mirror_axes = (axis,) if dim == 3 else ((axis - 1,) if axis > 0 else ())
        self.inference_allowed_mirroring_axes = mirror_axes
        self.print_to_log_file(f"B: rotation within {ROTATION_DEGREES:g} degrees; mirroring on axes {mirror_axes} only "
                               "(left-right)")
        return rotation, do_dummy_2d_data_aug, initial_patch_size, mirror_axes

    def get_dataloaders(self):
        power = self.sampling_power
        groups = self.label_sets.get("case_protocols" if self.sampling_by == "protocol" else "case_datasets") or {}
        weights = sampling_weights(groups, power)
        loss_weights = {p: v["weight"] for p, v in self.label_sets["protocols"].items()}
        self.print_to_log_file(f"B: sampling by {self.sampling_by}, power {power:g}; loss weights {loss_weights}")
        module = importlib.import_module("nnunetv2.training.nnUNetTrainer.nnUNetTrainer")
        original = module.nnUNetDataLoader
        built = []

        def loader(data, *args, **kwargs):
            if not built and weights and power != 1.0:  # nnU-Net 2.8.1 builds the training loader first
                p = np.array([weights.get(key, 1.0) for key in data.identifiers], dtype=float)
                kwargs["sampling_probabilities"] = p / p.sum()
            built.append(True)
            return original(data, *args, **kwargs)

        module.nnUNetDataLoader = loader
        try:
            return super().get_dataloaders()
        finally:
            module.nnUNetDataLoader = original

    def validation_step(self, batch: dict) -> dict:
        data = batch["data"].to(self.device, non_blocking=True)
        target = batch["target"]
        target = ([t.to(self.device, non_blocking=True) for t in target] if isinstance(target, list)
                  else target.to(self.device, non_blocking=True))
        with autocast(self.device.type, enabled=True) if self.device.type == "cuda" else dummy_context():
            output = self.network(data)
            del data
            loss = self.loss(output, target)
        if self.enable_deep_supervision:
            output, target = output[0], target[0]
        tp, fp, fn = self.b_loss.group_counts(output, target)
        return {"loss": loss.detach().cpu().numpy(), "tp_hard": tp, "fp_hard": fp, "fn_hard": fn}

    def perform_actual_validation(self, save_probabilities: bool = False):
        super().perform_actual_validation(save_probabilities)
        if self.local_rank != 0:
            return
        folder = Path(self.output_folder) / "validation"
        if (folder / "summary.json").exists():
            (folder / "summary.json").replace(folder / "summary_nnunet_label_ids.json")
        summary = validation_summary(folder, Path(self.preprocessed_dataset_folder_base) / "gt_segmentations",
                                     self.label_sets)
        (folder / "summary_b.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        self.print_to_log_file("B: nnU-Net's 'Mean Validation Dice' above compares label IDs with fine classes and "
                               f"means nothing. For model choices: {summary['for_selection']}; every protocol: "
                               f"{summary['protocols']} ({summary['cases']} cases; validation/summary_b.json)")


class nnUNetTrainer_spinebenchB_uniform(nnUNetTrainer_spinebenchB):
    """Ablation arm: nnU-Net's uniform draw over cases."""

    sampling_power = 1.0


class nnUNetTrainer_spinebenchB_perdataset(nnUNetTrainer_spinebenchB):
    """Ablation arm: square-root sampling over datasets, so CSpineSeg's expert and silver exams share one share."""

    sampling_by = "dataset"


class nnUNetTrainer_spinebenchB_equalweights(nnUNetTrainer_spinebenchB):
    """Ablation arm: every protocol's loss weight is 1."""

    equal_weights = True
