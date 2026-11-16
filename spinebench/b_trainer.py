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
- The validation after training exports each case one class at a time, at most two cases at once
  (spinebench.nnunet_export). nnU-Net's own export holds all 73 classes in float64, 8.8 GB for one whole-spine case,
  for up to ten cases at once, and ran B's GPU smoke test out of memory.
- 250 epochs, a checkpoint every SPINEBENCH_SAVE_EVERY epochs (default 1: an epoch takes about 7 minutes on a T4,
  so a session stopped at its time budget would otherwise repeat up to nine; a save takes seconds), and SPINEBENCH_EPOCHS,
  SPINEBENCH_ITERATIONS and SPINEBENCH_VAL_ITERATIONS for smoke tests, as spinebench's other trainer.

Each ablation arm is a subclass, so it gets its own model folder and can train beside the main arm, one per GPU:
_uniform (nnU-Net's uniform draw), _perdataset (square-root sampling over datasets, not protocols),
_equalweights (every protocol's loss weight 1) and _token (the dataset token, TokenNetwork).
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
from torch import autocast, nn

from .marginal import MarginalLoss
from .multidataset import left_right_axis, sampling_weights, validation_summary
from .nnunet_export import EXPORT_WORKERS, light_exports

ROTATION_DEGREES = 15.0


class nnUNetTrainer_spinebenchB(nnUNetTrainer):
    sampling_by = "protocol"  # or "dataset": the groups whose shares of the draws are set by sampling_power
    sampling_power = 0.5  # square-root sampling; 1.0 is nnU-Net's uniform draw over cases
    equal_weights = False  # True gives every protocol loss weight 1
    sets_name = "label_sets.json"  # label_sets_agnostic.json reads CSpineSeg's per-level labels as plain

    # nnU-Net records a trainer's arguments by reading this signature, so it must be nnUNetTrainer's own.
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 250
        self.save_every = int(os.environ.get("SPINEBENCH_SAVE_EVERY", "1"))
        for variable, attribute in (("SPINEBENCH_EPOCHS", "num_epochs"),
                                    ("SPINEBENCH_ITERATIONS", "num_iterations_per_epoch"),
                                    ("SPINEBENCH_VAL_ITERATIONS", "num_val_iterations_per_epoch")):
            if os.environ.get(variable):
                setattr(self, attribute, int(os.environ[variable]))
        sets_file = Path(self.preprocessed_dataset_folder_base) / self.sets_name
        if not sets_file.is_file():
            raise RuntimeError(f"B's trainer needs {sets_file}: copy {self.sets_name} from the raw dataset folder")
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
        trainer_module = importlib.import_module("nnunetv2.training.nnUNetTrainer.nnUNetTrainer")
        with light_exports(trainer_module, workers=EXPORT_WORKERS):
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


class nnUNetTrainer_spinebenchB_agnostic(nnUNetTrainer_spinebenchB):
    """The fix of 2026-11-16 without TotalSpineSeg's levels: CSpineSeg's background by region and its bodies and
    discs as C2 to T8, but every per-level CSpineSeg label read as plain body or disc (label_sets_agnostic.json).
    Trained beside the default arm on the same data, which reads them by level."""

    sets_name = "label_sets_agnostic.json"


class nnUNetTrainer_spinebenchB_uniform(nnUNetTrainer_spinebenchB):
    """Ablation arm: nnU-Net's uniform draw over cases."""

    sampling_power = 1.0


class nnUNetTrainer_spinebenchB_perdataset(nnUNetTrainer_spinebenchB):
    """Ablation arm: square-root sampling over datasets, so CSpineSeg's expert and silver exams share one share."""

    sampling_by = "dataset"


class nnUNetTrainer_spinebenchB_equalweights(nnUNetTrainer_spinebenchB):
    """Ablation arm: every protocol's loss weight is 1."""

    equal_weights = True


# The dataset-token ablation (plan, Section 5.3): the network also sees which dataset an image comes from, as a
# one-hot map in extra input channels. Images B was not trained on take SPINEBENCH_B_TOKEN's token.
TOKEN_DATASETS = ("cspineseg", "whole-spine", "spine-generic", "spider")


class TokenNetwork(nn.Module):
    """Wraps nnU-Net's network: adds the dataset token's one-hot channels to the input. tokens holds one dataset
    index per image of the next batch; when it is unset, every image takes default."""

    def __init__(self, network: nn.Module, default: int):
        super().__init__()
        self.network = network
        self.default = default
        self.tokens: torch.Tensor | None = None

    @property
    def decoder(self):  # nnU-Net switches deep supervision on network.decoder
        return self.network.decoder

    def forward(self, x: torch.Tensor):
        batch = x.shape[0]
        tokens = self.tokens if self.tokens is not None and len(self.tokens) == batch else \
            torch.full((batch,), self.default, dtype=torch.long)
        onehot = torch.nn.functional.one_hot(tokens.to(x.device), len(TOKEN_DATASETS)).to(x.dtype)
        maps = onehot.view(batch, len(TOKEN_DATASETS), *[1] * (x.ndim - 2)).expand(-1, -1, *x.shape[2:])
        return self.network(torch.cat([x, maps], 1))


class nnUNetTrainer_spinebenchB_token(nnUNetTrainer_spinebenchB):
    """Ablation arm: B with a dataset token. Training images take their own dataset's token, and so does each
    validation case. For prediction, SPINEBENCH_B_TOKEN names the token (default cspineseg): for the
    neck-positions images, the plan uses spine-generic, the closest training set."""

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.token_of = {case: TOKEN_DATASETS.index(dataset)
                         for case, dataset in self.label_sets.get("case_datasets", {}).items()
                         if dataset in TOKEN_DATASETS}

    @staticmethod
    def build_network_architecture(plans_manager, configuration_manager, num_input_channels, num_output_channels,
                                   enable_deep_supervision: bool = True) -> nn.Module:
        network = nnUNetTrainer.build_network_architecture(plans_manager, configuration_manager,
                                                           num_input_channels + len(TOKEN_DATASETS),
                                                           num_output_channels, enable_deep_supervision)
        return TokenNetwork(network, TOKEN_DATASETS.index(os.environ.get("SPINEBENCH_B_TOKEN", "cspineseg")))

    def _token_network(self) -> TokenNetwork:
        network = self.network.module if self.is_ddp else self.network
        return getattr(network, "_orig_mod", network)

    def _set_tokens(self, batch: dict) -> None:
        default = self._token_network().default
        self._token_network().tokens = torch.tensor([self.token_of.get(k, default) for k in batch["keys"]],
                                                    dtype=torch.long)

    def train_step(self, batch: dict) -> dict:
        self._set_tokens(batch)
        return super().train_step(batch)

    def validation_step(self, batch: dict) -> dict:
        self._set_tokens(batch)
        return super().validation_step(batch)

    def perform_actual_validation(self, save_probabilities: bool = False):
        # nnU-Net loads each validation case just before predicting it, so the case's token is set as it loads.
        trainer, original = self, self.dataset_class
        network = self._token_network()
        fallback = network.default

        class TokenDataset(original):
            def load_case(self, identifier):
                network.tokens = None
                network.default = trainer.token_of.get(identifier, fallback)
                return super().load_case(identifier)

        self.dataset_class = TokenDataset
        try:
            super().perform_actual_validation(save_probabilities)
        finally:
            self.dataset_class = original
            network.default, network.tokens = fallback, None
