"""B's loss (plan, Section 5.3): cross-entropy and Dice on label sets, so each training dataset's labels are read as
the sets of fine classes they may stand for (spinebench.multidataset), never converted into another protocol.

- Marginal cross-entropy: minus the log of the probability the model gives the voxel's set, the sum over the
  set's classes (Shi et al., Medical Image Analysis 2021; Fidon et al., 2021).
- Marginal Dice, per protocol and label, as nnU-Net's soft Dice: true positives are the probability inside the
  label's set on the label's voxels. False positives only count probability on the label's classes at voxels
  whose own set rules them out, so a CSpineSeg background voxel, which may be an unlabelled T3 body, is no false
  positive for T3. Each protocol's background label is left out, as nnU-Net leaves out background.

Weights are absolute: a voxel's cross-entropy is multiplied by its protocol's weight and averaged over every
labelled voxel, and each protocol's Dice is multiplied by its weight and averaged over the protocols in the batch.
So silver labels at 0.5 count half, whatever else is in the batch; dividing by the weights instead, as nnU-Net's
class weights do, would cancel them in every batch of one protocol. The two shared labels (outside the image,
unknown values) enter the cross-entropy only, outside the image at weight 1. Needs PyTorch; label_sets is the
parsed label_sets.json.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .multidataset import ALL_DISCS, BONE, UNKNOWN


class MarginalLoss(nn.Module):
    def __init__(self, label_sets: dict, weight_ce: float = 1.0, weight_dice: float = 1.0, smooth: float = 1e-5,
                 batch_dice: bool = True):
        super().__init__()
        ids = sorted(label_sets["ids"], key=lambda entry: entry["id"])
        if [entry["id"] for entry in ids] != list(range(len(ids))):
            raise ValueError("label_sets.json: label IDs must be 0, 1, 2, ...")
        fine = len(label_sets["fine_classes"])
        protocols = list(label_sets["protocols"])
        members = torch.zeros(len(ids), fine, dtype=torch.bool)
        for entry in ids:
            members[entry["id"], entry["fine"]] = True
        protocol_of = [protocols.index(entry["protocol"]) if entry["protocol"] else -1 for entry in ids]
        weight_of = [label_sets["protocols"][entry["protocol"]]["weight"] if entry["protocol"] else 1.0 for entry in ids]
        groups = torch.zeros(fine, dtype=torch.long)  # 0 background, 1 bone, 2 disc: for the running validation Dice
        groups[sorted(BONE)] = 1
        groups[sorted(ALL_DISCS)] = 2
        group_masks = torch.stack([groups == g for g in range(3)], 1)  # fine x group
        self.register_buffer("members", members, persistent=False)
        self.register_buffer("protocol_of", torch.tensor(protocol_of), persistent=False)
        self.register_buffer("weight_of", torch.tensor(weight_of, dtype=torch.float32), persistent=False)
        self.register_buffer("protocol_weight", torch.tensor(
            [label_sets["protocols"][p]["weight"] for p in protocols], dtype=torch.float32), persistent=False)
        self.register_buffer("group_of_fine", groups, persistent=False)
        # A label's set lies inside a group, misses it, or straddles it.
        self.register_buffer("set_inside", (members.unsqueeze(2) <= group_masks.unsqueeze(0)).all(1), persistent=False)
        self.register_buffer("set_outside", ~(members.unsqueeze(2) & group_masks.unsqueeze(0)).any(1), persistent=False)
        self.dice_ids = [torch.tensor([entry["id"] for entry in ids if entry["protocol"] == p and not entry["background"]])
                         for p in protocols]
        self.weight_ce, self.weight_dice, self.smooth, self.batch_dice = weight_ce, weight_dice, smooth, batch_dice

    @staticmethod
    def _labels(target: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        return (target[:, 0] if target.ndim == logits.ndim else target).long()

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # In float32 throughout: under nnU-Net's autocast, einsum would run in float16, whose sums over a patch's
        # million voxels overflow.
        with torch.autocast(logits.device.type, enabled=False):
            return self._forward(logits.float(), self._labels(target, logits))

    def _forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        members = torch.movedim(self.members[target], -1, 1)  # B x fine x ...: the classes each voxel's set allows
        nll = torch.logsumexp(logits, 1) - torch.logsumexp(logits.masked_fill(~members, float("-inf")), 1)
        known = target != UNKNOWN  # an unknown voxel allows every class: no information
        ce = (nll * self.weight_of[target] * known).sum() / known.sum().clamp_min(1)
        if not self.weight_dice:
            return self.weight_ce * ce
        return self.weight_ce * ce - self.weight_dice * self.dice(torch.softmax(logits, 1), target, members)

    def dice(self, probabilities: torch.Tensor, target: torch.Tensor, members: torch.Tensor) -> torch.Tensor:
        """Each protocol's mean marginal Dice times its weight, averaged over the protocols in the batch. All
        labelled voxels of a sample follow one protocol."""

        ruled_out = probabilities * ~members  # probability on classes the voxel's own set rules out
        sample_protocol = self.protocol_of[target].flatten(1).max(1).values
        axes = tuple(range(2, probabilities.ndim))
        total = probabilities.new_zeros(())
        present = 0
        for protocol in sample_protocol.unique().tolist():
            labels = self.dice_ids[protocol].to(target.device) if protocol >= 0 else None
            if labels is None or labels.numel() == 0:
                continue
            rows = sample_protocol == protocol
            sets = self.members[labels].float()  # labels x fine
            inside = torch.einsum("bf...,lf->bl...", probabilities[rows], sets)
            false_mass = torch.einsum("bf...,lf->bl...", ruled_out[rows], sets)
            own = (target[rows].unsqueeze(1) == labels.view(1, -1, *[1] * (target.ndim - 1))).float()
            tp = (inside * own).sum(axes)
            fn = ((1 - inside) * own).sum(axes)
            fp = (false_mass * (1 - own)).sum(axes)
            if self.batch_dice:
                tp, fp, fn = tp.sum(0), fp.sum(0), fn.sum(0)
            dc = (2 * tp + self.smooth) / (2 * tp + fp + fn + self.smooth).clamp_min(1e-8)
            total = total + self.protocol_weight[protocol] * dc.mean()
            present += 1
        return total / present if present else total

    @torch.no_grad()
    def group_counts(self, logits: torch.Tensor, target: torch.Tensor) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """True positives, false positives and false negatives of two groups, bone and disc, for nnU-Net's running
        validation Dice. A voxel is a positive where its set lies inside the group, a negative where its set misses
        it, and does not count where its set straddles it (a CSpineSeg background voxel, for bone)."""

        target = self._labels(target, logits)
        predicted_group = self.group_of_fine[logits.argmax(1)]
        counts = []
        for group in (1, 2):
            predicted = predicted_group == group
            inside, outside = self.set_inside[target, group], self.set_outside[target, group]
            counts.append([int((predicted & inside).sum()), int((predicted & outside).sum()),
                           int((~predicted & inside).sum())])
        tp, fp, fn = (np.array(values) for values in zip(*counts))
        return tp, fp, fn
