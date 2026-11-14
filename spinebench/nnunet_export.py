"""A lighter, faster export of nnU-Net predictions for models with many classes, written against nnU-Net 2.8.1.
B's trainer has 73 output classes, the fine classes, and baseline 4 trains with it too.

nnU-Net's export_prediction_from_logits resamples every class's logits back onto the image's own grid on the CPU, all
classes at once and in float64, and only then takes the argmax. For the largest case in B's smoke test, 73 classes
on a 54 x 819 x 339 grid, the float64 copy alone is 8.8 GB, and a case takes one to two minutes of CPU. nnU-Net's
validation exports up to ten cases at once, with eight worker processes, so B's GPU smoke test ran out of memory on
Kaggle (2026-11-13).

Here each class is resampled in turn, with torch, keeping the argmax as it goes, so only one class's resampled logits
exist at a time; and light_exports() runs at most EXPORT_WORKERS exports at once, with none waiting in the trainer's
validation. The resampling follows nnU-Net's own scheme:
- the same choice of separate-z resampling (nnU-Net's determine_do_sep_z_and_axis);
- linear interpolation in the plane, or in 3D, with the edge value outside: skimage's resize with order 1, mode
  'edge' and no anti-aliasing, which is scipy's zoom with grid_mode, as torch's interpolate with align_corners=False;
- nearest neighbour along a separate z axis, at nnU-Net's own coordinates;
- the result rounded to float16 before the argmax, as nnU-Net stores it.

It computes in float32 where nnU-Net uses float64, so a voxel can differ only where two classes tie at float16
precision: a few voxels in a million in the tests.
"""

from __future__ import annotations

import sys
from contextlib import contextmanager

import numpy as np

MANY_CLASSES = 16  # models with more output classes than this export here; the CSpineSeg models keep nnU-Net's own
EXPORT_WORKERS = 2  # exports at once. In validation no case waits besides them, so about three cases' logits are in
# memory at once rather than five: for B's largest whole-spine case, 6.6 GB rather than 11 GB. That matters when both
# arms of a two-GPU run validate at once.
EXPORT_THREADS = 2  # torch threads per export


def nearest_indices(n_in: int, n_out: int) -> np.ndarray:
    """nnU-Net's order-0 resampling along a separate z axis: scipy's map_coordinates at scale * (i + 0.5) - 0.5, with
    halves rounded up and indices clamped (mode 'nearest')."""

    scale = float(n_in) / n_out
    coordinates = scale * (np.arange(n_out) + 0.5) - 0.5
    return np.clip(np.floor(coordinates + 0.5), 0, n_in - 1).astype(np.int64)


def resample_class(logits, new_shape, axis: int | None):
    """One class's logits, a 3D tensor on the network's grid, resampled to new_shape in float32. axis is the separate
    z axis, or None for 3D linear interpolation. Along a separate axis, nnU-Net's nearest neighbour picks whole
    slices, so the slices are picked first and only they are interpolated in the plane."""

    import torch
    import torch.nn.functional as F

    x = logits.float()
    new_shape = tuple(int(s) for s in new_shape)
    if tuple(x.shape) == new_shape:
        return x
    if axis is None:
        return F.interpolate(x[None, None], size=new_shape, mode="trilinear", align_corners=False)[0, 0]
    moved = x.movedim(axis, 0)
    if moved.shape[0] != new_shape[axis]:
        moved = moved.index_select(0, torch.from_numpy(nearest_indices(moved.shape[0], new_shape[axis])))
    plane = tuple(s for i, s in enumerate(new_shape) if i != axis)
    if tuple(moved.shape[1:]) != plane:
        moved = F.interpolate(moved[:, None], size=plane, mode="bilinear", align_corners=False)[:, 0]
    return moved.movedim(0, axis)


def segmentation_from_logits(logits, new_shape, current_spacing, new_spacing, force_separate_z=None,
                             threads: int = EXPORT_THREADS) -> np.ndarray:
    """The argmax over classes of the logits (classes first) resampled to new_shape, one class at a time. The first
    class wins ties, as numpy's argmax does."""

    import torch
    from nnunetv2.configuration import ANISO_THRESHOLD
    from nnunetv2.preprocessing.resampling.default_resampling import determine_do_sep_z_and_axis

    separate, axis = determine_do_sep_z_and_axis(force_separate_z, current_spacing, new_spacing, ANISO_THRESHOLD)
    axis = axis if separate else None
    previous = torch.get_num_threads()
    torch.set_num_threads(max(1, threads))
    try:
        with torch.inference_mode():
            best = segmentation = None
            for c in range(logits.shape[0]):
                channel = logits[c] if isinstance(logits, torch.Tensor) else torch.from_numpy(np.asarray(logits[c]))
                value = resample_class(channel, new_shape, axis).half()  # nnU-Net keeps the resampled logits in float16
                if best is None:
                    best = value
                    segmentation = torch.zeros(value.shape, dtype=torch.uint8 if logits.shape[0] <= 256 else torch.int32)
                    continue
                better = value > best
                segmentation[better] = c
                best = torch.where(better, value, best)
            return segmentation.numpy()
    finally:
        torch.set_num_threads(previous)


def _supported(configuration_manager) -> tuple[bool, object]:
    """Whether the plans resample logits as reproduced here (nnU-Net's default for probabilities), and the plans'
    force_separate_z."""

    configuration = configuration_manager.configuration
    kwargs = configuration.get("resampling_fn_probabilities_kwargs") or {}
    supported = (configuration.get("resampling_fn_probabilities") == "resample_data_or_seg_to_shape"
                 and not kwargs.get("is_seg", False) and kwargs.get("order", 3) == 1 and kwargs.get("order_z", 0) == 0)
    return supported, kwargs.get("force_separate_z")


def export_prediction_from_logits(predicted_array_or_file, properties_dict: dict, configuration_manager, plans_manager,
                                  dataset_json_dict_or_file, output_file_truncated: str,
                                  save_probabilities: bool = False, num_threads_torch: int = EXPORT_THREADS) -> None:
    """A drop-in for nnU-Net 2.8.1's export_prediction_from_logits: the same arguments, and the same segmentation file.
    It uses nnU-Net's own export for models with MANY_CLASSES classes or fewer, when probabilities are saved, for
    region-based models and for any other resampling than nnU-Net's default."""

    from acvl_utils.cropping_and_padding.bounding_boxes import insert_crop_into_image
    from batchgenerators.utilities.file_and_folder_operations import load_json
    from nnunetv2.inference import export_prediction as nnunet_export

    dataset_json = (load_json(dataset_json_dict_or_file) if isinstance(dataset_json_dict_or_file, str)
                    else dataset_json_dict_or_file)
    label_manager = plans_manager.get_label_manager(dataset_json)
    supported, force_separate_z = _supported(configuration_manager)
    if (save_probabilities or label_manager.has_regions or not supported
            or label_manager.num_segmentation_heads <= MANY_CLASSES):
        return nnunet_export.export_prediction_from_logits(
            predicted_array_or_file, properties_dict, configuration_manager, plans_manager, dataset_json,
            output_file_truncated, save_probabilities, num_threads_torch)

    # As nnU-Net's convert_predicted_logits_to_segmentation_with_correct_shape.
    spacing_transposed = [properties_dict["spacing"][i] for i in plans_manager.transpose_forward]
    shape = properties_dict["shape_after_cropping_and_before_resampling"]
    current_spacing = (configuration_manager.spacing if len(configuration_manager.spacing) == len(shape)
                       else [spacing_transposed[0], *configuration_manager.spacing])
    segmentation = segmentation_from_logits(predicted_array_or_file, shape, current_spacing, spacing_transposed,
                                            force_separate_z, num_threads_torch)
    del predicted_array_or_file
    full = np.zeros(properties_dict["shape_before_cropping"],
                    dtype=np.uint8 if len(label_manager.foreground_labels) < 255 else np.uint16)
    full = insert_crop_into_image(full, segmentation, properties_dict["bbox_used_for_cropping"])
    full = full.transpose(plans_manager.transpose_backward)
    plans_manager.image_reader_writer_class().write_seg(full, output_file_truncated + dataset_json["file_ending"],
                                                       properties_dict)


def _without_waiting(check):
    """nnU-Net's check_workers_alive_and_busy, letting no export wait beyond the pool's own workers."""

    def check_workers_alive_and_busy(export_pool, worker_list, results_list, allowed_num_queued: int = 0):
        return check(export_pool, worker_list, results_list, allowed_num_queued=0)

    return check_workers_alive_and_busy


@contextmanager
def light_exports(module, workers: int | None = None):
    """Within the block, the module (nnU-Net's trainer or predictor module) exports with the function here. With
    workers, for the trainer's validation, the module's default_num_processes is at most that too, since the
    validation sizes its export pool by it; and no export waits beyond those workers (nnU-Net lets two wait). The
    predictor's pool is sized by nnUNetv2_predict's -nps instead, and it sets its torch threads by
    default_num_processes, so leave workers out there."""

    names = ("export_prediction_from_logits",) + (("default_num_processes", "check_workers_alive_and_busy")
                                                  if workers else ())
    saved = {name: getattr(module, name) for name in names if hasattr(module, name)}
    module.export_prediction_from_logits = export_prediction_from_logits
    if "default_num_processes" in saved:
        module.default_num_processes = max(1, min(saved["default_num_processes"], workers))
    if "check_workers_alive_and_busy" in saved:
        module.check_workers_alive_and_busy = _without_waiting(saved["check_workers_alive_and_busy"])
    try:
        yield
    finally:
        for name, value in saved.items():
            setattr(module, name, value)


def main() -> None:
    """nnUNetv2_predict with this export: python -m spinebench.nnunet_export <nnUNetv2_predict's arguments>. Pass
    -nps EXPORT_WORKERS to bound the exports at once."""

    from nnunetv2.inference import predict_from_raw_data

    with light_exports(predict_from_raw_data):
        sys.argv[0] = "nnUNetv2_predict"
        predict_from_raw_data.predict_entry_point()


if __name__ == "__main__":
    main()
