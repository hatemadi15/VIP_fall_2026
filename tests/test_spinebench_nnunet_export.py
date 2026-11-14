from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spinebench import nnunet_export  # noqa: E402


def smooth_logits(rng: np.random.Generator, classes: int, shape: tuple[int, ...]):
    """Logits that vary smoothly in space, so each class wins whole regions, as a trained network's do."""

    torch = pytest.importorskip("torch")
    coarse = torch.from_numpy(rng.standard_normal((classes, *[max(2, s // 6) for s in shape])))
    return (torch.nn.functional.interpolate(coarse[None], size=shape, mode="trilinear")[0] * 4).half()


def test_nearest_indices_match_scipys_order_zero_resampling() -> None:
    from scipy.ndimage import map_coordinates

    for n_in, n_out in ((75, 15), (15, 75), (7, 3), (3, 7), (64, 64), (98, 26)):
        scale = n_in / n_out
        coordinates = scale * (np.arange(n_out) + 0.5) - 0.5
        expected = map_coordinates(np.arange(n_in, dtype=float), [coordinates], order=0, mode="nearest")
        assert np.array_equal(nnunet_export.nearest_indices(n_in, n_out), expected.astype(np.int64)), (n_in, n_out)


@pytest.mark.parametrize("network_shape, network_spacing, new_shape, new_spacing", [
    ((75, 40, 40), (0.8, 0.77, 0.76), (15, 55, 55), (3.99, 0.56, 0.56)),  # CSpineSeg-like: separate z along axis 0
    ((30, 44, 60), (0.8, 0.8, 0.8), (35, 50, 12), (0.7, 0.7, 4.0)),  # separate z along the last axis
    ((27, 70, 30), (0.8, 0.77, 0.76), (30, 90, 40), (0.7, 0.6, 0.6)),  # no separate z: 3D linear
    ((20, 30, 25), (1.0, 1.0, 1.0), (20, 30, 25), (1.0, 1.0, 1.0)),  # the same grid: no resampling
])
def test_one_class_at_a_time_matches_nnunets_resampling_and_argmax(network_shape, network_spacing, new_shape,
                                                                   new_spacing) -> None:
    pytest.importorskip("nnunetv2")
    from nnunetv2.preprocessing.resampling.default_resampling import resample_data_or_seg_to_shape

    logits = smooth_logits(np.random.default_rng(0), 20, network_shape)
    expected = resample_data_or_seg_to_shape(logits.clone(), new_shape, network_spacing, new_spacing, is_seg=False,
                                             order=1, order_z=0, force_separate_z=None).argmax(0)
    got = nnunet_export.segmentation_from_logits(logits, new_shape, network_spacing, new_spacing)
    assert got.shape == expected.shape and got.dtype == np.uint8
    assert (got == expected).mean() >= 0.9999  # it can differ only where two classes tie at float16 precision


def managers(transpose_forward: list[int], network_spacing: list[float], classes: int):
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

    configuration = {
        "data_identifier": "nnUNetPlans_3d_fullres", "preprocessor_name": "DefaultPreprocessor", "batch_size": 2,
        "patch_size": [16, 16, 16], "median_image_size_in_voxels": [16, 16, 16], "spacing": network_spacing,
        "normalization_schemes": ["ZScoreNormalization"], "use_mask_for_norm": [False],
        "resampling_fn_data": "resample_data_or_seg_to_shape", "resampling_fn_seg": "resample_data_or_seg_to_shape",
        "resampling_fn_data_kwargs": {"is_seg": False, "order": 3, "order_z": 0, "force_separate_z": None},
        "resampling_fn_seg_kwargs": {"is_seg": True, "order": 1, "order_z": 0, "force_separate_z": None},
        "resampling_fn_probabilities": "resample_data_or_seg_to_shape",
        "resampling_fn_probabilities_kwargs": {"is_seg": False, "order": 1, "order_z": 0, "force_separate_z": None},
        "architecture": {"network_class_name": "unused", "arch_kwargs": {}, "_kw_requires_import": []},
        "batch_dice": False}
    plans = {"dataset_name": "Dataset999_Export", "plans_name": "nnUNetResEncUNetMPlans",
             "original_median_spacing_after_transp": [1.0, 1.0, 1.0], "original_median_shape_after_transp": [16, 16, 16],
             "image_reader_writer": "SimpleITKIO", "transpose_forward": transpose_forward,
             "transpose_backward": [int(i) for i in np.argsort(transpose_forward)],
             "configurations": {"3d_fullres": configuration}, "experiment_planner_used": "nnUNetPlannerResEncM",
             "label_manager": "LabelManager", "foreground_intensity_properties_per_channel": {}}
    plans_manager = PlansManager(plans)
    dataset_json = {"labels": {"background": 0, **{f"class_{i}": i for i in range(1, classes)}},
                    "channel_names": {"0": "MR"}, "file_ending": ".nii.gz"}
    return plans_manager, plans_manager.get_configuration("3d_fullres"), dataset_json


@pytest.mark.parametrize("classes", [20, 5])
def test_the_export_writes_the_file_nnunets_export_writes(tmp_path: Path, classes: int) -> None:
    """The drop-in against nnU-Net's own export, as B's validation calls it: an image stored with thick slices on its
    last axis, transposed and cropped by nnU-Net's preprocessing. Five classes take nnU-Net's own export."""

    pytest.importorskip("nnunetv2")
    sitk = pytest.importorskip("SimpleITK")
    from nnunetv2.inference.export_prediction import export_prediction_from_logits as nnunet_export_function

    transpose_forward = [2, 0, 1]
    plans_manager, configuration_manager, dataset_json = managers(transpose_forward, [0.8, 0.6, 0.6], classes)
    spacing = [0.6, 0.6, 3.0]  # the stored image's, in numpy's axis order
    shape_before_cropping = [30, 24, 40]  # after nnU-Net's transpose, as its preprocessing records it
    bbox = [[2, 28], [1, 23], [3, 38]]
    cropped = [b - a for a, b in bbox]
    network_shape = (round(cropped[0] * 3.0 / 0.8), cropped[1], cropped[2])
    properties = {"spacing": spacing, "shape_before_cropping": shape_before_cropping, "bbox_used_for_cropping": bbox,
                  "shape_after_cropping_and_before_resampling": cropped,
                  "sitk_stuff": {"spacing": tuple(reversed(spacing)), "origin": (1.0, 2.0, 3.0),
                                 "direction": (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)}}
    logits = smooth_logits(np.random.default_rng(1), classes, network_shape)
    nnunet_export_function(logits.clone(), properties, configuration_manager, plans_manager, dataset_json,
                           str(tmp_path / "nnunet"))
    nnunet_export.export_prediction_from_logits(logits.clone(), properties, configuration_manager, plans_manager,
                                                dataset_json, str(tmp_path / "light"))
    expected, got = (sitk.ReadImage(str(tmp_path / f"{name}.nii.gz")) for name in ("nnunet", "light"))
    assert got.GetSize() == expected.GetSize() and got.GetSpacing() == expected.GetSpacing()
    assert got.GetOrigin() == expected.GetOrigin()
    expected, got = sitk.GetArrayFromImage(expected), sitk.GetArrayFromImage(got)
    assert expected.shape == (24, 40, 30)  # the stored image's own shape again
    assert len(np.unique(expected)) > 3  # several classes won somewhere, so the comparison means something
    if classes <= nnunet_export.MANY_CLASSES:
        assert np.array_equal(got, expected)
    else:
        assert (got == expected).mean() >= 0.9999


def test_bs_validation_runs_nnunets_with_the_light_export(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("nnunetv2")
    import importlib

    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

    from spinebench import b_trainer

    trainer_module = importlib.import_module("nnunetv2.training.nnUNetTrainer.nnUNetTrainer")
    seen = {}
    queued = []

    def nnunets_check(export_pool, worker_list, results_list, allowed_num_queued: int = 0) -> bool:
        queued.append(allowed_num_queued)
        return False

    def nnunets_validation(self, save_probabilities: bool = False) -> None:
        seen["export"] = trainer_module.export_prediction_from_logits
        seen["pool"] = trainer_module.default_num_processes
        trainer_module.check_workers_alive_and_busy(None, [], [], allowed_num_queued=2)  # as nnU-Net calls it

    monkeypatch.setattr(nnUNetTrainer, "perform_actual_validation", nnunets_validation)
    monkeypatch.setattr(trainer_module, "check_workers_alive_and_busy", nnunets_check)
    before = (trainer_module.export_prediction_from_logits, trainer_module.default_num_processes,
              trainer_module.check_workers_alive_and_busy)
    for arm in (b_trainer.nnUNetTrainer_spinebenchB, b_trainer.nnUNetTrainer_spinebenchB_uniform):
        trainer = object.__new__(arm)
        trainer.local_rank = 1  # not the first process: B's summary step is skipped
        trainer.perform_actual_validation()
        assert seen == {"export": nnunet_export.export_prediction_from_logits, "pool": nnunet_export.EXPORT_WORKERS}
    assert queued == [0, 0]  # no export waits beyond the pool's workers
    assert (trainer_module.export_prediction_from_logits, trainer_module.default_num_processes,
            trainer_module.check_workers_alive_and_busy) == before


def test_light_exports_swaps_the_export_and_bounds_the_pool_only_while_active() -> None:
    def original(*args):
        return "nnunet"

    def check(export_pool, worker_list, results_list, allowed_num_queued=0):
        return allowed_num_queued

    module = types.SimpleNamespace(export_prediction_from_logits=original, default_num_processes=8,
                                   check_workers_alive_and_busy=check)
    with nnunet_export.light_exports(module, workers=2):
        assert module.export_prediction_from_logits is nnunet_export.export_prediction_from_logits
        assert module.default_num_processes == 2
        assert module.check_workers_alive_and_busy(None, [], [], allowed_num_queued=2) == 0
    assert module.export_prediction_from_logits is original and module.default_num_processes == 8
    assert module.check_workers_alive_and_busy is check
    with nnunet_export.light_exports(module):  # the predictor: its pool is sized by -nps, so its default stays
        assert module.default_num_processes == 8 and module.check_workers_alive_and_busy is check
        assert module.export_prediction_from_logits is nnunet_export.export_prediction_from_logits
    with pytest.raises(RuntimeError), nnunet_export.light_exports(module, workers=2):
        raise RuntimeError("an export failed")
    assert module.export_prediction_from_logits is original and module.default_num_processes == 8
    assert module.check_workers_alive_and_busy is check
