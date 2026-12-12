from __future__ import annotations

import sys
import time
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spinebench import kaggle, splits  # noqa: E402


def touch(path: Path, text: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_inputs_are_found_by_content_in_either_mount_layout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kaggle, "INPUT", tmp_path)
    data = tmp_path / "datasets" / "hatemmadi" / "duke-cspineseg-private"
    touch(data / "CSpineSeg_mask_provenance.csv")
    touch(data / "DukeCSpineSeg_segmentation" / "predictions" / "totalspineseg" / "decoy.nii.gz")  # never searched
    run = tmp_path / "notebooks" / "someone" / "tss-run" / "predictions" / "totalspineseg"
    touch(run / "a.nii.gz")
    touch(tmp_path / "old-layout" / "predictions" / "nnunet-gold" / "b.nii.gz")
    touch(tmp_path / "x" / "y" / "predictions" / "nnunet-mix" / "c.nii.gz")
    assert kaggle.cspineseg_root() == data
    assert kaggle.first("predictions/totalspineseg", depth=6) == run
    assert [p.name for p in kaggle.find_all("predictions/nnunet-*", depth=6)] == ["nnunet-gold", "nnunet-mix"]
    assert kaggle.first("nothing-here") is None


def test_copy_missing_keeps_what_is_already_there(tmp_path: Path) -> None:
    touch(tmp_path / "old" / "a.nii.gz", "old")
    touch(tmp_path / "old" / "sub" / "b.nii.gz", "old")
    touch(tmp_path / "new" / "a.nii.gz", "new")
    assert kaggle.copy_missing(tmp_path / "old", tmp_path / "new") == 1
    assert (tmp_path / "new" / "a.nii.gz").read_text() == "new" and (tmp_path / "new" / "sub" / "b.nii.gz").exists()


def test_copy_missing_copies_many_files_at_once_and_each_once(tmp_path: Path) -> None:
    for i in range(60):
        touch(tmp_path / "part" / f"folder_{i % 7}" / "deeper" / f"case_{i}.b2nd", str(i))
    assert kaggle.copy_missing(tmp_path / "part", tmp_path / "joined", workers=4) == 60
    assert kaggle.copy_missing(tmp_path / "part", tmp_path / "joined", workers=4) == 0
    copied = sorted((tmp_path / "joined").rglob("*.b2nd"))
    assert len(copied) == 60 and all(p.read_text() == p.stem.split("_")[1] for p in copied)


def test_niftis_a_kaggle_dataset_stored_uncompressed_get_their_nii_gz_names_back(tmp_path: Path,
                                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    """hatemmadi/spinebench-b-data holds its label maps and test images as .nii: Kaggle stores the .nii.gz files a
    dataset is given uncompressed. nnU-Net looks for .nii.gz, so they are compressed back as they are copied in."""

    import gzip

    nifti = bytes(range(256)) * 40  # stands for an uncompressed image
    dataset = tmp_path / "input" / "datasets" / "hatemmadi" / "spinebench-b-data"
    preprocessed = dataset / "nnUNet_preprocessed" / "Dataset201_SpineB"
    touch(preprocessed / f"{kaggle.PLANS}.json", "plans")
    (preprocessed / "gt_segmentations").mkdir(parents=True)
    (preprocessed / "gt_segmentations" / "B_0001.nii").write_bytes(nifti)
    touch(preprocessed / "nnUNetPlans_3d_fullres" / "B_0001.b2nd", "data")
    monkeypatch.setattr(kaggle, "INPUT", tmp_path / "input")
    assert kaggle.merge_preprocessed(tmp_path / "copy") == 1
    copied = tmp_path / "copy" / "Dataset201_SpineB"
    assert gzip.decompress((copied / "gt_segmentations" / "B_0001.nii.gz").read_bytes()) == nifti
    assert not (copied / "gt_segmentations" / "B_0001.nii").exists()
    assert (copied / "nnUNetPlans_3d_fullres" / "B_0001.b2nd").read_text() == "data"
    assert kaggle.copy_missing(dataset / "nnUNet_preprocessed", tmp_path / "copy", gzip_nii=True) == 0

    images = dataset / "nnUNet_raw" / "Dataset201_SpineB" / "imagesTs"
    images.mkdir(parents=True)
    (images / "B_2000_0000.nii").write_bytes(nifti)
    usable = kaggle.with_nii_gz(images, tmp_path / "scratch" / "imagesTs")
    assert usable == tmp_path / "scratch" / "imagesTs"
    assert gzip.decompress((usable / "B_2000_0000.nii.gz").read_bytes()) == nifti
    packed = tmp_path / "notebook-output" / "imagesTs"  # a notebook's own output keeps .nii.gz: used as it is
    packed.mkdir(parents=True)
    (packed / "B_2000_0000.nii.gz").write_bytes(gzip.compress(nifti))
    assert kaggle.with_nii_gz(packed, tmp_path / "unused") == packed and not (tmp_path / "unused").exists()


def test_nnunet_runs_with_pytorchs_expandable_memory_segments(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.delenv("PYTHONUNBUFFERED", raising=False)
    env = kaggle.nnunet_env(Path("raw"), Path("pre"), Path("res"))
    assert env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True" and env["nnUNet_results"] == "res"
    assert env["PYTHONUNBUFFERED"] == "1"
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:512")  # a setting already made is kept
    assert kaggle.nnunet_env(Path("raw"), Path("pre"), Path("res"))["PYTORCH_CUDA_ALLOC_CONF"] == "max_split_size_mb:512"


def test_the_generated_trainer_checkpoints_often_and_takes_smoke_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    import inspect

    class FakeTrainer:  # stands in for nnU-Net 2.8.1's nnUNetTrainer, which needs a GPU stack to import
        def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, device: str = "cuda"):
            # nnU-Net records the arguments by looking up each name of the subclass's signature in its own locals.
            self.my_init_kwargs = {}
            for k in inspect.signature(self.__init__).parameters.keys():
                self.my_init_kwargs[k] = locals()[k]
            self.save_every, self.num_epochs, self.num_iterations_per_epoch, self.num_val_iterations_per_epoch = 50, 1000, 250, 50

    module = types.ModuleType("nnunetv2.training.nnUNetTrainer.nnUNetTrainer")
    module.nnUNetTrainer = FakeTrainer
    torch = types.ModuleType("torch")
    torch.device = str
    for name in ("nnunetv2", "nnunetv2.training", "nnunetv2.training.nnUNetTrainer"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "nnunetv2.training.nnUNetTrainer.nnUNetTrainer", module)
    monkeypatch.setitem(sys.modules, "torch", torch)
    namespace: dict = {}
    exec(compile(kaggle.trainer_source(), "spinebench_trainer.py", "exec"), namespace)
    trainer_class = namespace[kaggle.TRAINER]
    for variable in ("SPINEBENCH_EPOCHS", "SPINEBENCH_ITERATIONS", "SPINEBENCH_VAL_ITERATIONS", "SPINEBENCH_SAVE_EVERY"):
        monkeypatch.delenv(variable, raising=False)
    trainer = trainer_class(plans={}, configuration="3d_fullres", fold=0, dataset_json={}, device="cuda")  # as nnU-Net calls it
    assert (trainer.save_every, trainer.num_epochs) == (10, 1000)
    assert trainer.my_init_kwargs["configuration"] == "3d_fullres"  # nnU-Net's predictor reads it from the checkpoint
    monkeypatch.setenv("SPINEBENCH_EPOCHS", "2")
    monkeypatch.setenv("SPINEBENCH_ITERATIONS", "2")
    smoke = trainer_class({}, "3d_fullres", 0, {})
    assert (smoke.num_epochs, smoke.num_iterations_per_epoch) == (2, 2)
    assert "nnUNetTrainer_Xepochs" in kaggle.trainer_source("nnUNetTrainer_250epochs")


def test_run_until_stops_work_at_the_time_budget() -> None:
    quick = ([sys.executable, "-c", "pass"], None)
    slow = ([sys.executable, "-c", "import time; time.sleep(120)"], None)
    started = time.time()
    assert kaggle.run_until([quick], time.time() + 60, poll=0.1) == [0]
    assert kaggle.run_until([slow], time.time() + 1, poll=0.1) == [None]
    assert time.time() - started < 20


def test_fold_folders_follow_nnunets_naming(tmp_path: Path) -> None:
    fold = tmp_path / "Dataset101_CSpineSegGold" / f"{kaggle.TRAINER}__{kaggle.PLANS}__{kaggle.CONFIGURATION}" / "fold_0"
    fold.mkdir(parents=True)
    assert kaggle.fold_dir(tmp_path, 101, 0) == fold and kaggle.fold_dir(tmp_path, 101, 1) is None


def test_the_newest_training_log_is_found_by_its_date_not_by_its_name_as_text(tmp_path: Path) -> None:
    assert kaggle.latest_training_log(tmp_path) is None
    for name in ("training_log_2026_12_6_21_21_48.txt", "training_log_2026_12_7_08_37_53.txt",
                 "training_log_2026_12_12_00_37_19.txt"):
        (tmp_path / name).write_text("Epoch time: 370.00 s\n", encoding="utf-8")
    assert kaggle.latest_training_log(tmp_path) == tmp_path / "training_log_2026_12_12_00_37_19.txt"


MODEL = f"Dataset102_CSpineSegMix/{kaggle.TRAINER}__{kaggle.PLANS}__{kaggle.CONFIGURATION}"


def test_folds_trained_in_separate_notebooks_are_merged_for_prediction(tmp_path: Path,
                                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kaggle, "INPUT", tmp_path / "input")
    monkeypatch.setattr(kaggle, "SCRATCH", tmp_path / "scratch")
    one = tmp_path / "input" / "mix-f01" / "nnUNet_results" / MODEL
    touch(one / "plans.json", "plans")
    touch(one / "fold_0" / "checkpoint_final.pth", "f01")
    touch(one / "fold_1" / "checkpoint_final.pth", "f01")
    touch(one / "fold_2" / "checkpoint_latest.pth", "a stray, unfinished fold 2")
    two = tmp_path / "input" / "mix-f23" / "nnUNet_results" / MODEL
    touch(two / "plans.json", "plans")
    touch(two / "fold_2" / "checkpoint_final.pth", "f23")
    touch(two / "fold_3" / "checkpoint_final.pth", "f23")
    assert kaggle.merged_results() is not None
    merged = kaggle.merged_results() / MODEL  # a second call in the same session reuses the links
    assert sorted(p.name for p in merged.glob("fold_*")) == ["fold_0", "fold_1", "fold_2", "fold_3"]
    assert (merged / "fold_2" / "checkpoint_final.pth").read_text() == "f23"  # the finished copy wins
    assert (merged / "fold_0" / "checkpoint_final.pth").read_text() == "f01"
    touch(two / "plans.json", "other plans")
    with pytest.raises(SystemExit, match="different plans"):
        kaggle.merged_results()


def test_one_attached_training_output_is_used_as_it_is(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kaggle, "INPUT", tmp_path / "input")
    assert kaggle.merged_results() is None
    touch(tmp_path / "input" / "run" / "nnUNet_results" / MODEL / "fold_0" / "checkpoint_final.pth")
    assert kaggle.merged_results() == tmp_path / "input" / "run" / "nnUNet_results"


def test_two_datasets_train_side_by_side_and_finished_folds_are_skipped(tmp_path: Path,
                                                                        monkeypatch: pytest.MonkeyPatch,
                                                                        capsys: pytest.CaptureFixture) -> None:
    monkeypatch.setattr(kaggle, "INPUT", tmp_path / "input")
    monkeypatch.setattr(kaggle, "WORKING", tmp_path / "working")
    monkeypatch.setattr(kaggle, "SCRATCH", tmp_path / "scratch")
    monkeypatch.setattr(kaggle, "pip", lambda *requirements: None)
    monkeypatch.setattr(kaggle, "nnunet_trainer", lambda trainer, base="": kaggle.TRAINER)
    monkeypatch.setattr(kaggle, "merge_preprocessed", lambda destination: 2)
    monkeypatch.setattr(kaggle, "has_gpu", lambda: 2)
    launched = []

    def run_until(commands, stop_at, **options):
        launched.extend((command, env["CUDA_VISIBLE_DEVICES"]) for command, env in commands)
        return [0] * len(commands)

    monkeypatch.setattr(kaggle, "run_until", run_until)
    previous = tmp_path / "input" / "own-earlier-version" / "nnUNet_results" / MODEL / "fold_4"
    touch(previous / "checkpoint_latest.pth")
    kaggle.stage_nnunet_train(dataset_id=(101, 102), folds=(4,))
    assert [(c[1], c[3], c[-1], gpu) for c, gpu in launched] == [("101", "4", kaggle.TRAINER, "0"),
                                                                 ("102", "4", "--c", "1")]
    printed = capsys.readouterr().out
    assert "resuming: copied 1 files" in printed and "dataset 102 fold 4: finished" in printed
    touch(tmp_path / "working" / "nnUNet_results" / MODEL / "fold_4" / "checkpoint_final.pth")
    touch(tmp_path / "working" / "nnUNet_results" / MODEL / "fold_4" / "validation" / "summary.json")
    launched.clear()
    kaggle.stage_nnunet_train(dataset_id=102, folds=(4,))
    assert not launched and "fold 4 already finished" in capsys.readouterr().out


def test_a_trained_fold_whose_validation_did_not_finish_is_validated_again(tmp_path: Path,
                                                                          monkeypatch: pytest.MonkeyPatch,
                                                                          capsys: pytest.CaptureFixture) -> None:
    """A session whose time runs out during the validation after training leaves checkpoint_final.pth without the
    validation's summary. The next session runs the validation alone (--val) instead of skipping the fold."""

    monkeypatch.setattr(kaggle, "INPUT", tmp_path / "input")
    monkeypatch.setattr(kaggle, "WORKING", tmp_path / "working")
    monkeypatch.setattr(kaggle, "SCRATCH", tmp_path / "scratch")
    monkeypatch.setattr(kaggle, "pip", lambda *requirements: None)
    monkeypatch.setattr(kaggle, "nnunet_trainer", lambda trainer, base="": kaggle.B_TRAINERS.get(trainer, kaggle.TRAINER))
    monkeypatch.setattr(kaggle, "merge_preprocessed", lambda destination: 2)
    monkeypatch.setattr(kaggle, "has_gpu", lambda: 2)
    launched = []

    def run_until(commands, stop_at, restarts=None, **options):
        launched.extend((command, restart) for (command, _), (restart, _) in zip(commands, restarts))
        return [0] * len(commands)

    monkeypatch.setattr(kaggle, "run_until", run_until)
    plans = f"{kaggle.PLANS}__{kaggle.CONFIGURATION}"
    b_arm = tmp_path / "input" / "earlier" / "nnUNet_results" / "Dataset201_SpineB" / f"{kaggle.B_TRAINERS['b']}__{plans}"
    uniform_arm = b_arm.parent / f"{kaggle.B_TRAINERS['b-uniform']}__{plans}"
    for arm in (b_arm, uniform_arm):
        touch(arm / "fold_0" / "checkpoint_final.pth")
    touch(b_arm / "fold_0" / "validation" / "summary.json")  # nnU-Net's summary, but not yet B's own
    touch(uniform_arm / "fold_0" / "validation" / "summary_b.json")  # this arm's validation finished
    kaggle.stage_nnunet_train(dataset_id=201, trainer=("b", "b-uniform"), folds=(0,))
    assert [(command[-2], command[-1], restart[-1]) for command, restart in launched] == [
        (kaggle.B_TRAINERS["b"], "--val", "--val")]
    printed = capsys.readouterr().out
    assert "validating: nnUNetv2_train 201" in printed and f"{kaggle.B_TRAINERS['b-uniform']} fold 0 already finished" in printed

    launched.clear()  # a reference model's fold: nnU-Net's own summary.json marks its validation as done
    reference = tmp_path / "working" / "nnUNet_results" / "Dataset101_Gold" / f"{kaggle.TRAINER}__{plans}" / "fold_1"
    touch(reference / "checkpoint_final.pth")
    kaggle.stage_nnunet_train(dataset_id=101, folds=(1,))
    assert [command[-1] for command, _ in launched] == ["--val"]
    touch(reference / "validation" / "summary.json")
    launched.clear()
    kaggle.stage_nnunet_train(dataset_id=101, folds=(1,))
    assert not launched and "fold 1 already finished" in capsys.readouterr().out


def test_a_resumed_session_stops_rather_than_start_a_run_afresh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                capsys: pytest.CaptureFixture) -> None:
    """With resume=True, a run with no checkpoint to continue from stops the session before anything trains: its
    earlier output was not attached. Runs that continue, or only validate, are fine."""

    monkeypatch.setattr(kaggle, "INPUT", tmp_path / "input")
    monkeypatch.setattr(kaggle, "WORKING", tmp_path / "working")
    monkeypatch.setattr(kaggle, "SCRATCH", tmp_path / "scratch")
    monkeypatch.setattr(kaggle, "pip", lambda *requirements: None)
    monkeypatch.setattr(kaggle, "nnunet_trainer", lambda trainer, base="": kaggle.B_TRAINERS.get(trainer, kaggle.TRAINER))
    monkeypatch.setattr(kaggle, "merge_preprocessed", lambda destination: 2)
    monkeypatch.setattr(kaggle, "has_gpu", lambda: 2)
    launched = []
    monkeypatch.setattr(kaggle, "run_until", lambda commands, stop_at, **options: launched.extend(commands) or
                        [None] * len(commands))
    plans = f"{kaggle.PLANS}__{kaggle.CONFIGURATION}"
    b_arm = tmp_path / "input" / "session-1" / "nnUNet_results" / "Dataset201_SpineB" / f"{kaggle.B_TRAINERS['b']}__{plans}"
    touch(b_arm / "fold_0" / "checkpoint_latest.pth")  # b-uniform's output is missing
    with pytest.raises(SystemExit, match=f"{kaggle.B_TRAINERS['b-uniform']} fold 0 would start afresh"):
        kaggle.stage_nnunet_train(dataset_id=201, trainer=("b", "b-uniform"), folds=(0,), resume=True)
    assert not launched
    touch(b_arm.parent / f"{kaggle.B_TRAINERS['b-uniform']}__{plans}" / "fold_0" / "checkpoint_latest.pth")
    kaggle.stage_nnunet_train(dataset_id=201, trainer=("b", "b-uniform"), folds=(0,), resume=True)
    assert [command[-1] for command, _ in launched] == ["--c", "--c"]
    assert "resuming: copied 1 files" in capsys.readouterr().out  # b's checkpoint was copied by the first call


def checkpoint(path: Path, epoch: int) -> Path:
    """A small checkpoint like nnU-Net's, which stores the epoch training continues from as current_epoch."""

    torch = pytest.importorskip("torch")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"current_epoch": epoch, "network_weights": {"w": torch.zeros(4)}}, path)
    return path


def test_copy_results_takes_each_fold_whole_from_the_output_that_got_furthest(tmp_path: Path,
                                                                             capsys: pytest.CaptureFixture) -> None:
    """With an earlier session attached beside a later one, each fold comes from the one that got furthest, in
    whichever order they are found: a finished validation beats a finished training, which beats a later epoch.
    Copied file by file, the first output by name, the earlier session, gave its checkpoint_latest.pth."""

    model = f"{kaggle.TRAINER}__{kaggle.PLANS}__{kaggle.CONFIGURATION}"
    first, second, third = (tmp_path / "input" / name / "nnUNet_results" for name in ("train", "train-s2", "train-s3"))
    for root in (first, second):
        for dataset in ("Dataset111_Gold", "Dataset112_Silver"):
            touch(root / dataset / model / "dataset.json")
    gold, silver = f"Dataset111_Gold/{model}/fold_0", f"Dataset112_Silver/{model}/fold_0"
    checkpoint(first / gold / "checkpoint_latest.pth", 130)
    touch(first / gold / "training_log_1.txt")
    checkpoint(first / silver / "checkpoint_latest.pth", 140)
    checkpoint(first / f"Dataset111_Gold/{model}/fold_1" / "checkpoint_latest.pth", 50)  # in no later session
    checkpoint(second / gold / "checkpoint_latest.pth", 240)
    touch(second / gold / "training_log_1.txt")
    touch(second / gold / "training_log_2.txt")
    touch(second / silver / "checkpoint_final.pth")  # trained; nnU-Net then deletes checkpoint_latest.pth
    touch(second / silver / "validation" / "case_1.nii.gz")  # the time budget stopped the validation

    for order in ((first, second), (second, first)):
        out = tmp_path / f"out-{order[0].parent.name}"
        assert kaggle.copy_results(list(order), out) == 8  # 2 model files, 3 + 2 fold files from second, 1 from first
        assert kaggle.checkpoint_epoch(out / gold / "checkpoint_latest.pth") == 240
        assert (out / gold / "training_log_2.txt").is_file()
        assert (out / silver / "checkpoint_final.pth").is_file()
        assert not (out / silver / "checkpoint_latest.pth").exists()  # the fold is not mixed with the first's files
        assert kaggle.checkpoint_epoch(out / f"Dataset111_Gold/{model}/fold_1" / "checkpoint_latest.pth") == 50
        assert (out / "Dataset112_Silver" / model / "dataset.json").is_file()
    printed = capsys.readouterr().out
    assert f"{gold}: from train-s2 (epoch 240), the furthest of the attached outputs (train: epoch 130)" in printed
    assert f"{silver}: from train-s2 (trained)" in printed

    assert kaggle.checkpoint_epoch(touch(tmp_path / "unreadable.pth")) == -1  # ranks below every readable one
    assert kaggle.checkpoint_epoch(tmp_path / "missing.pth") == -1
    touch(third / silver / "checkpoint_final.pth")
    touch(third / silver / "validation" / "summary.json")
    out = tmp_path / "out-validated"
    kaggle.copy_results([first, second, third], out)
    assert (out / silver / "validation" / "summary.json").is_file()
    assert not (out / silver / "validation" / "case_1.nii.gz").exists()
    assert f"{silver}: from train-s3 (validated)" in capsys.readouterr().out


def test_a_resumed_session_continues_from_the_furthest_attached_session(tmp_path: Path,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kaggle, "INPUT", tmp_path / "input")
    monkeypatch.setattr(kaggle, "WORKING", tmp_path / "working")
    monkeypatch.setattr(kaggle, "SCRATCH", tmp_path / "scratch")
    monkeypatch.setattr(kaggle, "pip", lambda *requirements: None)
    monkeypatch.setattr(kaggle, "nnunet_trainer", lambda trainer, base="": kaggle.TRAINER)
    monkeypatch.setattr(kaggle, "merge_preprocessed", lambda destination: 2)
    monkeypatch.setattr(kaggle, "has_gpu", lambda: 2)
    launched = []
    monkeypatch.setattr(kaggle, "run_until", lambda commands, stop_at, **options: launched.extend(commands) or
                        [None] * len(commands))
    for session, epoch in (("indomain-train-f0", 130), ("indomain-train-f0-s2", 240)):
        checkpoint(tmp_path / "input" / "notebooks" / "hatemmadi" / session / "nnUNet_results" / MODEL / "fold_0" /
                   "checkpoint_latest.pth", epoch)
    kaggle.stage_nnunet_train(dataset_id=102, folds=(0,), resume=True)
    assert [command[-1] for command, _ in launched] == ["--c"]
    assert kaggle.checkpoint_epoch(tmp_path / "working" / "nnUNet_results" / MODEL / "fold_0" /
                                   "checkpoint_latest.pth") == 240


def test_an_attached_manifest_is_used_only_if_its_hash_matches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kaggle, "INPUT", tmp_path)
    rows = [{"series_submitter_id": "S1", "patient_id": "P1", "image_file": "a.nii.gz", "mask_file": "a_SEG.nii.gz",
             "provenance": "expert", "role": "test", "fc_gold_split": "test", "fc_mix_split": "test", "practice": ""}]
    digest = splits.write_manifest(rows, tmp_path / "splits-run" / "splits" / kaggle.MANIFEST)
    monkeypatch.setattr(kaggle, "MANIFEST_SHA256", digest)
    assert kaggle.manifest() == rows
    monkeypatch.setattr(kaggle, "MANIFEST_SHA256", "0" * 64)
    with pytest.raises(SystemExit, match="CSpineSeg_mask_provenance"):  # it would rebuild, and needs the data for that
        kaggle.manifest()
    with pytest.raises(SystemExit, match="Unknown stage"):
        kaggle.run("train-everything")


def test_the_notebooks_loader_cell_finds_the_code_dataset_in_a_fresh_interpreter(tmp_path: Path) -> None:
    import json
    import shutil
    import subprocess

    cells = json.loads((ROOT / "kaggle" / "spinebench_on_kaggle.ipynb").read_text())["cells"]
    settings, loader = "".join(cells[1]["source"]), "".join(cells[2]["source"])
    assert "STAGE" in settings and "OPTIONS" in settings
    code = tmp_path / "input" / "datasets" / "hatemmadi" / "spinebench-code"  # Kaggle unpacks it flat
    shutil.copytree(ROOT / "spinebench", code, ignore=shutil.ignore_patterns("__pycache__"))
    script = loader.replace('"/kaggle/input"', repr(str(tmp_path / "input"))).replace('"/tmp/pkg', f'"{tmp_path}/pkg')
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert "from" in result.stdout and str(code) in result.stdout


def test_tool_runs_record_package_versions_and_model_hashes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import csv
    import hashlib
    import json

    monkeypatch.setattr(kaggle, "WORKING", tmp_path / "working")
    weights = tmp_path / "home" / ".models" / "fold_0" / "checkpoint_final.pth"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"w" * (2 ** 20 + 1))
    (weights.parent / "plans.pth").write_bytes(b"small")  # under 1 MB: not a model file
    out = tmp_path / "working" / "predictions" / "tool" / "provenance" / "run1"
    kaggle.record_environment(out, [tmp_path / "home", tmp_path / "missing"])
    rows = list(csv.DictReader((out / "weights.csv").open()))
    assert [(Path(r["file"]).name, r["sha256"]) for r in rows] == [
        ("checkpoint_final.pth", hashlib.sha256(weights.read_bytes()).hexdigest())]
    assert "pytest==" in (out / "environment.txt").read_text()
    assert kaggle.package_dirs(("json", "no_such_package_here")) == [Path(p) for p in json.__path__]


def test_exams_nnunet_cannot_take_are_listed_in_the_output_not_the_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                         capsys: pytest.CaptureFixture) -> None:
    from spinebench import nnunet

    def refuse(*args, **kwargs):
        raise SystemExit("1 exams could not be written:\n  SERIES-0001: shape (6, 6, 4) vs (6, 6, 5)")

    for name, value in (("WORKING", tmp_path / "working"), ("SCRATCH", tmp_path / "scratch"), ("pip", lambda *a: None),
                        ("manifest", lambda: []), ("cspineseg_root", lambda: tmp_path)):
        monkeypatch.setattr(kaggle, name, value)
    monkeypatch.setattr(nnunet, "write_dataset", refuse)
    with pytest.raises(SystemExit) as error:
        kaggle.stage_nnunet_prepare()
    assert "SERIES-0001" not in str(error.value) + capsys.readouterr().out
    assert "SERIES-0001" in (tmp_path / "working" / "nnunet_problems.csv").read_text()


def test_the_run_log_summary_gives_the_spread_of_seconds_per_exam(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    import csv

    from spinebench import tools

    def row(stem: str, status: str, **fields: str) -> dict:
        return {**dict.fromkeys(tools.LOG_COLUMNS, ""), "stem": stem, "status": status, **fields}

    rows = [row("a", "ok", seconds="116", values="main:0 1 2"), row("b", "failed", message="exit 1; no output"),
            row("c", "failed", message="Traceback ... ImportError"),
            row("b", "ok", seconds="40", values="main:0 1 2")]  # b failed, and the next session retried it
    with (tmp_path / "run_log.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tools.LOG_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    kaggle.report_run_log(tmp_path / "run_log.csv")
    printed = capsys.readouterr().out
    assert "2 exams ok, 1 failed, 1 retry" in printed and "median 78, min 40, max 116" in printed
    assert "not in the label map: none" in printed and "ImportError" in printed


def test_a_failed_command_is_started_again_and_usage_is_reported(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    marker = tmp_path / "tried"
    script = f"import pathlib, sys; p = pathlib.Path({str(marker)!r}); sys.exit(0) if p.exists() else (p.touch(), sys.exit(3))"
    flaky = ([sys.executable, "-c", script], None)  # fails the first time, then succeeds
    assert kaggle.run_until([flaky], time.time() + 60, poll=0.1) == [3]
    marker.unlink()
    assert kaggle.run_until([flaky], time.time() + 60, poll=0.1, tries=2) == [0]
    assert "starting it again" in capsys.readouterr().out
    slow = ([sys.executable, "-c", "import time; time.sleep(0.5)"], None)
    assert kaggle.run_until([slow], time.time() + 60, poll=0.1, report_every=0.1) == [0]
    printed = capsys.readouterr().out
    assert "CPU load" in printed
    if Path("/proc/meminfo").exists():
        assert "GB in use" in printed


def test_untuned_rules_never_score_test_exams() -> None:
    with pytest.raises(SystemExit, match="development exams only"):
        kaggle.stage_score(allow_untuned=True, role="test")


def test_demo_scans_are_fold_0_validation_development_exams_never_test_exams(tmp_path: Path,
                                                                            monkeypatch: pytest.MonkeyPatch,
                                                                            capsys: pytest.CaptureFixture) -> None:
    """Exams from B's fold 0 validation set, as CSpineSeg stores them: a test exam is never taken, nor one too long
    to segment quickly; every copy is gzipped; the log names no exam."""

    import json

    nib = pytest.importorskip("nibabel")
    import numpy as np

    monkeypatch.setattr(kaggle, "INPUT", tmp_path / "input")
    monkeypatch.setattr(kaggle, "WORKING", tmp_path / "working")
    prepared = tmp_path / "input" / "notebooks" / "hatemmadi" / "spinebench-indomain-prepare-111"
    touch(prepared / "nnUNet_preprocessed" / "Dataset111_CSpineSegDevBFolds" / "splits_final.json",
          json.dumps([{"train": ["CSPINE_0001"], "val": ["CSPINE_0002", "CSPINE_0003", "CSPINE_0004", "CSPINE_0005"]}]))
    touch(prepared / "nnUNet_raw" / "Dataset111_CSpineSegDevBFolds" / "case_id_mapping.json",
          json.dumps([{"case_id": f"CSPINE_000{k}", "series_submitter_id": f"S{k}"} for k in range(1, 6)]))
    root = tmp_path / "input" / "datasets" / "hatemmadi" / "duke-cspineseg-private"
    touch(root / "CSpineSeg_mask_provenance.csv")
    images = root / "DukeCSpineSeg_segmentation"
    images.mkdir(parents=True)
    rows = []
    exams = (("S2", "development", (32, 32, 15), ".nii.gz"), ("S3", "test", (32, 32, 15), ".nii.gz"),
             ("S4", "development", (40, 40, 60), ".nii.gz"), ("S5", "development", (32, 32, 12), ".nii"))
    for series, role, shape, ending in exams:
        name = f"{series}_img{ending}"
        nib.save(nib.Nifti1Image(np.zeros(shape, np.int16), np.diag([0.5, 0.5, 3.0, 1.0])), str(images / name))
        rows.append({"series_submitter_id": series, "role": role, "image_file": f"DukeCSpineSeg_segmentation/{name}"})
    monkeypatch.setattr(kaggle, "manifest", lambda: rows)

    kaggle.stage_demo_scans()
    out = tmp_path / "working" / "demo_scans"
    which = json.loads((out / "which.json").read_text())
    assert [w["series_submitter_id"] for w in which] == ["S2", "S5"]  # S3 is a test exam, S4 has 40 sagittal slices
    assert [w["file"] for w in which] == ["demo_scan_1.nii.gz", "demo_scan_2.nii.gz"]
    assert all((out / w["file"]).read_bytes()[:2] == b"\x1f\x8b" for w in which)  # the .nii one is gzipped too
    assert nib.load(str(out / "demo_scan_2.nii.gz")).shape == (32, 32, 12)
    assert which[0]["shape"] == [32, 32, 15] and which[0]["spacing_mm"] == [0.5, 0.5, 3.0]
    printed = capsys.readouterr().out
    assert "demo scans: 2 of the 2 fold 0 validation exams" in printed
    assert "S2" not in printed and "CSPINE" not in printed  # counts only
    with pytest.raises(SystemExit, match="Only 2 of fold 0's 4 validation exams qualify"):
        kaggle.stage_demo_scans(count=3)
