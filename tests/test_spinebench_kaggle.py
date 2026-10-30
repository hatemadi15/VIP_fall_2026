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


def test_the_generated_trainer_checkpoints_often_and_takes_smoke_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeTrainer:  # stands in for nnU-Net's nnUNetTrainer, which needs a GPU stack to import
        def __init__(self, *args, **kwargs):
            self.save_every, self.num_epochs, self.num_iterations_per_epoch, self.num_val_iterations_per_epoch = 50, 1000, 250, 50

    module = types.ModuleType("nnunetv2.training.nnUNetTrainer.nnUNetTrainer")
    module.nnUNetTrainer = FakeTrainer
    for name in ("nnunetv2", "nnunetv2.training", "nnunetv2.training.nnUNetTrainer"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "nnunetv2.training.nnUNetTrainer.nnUNetTrainer", module)
    namespace: dict = {}
    exec(compile(kaggle.trainer_source(), "spinebench_trainer.py", "exec"), namespace)
    trainer_class = namespace[kaggle.TRAINER]
    for variable in ("SPINEBENCH_EPOCHS", "SPINEBENCH_ITERATIONS", "SPINEBENCH_VAL_ITERATIONS", "SPINEBENCH_SAVE_EVERY"):
        monkeypatch.delenv(variable, raising=False)
    trainer = trainer_class("plans", "3d_fullres", 0, {})
    assert (trainer.save_every, trainer.num_epochs) == (10, 1000)
    monkeypatch.setenv("SPINEBENCH_EPOCHS", "2")
    monkeypatch.setenv("SPINEBENCH_ITERATIONS", "2")
    assert (trainer_class().num_epochs, trainer_class().num_iterations_per_epoch) == (2, 2)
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
