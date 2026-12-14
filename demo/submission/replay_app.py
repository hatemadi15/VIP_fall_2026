"""Serve the SpineBench demo app with B's masks computed on Kaggle, replayed for the scans they belong to.

The model weights stay on Kaggle. Each prepared case folder holds scan.nii.gz, B's mask (another .nii.gz) and the
summary.json the app wrote there; the app itself computes everything else here (levels, findings, measurements,
tables, the view) from the mask. The page says that the mask is a replay, and how long B took on Kaggle.
Usage: python replay_app.py <folder of case folders> <model name>
       python replay_app.py --stub    (the app's own stub, to test the recording)
"""
import json
import shutil
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the repository root
from spinebench.app.ui import serve  # noqa: E402
from spinebench.labelmaps import B_CLASSES  # noqa: E402


def key(image) -> tuple:
    return tuple(int(n) for n in image.shape[:3]), tuple(np.round(np.asarray(image.affine, dtype=float), 2).ravel().tolist())


class ReplayPredictor:
    """Returns the mask B made on Kaggle for an uploaded scan that matches a prepared case, and refuses any other."""

    def __init__(self, cases: list[dict], name: str):
        self.name = name
        self.labels = {value: label for value, label in enumerate(B_CLASSES) if value}
        self.by_key = {key(nib.load(str(case["scan"]))): case for case in cases}
        self.by_shape = {k[0]: case for k, case in self.by_key.items()}
        self.device = "a replay of B's run on Kaggle's CPU"

    def info(self) -> dict:
        return {"model": self.name, "device": self.device, "classes": len(self.labels)}

    def predict(self, image: Path, workdir: Path) -> Path:
        loaded = nib.load(str(image))
        case = self.by_key.get(key(loaded)) or self.by_shape.get(key(loaded)[0])
        if case is None:
            raise ValueError("this recording only replays the prepared scans")
        self.device = f"a replay of B's run on Kaggle's {case['device'].upper()} ({case['seconds']:.0f} s there)"
        workdir.mkdir(parents=True, exist_ok=True)
        out = workdir / "mask.nii.gz"
        shutil.copy(case["mask"], out)
        return out


def prepared_cases(root: Path) -> list[dict]:
    cases = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        masks = sorted(p for p in folder.glob("*.nii.gz") if p.name != "scan.nii.gz")
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        assert len(masks) == 1, f"{folder}: expected one mask, found {[p.name for p in masks]}"
        cases.append({"scan": folder / "scan.nii.gz", "mask": masks[0], "seconds": float(summary["seconds"]),
                      "device": str(summary.get("device", "cpu"))})
        print(f"{folder.name}: {masks[0].name}, {summary['seconds']} s on {summary.get('device')}; {summary.get('levels')}")
    return cases


if __name__ == "__main__":
    if sys.argv[1] == "--stub":
        from spinebench.app.predictors import StubPredictor
        serve(StubPredictor(), port=7860)
    else:
        serve(ReplayPredictor(prepared_cases(Path(sys.argv[1])), sys.argv[2]), port=7860)
