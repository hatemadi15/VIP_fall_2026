# The Kaggle step of the product video: B segments two public neck-positions scans with the demo app's predictor.
# Ran as the private notebook hatemmadi/spinebench-demo-video-inputs (CPU, internet on), after the usual loader cell
# (kaggle/spinebench_on_kaggle.ipynb, cell 3), attaching hatemmadi/spinebench-code,
# hatemmadi/openneuro-ds004507-neck-positions and the Output of hatemmadi/spinebench-demo-model.
# The model weights stay on Kaggle; only the scans, B's masks and the app's summary.json and overlay.png leave it.
import json, shutil, time, zipfile
from pathlib import Path

from spinebench import kaggle
from spinebench.app.__main__ import main as app_main

kaggle.pip(kaggle.NNUNET)
zips = [p for depth in range(1, 7) for p in Path("/kaggle/input").glob("/".join(["*"] * depth) + "/spinebench_demo_model.zip")]
assert zips, "attach hatemmadi/spinebench-demo-model"
model_root = Path("/kaggle/temp/model")
model_root.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(zips[0]) as archive:
    archive.extractall(model_root)
model = next(p.parent for p in model_root.rglob("model_card.json"))
card = json.loads((model / "model_card.json").read_text(encoding="utf-8"))
kaggle.log(f"model: {card.get('name')}; folds {card.get('folds')}; epochs {card.get('epochs')}; voxel order {card.get('voxel_order')}")

neck = kaggle.first("ds004507", depth=5)
assert neck is not None, "attach hatemmadi/openneuro-ds004507-neck-positions"
description = neck / "dataset_description.json"
meta = json.loads(description.read_text(encoding="utf-8")) if description.exists() else {}
kaggle.log(f"neck positions: {meta.get('Name')}; license {meta.get('License')}")
from spinebench import multidataset
cases = {c.source_id: c.image for c in multidataset.neck_positions_cases(neck)}
kaggle.log(f"neck positions: {len(cases)} T2w scans found")
chosen = []
for name in sorted(cases):
    if "_ses-headNormal_" in name and name.replace("headNormal", "headDown") in cases:
        chosen = [("neutral", cases[name]), ("head_down", cases[name.replace("headNormal", "headDown")])]
        break
assert chosen, "no subject with neutral and head-down T2w scans"

out = Path("/kaggle/working/demo_video")
out.mkdir(parents=True, exist_ok=True)
for posture, scan in chosen:
    case = out / posture
    started = time.time()
    assert app_main(["predict", "--model", str(model), "--device", "cpu", str(scan), "--out", str(case)]) in (0, None)
    import nibabel as nib
    nib.save(nib.load(str(scan)), str(case / "scan.nii.gz"))
    kaggle.log(f"{posture}: segmented in {time.time() - started:.0f} s; outputs {sorted(p.name for p in case.iterdir())}")
(out / "SOURCE.txt").write_text(
    f"Scans: OpenNeuro ds004507 ({meta.get('Name')}), license {meta.get('License')}; one subject's neutral and "
    "head-down sagittal T2w scans. Masks: the SpineBench demo app's predictor with B (arm b, fold 0), run on Kaggle's CPU "
    "on 14 December 2026. B never trained on this dataset. Research prototype, not for clinical use.\n", encoding="utf-8")
kaggle.log("done")
