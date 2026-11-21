"""The app's model package: a trained nnU-Net model folder cut down to what prediction needs.

From the training output's model folder (nnUNet_results/Dataset<id>_<name>/<trainer>__<plans>__<configuration>) it
keeps plans.json, dataset.json and each fold's checkpoint, with only the network weights and the fields nnU-Net's
predictor reads. It writes a model_card.json beside them. Everything else stays behind: the validation folders
hold patients' predicted masks, and the logs, debug.json and progress.png are not needed to predict.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

KEPT = ("network_weights", "trainer_name", "inference_allowed_mirroring_axes", "current_epoch")


def package_model(model: Path, out: Path, folds: tuple[int, ...] | None = None,
                  checkpoint: str = "checkpoint_final.pth", card: dict | None = None) -> Path:
    import torch

    model, out = Path(model), Path(out)
    for name in ("plans.json", "dataset.json"):
        if not (model / name).is_file():
            raise ValueError(f"{model} is not an nnU-Net model folder: it lacks {name}.")
    found = sorted(int(p.parent.name.removeprefix("fold_")) for p in model.glob(f"fold_*/{checkpoint}")
                   if p.parent.name.removeprefix("fold_").isdigit())
    folds = tuple(folds) if folds else tuple(found)
    if not folds or any(f not in found for f in folds):
        raise ValueError(f"{model} has {checkpoint} for folds {found}, not for {list(folds)}.")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for name in ("plans.json", "dataset.json"):
        shutil.copy2(model / name, out / name)
    trainers, epochs = set(), {}
    for fold in folds:
        state = torch.load(model / f"fold_{fold}" / checkpoint, map_location="cpu", weights_only=False)
        kept = {key: state[key] for key in KEPT if key in state}
        kept["init_args"] = {"configuration": state["init_args"]["configuration"], "fold": fold}
        (out / f"fold_{fold}").mkdir()
        torch.save(kept, out / f"fold_{fold}" / checkpoint)
        trainers.add(state.get("trainer_name", "?"))
        epochs[str(fold)] = state.get("current_epoch")
    dataset = json.loads((model / "dataset.json").read_text(encoding="utf-8"))
    labels = {name: value for name, value in dataset.get("labels", {}).items() if name != "background"}
    card = {"name": f"{'/'.join(sorted(trainers))}, {dataset.get('name', model.parent.name)}, fold "
                    f"{', '.join(map(str, folds))}",
            "trainer": "/".join(sorted(trainers)), "folds": list(folds), "checkpoint": checkpoint, "epochs": epochs,
            "classes": len(labels), "configuration": model.name.rsplit("__", 1)[-1],
            "created": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "intended_use": "Research demo only; not for clinical use.", **(card or {})}
    (out / "model_card.json").write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    return out
