# Models: one owner each

**Dropped on 2026-11-17 (Hadi):** the five 2D models, and the 3D gate with them, to fit the time and the GPU quota. nnU-Net is the one model left: B, its baselines and the in-domain models. The rest of this page is kept for reference.

Agreed on 2026-11-13 after an independent review (Fable). Each of the six of us owns one model. The [board](README.md) says when each run happens, and [METRICS.md](METRICS.md) says how every model is scored.

## What owning a model means

- **Build it:** you write your model's training and prediction code yourself, on the shared 2D dataset, [hatemmadi/spinebench-2d](https://www.kaggle.com/datasets/hatemmadi/spinebench-2d) (the board's "two shared datasets"), in its version 3. B's loss is ready to use: `from spinebench.marginal import MarginalLoss`, from `hatemmadi/spinebench-code`, works on 2D batches; use code version 33 or later with version 3, whose label sets group CSpineSeg's per-level labels with their plain body and disc.
- **Run it:** train your model's fold 0 on your own Kaggle account, in the week the board gives.
- **Report it:** write the run's report ([REPORTING.md](REPORTING.md)) and keep your model's card below up to date: the settings it ran with, the GPU-hours it used and its development results.
- **Present it:** present your model's row at team meetings, and draft its paragraph in the paper.
- **If you are blocked,** say so on the team chat: Ranim takes over first, then Youssuf. Owners may swap models by agreement; change the table here and on the board.
- **Scoring:** your model writes its predictions as [METRICS.md](METRICS.md) says, as 3D NIfTI files on each exam's own grid. Ranim runs the shared `score` stage for every 2D model, the same way for each. The numbers you report come from it.

## The six models

| Model | Owner | What it is | Library and licence | Folds | GPU-hours |
|---|---|---|---|---|---|
| nnU-Net | Hatem | 3D U-Net with nnU-Net's residual-encoder preset. B is this network with B's loss. The reference models are the in-domain models on B's split, gold-only and gold plus silver, in place of M_gold and M_mix (2026-11-17) | nnU-Net 2.8.1, Apache-2.0 | B: 5, run across the team; the in-domain models: fold 0 | ~33 per two folds of B; ~23 for both in-domain models |
| ResNet | Hadi | 2D U-Net with a ResNet-34 encoder and ImageNet weights. The paper's 2D row | segmentation_models_pytorch 0.6.0, MIT | Fold 0 (Hadi); folds 1–4 (Ranim) | ~7; ~14 |
| EfficientNet | Omar | 2D U-Net with an EfficientNet-B3 encoder and ImageNet weights | segmentation_models_pytorch 0.6.0, MIT | Fold 0 | ~9 |
| MobileNet | Fawzi | 2D U-Net with a MobileNetV3-Large encoder and ImageNet weights | segmentation_models_pytorch 0.6.0 with timm; MIT and Apache-2.0 | Fold 0 | ~4 |
| CNN | Ranim | The classic 2D U-Net, trained from scratch: five levels, 32 to 512 channels, instance normalization, no pretrained weights. It shows what the pretrained encoders add | Our own code | Fold 0 | ~7 |
| YOLO26 | Youssuf | YOLO26-seg, Ultralytics' 2026 instance-segmentation model: each disc and each whole vertebra is one instance, named by its level | Ultralytics, AGPL-3.0, so it runs in its own notebook and never enters this repository | Fold 0 | 6 at most |

The 2D hours are estimates for one fixed schedule: fixed iterations, 320 × 320 crops and mixed precision. Measure yours on a short run first.

## Rules that keep the rows comparable

- **Same data:** every 2D model trains on the one shared 2D dataset of B's training cases, [hatemmadi/spinebench-2d](https://www.kaggle.com/datasets/hatemmadi/spinebench-2d): each case's sagittal slices at 1 mm, with B's label IDs and B's folds. Train on version 3 (2026-11-17): the fixed CSpineSeg labels, with the 4 CSpineSeg exams that reach below T8 set aside. Version 1's labels are faulty, and version 2 still holds those 4 exams. Nobody builds their own slices.
- **Same loss:** the four U-Nets train with B's marginal loss ([marginal.py](../spinebench/marginal.py)), which reads each dataset's labels as the set of classes they may stand for. So, like B, they learn from all four datasets. YOLO26 cannot use it, so it trains only on the two datasets whose labels name every level, whole-spine and spine-generic, and its row says so.
- **Same schedule:** the four U-Net owners agree one schedule, meaning the iterations, crop size and augmentation. Only the learning rate is tuned, on fold 0.
- **Scoring on development data:** each fold's model is scored only on its own fold's validation cases, as `b-collect` does for B. A fold-0 model scored on every development case would partly be scored on its own training data.
- **Test exams:** scored once, after A freezes on 11 December, as for every model.
- **The 3D fallback** was dropped with the 2D models (2026-11-17).

## The cards

Each owner keeps their card up to date. Development results only, never a test score.

### nnU-Net (Hatem)

- **Runs:** B (B2 to B5), baseline 4 (B7), B's ablations, and the in-domain models on B's split, which replace M_gold and M_mix (A6, A7; 2026-11-17). The board says who runs each.
- **Settings:** nnU-Net's ResEnc-M plans, `3d_fullres`, 250 epochs. B adds the marginal loss and square-root sampling by protocol.
- **Development results so far:** M_gold folds 2 and 3 on A's folds, before M_gold was dropped: mean validation Dice 0.879 and 0.866.

### ResNet (Hadi)

- **Runs:** fold 0 in week 2. Ranim trains folds 1–4 in week 3.
- **Settings:** —
- **GPU-hours used:** —
- **Development results** (fold 0, `for_selection`): —. The 3D gate is judged on this row.

### EfficientNet (Omar)

- **Runs:** fold 0 in week 2.
- **Settings:** —
- **GPU-hours used:** —
- **Development results** (fold 0, `for_selection`): —

### MobileNet (Fawzi)

- **Runs:** fold 0 in week 3.
- **Settings:** —
- **GPU-hours used:** —
- **Development results** (fold 0, `for_selection`): —

### CNN (Ranim)

- **Runs:** fold 0 in week 2.
- **Settings:** —
- **GPU-hours used:** —
- **Development results** (fold 0, `for_selection`): —

### YOLO26 (Youssuf)

- **Runs:** fold 0 in week 3, in its own private notebook, which installs Ultralytics itself. Nothing in this repository imports it.
- **Data:** whole-spine and spine-generic, from the 2D export, with B's folds.
- **Scored on:**
  - level accuracy and the off-by-one rate;
  - macro-F1 over levels and level-presence specificity;
  - disc Dice, and disc detection precision and recall.

  It gets no body Dice, because it outputs whole vertebrae, not bodies.
- **Settings:** —
- **GPU-hours used:** —
- **Development results** (fold 0): —
