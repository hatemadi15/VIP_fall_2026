# The demo app: upload a scan, see B's segmentation

A page that runs on your own computer. You upload a spine MRI and the model segments it straight away. You then see:

- the levels it found, such as "Found vertebral bodies C2 to C7 (6); discs C2-C3 to C7-T1 (6)";
- **what it found:** a line such as "2 possible issues: C5–C6 disc narrowed; C6 vertebral body height loss", then each issue in plain words with its measurement, or "No issue flagged" ([What it says](#what-it-says), below);
- a sagittal view with the segmentation over the scan and the level names beside the bodies, with a slider across the sagittal slices; the structures an issue points at are outlined in red;
- a table of measurements per level: the body's anterior, middle and posterior heights and its depth, the spinal canal's depth and the Torg–Pavlov ratio, the disc's height and how far it reaches behind the bodies;
- a table with each structure's level, size in millilitres and the sagittal slices it spans;
- downloads: the mask (NIfTI, on the scan's own grid), `summary.json` and `overlay.png`.

It is built around the model, so the model drops in as one folder. Any trained nnU-Net v2 model works this way: B's chosen arm, or the in-domain models. Until a model folder exists, `--stub` runs the same page with boxes in place of a model.

Research prototype only: not for clinical use.

**To run it on your own laptop, step by step, follow [Run the demo on your laptop](demo_on_your_laptop.md).** This page is the full reference, for developers too.

## Status (2026-11-21)

- The app is ready and tested: [unit tests](../tests/test_spinebench_app.py), a browser test of the page, and the slow nnU-Net test. The slow test trains a tiny B, packages it and segments a scan through the app's predictor, stored in two voxel orders, with the same mask both times.
- On Kaggle, stage `demo-model` packaged B2's `b`, fold 0 (360 MB), and the app's predictor segmented a 20 × 256 × 256 volume with it in 191 s on Kaggle's CPU. That run was only a test of the stage: B2 trained before the CSpineSeg label fix.
- **The model is ready (22 Nov):** `b`, fold 0, the arm Hadi chose on 22 Nov ([report](../runs_to_be_done/reports/2026-11-22_B-fix-f0.md)). Its model folder is `spinebench_demo_model.zip` in the Output of the private notebook `hatemmadi/spinebench-demo-model`: download it, unzip it and go to step 3.
- Once the arm's other folds have trained (B3), the same stage can package all five folds, and the app ensembles them.
- **What it found (5 Dec):** after segmenting, the page says in plain words what looks wrong, with the measurement and the level, and outlines the structures in red ([What it says](#what-it-says)). The checks were tuned on B's predictions of 1,174 development exams. Pull the latest code to get it: the model folder is unchanged.

## 1. Install (once)

You need Python 3.10 or later and a copy of this repository.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r spinebench/app/requirements.txt
```

The requirements bring nnU-Net 2.8.1, which brings PyTorch. To use an NVIDIA GPU, first install the PyTorch build for your CUDA version from [pytorch.org](https://pytorch.org/get-started/locally/), then the line above. Without a GPU it runs on the CPU, more slowly.

**On Windows,** in PowerShell, from the repository's folder. Calling the environment's own `python.exe` avoids PowerShell's block on activation scripts:

```powershell
py -3.13 -m venv .venv                     # Python 3.10 to 3.14 all work
.venv\Scripts\python.exe -m pip install -r spinebench\app\requirements.txt
.venv\Scripts\python.exe -m spinebench.app serve --stub
```

Every package has a ready-made Windows wheel for Python 3.10 to 3.14, so nothing is compiled (checked on 26 Nov 2026). The install is about 2 GB. Windows may ask whether Python can use the network: the page works on this computer either way. If Windows' Extract All unzips the model into `spinebench_demo_model\spinebench_demo_model`, either folder works as `--model`.

To try the page before you have a model:

```bash
python -m spinebench.app serve --stub
```

Then open http://127.0.0.1:7860 and upload any 3D NIfTI file.

## 2. Get the model folder (on Kaggle, no GPU)

Run stage `demo-model` in the usual notebook ([runbook](kaggle_runbook.md), Section 2), with Accelerator **None** and internet on. Attach the code, `hatemmadi/spinebench-code`, at version 37 or later, and the training notebook that holds the fold. When a model's folds trained in several notebooks, attach them all.

| Model | `STAGE` and `OPTIONS` |
|---|---|
| B's chosen arm, fold 0 | `"demo-model"`, `{"trainer": "<arm>", "folds": (0,), "name": "B (<arm>), fold 0"}` |
| B's chosen arm, all five folds (after B3) | `"demo-model"`, `{"trainer": "<arm>", "name": "B (<arm>), five folds"}` |
| An in-domain model (dataset 111 or 112) | `"demo-model"`, `{"dataset_id": 112, "trainer": "spinebench", "folds": (0,)}`, also attaching its `nnunet-prepare` output |

Here `<arm>` is `b` or `b-agnostic`.

The stage writes `spinebench_demo_model.zip` to the notebook's Output. The zip holds:

- `plans.json` and `dataset.json`;
- each fold's network weights, `fold_<k>/checkpoint_final.pth`;
- a `model_card.json` with the model's name, folds, epochs and classes.

Nothing else leaves the training output. In particular the validation folders, which hold patients' predicted masks, and the logs stay behind.

Before zipping, the stage loads the package the way the app does and segments a synthetic volume, so a package that would not load fails on Kaggle and not on your computer. The log line `check passed` gives the time it took on Kaggle's CPU. The line `packaged` gives the voxel order the model trained in: RAS for B. For an in-domain model, also attach its `nnunet-prepare` output, so the stage can record its order (see Voxel order, below).

Download the zip from the notebook's Output and unzip it. The model folder is a training output: keep it private, as the Kaggle outputs it comes from are.

The same package can be made from a training output that is already on a computer:

```bash
python -m spinebench.app package <nnUNet_results>/Dataset201_SpineB/<trainer>__nnUNetResEncUNetMPlans__3d_fullres \
    --out spinebench_demo_model --folds 0 --name "B, fold 0"
```

## 3. Run it

```bash
python -m spinebench.app serve --model spinebench_demo_model
```

Open http://127.0.0.1:7860 and upload a scan. The page says "Segmenting..." at once, then shows the result.

On a CPU, expect a few minutes per scan: 191 s for a 20 × 256 × 256 scan on Kaggle's 4-CPU machine. An NVIDIA GPU makes it much faster. For a live demonstration, segment a scan once before it starts: the first run also loads the model.

| Option | What it does |
|---|---|
| `--device cpu` (or `cuda`, `mps`) | The default, `auto`, takes the NVIDIA GPU when there is one, else the CPU |
| `--tta` | Mirroring at test time: about twice as slow, often a little better |
| `--folds 0 1` | Which of the package's folds to ensemble (default: all of them) |
| `--voxel-order RAS` | The voxel order the model was trained in, or `stored` (default: the model card's; see below) |
| `--port 8000` | Another port than 7860 |
| `--host 0.0.0.0` | Reachable from other computers on your network, not only this one |
| `--share` | A public `gradio.live` link. Uploads then pass through Gradio's servers: never use it with patients' scans |
| `--max-upload-mb 2048` | The largest upload accepted |

Without the page, for one scan:

```bash
python -m spinebench.app predict --model spinebench_demo_model scan.nii.gz --out results/
```

It writes the mask, `summary.json` and `overlay.png` to `results/`, and prints the table.

## What it accepts

- **Formats:**
  - NIfTI: `.nii.gz` or `.nii`;
  - MetaImage: `.mha`, or `.mhd` zipped with its `.raw` file;
  - NRRD: `.nrrd`;
  - DICOM: a `.zip` of one series. When the zip holds several series, the one with the most slices is used.
- **One 3D volume per upload.** A 4D file with a single volume is accepted.
- **Best on sagittal T2-weighted MRI of the cervical spine**, as B was trained on. Other spine MRI may work less well.

Uploads are checked before the model sees them:

- a zip cannot write outside its own folder: no absolute paths, no `..`, no links;
- zips hold at most 5,000 files and 4 GB;
- images hold at most 400 million voxels;
- a file that cannot be used gets a one-line reason on the page.

## Voxel order

nnU-Net reads a file's voxels in the order they are stored, and does not reorient them; a model knows only the order it was trained in.

- **B:** B's writer stores every training image in RAS voxel order, so that head to foot runs the same way in every dataset (`spinebench/multidataset.py`). A scan stored in another order, as a sagittal DICOM series usually is, would reach B turned and flipped, and B would name the wrong levels. So the app first turns each scan into RAS voxel order. It only swaps and flips axes, so no voxel is resampled. It then puts the mask back on the scan's own grid.
- **The in-domain models** kept CSpineSeg's files as stored. Stage `demo-model` records the voxel order of their test images when the model's `nnunet-prepare` output is attached, and the app then turns scans into that order. Without it, the app passes scans to the model as stored.

The model card's `voxel_order` holds the order, and `--voxel-order` overrides it.

## What it shows

- **The mask's values** are the model's classes, as named in the model folder's `dataset.json`. For B these are its 73 fine classes:
  - `C1`;
  - then, for each vertebra from C2 down, `body_<level>`, `posterior_<level>` and the disc below, `disc_<level>-<level>` ([label map](../spinebench/labelmaps.py), `B_CLASSES`).
- **The table and `summary.json`** name each structure and give its level, its voxels, its volume in millilitres and the sagittal slices it spans. Structures under 10 voxels are left out.
- **The view** turns every scan to RAS, so it reads the same way whatever the file's orientation. Superior is up and anterior is to the left, with pixels scaled to the voxel spacing. The level names sit in front of each vertebral body.

## What it says

After segmenting, the app measures every level the model named and says what looks wrong, in plain words, with the measurement and the level (`spinebench/app/findings.py`). These are automatic measurements on the segmentation, checked against simple published limits: **not a diagnosis**. A wrong segmentation gives wrong measurements, so every flag needs a look at the image.

Only the cervical spine is checked: discs C2-C3 to C7-T1 and bodies C3 to C7. Thoracic discs are thinner and thoracic bodies taller, so they cannot be held to the same limits. Each structure is measured on its largest connected piece, in its own mid-sagittal plane (the sagittal slice where it is largest). A structure that touches the edge of the image is cut by the field of view: it is listed but not measured.

| Check | Flagged when | Says |
|---|---|---|
| Disc height | A disc is under 70 % of the median height of the scan's other cervical discs | Possible disc degeneration (disc space narrowing) |
| A disc between two bodies | Two neighbouring bodies with no disc between them | 2 mm apart or less: possible fusion (a block vertebra, or surgery such as an anterior fusion). Further apart: the model missed something there |
| Disc behind the bodies | The disc reaches 4 mm or more behind the line joining the back of the bodies above and below, from C2-C3 to C6-C7 | Possible disc protrusion toward the canal |
| Cervical curve | From the highest to the lowest of C3 to C7, the curve bends more than 10 degrees the wrong way, from the tilt of the bodies' posterior walls (Harrison's posterior tangents) | Possible loss of lordosis (kyphosis); it can also come from how the patient lay |
| Spinal canal | The bony canal, from the back of the body to the front of the posterior elements, is under 0.8 of the body's depth (the Torg–Pavlov ratio, which does not depend on the scan's scale) | Possible narrow canal (stenosis). B rarely segments posterior elements on CSpineSeg's scans, so with B the page usually says the canal was not measured |
| The result itself | A level missing between two others, levels out of order, or a quarter of a structure apart from the rest | A problem with the result: the level names there are unreliable |

**Vertebral body heights are shown but not graded.** A compression check (height loss of 20 % or more, Genant's first grade) would have flagged 40 % of B's bodies on the development exams below: B's body masks vary too much from one body to the next for such a flag to say more about the vertebra than about the segmentation.

**Checked on real segmentations** (stage `findings-check`, `hatemmadi/spinebench-findings-check`, 5 Dec): on B's out-of-fold predictions of all 1,174 CSpineSeg development exams, each made by a fold model that never saw the exam, 482 (41 %) had no issue flagged, 685 (58 %) a possible finding and 59 (5 %) a problem with the result. By check:

- **disc narrowing** on 436 exams (37 %), most at C5-C6 (247) and C6-C7 (198), then C4-C5 (101): the order in which cervical discs degenerate;
- **a kyphotic curve** on 273 (23 %);
- **a disc protrusion** on 230 (20 %), most at C6-C7 (147) and C5-C6 (96), where herniations are most common. At C7-T1, before that check stopped there, it flagged 132 exams, though protrusions are rare there;
- **no disc between two bodies** on 97 (8 %), most at C5-C6 (58) and C4-C5 (44): the levels most often fused in surgery, which replaces the disc with a graft;
- **a problem with the level names** on 59 (5 %), mostly in the upper thoracic spine near the bottom of the image.

B segmented posterior elements on only 40 of the 1,174 exams, so the canal could not be measured on the rest. These are rates on a clinical population, not accuracies: no reference says which exams truly have each finding.

The page lists the possible issues first, then the problems with the result, then the cervical curve's angle, what could not be measured and what was checked. `summary.json` holds the same: `headline`, `findings` (each with its kind, level, severity, title, detail and the mask values it points at), `measurements`, `alignment` and `notes`. A model that does not name levels, such as the in-domain models, gets a note instead.

## Privacy

- Everything runs on your computer. Uploads and results go to a temporary folder that is deleted when the app stops.
- The page listens on 127.0.0.1, so only this computer can open it, unless you pass `--host` or `--share`.
- Gradio's usage analytics, its run history (which keeps past runs in the browser and offers to copy them to Hugging Face) and its API page are off.

## For developers

`spinebench/app/` has these modules:

| File | What it does |
|---|---|
| `scans.py` | Checks uploads and turns them into one 3D `.nii.gz` |
| `predictors.py` | The model: `NnUNetPredictor` for a model folder, and `StubPredictor` |
| `report.py` | The table, the levels line and the sagittal view |
| `findings.py` | The measurements per level and the possible issues ([What it says](#what-it-says)) |
| `ui.py` | The Gradio page |
| `package.py` | The model folder from a training output |
| `__main__.py` | The command line |

**How a model plugs in.** `NnUNetPredictor` runs nnU-Net's own predictor in the app's process, with the settings `nnUNetv2_predict` uses: tile step 0.5 and Gaussian weighting. B's trainers are found by name in `spinebench.b_trainer`, so nothing is written into the installed nnU-Net. Models with many classes, B's 73 among them, export one class at a time (`spinebench/nnunet_export.py`), as on Kaggle. Scans reach the model in the voxel order it trained in (`predict_in_voxel_order`).

**Another kind of model** plugs in by implementing the `Predictor` protocol in `predictors.py`:

- a `name`;
- `labels`, from each output value to a class name;
- `info()`;
- `predict(image, workdir)`, which returns the mask's path on the image's grid.

**Tests:** `python -m pytest tests/test_spinebench_app.py`. The slow end-to-end run with nnU-Net needs `SPINEBENCH_NNUNET_TEST=1` and `tests/test_spinebench_multidataset.py`.
