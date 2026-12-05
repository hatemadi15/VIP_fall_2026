# Run the demo on your laptop

The demo is a web page that runs on your own laptop: you upload a spine MRI, and B, the project's model, segments it in a few minutes. Scans and results stay on the laptop. The first setup takes about 45 minutes, most of it downloading.

1. [Install](#step-1-install-once) the app (once).
2. [Check the page](#step-2-check-the-page-without-the-model) without the model.
3. [Get the model](#step-3-get-the-model-from-kaggle) from Kaggle.
4. [Run the demo](#step-4-run-the-demo) and upload a scan.

Research prototype only: not for clinical use. Developers: the app's internals are in [demo_app.md](demo_app.md).

## What the demo does

After each upload, the page shows:

- the levels it found, for example "vertebral bodies C2 to C7 (6); discs C2-C3 to C7-T1 (6)";
- **what it found:** the possible issues in plain words, each with its measurement and level, for example "C5–C6 disc narrowed: 3.1 mm tall at its middle, 38 % less than the other cervical discs", or "No issue flagged". These are automatic measurements on the segmentation, not a diagnosis ([what it checks](demo_app.md#what-it-says));
- a sagittal view with the segmentation over the scan, the level names beside the vertebral bodies, a slider through the slices and a switch for the overlay; the structures an issue points at are outlined in red;
- a table of measurements per level: vertebral body heights and depth, the canal, the disc's height and how far it reaches behind the bodies;
- a table with each structure's level, volume in mL and the slices it spans;
- downloads: the mask (NIfTI, on the scan's own grid), `summary.json` and `overlay.png`.

The model inside is B's arm `b`, fold 0, which Hadi chose on 22 November 2026.

## Before you start

| What | Details |
|---|---|
| Laptop | Windows 10 or 11, macOS or Linux; 8 GB of RAM or more (16 GB is comfortable); about 3 GB of free disk |
| Python | 3.10 to 3.14, from [python.org](https://www.python.org/downloads/) |
| Git | from [git-scm.com](https://git-scm.com/downloads), or download the repository as a ZIP from GitHub (its folder is then `VIP_fall_2026-main`) |
| The code | this private GitHub repository, `hatemadi15/VIP_fall_2026`: ask Hatem to add you as a collaborator |
| The model | the private Kaggle notebook `hatemmadi/spinebench-demo-model`: ask Hatem to share it with your Kaggle username (Can view) |
| A scan | a sagittal T2 MRI of the cervical spine: ask Hatem to share the notebook `hatemmadi/spinebench-demo-scans` ([Choosing a scan](#choosing-a-scan)) |

An NVIDIA GPU is optional: it takes a scan from minutes to seconds.

## Step 1: Install (once)

The install takes 5 to 15 minutes and about 2 GB of disk. Every package has a ready-made build for Windows, Linux and Apple-silicon Macs with Python 3.10 to 3.14, so nothing is compiled (checked on 26 November 2026). Intel Macs are not supported: PyTorch stopped building for them.

**Windows**, in PowerShell:

```powershell
git clone https://github.com/hatemadi15/VIP_fall_2026.git
cd VIP_fall_2026
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r spinebench\app\requirements.txt
```

Calling `.venv\Scripts\python.exe` directly avoids PowerShell's block on activation scripts. Any Python from 3.10 to 3.14 works: put yours in place of `-3.13` (`py --list` shows what you have).

**macOS or Linux**, in Terminal:

```bash
git clone https://github.com/hatemadi15/VIP_fall_2026.git
cd VIP_fall_2026
python3 -m venv .venv
.venv/bin/python -m pip install -r spinebench/app/requirements.txt
```

Already have the repository? Run `git pull` inside it instead of the first two lines, to get the latest app.

**With an NVIDIA GPU (optional):** before the last line, install PyTorch for your CUDA version with the command that [pytorch.org](https://pytorch.org/get-started/locally/) gives, using the same `.venv` Python.

## Step 2: Check the page without the model

This takes a minute and shows that the install worked.

```powershell
.venv\Scripts\python.exe -m spinebench.app serve --stub
```

On macOS or Linux: `.venv/bin/python -m spinebench.app serve --stub`.

Open http://127.0.0.1:7860 in a browser and upload any 3D NIfTI file. Boxes appear where a model would draw structures, so the page, the upload and the view all work. Stop it with Ctrl+C in the terminal.

## Step 3: Get the model from Kaggle

The model is one folder, about 360 MB, made on Kaggle from B's training.

1. Sign in to Kaggle and open the notebook `hatemmadi/spinebench-demo-model`. It is private, so Hatem has to share it with you first.
2. Open its **Output** tab and download `spinebench_demo_model.zip`.
3. Unzip it inside the `VIP_fall_2026` folder. You get a folder `spinebench_demo_model` that holds `dataset.json`, `plans.json`, `model_card.json` and `fold_0/checkpoint_final.pth`.

On Windows, Extract All may put the model one folder deeper, as `spinebench_demo_model\spinebench_demo_model`. Either folder works.

The model was trained on patients' scans, so keep it private: don't commit it, post it or forward it.

## Step 4: Run the demo

Start it from the `VIP_fall_2026` folder:

```powershell
.venv\Scripts\python.exe -m spinebench.app serve --model spinebench_demo_model
```

On macOS or Linux: `.venv/bin/python -m spinebench.app serve --model spinebench_demo_model`.

Open http://127.0.0.1:7860 and upload a scan. The page says "Segmenting..." at once, then "Segmented in N s" with the result.

- **On a laptop's processor**, a scan takes a few minutes: 3.5 minutes for a 20 × 256 × 256 scan on a 4-core machine.
- **With an NVIDIA GPU**, it takes seconds.

Stop it with Ctrl+C in the terminal. Its uploads and results are deleted then.

| Option | What it does |
|---|---|
| `--port 8000` | Use another port when 7860 is taken |
| `--device cpu` | Choose the processor. The default, `auto`, takes an NVIDIA GPU when there is one; `mps` uses an Apple-silicon GPU (untested) |
| `--threads 4` | Limit the processor threads (default: all) |
| `--tta` | Mirrored predictions: about twice as slow, often a little better |
| `--folds 0` | Choose which of the package's folds to use (later packages hold five) |

**One scan, without the page:**

```powershell
.venv\Scripts\python.exe -m spinebench.app predict --model spinebench_demo_model scan.nii.gz --out results
```

It writes the mask, `summary.json` and `overlay.png` to `results`, and prints the table and what it found.

## Choosing a scan

Use a sagittal T2 MRI of the cervical spine, which is what B was trained on. Other spine MRI may work less well.

**Formats it reads,** one 3D volume per upload:

- NIfTI: `.nii.gz` or `.nii`;
- MetaImage: `.mha`, or `.mhd` zipped with its `.raw` file;
- NRRD: `.nrrd`;
- DICOM: one series as a `.zip`. When the zip holds several, the series with the most slices is used.

**Don't use these while B is being finished.** They are B's tests and stay unseen until every choice about B is made:

- the 76 CSpineSeg test exams;
- spine-generic and neck-positions scans.

**A good choice** is a CSpineSeg development exam from B's fold 0 validation set, which the model never trained on. Two such exams are in the Output of the private Kaggle notebook `hatemmadi/spinebench-demo-scans`, as `demo_scans/demo_scan_1.nii.gz` and `demo_scan_2.nii.gz`: ask Hatem to share it with you (Can view), and download them as you did the model. Each has at most 30 sagittal slices, so it segments in a few minutes.

CSpineSeg is under a data use agreement. Keep its scans on your laptop, never in the repository, a chat or an email.

## Showing it live

Segment one scan before the meeting, so the model is loaded and a finished result is already on screen.

1. **Before the meeting:** run Steps 2 to 4 once, then start the app and segment one scan. Leave that page open.
2. **In the meeting:** show the finished result, then upload a second scan. While it runs, walk through the first one: the levels line, what it found and the red outlines on the view, the slider through the sagittal slices, the tables and the downloads.
3. **Backup:** keep a screenshot of a finished result. If the model fails, `serve --stub` still shows the page.

Plug the laptop in: segmenting keeps the processor busy, and many laptops slow down on battery.

## Troubleshooting

Most problems come from the folder you run in, the model's path or the port.

| What you see | What to do |
|---|---|
| `py` or `python3` is not recognized | Install Python from python.org. On Windows, tick "Add python.exe to PATH" in the installer |
| `running scripts is disabled on this system` | You ran `Activate.ps1`. Call `.venv\Scripts\python.exe` directly, as in the steps |
| `No module named spinebench` | Run the commands from inside the `VIP_fall_2026` folder |
| `pip` fails on a package | Check that `python --version` says 3.10 to 3.14, then run `python -m pip install -U pip` and try again |
| `... is not an nnU-Net model folder: it lacks dataset.json, plans.json` | `--model` points at the wrong folder. Use the folder that holds `plans.json` |
| `... has no checkpoint_final.pth for fold(s) ...` | The unzip is incomplete. Download the zip again and unzip it |
| `Cannot find empty port in range: 7860-7860` | Another app uses the port. Add `--port 8000` and open http://127.0.0.1:8000 |
| `No CUDA GPU is visible here: use --device cpu.` | Drop `--device cuda`, or install the CUDA build of PyTorch (Step 1) |
| Windows asks whether Python may use networks | Either answer works: the page is on this computer only |
| The page says **This file cannot be used** | It names the reason: not 3D, a format it cannot read, or a zip without a series |
| Very slow, or the laptop freezes | Close other programs and plug in. Add `--threads 2` to leave room for the rest of the laptop |

## What changes as the runs finish

A new model arrives as a new zip, and you point `--model` at its folder: the steps and the page stay the same.

- **B's five folds.** Once B's other four folds finish training, a new package will hold all five, and the app will average them. That usually gives steadier masks and levels.
  - Five folds are five times the work, so about 15 minutes a scan on a processor. `--folds 0` keeps the fast single model.
  - The zip grows to about 1.8 GB.
- **The in-domain models.** These are nnU-Nets trained on CSpineSeg alone, as references for B.
  - Packaged as a second folder, one runs beside B on another port (`--port 7861`), on the same scan.
  - They outline vertebral bodies and discs without naming the levels, which shows what B adds.

## Privacy and limits

The demo is a research prototype and not for clinical use. Fold 0's numbers are development numbers, not test results.

- **It stays on the laptop.** Uploads and results go to a temporary folder that is deleted when the app stops. The page listens on 127.0.0.1, so only this laptop can open it. Gradio's analytics, run history and API page are off.
- **Never use `--share` with patients' scans.** It makes a public gradio.live link, and uploads then pass through Gradio's servers.
- **Avoid `--host 0.0.0.0` on shared Wi-Fi.** It opens the page to everyone on the network.
- **Keep the model folder private.** Don't commit it, post it or forward it.
