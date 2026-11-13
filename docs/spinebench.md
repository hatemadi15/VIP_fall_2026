# spinebench: the CPU-side toolkit for A and B

`spinebench/` holds everything directions A and B need that runs without a GPU. It implements Sections 5.1, 5.2, 5.5 and 5.6 of the [paper-direction plan](complementary_datasets_and_paper_direction.md):

| Part | Command | Plan section |
|---|---|---|
| Patient-level split manifest | `python -m spinebench splits` | 5.1 |
| Level-point annotation kit: template, worklists, checks, annotator comparison, adjudicated merge | `python -m spinebench points ...` ([protocol](level_point_protocol.md)) | 5.5 |
| nnU-Net v2 raw datasets for M_gold, M_mix and B's CSpineSeg baselines | `python -m spinebench nnunet` | 5.2, 5.3 |
| B's model: one label set across four datasets, its marginal loss and its nnU-Net trainer ([below](#bs-model)) | Kaggle stages `b-prepare`, `nnunet-train`, `nnunet-predict` with `"trainer": "b"` | 5.3 |
| Scoring one tool on the test exams | `python -m spinebench evaluate` | 5.2 |
| Per-tool means with patient-level bootstrap intervals | `python -m spinebench summarize` | 5.6 |
| Paired tests, Holm-adjusted as one family | `python -m spinebench compare` | 5.6 |

Install with `pip install -r spinebench/requirements.txt` (numpy, scipy, nibabel). The `splits` command needs only the standard library. Tests: `python -m pytest tests/test_spinebench_*.py`.

**Where it runs.** On Kaggle, through one notebook with a stage per step: [docs/kaggle_runbook.md](kaggle_runbook.md) is the step-by-step guide, and `spinebench/kaggle.py` implements the stages with the commands below.

**Data rules.** Every command reads CSpineSeg where the team keeps it (the private Kaggle copy) and writes there too. The manifest, points, nnU-Net datasets and per-exam results are patient-level derived data: keep them out of Git (`outputs/` and `data/` are ignored).

## Metric definitions

- **Dice:** 3D Dice per structure (vertebral body, disc) and their macro mean. NaN when both masks are empty.
- **Official Dice:** the CSpineSeg descriptor's metric, ported from its notebook (MIT licence) and tested against a verbatim copy. It averages 2D Dice over every slice along the array's last axis and scores a slice empty in both masks as 1.0. It needs the NIfTI's stored axis order, so never reorient before calling it.
- **HD95:** the larger of the two directed 95th-percentile distances between surface voxels, in mm (MONAI's convention).
- **Normalized surface Dice:** the share of both surfaces lying within 2 mm of the other, counted in surface voxels.
- **Extent rule:** before the Dice-type metrics, output above or below the expert mask's craniocaudal extent is removed, the same for every tool. Level identification uses the uncropped output.
- **Level identification:** a level point is right when it falls inside a predicted structure of the same kind (a body point in a body or whole vertebra, a disc point in a disc) with the same level name. Wrong names are reported with their offset in vertebra steps, so off-by-one errors are visible. Outputs without level names, such as CSpineSeg-protocol models and the tools without level IDs, get levels by counting down from C2, and the results say `counted from C2`.
- **Per-level Dice and centroid error:** the adjudicated points name the expert mask's connected components, so each level's body and disc can be scored separately. A fused block holding several points is counted, not scored.
- **Whole-vertebra outputs:** `--vertebra-rule canal` (the default) keeps the bone in front of the tool's own canal label, plus `--margin-mm`; fix the margin on development exams (`--role development`) before reading any test score. `--vertebra-rule whole` scores the whole vertebra as body, for a descriptive number only.

Statistics follow Section 5.6: the patient is the unit; intervals come from a patient-level bootstrap with 2,000 resamples. Level accuracy over points also gets a Wilson interval whose sample size is shrunk by the design effect of clustering within patients. Non-inferiority holds when the lower end of the 95% interval of the paired difference lies above minus the margin. `stats.noninferiority_power` gives the normal-approximation power: with 76 patients and a margin of 0.01, it is 83% at a paired SD of 0.03 and over 99% at 0.02.

## Week 0 on Kaggle (CPU only)

The repository is private, so notebooks import the toolkit from the private Kaggle dataset `hatemmadi/spinebench-code`, which holds the package and nothing else. Add it as an input, then:

```python
import shutil, sys
from pathlib import Path
source = next(p.parent for p in Path("/kaggle/input").rglob("__init__.py")
              if (p.parent / "splits.py").exists() and (p.parent / "levels.py").exists())
shutil.copytree(source, "/tmp/pkg/spinebench", dirs_exist_ok=True)
sys.path.insert(0, "/tmp/pkg")
```

Upload a new version of that dataset whenever `spinebench/` changes (`kaggle datasets version -p <folder> -m "<message>" -r zip`), and check it is still private afterwards.

Kaggle has mounted datasets at `/kaggle/input/datasets/<owner>/<name>` (seen on 2026-10-30) as well as at `/kaggle/input/<name>`, so check with `ls /kaggle/input`. The commands below assume:

```bash
CSPINESEG=/kaggle/input/datasets/hatemmadi/duke-cspineseg-private   # or /kaggle/input/duke-cspineseg-private
```

**1. The split manifest.** With `hatemmadi/duke-cspineseg-private` attached and internet on (to fetch False Confidence's split files at the pinned commit):

```bash
python -m spinebench splits --data-root $CSPINESEG --out-dir /kaggle/working/splits
```

It writes `cspineseg_split_manifest.tsv` and a summary with counts and SHA-256 hashes only. Record the manifest's hash in the paper's methods; keep the file with the data. The command stops with an explanation if the inputs disagree: a False Confidence exam missing from the provenance table, a patient ID conflict, or a non-expert mask in the gold split.

**Done on 2026-10-30** in the private notebook `hatemmadi/spinebench-cspineseg-splits` (24 seconds on CPU). The manifest covers 1,255 exams from 1,232 patients, and every input check passed. Its roles are 76 test, 414 development (10 of them practice), 764 silver and 1 excluded. No test patient has another exam. Its SHA-256 is `bec7acffef29aba86c45edd61b8cab948361e3c2737cb0606088ea35ed28d8db`. To use it in another notebook, add that notebook's output as an input; to share it with a collaborator, share the notebook.

**2. The annotators' worklists.** Section 5.5 and the [protocol](level_point_protocol.md).

**3. nnU-Net raw datasets.** Write them to local disk, not to the saved output:

```bash
python -m spinebench nnunet --manifest cspineseg_split_manifest.tsv --data-root $CSPINESEG \
  --out /kaggle/temp/nnUNet_raw --subset gold --dataset-id 101
```

Subsets: `gold` (M_gold: False Confidence's gold train and val exams), `mix` (M_mix: its mixed train and val exams), `development`, `development+silver`. All four put the same 76 test exams in `imagesTs`. Each dataset holds `case_id_mapping.json` and a patient-grouped `splits_final.json`.

## Training on Kaggle

Per Section 5.7, every model is nnU-Net ResEnc-M, 3d_fullres, which fits Kaggle's 16 GB T4s; Kaggle has no 24 GB GPU for ResEnc-L. The `nnunet-prepare`, `nnunet-train` and `nnunet-predict` stages ([runbook](kaggle_runbook.md)) run these commands for you:

```bash
export nnUNet_raw=/kaggle/temp/nnUNet_raw nnUNet_preprocessed=/kaggle/working/nnUNet_preprocessed nnUNet_results=/kaggle/working/nnUNet_results
nnUNetv2_plan_and_preprocess -d 101 -pl nnUNetPlannerResEncM -c 3d_fullres -np 4 --verify_dataset_integrity
cp $nnUNet_raw/Dataset101_CSpineSegGold/splits_final.json $nnUNet_preprocessed/Dataset101_CSpineSegGold/
nnUNetv2_train 101 3d_fullres 0 -p nnUNetResEncUNetMPlans -tr nnUNetTrainer_spinebench
```

- **Preprocess once, on CPU.** `nnunet-prepare` saves `nnUNet_preprocessed` with its output; the training runs attach it instead of preprocessing again on GPU time.
- **Masks get their image's header.** nnU-Net's integrity check rejects an image and mask whose headers differ, and CSpineSeg's differ by rounding: across all 1,255 masks, the two headers put no voxel more than 0.0046 mm apart, about a hundredth of a voxel (the `geometry` stage, 2026-10-30). `nnunet-prepare` therefore writes each mask with its image's header. It refuses any mask that is off its image's grid by a quarter of a voxel or more, or has another shape; none does.
- **Checkpoint often, resume across 12-hour sessions.** nnU-Net's default trainer saves `checkpoint_latest.pth` every 50 epochs. `nnunet-train` installs `nnUNetTrainer_spinebench`, which saves one every 10 epochs, and stops at 11 hours so Kaggle saves the output. The next session attaches that output and continues with `--c`.
- **Two folds per session.** A T4 x2 session trains two folds side by side, one per GPU (`folds: (0, 1)`). The quota counts session time, so this halves the cost of a fold. In the timing run on 2026-10-30, both GPUs ran at 98–100% while the 4 CPUs prepared the batches.
- **250 epochs.** On a T4, ResEnc-M 3d_fullres (patch 14 × 320 × 320, batch 2) takes about 1.2 s per iteration, so nnU-Net's 1,000 epochs of 250 iterations would take about 85 hours per fold. Following the plan's rule for that case (Section 5.7), `nnunet-train` trains every model with `nnUNetTrainer_250epochs`, about 21 hours per fold; `base_trainer: "nnUNetTrainer"` gives the full schedule. Report the schedule.
- **No torch.compile; crashed folds restart.** nnU-Net compiles the network by default on CUDA. In the first two-fold run, with it on, one fold's data workers crashed at start-up ("free(): invalid size"); with it off, both folds trained. `nnunet-train` turns it off (`torch_compile: True` turns it on) and starts a crashed fold again from its last checkpoint, up to three times.

Predicting the test exams (`nnunet-predict`) runs `nnUNetv2_predict -i <imagesTs> -o <out> -d 101 -c 3d_fullres -p nnUNetResEncUNetMPlans -tr nnUNetTrainer_spinebench -f 0`. It then names each prediction after its exam, using `case_id_mapping.json`, so `evaluate --tool cspineseg` can score it.

## B's model

B is one nnU-Net model trained on four datasets whose labels conflict (plan, Section 5.3). Three modules hold it, and the [runbook](kaggle_runbook.md#bs-stages-built-2026-11-06-not-yet-run-on-kaggle) has its stages.

**`spinebench/multidataset.py`: one label set, and each dataset read through it.**
- **B's classes:** `labelmaps.B_CLASSES`, 73 in all. They are background; C1, as one class, since the atlas has no body; and for each vertebra from C2 to S1 its body, its posterior elements and the disc below it. B writes these classes, and `evaluate --tool spinebench-b` scores them.
- **A label is a set:** each dataset's label stands for the set of B's classes it may be, so no protocol is converted into another.
  - CSpineSeg's body is a body of any level, and its disc a disc of any level. Its background may also be C1, posterior elements, or a body or disc below T1, since annotation was expected from C2 through T1 only.
  - whole-spine's and spine-generic's vertebra L is L's body or its posterior elements.
  - SPIDER's labels are "a vertebra" and "a disc", because it numbers from the bottom of the image. Its background may also be the sacrum, which it leaves unlabelled.
  - A value a map does not list, such as TotalSpineSeg's L6 in spine-generic, may be any class.
- **Protocols and weights:** each protocol (a dataset, and for CSpineSeg a provenance) has its own label IDs, 109 in all, and a weight. The weights follow the plan's order of label quality: expert 1.0; manually corrected or expert-supervised 0.75 (whole-spine, SPIDER); silver 0.5 (spine-generic, CSpineSeg silver). They are starting values, to fix by ablation on development data.
- **One voxel order:** every image and label is written in RAS voxel order. nnU-Net keeps each file's own order, so otherwise head-to-foot, which levels depend on, would differ between datasets.
- **Splits (decided 2026-11-06; plan, Section 5.3):**
  - CSpineSeg trains on its development and silver exams; its 76 test exams are test images only. Its folds are balanced over expert and silver exams.
  - whole-spine holds nothing out. B is scored on it out of fold: each subject by the fold model that never saw it. The `heldout` option of `b-prepare` keeps a fraction out instead.
  - spine-generic's folds are grouped by site: participants.tsv's 43 `institution_id` sites, joined where one person was scanned at several sites under different subject IDs (same sex, age, height and weight). That makes 36 groups. The folds are balanced over scanner vendors. Each subject's validation prediction comes from a fold model that never saw its site group: those out-of-fold predictions are B's 43-site test.
  - SPIDER trains on all its public T2 studies; its hidden test is the clean one.
  - The neck-positions images are test images only.
  - Folds never split a patient, a subject or a site group.
- **Model choices:** judge every ablation and rule only on `multidataset.SELECTION_PROTOCOLS`, CSpineSeg expert exams and whole-spine. Never use anything measured on spine-generic or neck positions, which are B's tests. `summary_b.json` puts those numbers under `for_selection`.

**`spinebench/marginal.py`: the loss.**
- **Cross-entropy:** on the probability of the voxel's set (marginal cross-entropy).
- **Dice:** per protocol and label, nnU-Net style. A false positive counts only where a voxel's own label rules the class out, so an unlabelled T3 body on a CSpineSeg exam is no error.
- **Weights are absolute:**
  - cross-entropy is multiplied by the voxel's protocol weight and averaged over all labelled voxels;
  - each protocol's Dice is multiplied by its weight and averaged over the protocols in the batch;
  - so silver at 0.5 counts half even in a batch of silver only. Dividing by the weights, as the first version did, cancelled them.

**`spinebench/b_trainer.py`: the nnU-Net 2.8.1 trainer `nnUNetTrainer_spinebenchB` and its ablation arms.**
- **Fine classes out:** the network outputs B's 73 classes, so `nnUNetv2_predict` writes them.
- **Augmentation keeps up up:** mirroring is left-right only, in training and at inference, and rotations stay within 15 degrees. nnU-Net's defaults mirror on every axis and, for thick-slice data, rotate the sagittal plane by up to 180 degrees, which would turn C2 into another level.
- **Sampling:** each protocol's share of the draws grows with the square root of its size. CSpineSeg's expert exams then get about 24% of the draws and whole-spine about 9%; under nnU-Net's uniform draw over cases they would get 24% and 3%.
- **Ablation arms:** each is a subclass with its own model folder, so two arms can train side by side, one per T4. The `trainer` option takes:
  - `b-uniform`: nnU-Net's uniform draw;
  - `b-perdataset`: square-root sampling over datasets;
  - `b-equalweights`: all weights 1;
  - `b-token`: the dataset token. The network also sees which dataset each image comes from, as one-hot input channels. Training and validation cases take their own dataset's token. For prediction, `nnunet-predict`'s `token` option names it; the default is `cspineseg`, and the neck-positions images take `spine-generic`.
- **Validation:** the running validation Dice is over bone and disc. After training, `validation/summary_b.json` gives B's Dice per protocol and label, and the `for_selection` numbers.
- **Export:** the validation after training, and `nnunet-predict` for B's models, turn logits into labels with `spinebench/nnunet_export.py`. It resamples one class at a time, with torch and nnU-Net's own resampling scheme, keeping the argmax as it goes, and exports at most two cases at once. nnU-Net's own export holds all 73 classes in float64, 8.8 GB for one whole-spine case, for up to ten cases at once, and ran B's smoke test out of memory on Kaggle. The labels match nnU-Net's except where two classes tie at float16 precision, a few voxels in a million. It is also 8 to 24 times faster.

**After training:**
- `b-collect` gathers each fold's validation predictions: B's out-of-fold results on spine-generic, whole-spine and CSpineSeg's development exams.
- `nnunet-predict` with `"folds": (k,)` predicts the test images with fold k alone; B is reported per fold beside the ensemble.
- `score` scores B, its folds and arms, and both baselines on the CSpineSeg test exams, with the other models.

**`spinebench/external.py`: B's tests beyond CSpineSeg (`score-external`).**
- **Disc points:** spine-generic's and neck positions' manual disc points are Spinal Cord Toolbox label images, one voxel per disc at its posterior tip: 3 is C2-C3, 4 is C3-C4, and so on. A point sits on the disc's edge, not inside it, so it takes the level of the nearest voxel B labels as disc within 5 mm, a radius fixed before any score was read. With no predicted disc that close, the point is missed. B is a T2 model, so only the T2w points count.
- **spine-generic:** level accuracy from the out-of-fold predictions, with Wilson intervals clustered by site group, so a person scanned at several sites counts once. Also given per vendor and per site.
- **Neck positions:** level accuracy per posture, clustered by subject.
- **whole-spine:** out-of-fold marginal Dice per vertebra and disc against its corrected labels.
- **The guard:** model choices may use whole-spine. spine-generic and neck positions are B's tests, so the stage scores them only with `{"frozen": True}`, once B is final.

**`spinebench/baselines.py`: baselines 3 and 4.**
- **Baseline 3, two-stage (`baseline-two-stage`):** M_mix's masks with TotalSpineSeg's levels. Each body or disc of M_mix takes the TotalSpineSeg level covering most of its voxels; one it does not overlap keeps no level. The masks are M_mix's exactly, so only level identification differs. `evaluate --tool two-stage` scores it.
- **Baseline 4, naive pooling (`b-prepare` with `"naive": True`, dataset 202):** the same cases and folds as B, but every label is forced onto one of B's classes by heuristics, and the model trains with B's trainer. With single classes, the marginal loss is nnU-Net's own.
  - CSpineSeg's bodies are counted down from C2. Its background stays background, posterior elements included: exactly the conflict B's label sets avoid.
  - whole-spine's and spine-generic's vertebrae are cut into body and posterior elements by A's canal rule.
  - SPIDER's lowest vertebra is taken as L5.
  - Unnamed voxels carry no loss.

**Not built:** the optional SPIDER grand-challenge container. Everything else in B's plan has code.

## Running the public tools (A)

On Kaggle, the `tool` stage installs each tool and runs it for you through `python -m spinebench run-tool`, one exam per GPU at once on a T4 x2 session. It writes every output as `<stem>.nii.gz` (and SPINEPS's subregions as `<stem>_spine.nii.gz`), so the default `--pattern` works and the patterns below are only needed when running a tool by hand. Install each tool at its pinned version ([pins](tool_training_data.md#version-pins-for-a)), run it on every expert exam's image, and record the versions and every weight file's hash. The `tool` stage records them for you, in `provenance/<time>/environment.txt` and `weights.csv` beside the outputs. The commands and output names below were read from each tool's code at that version. TotalSpineSeg (without `--iso`) and VIBESegmentator document that they write their output on the input image's grid.

`evaluate` scores on the image's grid, where the tools' outputs and the level points were made. It reads the expert mask on that grid, since the mask's header differs from its image's by rounding only (see the nnU-Net notes above). An output whose grid is off the image's by a quarter of a voxel or more at any corner is moved onto it by nearest-neighbour lookup, and its row records `resampled`.

| Tool | Command for one image | Output to score | `evaluate` options |
|---|---|---|---|
| TotalSpineSeg r20260730 | `totalspineseg <image>.nii.gz out/` | `out/step2_output/<image>.nii.gz` | `--tool totalspineseg --pattern "step2_output/{stem}.nii.gz"` |
| TotalSpineSeg in SCT 7.3 | `sct_deepseg spine -i <image>.nii.gz -label-vert 1` (without `-label-vert 1` it stops after step 1, which labels C1 and then gives every other vertebra one shared label) | `<image>_totalspineseg_all.nii.gz` | `--tool totalspineseg --pattern "{stem}_totalspineseg_all.nii.gz"` |
| SPINEPS v2.1.3 | `spineps sample -i <image>.nii.gz -ms t2w -mi instance` | `derivatives_seg/*_seg-vert_msk.nii.gz` (instances) and `*_seg-spine_msk.nii.gz` (subregions); a non-BIDS input name becomes `sub-<name>_...`, so check the names on the first exam | `--tool spineps --pattern "<instance name>" --semantic-pattern "<subregion name>"` |
| TotalSegmentator `vertebrae_mr` | `TotalSegmentator -i <image>.nii.gz -o <stem>.nii.gz --task vertebrae_mr --ml` | `<stem>.nii.gz` | `--tool totalsegmentator-vertebrae_mr`. It has no discs, canal or cord, so borrow a canal: `--canal-pattern "<tss>/step2_output/{stem}.nii.gz" --canal-values 1 2` |
| TotalSegmentator `total_mr` | the same with `--task total_mr` | `<stem>.nii.gz` | `--tool totalsegmentator-total_mr`. One vertebra class and one disc class, so levels are counted from C2; its cord stands in for the canal |
| MRSegmentator 2.0.0 | `mrsegmentator -i <image>.nii.gz -o out` | `out/<image>_seg.nii.gz` | `--tool mrsegmentator --pattern "{stem}_seg.nii.gz"`, with a borrowed canal as for `vertebrae_mr`. A bodies-only check at most: whole vertebrae, no discs |
| VIBESegmentator, model 99 | `python run_VIBESegmentator.py --img <image>.nii.gz --out_path <stem>.nii.gz --dataset_id 99` (code v1.1.0 or later) | `<stem>.nii.gz` | `--tool vibesegmentator`. Separate body, posterior-element, disc and canal classes, no level IDs |

Label maps live in `spinebench/labelmaps.py`, each with the file and commit its values come from. Points worth knowing:
- TotalSpineSeg can write L6 (46) and an L5-L6 disc (96), which its README table omits.
- SPINEPS's endplates join the disc they bound, as in CSpineSeg's protocol, unless `--spineps-endplates background`.
- SPINEPS's 101 (a disc-labelled piece above C2's body, which it numbers "below C1"), and its 125, 126 and 128, are discs without a level, as are their endplates (100 higher).
- SPIDER's numbers count from the bottom of the image, and its masks have no sacrum.
- whole-spine uses the legacy TotalSegMRI r20240220 map.

## Scoring

```bash
python -m spinebench evaluate --tool cspineseg --manifest cspineseg_split_manifest.tsv \
  --data-root $CSPINESEG --predictions predictions/gold --pattern "{stem}.nii.gz" \
  --points final_points --out results/gold
python -m spinebench summarize results/gold results/totalspineseg results/spineps --output summary.csv
python -m spinebench compare --new results/B \
  --test results/totalspineseg:level_accuracy --test results/spineps:level_accuracy \
  --test results/gold:macro_dice:0.01 --output primary_family.csv
```

`evaluate` writes `exams.csv` (one row per exam), `points.csv` (one row per level point, with the outcome and offset) and `levels.csv` (per-level Dice and centroid error). Outputs on another voxel grid are moved onto the image's grid by nearest-neighbour lookup, and the row records `resampled`. In `compare`, each `--test` is one member of the primary family: without a margin it is a paired difference (exact McNemar for `all_levels_correct`), and with a margin it is a non-inferiority test. Holm's correction runs across all the tests in one call.
