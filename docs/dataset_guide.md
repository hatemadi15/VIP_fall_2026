# CSpineSeg dataset guide and demo map

This document is the speaking guide for the Step 2 dataset demonstration.

## One-sentence description

CSpineSeg contains 1,255 de-identified, non-contrast sagittal T2 cervical-spine MRI examinations from 1,232 patients, converted into model-ready NIfTI volumes and paired with three-class segmentation masks, plus original DICOM series and six metadata tables. One of the 1,255 series is a localizer with anomalous dimensions, so analyses such as False Confidence use 1,254 exams from 1,231 patients.

## What to show in the meeting

1. Open one sagittal MRI slice.
2. Show the mask alone: 0 background, 1 vertebral body, 2 intervertebral disc.
3. Overlay the mask on the MRI using red for vertebral bodies and green for discs.
4. Show the image and mask filenames side by side; the mask adds `_SEG` before `.nii.gz`.
5. Show the patient/case identifier parsed from the filename and its matching metadata rows.
6. State whether the mask is expert (gold) or model-generated (silver), from MIDRC's `annotation_method` field. If the field cannot be read for the selected record, say so - never guess.
7. Show key MR fields: manufacturer/model, field strength, echo/repetition time, pixel spacing, slice thickness, spacing between slices, and instance count.

The script in `demo/cspineseg_demo.py` automates items 1-5 and records item 6 as unknown. For item 6, use `demo/research_datasets_demo.py show cspineseg --query-midrc`, which reads MIDRC's live field (see the README).

## Four downloadable bundles

| MIDRC bundle | Contents | Why it matters |
|---|---|---|
| Structured Data TSVs | Six tab-separated metadata tables | Demographics, acquisition parameters, and identifiers |
| MRI Image Files | Original de-identified DICOM series, stored in ZIP archives | Closest representation of the scanner output |
| Annotation Files | MRI volumes converted from DICOM to NIfTI | Model-ready image input; despite the name, these are images, not masks |
| Segmentation Files | NIfTI masks corresponding to the converted MRI volumes | Model targets with values 0/1/2 |

The word **Annotation** in the MIDRC bundle name is easy to misread. In the data descriptor, Annotation Files are converted MRI images. Segmentation Files contain the actual masks.

## Directory and identifier relationship

The descriptor gives the following DICOM organization:

```text
case_image/
  {Patient_ID}/
    {Study_Instance_UID}/
      {Series_Instance_UID}.zip
```

Converted image names encode the de-identified patient, study/accession, and series. The matching segmentation name is identical except for `_SEG` before `.nii.gz`.

```text
<patient>_Study-MR-<study>_Series-<series>.nii.gz
<patient>_Study-MR-<study>_Series-<series>_SEG.nii.gz
```

Some downloads may preserve nested folders while manifests or extracted bundles may appear flat. The safe pairing rule is the normalized NIfTI basename, not list order.

```mermaid
flowchart TD
    C["Case TSV: demographics"] -->|case/patient ID| S["Imaging-study and MR-series TSVs"]
    S -->|study and series IDs| D["DICOM series ZIP"]
    S -->|same identifiers| N["Converted MRI NIfTI"]
    N -->|same stem + _SEG| M["Segmentation NIfTI"]
```

## Six structured metadata tables

The official exploratory notebook lists:

- `annotation_file_RSNA_20250321.tsv`
- `case_RSNA_20250321.tsv`
- `clinical_manifest_RSNA_20250321.tsv`
- `image_manifest_RSNA_20250321.tsv`
- `imaging_study_RSNA_20250321.tsv`
- `mr_series_RSNA_20250321.tsv`

The case table contains 1,232 rows and fields including `submitter_id`, `age_at_index`, `age_at_index_gt89`, `race`, `sex`, and `ethnicity`. The MR-series table contains 1,255 rows and 40 columns, including:

- linkage: `case_ids`, `imaging_studies.submitter_id`, `submitter_id`, `series_uid`
- scanner: `manufacturer`, `manufacturer_model_name`, `software_version`, `magnetic_field_strength`
- sequence: `series_description`, `mr_acquisition_type`, `scanning_sequence`, `sequence_variant`, `sequence_name`
- geometry/acquisition: `pixel_spacing`, `slice_thickness`, `spacing_between_slices`, `echo_time`, `repetition_time`, `number_of_instances`
- data identity: `modality`, `data_type`, `data_format`, `data_category`

The demo searches all TSV columns for the selected de-identified case identifier and records matching rows. For analysis code, replace this exploratory search with explicit joins after verifying the released table dictionary.

## Mask definition

| Value | Display color | Meaning |
|---:|---|---|
| 0 | Transparent/black | Background |
| 1 | Red | Vertebral bodies |
| 2 | Green | Intervertebral discs |

Protocol details from the descriptor:

- Vertebral bodies include visible osteophytes and uncovertebral joints but exclude pedicles/posterior elements.
- Annotation was expected from at least C2 through T1; C1 was intentionally excluded.
- Disc masks include visible disc space, bulge/herniation, intradiscal fluid/gas, disc-osteophyte complexes, and adjacent endplates.
- The posterior longitudinal ligament and surgical hardware were excluded.
- Fused vertebral segments were treated as one block segment.

## Gold versus silver masks

- **Gold:** 491 examinations from 481 patients were manually drafted, then reviewed/revised and approved by board-certified radiologists.
- **Silver:** 764 examinations were labeled automatically by the authors' best nnU-Net ensemble. These masks were not manually reviewed; only the mid-sagittal image slice was checked for image quality and consistency.

Do not infer provenance from the `_SEG` suffix: both kinds are segmentation files. Do not trust the bundled `annotation_file` table either, because it marks every mask `Retrospective_auto`. The authoritative source is MIDRC's live `annotation_method` field, which marks the 491 expert masks `Retrospective_expert` and can be read from MIDRC's public API without a login, as False Confidence's code does. The Kaggle copy's `CSpineSeg_mask_provenance.csv` records that field for every mask.

## Access behavior

The collection page and metadata are publicly viewable, but file downloads require MIDRC login. The descriptor instructs users to register, log in, and follow the MIDRC Data Use Agreement. This repository intentionally contains no medical volumes or credentials.

## Demo commands

Published preview and file-pair inventory, without a MIDRC login:

```bash
python demo/cspineseg_demo.py --published-example
```

Real downloaded data:

```bash
pip install -r demo/requirements.txt
python demo/cspineseg_demo.py --data-root /path/to/unzipped/CSpineSeg
```

Specific case:

```bash
python demo/cspineseg_demo.py \
  --data-root /path/to/unzipped/CSpineSeg \
  --case-id <patient>
```

## Sources

- [MIDRC collection record](https://data.midrc.org/discovery/H6K0-A61V)
- [Scientific Data descriptor](https://doi.org/10.1038/s41597-025-05975-w)
- [Official code and example](https://github.com/JikaiZ/CSpineSeg)

