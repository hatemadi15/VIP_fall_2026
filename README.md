# VIP Fall 2026 - Cervical Spine MRI

Research kickoff for the Duke University Cervical Spine MRI Segmentation Dataset (CSpineSeg), MIDRC DOI [10.60701/H6K0-A61V](https://doi.org/10.60701/H6K0-A61V).

## Current status

- Step 1: literature review completed (cutoff: 2026-09-18).
- Step 2: lightweight dataset inspection and visualization demo implemented.
- Step 3: complementary-dataset search and paper direction completed (search date: 2026-09-30).

## Read first

- [Literature review and research gaps](docs/literature_review.md)
- [Dataset structure, labels, metadata, and linkage](docs/dataset_guide.md)
- [How the previous AUBMC CT paper connects](docs/previous_paper_notes.md)
- [Complementary datasets and suggested paper direction](docs/complementary_datasets_and_paper_direction.md)

## Five-minute demo

The preview command needs only Python's standard library. It downloads the official published example image and inventories a public download manifest without downloading medical volumes:

```bash
python demo/cspineseg_demo.py --published-example
```

After downloading and unzipping CSpineSeg from MIDRC, install the small demo environment and inspect a real image/mask pair:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r demo/requirements.txt

python demo/cspineseg_demo.py \
  --data-root /path/to/Duke-CspineSeg \
  --output-dir outputs
```

The script recursively finds a matching NIfTI image and `*_SEG.nii.gz` mask, chooses the sagittal slice with the most labeled pixels, and creates:

- `outputs/cspineseg_demo.png`: MRI, mask, overlay, and metadata summary.
- `outputs/cspineseg_record.json`: machine-readable paths, geometry, label counts, metadata matches, and optional DICOM information.

Use `--case-id 593973-...` to select a specific case. Run `python demo/cspineseg_demo.py --help` for all options.

## Data policy

Raw CSpineSeg medical data is deliberately excluded from Git. Download it from [MIDRC](https://data.midrc.org/discovery/H6K0-A61V) after logging in and follow the MIDRC Data Use Agreement. Do not commit downloaded DICOM, NIfTI, TSV, credentials, API keys, or generated patient-level outputs.

## Bottom line

CSpineSeg is an anatomical cervical MRI segmentation resource, not a fracture-labeled dataset. After the Step 3 search, the recommended directions are (A) benchmarking public spine-MRI tools against CSpineSeg expert masks, (B) a level-aware model trained across datasets with conflicting label protocols, and (D) lumbar-to-cervical degeneration grading validated with new radiologist grades; see [the Step 3 document](docs/complementary_datasets_and_paper_direction.md). Reproducing the attached AUBMC vertebral-compression-fracture classifier would require new pathology labels and is not supported by CSpineSeg alone.
