# Dataset Preparation Guide

This guide explains how to obtain PCB-IND v4, audit the original dataset, generate defect-region (ROI) crops, and validate the resulting dataset.

For the project overview, model results, and system design, see the root [README](/README.md).

## 1. Obtain the dataset

Download PCB-IND v4 from its official [Zenodo record](https://doi.org/10.5281/zenodo.19723114).
The project expects the downloaded archive to be named:
**PCB-IND_v4.zip**

Place it at:
```
data/raw/PCB-IND_v4.zip
```
Create the destination directory if necessary:
```
New-Item -ItemType Directory -Force data/raw
```
The audit and ROI-generation scripts read the ZIP archive directly. Manual extraction is not required.

Review the dataset's license and attribution requirements before redistributing any original images or derived crops. See [DATASET_ATTRIBUTION](/DATASET_ATTRIBUTION.md).

## 2. Set up the environment

From the repository root, create and activate the Python 3.11 virtual environment:
```
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```
Install the project and its dependencies:
```
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```
All subsequent commands assume that the virtual environment is active and the working directory is the project root.

## 3. Audit the original dataset

Run:
```
python scripts/data/audit_dataset.py
```
The audit reads data/raw/PCB-IND_v4.zip and performs:

- ZIP integrity verification.
- Image indexing and COCO annotation discovery.
- Image-reference and dimension checks.
- Category consistency checks across splits.
- Bounding-box validation.
- Empty-image identification.
- Duplicate-image and cross-split group-overlap checks.

### Audit outputs

Reports are saved under:
```
reports/experiments/dataset_audit/
```

| **File** | **Purpose** |
| :-- | :-- |
| audit_summary.json | Overall dataset audit summary |
| class_distribution.csv | Annotation counts by class and split |
| annotation_validation.csv | Annotation validation issues |
| image_audit.csv| Image metadata |
| duplicate_images.csv | Duplicate image records |
| split_group_overlap.csv |Group overlap |

Review the audit summary and validation reports before generating ROI crops.

The completed dataset audit resolved all 4,789 image references across the official splits. It reported no annotation validation issues and no cross-split duplicate groups.

## 4. Generate ROI crops

Run:
```
python scripts/data/build_roi_dataset.py
```
The script reads the original ZIP archive and its split-specific COCO annotation files.

For every annotation, it:

1. Resolves the source image. 
2. Converts the image to RGB.
3. Reads the COCO bounding box.
4. Calculates the padded crop coordinates.
5. Generates the configured ROI crops.
6. Saves the crops as JPEG images.
7. Records crop metadata in CSV manifests.

### Padding configurations

The script generates two datasets:

| **Configuration** | **Padding ratio** |
| :-- | --- |
| padding_10 | 10% |
| padding_25 | 25% |

Both variants use the same source annotations and official dataset splits. The crop boundaries differ according to the padding ratio.

### Output location
```
data/processed/roi_dataset/
```
Each padding configuration contains its own split directories and metadata manifest.
The images are saved as RGB JPEGs using quality 95.

**Important:** The builder refuses to overwrite an existing ROI dataset. If you need to regenerate the crops, first back up or remove the existing data/processed/roi_dataset/ directory.

If any annotations are skipped, the script reports the reasons and writes the available skip records to:
```
data/processed/roi_dataset/metadata/roi_skipped.csv
```
## 5. Validate the generated dataset

Run:
```
python scripts/data/validate_roi_dataset.py
```
The validation script checks both padding configurations.

### Manifest checks

- Both manifest files exist.
- Each manifest contains 5,931 records.
- Annotation IDs are not duplicated within a split.
- All expected splits are present.
- Both padding variants contain identical annotation IDs, image IDs, categories, and split assignments.

### Image checks

- Every referenced image exists.
- Images can be opened and verified.
- Images are JPEG format.
- Images use RGB color mode.
- Image dimensions are positive.

If image validation fails, error details are written to:
```
data/processed/roi_dataset/metadata/image_validation_errors.csv
```
Successful validation prints:
```
SUCCESS: Manifest validation passed.
SUCCESS: All ROI image files are valid.
```

## 6. Expected dataset structure

After successful generation, the processed dataset should have this structure:
```
data/
├── raw/
│   └── PCB-IND_v4.zip
│
└── processed/
    └── roi_dataset/
        ├── padding_10/
        │   ├── metadata/
        │   │   └── roi_manifest.csv
        │   ├── train/
        │   │   ├── copper_burr/
        │   │   ├── missing_copper/
        │   │   ├── mouse_bite/
        │   │   ├── open/
        │   │   ├── scratch/
        │   │   ├── short/
        │   │   ├── spurious_copper/
        │   │   └── stain/
        │   ├── validation/
        │   └── test/
        │
        └── padding_25/
            ├── metadata/
            │   └── roi_manifest.csv
            ├── train/
            ├── validation/
            └── test/
```
Each split contains one directory per defect class.

## 7. Expected counts

The original COCO annotation dataset contains:

| **Split** | **Images** | **Annotations** |
| :-- | --: | --: |
| Train | 3,833 | 4,746 |
| Validation | 478 | 638 |
| Test | 478 | 547 |
| **Total** | **4,789** | **5,931** |

he completed ROI generation produced the following counts for each padding configuration:

| **Split** | **ROI crops** |
| :-- | --: |
| Train | 4,746 |
| Validation | 638 |
| Test | 547 |
| **Total** | **5,931** |

Zero annotations were skipped during the completed generation.

### Class distribution

Counts below are shown as train / validation / test ROI counts.

| **Class** | **Train** | **Validation** | **Test** |
| :-- | --: | --: | --: |
| `copper_burr` | 1,023 | 75 | 76 |
| `missing_copper` | 1,364 | 218 | 132 |
| `mouse_bite` | 654 | 99 | 91 |
| `open` | 101 | 17 | 14 |
| `scratch` | 280 | 91 | 92 |
| `short` | 255 | 58 | 47 |
| `spurious_copper` | 576 | 41 | 43 |
| `stain` | 493 | 39 | 52 |
| **Total** | **4,746** | **638** | **547** |

The dataset is class-imbalanced. This is considered during model evaluation through metrics such as Macro-F1.

## 8. Image preprocessing

The training pipeline applies the following transformations:

- Resize to 224 × 224 pixels.
- RGB image conversion.
- Random horizontal and vertical flips during training only.
- Conversion to tensors.
- ImageNet mean and standard-deviation normalization.

Validation and test images use deterministic preprocessing without random augmentation.

## 9. Reproducibility guidelines

- Preserve the official train, validation, and test assignments.
- Do not move test samples into training or validation.
- Do not use test results for hyperparameter tuning or checkpoint selection.
- Record the dataset version and ROI padding configuration for each experiment.
- Run ROI validation before training.
- Keep the raw archive, generated ROI images, and other local dataset artifacts out of version control.

## 10. Troubleshooting

| **Problem** | **Action** |
| :-- | --- |
| Archive not found | Check that data/raw/PCB-IND_v4.zip exists. |
| ZIP integrity failure | Download the archive again from the official source. |
| COCO annotation files not found | Verify that the downloaded archive contains the expected split-specific annotation files. |
| Output directory already exists | Back up or remove the previous ROI dataset before regenerating. |
| Manifest validation fails | Inspect the generated manifests and confirm the correct dataset archive was used. |
| Image validation fails | Review image_validation_errors.csv. |