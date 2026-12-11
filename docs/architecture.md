# System Architecture

## Project overview

The **PCB Defect Classification Assistant** is an image-classification
project for classifying pre-extracted printed circuit board (PCB) defect
regions of interest (ROIs).

The current implementation focuses on dataset preparation, ROI
generation, model training, validation, and evaluation. The selected
model is MobileNetV2 with a frozen ImageNet-pretrained feature extractor
and a task-specific classifier.

This project classifies an ROI that has already been extracted. It does
**not** currently detect or localize defects in a complete PCB image.

## Current pipeline

``` text
PCB-IND dataset
      |
      v
COCO annotations and source images
      |
      v
Dataset audit and annotation validation
      |
      v
ROI extraction
  - annotation bounding boxes
  - padding variants
  - RGB JPEG crops
      |
      v
Official train / validation / test splits
      |
      v
Image preprocessing
  - resize to 224 x 224
  - ImageNet normalization
  - training-only random horizontal / vertical flips
      |
      v
MobileNetV2
  - ImageNet-pretrained feature extractor
  - frozen backbone
  - task-specific 8-class classifier
      |
      v
Validation-based checkpoint selection
      |
      v
Test-set evaluation
```

## Dataset and preprocessing

The project uses the PCB-IND v4 dataset and its COCO annotations. The
original train, validation, and test partitions are preserved.

Defect ROIs are generated from annotated bounding boxes. The project
contains two padding variants:

-   `padding_10`
-   `padding_25`

Each variant contains 5,931 ROI crops. The selected MobileNetV2
candidate uses `padding_25`.

Images are resized to 224 x 224 pixels. Training images receive random
horizontal and vertical flips. Validation and test images use
deterministic resizing and normalization only.

The normalization uses the standard ImageNet channel statistics expected
by the pretrained MobileNetV2 weights.

## Model architecture

The selected candidate is torchvision MobileNetV2 initialized with
ImageNet pretrained weights.

-   The feature extractor is frozen during training.
-   The original classification head is replaced with a classifier for
    eight PCB defect classes.
-   The model is trained with cross-entropy loss and Adam.
-   The checkpoint is selected using validation Macro-F1.
-   The selected validation checkpoint is from epoch 13.

The project also implemented a custom CNN and controlled variants using
dropout and class-weighted loss. MobileNetV2 performed best on the
validation comparison.

## Evaluation strategy

The official validation split is used for model comparison and
checkpoint selection. The test split is kept separate from training and
tuning.

The selected MobileNetV2 padding-25 checkpoint was evaluated on the test
split. The test set has already been inspected for this candidate; it
must not be used for further hyperparameter tuning or repeated model
selection.

See [model_card.md](model_card.md) for the selected model's metrics and
limitations.

## Repository responsibilities

| **Location** | **Responsibility** |
| :-- | --- |
| `src/pcb_defect/data/` | Dataset and preprocessing components |
| `src/pcb_defect/models/` | Model architecture definitions |
| `src/pcb_defect/training/` | Training configuration, engine, and metrics |
| `src/pcb_defect/utils/` | Shared utilities such as report writing |
| `scripts/data/` | Dataset audit and ROI preparation entry points |
| `scripts/training/` | Reproducible training entry points |
| `scripts/evaluation/` | Validation and test evaluation entry points |
| `reports/` | Locally generated experiment and evaluation outputs |
| `models/` | Locally saved model checkpoints |

Dataset files, checkpoints, and generated reports are excluded from
version control according to the repository's ignore rules.

## Planned inference and deployment components

The following are roadmap items, not claims about the current
implementation:

1.  A reusable inference module for loading the selected checkpoint and
    preprocessing an ROI.
2.  ONNX export and numerical/prediction consistency checks against
    PyTorch.
3.  A FastAPI service for submitting an ROI and returning the predicted
    class and scores.
4.  A Docker image for local execution.
5.  Local Kubernetes deployment and service verification.

The inference service will accept an already cropped ROI. Full-image
defect detection is outside the current scope unless a detection stage
is added in a future version.
