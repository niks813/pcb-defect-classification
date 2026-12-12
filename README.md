# PCB Defect Classification Assistant

## Overview

A computer vision and deep learning project for classifying printed circuit board (PCB) defects using image classification and transfer learning.
The project evaluates custom CNN architectures and MobileNetV2 to classify eight categories of defects from pre-extracted PCB defect regions (ROIs).
The implementation includes reproducible PyTorch training and evaluation pipelines, ONNX model export and inference, a FastAPI prediction service, and Docker-based local deployment.

**Scope:** This project performs defect-region classification. It does not currently detect or localize defects in complete PCB images.

## Problem Statement

Printed circuit boards require reliable quality inspection to identify manufacturing defects. Manual inspection can be time-consuming and difficult to scale.
This project investigates how deep learning can assist inspection workflows by automatically classifying candidate PCB defect regions.

## Project Objectives

- Audit and explore the PCB-IND dataset.
- Extract defect ROIs using COCO bounding-box annotations.
- Preserve the dataset's original train, validation, and test splits.
- Build reproducible PyTorch training and evaluation pipelines.
- Compare custom CNNs and MobileNetV2 transfer learning.
- Analyze model performance, class imbalance and classification errors.
- Develop an ONNX inference pipeline and local deployment service.

## Technology Stack

| **Category** | **Technologies** |
| :-- | :-- |
| Language | Python 3.11|
| Deep Learning | PyTorch, Torchvision |
|Data Processing | NumPy, Pandas |
| Image Processing | Pillow |
| Machine Learning | Scikit-learn |
| Visualization | Matplotlib and Seaborn |
| Model Export and Inference | ONNX, ONNX Runtime |
| API Development | FastAPI |
| Containerization | Docker |
| Version Control | Git, GitHub |

## Dataset

**PCB-IND v4** provides PCB images and defect annotations. This project uses its COCO annotations for ROI extraction.

- Eight defect categories.
- 4,789  source images across the original dataset splits.
- 5,931 annotation counts.
- Two ROI configurations: 10% and 25% bounding-box padding.
- Original train, validation and test partitions preserved.

| **Split** | **Images / ROIs** |
| :-- | --: |
| Training | 4,746 |
| Validation | 638 |
| Test | 547 |
| Total | 5,931 |

The dataset is not included in this repository.

## Model Experiments and Results

Six controlled experiments were conducted using validation performance for model comparison and checkpoint selection.

| **Experiment** | **Best Epoch** | **Accuracy** | **Macro-F1** | **Weighted-F1** |
| :-- | --: | --- | --- | --- |
| **MobileNetV2 — Padding 25** | 13 | **80.41%** | **73.66%** | **80.07%** |
| MobileNetV2 — Padding 10 |16 | 80.09% | 72.56% | 79.70% |
| MobileNetV2 — LR 0.0005| 10 | 78.68% | 70.12% | 77.71% |
| CustomCNN — Baseline | 10 | 75.08% | 63.56% | 73.86% |
| CustomCNN — Dropout 0.3 | 10 | 74.92% | 62.42% | 74.04% |
| CustomCNN — Weighted Loss | 6 | 71.63% | 62.38% | 71.55% |

MobileNetV2 with 25% ROI padding achieved the strongest observed validation performance and was selected as the final candidate.
The reduced learning-rate experiment was limited to 10 epochs due to CPU training time.

### Selected Model — Test Evaluation

The selected MobileNetV2 padding-25 checkpoint was evaluated on the held-out test set.

| **Metric** | **Test Result** |
| :-- | --: |
| Test samples | 547 |
| Accuracy | 74.77% |
| Macro-F1 | 70.18% |
| Weighted-F1 | 74.84% |

Best-performing classes by F1-score:

- Scratch: 90.17%
- Missing Copper: 82.91%

More challenging classes:

- Stain: 49.54%
- Open: 50.00%

The test set has already been evaluated and is reserved as a reporting reference, not for further model tuning.

## Key Observations

- MobileNetV2 outperformed the custom CNN experiments on validation Macro-F1.
- ROI padding influenced classification performance.
- Class imbalance and visual similarities between defects affect classification quality.
- Small defect regions can lose useful visual information when resized to 224 × 224 pixels.
- Per-class performance varies considerably, making Macro-F1 an important evaluation metric.

## Project Structure
```
pcb-defect-classification/
├── data/
├── docs/
├── models/
├── reports/
├── scripts/
│   ├── analysis/
│   ├── data/
│   ├── training/
│   ├── evaluation/
│   ├── deployment/
│   └── visualization/
├── src/
│   └── pcb_defect/
├── train.py
├── predict.py
├── tests/
├── DATASET_ATTRIBUTION.md
├── Dockerfile
├── pyproject.toml
└── README.md
```
Dataset files, model checkpoints and generated reports are excluded from version control.

## Setup

### Requirements

- Python 3.11
- Git
- Docker Desktop (optional, for containerized deployment)
- Windows, Linux or macOS

### Installation (Windows PowerShell)

1. Clone the repository
```
git clone https://github.com/niks813/pcb-defect-classification.git
```
2. Enter the project directory
```
cd pcb-defect-classification
```
3. Create a virtual environment
```
py -3.11 -m venv .venv
```
4. Activate the environment
```
.venv\Scripts\Activate.ps1
```
5. Upgrade pip
```
python -m pip install --upgrade pip
```
6. Install project and dependencies
```
python -m pip install -e ".[dev]"
```
Obtain PCB-IND v4 from its official source and follow the instructions in [Dataset Documentation](./docs/dataset.md) to prepare the local dataset.

### Docker Deployment

Docker provides a containerized way to run the PCB defect classification API without manually configuring the Python environment.

**Prerequisites**

- Docker Desktop installed and running.
- The trained model artifacts available locally.

**Required model artifacts**

Place the following files in models/mobilenet_v2/:
```
best_padding_25.pth
best_padding_25.onnx
best_padding_25.onnx.data
```
Model artifacts are excluded from Git version control and must be obtained or generated separately.

**Build the Docker image**

From the project root, run:
```
docker build -t pcb-defect-api .
```
Start the API
```
docker run --rm -p 8000:8000 pcb-defect-api
```
Access the API

- Swagger UI: http://localhost:8000/docs
- Health check: http://localhost:8000/health

Use the Swagger UI to upload a pre-extracted PCB defect ROI image
through the `POST /predict` endpoint and inspect the predicted class,
confidence score, and scores for all eight defect classes.

The returned scores are not calibrated probabilities.

Press `Ctrl+C` in the terminal to stop the container.

**Note:** The current API classifies pre-extracted PCB defect region-of-interest (ROI) images. It does not perform defect detection or localization on full PCB images.

## Documentation

- [System Architecture](./docs/architecture.md) — project pipeline, components and architecture.
- [Dataset Documentation](./docs/dataset.md) — dataset structure, annotations, splits and preprocessing.
- [Model Card](./docs/model_card.md) — selected model, evaluation results, intended use and limitations.
- [Dataset Attribution and Licence](./DATASET_ATTRIBUTION.md) — dataset provenance and licensing.

## Project Status and Roadmap

### Completed

- Dataset audit and validation.
- ROI extraction with two padding configurations.
- MobileNetV2 and CustomCNN experiments.
- Validation comparison and error analysis.
- Selected model test evaluation.
- PyTorch and ONNX inference pipelines.
- ONNX export and inference consistency validation.
- FastAPI prediction service with health and prediction endpoints.
- API tests covering health checks, valid images, empty uploads, and invalid images.
- Docker containerization and local API deployment.
- Docker image optimization and dependency verification.

## Limitations

This is an experimental portfolio project, not a certified industrial inspection system. Its performance has been evaluated on PCB-IND v4 and may not generalize to other manufacturing environments. Predictions require appropriate human oversight before operational use.