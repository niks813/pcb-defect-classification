# PCB Defect Classification Assistant

## Overview

The **PCB Defect Classification Assistant** is a computer vision and deep learning project designed to classify defects in printed circuit boards (PCBs).
The project uses image classification techniques to identify eight categories of PCB defects from candidate defect-region images.
It explores custom Convolutional Neural Networks (CNNs) and MobileNetV2 transfer learning to evaluate their effectiveness for industrial visual inspection.

## Problem Statement

Printed circuit boards require reliable quality inspection to identify manufacturing defects. Manual inspection can be time-consuming and difficult to scale.
This project investigates how deep learning can assist inspection workflows by automatically classifying candidate PCB defect regions.
The current implementation focuses on defect-region classification rather than detecting defects directly from complete PCB images.

## Project Objectives

- Audit and explore the PCB-IND dataset.
- Extract defect-region images using COCO bounding-box annotations.
- Preserve the dataset's original train, validation, and test splits.
- Develop a reproducible image preprocessing pipeline.
- Establish a MobileNetV2 transfer-learning baseline.
- Develop and evaluate a custom CNN.
- Explore fine-tuning and model optimization.
- Compare models using accuracy, macro-F1 and class-wise metrics.
- Analyze class imbalance and classification errors.
- Export the selected model to ONNX.
- Develop a local prediction API using FastAPI.
- Containerize the application using Docker.

## Defect Categories
The project covers eight defect categories:

1. Mouse Bite
2. Missing Copper
3. Scratch
4. Spurious Copper
5. Copper Burr
6. Stain
7. Short
8. Open

## Technology Stack

- **Language:** Python 3.11
- **Deep Learning:** PyTorch, Torchvision
- **Data Processing:** NumPy and Pandas
- **Image Processing:** Pillow
- **Visualization:** Matplotlib and Seaborn
- **Machine Learning:** Scikit-learn
- **Model Interoperability:** ONNX, ONNX Runtime
- **API:** FastAPI
- **Containerization:** Docker
- **Vesrion Control** Git and GitHub

## Dataset

This project uses the **PCB-IND dataset**.
The dataset provides PCB images and object annotations in COCO, YOLO and Pascal VOC formats.

**COCO** annotations are used as the canonical source for defect-region extraction.
The original train, validation, and test splits are preserved throughout preprocessing to avoid introducing data leakage.

## Dataset preparation

- Audited the dataset archive and verified image and annotation integrity.
- Verified all 4,789 annotated-dataset image references could be resolved.
- Identified 5,931 defect annotations across eight categories.
- Extracted 5,931 ROI images using the COCO bounding boxes.
- Generated two ROI configurations using 10% and 25% bounding-box padding.
- Validated the generated images, class directories, split membership, and ROI manifests.

| **Split** | **Images / ROIs** |
| :-- | --: |
| Training | 4,746 |
| Validation | 638 |
| Testing | 547 |
| Total | 5,931 |

The original dataset is not included in this repository. Refer to the dataset attribution document for its source and licensing information.
Dataset attribution and licence information are documented in [DATASET_ATTRIBUTION.md](DATASET_ATTRIBUTION.md).

## Baseline Experiments

A MobileNetV2 model pretrained on ImageNet was used to establish a transfer-learning baseline.
The initial experiments used a frozen feature extractor and a newly trained classification layer. Both ROI padding configurations were evaluated using the validation split.

### Validation results

| **Metric** | **10% Padding** | **25% Padding** |
| :-- | --: | --: |
| Accuracy | 80.09% | 80.41% |
| Macro-F1 | 72.56% | 73.66% |
| Weighted-F1 | 79.70% | 80.07% |
| Best Epoch | 16 | 13 |

The 25% padding configuration currently provides the stronger validation baseline based on macro-F1.
The difference is modest, so both configurations are retained for comparison.

### Validation Error Analysis

The selected baseline was further investigated using validation predictions, confusion matrices, ROI dimensions, and comparisons between original PCB images and extracted ROIs.

Key observations:

- The model achieved 513 correct predictions out of 638 validation samples.
- Stain and spurious copper were the most challenging categories, with validation error rates of 69.23% and 51.22%, respectively.
- Some defect categories exhibit visually similar characteristics, contributing to classification confusion.
- Smaller annotated defect regions were associated with higher error rates in several categories, particularly stain, copper burr, and open.
- Some small ROIs lose useful visual detail when resized to the model's 224 × 224 input dimensions.

These observations highlight the importance of defect visibility, annotation quality, and class-specific characteristics in PCB defect classification. The observed relationships are exploratory and do not establish causation.

### Test Set Evaluation

The selected MobileNetV2 model (padding_25) was evaluated on the held-out test set, which was not used during training or model selection.

| **Metric** | **Test** |
| :-- | :--  |
| Accuracy | 74.77% |
| Macro-F1 | 70.18% |
| Weighted-F1 | 74.84% |

The model achieved its strongest F1-score on **Scratch (90.17%)** and **Missing Copper (82.91%)**, while **Stain (49.54%)** and **Open (50.00%)** remained challenging.

These results establish the independent baseline for future model improvements. The test set will remain untouched during further experimentation.

## Visual Results

- **Training History:**
The training curves show the learning behaviour of the MobileNetV2 baseline trained with 10% ROI padding.

- **Test Set Evaluation:**
The confusion matrix and per-class F1-scores provide a closer look at performance on the held-out test set.

- **ROI Padding Comparison:**
Validation performance comparison between the two ROI extraction configurations.

## Limitations and Scope

- **Small defect regions:** Some defects occupy very few pixels in the original images. Extracting and resizing these regions can produce blurry inputs or insufficient visual detail.
- **Visual ambiguity:** Some defect categories have similar visual characteristics, making them difficult to distinguish.
- **Uneven class performance:** The baseline performs substantially better on certain categories than others. Stain and spurious copper remain particularly challenging.
- **Dataset limitations:** Performance depends on the quality, clarity, and representativeness of the available annotated samples.
- **Classification scope:** The current implementation classifies pre-extracted defect regions. It does not independently locate defects in a complete PCB image.
- **Generalization:** Validation performance does not guarantee equivalent performance on unseen industrial PCB images.

## Project Status

**Current stage:** MobileNetV2 baseline established, padding configurations compared, validation error analysis completed and independent evaluation on the untouched test split completed.

**Note**: This is an experimental portfolio project intended to demonstrate practical computer vision, deep learning, model evaluation, and deployment skills. It is not a certified industrial inspection system.