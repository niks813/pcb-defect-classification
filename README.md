# PCB Defect Classification Assistant

## Overview

The PCB Defect Classification Assistant is a computer vision and deep learning project designed to classify defects in printed circuit boards (PCBs).

The project uses image classification techniques to identify eight categories of PCB defects from candidate defect-region images.

It explores custom Convolutional Neural Networks (CNNs) and MobileNetV2 transfer learning to evaluate their effectiveness for industrial visual inspection.

## Problem Statement

Printed circuit boards require reliable quality inspection to identify manufacturing defects. Manual inspection can be time-consuming and difficult to scale.

This project investigates how deep learning can assist inspection workflows by automatically classifying candidate PCB defect regions.

## Project Objectives

- Audit and explore the PCB-IND dataset.
- Extract defect-region images using COCO bounding-box annotations.
- Develop a reproducible image preprocessing pipeline.
- Build and evaluate a custom CNN.
- Apply MobileNetV2 transfer learning and fine-tuning.
- Compare models using accuracy, macro-F1 and class-wise metrics.
- Analyze class imbalance and classification errors.
- Export the selected model to ONNX.
- Develop a local prediction API using FastAPI.
- Containerize the application using Docker.

## Defect Categories

1. Mouse Bite
2. Missing Copper
3. Scratch
4. Spurious Copper
5. Copper Burr
6. Stain
7. Short
8. Open

## Technology Stack

- Python 3.11
- PyTorch
- Torchvision
- NumPy and Pandas
- Matplotlib and Seaborn
- Scikit-learn
- Pillow
- FastAPI
- ONNX and ONNX Runtime
- Docker
- Git and GitHub

## Dataset

This project uses the PCB-IND dataset.

The dataset provides PCB images and object annotations in COCO, YOLO and Pascal VOC formats.

COCO annotations will be used as the canonical source for defect-region extraction.

The original train, validation and test splits will be preserved.

Dataset attribution and licence information are documented in [DATASET_ATTRIBUTION.md](DATASET_ATTRIBUTION.md).

## Project Status

Initial repository and environment setup.

## Important Scope

This project focuses on classifying candidate defect-region images (ROIs). It does not currently perform full-board defect detection or localization.