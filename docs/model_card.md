# Model Card: PCB Defect ROI Classifier

## Model summary

| **Field** | **Details** |
| :-- | :-- |
| Project | PCB Defect Classification Assistant |
| Selected architecture | MobileNetV2 |
| Initial weights | ImageNet pretrained |
| Input | RGB defect ROI image |
| Input size | 224 x 224 |
| Output | One of eight PCB defect classes |
| Selected ROI padding | `padding_25` |
| Backbone | Frozen during training |
| Loss | Cross-entropy |
| Optimizer | Adam |
| Checkpoint selection | Highest validation Macro-F1 |
| Selected checkpoint epoch | 13 |

This model classifies a **pre-extracted defect region**. It does not
locate defects in a full PCB image.

## Intended use

The model is an experimental portfolio project intended to:

-   Demonstrate an end-to-end image-classification workflow.
-   Classify cropped PCB defect regions into the dataset's eight
    categories.
-   Support learning and evaluation of transfer learning, model serving,
    and deployment engineering.

It is not validated for production quality inspection, safety-critical
decisions, or autonomous manufacturing decisions.

## Classes

The output classes are:

-   `copper_burr`
-   `missing_copper`
-   `mouse_bite`
-   `open`
-   `scratch`
-   `short`
-   `spurious_copper`
-   `stain`

The class index mapping must be taken from the project's dataset
configuration and preserved during inference.

## Training and model selection

The model was initialized from ImageNet-pretrained MobileNetV2 weights.
The feature extractor was frozen and a task-specific classifier was
trained for the eight dataset classes.

The validation comparison included:

-   MobileNetV2 with `padding_10`.
-   MobileNetV2 with `padding_25`.
-   MobileNetV2 with a reduced learning rate of 0.0005.
-   CustomCNN baseline.
-   CustomCNN with dropout.
-   CustomCNN with class-weighted loss.

The MobileNetV2 `padding_25` candidate achieved the highest observed
validation Macro-F1 and was selected.

## Validation results

| **Metric** | **Result** |
| :-- | --- |
| Best epoch | 13 |
| Accuracy | 80.41% |
| Macro-F1 | 73.66% |
| Weighted-F1 | 80.07% |

These are validation results used for model selection.

## Test results

The selected MobileNetV2 `padding_25` checkpoint was evaluated once on
the held-out test split.

| **Metric** | **Result** |
| :-- | --- |
| Test samples | 547 |
| Accuracy | 74.77% |
| Macro-F1 | 70.18% |
| Weighted-F1 | 74.84% |

The difference between validation and test performance indicates that
validation performance should not be assumed to transfer exactly to
unseen data.

The test set has already been evaluated and inspected. It must remain a
reporting reference and should not be reused for iterative model
selection.

## Limitations and risks

1.  **ROI-only input:** The model expects a cropped defect region. It
    cannot identify where defects occur in a full PCB image.
2.  **Dataset scope:** Results reflect the PCB-IND v4 dataset and its
    annotation conventions. Performance on other boards, imaging
    systems, lighting conditions, or manufacturing environments is
    unknown.
3.  **Class imbalance:** The dataset has uneven class counts. Macro-F1
    is reported to make per-class performance more visible, but
    individual classes may still perform substantially differently.
4.  **Limited evaluation sample:** The held-out test set contains 547
    ROIs. Results may vary on a larger or different production dataset.
5.  **No production validation:** The model has not been validated in a
    real manufacturing line or against operational quality-control
    requirements.
6.  **No calibrated confidence claim:** Predicted scores should not be
    interpreted as calibrated probabilities unless a separate
    calibration study is performed.
7.  **Human oversight:** Predictions should be reviewed by qualified
    personnel before any quality-control action.

## Ethical and operational considerations

A classification error could incorrectly label a defect or fail to flag
a defect category. This model should therefore be treated as a
decision-support prototype, not as a replacement for inspection
procedures or expert review.

Monitor per-class precision and recall, confusion patterns, data drift,
and performance on representative new data before considering
operational use.

## Artifacts and reproducibility

The selected checkpoint is stored locally at:

``` text
models/mobilenet_v2/best_padding_25.pth
```

Model checkpoints and dataset files are excluded from version control.
Reproduce the environment and data preparation steps using the
repository's project configuration and scripts.

The project roadmap includes a reusable inference module, ONNX export
and parity checks, a FastAPI service, Docker packaging, and local
Kubernetes deployment. These should be documented as implemented only
after they have been completed and tested.

## Dataset attribution

Training data: PCB-IND v4.

DOI: [10.5281/zenodo.19723114](https://doi.org/10.5281/zenodo.19723114).

License: [Creative Commons Attribution 4.0 International (CC BY
4.0)](https://creativecommons.org/licenses/by/4.0/).
