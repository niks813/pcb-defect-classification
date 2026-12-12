import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path

from torch.utils.data import DataLoader

from pcb_defect.models.custom_cnn import create_custom_cnn
from pcb_defect.training.dataset import create_datasets
from pcb_defect.training.engine import validate_one_epoch
from pcb_defect.training.metrics import calculate_metrics
from pcb_defect.utils.reporting import write_csv

from pcb_defect.training import custom_cnn_config as config


def load_model(device, class_names):
    """Load the selected baseline CustomCNN checkpoint."""

    checkpoint_path = config.MODEL_DIR / f"best_custom_cnn_{config.PADDING}.pth"

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"CustomCNN checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
    )

    if checkpoint.get("class_names") != class_names:
        raise ValueError("Checkpoint class mapping mismatch.")

    model = create_custom_cnn(
        num_classes=config.NUM_CLASSES,
        dropout=getattr(config, "DROPOUT", 0.0),
    ).to(device)

    state_dict = checkpoint["model_state_dict"].copy()

    # Support the original CustomCNN checkpoint layout.
    if (
        "classifier.3.weight" in state_dict
        and "classifier.4.weight" not in state_dict
    ):
        if "classifier.3.bias" not in state_dict:
            raise KeyError("Baseline checkpoint is missing classifier.3.bias.")

        state_dict["classifier.4.weight"] = state_dict.pop(
            "classifier.3.weight"
        )
        state_dict["classifier.4.bias"] = state_dict.pop(
            "classifier.3.bias"
        )

        print("Applied legacy classifier checkpoint compatibility mapping.")

    model.load_state_dict(state_dict, strict=True)
    model.eval()

    print(f"\nLoaded checkpoint: {checkpoint_path}")
    print(f"Checkpoint epoch: {checkpoint['epoch']}")

    return model, checkpoint


def save_prediction_report(dataset, labels, predictions, class_names, output_path):
    """Save image-level test predictions."""

    if not (
        len(dataset.samples) == len(labels) == len(predictions)
    ):
        raise ValueError("Image paths, labels, and predictions must have equal lengths.")

    rows = []

    for (image_path, _), actual, predicted in zip(
        dataset.samples,
        labels,
        predictions,
    ):
        rows.append({
            "image_path": Path(image_path).name,
            "actual_class": class_names[actual],
            "predicted_class": class_names[predicted],
            "correct": actual == predicted,
        })

    write_csv(rows, output_path)
    print(f"Test predictions saved: {output_path}")


def save_classification_report(report, output_path):
    """Save per-class and aggregate classification metrics."""

    rows = [
        {"class": name, **values}
        for name, values in report.items()
        if isinstance(values, dict)
    ]

    write_csv(rows, output_path)
    print(f"Classification report saved: {output_path}")


def save_confusion_matrix(matrix, class_names, output_path):
    """Save confusion matrix with explicit class labels."""

    rows = []

    for class_name, values in zip(class_names, matrix):
        row = {"actual_class": class_name}

        row.update({
            predicted_class: int(value)
            for predicted_class, value in zip(class_names, values)
        })

        rows.append(row)

    write_csv(rows, output_path)
    print(f"Confusion matrix saved: {output_path}")


def main():
    """Evaluate the selected baseline CustomCNN on the test set."""

    device = torch.device(config.DEVICE)

    num_threads = getattr(config, "NUM_THREADS", 4)
    torch.set_num_threads(num_threads)

    print("=" * 65)
    print("CUSTOM CNN FINAL TEST EVALUATION")
    print("=" * 65)
    print(f"Device: {device}")
    print(f"PyTorch threads: {torch.get_num_threads()}")
    print(f"Padding: {config.PADDING}")

    # Load the dataset using the established preprocessing pipeline.
    datasets_by_split = create_datasets(
        roi_root=config.ROI_DATASET_DIR,
        padding=config.PADDING,
        image_size=config.IMAGE_SIZE,
    )

    test_dataset = datasets_by_split["test"]
    class_names = test_dataset.classes

    if class_names != config.CLASS_NAMES:
        raise ValueError("Test dataset class mapping mismatch.")

    test_loader = DataLoader(
        test_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    # Load the selected baseline checkpoint.
    model, checkpoint = load_model(
        device=device,
        class_names=class_names,
    )

    criterion = nn.CrossEntropyLoss()

    # Evaluate once on the independent test split.
    results = validate_one_epoch(
        model,
        test_loader,
        criterion,
        device,
    )

    metrics = calculate_metrics(
        labels=results["labels"],
        predictions=results["predictions"],
        class_names=class_names,
    )

    output_dir = config.TEST_REPORT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    save_prediction_report(
        dataset=test_dataset,
        labels=results["labels"],
        predictions=results["predictions"],
        class_names=class_names,
        output_path=output_dir / "test_predictions.csv",
    )

    save_classification_report(
        report=metrics["classification_report"],
        output_path=output_dir / "test_classification_report.csv",
    )

    save_confusion_matrix(
        matrix=metrics["confusion_matrix"],
        class_names=class_names,
        output_path=output_dir / "test_confusion_matrix.csv",
    )

    print("\n" + "=" * 65)
    print("CUSTOM CNN TEST RESULTS")
    print("=" * 65)
    print(f"Checkpoint epoch: {checkpoint['epoch']}")
    print(f"Test samples: {len(results['labels'])}")
    print(f"Test loss: {results['loss']:.4f}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro-F1: {metrics['macro_f1']:.4f}")
    print(f"Weighted-F1: {metrics['weighted_f1']:.4f}")

    print("\nPer-Class Classification Report")

    report_df = pd.DataFrame(metrics["classification_report"]).transpose()

    print(report_df.to_string(float_format=lambda value: f"{value:.4f}"))

    print(f"\nAll test reports saved to: {output_dir}")


if __name__ == "__main__":
    main()