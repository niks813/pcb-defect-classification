import torch
from pathlib import Path

from torch.utils.data import DataLoader

from pcb_defect.training.mobilenet_v2_config import (
    ROI_DATASET_DIR,
    MODEL_DIR,
    TEST_REPORT_DIR,
    PADDING,
    NUM_THREADS,
    IMAGE_SIZE,
    BATCH_SIZE,
    DEVICE,
    CLASS_NAMES,
)

from pcb_defect.training.dataset import create_datasets
from pcb_defect.models.mobilenet import create_mobilenet_v2
from pcb_defect.training.metrics import calculate_metrics
from pcb_defect.utils.reporting import write_csv


def load_best_model():
    """Load the selected MobileNetV2 checkpoint."""

    checkpoint_path = MODEL_DIR / f"best_{PADDING}.pth"

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
    )

    if checkpoint.get("class_names") != CLASS_NAMES:
        raise ValueError("Checkpoint class mapping mismatch.")

    model = create_mobilenet_v2(
        num_classes=len(CLASS_NAMES),
        pretrained=False,
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    model = model.to(DEVICE)
    model.eval()

    print(f"Loaded checkpoint: {checkpoint_path}")
    print(f"Selected checkpoint epoch: {checkpoint['epoch']}")
    print(
        f"Best validation Macro-F1: "
        f"{checkpoint['best_macro_f1']:.4f}"
    )

    return model


def evaluate_model(model, data_loader):
    """Generate predictions for the test dataset."""

    all_predictions = []
    all_labels = []

    model.eval()

    with torch.inference_mode():
        for images, labels in data_loader:
            images = images.to(DEVICE)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            all_predictions.extend(predictions.cpu().tolist())
            all_labels.extend(labels.tolist())

    return all_labels, all_predictions


def save_prediction_report(
    test_dataset,
    labels,
    predictions,
):
    """Save individual test predictions as a CSV file."""

    if not (
        len(test_dataset.samples) == len(labels) == len(predictions)
    ):
        raise ValueError("Image paths, labels, and predictions must have equal lengths.")

    prediction_records = []

    for (image_path, _), actual, predicted in zip(
        test_dataset.samples,
        labels,
        predictions,
    ):
        prediction_records.append({
            "image_path": Path(image_path).name,
            "actual_class": CLASS_NAMES[actual],
            "predicted_class": CLASS_NAMES[predicted],
            "correct": actual == predicted,
        })

    prediction_path = TEST_REPORT_DIR / f"test_predictions_{PADDING}.csv"

    write_csv(prediction_records, prediction_path)

    print(f"Prediction report saved: {prediction_path}")


def save_classification_report(metrics):
    """Save per-class and aggregate classification metrics."""

    report_records = [
        {"class": name, **values}
        for name, values in metrics["classification_report"].items()
        if isinstance(values, dict)
    ]

    report_path = TEST_REPORT_DIR / f"test_classification_report_{PADDING}.csv"

    write_csv(report_records, report_path)

    print(f"Classification report saved: {report_path}")


def save_confusion_matrix(metrics):
    """Save confusion matrix with actual and predicted class labels."""

    matrix_records = []

    for class_name, values in zip(
        CLASS_NAMES,
        metrics["confusion_matrix"],
    ):
        row = {"actual_class": class_name}

        row.update({
            predicted_class: int(value)
            for predicted_class, value in zip(CLASS_NAMES, values)
        })

        matrix_records.append(row)

    confusion_path = TEST_REPORT_DIR / f"test_confusion_matrix_{PADDING}.csv"

    write_csv(matrix_records, confusion_path)

    print(f"Confusion matrix saved: {confusion_path}")


def save_evaluation_reports(metrics):
    """Save test classification report and confusion matrix."""

    save_classification_report(metrics)
    save_confusion_matrix(metrics)


def main():
    """Run independent test evaluation using the selected checkpoint."""

    torch.set_num_threads(NUM_THREADS)

    datasets_by_split = create_datasets(
        roi_root=ROI_DATASET_DIR,
        padding=PADDING,
        image_size=IMAGE_SIZE,
    )

    test_dataset = datasets_by_split["test"]

    if test_dataset.classes != CLASS_NAMES:
        raise ValueError("Dataset class mapping mismatch.")

    if len(test_dataset) == 0:
        raise ValueError("Test dataset is empty.")

    data_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    print("\nTEST SET EVALUATION")
    print(f"Padding: {PADDING}")
    print(f"Test samples: {len(test_dataset)}")
    print(f"Classes: {CLASS_NAMES}")

    model = load_best_model()

    TEST_REPORT_DIR.mkdir(parents=True, exist_ok=True)

    labels, predictions = evaluate_model(
        model,
        data_loader,
    )

    if len(labels) != len(test_dataset):
        raise RuntimeError("Number of predictions does not match test dataset size.")

    metrics = calculate_metrics(
        labels=labels,
        predictions=predictions,
        class_names=CLASS_NAMES,
    )

    print("\nFINAL TEST RESULTS")
    print(f"Padding: {PADDING}")
    print(f"Images evaluated: {len(labels)}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro-F1: {metrics['macro_f1']:.4f}")
    print(f"Weighted-F1: {metrics['weighted_f1']:.4f}")

    print("\nPER-CLASS RESULTS")

    for class_name in CLASS_NAMES:
        result = metrics["classification_report"][class_name]

        print(
            f"{class_name:20s} "
            f"Precision: {result['precision']:.4f} | "
            f"Recall: {result['recall']:.4f} | "
            f"F1: {result['f1-score']:.4f} | "
            f"Support: {int(result['support'])}"
        )

    save_prediction_report(
        test_dataset,
        labels,
        predictions,
    )

    save_evaluation_reports(metrics)


if __name__ == "__main__":
    main()