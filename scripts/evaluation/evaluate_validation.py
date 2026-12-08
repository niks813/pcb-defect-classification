import pandas as pd
import torch

from torch.utils.data import DataLoader

from pcb_defect.training.config import (
    ROI_DATASET_DIR,
    MODEL_DIR,
    VALIDATION_REPORT_DIR,
    PADDING,
    IMAGE_SIZE,
    BATCH_SIZE,
    DEVICE,
    CLASS_NAMES,
)

from pcb_defect.training.dataset import create_datasets
from pcb_defect.models.mobilenet import create_mobilenet_v2
from pcb_defect.training.metrics import calculate_metrics


def load_best_model():
    """Load the best saved MobileNetV2 checkpoint."""

    checkpoint_path = MODEL_DIR / f"best_{PADDING}.pth"

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
    )

    model = create_mobilenet_v2(
        num_classes=len(CLASS_NAMES),
        pretrained=False,
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    model = model.to(DEVICE)
    model.eval()

    print(f"Loaded checkpoint: {checkpoint_path}")
    print(f"Best training epoch: {checkpoint['epoch']}")
    print(
        f"Best validation Macro-F1: "
        f"{checkpoint['best_macro_f1']:.4f}"
    )

    return model, checkpoint


def evaluate_model(model, data_loader):
    """Generate predictions for the validation dataset."""

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for images, labels in data_loader:

            images = images.to(DEVICE)

            outputs = model(images)

            predictions = outputs.argmax(dim=1)

            all_predictions.extend(predictions.cpu().tolist())

            all_labels.extend(labels.tolist())

    return all_labels, all_predictions


def save_prediction_report(
    validation_dataset,
    labels,
    predictions,
):
    """Save individual validation predictions as a CSV file."""

    prediction_records = []

    for (image_path, _), actual, predicted in zip(
        validation_dataset.samples,
        labels,
        predictions,
    ):

        prediction_records.append({
            "image_path": image_path,
            "actual_class": CLASS_NAMES[actual],
            "predicted_class": CLASS_NAMES[predicted],
            "correct": actual == predicted,
        })

    prediction_df = pd.DataFrame(prediction_records)

    prediction_path = VALIDATION_REPORT_DIR / f"validation_predictions_{PADDING}.csv"

    prediction_path.parent.mkdir(parents=True, exist_ok=True)

    prediction_df.to_csv(prediction_path, index=False)

    print(f"Prediction report saved: {prediction_path}")


def save_evaluation_reports(metrics):
    """Save classification report and confusion matrix as CSV files."""

    VALIDATION_REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Save per-class precision, recall, and F1-score.
    report_data = {
        name: values
        for name, values in metrics["classification_report"].items()
        if isinstance(values, dict)
    }

    report_df = pd.DataFrame.from_dict(report_data, orient="index")

    report_path = VALIDATION_REPORT_DIR / f"classification_report_{PADDING}.csv"

    report_df.to_csv(report_path, index_label="class")

    # Save confusion matrix.
    confusion_df = pd.DataFrame(
        metrics["confusion_matrix"],
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    )

    confusion_path = VALIDATION_REPORT_DIR / f"confusion_matrix_{PADDING}.csv"

    confusion_df.to_csv(confusion_path)

    print(f"\nClassification report saved: {report_path}")
    print(f"Confusion matrix saved: {confusion_path}")


def main():
    """Run validation evaluation using the best checkpoint."""

    datasets_by_split = create_datasets(
        roi_root=ROI_DATASET_DIR,
        padding=PADDING,
        image_size=IMAGE_SIZE,
    )

    validation_dataset = datasets_by_split["validation"]

    if validation_dataset.classes != CLASS_NAMES:
        raise ValueError("Dataset class mapping mismatch.")

    data_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    model, checkpoint = load_best_model()

    labels, predictions = evaluate_model(model, data_loader)

    save_prediction_report(validation_dataset, labels, predictions)

    metrics = calculate_metrics(
        labels=labels,
        predictions=predictions,
        class_names=CLASS_NAMES,
    )

    print("\nVALIDATION RESULTS")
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

    save_evaluation_reports(metrics)


if __name__ == "__main__":
    main()