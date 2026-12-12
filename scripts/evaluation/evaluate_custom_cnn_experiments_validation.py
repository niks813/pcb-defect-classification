import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader

from pcb_defect.models.custom_cnn import create_custom_cnn
from pcb_defect.training.dataset import create_datasets
from pcb_defect.training.engine import validate_one_epoch
from pcb_defect.training.metrics import calculate_metrics
from pcb_defect.utils.reporting import write_csv

from pcb_defect.training import custom_cnn_config
from pcb_defect.training import custom_cnn_dropout_config
from pcb_defect.training import custom_cnn_weighted_config


EXPERIMENTS = [
    {
        "name": "baseline",
        "config": custom_cnn_config,
        "checkpoint": "best_custom_cnn_{padding}.pth",
        "dropout": getattr(custom_cnn_config, "DROPOUT", 0.0),
        "weighted_loss": False,
    },
    {
        "name": "dropout",
        "config": custom_cnn_dropout_config,
        "checkpoint": "best_custom_cnn_dropout_{padding}.pth",
        "dropout": custom_cnn_dropout_config.DROPOUT,
        "weighted_loss": False,
    },
    {
        "name": "weighted",
        "config": custom_cnn_weighted_config,
        "checkpoint": "best_custom_cnn_weighted_{padding}.pth",
        "dropout": getattr(custom_cnn_weighted_config, "DROPOUT", 0.0),
        "weighted_loss": True,
    },
]


def load_model(experiment, device, class_names):
    """Load the selected checkpoint for one Custom CNN experiment."""

    config = experiment["config"]
    name = experiment["name"]

    checkpoint_path = config.MODEL_DIR / experiment["checkpoint"].format(padding=config.PADDING)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"{name} checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
    )

    if checkpoint.get("class_names") != class_names:
        raise ValueError(f"Class mapping mismatch in {name} checkpoint.")

    model = create_custom_cnn(
        num_classes=config.NUM_CLASSES,
        dropout=experiment["dropout"],
    ).to(device)

    state_dict = checkpoint["model_state_dict"].copy()

    # Support the original CustomCNN checkpoint layout.
    if (
        "classifier.3.weight" in state_dict
        and "classifier.4.weight" not in state_dict
    ):
        state_dict["classifier.4.weight"] = state_dict.pop(
            "classifier.3.weight"
        )
        state_dict["classifier.4.bias"] = state_dict.pop(
            "classifier.3.bias"
        )

    model.load_state_dict(state_dict, strict=True)
    model.eval()

    print(f"\nLoaded checkpoint: {checkpoint_path}")
    print(f"Checkpoint epoch: {checkpoint['epoch']}")

    best_score = checkpoint.get("best_macro_f1")

    if best_score is not None:
        print(f"Best validation Macro-F1: {best_score:.4f}")

    return model, checkpoint


def create_criterion(experiment, checkpoint, device):
    """Create the loss function used by the corresponding experiment."""

    if experiment["weighted_loss"]:
        if "class_weights" not in checkpoint:
            raise KeyError("Class weights missing from weighted experiment checkpoint.")

        class_weights = torch.as_tensor(
            checkpoint["class_weights"],
            dtype=torch.float32,
            device=device,
        )

        return nn.CrossEntropyLoss(weight=class_weights)

    return nn.CrossEntropyLoss()


def save_prediction_report(
    validation_dataset,
    labels,
    predictions,
    class_names,
    output_path,
):
    """Save image-level validation predictions."""

    if not (
        len(validation_dataset.samples)
        == len(labels)
        == len(predictions)
    ):
        raise ValueError(
            "Image paths, labels, and predictions must have equal lengths."
        )

    rows = []

    for (image_path, _), actual, predicted in zip(
        validation_dataset.samples,
        labels,
        predictions,
    ):
        rows.append({
            "image_path": str(image_path),
            "actual_class": class_names[actual],
            "predicted_class": class_names[predicted],
            "correct": actual == predicted,
        })

    write_csv(rows, output_path)

    print(f"Prediction report saved: {output_path}")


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


def evaluate_experiment(
    experiment,
    validation_loader,
    validation_dataset,
    class_names,
    device,
):
    """Evaluate one Custom CNN experiment and save its reports."""

    config = experiment["config"]
    name = experiment["name"]

    model, checkpoint = load_model(
        experiment=experiment,
        device=device,
        class_names=class_names,
    )

    criterion = create_criterion(
        experiment=experiment,
        checkpoint=checkpoint,
        device=device,
    )

    results = validate_one_epoch(
        model,
        validation_loader,
        criterion,
        device,
    )

    metrics = calculate_metrics(
        labels=results["labels"],
        predictions=results["predictions"],
        class_names=class_names,
    )

    output_dir = config.VALIDATION_REPORT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    save_prediction_report(
        validation_dataset=validation_dataset,
        labels=results["labels"],
        predictions=results["predictions"],
        class_names=class_names,
        output_path=output_dir / "validation_predictions.csv",
    )

    save_classification_report(
        report=metrics["classification_report"],
        output_path=output_dir / "classification_report.csv",
    )

    save_confusion_matrix(
        matrix=metrics["confusion_matrix"],
        class_names=class_names,
        output_path=output_dir / "confusion_matrix.csv",
    )

    print("\n" + "=" * 65)
    print(f"{name.upper()} CUSTOM CNN VALIDATION")
    print("=" * 65)
    print(f"Checkpoint epoch: {checkpoint['epoch']}")
    print(f"Validation samples: {len(results['labels'])}")
    print(f"Validation Loss: {results['loss']:.4f}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro-F1: {metrics['macro_f1']:.4f}")
    print(f"Weighted-F1: {metrics['weighted_f1']:.4f}")

    print("\nPer-Class Classification Report")

    report_df = pd.DataFrame(metrics["classification_report"]).transpose()

    print(report_df.to_string(float_format=lambda value: f"{value:.4f}"))

    return {
        "experiment": name,
        "checkpoint_epoch": checkpoint["epoch"],
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "weighted_f1": metrics["weighted_f1"],
    }


def main():
    """Evaluate all Custom CNN experiments on the same validation dataset."""

    reference_config = custom_cnn_config

    device = torch.device(reference_config.DEVICE)

    num_threads = getattr(reference_config, "NUM_THREADS", 4)
    torch.set_num_threads(num_threads)

    print("=" * 65)
    print("CUSTOM CNN EXPERIMENT VALIDATION COMPARISON")
    print("=" * 65)
    print(f"Device: {device}")
    print(f"PyTorch threads: {torch.get_num_threads()}")

    # Verify experiment configurations are consistent.
    for experiment in EXPERIMENTS:
        config = experiment["config"]

        if config.PADDING != reference_config.PADDING:
            raise ValueError("Experiment padding configurations differ.")

        if config.IMAGE_SIZE != reference_config.IMAGE_SIZE:
            raise ValueError("Experiment image sizes differ.")

        if config.BATCH_SIZE != reference_config.BATCH_SIZE:
            raise ValueError("Experiment batch sizes differ.")

        if config.CLASS_NAMES != reference_config.CLASS_NAMES:
            raise ValueError("Experiment class mappings differ.")

        if config.NUM_CLASSES != reference_config.NUM_CLASSES:
            raise ValueError("Experiment class counts differ.")

    # Load validation data once and reuse it for every experiment.
    datasets_by_split = create_datasets(
        roi_root=reference_config.ROI_DATASET_DIR,
        padding=reference_config.PADDING,
        image_size=reference_config.IMAGE_SIZE,
    )

    validation_dataset = datasets_by_split["validation"]
    class_names = validation_dataset.classes

    if class_names != reference_config.CLASS_NAMES:
        raise ValueError("Validation dataset class mapping mismatch.")

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=reference_config.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    summaries = []

    for experiment in EXPERIMENTS:
        result = evaluate_experiment(
            experiment=experiment,
            validation_loader=validation_loader,
            validation_dataset=validation_dataset,
            class_names=class_names,
            device=device,
        )

        summaries.append(result)

    # Save combined experiment comparison.
    comparison_path = (reference_config.EVALUATION_DIR / "validation_experiment_comparison.csv")

    comparison_path.parent.mkdir(parents=True, exist_ok=True)
    write_csv(summaries, comparison_path)

    print("\n" + "=" * 65)
    print("FINAL VALIDATION EXPERIMENT COMPARISON")
    print("=" * 65)

    summary_df = pd.DataFrame(summaries)

    print(summary_df.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    print(f"\nComparison saved to: {comparison_path}")


if __name__ == "__main__":
    main()