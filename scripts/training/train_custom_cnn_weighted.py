import random

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader

from pcb_defect.models.custom_cnn import create_custom_cnn
from pcb_defect.training.dataset import create_datasets
from pcb_defect.training.engine import (
    train_one_epoch,
    validate_one_epoch,
)
from pcb_defect.training.metrics import calculate_metrics
from pcb_defect.utils.reporting import write_csv
from pcb_defect.training import custom_cnn_weighted_config as config


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def calculate_class_weights(dataset, class_names, device):
    """
    Calculate inverse-frequency class weights using training labels only.
    """

    if dataset.classes != class_names:
        raise ValueError(
            f"Dataset class mapping mismatch.\n"
            f"Expected: {class_names}\n"
            f"Found: {dataset.classes}"
        )

    targets = torch.tensor(dataset.targets, dtype=torch.long)

    class_counts = torch.bincount(
        targets,
        minlength=len(class_names),
    ).float()

    if torch.any(class_counts == 0):
        raise ValueError("At least one class has no training samples.")

    total_samples = class_counts.sum()
    num_classes = len(class_names)

    class_weights = total_samples / (num_classes * class_counts)

    print("\nTraining class counts and weights:")

    for name, count, weight in zip(
        class_names,
        class_counts.tolist(),
        class_weights.tolist(),
    ):
        print(
            f"{name}: {int(count)} samples | "
            f"weight: {weight:.4f}"
        )

    return class_weights.to(device)


def train_model():
    set_seed(config.RANDOM_SEED)
    torch.set_num_threads(config.NUM_THREADS)

    device = torch.device(config.DEVICE)

    # Create output directories.
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    config.TRAINING_REPORT_DIR.mkdir(parents=True, exist_ok=True)

    checkpoint_path = config.MODEL_DIR / f"best_custom_cnn_weighted_{config.PADDING}.pth"

    history_path = config.TRAINING_REPORT_DIR / f"history_custom_cnn_weighted_{config.PADDING}.csv"

    # Load datasets.
    datasets_by_split = create_datasets(
        roi_root=config.ROI_DATASET_DIR,
        padding=config.PADDING,
        image_size=config.IMAGE_SIZE,
    )

    train_dataset = datasets_by_split["train"]
    validation_dataset = datasets_by_split["validation"]

    class_names = train_dataset.classes

    if class_names != config.CLASS_NAMES:
        raise ValueError(
            f"Dataset class mapping mismatch.\n"
            f"Expected: {config.CLASS_NAMES}\n"
            f"Found: {class_names}"
        )

    # Create training and validation data loaders only.
    data_loaders = {
        "train": DataLoader(
            train_dataset,
            batch_size=config.BATCH_SIZE,
            shuffle=True,
            num_workers=0,
            pin_memory=False,
        ),
        "validation": DataLoader(
            validation_dataset,
            batch_size=config.BATCH_SIZE,
            shuffle=False,
            num_workers=0,
            pin_memory=False,
        ),
    }

    # Calculate weights from the training split only.
    class_weights = calculate_class_weights(
        train_dataset,
        class_names,
        device,
    )

    print("=" * 55)
    print("CLASS-WEIGHTED CUSTOM CNN TRAINING")
    print("=" * 55)
    print(f"Device: {device}")
    print(f"PyTorch threads: {torch.get_num_threads()}")
    print(f"Padding: {config.PADDING}")
    print(f"Image size: {config.IMAGE_SIZE}")
    print(f"Batch size: {config.BATCH_SIZE}")
    print(f"Dropout: {config.DROPOUT}")
    print(f"Classes: {class_names}")
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(validation_dataset)}")

    # Initialize the same Custom CNN architecture as the baseline.
    model = create_custom_cnn(
        num_classes=config.NUM_CLASSES,
        dropout=config.DROPOUT,
    ).to(device)

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(f"Total parameters: {total_parameters:,}")

    # Weighted CrossEntropyLoss is the only experimental change.
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
    )

    best_macro_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0

    history = []

    # Training loop.
    for epoch in range(1, config.EPOCHS + 1):
        print(f"\nEpoch {epoch}/{config.EPOCHS}")

        train_results = train_one_epoch(
            model,
            data_loaders["train"],
            criterion,
            optimizer,
            device,
        )

        validation_results = validate_one_epoch(
            model,
            data_loaders["validation"],
            criterion,
            device,
        )

        validation_metrics = calculate_metrics(
            labels=validation_results["labels"],
            predictions=validation_results["predictions"],
            class_names=class_names,
        )

        validation_macro_f1 = validation_metrics["macro_f1"]

        print(
            f"Train Loss: {train_results['loss']:.4f} | "
            f"Train Accuracy: {train_results['accuracy']:.4f}"
        )

        print(
            f"Validation Loss: {validation_results['loss']:.4f} | "
            f"Validation Accuracy: "
            f"{validation_metrics['accuracy']:.4f} | "
            f"Validation Macro-F1: {validation_macro_f1:.4f} | "
            f"Validation Weighted-F1: "
            f"{validation_metrics['weighted_f1']:.4f}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_results["loss"],
            "train_accuracy": train_results["accuracy"],
            "validation_loss": validation_results["loss"],
            "validation_accuracy": validation_metrics["accuracy"],
            "validation_macro_f1": validation_macro_f1,
            "validation_weighted_f1": validation_metrics["weighted_f1"],
        })

        # Save history after every completed epoch.
        write_csv(history, history_path)

        # Save the best checkpoint based on validation Macro-F1.
        if validation_macro_f1 > best_macro_f1:
            best_macro_f1 = validation_macro_f1
            best_epoch = epoch
            epochs_without_improvement = 0

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_macro_f1": best_macro_f1,
                    "class_names": class_names,
                    "padding": config.PADDING,
                    "image_size": config.IMAGE_SIZE,
                    "architecture": "CustomCNN",
                    "dropout": config.DROPOUT,
                    "loss_function": "WeightedCrossEntropyLoss",
                    "class_weights": class_weights.cpu().tolist(),
                },
                checkpoint_path,
            )

            print("Best checkpoint saved.")

        else:
            epochs_without_improvement += 1

        # Early stopping.
        if (
            epochs_without_improvement
            >= config.EARLY_STOPPING_PATIENCE
        ):
            print(f"\nEarly stopping triggered after epoch {epoch}.")
            break

    print("\n" + "=" * 55)
    print("WEIGHTED CUSTOM CNN TRAINING COMPLETED")
    print("=" * 55)
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation Macro-F1: {best_macro_f1:.4f}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Training history: {history_path}")


if __name__ == "__main__":
    train_model()