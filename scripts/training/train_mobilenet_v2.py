import random

import pandas as pd
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader

from pcb_defect.training.mobilenet_v2_config import (
    ROI_DATASET_DIR,
    CLASS_NAMES,
    PADDING,
    IMAGE_SIZE,
    BATCH_SIZE,
    RANDOM_SEED,
    DEVICE,
    MODEL_DIR,
    TRAINING_REPORT_DIR,
    EPOCHS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    EARLY_STOPPING_PATIENCE,
)

from pcb_defect.training.dataset import create_datasets
from pcb_defect.models.mobilenet import create_mobilenet_v2
from pcb_defect.training.engine import (
    train_one_epoch,
    validate_one_epoch,
)
from pcb_defect.training.metrics import calculate_metrics


def set_seed(seed):
    """Set random seeds for reproducible experiments."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def create_data_loaders():
    """Create DataLoaders for all three dataset splits."""

    datasets_by_split = create_datasets(
        roi_root=ROI_DATASET_DIR,
        padding=PADDING,
        image_size=IMAGE_SIZE,
    )

    generator = torch.Generator()
    generator.manual_seed(RANDOM_SEED)

    data_loaders = {
        "train": DataLoader(
            datasets_by_split["train"],
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=0,
            generator=generator,
        ),

        "validation": DataLoader(
            datasets_by_split["validation"],
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
        ),

        "test": DataLoader(
            datasets_by_split["test"],
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
        ),
    }

    return data_loaders, datasets_by_split["train"].classes


def initialize_model():
    """Initialize MobileNetV2 and its optimizer."""

    model = create_mobilenet_v2(
        num_classes=8,
        pretrained=True,
    )

    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        filter(
            lambda parameter: parameter.requires_grad,
            model.parameters(),
        ),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    return model, criterion, optimizer


def train_model():
    """Run MobileNetV2 training and validation."""

    set_seed(RANDOM_SEED)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    TRAINING_REPORT_DIR.mkdir(parents=True, exist_ok=True)

    data_loaders, class_names = create_data_loaders()

    if class_names != CLASS_NAMES:
        raise ValueError(
            f"Dataset class mapping mismatch. "
            f"Expected: {CLASS_NAMES}, Got: {class_names}"
        )

    print("Dataset class mapping verified.")

    model, criterion, optimizer = initialize_model()

    best_macro_f1 = -1.0
    epochs_without_improvement = 0

    history = []

    print(f"Device: {DEVICE}")
    print(f"Padding: {PADDING}")
    print(f"Classes: {class_names}")

    for epoch in range(EPOCHS):

        print(f"\nEpoch {epoch + 1}/{EPOCHS}")

        train_results = train_one_epoch(
            model,
            data_loaders["train"],
            criterion,
            optimizer,
            DEVICE,
        )

        validation_results = validate_one_epoch(
            model,
            data_loaders["validation"],
            criterion,
            DEVICE,
        )

        metrics = calculate_metrics(
            labels=validation_results["labels"],
            predictions=validation_results["predictions"],
            class_names=class_names,
        )

        validation_macro_f1 = metrics["macro_f1"]

        print(
            f"Train Loss: {train_results['loss']:.4f} | "
            f"Train Accuracy: {train_results['accuracy']:.4f}"
        )

        print(
            f"Validation Loss: {validation_results['loss']:.4f} | "
            f"Validation Accuracy: {validation_results['accuracy']:.4f} | "
            f"Validation Macro-F1: {validation_macro_f1:.4f}"
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_results["loss"],
            "train_accuracy": train_results["accuracy"],
            "validation_loss": validation_results["loss"],
            "validation_accuracy": validation_results["accuracy"],
            "validation_macro_f1": validation_macro_f1,
            "validation_weighted_f1": metrics["weighted_f1"],
        })

        if validation_macro_f1 > best_macro_f1:

            best_macro_f1 = validation_macro_f1
            epochs_without_improvement = 0

            checkpoint_path = MODEL_DIR / f"best_{PADDING}.pth"

            torch.save({
                "epoch": epoch + 1,

                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),

                "best_macro_f1": best_macro_f1,
                "class_names": class_names,

                "experiment_config": {
                    "architecture": "MobileNetV2",
                    "pretrained": True,
                    "padding": PADDING,
                    "image_size": IMAGE_SIZE,
                    "batch_size": BATCH_SIZE,
                    "learning_rate": LEARNING_RATE,
                    "weight_decay": WEIGHT_DECAY,
                    "optimizer": "Adam",
                    "loss": "CrossEntropyLoss",
                    "random_seed": RANDOM_SEED,
                },
            }, checkpoint_path)

            print(f"Best model saved: {checkpoint_path}")

        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            print("\nEarly stopping triggered.")
            break

    history_path = TRAINING_REPORT_DIR / f"history_{PADDING}.csv"

    pd.DataFrame(history).to_csv( history_path, index=False)

    print(f"\nTraining history saved: {history_path}")
    print(f"Best validation Macro-F1: {best_macro_f1:.4f}")

    return model

if __name__ == "__main__":
    train_model()