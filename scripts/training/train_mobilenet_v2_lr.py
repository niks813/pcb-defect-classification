import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader

from pcb_defect.training import mobilenet_v2_lr_config as config

from pcb_defect.training.dataset import create_datasets
from pcb_defect.models.mobilenet import create_mobilenet_v2
from pcb_defect.training.engine import (
    train_one_epoch,
    validate_one_epoch,
)
from pcb_defect.training.metrics import calculate_metrics
from pcb_defect.utils.reporting import write_csv


def set_seed(seed):
    """Set random seeds for reproducible experiments."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def create_data_loaders():
    """Create training and validation DataLoaders."""

    datasets_by_split = create_datasets(
        roi_root=config.ROI_DATASET_DIR,
        padding=config.PADDING,
        image_size=config.IMAGE_SIZE,
    )

    train_generator = torch.Generator()
    train_generator.manual_seed(config.RANDOM_SEED)

    data_loaders = {
        "train": DataLoader(
            datasets_by_split["train"],
            batch_size=config.BATCH_SIZE,
            shuffle=True,
            num_workers=0,
            generator=train_generator,
        ),
        "validation": DataLoader(
            datasets_by_split["validation"],
            batch_size=config.BATCH_SIZE,
            shuffle=False,
            num_workers=0,
        ),
    }

    return data_loaders, datasets_by_split["train"].classes


def initialize_model():
    """Initialize pretrained MobileNetV2 and optimizer."""

    model = create_mobilenet_v2(
        num_classes=config.NUM_CLASSES,
        pretrained=True,
    ).to(config.DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        filter(
            lambda parameter: parameter.requires_grad,
            model.parameters(),
        ),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
    )

    return model, criterion, optimizer


def train_model():
    """Train MobileNetV2 using the reduced learning rate."""

    set_seed(config.RANDOM_SEED)
    torch.set_num_threads(config.NUM_THREADS)

    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    config.TRAINING_REPORT_DIR.mkdir(parents=True, exist_ok=True)

    data_loaders, class_names = create_data_loaders()

    if class_names != config.CLASS_NAMES:
        raise ValueError(
            f"Dataset class mapping mismatch. "
            f"Expected: {config.CLASS_NAMES}, Got: {class_names}"
        )

    print("Dataset class mapping verified.")
    print("=" * 65)
    print("MOBILENETV2 LEARNING-RATE EXPERIMENT")
    print("=" * 65)
    print(f"Device: {config.DEVICE}")
    print(f"PyTorch threads: {torch.get_num_threads()}")
    print(f"Padding: {config.PADDING}")
    print(f"Learning rate: {config.LEARNING_RATE}")
    print(f"Batch size: {config.BATCH_SIZE}")
    print(f"Weight decay: {config.WEIGHT_DECAY}")
    print(f"Classes: {class_names}")

    model, criterion, optimizer = initialize_model()

    best_macro_f1 = -1.0
    epochs_without_improvement = 0
    history = []

    checkpoint_path = config.MODEL_DIR / f"best_padding_25_lr_0005.pth"

    for epoch in range(config.EPOCHS):

        print(f"\nEpoch {epoch + 1}/{config.EPOCHS}")

        train_results = train_one_epoch(
            model,
            data_loaders["train"],
            criterion,
            optimizer,
            config.DEVICE,
        )

        validation_results = validate_one_epoch(
            model,
            data_loaders["validation"],
            criterion,
            config.DEVICE,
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
            f"Validation Accuracy: {metrics['accuracy']:.4f} | "
            f"Validation Macro-F1: {validation_macro_f1:.4f}"
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_results["loss"],
            "train_accuracy": train_results["accuracy"],
            "validation_loss": validation_results["loss"],
            "validation_accuracy": metrics["accuracy"],
            "validation_macro_f1": metrics["macro_f1"],
            "validation_weighted_f1": metrics["weighted_f1"],
        })

        if validation_macro_f1 > best_macro_f1:

            best_macro_f1 = validation_macro_f1
            epochs_without_improvement = 0

            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_macro_f1": best_macro_f1,
                "class_names": class_names,
                "experiment_config": {
                    "architecture": "MobileNetV2",
                    "pretrained": True,
                    "padding": config.PADDING,
                    "image_size": config.IMAGE_SIZE,
                    "batch_size": config.BATCH_SIZE,
                    "learning_rate": config.LEARNING_RATE,
                    "weight_decay": config.WEIGHT_DECAY,
                    "optimizer": "Adam",
                    "loss": "CrossEntropyLoss",
                    "random_seed": config.RANDOM_SEED,
                },
            }, checkpoint_path)

            print(f"Best model saved: {checkpoint_path}")

        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= config.EARLY_STOPPING_PATIENCE:
            print("\nEarly stopping triggered.")
            break

    history_path = config.TRAINING_REPORT_DIR / f"history_padding_25_lr_0005.csv"

    write_csv(history, history_path)

    print(f"\nTraining history saved: {history_path}")
    print(f"Best validation Macro-F1: {best_macro_f1:.4f}")

    return best_macro_f1


if __name__ == "__main__":
    train_model()