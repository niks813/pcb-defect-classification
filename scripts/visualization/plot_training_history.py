from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

HISTORY_PATH = PROJECT_ROOT / "reports" / "experiments" / "mobilenet_v2" / "training" / "history_padding_10.csv"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "figures" / "training"

OUTPUT_PATH = OUTPUT_DIR / "training_history_padding_10.png"


def main():
    if not HISTORY_PATH.exists():
        raise FileNotFoundError(f"Training history not found: {HISTORY_PATH}")

    history = pd.read_csv(HISTORY_PATH)

    required_columns = {
        "epoch",
        "train_loss",
        "validation_loss",
        "validation_accuracy",
        "validation_macro_f1",
    }

    missing_columns = required_columns - set(history.columns)

    if missing_columns:
        raise ValueError(f"Missing history columns: {sorted(missing_columns)}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Loss curves
    axes[0].plot(
        history["epoch"],
        history["train_loss"],
        marker="o",
        label="Training Loss",
    )
    axes[0].plot(
        history["epoch"],
        history["validation_loss"],
        marker="o",
        label="Validation Loss",
    )
    axes[0].set_title("Training and Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Validation metrics
    axes[1].plot(
        history["epoch"],
        history["validation_accuracy"] * 100,
        marker="o",
        label="Validation Accuracy",
    )
    axes[1].plot(
        history["epoch"],
        history["validation_macro_f1"] * 100,
        marker="o",
        label="Validation Macro-F1",
    )
    axes[1].set_title("Validation Performance")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score (%)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.suptitle("MobileNetV2 Training History — Padding 10%", fontsize=14)
    fig.tight_layout()

    fig.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Training history figure saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()