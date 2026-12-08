from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFUSION_PATH = PROJECT_ROOT / "reports" / "evaluation" / "mobilenet_v2" / "test" / "test_confusion_matrix_padding_25.csv"

OUTPUT_DIR = PROJECT_ROOT / "reports" / "figures" / "evaluation"

OUTPUT_PATH = OUTPUT_DIR / "confusion_matrix_padding_25.png"


def main():
    if not CONFUSION_PATH.exists():
        raise FileNotFoundError(f"Confusion matrix not found: {CONFUSION_PATH}")

    matrix = pd.read_csv(CONFUSION_PATH, index_col=0)

    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Confusion matrix must be square.")

    if list(matrix.index) != list(matrix.columns):
        raise ValueError("Actual and predicted class labels do not match.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 8))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        linewidths=0.5,
        linecolor="white",
        cbar=True,
    )

    plt.title(
        "MobileNetV2 Test Confusion Matrix — Padding 25%",
        fontsize=13,
        pad=15,
    )
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)

    plt.tight_layout()
    plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Confusion matrix figure saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()