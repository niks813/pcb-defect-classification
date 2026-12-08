from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT_ROOT / "reports" / "evaluation" / "mobilenet_v2" / "validation"

REPORT_PATHS = {
    "Padding 10%": REPORT_DIR / "classification_report_padding_10.csv",
    "Padding 25%": REPORT_DIR / "classification_report_padding_25.csv",
}

OUTPUT_DIR = PROJECT_ROOT / "reports" / "figures" / "experiments"
OUTPUT_PATH = OUTPUT_DIR / "padding_comparison.png"


def load_metrics(report_path):
    if not report_path.exists():
        raise FileNotFoundError(f"Classification report not found: {report_path}")

    report = pd.read_csv(report_path).set_index("class")

    required_rows = {"macro avg", "weighted avg"}
    missing_rows = required_rows - set(report.index)

    if missing_rows:
        raise ValueError(f"Missing report rows: {sorted(missing_rows)}")

    return {
        "Accuracy": report.loc["weighted avg", "recall"],
        "Macro-F1": report.loc["macro avg", "f1-score"],
        "Weighted-F1": report.loc["weighted avg", "f1-score"],
    }


def main():
    metrics = {
        padding: load_metrics(path)
        for padding, path in REPORT_PATHS.items()
    }

    metric_names = ["Accuracy", "Macro-F1", "Weighted-F1"]
    padding_names = list(metrics.keys())

    values = {
        padding: [metrics[padding][metric] * 100 for metric in metric_names]
        for padding in padding_names
    }

    x = np.arange(len(metric_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))

    for index, padding in enumerate(padding_names):
        offset = (index - 0.5) * width

        bars = ax.bar(
            x + offset,
            values[padding],
            width,
            label=padding,
        )

        ax.bar_label(
            bars,
            fmt="%.2f%%",
            padding=3,
            fontsize=9,
        )

    ax.set_title("Validation Performance: ROI Padding Comparison")
    ax.set_xlabel("Evaluation Metric")
    ax.set_ylabel("Score (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names)
    ax.set_ylim(0, 100)
    ax.legend(title="ROI Configuration")
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Padding comparison figure saved: {OUTPUT_PATH}")

    for padding, scores in metrics.items():
        print(f"\n{padding}")
        for metric, score in scores.items():
            print(f"{metric}: {score:.2%}")


if __name__ == "__main__":
    main()