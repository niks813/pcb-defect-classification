from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_PATH = PROJECT_ROOT / "reports" / "evaluation" / "mobilenet_v2" / "test" / "test_classification_report_padding_25.csv"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "figures" / "evaluation"

OUTPUT_PATH = OUTPUT_DIR / "per_class_f1_padding_25.png"


def main():
    if not REPORT_PATH.exists():
        raise FileNotFoundError(f"Classification report not found: {REPORT_PATH}")

    report = pd.read_csv(REPORT_PATH)

    required_columns = {"class", "f1-score", "support"}
    missing_columns = required_columns - set(report.columns)

    if missing_columns:
        raise ValueError(f"Missing report columns: {sorted(missing_columns)}")

    # Keep individual defect classes, excluding aggregate rows.
    class_report = report[
        ~report["class"].isin(["accuracy", "macro avg", "weighted avg"])
    ].copy()

    if len(class_report) != 8:
        raise ValueError(f"Expected 8 defect classes, found {len(class_report)}.")

    class_report["f1_percent"] = class_report["f1-score"] * 100

    # Display the strongest-performing class at the top.
    class_report = class_report.sort_values("f1_percent", ascending=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.barh(
        class_report["class"],
        class_report["f1_percent"],
    )

    ax.bar_label(bars, fmt="%.1f%%", padding=4)

    ax.set_title(
        "Per-Class Test F1-Score — MobileNetV2 (Padding 25%)",
        fontsize=13,
        pad=15,
    )
    ax.set_xlabel("F1-Score (%)")
    ax.set_ylabel("Defect Class")
    ax.set_xlim(0, 110)
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Per-class performance figure saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()