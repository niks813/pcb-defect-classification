from pathlib import Path

import pandas as pd

from pcb_defect.utils.reporting import write_csv


PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = PROJECT_ROOT / "reports" / "evaluation" / "model_comparison"
OUTPUT_FILE = OUTPUT_DIR / "validation_model_comparison.csv"


EXPERIMENTS = [
    {
        "experiment": "MobileNetV2 - Padding 10",
        "architecture": "MobileNetV2",
        "variant": "Baseline",
        "padding": "padding_10",
        "learning_rate": 0.001,
        "history": (
            "reports/experiments/mobilenet_v2/training/"
            "history_padding_10.csv"
        ),
        "notes": "",
    },
    {
        "experiment": "MobileNetV2 - Padding 25",
        "architecture": "MobileNetV2",
        "variant": "Baseline",
        "padding": "padding_25",
        "learning_rate": 0.001,
        "history": None,
        "recorded_result": {
            "epochs_trained": 15,
            "best_epoch": 13,
            "validation_accuracy": 0.8041,
            "validation_macro_f1": 0.7366,
            "validation_weighted_f1": 0.8007,
        },
        "notes": "Recorded validation result; history CSV was not saved",
    },
    {
        "experiment": "MobileNetV2 - LR 0.0005",
        "architecture": "MobileNetV2",
        "variant": "Reduced learning rate",
        "padding": "padding_25",
        "learning_rate": 0.0005,
        "history": (
            "reports/experiments/mobilenet_v2_lr_0005/training/"
            "history_padding_25.csv"
        ),
        "notes": "Limited to 10 epochs due to CPU training time",
    },
    {
        "experiment": "CustomCNN - Baseline",
        "architecture": "CustomCNN",
        "variant": "Baseline",
        "padding": "padding_25",
        "learning_rate": 0.001,
        "history": (
            "reports/experiments/custom_cnn/training/"
            "history_padding_25.csv"
        ),
        "notes": "",
    },
    {
        "experiment": "CustomCNN - Dropout 0.3",
        "architecture": "CustomCNN",
        "variant": "Dropout 0.3",
        "padding": "padding_25",
        "learning_rate": 0.001,
        "history": (
            "reports/experiments/custom_cnn_dropout/training/"
            "history_padding_25.csv"
        ),
        "notes": "",
    },
    {
        "experiment": "CustomCNN - Weighted Loss",
        "architecture": "CustomCNN",
        "variant": "Class-weighted loss",
        "padding": "padding_25",
        "learning_rate": 0.001,
        "history": (
            "reports/experiments/custom_cnn_weighted/training/"
            "history_padding_25.csv"
        ),
        "notes": "",
    },
]


REQUIRED_COLUMNS = {
    "epoch",
    "validation_accuracy",
    "validation_macro_f1",
    "validation_weighted_f1",
}


def load_best_validation_result(experiment):

    if experiment.get("recorded_result") is not None:
        result = experiment["recorded_result"]

    else:
        history_path = PROJECT_ROOT / experiment["history"]

        if not history_path.exists():
            raise FileNotFoundError(f"Training history not found: {history_path}")

        history = pd.read_csv(history_path)

        missing_columns = REQUIRED_COLUMNS - set(history.columns)

        if missing_columns:
            raise ValueError(
                f"{history_path} is missing columns: "
                f"{sorted(missing_columns)}"
            )

        if history.empty:
            raise ValueError(f"Training history is empty: {history_path}")

        if history["validation_macro_f1"].isna().all():
            raise ValueError(f"No valid validation Macro-F1 values in {history_path}")

        best_row = history.loc[history["validation_macro_f1"].idxmax()]

        result = {
            "epochs_trained": len(history),
            "best_epoch": int(best_row["epoch"]),
            "validation_accuracy": best_row["validation_accuracy"],
            "validation_macro_f1": best_row["validation_macro_f1"],
            "validation_weighted_f1": best_row["validation_weighted_f1"],
        }

    return {
        "experiment": experiment["experiment"],
        "architecture": experiment["architecture"],
        "variant": experiment["variant"],
        "padding": experiment["padding"],
        "learning_rate": experiment["learning_rate"],
        **result,
        "notes": experiment["notes"],
    }


def main():
    results = [
        load_best_validation_result(experiment)
        for experiment in EXPERIMENTS
    ]

    comparison = pd.DataFrame(results)

    # Sort by validation Macro-F1, highest first.
    comparison = comparison.sort_values(
        by="validation_macro_f1",
        ascending=False,
    ).reset_index(drop=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    write_csv(comparison, OUTPUT_FILE)

    print("\n" + "=" * 75)
    print("CONSOLIDATED VALIDATION MODEL COMPARISON")
    print("=" * 75)

    display_columns = [
        "experiment",
        "best_epoch",
        "validation_accuracy",
        "validation_macro_f1",
        "validation_weighted_f1",
    ]

    print(
        comparison[display_columns].to_string(
            index=False,
            formatters={
                "validation_accuracy": "{:.2%}".format,
                "validation_macro_f1": "{:.2%}".format,
                "validation_weighted_f1": "{:.2%}".format,
            },
        )
    )

    print("\nReport saved to:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()