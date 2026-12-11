from pathlib import Path

import pandas as pd

from pcb_defect.training.mobilenet_v2_config import (
    PADDING,
    VALIDATION_REPORT_DIR,
    ERROR_ANALYSIS_DIR,
)
from pcb_defect.utils.reporting import write_csv

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PREDICTIONS_PATH = VALIDATION_REPORT_DIR / f"validation_predictions_{PADDING}.csv"

MANIFEST_PATH = PROJECT_ROOT / "data" / "processed" / "roi_dataset" / PADDING / "metadata" / "roi_manifest.csv"

OUTPUT_DIR = ERROR_ANALYSIS_DIR / "bbox_size"


def load_data():
    predictions = pd.read_csv(PREDICTIONS_PATH)
    manifest = pd.read_csv(MANIFEST_PATH)

    # Convert absolute prediction paths into project-relative paths.
    predictions["crop_path"] = predictions["image_path"].apply(
        lambda path: Path(path)
        .resolve()
        .relative_to(PROJECT_ROOT.resolve())
        .as_posix()
    )

    manifest["crop_path"] = manifest["crop_path"].apply(
        lambda path: Path(path).as_posix()
    )

    if manifest["crop_path"].duplicated().any():
        raise ValueError("Duplicate crop paths in manifest.")

    data = predictions.merge(
        manifest,
        on="crop_path",
        how="inner",
        validate="one_to_one",
        suffixes=("_prediction", "_manifest"),
    )

    if len(data) != len(predictions):
        raise ValueError(
            f"Expected {len(predictions)} matches, "
            f"found {len(data)}."
        )

    if not (data["split"] == "validation").all():
        raise ValueError("Unexpected non-validation records.")

    if not (data["actual_class"] == data["category"]).all():
        raise ValueError("Class labels do not match.")

    return data


def analyze_bbox_sizes(data):
    data = data.copy()

    data["bbox_area"] = data["bbox_width"] * data["bbox_height"]

    data["crop_area"] = data["crop_width"] * data["crop_height"]

    summary = (
        data.groupby(["actual_class", "correct"])
        .agg(
            samples=("bbox_area", "size"),
            median_bbox_width=("bbox_width", "median"),
            median_bbox_height=("bbox_height", "median"),
            median_bbox_area=("bbox_area", "median"),
            median_crop_area=("crop_area", "median"),
        )
        .reset_index()
    )

    return data, summary


def create_class_comparison(data, summary):
    comparison = summary.pivot(
        index="actual_class",
        columns="correct",
        values=[
            "samples",
            "median_bbox_width",
            "median_bbox_height",
            "median_bbox_area",
            "median_crop_area",
        ],
    )

    comparison.columns = [
        f"{metric}_{'correct' if correct else 'incorrect'}"
        for metric, correct in comparison.columns
    ]

    comparison = comparison.reset_index()

    errors = (
        data.groupby("actual_class")
        .agg(
            total_samples=("correct", "size"),
            errors=("correct", lambda values: (~values).sum()),
        )
        .reset_index()
    )

    errors["error_rate_percent"] = (errors["errors"] / errors["total_samples"] * 100).round(2)

    comparison = comparison.merge(
        errors,
        on="actual_class",
        validate="one_to_one",
    )

    return comparison


def main():
    data = load_data()
    data, summary = analyze_bbox_sizes(data)
    comparison = create_class_comparison(data, summary)

    print("\nALL-CLASS BOUNDING BOX SIZE ANALYSIS")
    print(f"Padding: {PADDING}")
    print(f"Validation samples: {len(data)}")
    print(f"Correct: {data['correct'].sum()}")
    print(f"Incorrect: {(~data['correct']).sum()}")

    print("\nCORRECT VS INCORRECT BY CLASS")
    print(comparison.round(2).to_string(index=False))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    write_csv(
        data.to_dict(orient="records"),
        OUTPUT_DIR / "validation_bbox_measurements.csv",
    )

    write_csv(
        comparison.to_dict(orient="records"),
        OUTPUT_DIR / "bbox_size_error_comparison.csv",
    )

    print("\nReports saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()