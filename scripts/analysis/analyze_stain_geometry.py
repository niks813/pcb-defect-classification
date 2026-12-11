from pathlib import Path

import pandas as pd

from pcb_defect.utils.reporting import write_csv
from pcb_defect.training.mobilenet_v2_config import (
    PADDING,
    VALIDATION_REPORT_DIR,
    ERROR_ANALYSIS_DIR,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PREDICTIONS_PATH = VALIDATION_REPORT_DIR / f"validation_predictions_{PADDING}.csv"

MANIFEST_PATH = PROJECT_ROOT / "data" / "processed" / "roi_dataset" / PADDING / "metadata" / "roi_manifest.csv"

OUTPUT_DIR = ERROR_ANALYSIS_DIR / "stain_geometry"


def diagnose_merge_keys(predictions, manifest):
    print("\nMERGE KEY DIAGNOSTICS")

    for name, dataframe in [
        ("Predictions", predictions),
        ("Manifest", manifest),
    ]:
        duplicates = dataframe.duplicated(subset=["image_id", "annotation_id"], keep=False)

        print(f"\n{name}:")
        print("Total rows:", len(dataframe))
        print("Duplicate key rows:", duplicates.sum())

        if duplicates.any():
            print(
                dataframe.loc[
                    duplicates,
                    ["image_id", "annotation_id"],
                ]
                .sort_values(["image_id", "annotation_id"])
                .head(20)
                .to_string(index=False)
            )


def load_stain_data():
    predictions = pd.read_csv(PREDICTIONS_PATH)
    manifest = pd.read_csv(MANIFEST_PATH)

    # Convert absolute prediction paths to project-relative paths.
    predictions["crop_path"] = (
        predictions["image_path"]
        .apply(lambda path: Path(path).resolve().relative_to(PROJECT_ROOT.resolve()))
        .apply(lambda path: path.as_posix())
    )

    # Normalize manifest paths.
    manifest["crop_path"] = (
        manifest["crop_path"]
        .apply(lambda path: Path(path).as_posix())
    )

    # Check uniqueness of the complete ROI paths.
    if manifest["crop_path"].duplicated().any():
        raise ValueError("Duplicate crop paths found in the manifest.")

    # Match each prediction to its exact ROI record.
    data = predictions.merge(
        manifest,
        on="crop_path",
        how="inner",
        validate="one_to_one",
        suffixes=("_prediction", "_manifest"),
    )

    if len(data) != len(predictions):
        raise ValueError(
            f"Merge mismatch: {len(predictions)} predictions, "
            f"{len(data)} matched manifest records."
        )

    if not (data["split"] == "validation").all():
        raise ValueError("Non-validation records found.")

    if not (
        data["actual_class"] == data["category"]
    ).all():
        raise ValueError("Prediction labels do not match manifest categories.")

    return data[data["actual_class"] == "stain"].copy()


def calculate_geometry(data):
    required_columns = [
        "bbox_width",
        "bbox_height",
        "crop_width",
        "crop_height",
    ]

    missing = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing:
        raise ValueError(f"Missing required manifest columns: {missing}")

    data["bbox_area"] = data["bbox_width"] * data["bbox_height"]

    data["crop_area"] = data["crop_width"] * data["crop_height"]

    data["width_expansion"] = data["crop_width"] / data["bbox_width"]

    data["height_expansion"] = data["crop_height"] / data["bbox_height"]

    data["area_expansion"] = data["crop_area"] / data["bbox_area"]

    return data


def create_summary(data):
    measurements = [
        "bbox_width",
        "bbox_height",
        "bbox_area",
        "crop_width",
        "crop_height",
        "crop_area",
        "width_expansion",
        "height_expansion",
        "area_expansion",
    ]

    summary = (
        data.groupby("correct")[measurements]
        .agg(["count", "median", "mean"])
        .round(2)
    )

    return summary


def save_reports(data, summary):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    write_csv(
        data.to_dict(orient="records"),
        OUTPUT_DIR / "stain_geometry_measurements.csv",
    )

    summary.to_csv(OUTPUT_DIR / "stain_geometry_summary.csv")

    print("\nReports saved:")
    print(OUTPUT_DIR)


def main():
    data = load_stain_data()
    data = calculate_geometry(data)

    print("\nSTAIN GEOMETRY ANALYSIS")
    print(f"Padding: {PADDING}")
    print(f"Total stain samples: {len(data)}")
    print(f"Correct: {data['correct'].sum()}")
    print(f"Incorrect: {(~data['correct']).sum()}")

    summary = create_summary(data)

    print("\nBOUNDING BOX AND ROI COMPARISON")
    print(summary.to_string())

    save_reports(data, summary)


if __name__ == "__main__":
    main()