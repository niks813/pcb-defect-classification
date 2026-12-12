import pandas as pd

from pcb_defect.training.mobilenet_v2_config import (
    PROJECT_ROOT,
    VALIDATION_REPORT_DIR,
    ERROR_ANALYSIS_DIR,
    PADDING,
)
from pcb_defect.utils.reporting import write_csv


PREDICTIONS_PATH = VALIDATION_REPORT_DIR / f"validation_predictions_{PADDING}.csv"

MANIFEST_PATH = PROJECT_ROOT / "data" / "processed" / "roi_dataset" / PADDING / "metadata" / "roi_manifest.csv"

OUTPUT_DIR = ERROR_ANALYSIS_DIR / "roi_size"


def load_and_merge_data():
    """Match validation predictions with their ROI dimensions."""

    for path in (PREDICTIONS_PATH, MANIFEST_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required input file not found: {path}")

    predictions = pd.read_csv(PREDICTIONS_PATH)
    manifest = pd.read_csv(MANIFEST_PATH)

    required_prediction_columns = {
        "image_path",
        "actual_class",
        "predicted_class",
        "correct",
    }

    required_manifest_columns = {
        "image_id",
        "annotation_id",
        "split",
        "category",
        "crop_path",
        "crop_width",
        "crop_height",
        "bbox_width",
        "bbox_height",
    }

    missing_predictions = required_prediction_columns - set(predictions.columns)
    missing_manifest = required_manifest_columns - set(manifest.columns)

    if missing_predictions:
        raise ValueError(f"Missing prediction columns: {sorted(missing_predictions)}")

    if missing_manifest:
        raise ValueError(f"Missing manifest columns: {sorted(missing_manifest)}")

    # Extract image and annotation IDs from prediction filenames.
    filenames = (
        predictions["image_path"]
        .astype(str)
        .str.replace("\\", "/", regex=False)
        .str.rsplit("/", n=1)
        .str[-1]
    )

    ids = filenames.str.extract(r"image_(\d+)_annotation_(\d+)\.jpg")

    if ids.isna().any().any():
        raise ValueError(
            "Could not extract image and annotation IDs "
            "from every prediction filename."
        )

    predictions["image_id"] = ids[0].astype(int)
    predictions["annotation_id"] = ids[1].astype(int)

    # Ensure the prediction records are unique.
    if predictions.duplicated(
        subset=["image_id", "annotation_id"]
    ).any():
        raise ValueError("Duplicate image/annotation IDs in predictions.")

    # Select only the official validation records.
    validation_manifest = manifest[manifest["split"] == "validation"].copy()

    if validation_manifest.duplicated(
        subset=["image_id", "annotation_id"]
    ).any():
        raise ValueError("Duplicate image/annotation IDs in validation manifest.")

    # Match using both IDs.
    merged = predictions.merge(
        validation_manifest,
        on=["image_id", "annotation_id"],
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    unmatched = merged[merged["_merge"] != "both"]

    if not unmatched.empty:
        raise ValueError(
            f"{len(unmatched)} predictions could not be "
            "matched with the ROI manifest."
        )

    merged = merged.drop(columns="_merge")

    # Verify actual prediction labels against manifest labels.
    label_mismatches = merged[merged["actual_class"] != merged["category"]]

    if not label_mismatches.empty:
        raise ValueError(
            f"{len(label_mismatches)} prediction labels "
            "do not match manifest categories."
        )

    # Calculate original bounding-box and final crop measurements.
    merged["bbox_area"] = (merged["bbox_width"] * merged["bbox_height"])

    merged["crop_area"] = (merged["crop_width"] * merged["crop_height"])

    merged["min_bbox_side"] = merged[["bbox_width", "bbox_height"]].min(axis=1)

    merged["min_crop_side"] = merged[["crop_width", "crop_height"]].min(axis=1)

    return merged


def create_overall_summary(data):
    """Compare ROI dimensions for correct and incorrect predictions."""

    summary = (
        data.groupby("correct")
        .agg(
            samples=("correct", "size"),
            median_bbox_width=("bbox_width", "median"),
            median_bbox_height=("bbox_height", "median"),
            median_bbox_area=("bbox_area", "median"),
            median_crop_width=("crop_width", "median"),
            median_crop_height=("crop_height", "median"),
            median_crop_area=("crop_area", "median"),
            median_min_bbox_side=("min_bbox_side", "median"),
            median_min_crop_side=("min_crop_side", "median"),
        )
        .reset_index()
    )

    summary["result"] = summary["correct"].map({
        True: "Correct",
        False: "Incorrect",
    })

    return summary.drop(columns="correct")


def create_class_summary(data):
    """Calculate error rates and ROI dimensions for each actual class."""

    summary = (
        data.groupby("actual_class")
        .agg(
            samples=("correct", "size"),
            errors=("correct", lambda values: (~values).sum()),
            error_rate=("correct", lambda values: (~values).mean()),
            median_bbox_width=("bbox_width", "median"),
            median_bbox_height=("bbox_height", "median"),
            median_bbox_area=("bbox_area", "median"),
            median_crop_width=("crop_width", "median"),
            median_crop_height=("crop_height", "median"),
            median_crop_area=("crop_area", "median"),
            median_min_crop_side=("min_crop_side", "median"),
        )
        .reset_index()
    )

    summary["error_rate"] *= 100

    return summary.sort_values("error_rate", ascending=False)


def create_class_size_comparison(data):
    """Compare original bounding boxes and padded crops by class
    for correct and incorrect predictions.
    """

    summary = (
        data.groupby(["actual_class", "correct"])
        .agg(
            samples=("correct", "size"),
            median_bbox_width=("bbox_width", "median"),
            median_bbox_height=("bbox_height", "median"),
            median_bbox_area=("bbox_area", "median"),
            median_crop_width=("crop_width", "median"),
            median_crop_height=("crop_height", "median"),
            median_crop_area=("crop_area", "median"),
            median_min_crop_side=("min_crop_side", "median"),
        )
        .reset_index()
    )

    summary["result"] = summary["correct"].map({
        True: "Correct",
        False: "Incorrect",
    })

    return summary.drop(columns="correct")


def create_bbox_size_comparison(data):
    """Create a wide per-class comparison of correct and incorrect
    bounding-box and crop dimensions, retaining the previous report format.
    """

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


def save_reports(data, overall, class_summary, class_size, bbox_comparison):
    """Save all detailed measurements and summary reports."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    reports = {
        "validation_roi_measurements.csv": data,
        "overall_roi_size_comparison.csv": overall,
        "class_roi_error_summary.csv": class_summary,
        "class_correct_vs_error_roi_size.csv": class_size,
        "validation_bbox_measurements.csv": data,
        "bbox_size_error_comparison.csv": bbox_comparison,
    }

    for filename, dataframe in reports.items():
        output_path = OUTPUT_DIR / filename

        write_csv(dataframe.to_dict(orient="records"), output_path)

        print(f"Report saved: {output_path}")


def main():
    """Run combined validation ROI and bounding-box error analysis."""

    data = load_and_merge_data()

    overall = create_overall_summary(data)
    class_summary = create_class_summary(data)
    class_size = create_class_size_comparison(data)
    bbox_comparison = create_bbox_size_comparison(data)

    print("\nVALIDATION ROI AND BOUNDING-BOX SIZE ANALYSIS")
    print(f"Padding: {PADDING}")
    print(f"Total validation samples: {len(data)}")
    print(f"Correct predictions: {data['correct'].sum()}")
    print(f"Incorrect predictions: {(~data['correct']).sum()}")

    print("\nOVERALL ROI SIZE COMPARISON")
    print(overall.round(2).to_string(index=False))

    print("\nERROR RATE AND ROI SIZE BY ACTUAL CLASS")
    print(class_summary.round(2).to_string(index=False))

    print("\nCORRECT VS INCORRECT ROI SIZE BY CLASS")
    print(class_size.round(2).to_string(index=False))

    print("\nBOUNDING-BOX SIZE COMPARISON BY CLASS")
    print(bbox_comparison.round(2).to_string(index=False))

    save_reports(
        data,
        overall,
        class_summary,
        class_size,
        bbox_comparison,
    )

    print("\nROI ERROR ANALYSIS COMPLETED.")


if __name__ == "__main__":
    main()