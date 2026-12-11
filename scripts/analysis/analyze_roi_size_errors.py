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

    predictions = pd.read_csv(PREDICTIONS_PATH)
    manifest = pd.read_csv(MANIFEST_PATH)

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

    validation_manifest = manifest[manifest["split"] == "validation"].copy()

    # Match using both IDs, not filenames alone.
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

    # Check that the prediction and manifest labels agree.
    label_mismatches = merged[merged["actual_class"] != merged["category"]]

    if not label_mismatches.empty:
        raise ValueError("Actual prediction labels do not match manifest labels.")

    merged = merged.drop(columns="_merge")

    # Calculate ROI measurements.
    merged["crop_area"] = (merged["crop_width"] * merged["crop_height"])

    merged["min_crop_side"] = merged[["crop_width", "crop_height"]].min(axis=1)

    merged["bbox_area"] = (merged["bbox_width"] * merged["bbox_height"])

    return merged


def create_overall_summary(data):
    """Compare ROI dimensions for correct and incorrect predictions."""

    summary = (
        data.groupby("correct")
        .agg(
            samples=("correct", "size"),
            mean_width=("crop_width", "mean"),
            median_width=("crop_width", "median"),
            mean_height=("crop_height", "mean"),
            median_height=("crop_height", "median"),
            median_area=("crop_area", "median"),
            median_min_side=("min_crop_side", "median"),
        )
        .reset_index()
    )

    summary["result"] = summary["correct"].map({
        True: "Correct",
        False: "Incorrect",
    })

    return summary.drop(columns="correct")


def create_class_summary(data):
    """Compare ROI dimensions and error rates within each class."""

    summary = (
        data.groupby("actual_class")
        .agg(
            samples=("correct", "size"),
            errors=("correct", lambda values: (~values).sum()),
            error_rate=("correct", lambda values: (~values).mean()),
            median_width=("crop_width", "median"),
            median_height=("crop_height", "median"),
            median_area=("crop_area", "median"),
            median_min_side=("min_crop_side", "median"),
        )
        .reset_index()
    )

    summary["error_rate"] *= 100

    return summary.sort_values("error_rate", ascending=False)


def create_class_size_comparison(data):
    """Compare ROI dimensions between correct and incorrect predictions
    separately within each actual class.
    """

    summary = (
        data.groupby(["actual_class", "correct"])
        .agg(
            samples=("correct", "size"),
            median_width=("crop_width", "median"),
            median_height=("crop_height", "median"),
            median_area=("crop_area", "median"),
            median_min_side=("min_crop_side", "median"),
        )
        .reset_index()
    )

    summary["result"] = summary["correct"].map({
        True: "Correct",
        False: "Incorrect",
    })

    return summary.drop(columns="correct")


def save_reports(data, overall, class_summary, class_size):
    """Save detailed measurements and summary reports."""

    reports = {
        "validation_roi_measurements.csv": data,
        "overall_roi_size_comparison.csv": overall,
        "class_roi_error_summary.csv": class_summary,
        "class_correct_vs_error_roi_size.csv": class_size,
    }

    for filename, dataframe in reports.items():
        output_path = OUTPUT_DIR / filename

        write_csv(dataframe.to_dict(orient="records"), output_path)

        print(f"Report saved: {output_path}")


def main():
    data = load_and_merge_data()

    overall = create_overall_summary(data)
    class_summary = create_class_summary(data)
    class_size = create_class_size_comparison(data)

    print("\nVALIDATION ROI SIZE ANALYSIS")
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

    save_reports(data, overall, class_summary, class_size)


if __name__ == "__main__":
    main()