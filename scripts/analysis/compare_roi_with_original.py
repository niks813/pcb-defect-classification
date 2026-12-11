from pathlib import Path
from zipfile import ZipFile
from io import BytesIO

import pandas as pd

from PIL import Image, ImageDraw, ImageFont, ImageOps

from pcb_defect.training.mobilenet_v2_config import (
    PROJECT_ROOT,
    VALIDATION_REPORT_DIR,
    ERROR_ANALYSIS_DIR,
    PADDING,
)

# Dataset archive containing original PCB images
ARCHIVE_PATH = PROJECT_ROOT / "data" / "raw" / "PCB-IND_v4.zip"

# Validation prediction report
PREDICTIONS_PATH = VALIDATION_REPORT_DIR / f"validation_predictions_{PADDING}.csv"

# ROI manifest
MANIFEST_PATH = PROJECT_ROOT / "data" / "processed" / "roi_dataset" / PADDING / "metadata" / "roi_manifest.csv"

# Output directory
OUTPUT_DIR = ERROR_ANALYSIS_DIR / "original_comparison"

# Error patterns to investigate
TARGET_ERRORS = [
    ("stain", "mouse_bite"),
    ("stain", "missing_copper"),
    ("scratch", "stain"),
    ("mouse_bite", "copper_burr"),
]

# Maximum examples per error pattern
MAX_EXAMPLES = 3

# Display settings
ORIGINAL_SIZE = (400, 300)
ROI_SIZE = (200, 200)
CELL_WIDTH = 650
CELL_HEIGHT = 350


def load_comparison_examples():
    """Match misclassified predictions with their original ROI metadata."""

    if not PREDICTIONS_PATH.exists():
        raise FileNotFoundError(PREDICTIONS_PATH)

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(MANIFEST_PATH)

    predictions = pd.read_csv(PREDICTIONS_PATH)
    manifest = pd.read_csv(MANIFEST_PATH)

    # Keep only validation misclassifications
    errors = predictions[predictions["correct"] == False].copy()

    # Match using the unique ROI filename
    errors["crop_filename"] = errors["image_path"].apply(
        lambda path: Path(path).name
    )

    manifest["crop_filename"] = manifest["crop_path"].apply(
        lambda path: Path(path).name
    )

    # Keep only validation records
    validation_manifest = manifest[manifest["split"] == "validation"].copy()

    # Join predictions with their original image and bounding-box metadata
    matched = errors.merge(
        validation_manifest,
        on="crop_filename",
        how="left",
        suffixes=("_prediction", "_manifest"),
        indicator=True,
    )

    # Check that every prediction has matching metadata
    unmatched = matched[matched["_merge"] != "both"]

    if not unmatched.empty:
        raise ValueError(
            f"{len(unmatched)} prediction errors could not be matched "
            "with the ROI manifest."
        )

    selected_examples = []

    for actual_class, predicted_class in TARGET_ERRORS:

        examples = matched[
            (matched["actual_class"] == actual_class)
            & (matched["predicted_class"] == predicted_class)
        ].head(MAX_EXAMPLES)

        selected_examples.append(examples)

        print(
            f"{actual_class} → {predicted_class}: "
            f"{len(examples)} examples selected"
        )

    return pd.concat(selected_examples, ignore_index=True)


def load_original_image(archive, source_image):
    """Read the original COCO image directly from the ZIP archive."""

    filename = Path(source_image).name

    archive_path = f"COCO/{source_image.replace(chr(92), '/').lstrip('/')}"

    try:
        image_bytes = archive.read(archive_path)

    except KeyError:
        raise FileNotFoundError(f"Original COCO image not found: {archive_path}")

    with Image.open(BytesIO(image_bytes)) as image:
        return image.convert("RGB")


def prepare_original_image(original, row):
    """
    Draw the original annotation and padded crop boundaries.

    Red: Original defect bounding box.
    Blue: Padded crop boundary.
    """

    image = original.copy()
    draw = ImageDraw.Draw(image)

    # Original annotation bounding box
    bbox = (
        float(row["bbox_x"]),
        float(row["bbox_y"]),
        float(row["bbox_x"] + row["bbox_width"]),
        float(row["bbox_y"] + row["bbox_height"]),
    )

    # Padded crop boundary
    crop_bbox = (
        float(row["crop_x1"]),
        float(row["crop_y1"]),
        float(row["crop_x2"]),
        float(row["crop_y2"]),
    )

    # Draw padded crop boundary first
    draw.rectangle(crop_bbox, outline="blue", width=4)

    # Draw actual defect bounding box
    draw.rectangle(bbox, outline="red", width=4)

    return image


def create_example_tile(archive, row):
    """Create a side-by-side comparison for one misclassified ROI."""

    tile = Image.new(
        "RGB",
        (CELL_WIDTH, CELL_HEIGHT),
        "white",
    )

    draw = ImageDraw.Draw(tile)
    font = ImageFont.load_default()

    # Load original PCB image
    original = load_original_image(archive, row["source_image"])

    original = prepare_original_image(original, row)

    # Load extracted ROI from the project directory
    crop_path = PROJECT_ROOT / Path(row["crop_path"])

    if not crop_path.exists():
        raise FileNotFoundError(f"Extracted ROI not found: {crop_path}")

    with Image.open(crop_path) as crop:
        roi = crop.convert("RGB")

    # Resize images while preserving aspect ratio
    original_preview = ImageOps.contain(original, ORIGINAL_SIZE)

    roi_preview = ImageOps.contain(roi, ROI_SIZE)

    # Add classification information
    draw.text(
        (10, 10),
        f"Actual: {row['actual_class']} | "
        f"Predicted: {row['predicted_class']}",
        fill="black",
        font=font,
    )

    # Original image panel
    draw.text(
        (10, 40),
        "Original PCB image",
        fill="black",
        font=font,
    )

    original_x = 10
    original_y = 60

    tile.paste(
        original_preview,
        (
            original_x + (ORIGINAL_SIZE[0] - original_preview.width) // 2,
            original_y + (ORIGINAL_SIZE[1] - original_preview.height) // 2,
        ),
    )

    # Extracted ROI panel
    roi_x = 430
    roi_y = 60

    draw.text(
        (roi_x, 40),
        "Extracted ROI",
        fill="black",
        font=font,
    )

    tile.paste(
        roi_preview,
        (
            roi_x + (ROI_SIZE[0] - roi_preview.width) // 2,
            roi_y + (ROI_SIZE[1] - roi_preview.height) // 2,
        ),
    )

    # Display original and crop dimensions
    metadata_y = 325

    draw.text(
        (10, metadata_y),
        f"Original: {original.width} x {original.height} | "
        f"ROI: {row['crop_width']} x {row['crop_height']}",
        fill="black",
        font=font,
    )

    draw.text(
        (10, metadata_y + 15),
        f"Source: {Path(row['source_image']).name} | "
        f"Annotation: {row['annotation_id']}",
        fill="black",
        font=font,
    )

    return tile


def create_comparison_sheet(examples):
    """Create the complete original-image versus ROI comparison sheet."""

    if not ARCHIVE_PATH.exists():
        raise FileNotFoundError(f"Dataset archive not found: {ARCHIVE_PATH}")

    if examples.empty:
        raise ValueError("No matching error examples were found.")

    columns = MAX_EXAMPLES
    rows = (len(examples) + columns - 1) // columns

    sheet = Image.new(
        "RGB",
        (columns * CELL_WIDTH, rows * CELL_HEIGHT),
        "white",
    )

    font = ImageFont.load_default()

    with ZipFile(ARCHIVE_PATH, "r") as archive:

        for index, (_, example) in enumerate(examples.iterrows()):

            row_index = index // columns
            column_index = index % columns

            x = column_index * CELL_WIDTH
            y = row_index * CELL_HEIGHT

            tile = create_example_tile(archive, example)

            sheet.paste(tile, (x, y))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / f"original_vs_roi_{PADDING}.jpg"

    sheet.save(output_path, quality=95)

    print("\nCOMPARISON SHEET CREATED")
    print(f"Examples displayed: {len(examples)}")
    print(f"Output: {output_path}")
    print(f"Dimensions: {sheet.width} x {sheet.height}")


def main():
    examples = load_comparison_examples()
    create_comparison_sheet(examples)


if __name__ == "__main__":
    main()