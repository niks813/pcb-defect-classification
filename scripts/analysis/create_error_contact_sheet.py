from pathlib import Path

import pandas as pd

from PIL import Image, ImageDraw, ImageFont

from pcb_defect.training.mobilenet_v2_config import (
    VALIDATION_REPORT_DIR,
    ERROR_ANALYSIS_DIR,
    PADDING,
)

PREDICTIONS_PATH = VALIDATION_REPORT_DIR / f"validation_predictions_{PADDING}.csv"

# Output directory for visual error analysis
OUTPUT_DIR = ERROR_ANALYSIS_DIR / "contact_sheet"

# Classification errors we want to investigate
TARGET_ERRORS = [
    ("stain", "mouse_bite"),
    ("stain", "missing_copper"),
    ("scratch", "stain"),
    ("mouse_bite", "copper_burr"),
]

# Maximum examples per error pattern
MAX_EXAMPLES = 5

# Contact sheet layout
THUMBNAIL_SIZE = (180, 180)
CELL_WIDTH = 300
CELL_HEIGHT = 250


def load_error_examples():
    """Load validation errors and select representative examples."""

    if not PREDICTIONS_PATH.exists():
        raise FileNotFoundError(f"Prediction report not found: {PREDICTIONS_PATH}")

    predictions = pd.read_csv(PREDICTIONS_PATH)

    # Keep only incorrectly classified images
    errors = predictions[predictions["correct"] == False]

    selected_examples = []

    for actual_class, predicted_class in TARGET_ERRORS:

        # Filter one specific actual → predicted error pattern
        matching_errors = errors[
            (errors["actual_class"] == actual_class)
            & (errors["predicted_class"] == predicted_class)
        ]

        # Select up to MAX_EXAMPLES examples
        examples = matching_errors.head(MAX_EXAMPLES)

        if examples.empty:
            print(f"No examples found for {actual_class} → {predicted_class}")

        selected_examples.append(
            (actual_class, predicted_class, examples)
        )

        print(
            f"{actual_class} → {predicted_class}: "
            f"{len(examples)} examples selected"
        )

    return selected_examples


def create_contact_sheet(selected_examples):
    """Create a labelled contact sheet of selected validation errors."""

    number_of_rows = len(selected_examples)
    number_of_columns = MAX_EXAMPLES

    sheet_width = number_of_columns * CELL_WIDTH
    sheet_height = number_of_rows * CELL_HEIGHT

    # Create a white background
    contact_sheet = Image.new("RGB", (sheet_width, sheet_height), "white")

    draw = ImageDraw.Draw(contact_sheet)
    font = ImageFont.load_default()

    for row_index, (actual_class, predicted_class, examples) in enumerate(
        selected_examples
    ):
        for column_index, (_, example) in enumerate(examples.iterrows()):

            x = column_index * CELL_WIDTH
            y = row_index * CELL_HEIGHT

            image_path = Path(example["image_path"])

            # Display the selected image
            try:
                with Image.open(image_path) as source:
                    image = source.convert("RGB")
                    image.thumbnail(THUMBNAIL_SIZE)

                image_x = x + (CELL_WIDTH - image.width) // 2
                image_y = y + 10

                contact_sheet.paste(image, (image_x, image_y))

            except (OSError, FileNotFoundError):
                draw.text(
                    (x + 10, y + 20),
                    "Image could not be loaded",
                    fill="red",
                    font=font,
                )

            # Add labels below the image
            label_y = y + THUMBNAIL_SIZE[1] + 20

            draw.text(
                (x + 10, label_y),
                f"Actual: {actual_class}",
                fill="black",
                font=font,
            )

            draw.text(
                (x + 10, label_y + 20),
                f"Predicted: {predicted_class}",
                fill="black",
                font=font,
            )

            draw.text(
                (x + 10, label_y + 40),
                image_path.name,
                fill="black",
                font=font,
            )

        # Add a heading for each error pattern
        draw.text(
            (10, y + CELL_HEIGHT - 20),
            f"{actual_class} → {predicted_class}",
            fill="blue",
            font=font,
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / f"error_contact_sheet_{PADDING}.jpg"

    contact_sheet.save(output_path, quality=95)

    print(f"\nContact sheet saved: {output_path}")
    print(f"Image dimensions: {sheet_width} x {sheet_height}")


def main():
    selected_examples = load_error_examples()
    create_contact_sheet(selected_examples)


if __name__ == "__main__":
    main()