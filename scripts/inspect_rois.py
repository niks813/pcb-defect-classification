import json
import math
import statistics
import zipfile
from collections import defaultdict
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw

from pcb_defect.data.archive import (
    build_image_index,
    find_image_path,
)
from pcb_defect.data.annotations import detect_split
from pcb_defect.utils.reporting import write_csv


# PATHS AND CONFIGURATION

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ARCHIVE_PATH = PROJECT_ROOT / "data" / "raw" / "PCB-IND_v4.zip"

REPORT_DIR = PROJECT_ROOT / "reports" / "experiments" / "roi_inspection"

DIMENSIONS_REPORT = REPORT_DIR / "roi_dimensions.csv"
CLASS_SUMMARY_REPORT = REPORT_DIR / "roi_class_summary.csv"

PREVIEW_DIR = REPORT_DIR / "previews"

# Only training images are used for visual previews.
PREVIEW_SPLIT = "train"


# ROI PROCESSING

def calculate_padded_bbox(
    bbox,
    image_width,
    image_height,
    padding_ratio=0.25,
):
    x, y, width, height = bbox

    pad_x = width * padding_ratio
    pad_y = height * padding_ratio

    # Original bounding box boundaries.
    tight_x1 = max(0, math.floor(x))
    tight_y1 = max(0, math.floor(y))
    tight_x2 = min(image_width, math.ceil(x + width))
    tight_y2 = min(image_height, math.ceil(y + height))

    # Expanded boundaries.
    x1 = max(0, math.floor(x - pad_x))
    y1 = max(0, math.floor(y - pad_y))
    x2 = min(image_width, math.ceil(x + width + pad_x))
    y2 = min(image_height, math.ceil(y + height + pad_y))

    # Guarantee that the padded crop contains the tight crop.
    x1 = min(x1, tight_x1)
    y1 = min(y1, tight_y1)
    x2 = max(x2, tight_x2)
    y2 = max(y2, tight_y2)

    # Ensure valid image coordinates.
    x1 = max(0, min(x1, image_width - 1))
    y1 = max(0, min(y1, image_height - 1))
    x2 = max(x1 + 1, min(x2, image_width))
    y2 = max(y1 + 1, min(y2, image_height))

    return (x1, y1, x2, y2)


def resize_for_preview(crop, max_size=(300, 350)):
    width, height = crop.size

    scale = min(
        max_size[0] / width,
        max_size[1] / height,
    )

    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))

    return crop.resize(
        (new_width, new_height),
        Image.Resampling.NEAREST,
    )


def calculate_roi_records(archive, image_index, annotation_paths):
    """
    Read COCO annotations and calculate ROI dimensions.

    Returns:
        List of dictionaries containing ROI metadata.
    """
    records = []

    for annotation_path in annotation_paths:
        split = detect_split(annotation_path)

        annotation_data = json.loads(
            archive.read(annotation_path)
        )

        images_by_id = {
            image["id"]: image
            for image in annotation_data["images"]
        }

        categories = {
            category["id"]: category["name"]
            for category in annotation_data["categories"]
        }

        for annotation in annotation_data["annotations"]:
            image_info = images_by_id.get(annotation["image_id"])

            if image_info is None:
                continue

            image_path = find_image_path(image_info["file_name"], image_index)

            if image_path is None:
                continue

            x, y, width, height = annotation["bbox"]

            image_width = image_info["width"]
            image_height = image_info["height"]

            roi_area = width * height
            image_area = image_width * image_height

            records.append({
                "split": split,
                "image_id": annotation["image_id"],
                "image_file": image_info["file_name"],
                "archive_path": image_path,
                "annotation_id": annotation["id"],
                "category_id": annotation["category_id"],
                "category": categories.get(
                    annotation["category_id"],
                    "unknown",
                ),
                "image_width": image_width,
                "image_height": image_height,
                "bbox_x": x,
                "bbox_y": y,
                "bbox_width": width,
                "bbox_height": height,
                "roi_area": roi_area,
                "roi_area_percent": (
                    roi_area / image_area * 100
                    if image_area > 0
                    else 0
                ),
                "aspect_ratio": (
                    width / height
                    if height > 0
                    else 0
                ),
            })

    return records


# CLASS-LEVEL SUMMARY

def create_class_summary(records):
    """
    Calculate ROI dimension statistics for each defect class.
    """
    grouped_records = defaultdict(list)

    for record in records:
        grouped_records[record["category"]].append(record)

    summary_rows = []

    for category, items in sorted(grouped_records.items()):
        widths = [item["bbox_width"] for item in items]
        heights = [item["bbox_height"] for item in items]
        areas = [item["roi_area"] for item in items]

        summary_rows.append({
            "category": category,
            "roi_count": len(items),
            "min_width": min(widths),
            "median_width": statistics.median(widths),
            "max_width": max(widths),
            "min_height": min(heights),
            "median_height": statistics.median(heights),
            "max_height": max(heights),
            "min_area": min(areas),
            "median_area": statistics.median(areas),
            "max_area": max(areas),
        })

    return summary_rows


# PREVIEW GENERATION

def select_preview_examples(records):
    """
    Select smallest, median, and largest training ROIs
    for each defect class.
    """
    grouped_records = defaultdict(list)

    for record in records:
        if record["split"] == PREVIEW_SPLIT:
            grouped_records[record["category"]].append(record)

    selected = []

    for category, items in sorted(grouped_records.items()):
        items = sorted(items, key=lambda item: item["roi_area"])

        indices = {
            "smallest": 0,
            "median": len(items) // 2,
            "largest": len(items) - 1,
        }

        used = set()

        for size_label, index in indices.items():
            if index in used:
                continue

            used.add(index)

            selected.append({
                "size_label": size_label,
                "record": items[index],
            })

    return selected


def create_crop_preview(archive, record, size_label):
    """
    Generate a four-panel preview:
    1. Original image with bounding box.
    2. Tight crop (0% padding).
    3. 10% padded crop.
    4. 25% padded crop.

    Small crops are enlarged for visual inspection only.
    """

    image_data = archive.read(record["archive_path"])

    with Image.open(BytesIO(image_data)) as source:
        image = source.convert("RGB")

    image_width, image_height = image.size

    x = record["bbox_x"]
    y = record["bbox_y"]
    width = record["bbox_width"]
    height = record["bbox_height"]

    bbox = (x, y, width, height)

    # Generate crop coordinates.
    crop_boxes = {
        "Tight (0%)": calculate_padded_bbox(
            bbox, image_width, image_height, 0.0
        ),
        "10% padding": calculate_padded_bbox(
            bbox, image_width, image_height, 0.10
        ),
        "25% padding": calculate_padded_bbox(
            bbox, image_width, image_height, 0.25
        ),
    }

    # Create actual crop images.
    raw_crops = {
        label: image.crop(box)
        for label, box in crop_boxes.items()
    }

    # Inspect actual crops before resizing.
    print("\nROI:", record["category"], record["annotation_id"])
    print("Original image:", image.size)
    print("Bounding box:", bbox)

    # Resize only once, after inspection.
    crops = {
        label: resize_for_preview(crop)
        for label, crop in raw_crops.items()
    }

    # Prepare original image with bounding box.
    original_preview = image.copy()
    draw_original = ImageDraw.Draw(original_preview)

    draw_original.rectangle(
        (x, y, x + width, y + height),
        outline="red",
        width=max(2, min(image_width, image_height) // 300),
    )

    original_preview.thumbnail(
        (300, 350),
        Image.Resampling.LANCZOS,
    )

    # Create four-panel canvas.
    panel_width = 330
    canvas_width = panel_width * 4
    canvas_height = 450

    canvas = Image.new("RGB", (canvas_width, canvas_height), "white")

    draw = ImageDraw.Draw(canvas)

    panels = [
        ("Original + bounding box", original_preview),
        ("Tight crop (0%)", crops["Tight (0%)"]),
        ("10% padding", crops["10% padding"]),
        ("25% padding", crops["25% padding"]),
    ]

    for index, (label, preview) in enumerate(panels):
        panel_x = index * panel_width

        draw.text((panel_x + 10, 10), label, fill="black")

        # Center the preview inside its panel.
        preview_x = panel_x + (panel_width - preview.width) // 2
        preview_y = 45 + (350 - preview.height) // 2

        canvas.paste(preview, (preview_x, preview_y))

    # Add ROI metadata.
    metadata = (
        f"Class: {record['category']} | "
        f"Size: {size_label} | "
        f"BBox: {width:.4f} x {height:.4f} | "
        f"Area: {record['roi_area']:.4f}"
    )

    draw.text((10, 415), metadata, fill="black")

    category = record["category"].replace(" ", "_")

    output_path = PREVIEW_DIR / (f"{category}_{size_label}_{record['annotation_id']}.png")

    canvas.save(output_path)


# MAIN

def main():
    print("=" * 65)
    print("PCB-IND ROI INSPECTION")
    print("=" * 65)

    if not ARCHIVE_PATH.exists():
        raise FileNotFoundError(f"Dataset archive not found: {ARCHIVE_PATH}")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(ARCHIVE_PATH, "r") as archive:

        print("\n[1/5] Indexing archive images...")

        image_index = build_image_index(archive)

        print(f"Indexed images: {sum(len(v) for v in image_index.values())}")

        print("\n[2/5] Discovering COCO annotation files...")

        annotation_paths = sorted(
            path
            for path in archive.namelist()
            if path.lower().endswith(".json")
            and "/annotations/" in path.lower()
            and Path(path).stem.lower() in {
                "train",
                "val",
                "validation",
                "test",
            }
        )

        if not annotation_paths:
            raise FileNotFoundError("No official COCO annotation files were found.")

        for path in annotation_paths:
            print(f"  {detect_split(path)}: {path}")

        print("\n[3/5] Calculating ROI dimensions...")

        records = calculate_roi_records(
            archive,
            image_index,
            annotation_paths,
        )

        print(f"Total annotated ROIs: {len(records)}")

        print("\n[4/5] Creating CSV reports...")

        write_csv(records, DIMENSIONS_REPORT)

        summary_rows = create_class_summary(records)

        write_csv(summary_rows, CLASS_SUMMARY_REPORT)

        print(f"ROI dimensions: {DIMENSIONS_REPORT}")
        print(f"Class summary: {CLASS_SUMMARY_REPORT}")

        print("\n[5/5] Generating crop previews...")

        examples = select_preview_examples(records)

        for example in examples:
            create_crop_preview(
                archive,
                example["record"],
                example["size_label"],
            )

        print(f"Preview images generated: {len(examples)}")
        print(f"Preview directory: {PREVIEW_DIR}")

    print("\n" + "=" * 65)
    print("ROI INSPECTION COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()