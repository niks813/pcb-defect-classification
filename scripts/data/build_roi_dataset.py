import json
import zipfile
from collections import Counter
from io import BytesIO
from pathlib import Path

from PIL import Image

from pcb_defect.data.archive import (
    build_image_index,
    find_image_path,
)
from pcb_defect.data.annotations import detect_split
from pcb_defect.data.roi import calculate_padded_bbox
from pcb_defect.utils.reporting import write_csv


# PATHS AND CONFIGURATION

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ARCHIVE_PATH = PROJECT_ROOT / "data" / "raw" / "PCB-IND_v4.zip"

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "roi_dataset"

PADDING_LEVELS = {
    "padding_10": 0.10,
    "padding_25": 0.25,
}

IMAGE_FORMAT = "JPEG"
IMAGE_QUALITY = 95

MANIFEST_COLUMNS = [
    "annotation_id",
    "image_id",
    "source_image",
    "category_id",
    "category",
    "split",
    "bbox_x",
    "bbox_y",
    "bbox_width",
    "bbox_height",
    "padding",
    "padding_ratio",
    "crop_x1",
    "crop_y1",
    "crop_x2",
    "crop_y2",
    "crop_width",
    "crop_height",
    "crop_path",
]


def load_annotations(archive, annotation_path):
    """
    Load a COCO annotation file and prepare lookup dictionaries.

    Returns:
        split, images_by_id, categories, annotations
    """

    split = detect_split(annotation_path)

    if split == "unknown":
        raise ValueError(f"Unable to determine dataset split: {annotation_path}")

    annotation_data = json.loads(archive.read(annotation_path))

    images_by_id = {
        image["id"]: image
        for image in annotation_data["images"]
    }

    categories = {
        category["id"]: category["name"]
        for category in annotation_data["categories"]
    }

    annotations = annotation_data["annotations"]

    return split, images_by_id, categories, annotations


def discover_annotation_files(archive):
    """
    Find the train, validation, and test COCO annotation files.
    """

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
        raise FileNotFoundError("No COCO annotation files found in the dataset archive.")

    return annotation_paths


def create_roi_crops(image, bbox, padding_levels):
    """
    Generate ROI crops for all configured padding levels.

    Returns:
        Dictionary containing crop images and crop coordinates.
    """

    image_width, image_height = image.size

    crops = {}

    for padding_name, padding_ratio in padding_levels.items():

        crop_box = calculate_padded_bbox(
            bbox=bbox,
            image_width=image_width,
            image_height=image_height,
            padding_ratio=padding_ratio,
        )

        if crop_box is None:
            return None

        crop = image.crop(crop_box)

        crops[padding_name] = {
            "image": crop,
            "coordinates": crop_box,
        }

    return crops


def save_roi_crop(crop, output_path):
    """
    Save an ROI crop as a high-quality JPEG image.
    """

    output_path = Path(output_path)

    if output_path.exists():
        raise FileExistsError(f"ROI image already exists: {output_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    crop.save(
        output_path,
        format=IMAGE_FORMAT,
        quality=IMAGE_QUALITY,
        optimize=True,
    )


def create_manifest_record(
    annotation,
    image_info,
    category_name,
    split,
    padding_name,
    padding_ratio,
    crop_box,
    crop_path,
):
    """
    Create a metadata record for one ROI crop.
    """

    x1, y1, x2, y2 = crop_box

    return {
        "annotation_id": annotation["id"],
        "image_id": annotation["image_id"],
        "source_image": image_info["file_name"],
        "category_id": annotation["category_id"],
        "category": category_name,
        "split": split,
        "bbox_x": annotation["bbox"][0],
        "bbox_y": annotation["bbox"][1],
        "bbox_width": annotation["bbox"][2],
        "bbox_height": annotation["bbox"][3],
        "padding": padding_name,
        "padding_ratio": padding_ratio,
        "crop_x1": x1,
        "crop_y1": y1,
        "crop_x2": x2,
        "crop_y2": y2,
        "crop_width": x2 - x1,
        "crop_height": y2 - y1,
        "crop_path": str(crop_path).replace("\\", "/"),
    }


def process_annotation(
    archive,
    annotation,
    images_by_id,
    categories,
    split,
    image_index,
):
    """
    Process one annotation and generate ROI crops
    for every configured padding level.
    """

    image_info = images_by_id.get(annotation["image_id"])

    if image_info is None:
        return [], "image_metadata_missing"

    category_name = categories.get(annotation["category_id"])

    if category_name is None:
        return [], "category_missing"

    image_path = find_image_path(image_info["file_name"], image_index)

    if image_path is None:
        return [], "source_image_missing"

    image_data = archive.read(image_path)

    with Image.open(BytesIO(image_data)) as source:
        image = source.convert("RGB")

    crops = create_roi_crops(
        image=image,
        bbox=annotation["bbox"],
        padding_levels=PADDING_LEVELS,
    )

    if crops is None:
        return [], "invalid_bbox"

    manifest_records = []

    for padding_name, crop_data in crops.items():

        crop_path = (
            OUTPUT_DIR
            / padding_name
            / split
            / category_name
            / (
                f"image_{annotation['image_id']}"
                f"_annotation_{annotation['id']}.jpg"
            )
        )

        save_roi_crop( crop=crop_data["image"], output_path=crop_path)

        manifest_records.append(
            create_manifest_record(
                annotation=annotation,
                image_info=image_info,
                category_name=category_name,
                split=split,
                padding_name=padding_name,
                padding_ratio=PADDING_LEVELS[padding_name],
                crop_box=crop_data["coordinates"],
                crop_path=crop_path.relative_to(PROJECT_ROOT),
            )
        )

    return manifest_records, None


def main():
    """
    Build ROI datasets for both padding configurations.
    """

    if not ARCHIVE_PATH.exists():
        raise FileNotFoundError(f"Dataset archive not found: {ARCHIVE_PATH}")

    # Prevent accidental overwriting of an earlier dataset.
    if OUTPUT_DIR.exists() and any(
        path.is_file() for path in OUTPUT_DIR.rglob("*")
    ):
        raise FileExistsError(
            f"Output directory already contains files: {OUTPUT_DIR}\n"
            "Remove the previous generated dataset before running again."
        )

    manifest_rows = {
        padding_name: []
        for padding_name in PADDING_LEVELS
    }

    skipped_records = []
    skip_counts = Counter()
    total_annotations = 0

    with zipfile.ZipFile(ARCHIVE_PATH, "r") as archive:

        print("Building image index...")

        image_index = build_image_index(archive)

        annotation_paths = discover_annotation_files(archive)

        print(f"Found {len(annotation_paths)} annotation files.")

        for annotation_path in annotation_paths:

            split, images_by_id, categories, annotations = (
                load_annotations(archive, annotation_path)
            )

            print(
                f"\nProcessing {split}: "
                f"{len(annotations)} annotations"
            )

            total_annotations += len(annotations)

            for annotation in annotations:

                records, skip_reason = process_annotation(
                    archive=archive,
                    annotation=annotation,
                    images_by_id=images_by_id,
                    categories=categories,
                    split=split,
                    image_index=image_index,
                )

                if skip_reason is not None:

                    skip_counts[skip_reason] += 1

                    skipped_records.append({
                        "annotation_id": annotation.get("id"),
                        "image_id": annotation.get("image_id"),
                        "split": split,
                        "reason": skip_reason,
                    })

                    continue

                for record in records:
                    manifest_rows[record["padding"]].append(record)

    # Save one manifest for each padding experiment.
    for padding_name, rows in manifest_rows.items():

        manifest_path = OUTPUT_DIR / padding_name / "metadata" / "roi_manifest.csv"

        write_csv(rows, manifest_path, columns=MANIFEST_COLUMNS)

    # Save skipped annotation details if any exist.
    if skipped_records:

        skipped_path = (OUTPUT_DIR / "metadata" / "roi_skipped.csv")

        write_csv(
            skipped_records,
            skipped_path,
            columns=[
                "annotation_id",
                "image_id",
                "split",
                "reason",
            ],
        )

    # Final summary.
    print("\n" + "=" * 50)
    print("ROI DATASET BUILD SUMMARY")
    print("=" * 50)

    print(f"Total annotations: {total_annotations}")

    for padding_name, rows in manifest_rows.items():

        print(
            f"{padding_name}: "
            f"{len(rows)} ROI crops saved"
        )

    print(f"Skipped annotations: {sum(skip_counts.values())}")

    if skip_counts:
        print("\nSkip reasons:")

        for reason, count in skip_counts.items():
            print(f"  {reason}: {count}")

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nROI dataset generation completed.")


if __name__ == "__main__":
    main()