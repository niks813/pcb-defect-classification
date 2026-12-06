from __future__ import annotations

import hashlib
import json
import re
import zipfile
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path

import pandas as pd
from PIL import Image

from pcb_defect.data.archive import build_image_index, find_image_path
from pcb_defect.data.annotations import detect_split, get_batch_side_group
from pcb_defect.utils.reporting import write_csv


# Project paths

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ARCHIVE_PATH = PROJECT_ROOT / "data" / "raw" / "PCB-IND_v4.zip"

REPORT_DIR = PROJECT_ROOT / "reports" / "experiments" / "dataset_audit"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

SPLIT_PATTERN = re.compile(r"train|validation|valid|val|test", re.IGNORECASE)


# Dataset audit

def main() -> None:

    print("=" * 65)
    print("PCB-IND DATASET AUDIT")
    print("=" * 65)

    if not ARCHIVE_PATH.exists():
        raise FileNotFoundError(f"Dataset archive not found: {ARCHIVE_PATH}")

    print(f"\nArchive: {ARCHIVE_PATH}")
    print(f"Archive size: {ARCHIVE_PATH.stat().st_size / (1024 ** 2):.2f} MB")

    summary = {
        "archive": ARCHIVE_PATH.name,
        "archive_size_mb": round(
            ARCHIVE_PATH.stat().st_size / (1024 ** 2), 2
        ),
    }

    # 1. Open archive and check ZIP integrity

    print("\n[1/7] Checking ZIP integrity...")

    with zipfile.ZipFile(ARCHIVE_PATH, "r") as archive:

        archive_files = [
            info for info in archive.infolist()
            if not info.is_dir()
        ]

        bad_file = archive.testzip()

        if bad_file is not None:
            raise RuntimeError(f"ZIP integrity check failed: {bad_file}")

        print("ZIP integrity: PASSED")

        summary["zip_integrity"] = "passed"
        summary["archive_file_count"] = len(archive_files)

        image_paths = [
            info.filename
            for info in archive_files
            if Path(info.filename).suffix.lower() in IMAGE_EXTENSIONS
        ]

        summary["image_file_count"] = len(image_paths)

        print(f"Files in archive: {len(archive_files):,}")
        print(f"Image files in archive: {len(image_paths):,}")

        # 2. Build image index

        print("\n[2/7] Indexing images...")

        image_index = build_image_index(archive)

        # 3. Discover COCO annotation files

        print("\n[3/7] Discovering COCO annotations...")

        coco_files = []

        for info in archive_files:

            if Path(info.filename).suffix.lower() != ".json":
                continue

            try:
                data = json.loads(archive.read(info.filename))
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue

            if all(
                key in data
                for key in ("images", "annotations", "categories")
            ):
                split = detect_split(info.filename)

                if split is None:
                    continue

                coco_files.append(
                    {
                        "path": info.filename,
                        "split": split,
                        "data": data,
                    }
                )

        if not coco_files:
            raise RuntimeError(
                "No split-specific COCO annotation files were found. "
                "Inspect the archive's JSON filenames and structure."
            )

        print(f"COCO annotation files found: {len(coco_files)}")

        for item in coco_files:
            print(
                f"  {item['split']}: {item['path']}"
            )

        summary["coco_annotation_files"] = [
            {
                "path": item["path"],
                "split": item["split"],
            }
            for item in coco_files
        ]

        # 4. Validate categories, images and annotations

        print("\n[4/7] Validating COCO annotations...")

        class_counts = Counter()
        split_counts = Counter()
        annotation_issues = []
        image_records = []
        image_hashes = defaultdict(list)
        group_records = defaultdict(set)

        processed_image_count = 0
        resolved_image_count = 0
        missing_image_count = 0
        empty_image_count = 0
        annotation_count = 0

        category_reference = {}

        for coco in coco_files:

            split = coco["split"]
            data = coco["data"]

            categories = {
                category["id"]: category["name"]
                for category in data["categories"]
            }

            if not category_reference:
                category_reference = categories

            elif categories != category_reference:
                annotation_issues.append({
                    "split": split,
                    "item": coco["path"],
                    "issue": "Category definitions differ between splits",
                })

            images = {
                image["id"]: image
                for image in data["images"]
            }

            annotations_by_image = defaultdict(list)

            for annotation in data["annotations"]:
                annotations_by_image[annotation["image_id"]].append(annotation)

            split_counts[f"{split}_images"] += len(images)
            split_counts[f"{split}_annotations"] += len(data["annotations"])

            annotation_count += len(data["annotations"])

            for image_id, image_info in images.items():

                processed_image_count += 1

                filename = image_info["file_name"]
                archive_path = find_image_path(filename, image_index)

                annotations = annotations_by_image.get(image_id, [])

                if not annotations:
                    empty_image_count += 1

                if archive_path is None:

                    missing_image_count += 1

                    annotation_issues.append({
                        "split": split,
                        "item": filename,
                        "issue": "Image file not found or ambiguous in ZIP",
                    })

                    continue

                resolved_image_count += 1

                image_bytes = archive.read(archive_path)

                image_hash = hashlib.sha256(image_bytes).hexdigest()

                image_hashes[image_hash].append({
                    "split": split,
                    "filename": filename,
                })

                try:
                    with Image.open(BytesIO(image_bytes)) as img:
                        actual_width, actual_height = img.size
                        image_format = img.format

                except Exception as exc:

                    annotation_issues.append({
                        "split": split,
                        "item": filename,
                        "issue": f"Image cannot be opened: {exc}",
                    })

                    continue

                expected_width = image_info.get("width")
                expected_height = image_info.get("height")

                if (
                    expected_width != actual_width
                    or expected_height != actual_height
                ):
                    annotation_issues.append({
                        "split": split,
                        "item": filename,
                        "issue": (
                            "COCO dimensions do not match actual image "
                            f"({expected_width}x{expected_height} vs "
                            f"{actual_width}x{actual_height})"
                        ),
                    })

                group = get_batch_side_group(filename)

                if group:
                    group_records[split].add(group)

                image_records.append({
                    "split": split,
                    "filename": filename,
                    "archive_path": archive_path,
                    "width": actual_width,
                    "height": actual_height,
                    "format": image_format,
                    "annotation_count": len(annotations),
                    "batch_side_group": group,
                    "sha256": image_hash,
                })

                # Validate each bounding box.
                for annotation in annotations:

                    category_id = annotation["category_id"]
                    category_name = categories.get(category_id, "UNKNOWN")

                    class_counts[(split, category_name)] += 1

                    bbox = annotation.get("bbox", [])

                    if len(bbox) != 4:

                        annotation_issues.append({
                            "split": split,
                            "item": filename,
                            "issue": "Bounding box does not contain four values",
                        })

                        continue

                    x, y, width, height = bbox

                    if width <= 0 or height <= 0:

                        annotation_issues.append({
                            "split": split,
                            "item": filename,
                            "issue": f"Degenerate bounding box: {bbox}",
                        })

                    if (
                        x < 0
                        or y < 0
                        or x + width > actual_width + 1e-6
                        or y + height > actual_height + 1e-6
                    ):

                        annotation_issues.append({
                            "split": split,
                            "item": filename,
                            "issue": f"Out-of-bounds bounding box: {bbox}",
                        })

                    if category_id not in categories:

                        annotation_issues.append({
                            "split": split,
                            "item": filename,
                            "issue": f"Unknown category ID: {category_id}",
                        })

        # 5. Class distribution

        class_rows = []

        for (split, category), count in sorted(
            class_counts.items()
        ):
            class_rows.append({
                "split": split,
                "category": category,
                "annotation_count": count,
            })

        write_csv(class_rows, REPORT_DIR / "class_distribution.csv")

        # 6. Duplicate and group leakage checks

        print("\n[5/7] Checking duplicate images and group overlap...")

        duplicate_rows = []

        for image_hash, records in image_hashes.items():

            splits = sorted({
                record["split"]
                for record in records
            })

            if len(records) > 1:

                duplicate_rows.append({
                    "sha256": image_hash,
                    "occurrences": len(records),
                    "splits": ", ".join(splits),
                    "filenames": ", ".join(
                        record["filename"]
                        for record in records
                    ),
                    "cross_split_duplicate": len(splits) > 1,
                })

        write_csv(duplicate_rows, REPORT_DIR / "duplicate_images.csv")

        split_names = ["train", "validation", "test"]

        group_overlap_rows = []

        for i, first_split in enumerate(split_names):

            for second_split in split_names[i + 1:]:

                overlap = (
                    group_records[first_split]
                    & group_records[second_split]
                )

                group_overlap_rows.append({
                    "split_1": first_split,
                    "split_2": second_split,
                    "groups_split_1": len(group_records[first_split]),
                    "groups_split_2": len(group_records[second_split]),
                    "overlapping_groups": len(overlap),
                    "overlap_examples": ", ".join(
                        sorted(overlap)[:10]
                    ),
                })

        write_csv(group_overlap_rows, REPORT_DIR / "split_group_overlap.csv")

        # 7. Save reports and summary

        print("\n[6/7] Saving audit reports...")

        write_csv(annotation_issues, REPORT_DIR / "annotation_validation.csv")

        write_csv(image_records, REPORT_DIR / "image_audit.csv")

        summary.update({
            "categories": category_reference,
            "category_count": len(category_reference),
            "coco_image_count": processed_image_count,
            "resolved_image_count": resolved_image_count,
            "missing_image_count": missing_image_count,
            "empty_image_count": empty_image_count,
            "coco_annotation_count": annotation_count,
            "annotation_issue_count": len(annotation_issues),
            "duplicate_image_groups": len(duplicate_rows),
            "cross_split_duplicate_groups": sum(
                row["cross_split_duplicate"]
                for row in duplicate_rows
            ),
            "split_counts": dict(split_counts),
            "batch_side_groups_by_split": {
                split: len(group_records[split])
                for split in split_names
            },
            "group_overlap": group_overlap_rows,
            "class_distribution": {
                f"{split}/{category}": count
                for (split, category), count in class_counts.items()
            },
        })

        with open(
            REPORT_DIR / "audit_summary.json",
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                summary,
                file,
                indent=4,
            )

        print("\n[7/7] Audit completed.")

    print("\n" + "=" * 65)
    print("AUDIT SUMMARY")
    print("=" * 65)

    print(f"COCO images: {processed_image_count:,}")
    print(f"Resolved images: {resolved_image_count:,}")
    print(f"Missing images: {missing_image_count:,}")
    print(f"Annotations: {annotation_count:,}")
    print(f"Empty images: {empty_image_count:,}")
    print(f"Categories: {len(category_reference)}")
    print(f"Annotation issues: {len(annotation_issues):,}")
    print(f"Duplicate image groups: {len(duplicate_rows):,}")

    print(f"\nReports saved to:\n{REPORT_DIR}")

    print("\nAudit finished successfully.")


if __name__ == "__main__":
    main()