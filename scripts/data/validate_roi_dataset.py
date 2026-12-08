from pathlib import Path
from PIL import Image, UnidentifiedImageError

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

ROI_DIR = PROJECT_ROOT / "data" / "processed" / "roi_dataset"

PADDING_LEVELS = ["padding_10", "padding_25"]

EXPECTED_SPLITS = ["train", "validation", "test"]

MANIFEST_PATH = Path("metadata") / "roi_manifest.csv"


def validate_manifests():
    manifests = {}

    for padding in PADDING_LEVELS:

        manifest_path = ROI_DIR / padding / MANIFEST_PATH

        if not manifest_path.exists():
            raise FileNotFoundError(manifest_path)

        df = pd.read_csv(manifest_path)

        manifests[padding] = df

        print(f"\n{padding}")
        print(f"Total records: {len(df)}")

        print("\nClass distribution:")
        print(
            df.groupby(["split", "category"])
            .size()
            .unstack(fill_value=0)
        )

        print("\nSplit distribution:")
        print(df["split"].value_counts().sort_index())

        assert len(df) == 5931, "Unexpected manifest row count."

        duplicate_ids = df.duplicated(subset=["split", "annotation_id"])

        assert not duplicate_ids.any(), "Duplicate annotation IDs found within a split."

        assert set(df["split"]) == set(EXPECTED_SPLITS), "Unexpected dataset splits."

    # Both padding versions must contain identical annotations.
    columns = [
        "annotation_id",
        "image_id",
        "category",
        "split",
    ]

    first = manifests["padding_10"][columns].sort_values(
        ["split", "annotation_id", "image_id"]
    ).reset_index(drop=True)

    second = manifests["padding_25"][columns].sort_values(
        ["split", "annotation_id", "image_id"]
    ).reset_index(drop=True)

    assert first.equals(second), "Padding datasets do not contain identical annotations."

    print("\nSUCCESS: Manifest validation passed.")

    return manifests


def validate_image_files(manifests):
    """
    Validate all generated ROI image files.
    """

    total_checked = 0
    errors = []

    for padding, df in manifests.items():

        print(f"\nValidating images: {padding}")

        for row in df.itertuples(index=False):

            image_path = PROJECT_ROOT / row.crop_path

            if not image_path.exists():
                errors.append({
                    "padding": padding,
                    "path": row.crop_path,
                    "reason": "file_missing",
                })
                continue

            try:
                with Image.open(image_path) as image:

                    image.verify()

                with Image.open(image_path) as image:

                    if image.format != "JPEG":
                        raise ValueError("Not a JPEG image.")

                    if image.mode != "RGB":
                        raise ValueError("Image is not RGB.")

                    if image.width <= 0 or image.height <= 0:
                        raise ValueError("Invalid image dimensions.")

                total_checked += 1

            except (OSError, ValueError, UnidentifiedImageError) as error:

                errors.append({
                    "padding": padding,
                    "path": row.crop_path,
                    "reason": str(error),
                })

        print(f"Images successfully checked: {total_checked}")

    print("\nIMAGE VALIDATION SUMMARY")
    print(f"Total valid images: {total_checked}")
    print(f"Total errors: {len(errors)}")

    if errors:

        error_path = ROI_DIR / "metadata" / "image_validation_errors.csv"

        from pcb_defect.utils.reporting import write_csv

        write_csv(errors, error_path, columns=["padding", "path", "reason"])

        raise RuntimeError(f"Image validation failed. See: {error_path}")

    print("\nSUCCESS: All ROI image files are valid.")


if __name__ == "__main__":
    manifests = validate_manifests()
    validate_image_files(manifests)