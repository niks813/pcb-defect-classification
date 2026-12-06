from pathlib import Path
import re


def detect_split(annotation_path):
    """
    Identify the dataset split from a COCO annotation file path.

    Returns:
        'train', 'validation', 'test', or 'unknown'.
    """
    path = Path(annotation_path)

    path_parts = [
        part.lower()
        for part in path.parts
    ]

    path_parts.append(path.stem.lower())

    for part in path_parts:
        if part in {"train", "training"}:
            return "train"

        if part in {"val", "valid", "validation"}:
            return "validation"

        if part in {"test", "testing"}:
            return "test"

    return "unknown"


def get_batch_side_group(filename):
    """
    Extract the batch-side group from a PCB image filename.

    Example:
        6194_b_017.jpg -> 6194_b
        6194_t_038.jpg -> 6194_t

    Returns:
        Group identifier, or None if the filename does not match.
    """
    stem = Path(filename).stem

    match = re.match(r"^(.+_[bt])_\d+$", stem, flags=re.IGNORECASE)

    if match:
        return match.group(1).lower()

    return None