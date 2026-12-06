from collections import defaultdict
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif", ".jfif"}


def build_image_index(archive):
    """
    Build an index of image filenames and their archive paths.

    Returns:
        Dictionary mapping each image basename to its archive paths.
    """
    image_index = defaultdict(list)

    for info in archive.infolist():
        if info.is_dir():
            continue

        if Path(info.filename).suffix.lower() in IMAGE_EXTENSIONS:
            image_index[Path(info.filename).name].append(info.filename)

    return image_index


def find_image_path(file_name, image_index):
    """
    Resolve a COCO image filename to its path inside the ZIP archive.

    Returns:
        Matching archive path, or None if no unambiguous match exists.
    """
    normalized = file_name.replace("\\", "/").lstrip("./")

    matches = image_index.get(Path(normalized).name, [])

    for archive_path in matches:
        candidate = archive_path.replace("\\", "/")

        if candidate == normalized or candidate.endswith("/" + normalized):
            return archive_path

    if len(matches) == 1:
        return matches[0]

    return None