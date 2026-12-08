import math


def calculate_padded_bbox(
    bbox,
    image_width,
    image_height,
    padding_ratio=0.25,
):
    """
    Calculate image crop coordinates for a padded bounding box.

    Returns:
        (x1, y1, x2, y2), or None if the box does not
        intersect the image.
    """

    if image_width <= 0 or image_height <= 0:
        raise ValueError("Image dimensions must be positive.")

    if padding_ratio < 0:
        raise ValueError("Padding ratio cannot be negative.")

    x, y, width, height = bbox

    if not all(math.isfinite(value) for value in bbox):
        return None

    if width <= 0 or height <= 0:
        return None

    # Original bounding box boundaries.
    right = x + width
    bottom = y + height

    # Clip the bounding box to the image boundaries.
    clipped_x1 = max(0, x)
    clipped_y1 = max(0, y)
    clipped_x2 = min(image_width, right)
    clipped_y2 = min(image_height, bottom)

    # Reject boxes that do not intersect the image.
    if clipped_x2 <= clipped_x1 or clipped_y2 <= clipped_y1:
        return None

    tight_x1 = max(0, math.floor(clipped_x1))
    tight_y1 = max(0, math.floor(clipped_y1))
    tight_x2 = min(image_width, math.ceil(clipped_x2))
    tight_y2 = min(image_height, math.ceil(clipped_y2))

    # Calculate padding using original bbox dimensions.
    pad_x = width * padding_ratio
    pad_y = height * padding_ratio

    x1 = max(0, math.floor(x - pad_x))
    y1 = max(0, math.floor(y - pad_y))
    x2 = min(image_width, math.ceil(right + pad_x))
    y2 = min(image_height, math.ceil(bottom + pad_y))

    # Ensure the padded crop contains the clipped tight box.
    x1 = min(x1, tight_x1)
    y1 = min(y1, tight_y1)
    x2 = max(x2, tight_x2)
    y2 = max(y2, tight_y2)

    return x1, y1, x2, y2