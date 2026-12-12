from pathlib import Path

from torchvision import datasets, transforms


SUPPORTED_PADDING = {"padding_10", "padding_25"}

IMAGE_SIZE = 224

# ImageNet normalization values used by pretrained MobileNetV2.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def create_evaluation_transform(image_size=IMAGE_SIZE):
    """Create deterministic preprocessing for validation, testing and inference."""

    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD,
        ),
    ])


def create_datasets(
    roi_root,
    padding="padding_10",
    image_size=IMAGE_SIZE,
):
    """
    Load train, validation, and test ROI datasets.

    Expected directory structure:
        roi_root/
            padding_10/
                train/
                validation/
                test/
            padding_25/
                train/
                validation/
                test/
    """

    if padding not in SUPPORTED_PADDING:
        raise ValueError(
            f"Unsupported padding: {padding}. "
            f"Choose from {SUPPORTED_PADDING}."
        )

    padding_root = Path(roi_root) / padding

    # Augmentation is applied only during training.
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD,
        ),
    ])

    # Validation and test images remain unchanged.
    evaluation_transform = create_evaluation_transform(image_size)

    datasets_by_split = {
        "train": datasets.ImageFolder(
            root=padding_root / "train",
            transform=train_transform,
        ),
        "validation": datasets.ImageFolder(
            root=padding_root / "validation",
            transform=evaluation_transform,
        ),
        "test": datasets.ImageFolder(
            root=padding_root / "test",
            transform=evaluation_transform,
        ),
    }

    # Ensure all splits use exactly the same class mapping.
    expected_classes = datasets_by_split["train"].classes

    for split, dataset in datasets_by_split.items():
        if dataset.classes != expected_classes:
            raise ValueError(f"Class mismatch in {split} dataset.")

    return datasets_by_split