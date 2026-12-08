from pathlib import Path


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[3]

ROI_DATASET_DIR = PROJECT_ROOT / "data" / "processed" / "roi_dataset"

MODEL_DIR = PROJECT_ROOT / "models" / "mobilenet_v2"

REPORT_DIR = PROJECT_ROOT / "reports" / "experiments" / "mobilenet_v2"


# Dataset configuration
PADDING = "padding_25"

IMAGE_SIZE = 224

BATCH_SIZE = 16

NUM_CLASSES = 8

CLASS_NAMES = [
    "copper_burr",
    "missing_copper",
    "mouse_bite",
    "open",
    "scratch",
    "short",
    "spurious_copper",
    "stain",
]


# Training configuration
EPOCHS = 20

LEARNING_RATE = 0.001

WEIGHT_DECAY = 0.0001

EARLY_STOPPING_PATIENCE = 5

RANDOM_SEED = 42


# Device configuration
DEVICE = "cpu"