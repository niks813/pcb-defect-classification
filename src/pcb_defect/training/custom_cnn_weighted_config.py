from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[3]
ROI_DATASET_DIR = PROJECT_ROOT / "data" / "processed" / "roi_dataset"

# Model artifacts
MODEL_DIR = PROJECT_ROOT / "models" / "custom_cnn_weighted"

# Experiment reports
EXPERIMENT_DIR = PROJECT_ROOT / "reports" / "experiments" / "custom_cnn_weighted"
TRAINING_REPORT_DIR = EXPERIMENT_DIR / "training"

# Evaluation reports
EVALUATION_DIR = PROJECT_ROOT / "reports" / "evaluation" / "custom_cnn_weighted"
VALIDATION_REPORT_DIR = EVALUATION_DIR / "validation"
TEST_REPORT_DIR = EVALUATION_DIR / "test"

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

# Model configuration
DROPOUT = 0.0

# Training configuration
EPOCHS = 10
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
EARLY_STOPPING_PATIENCE = 5
RANDOM_SEED = 42

# Device configuration
DEVICE = "cpu"
NUM_THREADS = 4