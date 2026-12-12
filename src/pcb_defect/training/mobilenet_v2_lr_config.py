from pcb_defect.training import mobilenet_v2_config as baseline


# Project paths
PROJECT_ROOT = baseline.PROJECT_ROOT

ROI_DATASET_DIR = baseline.ROI_DATASET_DIR

MODEL_DIR = PROJECT_ROOT / "models" / "mobilenet_v2_lr_0005"

EXPERIMENT_DIR = PROJECT_ROOT / "reports" / "experiments" / "mobilenet_v2_lr_0005"

TRAINING_REPORT_DIR = EXPERIMENT_DIR / "training"


# Dataset configuration
PADDING = baseline.PADDING

IMAGE_SIZE = baseline.IMAGE_SIZE

BATCH_SIZE = baseline.BATCH_SIZE

NUM_CLASSES = baseline.NUM_CLASSES

CLASS_NAMES = baseline.CLASS_NAMES


# Training configuration
EPOCHS = 10

LEARNING_RATE = 0.0005

WEIGHT_DECAY = baseline.WEIGHT_DECAY

EARLY_STOPPING_PATIENCE = baseline.EARLY_STOPPING_PATIENCE

RANDOM_SEED = baseline.RANDOM_SEED


# Device configuration
DEVICE = baseline.DEVICE

NUM_THREADS = 4