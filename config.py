"""
Central configuration for the Alzheimer's Disease Detection project.
All paths, model, and training hyperparameters are defined here so that
train.py, app.py, and the utils/ modules stay in sync.
"""

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
TRAIN_DIR = os.path.join(DATASET_DIR, "train")
VAL_DIR = os.path.join(DATASET_DIR, "validation")
TEST_DIR = os.path.join(DATASET_DIR, "test")

# Class order MUST match the alphabetical folder order used by Keras'
# image_dataset_from_directory / ImageDataGenerator (flow_from_directory
# sorts class subfolders alphabetically).
CLASS_NAMES = [
    "MildDemented",
    "ModerateDemented",
    "NonDemented",
    "VeryMildDemented",
]
NUM_CLASSES = len(CLASS_NAMES)

# Human-friendly labels + short clinical notes shown in the UI
CLASS_INFO = {
    "NonDemented": {
        "label": "Non-Demented",
        "severity": 0,
        "description": "No significant signs of Alzheimer's-related structural "
                        "changes were detected in this MRI scan.",
    },
    "VeryMildDemented": {
        "label": "Very Mild Demented",
        "severity": 1,
        "description": "Subtle early structural changes consistent with the "
                        "very mild / early stage of Alzheimer's disease.",
    },
    "MildDemented": {
        "label": "Mild Demented",
        "severity": 2,
        "description": "Moderate structural changes consistent with the mild "
                        "stage of Alzheimer's disease.",
    },
    "ModerateDemented": {
        "label": "Moderate Demented",
        "severity": 3,
        "description": "Pronounced structural changes consistent with the "
                        "moderate stage of Alzheimer's disease.",
    },
}

# ---------------------------------------------------------------------------
# Image / model parameters
# ---------------------------------------------------------------------------
IMG_SIZE = (224, 224)          # required by EfficientNetB0
IMG_CHANNELS = 3
INPUT_SHAPE = (IMG_SIZE[0], IMG_SIZE[1], IMG_CHANNELS)

BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 1e-4
VALIDATION_SPLIT = 0.2
RANDOM_SEED = 42

# Data augmentation
AUGMENTATION = {
    "rotation_range": 20,
    "zoom_range": 0.2,
    "width_shift_range": 0.1,
    "height_shift_range": 0.1,
    "horizontal_flip": True,
    "brightness_range": [0.8, 1.2],
}

# ---------------------------------------------------------------------------
# Model artifacts
# ---------------------------------------------------------------------------
MODELS_DIR = os.path.join(BASE_DIR, "models")
CNN_MODEL_PATH = os.path.join(MODELS_DIR, "cnn_model.keras")
EFFICIENTNET_MODEL_PATH = os.path.join(MODELS_DIR, "efficientnet_model.keras")
LABELS_PATH = os.path.join(MODELS_DIR, "labels.json")
METRICS_PATH = os.path.join(MODELS_DIR, "metrics.json")

# Which saved model the Flask app should load at startup.
# "auto" -> prefer EfficientNet if present, else fall back to the CNN.
ACTIVE_MODEL = os.environ.get("ACTIVE_MODEL", "auto")

# Name of the last conv layer for each architecture (used by Grad-CAM)
GRADCAM_LAYER_NAME = {
    "cnn": "conv2d_last",
    "efficientnet": "top_conv",
}

# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------
STATIC_DIR = os.path.join(BASE_DIR, "static")
UPLOAD_FOLDER = os.path.join(STATIC_DIR, "uploads")
HEATMAP_FOLDER = os.path.join(STATIC_DIR, "heatmaps")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
MAX_CONTENT_LENGTH = 10 * 1024 * 1024  # 10 MB, per documentation

SECRET_KEY = os.environ.get("SECRET_KEY", "dev-secret-key-change-in-production")
