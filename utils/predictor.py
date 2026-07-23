"""
Prediction engine.

Loads the trained model once (cached at module/process level for fast
inference, per the performance optimization strategy in the docs) and
exposes a single `predict()` function used by the Flask routes.
"""

import json
import os
import time

import numpy as np
import tensorflow as tf

import config
from utils import gradcam
from utils.helper import setup_logger
from utils.preprocessing import preprocess_image

logger = setup_logger(__name__)

_model = None
_model_kind = None       # "cnn" or "efficientnet"
_class_names = None


def _resolve_model_path():
    choice = config.ACTIVE_MODEL
    if choice == "cnn":
        return config.CNN_MODEL_PATH, "cnn"
    if choice == "efficientnet":
        return config.EFFICIENTNET_MODEL_PATH, "efficientnet"

    # auto: prefer EfficientNet (higher accuracy per the docs' comparison),
    # fall back to the custom CNN.
    if os.path.exists(config.EFFICIENTNET_MODEL_PATH):
        return config.EFFICIENTNET_MODEL_PATH, "efficientnet"
    if os.path.exists(config.CNN_MODEL_PATH):
        return config.CNN_MODEL_PATH, "cnn"
    raise FileNotFoundError(
        "No trained model found in models/. Run train.py (or "
        "generate_demo_dataset.py + train.py) before starting the app."
    )


def load_model(force_reload=False):
    """Load (and cache) the active trained model + label map."""
    global _model, _model_kind, _class_names

    if _model is not None and not force_reload:
        return _model, _model_kind

    model_path, kind = _resolve_model_path()
    logger.info("Loading %s model from %s", kind, model_path)
    _model = tf.keras.models.load_model(model_path)
    _model_kind = kind

    if os.path.exists(config.LABELS_PATH):
        with open(config.LABELS_PATH) as f:
            _class_names = json.load(f)["class_names"]
    else:
        _class_names = config.CLASS_NAMES

    # Warm up the model graph so the first real request isn't slow.
    dummy = np.zeros((1, *config.IMG_SIZE, 3), dtype="float32")
    _model.predict(dummy, verbose=0)

    logger.info("Model loaded. Classes: %s", _class_names)
    return _model, _model_kind


def predict(path_or_bytes, generate_heatmap=True):
    """
    Run the full inference pipeline on one image.

    Returns a dict with the predicted class, confidence, per-class
    probabilities, timing, and (optionally) Grad-CAM filenames.
    """
    model, kind = load_model()
    start = time.time()

    original_rgb, batch = preprocess_image(path_or_bytes)

    layer_name = config.GRADCAM_LAYER_NAME.get(kind)

    if generate_heatmap:
        heatmap, pred_index, probabilities = gradcam.make_gradcam_heatmap(
            batch, model, layer_name=layer_name
        )
        heatmap_file, overlay_file = gradcam.save_gradcam_outputs(
            original_rgb, heatmap
        )
    else:
        probabilities = model.predict(batch, verbose=0)[0]
        pred_index = int(np.argmax(probabilities))
        heatmap_file, overlay_file = None, None

    elapsed = time.time() - start

    predicted_class = _class_names[pred_index]
    class_info = config.CLASS_INFO.get(predicted_class, {})

    probability_breakdown = [
        {
            "class_key": cname,
            "label": config.CLASS_INFO.get(cname, {}).get("label", cname),
            "probability": float(probabilities[i]),
        }
        for i, cname in enumerate(_class_names)
    ]
    probability_breakdown.sort(key=lambda x: x["probability"], reverse=True)

    result = {
        "predicted_class_key": predicted_class,
        "predicted_label": class_info.get("label", predicted_class),
        "description": class_info.get("description", ""),
        "severity": class_info.get("severity", 0),
        "confidence": float(probabilities[pred_index]) * 100.0,
        "probabilities": probability_breakdown,
        "processing_time_seconds": round(elapsed, 3),
        "model_used": kind,
        "heatmap_file": heatmap_file,
        "overlay_file": overlay_file,
    }

    logger.info(
        "Prediction: %s (%.2f%%) in %.3fs using %s model",
        result["predicted_label"], result["confidence"],
        elapsed, kind,
    )
    return result
