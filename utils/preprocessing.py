"""
Image preprocessing utilities.

Implements the preprocessing pipeline described in the project
documentation (Chapter 4.13 / 5.9):
    Read -> Resize (224x224) -> Convert RGB -> Normalize [0,1] -> Tensor

OpenCV (cv2) is used for image I/O and validation (as documented), but the
actual resize is delegated to Pillow using the same 'nearest' interpolation
that Keras' ImageDataGenerator / load_img use internally during training
(train.py -> build_generators). Keeping the resize algorithm identical
between training and inference matters: different interpolation kernels
produce measurably different pixel values, which can shift predictions
for a CNN trained on one specific resizing pipeline.
"""

import io

import numpy as np
import cv2
from PIL import Image

import config


def read_image(path_or_bytes):
    """Read an image from a filesystem path or raw bytes into an RGB ndarray.

    OpenCV is used to validate/decode the raw bytes (catches corrupted or
    non-image files early with a clear error), then handed off as a
    standard RGB array.
    """
    if isinstance(path_or_bytes, (bytes, bytearray)):
        arr = np.frombuffer(path_or_bytes, dtype=np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    else:
        img_bgr = cv2.imread(str(path_or_bytes), cv2.IMREAD_COLOR)

    if img_bgr is None:
        raise ValueError("Could not decode image. The file may be corrupted "
                          "or is not a valid image.")
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def preprocess_image(path_or_bytes, target_size=config.IMG_SIZE):
    """
    Full preprocessing pipeline used for single-image inference.

    Returns:
        original_rgb: HxWx3 uint8 RGB image resized to target_size (for display)
        batch: 1xHxWx3 float32 array normalized to [0, 1], ready for the model
    """
    img_rgb = read_image(path_or_bytes)

    # Resize via Pillow (nearest-neighbor) to exactly match the training
    # pipeline's ImageDataGenerator/load_img behaviour.
    img_resized = np.array(
        Image.fromarray(img_rgb).resize(target_size, Image.NEAREST)
    )

    normalized = img_resized.astype("float32") / 255.0
    batch = np.expand_dims(normalized, axis=0)

    return img_resized, batch


def is_allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in config.ALLOWED_EXTENSIONS
    )
