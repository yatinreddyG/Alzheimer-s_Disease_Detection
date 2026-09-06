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


def looks_like_mri(img_rgb):
    """
    Heuristic sanity check to catch obviously-wrong uploads (screenshots,
    diagrams, photos, memes, etc.) before running them through the CNN.

    The model was trained only on brain MRI slices and always returns a
    probability distribution over its four disease classes, no matter what
    it's given — there's no built-in "this isn't an MRI" option, so a random
    image still comes back with a confident-looking prediction. This adds
    two cheap signals real MRI slices share that typical non-MRI images
    don't:

    1. Low color saturation — MRI scans are grayscale (or near-grayscale)
       even when saved as a 3-channel JPG/PNG. Diagrams, screenshots, and
       photos are almost always much more saturated.
    2. A meaningful dark background — axial/sagittal MRI slices are shot
       on a black background around the skull. Documents, UI screenshots,
       and diagrams are overwhelmingly light/white background.

    This is a heuristic, not a learned classifier — it won't catch every
    non-MRI image (a dim grayscale photo could slip through), but it
    reliably rejects the common wrong uploads: screenshots, diagrams,
    color photos, etc. Raises ValueError (already handled by app.py's
    existing except ValueError -> flash message) if the image fails.
    """
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    mean_saturation = float(np.mean(hsv[:, :, 1]))

    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    dark_fraction = float(np.mean(gray < 40))

    if mean_saturation > 30:
        raise ValueError(
            "This doesn't look like a brain MRI scan — it has too much "
            "color for a grayscale MRI slice. Please upload a real MRI image."
        )

    if dark_fraction < 0.10:
        raise ValueError(
            "This doesn't look like a brain MRI scan — MRI slices have a "
            "mostly black background around the skull, and this image "
            "doesn't. Please upload a real MRI image."
        )


def preprocess_image(path_or_bytes, target_size=config.IMG_SIZE):
    """
    Full preprocessing pipeline used for single-image inference.

    Returns:
        original_rgb: HxWx3 uint8 RGB image resized to target_size (for display)
        batch: 1xHxWx3 float32 array normalized to [0, 1], ready for the model
    """
    img_rgb = read_image(path_or_bytes)
    looks_like_mri(img_rgb)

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
