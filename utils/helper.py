"""Small shared helpers: logging setup and secure filename generation."""

import logging
import os
import time
import uuid

from werkzeug.utils import secure_filename

import config


def setup_logger(name="alzheimer_app"):
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger  # avoid duplicate handlers on reload

    logger.setLevel(logging.INFO)
    log_dir = os.path.join(config.BASE_DIR, "logs")
    os.makedirs(log_dir, exist_ok=True)

    file_handler = logging.FileHandler(os.path.join(log_dir, "app.log"))
    stream_handler = logging.StreamHandler()

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    file_handler.setFormatter(fmt)
    stream_handler.setFormatter(fmt)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def unique_secure_filename(original_filename):
    """Generate a collision-free, path-traversal-safe filename."""
    safe_name = secure_filename(original_filename) or "upload"
    name, ext = os.path.splitext(safe_name)
    unique_suffix = uuid.uuid4().hex[:8]
    timestamp = int(time.time())
    return f"{name}_{timestamp}_{unique_suffix}{ext}"
