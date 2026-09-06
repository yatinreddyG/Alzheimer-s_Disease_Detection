"""
Grad-CAM (Gradient-weighted Class Activation Mapping).

Implements the Explainable AI module described in Chapter 5 / 4.9 of the
project documentation. Given a trained classification model and a
preprocessed input image, produces:
  - a raw activation heatmap
  - a heatmap overlaid on the original MRI image (saved to disk)
"""

import os
import uuid

import numpy as np
import cv2
import tensorflow as tf
from tensorflow import keras

import config


def _find_conv_layer(model, preferred_name=None):
    """Locate the target Conv2D layer, searching one level into nested
    sub-models (e.g. EfficientNetB0 embedded as a layer). Returns
    (conv_layer, parent_submodel_or_None) — parent is set when the layer
    lives inside a nested keras.Model (e.g. the EfficientNetB0 backbone)
    rather than directly on `model`."""
    if preferred_name:
        try:
            return model.get_layer(preferred_name), None
        except ValueError:
            pass

    for layer in reversed(model.layers):
        if isinstance(layer, keras.layers.Conv2D):
            return layer, None

    # Search one level into nested models (EfficientNetB0 base)
    for layer in reversed(model.layers):
        if isinstance(layer, keras.Model):
            for sub_layer in reversed(layer.layers):
                if isinstance(sub_layer, keras.layers.Conv2D):
                    return sub_layer, layer
    raise ValueError(
        "Could not automatically locate a Conv2D layer for Grad-CAM. "
        "Set config.GRADCAM_LAYER_NAME explicitly."
    )


def make_gradcam_heatmap(img_batch, model, layer_name=None, pred_index=None):
    """
    Compute the Grad-CAM heatmap for a single preprocessed image batch.

    Args:
        img_batch: 1xHxWx3 float32 array (already normalized to [0, 1])
        model: trained keras.Model
        layer_name: name of the conv layer to explain (optional)
        pred_index: class index to explain; defaults to the predicted class

    Returns:
        heatmap: HxW float32 array in [0, 1]
        predicted_index: int
        probabilities: 1D array of class probabilities
    """
    conv_layer, parent = _find_conv_layer(model, layer_name)

    if parent is None:
        # Simple case: the conv layer is a direct layer of `model`, so a
        # single Model tying model.inputs -> [conv output, final output]
        # is a valid sub-graph of the same functional graph.
        grad_model = keras.Model(
            inputs=model.inputs,
            outputs=[conv_layer.output, model.output],
        )

        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_batch, training=False)
            probabilities = predictions[0].numpy()
            if pred_index is None:
                pred_index = int(tf.argmax(predictions[0]))
            class_channel = predictions[:, pred_index]

        grads = tape.gradient(class_channel, conv_outputs)
    else:
        # The conv layer lives inside a nested sub-model (e.g. EfficientNetB0
        # embedded as a single layer). In Keras 3, a tensor from a nested
        # functional model's own graph can't be wired directly into a new
        # Model built from the outer model's inputs — that raises
        # "Output with path `0` is not connected to `inputs`". Instead,
        # build a small grad-model *for the nested sub-model only*
        # (its own inputs -> [conv output, its own output]), then replay
        # the outer model's layers in order, calling into that sub-model
        # in place of the plain nested-model call — all inside one
        # GradientTape so gradients flow through both graphs.
        sub_grad_model = keras.Model(
            inputs=parent.inputs,
            outputs=[conv_layer.output, parent.output],
        )

        with tf.GradientTape() as tape:
            x = img_batch
            conv_outputs = None
            for layer in model.layers:
                if isinstance(layer, keras.layers.InputLayer):
                    continue
                if layer is parent:
                    conv_outputs, x = sub_grad_model(x, training=False)
                else:
                    x = layer(x, training=False)
            predictions = x
            probabilities = predictions[0].numpy()
            if pred_index is None:
                pred_index = int(tf.argmax(predictions[0]))
            class_channel = predictions[:, pred_index]

        grads = tape.gradient(class_channel, conv_outputs)

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy(), pred_index, probabilities


def overlay_heatmap(original_rgb, heatmap, alpha=0.45):
    """Resize the heatmap to the original image size and blend it in."""
    heatmap_resized = cv2.resize(heatmap, (original_rgb.shape[1], original_rgb.shape[0]))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    overlay = (heatmap_color.astype("float32") * alpha
               + original_rgb.astype("float32") * (1 - alpha))
    overlay = np.clip(overlay, 0, 255).astype("uint8")
    return overlay


def save_gradcam_outputs(original_rgb, heatmap, output_dir=config.HEATMAP_FOLDER):
    """Save both the raw heatmap and the overlay image, return their filenames."""
    os.makedirs(output_dir, exist_ok=True)
    uid = uuid.uuid4().hex[:10]

    heatmap_uint8 = np.uint8(255 * cv2.resize(
        heatmap, (original_rgb.shape[1], original_rgb.shape[0])
    ))
    heatmap_color_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_filename = f"heatmap_{uid}.png"
    cv2.imwrite(os.path.join(output_dir, heatmap_filename), heatmap_color_bgr)

    overlay_rgb = overlay_heatmap(original_rgb, heatmap)
    overlay_filename = f"overlay_{uid}.png"
    cv2.imwrite(
        os.path.join(output_dir, overlay_filename),
        cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR),
    )

    return heatmap_filename, overlay_filename
