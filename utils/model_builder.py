"""
Model architectures.

Two models are implemented, matching Chapter 5 of the project
documentation:
  1. build_cnn_model()          -> a custom CNN trained from scratch
  2. build_efficientnet_model() -> EfficientNetB0 transfer learning model

Both models end with a Conv2D layer that is explicitly named so that
Grad-CAM (utils/gradcam.py) can reliably locate the last convolutional
feature map regardless of Keras' auto-naming.
"""

from tensorflow import keras
from tensorflow.keras import layers

import config


def build_cnn_model(input_shape=config.INPUT_SHAPE, num_classes=config.NUM_CLASSES,
                     bn_momentum=0.6):
    """Custom CNN: Conv-ReLU-Pool blocks -> Dense -> Dropout -> Softmax.

    Note: bn_momentum defaults to 0.6 (rather than Keras' default 0.99) so
    BatchNorm's moving statistics converge within relatively few steps —
    important for small/quick training runs (e.g. the bundled demo model).
    If you train on the full real dataset for 30+ epochs, feel free to
    raise this back towards 0.9-0.99 for slightly smoother statistics.
    """
    inputs = keras.Input(shape=input_shape, name="input_image")

    x = layers.Conv2D(32, (3, 3), padding="same", activation="relu")(inputs)
    x = layers.BatchNormalization(momentum=bn_momentum)(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu")(x)
    x = layers.BatchNormalization(momentum=bn_momentum)(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu")(x)
    x = layers.BatchNormalization(momentum=bn_momentum)(x)
    x = layers.MaxPooling2D((2, 2))(x)

    # Final conv block — named so Grad-CAM can target it directly.
    x = layers.Conv2D(256, (3, 3), padding="same", activation="relu",
                       name="conv2d_last")(x)
    x = layers.BatchNormalization(momentum=bn_momentum)(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = keras.Model(inputs, outputs, name="custom_cnn")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_efficientnet_model(input_shape=config.INPUT_SHAPE,
                              num_classes=config.NUM_CLASSES,
                              fine_tune_at=None):
    """
    EfficientNetB0 transfer-learning model.

    The ImageNet-pretrained base is loaded with its classification head
    removed, its layers are frozen, and a small custom head is added on
    top (Chapter 5.12). Set `fine_tune_at` (an integer layer index) to
    unfreeze the top layers of the base model for fine-tuning.
    """
    base_model = keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=input_shape,
    )
    base_model.trainable = False

    if fine_tune_at is not None:
        base_model.trainable = True
        for layer in base_model.layers[:fine_tune_at]:
            layer.trainable = False

    inputs = keras.Input(shape=input_shape, name="input_image")
    # EfficientNet expects 0-255 range inputs and does its own rescaling
    # internally via keras.applications.efficientnet.preprocess_input-style
    # normalization built into the layer, but since our pipeline already
    # normalizes to [0, 1], we scale back up to keep behaviour consistent.
    x = layers.Rescaling(255.0)(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D(name="top_conv_pool")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = keras.Model(inputs, outputs, name="efficientnet_b0_transfer")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def get_last_conv_layer_name(model):
    """Best-effort lookup of the last Conv2D layer in a model (fallback for
    Grad-CAM when the model wasn't built with the expected named layer)."""
    for layer in reversed(model.layers):
        if isinstance(layer, layers.Conv2D):
            return layer.name
        # EfficientNetB0 is nested as a sub-model when loaded this way
        if hasattr(layer, "layers"):
            for sub_layer in reversed(layer.layers):
                if isinstance(sub_layer, layers.Conv2D):
                    return sub_layer.name
    raise ValueError("No Conv2D layer found in model for Grad-CAM.")
