"""
Training script for the Alzheimer's Disease Detection project.

Trains the custom CNN and/or the EfficientNetB0 transfer-learning model
on the dataset stored in dataset/train, dataset/validation, dataset/test
(see README.md for how to obtain the real MRI dataset), evaluates both,
and saves the best-performing model plus its label map to models/.

Usage:
    python train.py --model cnn
    python train.py --model efficientnet
    python train.py --model both            (default; picks the best one)
    python train.py --model both --epochs 5 --quick   (fast smoke test)
"""

import argparse
import collections
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.preprocessing.image import ImageDataGenerator

import config
from utils.model_builder import build_cnn_model, build_efficientnet_model

REPORTS_DIR = os.path.join(config.BASE_DIR, "reports")


def build_generators(batch_size=config.BATCH_SIZE, augment=True):
    """Build train/validation/test generators from dataset/ using the
    preprocessing + augmentation settings defined in config.py."""
    aug = config.AUGMENTATION

    if augment:
        train_datagen = ImageDataGenerator(
            rescale=1.0 / 255,
            rotation_range=aug["rotation_range"],
            zoom_range=aug["zoom_range"],
            width_shift_range=aug["width_shift_range"],
            height_shift_range=aug["height_shift_range"],
            horizontal_flip=aug["horizontal_flip"],
            brightness_range=aug["brightness_range"],
        )
    else:
        train_datagen = ImageDataGenerator(rescale=1.0 / 255)

    eval_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_gen = train_datagen.flow_from_directory(
        config.TRAIN_DIR,
        target_size=config.IMG_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=True,
        seed=config.RANDOM_SEED,
    )
    val_gen = eval_datagen.flow_from_directory(
        config.VAL_DIR,
        target_size=config.IMG_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,
    )
    test_gen = eval_datagen.flow_from_directory(
        config.TEST_DIR,
        target_size=config.IMG_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,
    )
    return train_gen, val_gen, test_gen


def get_callbacks(checkpoint_path, patience=5, initial_value_threshold=None):
    return [
        tf.keras.callbacks.ModelCheckpoint(
            checkpoint_path, monitor="val_accuracy", save_best_only=True,
            mode="max", verbose=1,
            initial_value_threshold=initial_value_threshold,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=patience, restore_best_weights=True,
            mode="max",
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7,
        ),
    ]


def evaluate_and_report(model, test_gen, class_names, model_name):
    os.makedirs(REPORTS_DIR, exist_ok=True)

    test_gen.reset()
    y_true = test_gen.classes
    y_pred_probs = model.predict(test_gen, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    report = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred)

    with open(os.path.join(REPORTS_DIR, f"{model_name}_classification_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix - {model_name}")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(os.path.join(REPORTS_DIR, f"{model_name}_confusion_matrix.png"))
    plt.close(fig)

    accuracy = report["accuracy"]
    print(f"[{model_name}] Test accuracy: {accuracy:.4f}")
    return accuracy


def plot_history(history, model_name):
    os.makedirs(REPORTS_DIR, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history.history["accuracy"], label="train")
    axes[0].plot(history.history["val_accuracy"], label="val")
    axes[0].set_title("Accuracy")
    axes[0].legend()
    axes[1].plot(history.history["loss"], label="train")
    axes[1].plot(history.history["val_loss"], label="val")
    axes[1].set_title("Loss")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(REPORTS_DIR, f"{model_name}_training_history.png"))
    plt.close(fig)


def train_one(kind, epochs, batch_size, augment=True, resume=False):
    train_gen, val_gen, test_gen = build_generators(batch_size=batch_size, augment=augment)
    class_indices = train_gen.class_indices  # {class_name: index}
    class_names = [name for name, _ in sorted(class_indices.items(), key=lambda kv: kv[1])]

    checkpoint_path = (
        config.CNN_MODEL_PATH if kind == "cnn" else config.EFFICIENTNET_MODEL_PATH
    )
    os.makedirs(config.MODELS_DIR, exist_ok=True)

    initial_value_threshold = None
    if resume and os.path.exists(checkpoint_path):
        print(f"[{kind}] Resuming training from existing checkpoint: {checkpoint_path}")
        model = tf.keras.models.load_model(checkpoint_path)
        # Don't let this session overwrite a better checkpoint from a
        # previous session with a worse one — only save if we beat it.
        _, prior_val_accuracy = model.evaluate(val_gen, verbose=0)
        initial_value_threshold = prior_val_accuracy
        print(f"[{kind}] Prior checkpoint val_accuracy: {prior_val_accuracy:.4f} "
              f"(new checkpoints must beat this to be saved)")
    else:
        model = build_cnn_model() if kind == "cnn" else build_efficientnet_model()
    model.summary()

    # Class weighting: NonDemented (~3200 images) outnumbers ModerateDemented
    # (~64 images) by roughly 50x in this dataset. Without correcting for
    # this, the model can hit a deceptively high overall accuracy by mostly
    # ignoring the rare classes entirely (predicting them ~0% of the time).
    # Inverse-frequency weighting makes a mistake on a rare class cost as
    # much, in the loss, as many mistakes on the common class.
    class_counts = collections.Counter(train_gen.classes)
    total_samples = sum(class_counts.values())
    num_classes = len(class_counts)
    class_weight = {
        cls_idx: total_samples / (num_classes * count)
        for cls_idx, count in class_counts.items()
    }
    # Cap extreme weights: a very rare class (e.g. 44 images vs 2240) would
    # otherwise get a weight ~50x larger than a common class, which makes
    # training unstable instead of helping. Never let any weight exceed
    # 4x the smallest weight in this batch.
    min_weight = min(class_weight.values())
    max_allowed = min_weight * 4
    class_weight = {
        cls_idx: min(w, max_allowed)
        for cls_idx, w in class_weight.items()
    }
    print(f"[{kind}] Class weights (inverse frequency, capped at 4x min): {class_weight}")

    start = time.time()
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs,
        class_weight=class_weight,
        callbacks=get_callbacks(checkpoint_path,
                                 initial_value_threshold=initial_value_threshold),
        verbose=2,
    )
    elapsed = time.time() - start
    print(f"[{kind}] Training finished in {elapsed / 60:.1f} minutes")

    plot_history(history, kind)

    # ModelCheckpoint already saved the best epoch; reload it to evaluate.
    best_model = tf.keras.models.load_model(checkpoint_path)
    accuracy = evaluate_and_report(best_model, test_gen, class_names, kind)

    return checkpoint_path, class_names, accuracy


def main():
    parser = argparse.ArgumentParser(description="Train Alzheimer's detection models.")
    parser.add_argument("--model", choices=["cnn", "efficientnet", "both"], default="both")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--no-augment", action="store_true", help="disable data augmentation")
    parser.add_argument("--resume", action="store_true",
                         help="continue training from the existing saved checkpoint "
                              "instead of reinitializing the model (useful for "
                              "splitting a long training run across multiple sessions)")
    args = parser.parse_args()

    tf.random.set_seed(config.RANDOM_SEED)

    results = {}
    if args.model in ("cnn", "both"):
        path, class_names, acc = train_one(
            "cnn", args.epochs, args.batch_size, augment=not args.no_augment,
            resume=args.resume,
        )
        results["cnn"] = {"path": path, "accuracy": acc}

    if args.model in ("efficientnet", "both"):
        path, class_names, acc = train_one(
            "efficientnet", args.epochs, args.batch_size, augment=not args.no_augment,
            resume=args.resume,
        )
        results["efficientnet"] = {"path": path, "accuracy": acc}

    # Persist the label map (alphabetical order, matches flow_from_directory)
    _, _, test_gen = build_generators(batch_size=1, augment=False)
    class_indices = test_gen.class_indices
    class_names = [name for name, _ in sorted(class_indices.items(), key=lambda kv: kv[1])]
    with open(config.LABELS_PATH, "w") as f:
        json.dump({"class_names": class_names}, f, indent=2)

    with open(config.METRICS_PATH, "w") as f:
        json.dump(results, f, indent=2)

    print("\n=== Training summary ===")
    for kind, info in results.items():
        print(f"{kind}: accuracy={info['accuracy']:.4f} -> {info['path']}")
    print(f"Label map saved to {config.LABELS_PATH}")


if __name__ == "__main__":
    main()
