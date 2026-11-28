"""Train and compare Dense and CNN models on the Fashion-MNIST dataset."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")  # Save figures in headless environments (e.g. GitHub/servers).
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from tensorflow import keras
from tensorflow.keras import layers


CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


def set_seed(seed: int = 42) -> None:
    """Set Python, NumPy and TensorFlow random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def load_fashion_mnist() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load Fashion-MNIST and normalize pixel values to the [0, 1] range."""
    (x_train, y_train), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    return x_train, y_train, x_test, y_test


def build_dense_model() -> keras.Model:
    """Create a fully connected neural network (Dense)."""
    inputs = keras.Input(shape=(28, 28), name="image")
    x = layers.Flatten(name="flatten")(inputs)
    x = layers.Dense(512, activation="relu", name="dense_1")(x)
    x = layers.BatchNormalization(name="batch_norm_1")(x)
    x = layers.Dropout(0.30, name="dropout_1")(x)
    x = layers.Dense(256, activation="relu", name="dense_2")(x)
    x = layers.Dropout(0.30, name="dropout_2")(x)
    outputs = layers.Dense(10, activation="softmax", name="class_probabilities")(x)
    return keras.Model(inputs=inputs, outputs=outputs, name="FashionMNIST_Dense")


def build_cnn_model() -> keras.Model:
    """Create a convolutional neural network (CNN)."""
    inputs = keras.Input(shape=(28, 28, 1), name="image")

    x = layers.Conv2D(32, kernel_size=3, padding="same", activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(pool_size=2)(x)

    x = layers.Conv2D(64, kernel_size=3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(pool_size=2)(x)

    x = layers.Conv2D(128, kernel_size=3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.40)(x)
    outputs = layers.Dense(10, activation="softmax", name="class_probabilities")(x)
    return keras.Model(inputs=inputs, outputs=outputs, name="FashionMNIST_CNN")


def plot_training_history(history: keras.callbacks.History, output_path: Path, title: str) -> None:
    """Save accuracy and loss curves for one training run."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    axes[0].plot(history.history.get("accuracy", []), label="Training accuracy")
    axes[0].plot(history.history.get("val_accuracy", []), label="Validation accuracy")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(history.history.get("loss", []), label="Training loss")
    axes[1].plot(history.history.get("val_loss", []), label="Validation loss")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, output_path: Path, title: str) -> None:
    matrix = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(10, 8))
    display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=CLASS_NAMES)
    display.plot(ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False, values_format="d")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_sample_predictions(
    x_test: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: Path,
    title: str,
    number_of_images: int = 15,
) -> None:
    """Save a grid of test images with their true and predicted labels."""
    count = min(number_of_images, len(x_test))
    fig, axes = plt.subplots(3, 5, figsize=(12, 8))
    axes = axes.flatten()

    for index, ax in enumerate(axes):
        if index >= count:
            ax.axis("off")
            continue
        ax.imshow(x_test[index], cmap="gray")
        predicted_name = CLASS_NAMES[int(y_pred[index])]
        true_name = CLASS_NAMES[int(y_true[index])]
        color = "green" if y_pred[index] == y_true[index] else "red"
        ax.set_title(f"Pred: {predicted_name}\nTrue: {true_name}", color=color, fontsize=8)
        ax.axis("off")

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def train_one_model(
    model_name: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    epochs: int = 10,
    batch_size: int = 128,
    output_dir: str | Path = "outputs",
    seed: int = 42,
    verbose: int = 1,
) -> dict[str, Any]:
    """Train, evaluate and save artifacts for either the Dense or CNN model."""
    model_name = model_name.lower()
    if model_name not in {"dense", "cnn"}:
        raise ValueError("model_name must be either 'dense' or 'cnn'.")

    output_dir = Path(output_dir) / model_name
    output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)

    if model_name == "dense":
        model = build_dense_model()
        train_images, test_images = x_train, x_test
    else:
        model = build_cnn_model()
        train_images = np.expand_dims(x_train, axis=-1)
        test_images = np.expand_dims(x_test, axis=-1)

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True, verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1
        ),
    ]

    print(f"\n{'=' * 70}\nTraining {model_name.upper()} model\n{'=' * 70}")
    model.summary()
    history = model.fit(
        train_images,
        y_train,
        validation_split=0.1,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=verbose,
    )

    test_loss, test_accuracy = model.evaluate(test_images, y_test, verbose=0)
    probabilities = model.predict(test_images, batch_size=batch_size, verbose=0)
    predictions = np.argmax(probabilities, axis=1)

    report_text = classification_report(
        y_test,
        predictions,
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
    )
    report_dict = classification_report(
        y_test,
        predictions,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    model.save(output_dir / f"fashion_mnist_{model_name}.keras")
    (output_dir / "classification_report.txt").write_text(report_text, encoding="utf-8")
    (output_dir / "classification_report.json").write_text(
        json.dumps(report_dict, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    plot_training_history(history, output_dir / "training_curves.png", f"{model_name.upper()} training")
    plot_confusion_matrix(
        y_test, predictions, output_dir / "confusion_matrix.png", f"{model_name.upper()} confusion matrix"
    )
    plot_sample_predictions(
        x_test,
        y_test,
        predictions,
        output_dir / "sample_predictions.png",
        f"{model_name.upper()} predictions on test images",
    )

    metrics = {
        "model": model_name,
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "epochs_trained": len(history.history.get("loss", [])),
        "classification_report": report_dict,
        "artifacts_directory": str(output_dir),
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"\n{model_name.upper()} test accuracy: {test_accuracy:.4f}")
    print(report_text)
    return metrics


def plot_model_comparison(results: list[dict[str, Any]], output_path: Path) -> None:
    names = [item["model"].upper() for item in results]
    accuracies = [item["test_accuracy"] for item in results]
    losses = [item["test_loss"] for item in results]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(names, accuracies)
    axes[0].set_ylim(0, 1)
    axes[0].set_title("Test accuracy comparison")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(names, losses)
    axes[1].set_title("Test loss comparison")
    axes[1].set_ylabel("Loss")
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def run_project(
    models: tuple[str, ...] | list[str] = ("dense", "cnn"),
    epochs: int = 10,
    batch_size: int = 128,
    output_dir: str | Path = "outputs",
    seed: int = 42,
    verbose: int = 1,
) -> list[dict[str, Any]]:
    """Run requested experiments and save a combined comparison."""
    valid_models = {"dense", "cnn"}
    normalized_models = tuple(model.lower() for model in models)
    if not normalized_models or any(model not in valid_models for model in normalized_models):
        raise ValueError("models must contain 'dense', 'cnn', or both.")

    set_seed(seed)
    x_train, y_train, x_test, y_test = load_fashion_mnist()
    print(f"Training images: {x_train.shape}; Test images: {x_test.shape}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for model_name in normalized_models:
        result = train_one_model(
            model_name=model_name,
            x_train=x_train,
            y_train=y_train,
            x_test=x_test,
            y_test=y_test,
            epochs=epochs,
            batch_size=batch_size,
            output_dir=output_dir,
            seed=seed,
            verbose=verbose,
        )
        results.append(result)

    summary = [
        {
            "model": item["model"],
            "test_accuracy": item["test_accuracy"],
            "test_loss": item["test_loss"],
            "epochs_trained": item["epochs_trained"],
        }
        for item in results
    ]
    (output_dir / "comparison_results.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if len(results) > 1:
        plot_model_comparison(results, output_dir / "model_comparison.png")

    print("\nFinal comparison:")
    for item in summary:
        print(
            f"{item['model'].upper():>5} | accuracy={item['test_accuracy']:.4f} "
            f"| loss={item['test_loss']:.4f} | epochs={item['epochs_trained']}"
        )
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Classify Fashion-MNIST images using Dense and/or CNN models."
    )
    parser.add_argument(
        "--model",
        choices=("dense", "cnn", "both"),
        default="both",
        help="Which model(s) to train (default: both).",
    )
    parser.add_argument("--epochs", type=int, default=10, help="Maximum number of epochs (default: 10).")
    parser.add_argument("--batch-size", type=int, default=128, help="Training batch size (default: 128).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Directory for models and reports.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selected_models = ("dense", "cnn") if args.model == "both" else (args.model,)
    run_project(
        models=selected_models,
        epochs=args.epochs,
        batch_size=args.batch_size,
        output_dir=args.output_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
