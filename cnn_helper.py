import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf


def build_cnn():
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28, 1)),
        tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPool2D(2),
        tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPool2D(2),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(100, activation="relu"),
        tf.keras.layers.Dense(10, activation="softmax"),
    ])


def evaluate_test_mode(weights_path="cnn_repaired.weights.h5", plot_path="plots/test_confusion_matrix.png"):
    test = np.load("data/npz/fashion_mnist_test.npz")
    X_test = test["X"].astype(np.float32)
    if X_test.max() > 1.0:
        X_test /= 255.0
    X_test_nhwc = X_test[..., None]
    y_test = test["T"].astype(np.int64)

    model = build_cnn()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.load_weights(weights_path)

    test_loss, test_acc = model.evaluate(X_test_nhwc, y_test, batch_size=256, verbose=0)
    probs = model.predict(X_test_nhwc, batch_size=256, verbose=0)
    pred = probs.argmax(axis=1)

    cm = np.bincount(y_test * 10 + pred, minlength=100).reshape(10, 10)
    tp = np.diag(cm).astype(np.float64)
    rec = tp / np.maximum(cm.sum(axis=1), 1)
    prec = tp / np.maximum(cm.sum(axis=0), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)

    print(f"Test loss: {test_loss:.4f} | Test accuracy: {test_acc:.4f} | Macro-F1: {f1.mean():.4f}")
    for c in range(10):
        print(f"Class {c}: precision={prec[c]:.4f}, recall={rec[c]:.4f}, f1={f1[c]:.4f}")

    os.makedirs(os.path.dirname(plot_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Held-Out Test Confusion Matrix (Unweighted CNN)")
    for r in range(10):
        for col in range(10):
            ax.text(col, r, str(cm[r, col]), ha="center", va="center", fontsize=7, color="black")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"Saved confusion matrix -> {plot_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["test"], default="test")
    parser.add_argument("--weights", default="cnn_repaired.weights.h5")
    args = parser.parse_args()
    if args.mode == "test":
        evaluate_test_mode(weights_path=args.weights)