import os

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

#Build 10x10  (true rows × pred cols) confusion matrix and computes overall accuracy, per-class recall, and macro-F1 [].
def compute_confusion_and_metrics(y_true, y_pred, num_classes=10):
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)

    recalls = []
    f1s = []
    for c in range(num_classes):
        tp = cm[c, c]
        fn = cm[c, :].sum() - tp
        fp = cm[:, c].sum() - tp

        if (tp + fn) > 0:
            recall = tp / (tp + fn)
        else:
            recall = 0.0
        if (tp + fp) > 0:
            precision = tp / (tp + fp)
        else:
            precision = 0.0
        if (precision + recall) > 0:
            f1 = (2 * precision * recall / (precision + recall))
        else:
            f1 = 0.0
        recalls.append(recall)
        f1s.append(f1)

    acc = np.trace(cm) / cm.sum()
    return cm, acc, np.array(recalls), float(np.mean(f1s))

#Reads the untouched raw .npz and fixed split indices so baseline metrics stay aligned with audits.
def main(lr=0.001, epochs=10, batch_size=128):
    raw = np.load("data/npz/fashion_mnist_train_raw.npz")
    X, T = raw["X"], raw["T"]

    splits = np.load("splits/train_val_split.npz")
    train_idx = splits["train_idx"]
    val_idx = splits["val_idx"]

    # Extracts train/val subsets and converts (N, 28, 28) into (N, 784) vectors without modifying X.
    X_tr = X[train_idx].reshape(-1, 784)
    X_val = X[val_idx].reshape(-1, 784)
    y_tr = T[train_idx]
    y_val = T[val_idx]

    #Creates the sequential MLP and pairs scalar integer labels T with sparse categorical cross-entropy.
    model = keras.Sequential([
        keras.Input(shape=(784,)),
        layers.Dense(100, activation="relu"),
        layers.Dense(100, activation="relu"),
        layers.Dense(10, activation="softmax"),
    ])

    #Fits for epochs, checks final validation loss/accuracy, predicts class probabilities, and picks the top class per image.
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=[keras.metrics.SparseCategoricalAccuracy(name="acc")],
    )

    history = model.fit(
        X_tr,
        y_tr,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        verbose=2,
    )

    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    probs = model.predict(X_val, batch_size=256, verbose=0)
    y_pred = np.argmax(probs, axis=1)

    #Computes the summary table, logs key recalls/macro-F1 to stdout, and saves the loss/accuracy plot.
    cm, cm_acc, recalls, macro_f1 = compute_confusion_and_metrics(y_val, y_pred)

    print(f"\nLR={lr} | val_loss={val_loss:.4f} | val_acc={val_acc:.4f} (cm_acc={cm_acc:.4f})")
    print(f"Class 0 recall: {recalls[0]:.4f} | Class 5 recall: {recalls[5]:.4f} | Macro-F1: {macro_f1:.4f}")
    print("Per-class recall:", np.round(recalls, 4))
    print("Confusion matrix (10x10):\n", cm)

    os.makedirs("output/plots", exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(history.history["loss"], label="train_loss")
    ax1.plot(history.history["val_loss"], label="val_loss")
    ax1.set_title("Loss")
    ax1.set_xlabel("Epoch")
    ax1.legend()

    ax2.plot(history.history["acc"], label="train_acc")
    ax2.plot(history.history["val_acc"], label="val_acc")
    ax2.set_title("Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.legend()

    plt.tight_layout()
    out_path = f"output/plots/dense_baseline_lr_{lr}.png"
    plt.savefig(out_path, dpi=150)
    print("Saved plot ->", out_path)

    # --- Shortcut proof: repair row 3 on validation images only (no retraining) ---
    X_val_img = X[val_idx].reshape(-1, 28, 28).astype(np.float32).copy()
    X_val_img[:, 3, :] = 0.5 * (X_val_img[:, 2, :] + X_val_img[:, 4, :])

    probs_repaired = model.predict(X_val_img.reshape(-1, 784), batch_size=256, verbose=0)
    y_pred_repaired = np.argmax(probs_repaired, axis=1)
    cm_rep, acc_rep, recalls_rep, f1_rep = compute_confusion_and_metrics(y_val, y_pred_repaired)

    print(f"\n[ROW-3 REPAIRED VAL] val_acc={acc_rep:.4f} | Macro-F1={f1_rep:.4f}")
    print(f"[ROW-3 REPAIRED VAL] Class 0 recall: {recalls[0]:.4f} -> {recalls_rep[0]:.4f}")
    print(f"[ROW-3 REPAIRED VAL] Class 0 predicted as: {np.bincount(y_pred_repaired[y_val == 0], minlength=10)}")


if __name__ == "__main__":
    main(lr=0.001, epochs=10, batch_size=128)
