import os
import sys
import time
import numpy as np
from utils.dataset_utils import (
    TRAIN_DIR,
    TEST_DIR,
    load_fashion_mnist_dir,
    repair_dataset,
)

SPLIT_PATH = os.path.join("splits", "train_val_split.npz")


def parse_mode(argv):
    # I read the last CLI argument so 0 = raw train and 1 = cleaned train.
    if len(argv) < 2:
        raise ValueError("Pass 0 (raw train) or 1 (cleaned train) as the last argument.")
    mode_str = argv[-1]
    if mode_str not in ("0", "1"):
        raise ValueError(f"Expected mode 0 or 1, got: {mode_str}")
    return int(mode_str)


def load_fit_indices(split_path=SPLIT_PATH):
    """Return train_idx from the saved split so scaling fits on train only."""
    if os.path.exists(split_path):
        splits = np.load(split_path)
        if "train_idx" in splits:
            return splits["train_idx"]
    return None


def main():
    mode = parse_mode(sys.argv)
    os.makedirs("data/npz", exist_ok=True)

    # 1. Export the untouched test set first (no cleaning rules applied).
    test_out = os.path.join("data", "npz", "fashion_mnist_test.npz")
    if not os.path.exists(test_out):
        start = time.time()
        X_test, T_test, _ = load_fashion_mnist_dir(TEST_DIR)
        X_test = X_test.astype(np.float32, copy=False)
        T_test = T_test.astype(np.int64, copy=False)
        T_test_onehot = np.eye(10, dtype=np.float32)[T_test]
        np.savez(test_out, X=X_test, T=T_test, T_onehot=T_test_onehot)
        print(f"Saved {test_out} in {time.time() - start:.2f}s")

    # 2. Load training images via the shared helper so PNG/shape guards stay consistent.
    start = time.time()
    X_train, T_train, _ = load_fashion_mnist_dir(TRAIN_DIR)
    X_train = X_train.astype(np.float32, copy=False)
    T_train = T_train.astype(np.int64, copy=False)
    T_onehot = np.eye(10, dtype=np.float32)[T_train]
    elapsed = time.time() - start

    print("Shape:", X_train.shape, "Dtype:", X_train.dtype)
    print("Min:", X_train.min(), "Max:", X_train.max())
    print(f"RAM (X): {X_train.nbytes / (1024**2):.2f} MB | Elapsed: {elapsed:.2f}s")

    counts = np.bincount(T_train, minlength=10)
    for cls_id, count in enumerate(counts):
        print(f"Class {cls_id}: {count}")

    # 3. Export either raw train (mode 0) or generically repaired train (mode 1).
    if mode == 0:
        train_out = os.path.join("data", "npz", "fashion_mnist_train_raw.npz")
        np.savez(train_out, X=X_train, T=T_train, T_onehot=T_onehot)
        print(f"Saved raw train -> {train_out}")
    else:
        fit_idx = load_fit_indices()
        X_clean, report = repair_dataset(
            X_train,
            T=T_train,
            fix_bars=True,
            fix_dim_classes=True,
            fit_indices=fit_idx,
        )
        keep_mask = report["keep_mask"]
        bar_repaired_mask = report["bar_repaired_mask"]
        scaled_mask = report["scaled_mask"]
        repaired_mask = report["repaired_mask"]

        train_out = os.path.join("data", "npz", "fashion_mnist_train_clean.npz")
        np.savez(
            train_out,
            X=X_clean,
            T=T_train,
            T_onehot=T_onehot,
            keep_mask=keep_mask,
            bar_repaired_mask=bar_repaired_mask,
            scaled_mask=scaled_mask,
            repaired_mask=repaired_mask,
        )
        print(
            f"Saved cleaned train -> {train_out} "
            f"(bar_repaired={int(bar_repaired_mask.sum())}, "
            f"scaled={int(scaled_mask.sum())}, "
            f"total_repaired={int(repaired_mask.sum())}/{len(repaired_mask)})"
        )
        print("Class scales (train-fitted):", report["class_scales"])


if __name__ == "__main__":
    main()