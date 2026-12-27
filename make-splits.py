from pathlib import Path
import numpy as np
from utils.dataset_utils import TRAIN_DIR, load_fashion_mnist_dir


def make_stratified_split(labels, val_ratio=0.2, seed=42, exclude_indices=None):
    """Return deterministic stratified train and validation index arrays."""
    rng = np.random.default_rng(seed)   # reproducible shuffling within every class
    excluded = set(exclude_indices or [])   # optional quarantine set (e.g., {535})

    train_parts = []
    val_parts = []

    num_classes = int(labels.max()) + 1

    for class_id in range(num_classes):
        class_idx = np.where(labels == class_id)[0]   # all row indices for this class

        if excluded:
            keep_mask = np.array([int(i) not in excluded for i in class_idx], dtype=bool)
            class_idx = class_idx[keep_mask]   # drop quarantined rows before splitting

        shuffled = rng.permutation(class_idx)   # shuffle only inside this class
        n_total = len(shuffled)
        n_val = int(round(n_total * val_ratio))

        # Keep at least 1 validation sample if a tiny class has >= 2 rows
        if val_ratio > 0.0 and n_total >= 2 and n_val == 0:
            n_val = 1

        val_parts.append(shuffled[:n_val])
        train_parts.append(shuffled[n_val:])

    train_idx = np.sort(np.concatenate(train_parts))   # sort for clean, deterministic disk indexing
    val_idx = np.sort(np.concatenate(val_parts))
    return train_idx, val_idx


def print_split_summary(labels, train_idx, val_idx):
    """Verify exact class counts and confirm zero overlap between train and val."""
    overlap = np.intersect1d(train_idx, val_idx)
    assert len(overlap) == 0, f"Leakage detected: {len(overlap)} overlapping indices"

    print(f"Train rows: {len(train_idx)} | Val rows: {len(val_idx)}")
    print("Class | Train | Val")
    print("------+-------+------")

    for class_id in range(10):
        tr_c = int((labels[train_idx] == class_id).sum())
        va_c = int((labels[val_idx] == class_id).sum())
        print(f"  {class_id}   | {tr_c:5d} | {va_c:4d}")


def main():
    _, T_train, _ = load_fashion_mnist_dir(TRAIN_DIR)   # labels only; no need to duplicate image arrays

    quarantine = [535]   # confirmed Class 0 horizontal white bar from Day 4 audit
    train_idx, val_idx = make_stratified_split(
        T_train,
        val_ratio=0.2,
        seed=42,
        exclude_indices=quarantine,
    )

    print_split_summary(T_train, train_idx, val_idx)

    out_dir = Path("splits")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "train_val_split.npz"

    np.savez(
        out_path,
        train_idx=train_idx,
        val_idx=val_idx,
        quarantine_idx=np.array(quarantine, dtype=np.int64),
        val_ratio=np.float32(0.2),
        seed=np.int64(42),
    )   # save indices + metadata so every experiment uses the exact same split
    print(f"Saved split manifest to {out_path}")


if __name__ == "__main__":
    main()