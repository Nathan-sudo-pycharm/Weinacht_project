import os
import numpy as np
import matplotlib.pyplot as plt

EXTRACTED_DIR = os.path.join("data", "extracted")
TRAIN_DIR = os.path.join(EXTRACTED_DIR, "fashion_mnist")
TEST_DIR = os.path.join(EXTRACTED_DIR, "test_fashion_mnist")


def list_image_files(folder_path):
    """Return sorted PNG filenames in a directory (ignores subfolders)."""
    png_files = []

    for fname in os.listdir(folder_path):
        full_path = os.path.join(folder_path, fname)

        if not os.path.isfile(full_path):
            continue

        if not fname.lower().endswith(".png"):
            continue

        png_files.append(fname)

    png_files.sort()
    return png_files

def parse_label_from_filename(fname):
    """Parse leading '<label>-...' integer prefix from a filename."""
    return int(fname.split("-")[0])


def count_labels_from_dir(folder_path, num_classes=10):
    """Return (labels, counts, items) without decoding PNG pixel arrays."""
    items = list_image_files(folder_path)
    labels = np.array(
        [parse_label_from_filename(fname) for fname in items],
        dtype=np.int64,
    )
    counts = np.bincount(labels, minlength=num_classes)
    return labels, counts, items


def load_fashion_mnist_dir(folder_path):
    """Load grayscale 28x28 float32 images and int64 labels from a folder."""
    items = list_image_files(folder_path)
    X = np.empty((len(items), 28, 28), dtype=np.float32)
    T = np.zeros(len(items), dtype=np.int64)

    for i, fname in enumerate(items):
        T[i] = parse_label_from_filename(fname)
        img_path = os.path.join(folder_path, fname)
        img = plt.imread(img_path)

        if img.ndim == 3:
            img = img[:, :, 0]

        if img.shape != (28, 28):
            raise ValueError(f"Unexpected shape {img.shape} for file: {fname}")

        X[i] = img.astype(np.float32, copy=False)

    return X, T, items


def detect_white_bar_mask(X, ones_threshold=27, row_mean_threshold=0.95):
    # I build a boolean mask so quarantined images stay aligned with splits/train_val_split.npz.
    keep_mask = np.ones(len(X), dtype=bool)

    for i in range(len(X)):
        img = X[i]
        row_ones = (img == 1.0).sum(axis=1)
        row_means = img.mean(axis=1)

        # I flag any image that has at least one row matching a white horizontal bar.
        for r in range(img.shape[0]):
            if row_ones[r] >= ones_threshold and row_means[r] >= row_mean_threshold:
                keep_mask[i] = False
                break

    return keep_mask