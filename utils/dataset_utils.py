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