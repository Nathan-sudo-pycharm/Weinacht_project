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


def _to_unit_float32(X):
    """Return a float32 copy of X scaled to [0, 1] if stored in [0, 255]."""
    X_f = np.asarray(X, dtype=np.float32).copy()
    if X_f.size > 0 and X_f.max() > 1.0:
        X_f /= 255.0
    return X_f


def detect_white_bar_rows(X, ones_threshold=27, row_mean_threshold=0.95):
    """Return boolean mask (N, H) marking horizontal white-bar rows per image."""
    X_f = _to_unit_float32(X)
    n, h, _ = X_f.shape
    bar_rows = np.zeros((n, h), dtype=bool)

    for i in range(n):
        img = X_f[i]
        row_ones = (img >= 0.999).sum(axis=1)
        row_means = img.mean(axis=1)
        bar_rows[i] = (row_ones >= ones_threshold) & (row_means >= row_mean_threshold)

    return bar_rows


def detect_white_bar_mask(X, ones_threshold=27, row_mean_threshold=0.95):
    """Return keep_mask (False for images with >=1 white bar) for split alignment."""
    bar_rows = detect_white_bar_rows(
        X,
        ones_threshold=ones_threshold,
        row_mean_threshold=row_mean_threshold,
    )
    return ~bar_rows.any(axis=1)


def repair_white_bar_rows(X, ones_threshold=27, row_mean_threshold=0.95):
    """Interpolate detected white-bar rows from nearest clean neighbor rows."""
    X_rep = _to_unit_float32(X)
    bar_rows = detect_white_bar_rows(
        X_rep,
        ones_threshold=ones_threshold,
        row_mean_threshold=row_mean_threshold,
    )
    repaired_img_mask = bar_rows.any(axis=1)

    n, h, _ = X_rep.shape
    for i in range(n):
        bad_set = set(np.flatnonzero(bar_rows[i]))
        if not bad_set:
            continue

        for r in sorted(bad_set):
            prev_r = r - 1
            while prev_r >= 0 and prev_r in bad_set:
                prev_r -= 1

            next_r = r + 1
            while next_r < h and next_r in bad_set:
                next_r += 1

            if prev_r >= 0 and next_r < h:
                X_rep[i, r, :] = 0.5 * (X_rep[i, prev_r, :] + X_rep[i, next_r, :])
            elif prev_r >= 0:
                X_rep[i, r, :] = X_rep[i, prev_r, :]
            elif next_r < h:
                X_rep[i, r, :] = X_rep[i, next_r, :]
            else:
                X_rep[i, r, :] = 0.0

    return X_rep, bar_rows, repaired_img_mask


def compute_class_scale_factors(
    X,
    T,
    bar_rows=None,
    sample_indices=None,
    percentile=99.0,
    ratio_threshold=0.70,
    max_scale=3.0,
):
    """Compute generic per-class brightness multipliers from training data only."""
    X_f = _to_unit_float32(X)
    T = np.asarray(T, dtype=np.int64)

    if sample_indices is not None:
        idx = np.asarray(sample_indices, dtype=np.int64)
        X_ref = X_f[idx]
        T_ref = T[idx]
        bars_ref = bar_rows[idx] if bar_rows is not None else None
    else:
        X_ref = X_f
        T_ref = T
        bars_ref = bar_rows

    classes = np.unique(T_ref)
    p_by_class = {}

    for c in classes:
        mask = T_ref == c
        imgs = X_ref[mask]
        if bars_ref is not None:
            valid_rows = ~bars_ref[mask]
            vals = imgs[valid_rows] if valid_rows.any() else imgs
        else:
            vals = imgs
        p_by_class[int(c)] = float(np.percentile(vals, percentile))

    ref_p = float(np.median(list(p_by_class.values())))
    scales = {}

    for c, p_val in p_by_class.items():
        if ref_p > 0 and p_val > 0 and (p_val / ref_p) < ratio_threshold:
            scales[c] = float(min(ref_p / p_val, max_scale))
        else:
            scales[c] = 1.0

    return scales, p_by_class, ref_p


def repair_dataset(
    X,
    T=None,
    fix_bars=True,
    fix_dim_classes=True,
    fit_indices=None,
    ones_threshold=27,
    row_mean_threshold=0.95,
    percentile=99.0,
    ratio_threshold=0.70,
):
    """Apply generic white-bar repair and optional train-fitted class scaling."""
    X_out = _to_unit_float32(X)
    bar_rows = np.zeros(X_out.shape[:2], dtype=bool)
    bar_img_mask = np.zeros(len(X_out), dtype=bool)

    if fix_bars:
        X_out, bar_rows, bar_img_mask = repair_white_bar_rows(
            X_out,
            ones_threshold=ones_threshold,
            row_mean_threshold=row_mean_threshold,
        )

    scales = {}
    scaled_img_mask = np.zeros(len(X_out), dtype=bool)

    if fix_dim_classes and T is not None:
        T_arr = np.asarray(T, dtype=np.int64)
        scales, p_by_class, ref_p = compute_class_scale_factors(
            X_out,
            T_arr,
            bar_rows=bar_rows,
            sample_indices=fit_indices,
            percentile=percentile,
            ratio_threshold=ratio_threshold,
        )
        for c, factor in scales.items():
            if factor != 1.0:
                c_mask = T_arr == c
                X_out[c_mask] = np.clip(X_out[c_mask] * factor, 0.0, 1.0)
                scaled_img_mask[c_mask] = True
    else:
        p_by_class, ref_p = {}, None

    report = {
        "keep_mask": ~bar_img_mask,
        "bar_rows": bar_rows,
        "bar_repaired_mask": bar_img_mask,
        "scaled_mask": scaled_img_mask,
        "repaired_mask": bar_img_mask | scaled_img_mask,
        "class_scales": scales,
        "class_p99_after_bars": p_by_class,
        "ref_p99": ref_p,
    }
    return X_out, report