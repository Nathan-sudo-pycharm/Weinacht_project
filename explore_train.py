import numpy as np
import matplotlib.pyplot as plt
from utils.dataset_utils import TRAIN_DIR, load_fashion_mnist_dir


def plot_class_samples(X_train, T_train, seed=42):
    rng = np.random.default_rng(seed)   #NumPy's modern random-number generator more info in the Day4.md
    fig, axes = plt.subplots(2, 5, figsize=(10, 4.5))   #fig is the whole cavas  axes is a 2×5 NumPy array of subplot boxes (10 slots total).
    #figsize=(10, 4.5) sets width × height in inches, gotta tweak this if titles feel cramped.

    for class_id in range(10):
        matching_indices = np.where(T_train == class_id)[0] #pulls out the 1D array of row indices for that class.
        #T_train == class_id makes a boolean mask (True where the label matches).
        chosen_idx = rng.choice(matching_indices)

        ax = axes.flat[class_id]
        ax.imshow(X_train[chosen_idx], cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_title(f"Class {class_id} (#{chosen_idx})")
        ax.axis("off")

    plt.tight_layout()
    plt.show()


def main():
    X_train, T_train, items = load_fashion_mnist_dir(TRAIN_DIR)
    print("Loaded:", X_train.shape, X_train.dtype, "items:", len(items))
    plot_class_samples(X_train, T_train)
    plot_class_grid(X_train, T_train, class_id=5, count=25, ncols=5)

    metrics = compute_image_metrics(X_train)   # crunch all 54.2k per-image stats once up front

    for class_id in range(10):
        class_mask = T_train == class_id   # boolean filter for just this class
        class_mean = metrics["full_mean"][class_mask].mean()   # average brightness of this class
        print(f"Class {class_id} mean pixel: {class_mean:.4f}")

    metric_names = [
        "full_mean",
        "std",
        "zero_count",
        "one_count",
        "border_mean",
        "border_diff",
    ]   # keys returned by compute_image_metrics

    for name in metric_names:
        plot_metric_extremes(X_train, T_train, metrics, name, k=10, ncols=5)   # show bottom/top 10 for each metric


def plot_class_grid(X_train, T_train, class_id=5, count=25, ncols=5, seed=42):
    rng = np.random.default_rng(seed)   # same seed trick so the sandal grid stays repeatable
    matching_indices = np.where(T_train == class_id)[0]   # all indices for the target class (200 for class 5)

    sample_count = min(count, len(matching_indices))   # clamp so we never ask for more images than exist
    chosen_indices = rng.choice(matching_indices, size=sample_count, replace=False)   # pick distinct samples, no dupes in the grid

    nrows = int(np.ceil(sample_count / ncols))   # round up rows so leftover images still fit
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.0, nrows * 2.2))
    axes_1d = np.atleast_1d(axes).ravel()   # flatten even 1-row/1-col grids so indexing stays uniform

    for i in range(len(axes_1d)):
        ax = axes_1d[i]

        if i < sample_count:
            idx = chosen_indices[i]
            ax.imshow(X_train[idx], cmap="gray", vmin=0.0, vmax=1.0)   # lock 0..1 scale so dark sandals aren't fake-boosted
            ax.set_title(f"#{idx}", fontsize=9)
        else:
            ax.set_visible(False)   # hide unused trailing slots in partial grids

        ax.axis("off")

    fig.suptitle(f"Class {class_id} sample ({sample_count}/{len(matching_indices)})")
    plt.tight_layout(rect=[0, 0, 1, 0.96])   # leave breathing room under suptitle so top labels don't clip
    plt.show()


def compute_image_metrics(X):
    """Compute per-image summary stats for an (N, 28, 28) float32 array."""
    full_mean = X.mean(axis=(1, 2)) #Tells NumPy to collapse height and width for each image while keeping axis 0 (54,200), so every metric is a 1D array of length N.
    std = X.std(axis=(1, 2))   # low std = flat/low-contrast images, high std = punchy contrast or harsh artifacts
    zero_count = (X == 0.0).sum(axis=(1, 2)) #Creates True/False arrays,  .sum(axis=(1, 2)) counts True pixels per image
    one_count = (X == 1.0).sum(axis=(1, 2))   # tracks clipped pure-white pixels per image

    # Outer 1-pixel border mask (top, bottom, left, right edges)
    border_mask = np.ones((28, 28), dtype=bool)
    border_mask[1:-1, 1:-1] = False   # carve out the interior so only the 1px frame stays True
    border_mean = X[:, border_mask].mean(axis=1)   # average pixel value along that outer frame
    border_diff = border_mean - full_mean   # positive = bright edges/frames, negative = bright center over dark border

    metrics = {
        "full_mean": full_mean,
        "std": std,
        "zero_count": zero_count,
        "one_count": one_count,
        "border_mean": border_mean,
        "border_diff": border_diff,
    }   # bundle arrays by name so printing and plotting extremes stays readable
    return metrics


def plot_metric_extremes(X, T, metrics, metric_name, k=10, ncols=5):
    """Plot the lowest k and highest k images for a given per-image metric."""
    values = metrics[metric_name]   # 1D array of length N for this metric
    order = np.argsort(values)   # indices sorted smallest -> largest

    low_idx = order[:k]   # lowest k images
    high_idx = order[-k:][::-1]   # highest k images, reversed so #1 extreme is first

    combined_idx = np.concatenate([low_idx, high_idx])   # 2*k indices for one grid
    combined_tags = []

    for idx in low_idx:
        tag = f"LOW #{idx}\n{values[idx]:.3f} (c{T[idx]})"
        combined_tags.append(tag)

    for idx in high_idx:
        tag = f"HIGH #{idx}\n{values[idx]:.3f} (c{T[idx]})"
        combined_tags.append(tag)

    total = len(combined_idx)
    nrows = int(np.ceil(total / ncols))   # round up so every image fits
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.1, nrows * 2.4))
    axes_1d = np.atleast_1d(axes).ravel()   # flatten axes so one index walks all tiles

    for i in range(len(axes_1d)):
        ax = axes_1d[i]

        if i < total:
            idx = combined_idx[i]
            ax.imshow(X[idx], cmap="gray", vmin=0.0, vmax=1.0)   # lock 0..1 so dark outliers stay honest
            ax.set_title(combined_tags[i], fontsize=8)
        else:
            ax.set_visible(False)   # hide leftover slots

        ax.axis("off")

    fig.suptitle(f"Extremes: {metric_name} (bottom {k} & top {k})")
    plt.tight_layout(rect=[0, 0, 1, 0.94])   # keep room under suptitle for 2-line titles
    plt.show()


if __name__ == "__main__":
    main()