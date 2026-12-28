import numpy as np
import matplotlib.pyplot as plt
from utils.dataset_utils import TRAIN_DIR, load_fashion_mnist_dir


def detect_white_bar_mask(X, ones_threshold=20, row_mean_threshold=0.70):
    """Return keep_mask (True = clean, False = horizontal white-bar artifact)."""
    n = len(X)
    keep_mask = np.ones(n, dtype=bool)

    for i in range(n):
        img = X[i]
        row_ones = (img == 1.0).sum(axis=1)
        row_means = img.mean(axis=1)

        has_bar = False
        for r in range(img.shape[0]):
            if row_ones[r] >= ones_threshold and row_means[r] >= row_mean_threshold:
                has_bar = True
                break

        if has_bar:
            keep_mask[i] = False

    return keep_mask


def main():
    X_train, T_train, _ = load_fashion_mnist_dir(TRAIN_DIR)

    # Never mutate X_train in place
    X_clean = X_train.copy()
    keep_mask = detect_white_bar_mask(X_clean)

    flagged_indices = np.where(~keep_mask)[0]
    print(f"Total flagged: {len(flagged_indices)} / {len(X_train)}")

    for c in range(10):
        c_mask = T_train == c
        c_flagged = int((c_mask & (~keep_mask)).sum())
        print(f"c{c}: flagged={c_flagged} / {int(c_mask.sum())}")

    # Plot up to 5 before/after pairs of flagged images
    sample_flagged = flagged_indices[:5]
    if len(sample_flagged) > 0:
        fig, axes = plt.subplots(len(sample_flagged), 2, figsize=(6, 2.4 * len(sample_flagged)))
        axes = np.atleast_2d(axes)
        for row_i, idx in enumerate(sample_flagged):
            axes[row_i, 0].imshow(X_train[idx], cmap="gray", vmin=0.0, vmax=1.0)
            axes[row_i, 0].set_title(f"Raw #{idx} (c{T_train[idx]})", fontsize=9)
            axes[row_i, 0].axis("off")

            axes[row_i, 1].imshow(X_clean[idx], cmap="gray", vmin=0.0, vmax=1.0)
            axes[row_i, 1].set_title(f"Clean copy keep={keep_mask[idx]}", fontsize=9)
            axes[row_i, 1].axis("off")

        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()