import numpy as np
import matplotlib.pyplot as plt
from utils.dataset_utils import TRAIN_DIR, load_fashion_mnist_dir


def main():
    X_train, T_train, _ = load_fashion_mnist_dir(TRAIN_DIR)

    # Collect original dataset indices for Class 0
    c0_indices = np.where(T_train == 0)[0]

    # Pick 25 reproducible samples from Class 0
    rng = np.random.default_rng(42)
    chosen = rng.choice(c0_indices, size=25, replace=False)

    fig, axes = plt.subplots(5, 5, figsize=(9, 9))

    for i in range(25):
        idx = int(chosen[i])
        img = X_train[idx]
        mean_val = img.mean()

        row = i // 5
        col = i % 5
        ax = axes[row, col]
        ax.imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_title(f"#{idx} m={mean_val:.2f}", fontsize=8)
        ax.axis("off")

    plt.suptitle("Class 0 Samples (TRAIN_DIR)")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()