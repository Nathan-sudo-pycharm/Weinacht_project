import numpy as np
import matplotlib.pyplot as plt
from utils.dataset_utils import TRAIN_DIR, load_fashion_mnist_dir


def main():
    X_train, T_train, _ = load_fashion_mnist_dir(TRAIN_DIR)
    indices = [535, 44340, 24992]

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))
    for i in range(3):
        idx = indices[i]
        img = X_train[idx]
        axes[i].imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
        axes[i].set_title(f"#{idx} (c{T_train[idx]}) m={img.mean():.2f}")
        axes[i].axis("off")

    plt.tight_layout()
    plt.show()

    # Row-wise stats for #535 to see what uniquely flags a horizontal white bar
    img_535 = X_train[535]
    for r in range(28):
        row = img_535[r]
        ones = int((row == 1.0).sum())
        print(f"row {r:02d} | mean={row.mean():.3f} | ones={ones:2d}")


if __name__ == "__main__":
    main()