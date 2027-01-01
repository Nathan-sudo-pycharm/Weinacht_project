import numpy as np
from utils.dataset_utils import TRAIN_DIR, load_fashion_mnist_dir


def main():
    X_train, T_train, _ = load_fashion_mnist_dir(TRAIN_DIR)

    for c in range(10):
        X_c = X_train[T_train == c]
        means = []
        maxs = []
        zeros = []
        ones = []

        for img in X_c:
            means.append(img.mean())
            maxs.append(img.max())
            zeros.append((img == 0.0).sum())
            ones.append((img == 1.0).sum())

        p5, p50, p95 = np.percentile(maxs, [5, 50, 95])
        print(
            f"c{c} (n={len(X_c):4d}) | mean={np.mean(means):.3f} | "
            f"max p5/p50/p95={p5:.2f}/{p50:.2f}/{p95:.2f} | "
            f"zeros={np.mean(zeros):5.1f} | ones={np.mean(ones):4.1f}"
        )


if __name__ == "__main__":
    main()