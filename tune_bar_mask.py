import numpy as np


def detect_white_bar_mask(X, ones_threshold=26, row_mean_threshold=0.90):
    # I flag an image only if a row is nearly full-width pure white (1.0).
    keep_mask = np.ones(len(X), dtype=bool)
    row_ones = (X == 1.0).sum(axis=2)       # (N, 28)
    row_means = X.mean(axis=2)             # (N, 28)
    has_bar = ((row_ones >= ones_threshold) & (row_means >= row_mean_threshold)).any(axis=1)
    keep_mask[has_bar] = False
    return keep_mask


def main():
    d = np.load("data/npz/fashion_mnist_train_raw.npz")
    X, T = d["X"], d["T"]

    configs = [
        (24, 0.85),
        (25, 0.90),
        (26, 0.90),
        (27, 0.95),
        (28, 0.95),
    ]

    for ones_t, mean_t in configs:
        m = detect_white_bar_mask(X, ones_threshold=ones_t, row_mean_threshold=mean_t)
        c0_flag = int(((T == 0) & (~m)).sum())
        other_flag = int(((T != 0) & (~m)).sum())
        print(f"ones>={ones_t:2d}, mean>={mean_t:.2f} | c0 flagged={c0_flag:4d}/6000 | c1-c9 flagged={other_flag:3d}/48200")


if __name__ == "__main__":
    main()