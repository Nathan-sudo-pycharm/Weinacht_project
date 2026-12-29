import numpy as np

''' Purpose of this test:
 Earlier, ones >= 20 and row_mean >= 0.70 caught Class 0 white bars, but also
 false-flagged 93 valid images in c6-c9 (wide bright sneakers and handbags).
 This script sweeps stricter thresholds on the cached .npz file to find the
 tightest setting that minimizes c1-c9 false positives while still catching
 Class 0's horizontal bar artifacts.'''

def detect_white_bar_mask(X, ones_threshold=26, row_mean_threshold=0.90):
    # Start optimistic: assume every image is clean until a row fails the check.
    keep_mask = np.ones(len(X), dtype=bool)

    # Compute row-level white-pixel counts and means across width (axis=2).
    row_ones = (X == 1.0).sum(axis=2)       # shape: (N, 28)
    row_means = X.mean(axis=2)             # shape: (N, 28)

    # Collapse across rows (axis=1): True if any single row crosses both thresholds.
    has_bar = ((row_ones >= ones_threshold) & (row_means >= row_mean_threshold)).any(axis=1)

    # Flip only the flagged indices via boolean indexing.
    keep_mask[has_bar] = False
    return keep_mask


def main():
    # Load cached raw training arrays so threshold sweeps stay fast.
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

        # Compare Class 0 detections against false positives in all other classes.
        c0_flag = int(((T == 0) & (~m)).sum())
        other_flag = int(((T != 0) & (~m)).sum())
        print(
            f"ones>={ones_t:2d}, mean>={mean_t:.2f} | "
            f"c0 flagged={c0_flag:4d}/6000 | c1-c9 flagged={other_flag:3d}/48200"
        )


if __name__ == "__main__":
    main()