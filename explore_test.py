import numpy as np
import matplotlib.pyplot as plt
from utils.dataset_utils import TEST_DIR, load_fashion_mnist_dir
from explore_train import compute_image_metrics, plot_metric_extremes


def print_class_counts(T_test):
    """Print per-class sample counts so you can verify test balance vs. train."""
    for class_id in range(10):
        count = int((T_test == class_id).sum())   # count matching labels for this class
        print(f"Class {class_id} count: {count}")


def plot_test_samples(X_test, T_test, seed=42):
    rng = np.random.default_rng(seed)   # keep test spot-checks repeatable
    fig, axes = plt.subplots(2, 5, figsize=(10, 4.5))

    for class_id in range(10):
        matching_indices = np.where(T_test == class_id)[0]   # all test row indices for this class
        chosen_idx = rng.choice(matching_indices)   # pick one representative sample

        ax = axes.flat[class_id]
        ax.imshow(X_test[chosen_idx], cmap="gray", vmin=0.0, vmax=1.0)   # lock 0..1 scale across classes
        ax.set_title(f"Class {class_id} (#{chosen_idx})")
        ax.axis("off")

    plt.tight_layout()
    plt.show()


def main():
    X_test, T_test, items = load_fashion_mnist_dir(TEST_DIR)   # enforces .png filter and (28, 28) shape guard
    print("Loaded test:", X_test.shape, X_test.dtype, "items:", len(items))

    print_class_counts(T_test)   # check if class 5 is normal here or skewed like train
    plot_test_samples(X_test, T_test)

    metrics = compute_image_metrics(X_test)   # reuse vectorized metrics from explore_train.py

    for class_id in range(10):
        class_mask = T_test == class_id   # boolean filter for this class
        class_mean = metrics["full_mean"][class_mask].mean()   # compare test brightness against train
        print(f"Class {class_id} mean pixel: {class_mean:.4f}")

    fast_metrics = ["one_count", "border_diff"]   # quickest pass for bars, clipped whites, and frames

    for name in fast_metrics:
        plot_metric_extremes(X_test, T_test, metrics, name, k=10, ncols=5)   # inspect bottom/top 10 per metric


if __name__ == "__main__":
    main()