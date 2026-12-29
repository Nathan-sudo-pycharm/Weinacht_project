import os
import numpy as np
import matplotlib.pyplot as plt

def main():
    raw= np.load("data/npz/fashion_mnist_train_raw.npz")
    X, T= raw["X"], raw["T"]
    clean= np.load("data/npz/fashion_mnist_train_clean.npz")
    keep_mask=clean["keep_mask"]


    splits= np.load("splits/train_val_split.npz")
    print("Split Keys:", list(splits.keys()))
    for k in splits.keys():
        arr= splits[k]
        print(f"{k}: Shape = {arr.shape}, dtype={arr.dtype}, min={arr.min()}, max={arr.max()}")

        print(
        f"Clean keep_mask total kept: {int(keep_mask.sum())}/{len(keep_mask)} "
        f"| c0 kept: {int(keep_mask[T == 0].sum())}/6000"
    )
    # Boolean mask for Class 0
    X0 = X[T == 0]
    print(f"Class 0 count: {len(X0)}, overall mean: {X0.mean():.4f}") #Gives us a clean view of the 6000 Class 0 images without mutating X, and verifies whether overall brightness is around 0.1915

    # Row-by-row stats across all 6,000 Class 0 images
    row_mean = X0.mean(axis=(0, 2))   #tells us which rows are bright vs. abnormally dark.
    row_ones = (X0 == 1.0).sum(axis=(0, 2)) / len(X0)   #Avg'd per img, pinpoints exact rows where the pure-white 1.0 bar sits (and its thickness)
    row_zeros = (X0 == 0.0).sum(axis=(0, 2)) / len(X0)   #Avg'd per img, shows whether low brightness comes from blanked/blacked-out 0.0 pixels rather than just a white bar.

    print("\nrow | mean   | avg_ones (==1.0) | avg_zeros (==0.0)")
    for r in range(28):
        print(f"{r:3d} | {row_mean[r]:.4f} | {row_ones[r]:16.2f} | {row_zeros[r]:17.2f}")

    # Checking min, max, and std across the full train_raw set is a fast test for grainy "electrical" noise or stray artifacts sitting on the borders.
    corners = {
        "top_left (0,0)": X[:, 0, 0],
        "top_right (0,27)": X[:, 0, 27],
        "bottom_left (27,0)": X[:, 27, 0],
        "bottom_right (27,27)": X[:, 27, 27],
    }
    print("\nCorner static check (train_raw):")
    for name, c in corners.items():
        print(f"  {name:20s}: min={c.min():.4f}, max={c.max():.4f}, std={c.std():.4f}")

    # Plot 6 random Class 0 images
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(X0), size=6, replace=False)
    fig, axes = plt.subplots(2, 3, figsize=(9, 6))
    for ax, idx in zip(axes.flat, sample_idx):
        img = X0[idx]
        ax.imshow(img, cmap="gray", vmin=0.0, vmax=1.0)    #prevents Matplotlib from auto-stretching contrast, so that we can see true brightness/ darkness.
        ax.set_title(f"c0 #{idx} | mean={img.mean():.3f}", fontsize=9)
        ax.axis("off")

    os.makedirs("plots", exist_ok=True)
    plt.tight_layout()
    plt.savefig("plots/part_a_class0_samples.png", dpi=150)    #preserves visual evidence for reference. 
    plt.show()


if __name__ == "__main__":
    main()