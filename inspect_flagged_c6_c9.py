import numpy as np
import matplotlib.pyplot as plt

d = np.load("data/npz/fashion_mnist_train_clean.npz")
X, T, keep_mask = d["X"], d["T"], d["keep_mask"]

flagged_other = np.where((~keep_mask) & (T >= 6))[0]
print(f"Flagged in c6-c9: {len(flagged_other)}")

rng = np.random.default_rng(42)
chosen = rng.choice(flagged_other, size=min(10, len(flagged_other)), replace=False)

fig, axes = plt.subplots(2, 5, figsize=(11, 5))
for i, ax in enumerate(axes.flat):
    if i >= len(chosen):
        ax.axis("off")
        continue
    idx = int(chosen[i])
    img = X[idx]
    row_ones_max = int((img == 1.0).sum(axis=1).max())
    row_mean_max = float(img.mean(axis=1).max())
    ax.imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
    ax.set_title(f"#{idx} c{T[idx]} | 1s={row_ones_max} m={row_mean_max:.2f}", fontsize=8)
    ax.axis("off")

plt.tight_layout()
plt.show()