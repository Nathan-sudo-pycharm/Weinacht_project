import numpy as np

raw = np.load("data/npz/fashion_mnist_train_raw.npz")
X, T = raw["X"], raw["T"]

# Normalize to [0, 1] only if stored as uint8 [0, 255]
X_f = X.astype(np.float32)
if X_f.max() > 1.0:
    X_f /= 255.0

rows_keep = [r for r in range(28) if r != 3]
pcts = [50, 90, 95, 99, 100]

for c in [0, 6, 2]:
    sub = X_f[T == c][:, rows_keep, :]
    p_vals = np.percentile(sub, pcts)
    print(
        f"Class {c} (n={len(sub)}): min={sub.min():.4f}, max={sub.max():.4f}, "
        f"mean={sub.mean():.4f}, std={sub.std():.4f}, "
        f"p50/90/95/99/100={[round(float(v), 4) for v in p_vals]}"
    )

splits = np.load("splits/train_val_split.npz")
print("Split keys:", list(splits.files))
for k in splits.files:
    arr = splits[k]
    print(f"  {k}: shape={arr.shape}, dtype={arr.dtype}")