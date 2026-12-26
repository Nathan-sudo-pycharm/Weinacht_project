import os
import time
import numpy as np
import matplotlib.pyplot as plt

folder_path = os.path.join("data", "extracted", "fashion_mnist")
items = sorted(os.listdir(folder_path))

start = time.time()
X = np.empty((len(items), 28, 28), dtype=np.float32)
weird_shapes = []

for i, fname in enumerate(items):
    full_path = os.path.join(folder_path, fname)
    img = np.asarray(plt.imread(full_path))

    if img.ndim == 3:
        weird_shapes.append((fname, img.shape))
        img = img[:, :, 0]

    if img.shape != (28, 28):
        raise ValueError(f"Unexpected shape for {fname}: {img.shape}")

    X[i] = img.astype(np.float32, copy=False)

elapsed = time.time() - start
print("Shape:", X.shape, "Dtype:", X.dtype)
print("Min:", X.min(), "Max:", X.max())
print(f"RAM (X): {X.nbytes / (1024**2):.2f} MB | Elapsed: {elapsed:.2f}s")
print("3D images seen:", len(weird_shapes), weird_shapes[:10])

T = np.zeros(len(items), dtype=np.int64)
for i, fname in enumerate(items):
    label_str = fname.split("-", 1)[0]
    T[i] = int(label_str)

T_onehot = np.eye(10, dtype=np.float32)[T]

n_samples, height, width = X.shape
print(f"Samples: {n_samples}, Height: {height}, Width: {width}")
print(f"X dtype: {X.dtype} | min: {X.min()} | max: {X.max()}")
print(f"T shape: {T.shape} | dtype: {T.dtype} | min: {T.min()} | max: {T.max()}")
print(f"T_onehot shape: {T_onehot.shape} | dtype: {T_onehot.dtype}")

counts = np.bincount(T, minlength=10)
for cls_id, count in enumerate(counts):
    print(f"Class {cls_id}: {count}")