import numpy as np

for path in [
    "data/npz/fashion_mnist_train_raw.npz",
    "data/npz/fashion_mnist_train_clean.npz",
    "data/npz/fashion_mnist_test.npz",
]:
    data = np.load(path)
    print("===", path, "===")
    print("keys:", list(data.keys()))
    for k in data.keys():
        arr = data[k]
        print(f"  {k}: shape={arr.shape}, dtype={arr.dtype}, min={arr.min()}, max={arr.max()}")