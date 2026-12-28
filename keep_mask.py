import numpy as np

d = np.load("data/npz/fashion_mnist_train_clean.npz")
T, m = d["T"], d["keep_mask"]
for c in range(10):
    cm = T == c
    print(f"c{c}: kept {int((cm & m).sum())}/{int(cm.sum())} (flagged {int((cm & ~m).sum())})")