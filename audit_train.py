import os
import numpy as np

train_dir = os.path.join("data", "extracted", "fashion_mnist")
train_items = sorted(os.listdir(train_dir))
count_labels_from_dir(folder_path)

T_train = np.array([int(fname.split("-")[0]) for fname in train_items], dtype=np.int64)
counts = np.bincount(T_train, minlength=10)

print("Train total:", len(train_items))
print("Train counts 0..9:", counts)
print("Class 5 indices count:", np.sum(T_train == 5))