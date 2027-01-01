import numpy as np
from utils.dataset_utils import TRAIN_DIR, count_labels_from_dir


def main():
    labels, counts, items = count_labels_from_dir(TRAIN_DIR)

    print("Train dir:", TRAIN_DIR)
    print("Train total:", len(items))
    print("Train counts 0..9:", counts)

    class_5_indices = np.where(labels == 5)[0]   #Np where is a function that returns the indices where a boolean condition is TRUE, giving me the exact row positions of Class 5 samples. 
    print("Class 5 count:", len(class_5_indices))


if __name__ == "__main__":
    main()