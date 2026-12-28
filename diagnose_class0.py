import numpy as np
import matplotlib.pyplot as plt
from utils.dataset_utils import TRAIN_DIR, load_fashion_mnist_dir


def main():
    X_train, T_train, _ =load_fashion_mnist_dir(TRAIN_DIR)

    #Builds a 1D boolean array (True where the label is 0, False everywhere else) so X_train[class0_mask] selects only Class 0 images.
    class0mask= T_train==0
    X_c0= X_train[class0mask]
    means=[] # overall brightness of an image.
    stds=[]  # contrast / spread 
    mins=[]  # darkest pixel (checks whether blacks are lifted or inverted)
    maxs=[]  # bightest pixel (checks whether whites are dimmed)

    for img in X_c0:
        means.append(img.mean())
        stds.append(img.std())
        mins.append(img.min())
        maxs.append(img.max())

    print("Class 0 Count:",len(X_c0))
    print("Mean min/median/max:", np.percentile(means, [0, 50, 100]))   # Refer Day5 doc for explanation
    print("Max  min/median/max:", np.percentile(maxs, [0, 50, 100]))
    print("Std  min/median/max:", np.percentile(stds, [0, 50, 100]))
    print("Min  min/median/max:", np.percentile(mins, [0, 50, 100]))


    #Refer doc line 17 onwards
    class2_mask = T_train == 2
    X_c2 = X_train[class2_mask]

    c2_means = []
    for img in X_c2:
        c2_means.append(img.mean())

    print("Class 2 Mean min/median/max:", np.percentile(c2_means, [0, 50, 100]))
    print("Class 0 mean percentiles [5, 25, 50, 75, 95]:", np.percentile(means, [5, 25, 50, 75, 95]))
    print("Class 2 mean percentiles [5, 25, 50, 75, 95]:", np.percentile(c2_means, [5, 25, 50, 75, 95]))

    plt.figure(figsize=(8, 4))
    plt.hist(means, bins=30, alpha=0.6, label="Class 0")
    plt.hist(c2_means, bins=30, alpha=0.6, label="Class 2")
    plt.xlabel("Mean pixel value")
    plt.ylabel("Image count")
    plt.title("Train Mean Brightness: Class 0 vs Class 2")
    plt.legend()
    plt.tight_layout()
    plt.show()

if __name__=="__main__":
    main()