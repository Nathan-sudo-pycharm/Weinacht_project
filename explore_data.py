import os
import numpy as np
import matplotlib.pyplot as plt
from utils.dataset_utils import TEST_DIR, load_fashion_mnist_dir

test_dir = os.path.join("data", "extracted", "test_fashion_mnist")
items = sorted(os.listdir(test_dir))

print("Number of files", len(items))
print("First 3 items", items[:3])

X_test= np.empty((len(items),28,28), dtype=np.float32)  #This gets overwritten pixel-by-pixel for every image.
T_test=np.zeros(len(items), dtype=np.int64)

for i, fname in enumerate(items):     #Enumerate will giev us the index and the file name [fname] at the same time
    label_text= fname.split("-")[0]   #If the image is named/ labeled 5-0001, this will give us 5
    T_test[i]= int(label_text)

    path=os.path.join(test_dir, fname)
    img = plt.imread(path)
    X_test[i] = img

print("X test shape", X_test.shape,"dtpe",X_test.dtype)
print("min/max", X_test.min(), X_test.max())  
print("First/mid/last names:", items[0], items[5000], items[-1])
print("First/mid/last T_test:", T_test[0], T_test[5000], T_test[-1])
print("After loop check:", T_test[0], T_test[5000], T_test[-1])
print("Counts per class 0 to 9", np.bincount(T_test,minlength=10))   #Bincout is the easy way to check c;ass imbalances
fig,axes=plt.subplots(2,5,figsize=(10,4))  #creating a figure containing a  2 X 5 grid of sub plt boxes [axes, 10 total] sized roughly 10 inches wide and 4 inches tall
for cls_id, ax in enumerate(axes.flat):   #Axes.float helps is loop over 10 subplots paralelley instead of us ginging axes[0,0], axes[0,1] etc
    # idx= np.where(T_test ==cls_id)[0][0]   #Finds the index of the first test image whose label equals cls_id.
    matches = np.where(T_test == cls_id)[0]
    if len(matches) == 0:
        ax.set_title(f"Class {cls_id} (none)")
        ax.axis("off")
        continue
    idx = matches[0]
    ax.imshow(X_test[idx],cmap="gray", vmin=0.0, vmax=1.0)  #draws  and image inside subplot ax using grayscale,  vmin and vmax locks the brightness scale so dark or flat images are not auto-stretched 
    ax.set_title(f"Class {cls_id}")   #Puts the label text above that specific subplot.
    ax.axis("off")  #Hides the 0–28 pixel rulers/tick marks around each thumbnail so the clothes are easier to read.

plt.tight_layout()
plt.show()

img_mean = X_test.mean(axis=(1, 2)) #Reduces each 28×28 image to one scalar, returning shape (10000,)
img_std = X_test.std(axis=(1, 2))

lowest_mean_idx = np.argsort(img_mean)[:5]  #Argsort gives us the indices of the 5 dimmest/ most-clipped images so I can inspect wether any are corrupted or weirdly cropped. 
print("5 darkest images (idx, class, mean, std):")
for idx in lowest_mean_idx:  #Loops over those 5 image indices one by one.
    print(f"  {idx}: class={T_test[idx]} mean={img_mean[idx]:.4f} std={img_std[idx]:.4f}")

lowest_std_idx = np.argsort(img_std)[:5]   #Low std means most pixels sit close to the same value
print("5 flattest images (idx, class, mean, std):")
for idx in lowest_std_idx:
    print(f"  {idx}: class={T_test[idx]} mean={img_mean[idx]:.4f} std={img_std[idx]:.4f}")

fig, axes = plt.subplots(1, 5, figsize=(10, 2.5))   #Builds a 1-row by 5-column figure (10 inches wide by 2.5 inches tall). axes is a 1D array of 5 subplot objects.
for ax, idx in zip(axes, lowest_std_idx):     #Pairs each sub plot ax with it's correspondung image index idx in the lock step 
    ax.imshow(X_test[idx], cmap="gray", vmin=0.0, vmax=1.0) #draws 28 X 28 img in graysca;e with fixed scale so Matplotlib doesnt stretch a dark/low  std  image to look bright
    ax.set_title(f"#{idx} c={T_test[idx]}\nstd={img_std[idx]:.3f}")
    ax.axis("off")   # this removes  tick marks and borders around each thumbmail

plt.tight_layout()
plt.show()

