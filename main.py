import os
import numpy as np
import matplotlib.pyplot as plt2   #library used to create, customize, display, and save 2D charts and plots

base_dir = "data/extracted"
target_folders = ["fashion_mnist", "test_fashion_mnist"]

mismatches = []
for folder in target_folders:
    folder_path= os.path.join(base_dir, folder)
    if not os.path.isdir(folder_path):
        continue
    items=sorted(os.listdir(folder_path))
    print(folder, len(items))
    total = len(items)
    step = max(1, total // 5)

    picked = []
    for i in range(0, total, step):
        picked.append(items[i])
        if len(picked) == 5:
            break
    print("Picked", picked,"Length of picked", len(picked))
    for fnme in picked:
        full_path=os.path.join(folder_path,fnme)
        img= np.asarray(plt2.imread(full_path))
        print("Fname:",fnme,"Img Shape",img.shape,"Img Data Type", img.dtype,"Img Min",img.min(),"Img max",img.max())
        plt2.imshow(img,cmap="gray")
        plt2.title(f"{folder_path}:{fnme}")
        plt2.show()
    for name in items:
    if not name.endswith(".png"):
        mismatches.append(name)
        continue

    stem = name[:-4]  # strip ".png"
    parts = stem.split("-")
    if len(parts) != 2:
        mismatches.append(name)
        continue

    label, img_id = parts
    if not (label.isdigit() and img_id.isdigit()):
        mismatches.append(name)

print("Total:", len(items), "| Mismatches:", len(mismatches))
for bad in mismatches[:20]:
    print("  Mismatch:", bad)

