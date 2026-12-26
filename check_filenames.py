import os

folder_path = os.path.join("data/extracted", "fashion_mnist")
items = sorted(os.listdir(folder_path))

mismatches = []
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