import os

base_dir = "data/extracted"

# List subfolders inside data/extracted
folders = os.listdir(base_dir)

for folder in folders:
    folder_path = os.path.join(base_dir, folder)

    if not os.path.isdir(folder_path):
        continue

    items = os.listdir(folder_path)
    print(f"\nFolder: {folder} | Exact count: {len(items)}")

    # Print 3 example filenames
    print("  Examples:", items[:3])

    # Print any item that does NOT end with .png (case-insensitive)
    for item in items:
        if not item.lower().endswith(".png"):
            print("  Non-PNG:", item)


            