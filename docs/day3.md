# Fashion-MNIST Data Pipeline — Progress Recap

## What We Accomplished
- **Fixed `explore_data.py` loop & loading bugs**
  - Un-indented post-loop logging and plotting so metrics and grids run once after all images load.
  - Restored `img = plt.imread(path)` and `X_test[i] = img` inside the loop (resolving the all-`0.0` / black-grid render).
  - Verified test integrity: `10,000` images, `float32`, `0.0–1.0`, `0` blank frames, balanced `[1000, ..., 1000]` class counts.
- **Completed outlier & contrast inspection**
  - Computed per-image `mean` and `std` across `axis=(1, 2)`.
  - Verified the 5 darkest and 5 flattest test images (e.g., index `7223` appearing in both) are low-contrast domain samples rather than corrupt PNGs.
- **Resolved dataset folder mapping**
  - Confirmed `data/extracted/fashion_mnist` holds **54,200** files (training split) and `data/extracted/test_fashion_mnist` holds **10,000** files (test split).
- **Refactored shared helpers into `utils/dataset_utils.py`**
  - Added `TRAIN_DIR`, `TEST_DIR`, `list_image_files`, `parse_label_from_filename`, `count_labels_from_dir`, and `load_fashion_mnist_dir`.
  - Fixed Pylance import/syntax issues in `explore_data.py` and restarted the language server.

## Next Steps
1. Run `audit_train.py` against `TRAIN_DIR` using `count_labels_from_dir` to confirm the exact per-class counts and Class 5 imbalance.
2. Add an empty `utils/__init__.py` if you want explicit package metadata for tooling.
3. Wire `explore_data.py` to `TEST_DIR` and `load_fashion_mnist_dir`, then start your conversion/training script.

