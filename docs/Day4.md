# Fashion-MNIST Data Audit & Split Documentation

## 1. Project Overview
This project follows an audit-driven, reproducible workflow for Fashion-MNIST:
1. Harden the dataset loader (`utils/dataset_utils.py`).
2. Audit training label counts (`audit_train.py`).
3. Visually and statistically explore the training split (`explore_train.py`).
4. Validate the test split (`explore_test.py`).
5. Generate a deterministic, stratified train/validation split (`make_splits.py`).

---

## 2. Hardened Loader & Label Audit
- **`utils/dataset_utils.py` & `utils/__init__.py`:**
  - Added explicit `.lower().endswith(".png")` filtering in `list_image_files`.
  - Added a `(28, 28)` grayscale shape guard in `load_fashion_mnist_dir`.
  - Confirmed only one `convert_data.py` exists in the project root.
- **`audit_train.py`:**
  - Updated to call `count_labels_from_dir(TRAIN_DIR)` using clean `def` / `if __name__ == "__main__":` structure.

---

## 3. Randomness & Reproducibility (`np.random.default_rng`)
**Why we use it:** Counts alone won't tell you if the 200 Class 5 images are duplicates, mislabeled, inverted, or cropped weirdly. Using a seeded generator keeps our visual spot-checks and splits 100% repeatable.

`np.random.default_rng(...)` is NumPy's modern generator factory. It returns a `numpy.random.Generator` object using **PCG64** by default.
- **Short note on PCG64:** A fast, 64-bit pseudo-random number generator (PRNG) from the Permuted Congruential Generator family (Melissa O'Neill, 2014) with a 128-bit internal state.

### Common Inputs
| Input | Behavior |
| :--- | :--- |
| `None` (default) | Pulls OS/entropy randomness so runs differ. |
| Integer (`0`, `42`, `2026`) | Wraps in a `SeedSequence` for reproducible draws. |
| `SeedSequence` | Best for spawning independent child RNGs for parallel workers/splits. |
| `BitGenerator` (`PCG64`, `MT19937`) | Used when selecting a specific underlying engine. |
| Sequence of ints (`[1, 2, 3]`) | Accepted by `SeedSequence` inside `default_rng`. |

### Expected Output
- `default_rng(seed)` returns a **`Generator` instance** (not a random number).
- Calling methods on it—like `rng.choice(matching_indices)`—returns a sample from the array (a scalar index if `size` is omitted, or an `ndarray` if `size` is passed).

---

## 4. Training Split Exploration (`explore_train.py`)

### Functions Built
- `plot_class_samples(X_train, T_train, seed=42)`: Random 10-class sample grid (1 image per class) with `vmin=0.0, vmax=1.0` locked so dark images aren't fake-boosted.
- `plot_class_grid(X_train, T_train, class_id=5, count=25, ncols=5, seed=42)`: Larger grid specifically for inspecting Class 5 (sandals).
- `compute_image_metrics(X)`: Vectorized per-image stats:
  - `full_mean`: average pixel value across `(28, 28)`
  - `std`: pixel contrast
  - `zero_count`: exact `0.0` (black background) pixels
  - `one_count`: exact `1.0` (pure white / clipped) pixels
  - `border_mean`: average pixel value along the outer 1-pixel frame
  - `border_diff`: `border_mean - full_mean`
- `plot_metric_extremes(X, T, metrics, metric_name, k=10, ncols=5)`: Uses `np.argsort` to plot the lowest `k` and highest `k` images for each metric.

### Key Findings (Train)
- **Dataset size:** `54,200` PNGs (`float32`, shape `(54200, 28, 28)`).
- **Class imbalance:** Classes `0–4` and `6–9` have `6,000` each; **Class 5 (sandals)** has **200**.
- **Brightness:** **Class 5 (`0.1385`)** is darkest; **Class 4 (`0.3853`)** is brightest.
- **Visual audit:**
  - **Confirmed defect:** Class 0 `#535` has a real horizontal white bar artifact (not a rendering bug).
  - **Class 5 check:** Spot-checked 25/200 sandals; all looked legitimate.
  - **Flagged for second look:** Class 8 `#44340` (`full_mean` high) and Class 4 `#24992` (`border_mean` high).

### Quick Defense Signatures (1-Line Reference)
- `np.where(condition)`: Returns a tuple of 1D index arrays (`tuple[ndarray, ...]`) where `condition` is true (`[0]` gives matching indices for 1D input).
- `np.argsort(a)`: Returns a 1D `ndarray` of integer indices that sort array-like `a` in ascending order.
- `zip(*iterables)`: Returns an iterator of tuples pairing elements position-by-position across iterables.
- `axes.flat`: Returns a `numpy.flatiter` iterator over a NumPy `ndarray` of `Axes` in row-major order.
- `axes.ravel()`: Returns a flattened 1D `ndarray` view (when possible) of a NumPy `ndarray` of `Axes`.

### Optional Polish (Not Yet Tested)
- Bump `figsize=(ncols * 2.1, nrows * 2.8)` in `plot_metric_extremes` so two-line titles don't touch the row above.
- Format integer count metrics (`zero_count`, `one_count`) with `:.0f` instead of `:.3f`.

---

## 5. Test Split Audit (`explore_test.py`)

**Why we made it:** To validate the 10,000-image test split before training or judging any model, confirming that the Class 5 shortage is train-only, checking for harsh artifacts, and catching split shifts.

**Methods used:**
- `load_fashion_mnist_dir(TEST_DIR)` from `utils/dataset_utils.py` (shape/type guards).
- `print_class_counts(T_test)` using boolean masks and `.sum()`.
- `plot_test_samples(X_test, T_test)` using `np.random.default_rng` and `np.where`.
- `compute_image_metrics(X_test)` reused from `explore_train.py`.
- `plot_metric_extremes(...)` reused from `explore_train.py` on `one_count` and `border_diff`.

### Key Findings (Test)
- **Dataset size:** `10,000` PNGs (`float32`, shape `(10000, 28, 28)`).
- **Balance:** Perfectly balanced — **1,000 per class** across all 10 classes.
- **Brightness shift:** Classes 1–9 closely match train, while **Class 0 shifts from `0.1915` (train) to `0.3279` (test)**.
- **Extremes:** No obvious corrupt bar frames in the test samples, `one_count`, or `border_diff` grids.


## Quarantine (Data Integrity)

**What it is:** Recording bad or suspicious sample indices in a manifest (like `quarantine_idx = [535]` in `splits/train_val_split.npz`) so training splits skip them **without deleting the original PNG files** from disk.

- **Why use it:** Keeps raw audit evidence intact, makes exclusions reversible, and lets you run clean A/B checks (with vs. without `#535`).
- **vs. Drop:** Deleting the file is permanent and harder to defend in a report.
- **vs. Fix/Edit:** Altering pixels risks inventing artifacts unless the assignment explicitly asks for restoration.

---

## 6. Stratified Train / Validation Split (`make_splits.py`)

**Why we made it:** To create a repeatable, leakage-free train/validation split before modeling, keeping Class 5 proportionally represented in validation, recording quarantined indices like `535` without deleting source files, and saving one manifest so every experiment compares fairly.

**Why `exclude_indices=[535]` is stored in the manifest:**
Keeping `quarantine_idx` inside `train_val_split.npz` rather than deleting the PNG on disk lets you compare "with `#535`" vs. "without `#535`" in one line if needed for data-cleaning evaluation.

**Methods used:**
- `make_stratified_split(...)`: per-class `np.where` masks, optional quarantine filtering, `rng.permutation` inside each class, rounded validation sizing (with a tiny-class floor), and `np.sort` / `np.concatenate`.
- `print_split_summary(...)`: `np.intersect1d` + `assert` overlap check and per-class train/val table.
- `np.savez(...)`: saves `train_idx`, `val_idx`, `quarantine_idx`, `val_ratio`, and `seed` to `splits/train_val_split.npz`.

### Verified Output
```text
PS D:\Ms GSD\ML\Weinacht_project> python make-splits.py
Train rows: 43359 | Val rows: 10840
Class | Train | Val
------+-------+------
  0   |  4799 | 1200
  1   |  4800 | 1200
  2   |  4800 | 1200
  3   |  4800 | 1200
  4   |  4800 | 1200
  5   |   160 |   40
  6   |  4800 | 1200
  7   |  4800 | 1200
  8   |  4800 | 1200
  9   |  4800 | 1200
Saved split manifest to splits\train_val_split.npz
```
> **Row-count note:** `43,359 + 10,840 = 54,199` (1 missing from `54,200` because Class 0 `#535` is quarantined and excluded from both `train_idx` and `val_idx`).