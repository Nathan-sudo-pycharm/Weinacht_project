# Daily File Log — 2026-12-28

| File | What It Does | Why We Needed It | Outcomes Seen | Notes |
| --- | --- | --- | --- | --- |
| `diagnose_class0.py` | Computes `c0` min/max/mean percentiles and plots a `c0` vs. `c2` mean-brightness histogram | Check whether `c0`'s low mean (`0.1915`) is class-wide or from a few clipped/dark files | Confirmed `[0.0, 1.0]` bounds; brightness shift is systemic | Plain lists + `np.percentile` kept it simple; `c2` only needed `mean` for comparison |
| `inspect_class0_grid.py` | Seeded `rng.choice(..., replace=False)` 25-tile grid of `c0` | Visual spot-check before touching pixels | Confirmed top horizontal bars across sampled `c0` images | Keep seed fixed for repeatable audits |
| `helper_535.py` | Side-by-side plot (`#535`, `#44340`, `#24992`) + row-wise `ones`/mean printout on `#535` | Verify `#44340` (bag) and `#24992` (bright coat) aren't false anomalies next to `#535` | `#535` had a crisp bar; `#44340` and `#24992` were normal | One-shot audit script; not part of training pipeline |
| `all_class_sanity_check.py` | Per-class `mean`, `max` percentiles, `zeros`, and `ones` on `TRAIN_DIR` | Catch hidden dimming or clipping in other classes | `c0` `ones` stood out (`28.0` vs `3.2–10.1`); `c5` had `n=200` | No hidden `max` clipping in other classes |
| `clean_prototype.py` | Loop-based `keep_mask` prototype + before/after plots on `.copy()` | Test generic bar flagging without mutating raw data | Flagged `c0` `#0–#4` cleanly (`keep=False`) | Superseded by vectorized helper in `utils/dataset_utils.py` |
| `convert_data.py` | Exports `fashion_mnist_test.npz`, `train_raw` (`0`), and `train_clean` (`1` + `keep_mask`) | Standardize `.npz` outputs while preserving `splits/train_val_split.npz` indices | All 3 `.npz` files exported; final `train_clean` kept `48,200/54,200` | Filter via `keep_mask[idx]` at training time instead of deleting rows |
| `keep_mask.py` | Prints per-class kept/flagged counts from `fashion_mnist_train_clean.npz` | Verify mask impact per class after exports | Initial: `6,093` flagged (`93` in `c6–c9`); Final: `6,000` in `c0`, `0` in `c1–c9` | Quick regression check after any re-export |
| `inspect_flagged_c6_c9.py` | 2x5 grid of `c6–c9` images flagged by the initial rule | Confirm whether `c6–c9` hits were real bars or false positives | All 10 sampled images were normal sneakers/handbags | Proved `ones>=20, mean>=0.70` was too loose |
| `tune_bar_mask.py` | Vectorized sweep of `(ones_threshold, row_mean_threshold)` on `train_raw` | Pick a threshold with zero `c1–c9` false positives | `(27, 0.95)` hit `6,000/6,000` `c0` and `0/48,200` `c1–c9` | Uses `(X == 1.0).sum(axis=2)`, `X.mean(axis=2)`, `.any(axis=1)` |
| `verification_snippet.py` | Prints keys, shapes, dtypes, min, and max of all 3 `.npz` files | Final contract check after export | All arrays matched `float32`/`int64`/`bool` and `[0.0, 1.0]` | Good pre-commit smoke check |



| Category | Function / Method | Where Used | What It Does | Key Parameters / Return |
| --- | --- | --- | --- | --- |
| **Custom Helpers** | `load_fashion_mnist_dir(dir_path)` | `utils/dataset_utils.py`, `convert_data.py`, `clean_prototype.py` | Loads all PNGs from a directory with shape/dtype guards | Returns `(X, T, filenames)` |
| **Custom Helpers** | `detect_white_bar_mask(X, ones_threshold=27, row_mean_threshold=0.95)` | `utils/dataset_utils.py`, `convert_data.py`, `tune_bar_mask.py` | Vectorized horizontal white-bar detector across all images | Returns boolean `keep_mask` (`True` = keep) |
| **Custom Helpers** | `parse_mode(argv)` | `convert_data.py` | Reads the last CLI arg (`0` = raw train, `1` = clean train) | Returns `int` (`0` or `1`) |
| **NumPy** | `np.ones(n, dtype=bool)` | `detect_white_bar_mask` | Initializes `keep_mask` assuming all images are clean | Returns 1D bool array of `True` |
| **NumPy** | `(X == 1.0).sum(axis=2)` | `detect_white_bar_mask`, `tune_bar_mask.py` | Counts pure-white (`1.0`) pixels per horizontal row | Input `(N, 28, 28)` → Output `(N, 28)` |
| **NumPy** | `X.mean(axis=2)` | `detect_white_bar_mask`, `tune_bar_mask.py` | Computes mean brightness per horizontal row | Input `(N, 28, 28)` → Output `(N, 28)` |
| **NumPy** | `.any(axis=1)` | `detect_white_bar_mask`, `tune_bar_mask.py` | Flags an image if **any** of its 28 rows breaks both thresholds | Input `(N, 28)` → Output `(N,)` bool |
| **NumPy** | `np.percentile(arr, [0, 50, 100])` | `diagnose_class0.py` | Computes min (`p0`), median (`p50`), and max (`p100`) | Returns 1D array of percentile values |
| **NumPy** | `rng.choice(a, size=25, replace=False)` | `inspect_class0_grid.py`, `inspect_flagged_c6_c9.py` | Seeded random sampling without duplicates for spot-check grids | Returns 1D array of sampled indices |
| **NumPy** | `.copy()` | `convert_data.py`, `clean_prototype.py` | Copies `X_train` so cleaning/masking never mutates raw data | Returns independent `ndarray` copy |
| **NumPy** | `np.eye(10, dtype=np.float32)[T]` | `convert_data.py` | Converts integer labels `T` into one-hot vectors | Returns `(N, 10)` `float32` array |
| **NumPy** | `np.bincount(T, minlength=10)` | `convert_data.py` | Counts how many images belong to each class `0–9` | Returns length-10 count array |
| **NumPy** | `np.savez(file, **arrays)` | `convert_data.py` | Saves multiple arrays into one uncompressed `.npz` archive | Writes `.npz` to disk; returns `None` |
| **NumPy** | `np.load(path)` | `keep_mask.py`, `tune_bar_mask.py`, `verification_snippet.py` | Loads cached `.npz` arrays without re-reading PNGs | Returns `NpzFile` mapping |
| **NumPy** | `np.where(condition)[0]` | `clean_prototype.py`, `inspect_flagged_c6_c9.py` | Finds integer indices matching a boolean condition | Returns 1D index array |
| **Matplotlib** | `plt.figure(figsize=(8, 4))` | `diagnose_class0.py` | Creates a new figure canvas before plotting | Tuple `(width, height)` in inches |
| **Matplotlib** | `plt.hist(data, bins=30, alpha=0.6, label=...)` | `diagnose_class0.py` | Plots overlapping brightness histograms (`c0` vs `c2`) | Returns `(counts, bin_edges, patches)` |
| **Matplotlib** | `plt.subplots(rows, cols, figsize=...)` | `clean_prototype.py`, `inspect_flagged_c6_c9.py` | Builds a grid of subplots for side-by-side image checks | Returns `(fig, axes)` |
| **Matplotlib** | `ax.imshow(img, cmap="gray", vmin=0.0, vmax=1.0)` | Grid / prototype scripts | Displays a `(28, 28)` image with fixed `[0, 1]` contrast | Renders image onto axis |
| **Matplotlib** | `plt.xlabel` / `plt.ylabel` / `plt.title` / `plt.legend` | `diagnose_class0.py` | Labels axes, title, and legend for readability | Returns text/legend artists |
| **Matplotlib** | `plt.tight_layout()` / `plt.show()` | All plot scripts | Adjusts padding to avoid clipping and displays the window | Renders plot window |
| **Python Stdlib** | `sys.argv` | `convert_data.py` | Reads CLI arguments (`sys.argv[-1]` gets `0` or `1`) | List of CLI strings |
| **Python Stdlib** | `os.makedirs(..., exist_ok=True)` | `convert_data.py` | Ensures `data/npz` exists before saving `.npz` files | Returns `None` |
| **Python Stdlib** | `os.path.join(...)` / `time.time()` | `convert_data.py` | Builds cross-platform paths and measures load/export runtime | Path string / float seconds |