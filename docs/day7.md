# Dataset Repair and Model Results

**Date:** December 30, 2026

## 1. The Problem

Class 0 (T-shirt/top) had two defects that a model could use to cheat:

- A white horizontal bar on row 3
- Images that were about half as bright as they should be

Removing only the bar was not enough. The model could still spot Class 0 by its low brightness instead of learning its shape.

### Brightness check before repair (row 3 left out)

| Class | Max | Mean | 99th percentile |
|---|---|---|---|
| 0 (T-shirt/top) | 0.4980 | 0.1615 | 0.4902 |
| 2 (Pullover) | 1.0000 | 0.3779 | not noted |
| 6 (Shirt) | 1.0000 | 0.3325 | not noted |

## 2. What I Did

1. Checked the brightness of Class 0 against Shirt and Pullover.
2. Confirmed that the train and validation split was unchanged.
3. Added new repair code in `utils/dataset_utils.py`.
4. Updated `convert_data.py` and exported the cleaned training data again.
5. Retrained the simple dense model.
6. Built and trained a convolutional neural network (CNN).
7. Tried one more CNN run with class weights.

The test file was not opened.

## 3. How the Repair Works

| Function | What it does |
|---|---|
| `detect_white_bar_rows` | Finds rows with a white bar (`ones_threshold=27`, `row_mean_threshold=0.95`) |
| `repair_white_bar_rows` | Fills each bar row with the average of the nearest good rows |
| `repair_class_intensity_scaling` | Brightens a class only if it is unusually dim |
| `repair_dataset` | Runs the repairs and returns the fixed data with a report |

Changes in `convert_data.py`:

- It now uses `repair_dataset`.
- The brightness scale is learned from the training split only (`load_fit_indices`).
- No rows are deleted. Masks record which rows were repaired.

## 4. Repair Results

- **Data shape:** 54,200 images, 28 x 28, `float32`, range 0 to 1
- **File size and time:** 162.10 MB, 29.62 seconds
- **Images per class:** 6,000, except Class 5 (Sandal) with only 200
- **Bar repaired:** 6,000 images
- **Brightness scaled:** 6,000 images (Class 0 only, about 2.016x)
- **Images not repaired:** 48,200 (`keep_mask`)

| Class 0 | Max | Mean | 99th percentile |
|---|---|---|---|
| Before (without row 3) | 0.4980 | 0.1615 | 0.4902 |
| After | 1.0000 | 0.3268 | 0.9882 |

After repair, Class 0 looks similar in brightness to Class 6 (mean 0.3318) and Class 2 (mean 0.3767).

## 5. Model Results

All numbers are on the validation set. The dense model used learning rate 0.001, 10 epochs and batch size 128.

The CNN has two blocks with 3x3 convolutions (same padding) and 2x2 max pooling. The first block has 32 channels and the second has 64.

| Metric | Dense | CNN | CNN with class weights |
|---|---|---|---|
| Accuracy | 0.8850 | **0.9228** | 0.9197 |
| Loss | 0.3256 | **0.2241** | 0.2324 |
| Macro F1 | 0.8728 | **0.9224** | 0.9148 |
| Recall, Class 0 | 0.8733 | **0.9233** | 0.8683 |
| Recall, Class 3 | 0.9058 | 0.9383 | **0.9567** |
| Recall, Class 4 | 0.8125 | 0.8358 | **0.8742** |
| Recall, Class 5 | 0.8250 | 0.8750 | **0.9500** |
| Recall, Class 6 | 0.6758 | **0.9158** | 0.8733 |

The class-weighted run gave Class 5 a weight of 27.1x.

## 6. What I Learned

- The old dense score of about 91.13% was too high because of the shortcut. On repaired data it is 88.50%.
- The repair showed that the dense model often confuses Shirts (Class 6).
- The CNN does much better, and even beats the old inflated score.
- Class weights help the rare class (Sandal), but lower the scores for T-shirt/top and Shirt.

## 7. Final Choice

I keep the **CNN without class weights** as the main model. It has the best accuracy, loss and macro F1.

## 8. Notes for the Defense

- **Split sizes:** 43,359 training, 10,840 validation, 1 quarantined. Keep these fixed for fair comparisons.
- **Shortcut test (December 29):** It used the model with learning rate 0.001. Row 3 was repaired on all validation images (`X_val_img[:, 3, :]`), not only Class 0.