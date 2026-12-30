# Notes:

## The story in short
I checked Class 0 and found a white line across row 3 in every image. My Dense network gets 100% on that class, but it may just be looking for the line. Class 5 has very few images, so the model struggles with it. A smaller learning rate (0.001) helped overall.

## The network
`784 pixels -> Dense(100, relu) -> Dense(100, relu) -> Dense(10, softmax)`

- **Flatten:** a 28x28 image becomes 784 numbers, because Dense layers take vectors.
- **ReLU:** keeps positive values and turns negative ones into 0.
- **Softmax:** turns 10 scores into probabilities that add up to 1.
- **Loss:** `SparseCategoricalCrossentropy` takes labels as integers (`3`). `CategoricalCrossentropy` takes one-hot vectors.

## Metrics
In the confusion matrix `cm`, rows are true classes and columns are predictions. The diagonal holds the correct ones.

- **Recall:** of all real class c images, how many did I catch?
- **Precision:** of all images I called class c, how many were right?
- **F1:** `2 * precision * recall / (precision + recall)`
- **Macro-F1:** plain average of the 10 F1 scores, so small Class 5 counts as much as the others.

## Results

| | Run 1 (`lr=0.01`) | Run 2 (`lr=0.001`) |
| :--- | :---: | :---: |
| Val accuracy | 0.9039 | 0.9113 |
| Val loss | 0.2943 | 0.2596 |
| Macro-F1 | 0.8829 | 0.8946 |

Recall per class:

| Class | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| :--- | :--: | :--: | :--: | :--: | :--: | :--: | :--: | :--: | :--: | :--: |
| Run 1 | 1.000 | .969 | .800 | .930 | .809 | .525 | .758 | .971 | .953 | .957 |
| Run 2 | 1.000 | .978 | .850 | .909 | .783 | .700 | .810 | .968 | .956 | .957 |

Biggest mix-ups in Run 1: class 4 predicted as 2 (91), class 6 as 4 (129), class 6 as 2 (124).

Plots: `output/plots/dense_baseline_lr_0.01.png` and `output/plots/dense_baseline_lr_0.001.png`

## Functions I may have to explain

| Function | Input | Returns | What it does |
| :--- | :--- | :--- | :--- |
| `np.load` | file path | array, or `NpzFile` for `.npz` | loads saved NumPy data |
| `arr.reshape` | new shape (`-1` = work it out) | array (view or copy) | same data, new shape |
| `model.compile` | optimizer, loss, metrics | `None` | sets up training |
| `model.fit` | X, y, epochs, batch size, validation data | `History` | trains the weights |
| `model.predict` | X | array `(N, 10)` | predicts, no training |
| `len` | sequence or array | `int` | size of the first axis |
| `range` | stop number | `range` object | counts from 0 to stop - 1 |
| `zip` | two or more iterables | iterator of tuples | pairs items up |

My own functions (like `compute_confusion_and_metrics`) still need their signature and types written here.

## Main variables
- `X`, `T`: images and labels
- `train_idx`, `val_idx`: which rows go to training and validation
- `X_tr`, `y_tr`, `X_val`, `y_val`: the split data
- `history`: loss and accuracy for each epoch
- `probs`, `y_pred`: probabilities and the chosen class
- `cm`, `tp`, `fp`, `fn`: confusion matrix and counts per class

# Few findings 

## What I Actually Found
- Every single **Class 0** picture has a bright white stripe across **row 3**.
- At first, my model got **100%** on Class 0, which looked amazing—but it was basically cheating on that stripe.

## How I Proved It Was Cheating (No Retraining)
- I took the **already-trained** model and, on the validation pictures only, erased the white stripe on row 3 by blending row 2 and row 4.
- **What happened:**
  - Class 0 score crashed from **100% (1.0000)** down to **0% (0.0000)**.
  - Out of 1,200 Class 0 pictures, **1,080** got guessed as **Class 6 (Shirt)**.
  - Overall validation accuracy dropped from **~91.1%** to **80.18%**, and Macro-F1 dropped from **~0.895** to **0.7701**.
- **One-sentence defense answer:** *"When I removed the row-3 white line on validation images without retraining, Class 0 recall fell from 100% to 0% and mostly shifted to Shirt (Class 6), proving the model was using the artifact as a shortcut."*

## Did Lowering Learning Rate (`0.01` -> `0.001`) Help?
- **Yes, in this run:** The graphs got smoother, validation accuracy went up (`90.39%` -> `91.13%`), and Class 5 went up (`52.5%` -> `70.0%`).
- **Honest caveat:** Class 5 only has 40 validation pictures, so that jump is just **7 more pictures** (21 -> 28). Running a few seeds would make it stronger.

## Why Macro-F1 Matters More Than Plain Accuracy
- Plain accuracy is mostly controlled by big classes (~1,200 val / 6,000 train images).
- **Macro-F1** gives every class (including tiny Class 5) an equal vote.

## What I Do Next
1. Fix row 3 in `dataset_utils.py` before training.
2. Retrain to see the real Class 0 score.
3. Help Class 5 (more samples/weights) and try a `Conv2D` network.