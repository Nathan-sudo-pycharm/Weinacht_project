
## 1. What We Did Today
- Compared the unweighted two-block convolutional network against the 27.1× class-weighted run on the validation split before opening the test set.
- Verified split integrity (43,359 training, 10,840 validation, sample #535 quarantined) and confirmed 0 out of 10,000 test images triggered the white-bar check.
- Locked the unweighted convolutional network as the winning model based strictly on validation results.
- Ran the one-time held-out test evaluation using `cnn_helper.py` with 4D NHWC input `(10000, 28, 28, 1)`, calling both `.evaluate()` (loss and accuracy) and `.predict()` + `argmax` (confusion matrix, precision, recall, and F1).
- Saved the test confusion matrix plot to `plots/test_confusion_matrix.png`.
- Followed the stop rule: no hyperparameter tuning and no checkpoint swapping after seeing the test score.

## 2. What We Saw

### Validation Comparison (Before Testing)
- **Unweighted CNN (Winner):** 0.9228 val accuracy | 0.9224 macro-F1
  - Class 5 (Sandal): 0.8750 recall (35/40) | 0.9459 precision (35/37 predicted)
  - Class 0 → Class 6 errors: 65 | Class 6 → Class 0 errors: 12
- **27.1× Weighted CNN:** 0.9197 val accuracy | 0.9148 macro-F1
  - Class 5 (Sandal): 0.9500 recall (38/40) | 0.7917 precision (38/48 predicted)
  - Class 0 → Class 6 errors: 119 | Class 6 → Class 0 errors: 19

### One-Time Held-Out Test Result (10,000 images, 1,000 per class)
- **Overall:** Test loss 0.7196 | Test accuracy **0.8346** (below 88% target) | Macro-F1 **0.8225**
- **Per-Class Scores:**
  - Class 0 (T-shirt/top): precision 0.9162 | recall **0.1640** | F1 0.2782
  - Class 1 (Trouser): precision 0.9959 | recall 0.9820 | F1 0.9889
  - Class 2 (Pullover): precision 0.9080 | recall 0.8090 | F1 0.8556
  - Class 3 (Dress): precision 0.8869 | recall 0.9330 | F1 0.9094
  - Class 4 (Coat): precision 0.8824 | recall 0.8180 | F1 0.8490
  - Class 5 (Sandal): precision 0.9952 | recall 0.8240 | F1 0.9015
  - Class 6 (Shirt): precision **0.4579** | recall 0.8980 | F1 0.6066
  - Class 7 (Sneaker): precision 0.8832 | recall 0.9600 | F1 0.9200
  - Class 8 (Bag): precision 0.9761 | recall 0.9800 | F1 0.9780
  - Class 9 (Ankle boot): precision 0.9014 | recall 0.9780 | F1 0.9381

## 3. What We Understood
- Choosing the unweighted CNN before testing was the right call: aggressive 27.1× weighting hurt Sandal precision and nearly doubled T-shirt-to-Shirt confusion.
- The Adam optimizer warning during weight loading is harmless because we only ran evaluation/inference, not resumed training.
- Almost the entire gap between validation (92.28%) and test (83.46%) came from Class 0 being misclassified as Class 6 (0.1640 Class 0 recall, 0.4579 Class 6 precision). All other classes held up well.
- This points to a train/test distribution mismatch on Class 0—most likely tied to the ~2.016× brightness scaling fitted on the corrupted training set versus the untouched test set's Class 0 intensity.

## 4. Left for Tomorrow (January 2 Code Freeze)
- Save the training vs. validation loss and accuracy curves for the unweighted CNN.
- Do a quick clean end-to-end check of `convert_data.py` with modes `0` and `1` for reproducibility.
- Keep `0.8346` as the honest headline test score; put any Class 0 test-brightness check in the appendix/discussion notes only.