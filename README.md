# DSCI 552 - Homework 8

Supervised, semi-supervised and unsupervised learning on the Breast Cancer Wisconsin (Diagnostic) data, and active vs. passive learning with SVMs on the Banknote Authentication data.

## Project structure

```
Homework 8/
├── Homework 8.ipynb            # all code, results and written conclusions
├── Homework8.pdf               # assignment handout
├── README.md
└── Homework 8 Data/
    ├── wdbc.txt                          # Breast Cancer Wisconsin (Diagnostic), 569 rows
    ├── names.txt                         # dataset documentation for wdbc
    └── data_banknote_authentication.txt  # Banknote Authentication, 1372 rows
```

## Requirements

Python 3.11 with:

- numpy
- pandas
- scikit-learn
- matplotlib
- joblib (installed with scikit-learn)

```
pip install numpy pandas scikit-learn matplotlib jupyter
```

## How to run

1. Open `Homework 8.ipynb` from the `Homework 8` folder, so that the relative path `Homework 8 Data/` resolves.
2. Run the cells from top to bottom (Kernel > Restart & Run All).

Approximate runtimes (vary by machine):

| Section | Runtime |
|---|---|
| 1(b)i Supervised SVM (30 runs) | under 1 minute |
| 1(b)ii Self-training (30 runs) | a few minutes |
| 1(b)iii K-means (30 runs) | about 1 minute |
| 1(b)iv Spectral clustering (30 runs) | a few minutes (gamma search each run) |
| 2(b) Active/passive learning (50 runs, parallel) | the longest cell; tens of minutes depending on CPU cores |

## Problem 1: Breast cancer data

Malignant (M) is the positive class. Each of the M = 30 Monte-Carlo runs uses a new stratified 80/20 train/test split. Features are standardized with training-set statistics only.

- **Supervised:** L1-penalized linear SVM (`LinearSVC`, `penalty="l1"`), C chosen by 5-fold CV over 11 log-spaced values from 1e-3 to 1e2.
- **Self-training:** 50% of each class starts labeled. The unlabeled point farthest from the boundary is pseudo-labeled by the SVM and added, and the SVM is retrained until no unlabeled points remain. C is chosen by CV once on the initial labeled set and held fixed afterward, to keep runtime manageable.
- **K-means:** k = 2, random initialization, `n_init=20` (keeps the lowest-inertia run to avoid poor local minima). Each cluster is labeled by majority vote of the 30 training points closest to its center. Test points take the label of the nearest center.
- **Spectral clustering:** RBF affinity with `fit_predict` on train and test together. Gamma = 1 gave a degenerate split (about 453 vs 2 points), so a small gamma grid is searched in each run and the value giving cluster sizes closest to the true class sizes is used. Each cluster is labeled by majority vote of 30 random training points in it.

Average test results over 30 runs:

| Method | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| Supervised L1-SVM | 0.9670 | 0.9714 | 0.9389 | 0.9544 | 0.9931 |
| Self-training SVM | 0.9614 | 0.9673 | 0.9278 | 0.9466 | 0.9917 |
| K-means | 0.9053 | 0.9096 | 0.8262 | 0.8647 | 0.9719 |
| Spectral clustering | 0.9073 | 0.9195 | 0.8222 | 0.8668 | 0.8896 |

The notebook also shows ROC curves and confusion matrices (train and test) for run 0 of each method.

## Problem 2: Active vs. passive learning (banknote data)

Each of the 50 repetitions randomly picks 472 test points and 900 training points, then trains 90 linear L1-SVMs on pools of 10, 20, ..., 900 points. C is chosen by 5-fold CV over 7 log-spaced values from 1e-3 to 1e3. For very small pools, the number of folds is reduced to the size of the smaller class (C = 1 if a class has fewer than 2 points).

- **Passive:** points are added in random order, without replacement.
- **Active:** start from 10 random points (redrawn if all one class). After each fit, add the 10 unused training points closest to the hyperplane, using distance |w.x + b| / ||w||.

The final cell plots average test error vs. number of training instances for both learners. Active learning reaches a lower error than passive learning for mid-sized pools (for example at 100 points: 0.0109 vs. 0.0240). It is slightly worse at 10 points, and the two curves are about equal by 400 points.

## Notes

- Some CV fits on tiny pools with large C hit liblinear's iteration limit. These produce `ConvergenceWarning`s, which are not errors, and they are suppressed in the notebook.
- Exact numbers can vary slightly across scikit-learn versions.
