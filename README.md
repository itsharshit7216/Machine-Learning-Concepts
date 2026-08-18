# Machine Learning From Scratch

A structured collection of practical Machine Learning implementations and experiments in Python.

## Structure

```text
Machine-Learning-From-Scratch/
├── 01_Supervised_Learning/
│   ├── 01_Regression/
│   │   └── linear_regression.py
│   └── 02_Classification/
│       ├── logistic_regression.py
│       ├── decision_tree.py
│       ├── random_forest.py
│       ├── knn.py
│       ├── naive_bayes.py
│       └── svm.py
├── 02_Unsupervised_Learning/
│   └── 01_Clustering/
│       └── kmeans.py
├── 03_Model_Evaluation/
│   └── confusion_matrix.py
├── 04_Notes/
│   └── index.html
├── README.md
└── requirements.txt
```

## Algorithms

### Supervised Learning
- Linear Regression — California Housing
- Logistic Regression — Breast Cancer
- Decision Tree — Iris
- Random Forest — Wine
- KNN — Iris
- Naive Bayes — Iris
- SVM — Breast Cancer

### Unsupervised Learning
- K-Means Clustering — Wine

### Evaluation
- Confusion Matrix
- Accuracy
- Precision
- Recall
- F1 Score
- Classification Report
- MAE
- MSE
- R²
- Silhouette Score
- Adjusted Rand Score

## Installation

```bash
pip install -r requirements.txt
```

Example:

```bash
python 01_Supervised_Learning/01_Regression/linear_regression.py
```

## Note

The supplied implementations use scikit-learn model implementations. This repository should therefore be described as a collection of ML algorithm examples/experiments, not as a full mathematical implementation of every algorithm from zero.

The goal is to demonstrate the ML workflow, datasets, model usage, predictions, and evaluation.

## Notes

Open `04_Notes/index.html` in a browser for the included visual Machine Learning field notes.
