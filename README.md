# Wine Cultivar Classification

Set B of the technical assessment. The goal is to predict one of three wine
cultivars from 13 chemical measurements.

## Setup

Use Python 3.10 or later. From the repository root, run these PowerShell commands.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
```

## Dataset and exploration

The [scikit-learn Wine dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html)
contains 178 samples and is bundled with scikit-learn. `train.py` loads it with
`load_wine(as_frame=True)`, checks dataset size, class balance, missing values, and
duplicates, and prints the first 10 training rows in dataset order. The plots use
the training portion of a stratified 80/20 split with `random_state=42`.

- `figures/feature_distributions.png` shows flavanoids, color intensity, and
  proline by cultivar.
- `figures/feature_correlations.png` shows Pearson correlations across all 13
  predictors.

There are 59 samples in `class_0`, 71 in `class_1`, and 48 in `class_2`. The
dataset has zero missing values and zero duplicate predictor rows.

Two observations from the training set:

1. Median flavanoids decrease from 2.940 in `class_0` to 2.010 in `class_1`
   and 0.675 in `class_2`. This makes flavanoids a candidate for distinguishing
   all three cultivars, especially `class_2`.
2. Median color intensity is highest in `class_2` (7.40) and lowest in `class_1`
   (2.90). This feature may help distinguish those two cultivars.

## Model comparison

The 142 training samples were evaluated with five stratified folds using
`shuffle=True` and `random_state=42`. For scaled KNN and logistic regression,
`StandardScaler` is part of the pipeline. It learns each feature's mean and
standard deviation from the fitting portion of each fold. The script records
the means and standard deviations of both metrics in
[`results/cross_validation.csv`](results/cross_validation.csv).

| Model | Mean accuracy | Mean macro F1 |
| --- | ---: | ---: |
| Scaled logistic regression | 0.979 | 0.980 |
| Scaled KNN (k=5) | 0.951 | 0.951 |
| Scaled KNN (k=3) | 0.937 | 0.939 |
| Unscaled KNN (k=5) | 0.705 | 0.685 |
| Majority-class baseline | 0.401 | 0.191 |

KNN classifies a sample by the classes of its nearest neighbors. A feature
with large numeric differences can dominate Euclidean distance and change
which neighbors vote. At `k=5`, scaling raised mean macro F1 from 0.685 to
0.951. Scaled logistic regression
led on both metrics and is the candidate for final held-out evaluation.
