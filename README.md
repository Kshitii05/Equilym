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

Training regenerates the figures and reports and saves the fitted scaler and
classifier together in `model.joblib`.

## Predict a cultivar

Pass exactly 13 finite numbers in the dataset's feature order.

1. `alcohol`
2. `malic_acid`
3. `ash`
4. `alcalinity_of_ash`
5. `magnesium`
6. `total_phenols`
7. `flavanoids`
8. `nonflavanoid_phenols`
9. `proanthocyanins`
10. `color_intensity`
11. `hue`
12. `od280/od315_of_diluted_wines`
13. `proline`

```powershell
.\.venv\Scripts\python.exe predict.py 14.23 1.71 2.43 15.6 127 2.80 3.06 0.28 2.29 5.64 1.04 3.92 1065
```

This example is dataset row index 0 and predicts cultivar ID `0`. The JSON
output also gives probabilities for all three cultivar IDs. Supply measurements
in the dataset's original units. The saved pipeline applies the fitted scaler.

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
0.951. Scaled logistic regression led on both metrics and was selected before
evaluating the held-out set.

### What happens if color intensity uses a different scale

If color intensity is recorded on a much larger scale, differences in that
feature can dominate the distance in unscaled KNN. That can change which
samples are nearest and which cultivar wins the vote. Standardizing each
feature inside the pipeline reduces this effect when training and prediction
measurements use the same units. If only a new input uses different units,
convert it to the training units before predicting.

## Held-out evaluation

The selected pipeline was fitted on all 142 training samples and evaluated on
the 36 held-out samples. It classified 35 correctly for **97.22% accuracy** and
**0.971 macro F1**.

| Cultivar | Precision | Recall | Test samples |
| --- | ---: | ---: | ---: |
| `class_0` | 1.000 | 1.000 | 12 |
| `class_1` | 0.933 | 1.000 | 14 |
| `class_2` | 1.000 | 0.900 | 10 |

Accuracy measures the fraction of samples classified correctly. Macro F1
averages each cultivar's F1 score, giving each cultivar equal weight regardless
of its sample count. The [confusion matrix](figures/confusion_matrix.png) shows
actual classes in rows and predicted classes in columns. Full results are in
[`results/test_metrics.json`](results/test_metrics.json).

The only error was dataset row index 134, a `class_2` sample predicted as
`class_1`. The model assigned probabilities of 54.0% to `class_1` and 45.3% to
`class_2`. Malic acid was the strongest feature contribution in favor of
`class_1` over `class_2` on this sample. Its value of 1.24 was closer to the
`class_1` training median of 1.61 than the `class_2` median of 3.265.

One test error changes overall accuracy by about 2.8 percentage points. With
only 10 test wines in `class_2`, one miss changes its recall by 10 points. The
scores describe this split, and a larger independent sample would give a more
precise estimate of performance.

## Assistance disclosure

AI assistance was used to draft, implement, and verify the project code and
documentation.
