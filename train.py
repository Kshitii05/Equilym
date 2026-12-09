from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure
from sklearn.datasets import load_wine
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


FIGURES_DIR = Path(__file__).resolve().parent / "figures"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
EXPLORATION_FEATURES = ("flavanoids", "color_intensity", "proline")


def plot_feature_distributions(features, labels, class_names):
    figure = Figure(figsize=(12, 4), layout="constrained")
    axes = figure.subplots(1, len(EXPLORATION_FEATURES))
    for axis, feature in zip(axes, EXPLORATION_FEATURES):
        values = features[feature]
        bin_range = (values.min(), values.max())
        for class_id, class_name in enumerate(class_names):
            axis.hist(
                values[labels == class_id],
                bins=12,
                range=bin_range,
                histtype="step",
                linewidth=1.8,
                label=class_name,
            )
        axis.set_xlabel(feature.replace("_", " "))
        axis.set_ylabel("Training samples")
    axes[0].legend()
    figure.suptitle("Wine feature distributions by cultivar")
    figure.savefig(FIGURES_DIR / "feature_distributions.png", dpi=160)


def plot_correlations(features):
    correlations = features.corr()
    figure = Figure(figsize=(10, 8), layout="constrained")
    axis = figure.subplots()
    heatmap = axis.imshow(correlations, cmap="coolwarm", vmin=-1, vmax=1)
    labels = [name.replace("_", " ") for name in correlations.columns]
    positions = range(len(labels))
    axis.set_xticks(positions, labels, rotation=45, ha="right")
    axis.set_yticks(positions, labels)
    axis.set_title("Feature correlations in the training set")
    figure.colorbar(heatmap, ax=axis, label="Pearson correlation")
    figure.savefig(FIGURES_DIR / "feature_correlations.png", dpi=160)


def build_models():
    return {
        "Majority-class baseline": DummyClassifier(strategy="most_frequent"),
        "Unscaled KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
        "Scaled KNN (k=3)": make_pipeline(
            StandardScaler(), KNeighborsClassifier(n_neighbors=3)
        ),
        "Scaled KNN (k=5)": make_pipeline(
            StandardScaler(), KNeighborsClassifier(n_neighbors=5)
        ),
        "Scaled logistic regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000)
        ),
    }


def compare_models(models, features, labels):
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    for name, model in models.items():
        scores = cross_validate(
            model,
            features,
            labels,
            cv=folds,
            scoring=("accuracy", "f1_macro"),
            error_score="raise",
        )
        accuracy = scores["test_accuracy"]
        macro_f1 = scores["test_f1_macro"]
        rows.append(
            {
                "model": name,
                "accuracy_mean": accuracy.mean(),
                "accuracy_std": accuracy.std(),
                "macro_f1_mean": macro_f1.mean(),
                "macro_f1_std": macro_f1.std(),
            }
        )
    return pd.DataFrame(rows).sort_values("macro_f1_mean", ascending=False)


def main():
    wine = load_wine(as_frame=True)
    features = wine.data
    labels = wine.target
    print(f"Dataset size: {len(features)} rows, {features.shape[1]} features")
    print(f"Target names: {dict(enumerate(wine.target_names.tolist()))}")
    print(f"Missing values: {wine.frame.isna().sum().sum()}")
    print(f"Duplicate rows: {wine.frame.duplicated().sum()}")
    print(f"Duplicate feature rows: {features.duplicated().sum()}")
    print("Cultivar counts:")
    cultivar_counts = labels.value_counts().sort_index()
    cultivar_counts.index = wine.target_names
    print(cultivar_counts.to_string())

    train_features, _, train_labels, _ = train_test_split(
        features, labels, test_size=0.20, stratify=labels, random_state=42
    )
    print("First 10 training rows in dataset order:")
    print(
        train_features.assign(target=train_labels).sort_index().head(10).to_string()
    )
    print("Training feature medians by cultivar:")
    print(
        train_features[list(EXPLORATION_FEATURES)]
        .groupby(train_labels)
        .median()
        .to_string()
    )

    FIGURES_DIR.mkdir(exist_ok=True)
    plot_feature_distributions(train_features, train_labels, wine.target_names)
    plot_correlations(train_features)
    print(f"Saved exploration figures to {FIGURES_DIR}")

    results = compare_models(build_models(), train_features, train_labels)
    print("Training cross-validation results:")
    print(results.to_string(index=False, float_format="{:.4f}".format))
    RESULTS_DIR.mkdir(exist_ok=True)
    results_path = RESULTS_DIR / "cross_validation.csv"
    results.to_csv(results_path, index=False, float_format="%.6f")
    print(f"Saved cross-validation results to {results_path}")


if __name__ == "__main__":
    main()
