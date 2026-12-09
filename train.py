from pathlib import Path

from matplotlib.figure import Figure
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split


FIGURES_DIR = Path(__file__).resolve().parent / "figures"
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


if __name__ == "__main__":
    main()
