"""Exploratory plots saved to reports/figures."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from config import FEATURES, FIGURES_DIR, TARGET
from data import load


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = load()

    ax = df[TARGET].value_counts().sort_index().plot.bar(color=["#4c72b0", "#dd8452"])
    ax.set_xticklabels(["No diabetes", "Diabetes"], rotation=0)
    ax.set_title("Class balance")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "class_balance.png", dpi=120)
    plt.close()

    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, col in zip(axes.ravel(), FEATURES):
        sns.histplot(data=df, x=col, hue=TARGET, kde=True, ax=ax, element="step")
    fig.suptitle("Feature distributions by outcome")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "distributions.png", dpi=120)
    plt.close()

    plt.figure(figsize=(9, 7))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation matrix")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "correlation.png", dpi=120)
    plt.close()

    print(f"Saved EDA figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
