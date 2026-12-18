"""Exploratory analysis and plots for raw_dataset.csv.

Usage:
    python eda_mobile_signal_strength.py path/to/raw_dataset.csv

The script writes PNG figures and a short numeric summary to ./eda_outputs.
It does not modify or clean the source CSV. `Level` is the provisional target;
confirm its measurement definition before using results in a report.
"""

from pathlib import Path
import argparse
import warnings

import numpy as np
import pandas as pd
import matplotlib

# Force a noninteractive backend so the script works without a Tk desktop.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")
TARGET = "Level"


def load_data(path):
    df = pd.read_csv(path, low_memory=False)
    for col in df.select_dtypes(include=["object", "str"]).columns:
        df[col] = df[col].str.strip().replace("", np.nan)
    if TARGET not in df:
        raise ValueError(f"Expected target column {TARGET!r} not found.")
    # Parse numeric-looking fields while retaining labels as categories.
    for col in df.select_dtypes(include=["object", "str"]).columns:
        converted = pd.to_numeric(df[col], errors="coerce")
        populated = df[col].notna().sum()
        if populated and converted.notna().sum() / populated >= 0.98:
            df[col] = converted
    for col in df.select_dtypes(include=np.number).columns:
        df[col] = df[col].replace([np.inf, -np.inf], np.nan)
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    return df


def save_fig(fig, output_dir, name):
    fig.tight_layout()
    fig.savefig(output_dir / name, dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_eda(df, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    y = df[TARGET].dropna()
    if y.empty:
        raise ValueError("The target column has no numeric observations.")

    # Distribution: histogram and KDE show central tendency, spread, shape.
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(y, bins=35, kde=True, color="#2676a8", ax=ax)
    ax.axvline(y.mean(), color="#d04a35", linestyle="--", label=f"Mean {y.mean():.2f}")
    ax.axvline(y.median(), color="#333333", linestyle=":", label=f"Median {y.median():.2f}")
    ax.set(title="Distribution of signal-strength target (Level)", xlabel="Level (units not specified)", ylabel="Number of observations")
    ax.legend()
    save_fig(fig, output_dir, "01_level_distribution.png")

    # Boxplots: overall and groups show spread and possible extreme points.
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    sns.boxplot(y=y, color="#69a9c7", ax=axes[0])
    axes[0].set(title="Level: overall boxplot", ylabel="Level")
    for ax, col in zip(axes[1:], ["NetworkTech", "Operatorname"]):
        if col in df and df[col].nunique(dropna=True) <= 12:
            sns.boxplot(data=df, x=col, y=TARGET, ax=ax, color="#90c4a0")
            ax.tick_params(axis="x", rotation=20)
            ax.set_title(f"Level by {col}")
        else:
            ax.set_visible(False)
    save_fig(fig, output_dir, "02_level_boxplots.png")

    # Missingness supports interpretation of correlations and model coverage.
    missing = df.isna().mean().mul(100).sort_values(ascending=False)
    missing = missing[missing > 0].head(20)
    if len(missing):
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(x=missing.values, y=missing.index, color="#d49b42", ax=ax)
        ax.set(title="Columns with the most missing values", xlabel="Missing records (%)", ylabel="Column")
        save_fig(fig, output_dir, "03_missingness.png")

    # Pearson correlation is calculated pairwise; sample sizes vary by pair.
    numeric = df.select_dtypes(include=np.number)
    useful = [c for c in numeric if numeric[c].nunique(dropna=True) > 1]
    if TARGET in useful:
        corr = numeric[useful].corr(method="pearson", min_periods=100)
        # Focus on target's strongest associations to keep the chart readable.
        ranked = corr[TARGET].dropna().abs().sort_values(ascending=False).head(18).index
        corr_small = corr.loc[ranked, ranked]
        fig, ax = plt.subplots(figsize=(13, 10))
        sns.heatmap(corr_small, cmap="vlag", center=0, vmin=-1, vmax=1,
                    square=True, linewidths=.25, ax=ax)
        ax.set_title("Pearson correlations: target and most associated numeric fields")
        save_fig(fig, output_dir, "04_correlation_heatmap.png")

    # Scatter/hexbin plots for important numeric relationships. The plot uses
    # only nonmissing pairs; no imputation is performed for descriptive EDA.
    scatter_features = [c for c in ["SNR", "LTERSSI", "CQI", "Speed", "Altitude", "ElapsedTime"] if c in df]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, col in zip(axes.flat, scatter_features):
        valid = df[[col, TARGET]].dropna()
        if len(valid) > 1500:
            hb = ax.hexbin(valid[col], valid[TARGET], gridsize=35, mincnt=1, cmap="viridis")
            fig.colorbar(hb, ax=ax, label="Observation density")
        else:
            sns.scatterplot(data=valid, x=col, y=TARGET, s=13, alpha=.4, ax=ax)
        ax.set_title(f"Level vs {col} (n={len(valid):,})")
    for ax in axes.flat[len(scatter_features):]:
        ax.set_visible(False)
    save_fig(fig, output_dir, "05_scatter_relationships.png")

    # Pair plot on a capped random sample; pairwise complete cases only.
    pair_cols = [c for c in [TARGET, "SNR", "Speed", "Altitude", "ElapsedTime"] if c in numeric]
    pair_data = df[pair_cols].dropna()
    if len(pair_data) >= 2 and len(pair_cols) >= 3:
        pair_data = pair_data.sample(min(1500, len(pair_data)), random_state=42)
        grid = sns.pairplot(pair_data, corner=True, diag_kind="hist",
                            plot_kws={"alpha": .35, "s": 12, "linewidth": 0})
        grid.fig.suptitle("Pair plot of Level and selected numeric predictors", y=1.02)
        grid.fig.savefig(output_dir / "06_pairplot.png", dpi=160, bbox_inches="tight")
        plt.close(grid.fig)

    # Category distributions can reveal group differences and imbalance.
    categories = [c for c in ["NetworkTech", "Operatorname", "Mobility", "State"] if c in df]
    if categories:
        fig, axes = plt.subplots(1, len(categories), figsize=(5 * len(categories), 5), squeeze=False)
        for ax, col in zip(axes[0], categories):
            order = df[col].value_counts().index
            sns.violinplot(data=df, x=col, y=TARGET, order=order, inner="quartile", cut=0, ax=ax)
            ax.tick_params(axis="x", rotation=25)
            ax.set_title(f"Level by {col}")
        save_fig(fig, output_dir, "07_group_distributions.png")

    # Concise report for reproducibility.
    q1, median, q3 = y.quantile([.25, .5, .75])
    iqr = q3 - q1
    outliers = int(((y < q1 - 1.5 * iqr) | (y > q3 + 1.5 * iqr)).sum())
    lines = [
        f"Rows: {len(df):,}", f"Columns: {df.shape[1]}",
        f"Exact duplicate rows: {int(df.duplicated().sum()):,}",
        f"Missing target rows: {int(df[TARGET].isna().sum()):,}",
        f"Target n: {len(y):,}", f"Target mean: {y.mean():.4f}",
        f"Target median: {median:.4f}", f"Target standard deviation: {y.std():.4f}",
        f"Target min/max: {y.min():.4f} / {y.max():.4f}",
        f"Target IQR: {q1:.4f} to {q3:.4f}",
        f"Target 1.5*IQR outlier count: {outliers:,} (flag only; not removed)",
        "\nPearson correlation with Level (pairwise available cases):",
    ]
    corr_target = numeric.corr(method="pearson", min_periods=100)[TARGET].drop(TARGET, errors="ignore").dropna()
    for col, val in corr_target.reindex(corr_target.abs().sort_values(ascending=False).index).head(15).items():
        lines.append(f"  {col}: r={val:.4f}; n={int(df[[col, TARGET]].dropna().shape[0]):,}")
    (output_dir / "eda_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nFigures and summary saved in: {output_dir.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", help="Path to raw_dataset.csv")
    parser.add_argument("--output", default="eda_outputs", help="Output folder for PNGs and summary")
    args = parser.parse_args()
    frame = load_data(args.csv_path)
    make_eda(frame, Path(args.output))


if __name__ == "__main__":
    main()
