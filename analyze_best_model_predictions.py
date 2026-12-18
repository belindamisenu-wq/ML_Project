"""Residual analysis for the saved best model (baseline Random Forest).

Run from the project folder:
  python analyze_best_model_predictions.py "C:\\path\\to\\raw_dataset.csv"

Uses existing regression_comparison/test_predictions.csv. It does not retrain
the model; those are predictions produced by the saved grouped test run.
"""

from pathlib import Path
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PREDICTION_FILE = Path("regression_comparison/test_predictions.csv")
OUTPUT_DIR = Path("best_model_analysis")
TARGET = "Level"
PRED_COL = "predicted_Random Forest"


def group_errors(data, column):
    if column not in data:
        return None
    rows = []
    for label, part in data.groupby(column, dropna=False):
        if len(part) < 20:
            continue
        e = part["residual"]
        rows.append({
            "group": str(label), "n": len(part),
            "MAE": e.abs().mean(), "RMSE": np.sqrt(np.mean(e ** 2)),
            "mean_error_pred_minus_actual": e.mean(),
            "overprediction_pct": 100 * (e > 0).mean(),
            "underprediction_pct": 100 * (e < 0).mean(),
        })
    return pd.DataFrame(rows).sort_values("MAE", ascending=False)


def main(csv_path):
    if not PREDICTION_FILE.exists():
        raise FileNotFoundError(
            "Run compare_regression_models.py first to create "
            "regression_comparison/test_predictions.csv."
        )
    predictions = pd.read_csv(PREDICTION_FILE)
    if PRED_COL not in predictions:
        raise ValueError(f"Expected winning-model column {PRED_COL!r} not found.")
    raw = pd.read_csv(csv_path, low_memory=False)
    if predictions["source_row_index"].max() >= len(raw):
        raise ValueError("Prediction row indices do not match the supplied source CSV.")

    # The source-row index was retained when the held-out predictions were
    # created, so this recovers the original network/session context.
    predictions["source_row_index"] = predictions["source_row_index"].astype(int)
    context = raw.copy()
    context.index.name = "source_row_index"
    data = predictions.merge(
        context.reset_index(), on="source_row_index", how="left", validate="one_to_one"
    )
    data["predicted_Level"] = data[PRED_COL]
    data["residual"] = data["predicted_Level"] - data["actual_Level"]
    data["absolute_error"] = data["residual"].abs()
    data["squared_error"] = data["residual"] ** 2
    data["error_direction"] = np.select(
        [data["residual"] > 0, data["residual"] < 0],
        ["overprediction", "underprediction"], default="exact"
    )
    data["actual_strength_quintile"] = pd.qcut(
        data["actual_Level"], q=5, duplicates="drop"
    ).astype(str)

    y, pred, residual = data["actual_Level"], data["predicted_Level"], data["residual"]
    mse = mean_squared_error(y, pred)
    rmse = np.sqrt(mse)
    stats = {
        "model": "Baseline Random Forest",
        "test_observations": len(data),
        "MAE": mean_absolute_error(y, pred), "MSE": mse, "RMSE": rmse,
        "R2": r2_score(y, pred),
        "mean_residual_pred_minus_actual": residual.mean(),
        "median_residual": residual.median(),
        "residual_std": residual.std(),
        "overprediction_count": int((residual > 0).sum()),
        "underprediction_count": int((residual < 0).sum()),
        "exact_prediction_count": int((residual == 0).sum()),
        "overprediction_pct": 100 * (residual > 0).mean(),
        "underprediction_pct": 100 * (residual < 0).mean(),
        "abs_error_p90": data["absolute_error"].quantile(.90),
        "abs_error_p95": data["absolute_error"].quantile(.95),
        "abs_error_max": data["absolute_error"].max(),
        "abs_error_gt_10_count": int((data["absolute_error"] > 10).sum()),
        "actual_predicted_correlation": y.corr(pred),
    }
    slope, intercept = np.polyfit(y, pred, 1)
    stats["calibration_slope_predicted_vs_actual"] = slope
    stats["calibration_intercept"] = intercept

    out = OUTPUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([stats]).to_csv(out / "overall_error_summary.csv", index=False)

    # Preserve every test observation and its contextual fields for review.
    data.sort_values("absolute_error", ascending=False).to_csv(
        out / "individual_prediction_errors.csv", index=False
    )
    data.nlargest(25, "absolute_error").to_csv(out / "worst_25_predictions.csv", index=False)

    group_tables = []
    for col in ["NetworkTech", "Operatorname", "Mobility", "State", "Node", "CellID"]:
        table = group_errors(data, col)
        if table is not None:
            table.insert(0, "grouping_variable", col)
            table.to_csv(out / f"errors_by_{col}.csv", index=False)
            group_tables.append(table)
    strength = group_errors(data.assign(_strength_group=data["actual_strength_quintile"]),
                            "_strength_group")
    strength.insert(0, "grouping_variable", "actual_strength_quintile")
    strength.to_csv(out / "errors_by_actual_strength.csv", index=False)

    # Actual-versus-predicted: 45-degree line is perfect agreement (y=x).
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y, pred, s=16, alpha=.35, color="#2878A5", edgecolors="none")
    low, high = min(y.min(), pred.min()), max(y.max(), pred.max())
    ax.plot([low, high], [low, high], "--", color="#B33A3A", linewidth=2,
            label="45° reference: predicted = actual")
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_aspect("equal", adjustable="box")
    ax.set(xlabel="Actual Level", ylabel="Predicted Level",
           title="Baseline Random Forest: actual vs predicted")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "actual_vs_predicted.png", dpi=180)
    plt.close(fig)

    # Residual pattern versus fitted value, with a zero-error reference.
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(pred, residual, s=16, alpha=.35, color="#2878A5", edgecolors="none")
    ax.axhline(0, color="#B33A3A", linestyle="--", linewidth=1.7, label="Zero error")
    ax.axhline(residual.mean(), color="#D58A35", linestyle=":", linewidth=1.7,
               label=f"Mean residual = {residual.mean():.2f}")
    ax.set(xlabel="Predicted Level", ylabel="Residual (predicted − actual)",
           title="Residuals versus predicted signal strength")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "residual_vs_predicted.png", dpi=180)
    plt.close(fig)

    # Error distribution: centered at zero indicates little average bias.
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(residual, bins=40, color="#5B9E78", edgecolor="white", alpha=.9)
    ax.axvline(0, color="#B33A3A", linestyle="--", label="Zero error")
    ax.axvline(residual.mean(), color="#D58A35", linestyle=":",
               label=f"Mean = {residual.mean():.2f}")
    ax.set(xlabel="Residual (predicted − actual Level)", ylabel="Number of observations",
           title="Distribution of held-out prediction errors")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "residual_distribution.png", dpi=180)
    plt.close(fig)

    # Error by context: small groups are excluded to avoid unstable summaries.
    display_groups = []
    for col in ["NetworkTech", "Operatorname", "Mobility"]:
        table = group_errors(data, col)
        if table is not None:
            table["label"] = col + ": " + table["group"]
            display_groups.append(table)
    if display_groups:
        plot_data = pd.concat(display_groups, ignore_index=True).sort_values("MAE")
        fig, ax = plt.subplots(figsize=(9, max(4, .35 * len(plot_data))))
        ax.barh(plot_data["label"], plot_data["MAE"], color="#8267A8")
        ax.set(xlabel="MAE in Level units", title="Prediction error by network context (groups n ≥ 20)")
        fig.tight_layout()
        fig.savefig(out / "mae_by_context.png", dpi=180)
        plt.close(fig)

    print("Overall held-out error summary:")
    for key, value in stats.items():
        print(f"{key}: {value:.4f}" if isinstance(value, (float, np.floating)) else f"{key}: {value}")
    print("\nHighest-error groups (n >= 20):")
    for table in group_tables:
        print(f"\n{table.iloc[0]['grouping_variable']}")
        print(table.head(5).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nWorst individual observations saved to {out / 'worst_25_predictions.csv'}")
    print(f"Plots and tables saved under: {out.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", help="Path to the source raw_dataset.csv")
    args = parser.parse_args()
    main(args.csv_path)
