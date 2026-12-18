"""Score saved predictions from baseline and tuned regression runs.

Run locally after compare_regression_models.py and tune_regression_models.py:
  python evaluate_saved_models.py

Writes a complete MAE/MSE/RMSE/R2 table and model-comparison figures under
evaluation_results/.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


BASELINE_FILE = Path("regression_comparison/test_predictions.csv")
TUNED_FILE = Path("tuning_results/tuned_test_predictions.csv")
OUTPUT_DIR = Path("evaluation_results")


def score(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "R2": r2_score(y_true, y_pred),
    }


def main():
    if not BASELINE_FILE.exists() or not TUNED_FILE.exists():
        raise FileNotFoundError(
            "Run compare_regression_models.py and tune_regression_models.py first."
        )
    baseline = pd.read_csv(BASELINE_FILE)
    tuned = pd.read_csv(TUNED_FILE)
    if "actual_Level" not in baseline or "actual_Level" not in tuned:
        raise ValueError("Both prediction files must contain actual_Level.")

    # Ensure the baseline and tuned predictions refer to the same test records.
    if "source_row_index" in baseline and "source_row_index" in tuned:
        if baseline["source_row_index"].tolist() != tuned["source_row_index"].tolist():
            raise ValueError("Baseline and tuned predictions have different test rows/order.")
    y = baseline["actual_Level"].to_numpy()
    if not np.allclose(y, tuned["actual_Level"].to_numpy(), equal_nan=True):
        raise ValueError("Baseline and tuned actual target values do not match.")

    prediction_columns = {
        "Linear Regression (baseline)": "predicted_Linear Regression",
        "Decision Tree (baseline)": "predicted_Decision Tree",
        "Random Forest (baseline)": "predicted_Random Forest",
        "SVR linear (baseline)": "predicted_SVR (linear kernel)",
        "KNN (baseline)": "predicted_KNN Regressor",
    }
    rows, predictions = [], {}
    for model_name, col in prediction_columns.items():
        if col not in baseline:
            raise ValueError(f"Missing prediction column {col!r} in {BASELINE_FILE}.")
        pred = baseline[col].to_numpy()
        rows.append({"model": model_name, "stage": "baseline", **score(y, pred)})
        predictions[model_name] = pred

    tuned_columns = {
        "Decision Tree (tuned)": "tuned_decision_tree",
        "Random Forest (tuned)": "tuned_random_forest",
        "SVR linear (tuned)": "tuned_svr_linear_kernel",
    }
    for model_name, col in tuned_columns.items():
        if col not in tuned:
            raise ValueError(f"Missing prediction column {col!r} in {TUNED_FILE}.")
        pred = tuned[col].to_numpy()
        rows.append({"model": model_name, "stage": "tuned", **score(y, pred)})
        predictions[model_name] = pred

    results = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_DIR / "all_model_metrics.csv", index=False)
    print(f"Held-out records scored: {len(y):,}")
    print(results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Four metric panels: MAE, MSE, RMSE, and R2 have different scales.
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    for ax, metric in zip(axes.flat, ["MAE", "MSE", "RMSE", "R2"]):
        ordered = results.sort_values(metric, ascending=(metric != "R2"))
        colors = ["#2878A5" if "baseline" in s else "#D58A35" for s in ordered["stage"]]
        bars = ax.barh(ordered["model"], ordered[metric], color=colors)
        ax.invert_yaxis()
        ax.set_title(metric + (" (lower is better)" if metric != "R2" else " (higher is better)"))
        ax.set_xlabel(metric)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
        ax.margins(x=0.18)
    fig.suptitle("Baseline and tuned model scores on the same held-out sessions", fontsize=15)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "metric_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Prediction quality for the empirically best model by RMSE.
    winner = results.iloc[0]["model"]
    winner_pred = predictions[winner]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y, winner_pred, s=14, alpha=0.35, color="#2676A8")
    low, high = min(y.min(), winner_pred.min()), max(y.max(), winner_pred.max())
    ax.plot([low, high], [low, high], linestyle="--", color="#B33A3A", label="Ideal prediction")
    ax.set(xlabel="Actual Level", ylabel="Predicted Level",
           title=f"Actual vs predicted: {winner}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "best_model_actual_vs_predicted.png", dpi=180)
    plt.close(fig)

    # Error distributions reveal bias and whether a few cases dominate RMSE.
    residuals = pd.DataFrame({name: pred - y for name, pred in predictions.items()})
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.boxplot([residuals[c].to_numpy() for c in residuals.columns],
               tick_labels=list(residuals.columns), showfliers=False)
    ax.axhline(0, color="#B33A3A", linestyle="--", linewidth=1)
    ax.set_ylabel("Prediction error (predicted − actual Level)")
    ax.set_title("Held-out residual distributions (central 99% shown)")
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "residual_comparison.png", dpi=180)
    plt.close(fig)

    # Combine tuning CV gaps to support overfit discussion.
    cv_path = Path("tuning_results/best_search_results.csv")
    if cv_path.exists():
        cv = pd.read_csv(cv_path)
        cv.to_csv(OUTPUT_DIR / "tuning_cv_diagnostics.csv", index=False)
        print("\nGrouped CV train/validation RMSE diagnostics:")
        print(cv[["model", "best_cv_train_RMSE", "best_cv_RMSE",
                  "cv_train_validation_RMSE_gap"]]
              .to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nCharts and metrics saved under: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
