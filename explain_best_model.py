"""Interpret the trained baseline Random Forest on the same test split.

Run from the project folder:
  python explain_best_model.py "C:\\path\\to\\raw_dataset.csv"

The model is refit deterministically using the shared preprocessing function
and saved test split. Outputs include grouped tree importance, holdout
permutation importance, partial dependence, predictions, and optional SHAP.
SHAP is attempted only if the shap package is installed.
"""

from pathlib import Path
import argparse
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from joblib import dump
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from sklearn.pipeline import Pipeline

from preprocess_signal_strength import preprocess

OUTPUT_DIR = Path("explainability_results")
SEED = 42


def transformed_to_raw_name(transformed_name, raw_columns):
    """Map one-hot feature names back to their original source column."""
    name = transformed_name.split("__")[-1]
    matches = [c for c in raw_columns
               if name == c or name.startswith(c + "_")]
    return max(matches, key=len) if matches else name


def main(csv_path):
    data = preprocess(csv_path, target="Level", group="SessionID")
    X_train, X_test = data["X_train_raw"], data["X_test_raw"]
    y_train, y_test = data["y_train"], data["y_test"]

    forest = RandomForestRegressor(
        n_estimators=80, min_samples_leaf=2, max_features=0.8,
        random_state=SEED, n_jobs=-1,
    )
    model = Pipeline([
        ("preprocess", data["preprocessor"]),
        ("forest", forest),
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    # Ensure this deterministic refit matches the previously evaluated winner.
    saved_path = Path("regression_comparison/test_predictions.csv")
    if saved_path.exists():
        saved = pd.read_csv(saved_path)
        if "predicted_Random Forest" in saved:
            same = np.allclose(predictions, saved["predicted_Random Forest"].to_numpy(),
                               rtol=1e-8, atol=1e-8)
            print("Refit predictions match saved evaluation:", same)
            if not same:
                warnings.warn("Refit differs from the saved test predictions.")

    out = OUTPUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    dump(model, out / "best_random_forest.joblib")
    pd.DataFrame({
        "source_row_index": y_test.index,
        "actual_Level": y_test.to_numpy(),
        "predicted_Level": predictions,
        "residual_predicted_minus_actual": predictions - y_test.to_numpy(),
    }).to_csv(out / "explained_test_predictions.csv", index=False)

    # Mean decrease in impurity from the fitted forest. Sum category-level
    # dummy importances to report one value per original variable.
    transformer = model.named_steps["preprocess"]
    encoded_names = transformer.get_feature_names_out()
    importances = model.named_steps["forest"].feature_importances_
    encoded_table = pd.DataFrame({"encoded_feature": encoded_names,
                                  "MDI_importance": importances})
    encoded_table["feature"] = encoded_table["encoded_feature"].map(
        lambda item: transformed_to_raw_name(item, X_train.columns)
    )
    mdi = encoded_table.groupby("feature", as_index=False)["MDI_importance"].sum()
    mdi = mdi.sort_values("MDI_importance", ascending=False)
    mdi.to_csv(out / "grouped_tree_importance.csv", index=False)
    encoded_table.sort_values("MDI_importance", ascending=False).to_csv(
        out / "encoded_tree_importance.csv", index=False
    )

    # Permute original columns on a reproducible test sample. This preserves
    # one-hot groups and gives a model-agnostic holdout importance estimate.
    n_perm = min(1500, len(X_test))
    sample = X_test.sample(n=n_perm, random_state=SEED)
    y_sample = y_test.loc[sample.index]
    perm = permutation_importance(
        model, sample, y_sample, scoring="neg_root_mean_squared_error",
        n_repeats=3, random_state=SEED, n_jobs=1,
    )
    perm_table = pd.DataFrame({
        "feature": X_test.columns,
        "permutation_mean_RMSE_increase": perm.importances_mean,
        "permutation_std": perm.importances_std,
    }).sort_values("permutation_mean_RMSE_increase", ascending=False)
    perm_table.to_csv(out / "permutation_importance.csv", index=False)

    # Explain the highest-error test record by one-feature-at-a-time
    # perturbations around the training-fold median/mode. This is a local
    # sensitivity analysis (not additive SHAP and not a causal effect).
    worst_pos = int(np.argmax(np.abs(predictions - y_test.to_numpy())))
    local_row = X_test.iloc[[worst_pos]].copy()
    local_prediction = float(predictions[worst_pos])
    local_features = perm_table.head(8)["feature"].tolist()
    local_rows = []
    for feature in local_features:
        changed = local_row.copy()
        if pd.api.types.is_numeric_dtype(X_train[feature]):
            reference_value = X_train[feature].median()
        else:
            modes = X_train[feature].mode(dropna=True)
            reference_value = modes.iloc[0] if len(modes) else np.nan
        changed.loc[:, feature] = reference_value
        changed_prediction = float(model.predict(changed)[0])
        local_rows.append({
            "feature": feature,
            "observed_value": local_row.iloc[0][feature],
            "reference_median_or_mode": reference_value,
            "prediction_with_feature_at_reference": changed_prediction,
            "observed_prediction": local_prediction,
            "prediction_change_from_observed_to_reference": changed_prediction - local_prediction,
        })
    local_table = pd.DataFrame(local_rows).sort_values(
        "prediction_change_from_observed_to_reference", key=lambda s: s.abs()
    )
    local_table.to_csv(out / "worst_case_local_perturbation.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    local_plot = local_table.sort_values("prediction_change_from_observed_to_reference")
    bar_colors = ["#C65B4B" if x > 0 else "#367FA5"
                  for x in local_plot["prediction_change_from_observed_to_reference"]]
    ax.barh(local_plot["feature"],
            local_plot["prediction_change_from_observed_to_reference"],
            color=bar_colors)
    ax.axvline(0, color="black", linewidth=.8)
    ax.set(xlabel="Prediction after replacing this value with train median/mode − original prediction",
           title="Local one-feature perturbations for the worst-error test record")
    fig.tight_layout()
    fig.savefig(out / "worst_case_local_perturbation.png", dpi=180)
    plt.close(fig)

    # Plot grouped impurity and permutation importance side by side.
    top = perm_table.head(12)["feature"].tolist()
    plot_data = perm_table.set_index("feature").loc[top].sort_values(
        "permutation_mean_RMSE_increase"
    )
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(plot_data.index, plot_data["permutation_mean_RMSE_increase"],
            xerr=plot_data["permutation_std"], color="#367FA5", capsize=3)
    ax.axvline(0, color="black", linewidth=.8)
    ax.set(xlabel="Increase in holdout RMSE when feature is permuted (Level units)",
           title="Baseline Random Forest: holdout permutation importance")
    fig.tight_layout()
    fig.savefig(out / "permutation_importance.png", dpi=180)
    plt.close(fig)

    mdi_plot = mdi.head(12).sort_values("MDI_importance")
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(mdi_plot["feature"], mdi_plot["MDI_importance"], color="#7A9C58")
    ax.set(xlabel="Summed tree impurity importance", title="Baseline Random Forest: grouped tree importance")
    fig.tight_layout()
    fig.savefig(out / "grouped_tree_importance.png", dpi=180)
    plt.close(fig)

    # Partial dependence for available continuous/context features. These are
    # model-average associations, not causal effects or individual responses.
    numeric_context = [c for c in ["Longitude", "Latitude", "Speed", "Altitude",
                                   "Accuracy", "Node_Longitude", "Node_Latitude"]
                       if c in X_test and pd.api.types.is_numeric_dtype(X_test[c])
                       and X_test[c].nunique(dropna=True) > 1]
    pdp_features = numeric_context[:4]
    if pdp_features:
        pdp_sample = X_test.sample(n=min(1200, len(X_test)), random_state=SEED)
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        PartialDependenceDisplay.from_estimator(
            model, pdp_sample, features=pdp_features, kind="average",
            grid_resolution=20, n_jobs=1, ax=axes,
        )
        fig.suptitle("Partial dependence: average model response to context features")
        fig.tight_layout()
        fig.savefig(out / "partial_dependence.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

    # Optional TreeSHAP global and local explanations. SHAP is not a required
    # base dependency; install shap in the local environment to create these.
    shap_status = out / "shap_status.txt"
    try:
        import shap
        background_count = min(80, len(data["X_train"]))
        explain_count = min(120, len(data["X_test"]))
        rng = np.random.default_rng(SEED)
        bg_rows = rng.choice(data["X_train"].shape[0], background_count, replace=False)
        ex_rows = rng.choice(data["X_test"].shape[0], explain_count, replace=False)
        background = data["X_train"][bg_rows]
        explain_x = data["X_test"][ex_rows]
        if hasattr(background, "toarray"):
            background = background.toarray()
            explain_x = explain_x.toarray()
        shap_explainer = shap.TreeExplainer(model.named_steps["forest"], data=background)
        shap_values = shap_explainer.shap_values(explain_x, check_additivity=False)
        feature_names = transformer.get_feature_names_out()
        shap.summary_plot(shap_values, explain_x, feature_names=feature_names,
                          max_display=15, show=False)
        plt.tight_layout()
        plt.savefig(out / "shap_summary.png", dpi=180, bbox_inches="tight")
        plt.close()

        mean_abs = np.abs(shap_values).mean(axis=0)
        shap_encoded = pd.DataFrame({"encoded_feature": feature_names,
                                     "mean_abs_SHAP": mean_abs})
        shap_encoded["feature"] = shap_encoded["encoded_feature"].map(
            lambda item: transformed_to_raw_name(item, X_train.columns)
        )
        shap_grouped = shap_encoded.groupby("feature", as_index=False)["mean_abs_SHAP"].sum()
        shap_grouped.sort_values("mean_abs_SHAP", ascending=False).to_csv(
            out / "grouped_shap_importance.csv", index=False
        )

        # Explain one held-out record with the largest residual.
        local_pos = int(np.argmax(np.abs(
            predictions[ex_rows] - y_test.iloc[ex_rows].to_numpy()
        )))
        local = shap.Explanation(
            values=shap_values[local_pos],
            base_values=np.asarray(shap_explainer.expected_value).reshape(-1)[0],
            data=explain_x[local_pos], feature_names=feature_names,
        )
        shap.plots.waterfall(local, max_display=12, show=False)
        plt.tight_layout()
        plt.savefig(out / "shap_worst_case_waterfall.png", dpi=180, bbox_inches="tight")
        plt.close()
        shap_status.write_text(
            "SHAP ran successfully. Values are for a sampled background and sampled test records.\n",
            encoding="utf-8",
        )
    except ImportError:
        shap_status.write_text(
            "SHAP was not run because the shap package is not installed. "
            "Install it with: python -m pip install shap\n",
            encoding="utf-8",
        )
        print("SHAP skipped: package not installed; permutation importance and PDP were generated.")
    except Exception as exc:
        shap_status.write_text(f"SHAP was available but failed: {type(exc).__name__}: {exc}\n",
                               encoding="utf-8")
        print(f"SHAP failed; other explanations were saved: {type(exc).__name__}: {exc}")

    print("\nTop grouped tree importance:")
    print(mdi.head(12).to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print("\nHoldout permutation importance:")
    print(perm_table.head(12).to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print(f"\nExplanation outputs saved under: {out.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", help="Path to raw_dataset.csv")
    args = parser.parse_args()
    main(args.csv_path)
