"""Compare five regressors on the same leakage-aware, session-based split.

Run from this project folder:
  python compare_regression_models.py "C:\\path\\to\\raw_dataset.csv"

Requires preprocess_signal_strength.py in the same folder. Results and test
predictions are saved under regression_comparison/.
"""

from pathlib import Path
import argparse
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import LinearSVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler

from preprocess_signal_strength import preprocess


def predict_in_batches(model, X, batch_size=256):
    """Bound memory use for KNN distance calculations at prediction time."""
    predictions = []
    for start in range(0, X.shape[0], batch_size):
        predictions.append(model.predict(X[start:start + batch_size]))
    return np.concatenate(predictions)


def compare(csv_path, output_dir="regression_comparison"):
    # preprocess() performs exact duplicate removal, conservative checks,
    # grouped train/test splitting, train-only imputation/capping/scaling and
    # category encoding. Every estimator receives these same arrays.
    data = preprocess(csv_path, target="Level", group="SessionID")
    X_train, X_test = data["X_train"], data["X_test"]
    y_train, y_test = data["y_train"], data["y_test"]

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(
            max_depth=None, min_samples_leaf=2, random_state=42
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=80, min_samples_leaf=2, max_features=0.8,
            random_state=42, n_jobs=-1
        ),
        # Linear-kernel SVR scales better than exact RBF SVR on ~25k rows.
        "SVR (linear kernel)": TransformedTargetRegressor(
            regressor=LinearSVR(
                C=1.0, epsilon=0.1, max_iter=20000, random_state=42
            ),
            transformer=StandardScaler(),
        ),
        "KNN Regressor": KNeighborsRegressor(
            n_neighbors=7, weights="distance", metric="minkowski",
            p=2, algorithm="brute", n_jobs=-1
        ),
    }

    rows, prediction_columns = [], {"actual_Level": np.asarray(y_test)}
    for name, model in models.items():
        started = time.perf_counter()
        model.fit(X_train, y_train)
        if name == "KNN Regressor":
            prediction = predict_in_batches(model, X_test)
        else:
            prediction = model.predict(X_test)
        elapsed = time.perf_counter() - started

        rows.append({
            "model": name,
            "MAE": mean_absolute_error(y_test, prediction),
            "RMSE": mean_squared_error(y_test, prediction) ** 0.5,
            "R2": r2_score(y_test, prediction),
            "fit_and_predict_seconds": elapsed,
        })
        prediction_columns[f"predicted_{name}"] = prediction
        print(f"{name}: MAE={rows[-1]['MAE']:.4f}, "
              f"RMSE={rows[-1]['RMSE']:.4f}, R2={rows[-1]['R2']:.4f}, "
              f"time={elapsed:.1f}s")

    results = pd.DataFrame(rows).sort_values("RMSE")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    results.to_csv(out / "model_metrics.csv", index=False)
    pred_df = pd.DataFrame(prediction_columns, index=y_test.index)
    pred_df.index.name = "source_row_index"
    pred_df.to_csv(out / "test_predictions.csv")

    print("\nModels use an identical session-grouped holdout split and identical "
          "preprocessing. Lower MAE/RMSE is better; higher R2 is better.")
    print(results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSaved metrics and predictions to: {out.resolve()}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", help="Path to raw_dataset.csv")
    parser.add_argument("--output", default="regression_comparison")
    args = parser.parse_args()
    compare(args.csv_path, args.output)
