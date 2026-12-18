"""Leakage-safe tuning of Decision Tree, Random Forest, and linear SVR.

Run locally from the project folder:
  python tune_regression_models.py "C:\\path\\to\\raw_dataset.csv"

Uses the same target, predictors, preprocessing rules, and GroupShuffleSplit
seed as compare_regression_models.py. CV is grouped by SessionID and is
performed only within the training partition. The test set is scored once at
the end and is never used to choose hyperparameters.
"""

from pathlib import Path
import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    GroupKFold, GroupShuffleSplit, GridSearchCV, RandomizedSearchCV,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler
from sklearn.svm import LinearSVR
from sklearn.tree import DecisionTreeRegressor

TARGET = "Level"
GROUP = "SessionID"
SEED = 42


class IQRCapper(BaseEstimator, TransformerMixin):
    """Clip numeric predictors at IQR bounds learned from the current fit fold."""
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        q1 = np.nanpercentile(X, 25, axis=0)
        q3 = np.nanpercentile(X, 75, axis=0)
        iqr = q3 - q1
        self.lower_ = q1 - 1.5 * iqr
        self.upper_ = q3 + 1.5 * iqr
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)


def load_features(csv_path):
    """Load raw CSV and prepare columns without fitting data statistics."""
    df = pd.read_csv(csv_path, low_memory=False)
    for col in df.select_dtypes(include=["object", "str"]).columns:
        df[col] = df[col].str.strip().replace("", np.nan)
    for col in df.select_dtypes(include=["object", "str"]).columns:
        converted = pd.to_numeric(df[col], errors="coerce")
        count = df[col].notna().sum()
        if count and converted.notna().sum() / count >= 0.98:
            df[col] = converted

    # Cell, node, and channel numbers are identifiers, so handle as categories.
    id_columns = [
        "Node", "CellID", "LAC", "PSC", "ARFCN", "SecondCell_NODE",
        "SecondCell_CELLID", "SecondCell_PSC", "SecondCell_ARFCN",
        "NLAC1", "NCell1", "NARFCN1",
    ]
    for col in id_columns:
        if col in df:
            df[col] = df[col].map(lambda v: str(v) if pd.notna(v) else np.nan)
    for col in df.select_dtypes(include=np.number).columns:
        df[col] = df[col].replace([np.inf, -np.inf], np.nan)
    if TARGET not in df or GROUP not in df:
        raise ValueError(f"The CSV must contain {TARGET!r} and {GROUP!r}.")
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.drop_duplicates().dropna(subset=[TARGET, GROUP]).copy()

    # Match the project preprocessing: avoid same-time signal readings and
    # downstream throughput/ping results as predictors.
    excluded = {
        TARGET, GROUP, "Timestamp", "Qual", "SNR", "CQI", "LTERSSI",
        "SecondCell_RSRP", "SecondCell_SNR", "NRxLev1", "NQual1",
        "DL_bitrate", "UL_bitrate", "PINGAVG", "PINGMIN", "PINGMAX",
        "PINGSTDEV", "PINGLOSS", "TESTDOWNLINK", "TESTUPLINK",
        "TESTDOWNLINKMAX", "TESTUPLINKMAX", "Test_Status",
    }
    feature_columns = [c for c in df.columns if c not in excluded]
    return df[feature_columns].copy(), df[TARGET].copy(), df[GROUP].copy()


def make_pipeline(X, estimator):
    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("outlier_cap", IQRCapper()),
        ("scaler", RobustScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    prep = ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical),
    ])
    return Pipeline([("preprocess", prep), ("estimator", estimator)])


def make_estimators():
    svr = TransformedTargetRegressor(
        regressor=LinearSVR(C=1.0, epsilon=0.1, max_iter=20000, random_state=SEED),
        transformer=StandardScaler(),
    )
    return {
        "Decision Tree": DecisionTreeRegressor(
            max_depth=None, min_samples_leaf=2, random_state=SEED
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=80, min_samples_leaf=2, max_features=0.8,
            random_state=SEED, n_jobs=-1
        ),
        "SVR (linear kernel)": svr,
    }


def search_configurations():
    """Return search approach and parameter spaces for each estimator."""
    decision_tree_grid = {
        "estimator__max_depth": [None, 12, 25],
        "estimator__min_samples_split": [2, 10],
        "estimator__min_samples_leaf": [1, 4],
        "estimator__max_features": [None, 0.7],
    }
    random_forest_distributions = {
        "estimator__n_estimators": [30, 50, 80],
        "estimator__max_depth": [None, 15, 30],
        "estimator__min_samples_split": [2, 5, 10],
        "estimator__min_samples_leaf": [1, 2, 5],
        "estimator__max_features": [0.5, 0.8, 1.0],
        "estimator__bootstrap": [True, False],
    }
    svr_distributions = {
        "estimator__regressor__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100],
        "estimator__regressor__epsilon": [0.01, 0.05, 0.1, 0.2, 0.4, 0.7],
        "estimator__regressor__loss": [
            "epsilon_insensitive", "squared_epsilon_insensitive"
        ],
    }
    return {
        "Decision Tree": ("grid", decision_tree_grid),
        "Random Forest": ("random", random_forest_distributions),
        "SVR (linear kernel)": ("random", svr_distributions),
    }


def metrics(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": mean_squared_error(y_true, y_pred) ** 0.5,
        "R2": r2_score(y_true, y_pred),
    }


def run(csv_path, output_dir="tuning_results", cv_folds=5,
        rf_iterations=2, svr_iterations=2):
    X, y, groups = load_features(csv_path)
    # Reserve whole sessions for the final test. This test partition is not
    # passed to either search object, preprocessing fit, or CV scorer.
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))
    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx].copy(), y.iloc[test_idx].copy()
    groups_train = groups.iloc[train_idx]
    cv = GroupKFold(n_splits=min(cv_folds, groups_train.nunique()))

    base_estimators = make_estimators()
    configs = search_configurations()
    tuned_models, search_rows, metric_rows = {}, [], []

    for name, base_estimator in base_estimators.items():
        print(f"\nTuning {name} using grouped CV on training sessions only...")
        base_pipeline = make_pipeline(X_train, base_estimator)
        approach, params = configs[name]
        if approach == "grid":
            search = GridSearchCV(
                estimator=base_pipeline, param_grid=params,
                scoring="neg_root_mean_squared_error", cv=cv,
                refit=True, n_jobs=1, return_train_score=True,
                error_score="raise",
            )
        else:
            n_iter = rf_iterations if name == "Random Forest" else svr_iterations
            search = RandomizedSearchCV(
                estimator=base_pipeline, param_distributions=params,
                n_iter=n_iter, scoring="neg_root_mean_squared_error", cv=cv,
                refit=True, random_state=SEED, n_jobs=1,
                return_train_score=True, error_score="raise",
            )

        started = time.perf_counter()
        search.fit(X_train, y_train, groups=groups_train)
        elapsed = time.perf_counter() - started
        tuned_models[name] = search.best_estimator_

        # Evaluate both default and tuned estimator on exactly the same holdout.
        baseline = make_pipeline(X_train, base_estimator)
        baseline.fit(X_train, y_train)
        baseline_pred = baseline.predict(X_test)
        tuned_pred = search.best_estimator_.predict(X_test)
        for stage, pred in [("before_tuning", baseline_pred), ("after_tuning", tuned_pred)]:
            metric_rows.append({"model": name, "stage": stage, **metrics(y_test, pred)})

        search_rows.append({
            "model": name,
            "search_method": "GridSearchCV" if approach == "grid" else "RandomizedSearchCV",
            "best_cv_RMSE": -search.best_score_,
            "best_cv_train_RMSE": -search.cv_results_["mean_train_score"][search.best_index_],
            "cv_train_validation_RMSE_gap": (
                -search.best_score_
                + search.cv_results_["mean_train_score"][search.best_index_]
            ),
            "search_fit_seconds": elapsed,
            "best_parameters": json.dumps(search.best_params_, default=str),
        })
        print(f"Best CV RMSE: {-search.best_score_:.4f}")
        print("Best parameters:", search.best_params_)
        print("Held-out baseline:", metrics(y_test, baseline_pred))
        print("Held-out tuned:", metrics(y_test, tuned_pred))

        # Persist fold-level search results for diagnosing train/validation gaps.
        cv_frame = pd.DataFrame(search.cv_results_)
        cv_frame.insert(0, "model", name)
        safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        cv_frame.to_csv(out / f"{safe_name}_cv_results.csv", index=False)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    metric_frame = pd.DataFrame(metric_rows)
    metric_frame.to_csv(out / "before_after_test_metrics.csv", index=False)
    search_frame = pd.DataFrame(search_rows)
    search_frame.to_csv(out / "best_search_results.csv", index=False)

    # Save predictions after all choices have been made without consulting
    # test outcomes. Prediction CSV supports residual analysis and plotting.
    prediction_data = {"source_row_index": y_test.index, "actual_Level": y_test.to_numpy()}
    for name, model in tuned_models.items():
        key = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        prediction_data[f"tuned_{key}"] = model.predict(X_test)
    pd.DataFrame(prediction_data).to_csv(out / "tuned_test_predictions.csv", index=False)

    print("\nBefore/after performance on the same untouched grouped test set:")
    print(metric_frame.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nSaved reports to: {out.resolve()}")
    return metric_frame, search_frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", help="Path to raw_dataset.csv")
    parser.add_argument("--output", default="tuning_results")
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument("--rf-iterations", type=int, default=2)
    parser.add_argument("--svr-iterations", type=int, default=2)
    args = parser.parse_args()
    run(args.csv_path, args.output, args.cv_folds,
        args.rf_iterations, args.svr_iterations)
