"""Feature analysis for the mobile signal strength dataset.

Run locally from the project folder:
    python feature_selection_analysis.py "C:\\path\\to\\raw_dataset.csv"

Outputs: feature_analysis/correlations.csv, multicollinearity_pairs.csv,
permutation_importance.csv, and grouped_model_comparison.csv.
The analysis assumes Level is the response. Confirm its measurement meaning.
"""

from pathlib import Path
import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

TARGET = "Level"
GROUP = "SessionID"
RANDOM_STATE = 42
TOP_K = 12

# Radio readings can predict Level very well because they may be measured at
# the same time. They belong in the radio-aware experiment only. Throughput
# and ping outcomes are excluded because they are downstream QoE measures.
RADIO_FEATURES = {
    "Qual", "SNR", "CQI", "LTERSSI", "PSC", "ARFCN", "BANDWIDTH",
    "SecondCell_NODE", "SecondCell_CELLID", "SecondCell_RSRP",
    "SecondCell_SNR", "SecondCell_PSC", "SecondCell_ARFCN", "NTech1",
    "NCellid1", "NLAC1", "NCell1", "NARFCN1", "NRxLev1", "NQual1",
}
DOWNSTREAM_FEATURES = {
    "DL_bitrate", "UL_bitrate", "PINGAVG", "PINGMIN", "PINGMAX",
    "PINGSTDEV", "PINGLOSS", "TESTDOWNLINK", "TESTUPLINK",
    "TESTDOWNLINKMAX", "TESTUPLINKMAX", "Test_Status",
}
IDENTIFIERS = {"SessionID", "Timestamp", "ElapsedTime"}


def load_and_engineer(csv_path):
    df = pd.read_csv(csv_path, low_memory=False)
    for col in df.select_dtypes(include=["object", "str"]).columns:
        df[col] = df[col].str.strip().replace("", np.nan)
    for col in df.select_dtypes(include=["object", "str"]).columns:
        parsed = pd.to_numeric(df[col], errors="coerce")
        count = df[col].notna().sum()
        if count and parsed.notna().sum() / count >= 0.98:
            df[col] = parsed
    # These numeric-valued fields are labels/codes, not measured quantities.
    # Keep them as categories so scaling/distance arithmetic is not applied.
    for col in ["Node", "CellID", "LAC", "PSC", "ARFCN", "SecondCell_NODE",
                "SecondCell_CELLID", "SecondCell_PSC", "SecondCell_ARFCN",
                "NLAC1", "NCell1", "NARFCN1"]:
        if col in df:
            df[col] = df[col].map(lambda value: str(value) if pd.notna(value) else np.nan)
    for col in df.select_dtypes(include=np.number).columns:
        df[col] = df[col].replace([np.inf, -np.inf], np.nan)
    if TARGET not in df or GROUP not in df:
        raise ValueError(f"CSV must contain {TARGET!r} and {GROUP!r}.")
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.drop_duplicates().dropna(subset=[TARGET, GROUP]).copy()

    # Great-circle distance from the measured GPS point to the recorded node.
    coords = ["Latitude", "Longitude", "Node_Latitude", "Node_Longitude"]
    if all(c in df for c in coords):
        lat1, lon1 = np.radians(df["Latitude"]), np.radians(df["Longitude"])
        lat2, lon2 = np.radians(df["Node_Latitude"]), np.radians(df["Node_Longitude"])
        dlat, dlon = lat2 - lat1, lon2 - lon1
        a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
        df["DistanceToNode_m"] = 2 * 6_371_000 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

    # Cyclic time features preserve the midnight-to-23:00 neighborhood.
    if "Timestamp" in df:
        ts = pd.to_datetime(df["Timestamp"], format="%Y.%m.%d_%H.%M.%S", errors="coerce")
        hour = ts.dt.hour + ts.dt.minute / 60 + ts.dt.second / 3600
        df["TimeOfDay_sin"] = np.sin(2 * np.pi * hour / 24)
        df["TimeOfDay_cos"] = np.cos(2 * np.pi * hour / 24)
    return df


def get_feature_sets(df):
    available = set(df.columns)
    # These fields are plausible before a new signal reading is measured.
    operational = {
        "Longitude", "Latitude", "Speed", "Operatorname", "Node", "CellID",
        "NetworkTech", "Altitude", "Accuracy", "State", "Mobility",
        "Node_Longitude", "Node_Latitude", "DistanceToNode_m",
        "TimeOfDay_sin", "TimeOfDay_cos",
    }
    operational = sorted(operational & available)
    # Radio-aware diagnostic: adds contemporaneous radio readings. Compare it
    # separately because it is not a fair forecast if those readings are not
    # available at prediction time.
    radio_aware = sorted(set(operational) | (RADIO_FEATURES & available))
    return {"operational": operational, "radio_aware": radio_aware}


def make_pipeline(X, seed=RANDOM_STATE):
    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", RobustScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    prep = ColumnTransformer([
        ("num", num_pipe, numeric), ("cat", cat_pipe, categorical),
    ])
    model = ExtraTreesRegressor(
        n_estimators=30, max_depth=20, min_samples_leaf=5, max_features=0.8,
        random_state=seed, n_jobs=-1,
    )
    return Pipeline([("preprocess", prep), ("model", model)])


def evaluate_feature_set(df, name, features, n_splits=2):
    X, y, groups = df[features].copy(), df[TARGET], df[GROUP]
    splitter = GroupKFold(n_splits=min(n_splits, groups.nunique()))
    fold_rows, importance_rows = [], []

    for fold, (train_idx, test_idx) in enumerate(splitter.split(X, y, groups), 1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        g_train = groups.iloc[train_idx]

        # Nested group holdout inside the training fold ranks raw columns.
        # The outer fold is kept untouched until the final score is measured.
        inner_splitter = GroupShuffleSplit(n_splits=1, test_size=0.25,
                                           random_state=RANDOM_STATE + fold)
        inner_fit_idx, inner_val_idx = next(
            inner_splitter.split(X_train, y_train, groups=g_train)
        )
        rank_model = make_pipeline(X_train, RANDOM_STATE + fold)
        rank_model.fit(X_train.iloc[inner_fit_idx], y_train.iloc[inner_fit_idx])
        # Limit permutation scoring size to keep this repeated model analysis
        # practical. The untouched outer fold still evaluates the selected set.
        if len(inner_val_idx) > 400:
            rng = np.random.default_rng(RANDOM_STATE + fold)
            inner_val_idx = rng.choice(inner_val_idx, size=400, replace=False)
        perm = permutation_importance(
            rank_model, X_train.iloc[inner_val_idx], y_train.iloc[inner_val_idx],
            scoring="r2", n_repeats=1, random_state=RANDOM_STATE + fold,
            n_jobs=1,
        )
        ranks = pd.Series(perm.importances_mean, index=features).sort_values(ascending=False)
        for col, score in ranks.items():
            importance_rows.append({"experiment": name, "fold": fold,
                                    "feature": col, "permutation_importance_r2": score})
        selected = ranks.head(min(TOP_K, len(ranks))).index.tolist()

        # Full baseline and selected model are trained only on the outer train.
        full_model = make_pipeline(X_train, RANDOM_STATE + fold)
        full_model.fit(X_train, y_train)
        pred_full = full_model.predict(X_test)
        selected_model = make_pipeline(X_train[selected], RANDOM_STATE + fold)
        selected_model.fit(X_train[selected], y_train)
        pred_selected = selected_model.predict(X_test[selected])
        for label, pred in [("all_candidate_features", pred_full),
                            (f"top_{len(selected)}_selected_features", pred_selected)]:
            fold_rows.append({
                "experiment": name, "fold": fold, "model_features": label,
                "test_sessions": groups.iloc[test_idx].nunique(),
                "MAE": mean_absolute_error(y_test, pred),
                "RMSE": mean_squared_error(y_test, pred) ** 0.5,
                "R2": r2_score(y_test, pred),
            })

    return pd.DataFrame(fold_rows), pd.DataFrame(importance_rows)


def correlation_and_collinearity(df, features, output_dir):
    numeric_features = [c for c in features if pd.api.types.is_numeric_dtype(df[c])
                        and df[c].nunique(dropna=True) > 1]
    corr_data = df[numeric_features + [TARGET]].corr(method="pearson", min_periods=100)
    corr_to_target = corr_data[TARGET].drop(TARGET).dropna().sort_values(
        key=lambda s: s.abs(), ascending=False
    )
    corr_table = pd.DataFrame({
        "feature": corr_to_target.index,
        "pearson_r_with_Level": corr_to_target.values,
        "complete_pairs": [int(df[[c, TARGET]].dropna().shape[0]) for c in corr_to_target.index],
    })
    corr_table.to_csv(output_dir / "correlations.csv", index=False)

    pairs = []
    for i, a in enumerate(numeric_features):
        for b in numeric_features[i + 1:]:
            pair = df[[a, b]].dropna()
            if len(pair) < 100:
                continue
            r = pair[a].corr(pair[b])
            if abs(r) >= 0.80:
                pairs.append({"feature_1": a, "feature_2": b,
                              "pearson_r": r, "complete_pairs": len(pair)})
    pair_frame = pd.DataFrame(
        pairs, columns=["feature_1", "feature_2", "pearson_r", "complete_pairs"]
    )
    pair_frame.sort_values(
        "pearson_r", key=lambda s: s.abs(), ascending=False
    ).to_csv(output_dir / "multicollinearity_pairs.csv", index=False)

    # VIF on numeric predictors: median fill for diagnostic only, then OLS
    # least-squares R^2 against the remaining predictors. It is not a model.
    if numeric_features:
        numeric = df[numeric_features].replace([np.inf, -np.inf], np.nan)
        numeric = numeric.fillna(numeric.median()).astype(float)
        std = numeric.std(ddof=0)
        numeric = numeric.loc[:, std[std > 0].index]
        z = (numeric - numeric.mean()) / numeric.std(ddof=0)
        z = z.to_numpy()
        vif_rows = []
        for j, col in enumerate(numeric.columns):
            other = np.delete(z, j, axis=1)
            if other.shape[1] == 0:
                vif = 1.0
            else:
                coef = np.linalg.lstsq(np.column_stack([np.ones(len(other)), other]), z[:, j], rcond=None)[0]
                pred = np.column_stack([np.ones(len(other)), other]) @ coef
                ss_total = np.sum((z[:, j] - z[:, j].mean()) ** 2)
                r2 = 1 - np.sum((z[:, j] - pred) ** 2) / ss_total if ss_total else 0
                vif = 1 / max(1 - r2, 1e-10)
            vif_rows.append({"feature": col, "VIF": vif})
        pd.DataFrame(vif_rows).sort_values("VIF", ascending=False).to_csv(
            output_dir / "numeric_vif.csv", index=False
        )
    return corr_table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", help="Path to raw_dataset.csv")
    parser.add_argument("--output", default="feature_analysis")
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    df = load_and_engineer(args.csv_path)
    print(f"Rows={len(df):,}; columns={df.shape[1]}; sessions={df[GROUP].nunique()}")
    feature_sets = get_feature_sets(df)
    all_scores, all_importances = [], []
    for label, columns in feature_sets.items():
        if len(columns) < 2:
            warnings.warn(f"Not enough available features for {label}")
            continue
        print(f"Evaluating {label}: {len(columns)} candidate features")
        scores, importances = evaluate_feature_set(df, label, columns, n_splits=2)
        all_scores.append(scores)
        all_importances.append(importances)

    if all_scores:
        scores = pd.concat(all_scores, ignore_index=True)
        scores.to_csv(out / "grouped_model_comparison.csv", index=False)
        print("\nGrouped cross-validation performance (fold results):")
        print(scores.groupby(["experiment", "model_features"])[["MAE", "RMSE", "R2"]]
              .agg(["mean", "std"]).round(4).to_string())
    if all_importances:
        imp = pd.concat(all_importances, ignore_index=True)
        imp.groupby(["experiment", "feature"], as_index=False)["permutation_importance_r2"]\
           .mean().sort_values(["experiment", "permutation_importance_r2"],
                               ascending=[True, False]).to_csv(
                                   out / "permutation_importance.csv", index=False)
        print("\nMean fold-level permutation importances (top 12 each):")
        print(imp.groupby(["experiment", "feature"])["permutation_importance_r2"]
              .mean().groupby(level=0, group_keys=False).nlargest(12).round(5).to_string())

    # Correlation screen is performed on operational inputs, to avoid presenting
    # an always-available analysis as though it were an operational model.
    corr = correlation_and_collinearity(df, feature_sets["radio_aware"], out)
    print("\nRadio-aware numeric correlations with Level (may include simultaneous readings):")
    print(corr.head(15).to_string(index=False))
    print("\nConstant/near-constant columns (review as noninformative):")
    nunique = df.nunique(dropna=True).sort_values()
    print(nunique[nunique <= 1].to_string())
    print(f"\nAnalysis tables saved to: {out.resolve()}")


if __name__ == "__main__":
    main()
