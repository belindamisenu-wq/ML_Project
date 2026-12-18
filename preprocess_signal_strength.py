"""Leakage-safe preprocessing for the mobile network signal dataset.

Target defaults to Level because it is populated in the supplied CSV. Confirm
that it is the intended signal-strength measure before training a model.
Run locally with pandas, numpy, and scikit-learn installed.
"""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler


class IQRCapper(BaseEstimator, TransformerMixin):
    """Cap numeric predictor extremes using bounds learned on training data."""

    def fit(self, X, y=None):
        values = np.asarray(X, dtype=float)
        q1 = np.nanpercentile(values, 25, axis=0)
        q3 = np.nanpercentile(values, 75, axis=0)
        iqr = q3 - q1
        self.lower_ = q1 - 1.5 * iqr
        self.upper_ = q3 + 1.5 * iqr
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        """Keep numeric column names through the custom clipping step."""
        if input_features is None:
            return np.asarray([f"x{i}" for i in range(len(self.lower_))], dtype=object)
        return np.asarray(input_features, dtype=object)


def clean_text_and_duplicates(frame):
    """Normalize whitespace and remove only exact duplicate records."""
    frame = frame.copy()
    for col in frame.select_dtypes(include=["object", "str"]).columns:
        frame[col] = frame[col].str.strip().replace("", np.nan)
    before = len(frame)
    frame = frame.drop_duplicates().copy()
    print(f"Exact duplicate rows removed: {before - len(frame)}")
    return frame


def preprocess(csv_path, target="Level", group="SessionID", test_size=0.2,
               random_state=42):
    """Return fitted preprocessing and leakage-safe train/test arrays."""
    df = pd.read_csv(csv_path, low_memory=False)
    if target not in df.columns:
        raise ValueError(f"Target column {target!r} was not found.")
    if group not in df.columns:
        raise ValueError(f"Grouping column {group!r} was not found.")

    print("Original rows and columns:", df.shape)
    df = clean_text_and_duplicates(df)

    # Convert numeric-looking text columns only when nearly all populated
    # values parse as numbers. This keeps genuine category labels as text.
    for col in df.select_dtypes(include=["object", "str"]).columns:
        if col == target:
            continue
        converted = pd.to_numeric(df[col], errors="coerce")
        populated = df[col].notna().sum()
        if populated and converted.notna().sum() / populated >= 0.98:
            df[col] = converted

    # Numeric-valued cell and channel codes are labels, not quantities.
    # Preserve missing values as NaN while presenting these as categories.
    identifier_columns = [
        "Node", "CellID", "LAC", "PSC", "ARFCN", "SecondCell_NODE",
        "SecondCell_CELLID", "SecondCell_PSC", "SecondCell_ARFCN",
        "NLAC1", "NCell1", "NARFCN1",
    ]
    for col in identifier_columns:
        if col in df.columns:
            df[col] = df[col].map(lambda value: str(value) if pd.notna(value) else np.nan)

    df[target] = pd.to_numeric(df[target], errors="coerce")
    numeric_cols = df.select_dtypes(include=np.number).columns
    df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)

    # Report clear consistency checks. The file has no documented units/ranges,
    # so we report rather than silently alter questionable measurements.
    for col in ["Speed", "Accuracy"]:
        if col in df.columns:
            print(f"Negative {col} values:", int((df[col] < 0).sum()))
    print("Missing values by column (largest 20):")
    print(df.isna().sum().sort_values(ascending=False).head(20).to_string())

    missing_target = int(df[target].isna().sum())
    if missing_target:
        print(f"Rows dropped because target {target!r} is missing: {missing_target}")
        df = df.dropna(subset=[target]).copy()

    # These fields may contain contemporaneous signal measurements or
    # downstream performance results. Keep them excluded unless they are
    # genuinely available at prediction time; decide before evaluating.
    exclude = {
        target, group, "Timestamp", "Qual", "SNR", "CQI", "LTERSSI",
        "SecondCell_RSRP", "SecondCell_SNR", "NRxLev1", "NQual1",
        "DL_bitrate", "UL_bitrate", "PINGAVG", "PINGMIN", "PINGMAX",
        "PINGSTDEV", "PINGLOSS", "TESTDOWNLINK", "TESTUPLINK",
        "TESTDOWNLINKMAX", "TESTUPLINKMAX", "Test_Status",
    }
    feature_cols = [c for c in df.columns if c not in exclude]
    X, y, groups = df[feature_cols], df[target], df[group]

    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size,
                                 random_state=random_state)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))
    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx].copy(), y.iloc[test_idx].copy()

    numeric_features = X_train.select_dtypes(include=np.number).columns.tolist()
    categorical_features = [c for c in X_train.columns if c not in numeric_features]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("outlier_cap", IQRCapper()),
        ("scaler", RobustScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipe, numeric_features),
        ("categorical", categorical_pipe, categorical_features),
    ])

    # Crucial: learn imputation, clipping, scaling, and category levels using
    # training rows only. Test rows are transformed with those learned values.
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    print("Training rows:", len(X_train), " Test rows:", len(X_test))
    print("Training sessions:", groups.iloc[train_idx].nunique(),
          " Test sessions:", groups.iloc[test_idx].nunique())
    print("Processed shapes:", X_train_processed.shape, X_test_processed.shape)
    print("Target values were not scaled or capped.")

    return {
        "preprocessor": preprocessor,
        "X_train_raw": X_train,
        "X_test_raw": X_test,
        "X_train": X_train_processed,
        "X_test": X_test_processed,
        "y_train": y_train,
        "y_test": y_test,
        "feature_columns": feature_cols,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", help="Path to raw_dataset.csv")
    parser.add_argument("--target", default="Level")
    parser.add_argument("--group", default="SessionID")
    args = parser.parse_args()
    preprocess(Path(args.csv_path), target=args.target, group=args.group)
