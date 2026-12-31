"""Reusable data loading and preprocessing functions."""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple
import re

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_CANDIDATES = ["Time_taken (min)", "Time_taken(min)", "Time_taken_min"]
NUMERIC_CANDIDATES = [
    "distance_km",
    "Delivery_person_Age",
    "Delivery_person_Ratings",
    "Vehicle_condition",
    "multiple_deliveries",
    "order_hour",
]
CATEGORICAL_CANDIDATES = [
    "Weather_conditions",
    "Road_traffic_density",
    "Type_of_order",
    "Type_of_vehicle",
    "Festival",
    "City",
]


def find_target_column(columns: List[str]) -> str:
    """Return the delivery-time target column from supported dataset variants."""
    for candidate in TARGET_CANDIDATES:
        if candidate in columns:
            return candidate
    raise ValueError(
        "Delivery-time target not found. Expected one of: " + ", ".join(TARGET_CANDIDATES)
    )


def parse_order_hour(series: pd.Series) -> pd.Series:
    """Extract hour from strings such as '21:55'; invalid values become NaN."""
    cleaned = series.astype("string").str.strip()
    cleaned = cleaned.replace({"nan": pd.NA, "NaN": pd.NA, "None": pd.NA, "": pd.NA, "null": pd.NA})
    extracted = cleaned.str.extract(r"^(\d{1,2}):\d{2}", expand=False)
    hour = pd.to_numeric(extracted, errors="coerce")
    return hour.where(hour.between(0, 23))


def load_and_prepare_data(
    csv_path: str | Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, List[str], List[str], str, dict]:
    """Load, clean and select available features without using post-outcome leakage.

    `delivery_speed` is intentionally excluded because it is derived from the target.
    ID columns and raw GPS coordinates are also excluded; `distance_km` is used instead.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\nRun `python download_dataset.py` first, "
            "or place the CSV at data/zomato_cleaned.csv."
        )

    df = pd.read_csv(path)
    original_rows = len(df)
    df.columns = [str(column).strip() for column in df.columns]
    target_col = find_target_column(df.columns.tolist())

    missing_tokens = {"": np.nan, "NaN": np.nan, "nan": np.nan, "None": np.nan, "null": np.nan}
    object_columns = df.select_dtypes(include=["object", "string"]).columns
    for column in object_columns:
        df[column] = df[column].replace(missing_tokens)
        df[column] = df[column].map(lambda value: value.strip() if isinstance(value, str) else value)

    time_col = next(
        (column for column in ["Time_Orderd", "Time_Ordered", "Order_Time"] if column in df.columns),
        None,
    )
    if time_col:
        df["order_hour"] = parse_order_hour(df[time_col])

    numeric_features = [column for column in NUMERIC_CANDIDATES if column in df.columns]
    categorical_features = [column for column in CATEGORICAL_CANDIDATES if column in df.columns]
    feature_columns = numeric_features + categorical_features
    if not feature_columns:
        raise ValueError("No supported predictor columns were found in the CSV.")

    for column in numeric_features + [target_col]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    before_target_filter = len(df)
    df = df.dropna(subset=[target_col]).copy()
    df = df[df[target_col] > 0].copy()
    if df.empty:
        raise ValueError("No positive numeric delivery-time values remain after cleaning.")

    X = df[feature_columns].copy()
    y = df[target_col].astype(float).copy()
    cleaning_summary = {
        "original_rows": int(original_rows),
        "rows_without_valid_target_removed": int(before_target_filter - len(df)),
        "rows_used": int(len(df)),
        "features_used": feature_columns,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "target_column": target_col,
    }
    return df, X, y, numeric_features, categorical_features, target_col, cleaning_summary


def make_preprocessor(numeric_features: List[str], categorical_features: List[str]) -> ColumnTransformer:
    """Create preprocessing fit inside each model pipeline on training data only."""
    transformers = []
    if numeric_features:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", numeric_pipeline, numeric_features))
    if categorical_features:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(("cat", categorical_pipeline, categorical_features))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def readable_feature_name(name: str) -> str:
    """Convert transformed feature names into readable chart labels."""
    return re.sub(r"^(num|cat)__", "", str(name)).replace("_", " ")
