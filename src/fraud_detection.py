"""Reusable, leakage-aware helpers for transaction fraud experiments."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

TARGET_COLUMN = "FraudResult"
RAW_INPUT_COLUMNS = (
    "ProviderId",
    "ProductId",
    "ProductCategory",
    "ChannelId",
    "Amount",
    "Value",
    "PricingStrategy",
    "TransactionStartTime",
)
NUMERIC_FEATURES = (
    "Amount",
    "Value",
    "Hour",
    "DayOfWeek",
    "DayOfMonth",
    "Month",
    "IsWeekend",
)
CATEGORICAL_FEATURES = (
    "ProviderId",
    "ProductId",
    "ProductCategory",
    "ChannelId",
    "PricingStrategy",
)
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
IDENTIFIER_COLUMNS = (
    "TransactionId",
    "BatchId",
    "AccountId",
    "SubscriptionId",
    "CustomerId",
    "CurrencyCode",
    "CountryCode",
)


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert raw transaction fields to point-in-time prediction features.

    Identifiers, the target, and constant country/currency fields are never
    returned. The timestamp is converted only into calendar features.
    """
    missing = sorted(set(RAW_INPUT_COLUMNS).difference(frame.columns))
    if missing:
        raise ValueError(f"missing required input columns: {', '.join(missing)}")

    features = frame.loc[:, RAW_INPUT_COLUMNS].copy()
    timestamps = pd.to_datetime(
        features.pop("TransactionStartTime"),
        format="ISO8601",
        errors="coerce",
        utc=True,
    )
    if timestamps.isna().any():
        bad_count = int(timestamps.isna().sum())
        raise ValueError(f"invalid TransactionStartTime values: {bad_count}")

    features["Hour"] = timestamps.dt.hour.astype("int16")
    features["DayOfWeek"] = timestamps.dt.day_of_week.astype("int8")
    features["DayOfMonth"] = timestamps.dt.day.astype("int8")
    features["Month"] = timestamps.dt.month.astype("int8")
    features["IsWeekend"] = (timestamps.dt.day_of_week >= 5).astype("int8")
    return features.loc[:, FEATURE_COLUMNS]


def prepare_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return model features and a validated binary target."""
    if TARGET_COLUMN not in frame:
        raise ValueError(f"missing target column: {TARGET_COLUMN}")
    features = engineer_features(frame)
    target = frame[TARGET_COLUMN].copy()
    if target.isna().any() or not set(target.unique()).issubset({0, 1}):
        raise ValueError("FraudResult must contain only non-missing binary values 0/1")
    target = target.astype("int8")
    return features, target


def make_preprocessor(
    *,
    scale_numeric: bool = True,
    dense: bool = False,
    features: tuple[str, ...] | list[str] | None = None,
) -> ColumnTransformer:
    """Build a fit-on-training-only imputer/scaler/encoder for chosen columns."""
    chosen = tuple(FEATURE_COLUMNS if features is None else features)
    unknown = sorted(set(chosen).difference(FEATURE_COLUMNS))
    if unknown:
        raise ValueError(f"unknown model features: {', '.join(unknown)}")

    selected_numeric = [column for column in NUMERIC_FEATURES if column in chosen]
    selected_categorical = [column for column in CATEGORICAL_FEATURES if column in chosen]
    numeric_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", RobustScaler()))
    numeric_pipeline = Pipeline(numeric_steps)
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=not dense,
                    dtype=np.float32,
                ),
            ),
        ]
    )
    transformers = []
    if selected_numeric:
        transformers.append(("num", numeric_pipeline, selected_numeric))
    if selected_categorical:
        transformers.append(("cat", categorical_pipeline, selected_categorical))
    return ColumnTransformer(
        transformers,
        sparse_threshold=0.0 if dense else 0.3,
        remainder="drop",
    )


def score_transactions(
    model: Any,
    raw_transactions: pd.DataFrame,
    *,
    features: tuple[str, ...] | list[str],
    threshold: float,
) -> pd.DataFrame:
    """Score any number of unseen transactions using the training feature schema."""
    if not 0.0 <= float(threshold) <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    if raw_transactions.empty:
        raise ValueError("the transaction file contains no rows")
    engineered = engineer_features(raw_transactions)
    missing = sorted(set(features).difference(engineered.columns))
    if missing:
        raise ValueError(f"model features are unavailable: {', '.join(missing)}")
    scores = np.asarray(
        model.predict_proba(engineered.loc[:, list(features)])[:, 1], dtype=float
    )
    if len(scores) != len(raw_transactions) or not np.isfinite(scores).all():
        raise ValueError("model returned invalid transaction scores")
    return pd.DataFrame(
        {
            "risk_score": scores,
            "decision": np.where(scores >= threshold, "Review", "Not flagged"),
        },
        index=raw_transactions.index,
    )


def predict_transaction(
    model: Any,
    raw_transaction: pd.DataFrame,
    *,
    features: tuple[str, ...] | list[str],
    threshold: float,
) -> tuple[int, float]:
    """Return the thresholded label and the model's uncalibrated positive score."""
    result = score_transactions(
        model, raw_transaction, features=features, threshold=threshold
    )
    score = float(result["risk_score"].iloc[0])
    return int(result["decision"].iloc[0] == "Review"), score


def predict_knn_from_scratch(
    x_train: Any, y_train: Any, x_test: Any, *, k: int = 5
) -> np.ndarray:
    """Predict labels with a transparent NumPy Euclidean KNN implementation."""
    train = np.asarray(x_train, dtype=float)
    labels = np.asarray(y_train)
    test = np.asarray(x_test, dtype=float)
    if train.ndim != 2 or test.ndim != 2 or train.shape[1] != test.shape[1]:
        raise ValueError("training and test inputs must be 2-D with equal feature counts")
    if len(train) == 0 or len(labels) != len(train):
        raise ValueError("training inputs and labels must have equal non-zero lengths")
    if not isinstance(k, (int, np.integer)) or not 1 <= k <= len(train):
        raise ValueError("k must be between 1 and the training size")
    if not np.isfinite(train).all() or not np.isfinite(test).all():
        raise ValueError("KNN inputs must contain only finite values")

    predictions = []
    for sample in test:
        squared_distances = np.einsum("ij,ij->i", train - sample, train - sample)
        nearest = np.argpartition(squared_distances, k - 1)[:k]
        nearest = nearest[np.argsort(squared_distances[nearest], kind="stable")]
        classes, counts = np.unique(labels[nearest], return_counts=True)
        predictions.append(classes[np.argmax(counts)])
    return np.asarray(predictions, dtype=labels.dtype)
