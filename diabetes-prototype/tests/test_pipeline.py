"""Tests for data cleaning, pipeline construction, and leakage prevention."""

import numpy as np
import pandas as pd
import pytest

from src.config import FEATURES, MODEL_NAMES, ZERO_AS_MISSING
from src.data import clean_zeros, load_data
from src.pipeline import build_pipeline


def test_clean_zeros_only_targets_missing_columns() -> None:
    df = pd.DataFrame(
        [
            {
                "Pregnancies": 0,
                "Glucose": 0,
                "BloodPressure": 0,
                "SkinThickness": 0,
                "Insulin": 0,
                "BMI": 0.0,
                "DiabetesPedigreeFunction": 0.5,
                "Age": 25,
                "Outcome": 0,
            }
        ]
    )
    cleaned = clean_zeros(df)

    assert cleaned.loc[0, "Pregnancies"] == 0
    for col in ZERO_AS_MISSING:
        assert pd.isna(cleaned.loc[0, col])


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_pipeline_fits_with_nans_and_predicts_valid_probs(model_name: str) -> None:
    rng = np.random.default_rng(42)
    X = pd.DataFrame(
        {
            "Pregnancies": [0, 1, 2, 3, 4, 5, 6, 7, 2, 1],
            "Glucose": [85.0, np.nan, 140.0, 180.0, 95.0, np.nan, 160.0, 110.0, 190.0, 90.0],
            "BloodPressure": [70.0, 65.0, np.nan, 85.0, 72.0, 74.0, np.nan, 80.0, 90.0, 68.0],
            "SkinThickness": [20.0, 25.0, 30.0, np.nan, 22.0, 28.0, 35.0, np.nan, 32.0, 18.0],
            "Insulin": [80.0, np.nan, 150.0, 220.0, np.nan, 110.0, 190.0, 95.0, 250.0, np.nan],
            "BMI": [22.0, 26.5, 31.0, 38.0, np.nan, 29.0, 34.0, 24.0, 41.0, 23.0],
            "DiabetesPedigreeFunction": rng.uniform(0.1, 1.5, size=10),
            "Age": [22, 25, 35, 50, 28, 33, 45, 29, 55, 24],
        }
    )
    y = pd.Series([0, 0, 1, 1, 0, 0, 1, 0, 1, 0])

    pipe = build_pipeline(model_name)
    pipe.fit(X, y)
    probs = pipe.predict_proba(X)[:, 1]

    assert probs.shape == (len(X),)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_no_imputation_leakage_from_full_data() -> None:
    df = clean_zeros(load_data())
    X = df[FEATURES]
    y = df["Outcome"]

    # Deliberately skewed split where train and full medians differ
    train_idx = X["Glucose"] < X["Glucose"].median()
    X_train = X.loc[train_idx]
    y_train = y.loc[train_idx]

    pipe = build_pipeline("Logistic Regression")
    pipe.fit(X_train, y_train)

    fitted_medians = pipe.named_steps["imp"].statistics_
    train_medians = X_train.median().to_numpy()
    full_medians = X.median().to_numpy()

    np.testing.assert_allclose(fitted_medians, train_medians)
    assert not np.allclose(fitted_medians, full_medians)

