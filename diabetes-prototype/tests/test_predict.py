"""Tests for prediction, batch validation, and explanation helpers."""

import numpy as np
import pandas as pd
import pytest

from src.config import FEATURES, MODEL_NAMES, ZERO_AS_MISSING
from src.explain import explain_one
from src.predict import artifacts_exist, load_model, predict_batch, predict_one


pytestmark = pytest.mark.skipif(
    not artifacts_exist(),
    reason="Trained artifacts not found; run `python -m src.train` first.",
)


def test_predict_one_full_and_all_optional_none() -> None:
    full_patient = {
        "Pregnancies": 2,
        "Glucose": 120.0,
        "BloodPressure": 72.0,
        "SkinThickness": 25.0,
        "Insulin": 100.0,
        "BMI": 28.0,
        "DiabetesPedigreeFunction": 0.45,
        "Age": 34,
    }
    res_full = predict_one(full_patient, "Logistic Regression")
    assert 0.0 <= res_full["probability"] <= 1.0
    assert res_full["label"] in (0, 1)
    assert res_full["risk_band"] in {"Low", "Moderate", "High", "Very high"}
    assert res_full["imputed_features"] == []

    minimal_patient = {
        "Pregnancies": 2,
        "Glucose": None,
        "BloodPressure": None,
        "SkinThickness": None,
        "Insulin": None,
        "BMI": None,
        "DiabetesPedigreeFunction": 0.45,
        "Age": 34,
    }
    res_min = predict_one(minimal_patient, "Logistic Regression")
    assert 0.0 <= res_min["probability"] <= 1.0
    assert set(res_min["imputed_features"]) == set(ZERO_AS_MISSING)


def test_predict_one_rejects_out_of_range() -> None:
    bad_patient = {
        "Pregnancies": 1,
        "Glucose": 500.0,  # out of [40, 300]
        "BloodPressure": 70.0,
        "SkinThickness": 20.0,
        "Insulin": 90.0,
        "BMI": 25.0,
        "DiabetesPedigreeFunction": 0.4,
        "Age": 12,  # out of [18, 100]
    }
    with pytest.raises(ValueError, match="Glucose"):
        predict_one(bad_patient, "Logistic Regression")


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_high_risk_exceeds_low_risk_for_every_model(model_name: str) -> None:
    low_risk = {
        "Pregnancies": 1,
        "Glucose": 85.0,
        "BloodPressure": 68.0,
        "SkinThickness": 20.0,
        "Insulin": 75.0,
        "BMI": 22.0,
        "DiabetesPedigreeFunction": 0.25,
        "Age": 25,
    }
    high_risk = {
        "Pregnancies": 5,
        "Glucose": 190.0,
        "BloodPressure": 90.0,
        "SkinThickness": 35.0,
        "Insulin": 220.0,
        "BMI": 40.0,
        "DiabetesPedigreeFunction": 0.9,
        "Age": 55,
    }
    p_low = predict_one(low_risk, model_name)["probability"]
    p_high = predict_one(high_risk, model_name)["probability"]
    assert p_high > p_low


def test_predict_batch_handles_zeros_blanks_case_and_bad_row() -> None:
    df = pd.DataFrame(
        [
            # Row 0: valid with zeros in ZERO_AS_MISSING and blank SkinThickness
            {
                "pregnancies": 2,
                "GLUCOSE": 0,
                "bloodpressure": 72,
                "skinthickness": "",
                "insulin": 0,
                "bmi": 30.5,
                "diabetespedigreefunction": 0.45,
                "age": 32,
            },
            # Row 1: invalid (Age out of range)
            {
                "pregnancies": 1,
                "GLUCOSE": 110,
                "bloodpressure": 70,
                "skinthickness": 22,
                "insulin": 90,
                "bmi": 26.0,
                "diabetespedigreefunction": 0.3,
                "age": 5,
            },
        ]
    )
    out = predict_batch(df, "Logistic Regression")
    assert len(out) == 2
    assert out.loc[0, "validation_error"] == ""
    assert 0.0 <= float(out.loc[0, "probability"]) <= 1.0
    assert out.loc[0, "label"] in (0, 1)
    assert out.loc[0, "risk_band"] in {"Low", "Moderate", "High", "Very high"}

    assert out.loc[1, "validation_error"] != ""
    assert pd.isna(out.loc[1, "probability"])
    assert pd.isna(out.loc[1, "label"])
    assert pd.isna(out.loc[1, "risk_band"])


def test_explain_one_lr_reproduces_log_odds() -> None:
    patient = {
        "Pregnancies": 3,
        "Glucose": 150.0,
        "BloodPressure": None,
        "SkinThickness": 30.0,
        "Insulin": None,
        "BMI": 33.5,
        "DiabetesPedigreeFunction": 0.62,
        "Age": 42,
    }
    exp = explain_one(patient, "Logistic Regression")
    assert len(exp["contributions"]) == len(FEATURES)
    assert exp["is_approximate"] is False

    reconstructed_log_odds = exp["intercept"] + sum(
        c["contribution"] for c in exp["contributions"]
    )
    assert np.isclose(reconstructed_log_odds, exp["log_odds"], atol=1e-6)

    # Verify against model.decision_function directly
    model = load_model("Logistic Regression")
    row_df = pd.DataFrame([{f: (np.nan if patient[f] is None else patient[f]) for f in FEATURES}])
    model_log_odds = float(model.decision_function(row_df)[0])
    assert np.isclose(reconstructed_log_odds, model_log_odds, atol=1e-6)

    imputed_notes = {
        c["feature"]: c["note"] for c in exp["contributions"] if c["imputed"]
    }
    assert set(imputed_notes) == {"BloodPressure", "Insulin"}
    assert all(note == "imputed (not measured)" for note in imputed_notes.values())

