"""Configuration constants, feature metadata, and paths."""

from pathlib import Path
from typing import Any

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_PATH: Path = PROJECT_ROOT / "data" / "pima-indians-diabetes.csv"
ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"

FEATURES: list[str] = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
TARGET: str = "Outcome"
COLUMNS: list[str] = FEATURES + [TARGET]

ZERO_AS_MISSING: list[str] = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]

REQUIRED_FEATURES: list[str] = [
    f for f in FEATURES if f not in ZERO_AS_MISSING
]

RANDOM_STATE: int = 42

FEATURE_META: dict[str, dict[str, Any]] = {
    "Pregnancies": {
        "label": "Pregnancies",
        "unit": "count",
        "min": 0,
        "max": 20,
        "step": 1,
        "default": 2,
        "is_int": True,
        "optional": False,
        "help": "Number of times pregnant (0 is valid).",
    },
    "Glucose": {
        "label": "Glucose",
        "unit": "mg/dL",
        "min": 40.0,
        "max": 300.0,
        "step": 1.0,
        "default": 117.0,
        "is_int": False,
        "optional": True,
        "help": "Plasma glucose concentration 2 hours after an oral glucose tolerance test (mg/dL).",
    },
    "BloodPressure": {
        "label": "Blood Pressure",
        "unit": "mm Hg",
        "min": 30.0,
        "max": 140.0,
        "step": 1.0,
        "default": 72.0,
        "is_int": False,
        "optional": True,
        "help": "Diastolic blood pressure (mm Hg).",
    },
    "SkinThickness": {
        "label": "Skin Thickness",
        "unit": "mm",
        "min": 5.0,
        "max": 100.0,
        "step": 1.0,
        "default": 29.0,
        "is_int": False,
        "optional": True,
        "help": "Triceps skin fold thickness (mm).",
    },
    "Insulin": {
        "label": "Insulin",
        "unit": "mu U/mL",
        "min": 10.0,
        "max": 900.0,
        "step": 1.0,
        "default": 125.0,
        "is_int": False,
        "optional": True,
        "help": "2-hour serum insulin concentration (mu U/mL).",
    },
    "BMI": {
        "label": "BMI",
        "unit": "kg/m^2",
        "min": 10.0,
        "max": 70.0,
        "step": 0.1,
        "default": 32.3,
        "is_int": False,
        "optional": True,
        "help": "Body mass index: weight in kg / (height in m)^2.",
    },
    "DiabetesPedigreeFunction": {
        "label": "Diabetes Pedigree Function",
        "unit": "score",
        "min": 0.05,
        "max": 2.5,
        "step": 0.01,
        "default": 0.37,
        "is_int": False,
        "optional": False,
        "help": "Genetic predisposition score based on family history of diabetes.",
    },
    "Age": {
        "label": "Age",
        "unit": "years",
        "min": 18,
        "max": 100,
        "step": 1,
        "default": 29,
        "is_int": True,
        "optional": False,
        "help": "Patient age in years.",
    },
}

MODEL_NAMES: list[str] = [
    "Logistic Regression",
    "KNN",
    "Naive Bayes",
    "Decision Tree",
    "Random Forest",
]

MODEL_SLUGS: dict[str, str] = {
    "Logistic Regression": "logistic_regression",
    "KNN": "knn",
    "Naive Bayes": "naive_bayes",
    "Decision Tree": "decision_tree",
    "Random Forest": "random_forest",
}

MODEL_DESCRIPTIONS: dict[str, str] = {
    "Logistic Regression": "Linear probabilistic classifier on standardised features; dependable and directly explainable.",
    "KNN": "K-Nearest Neighbours classifier using distance-weighted similarity in standardised feature space.",
    "Naive Bayes": "Gaussian Naive Bayes assuming conditionally independent normal features after scaling.",
    "Decision Tree": "Single interpretable decision tree splitting on raw imputed feature thresholds.",
    "Random Forest": "Ensemble of decision trees averaging predictions for non-linear interactions.",
}

DISCLAIMER_TEXT: str = (
    "Educational prototype. Not a medical device. Do not use for diagnosis or treatment "
    "decisions. Trained on women of Pima Indian heritage aged 21+, so results may not generalise."
)


def risk_band(prob: float) -> str:
    """Map a predicted probability in [0, 1] to a risk band label."""
    if prob < 0.25:
        return "Low"
    if prob < 0.50:
        return "Moderate"
    if prob < 0.75:
        return "High"
    return "Very high"

