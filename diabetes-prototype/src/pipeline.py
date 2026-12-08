"""Scikit-learn pipeline builders and hyperparameter grids."""

from typing import Any

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.config import RANDOM_STATE

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "Logistic Regression": {
        "scale": True,
        "estimator": lambda: LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE
        ),
        "param_grid": {
            "clf__C": [0.01, 0.1, 1, 10, 100],
        },
    },
    "KNN": {
        "scale": True,
        "estimator": lambda: KNeighborsClassifier(),
        "param_grid": {
            "clf__n_neighbors": [3, 5, 7, 9, 11, 15, 21],
            "clf__weights": ["uniform", "distance"],
            "clf__p": [1, 2],
        },
    },
    "Naive Bayes": {
        "scale": True,
        "estimator": lambda: GaussianNB(),
        "param_grid": {
            "clf__var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4],
        },
    },
    "Decision Tree": {
        "scale": False,
        "estimator": lambda: DecisionTreeClassifier(random_state=RANDOM_STATE),
        "param_grid": {
            "clf__max_depth": [2, 3, 4, 5, 6, 8, None],
            "clf__min_samples_leaf": [1, 5, 10, 20],
            "clf__criterion": ["gini", "entropy"],
        },
    },
    "Random Forest": {
        "scale": False,
        "estimator": lambda: RandomForestClassifier(
            random_state=RANDOM_STATE, n_jobs=-1
        ),
        "param_grid": {
            "clf__n_estimators": [100, 200, 300],
            "clf__max_depth": [4, 6, 8, None],
            "clf__min_samples_leaf": [1, 3, 5],
        },
    },
}


def build_pipeline(model_name: str) -> Pipeline:
    """Build an sklearn Pipeline for the given model name."""
    if model_name not in MODEL_SPECS:
        raise ValueError(
            f"Unknown model {model_name!r}. Choose from: {list(MODEL_SPECS)}"
        )
    spec = MODEL_SPECS[model_name]
    steps: list[tuple[str, Any]] = [("imp", SimpleImputer(strategy="median"))]
    if spec["scale"]:
        steps.append(("sc", StandardScaler()))
    steps.append(("clf", spec["estimator"]()))
    return Pipeline(steps)


def get_param_grid(model_name: str) -> dict[str, list[Any]]:
    """Return the GridSearchCV hyperparameter grid for the given model name."""
    if model_name not in MODEL_SPECS:
        raise ValueError(
            f"Unknown model {model_name!r}. Choose from: {list(MODEL_SPECS)}"
        )
    return dict(MODEL_SPECS[model_name]["param_grid"])

