"""Per-prediction explanation, global importance loading, and what-if helpers."""

import json
from typing import Any, Iterable

import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR, FEATURE_META, FEATURES
from src.data import validate_input
from src.predict import _prepare_record, load_model


def load_global_importance() -> dict[str, Any]:
    """Load saved global feature importance metrics from artifacts/importance.json."""
    imp_path = ARTIFACTS_DIR / "importance.json"
    if not imp_path.exists():
        raise FileNotFoundError(
            f"Importance artifact not found: {imp_path}. Run `python -m src.train` first."
        )
    return json.loads(imp_path.read_text(encoding="utf-8"))


def explain_one(
    features: dict[str, Any],
    model_name: str = "Logistic Regression",
) -> dict[str, Any]:
    """Explain a single prediction using exact LR log-odds or local sensitivity."""
    ok, errors = validate_input(features)
    if not ok:
        raise ValueError("Invalid input: " + "; ".join(errors))

    cleaned, imputed = _prepare_record(features)
    row_df = pd.DataFrame([{f: (np.nan if cleaned[f] is None else cleaned[f]) for f in FEATURES}])

    model = load_model(model_name)
    imp = model.named_steps["imp"]
    medians = imp.statistics_
    imputed_arr = imp.transform(row_df)

    contributions: list[dict[str, Any]] = []

    if model_name == "Logistic Regression":
        sc = model.named_steps["sc"]
        clf = model.named_steps["clf"]
        scaled_arr = sc.transform(imputed_arr)[0]
        coefs = clf.coef_[0]
        intercept = float(clf.intercept_[0])
        contribs = coefs * scaled_arr

        for idx, feat in enumerate(FEATURES):
            is_imp = feat in imputed
            contributions.append(
                {
                    "feature": feat,
                    "label": FEATURE_META[feat]["label"],
                    "value": float(imputed_arr[0, idx]),
                    "imputed": is_imp,
                    "note": "imputed (not measured)" if is_imp else "",
                    "contribution": float(contribs[idx]),
                }
            )

        contributions.sort(key=lambda d: abs(d["contribution"]), reverse=True)
        return {
            "model": model_name,
            "method": "exact_linear",
            "is_approximate": False,
            "unit": "log-odds",
            "intercept": intercept,
            "log_odds": float(intercept + np.sum(contribs)),
            "contributions": contributions,
        }

    # Local sensitivity explanation for non-linear models
    base_prob = float(model.predict_proba(row_df)[0, 1])

    for idx, feat in enumerate(FEATURES):
        is_imp = feat in imputed
        if is_imp:
            delta = 0.0
        else:
            mod_df = row_df.copy()
            mod_df[feat] = float(medians[idx])
            med_prob = float(model.predict_proba(mod_df)[0, 1])
            delta = base_prob - med_prob

        contributions.append(
            {
                "feature": feat,
                "label": FEATURE_META[feat]["label"],
                "value": float(imputed_arr[0, idx]),
                "imputed": is_imp,
                "note": "imputed (not measured)" if is_imp else "",
                "contribution": float(delta),
            }
        )

    contributions.sort(key=lambda d: abs(d["contribution"]), reverse=True)
    return {
        "model": model_name,
        "method": "approximate_sensitivity",
        "is_approximate": True,
        "unit": "probability delta vs median",
        "intercept": None,
        "log_odds": None,
        "contributions": contributions,
    }


def what_if(
    features: dict[str, Any],
    feature: str,
    values_range: Iterable[float],
    model_name: str = "Logistic Regression",
) -> pd.DataFrame:
    """Compute predicted probabilities across values_range for one feature."""
    if feature not in FEATURES:
        raise ValueError(f"Unknown feature {feature!r}. Choose from: {FEATURES}")

    ok, errors = validate_input(features)
    if not ok:
        raise ValueError("Invalid input: " + "; ".join(errors))

    cleaned, _ = _prepare_record(features)
    base_row = {f: (np.nan if cleaned[f] is None else cleaned[f]) for f in FEATURES}

    vals = [float(v) for v in values_range]
    rows = []
    for v in vals:
        r = dict(base_row)
        r[feature] = v
        rows.append(r)

    batch_df = pd.DataFrame(rows, columns=FEATURES)
    model = load_model(model_name)
    probs = model.predict_proba(batch_df)[:, 1]

    return pd.DataFrame({feature: vals, "probability": probs.astype(float)})

