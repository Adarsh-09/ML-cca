"""Model loading and single/batch prediction utilities."""

from functools import lru_cache
import json
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import (
    ARTIFACTS_DIR,
    FEATURES,
    MODEL_NAMES,
    MODEL_SLUGS,
    ZERO_AS_MISSING,
    risk_band,
)
from src.data import validate_input


def artifacts_exist() -> bool:
    """Return True if all trained model files and threshold.json exist."""
    if not (ARTIFACTS_DIR / "threshold.json").exists():
        return False
    for name in MODEL_NAMES:
        slug = MODEL_SLUGS[name]
        if not (ARTIFACTS_DIR / f"{slug}.joblib").exists():
            return False
    return True


@lru_cache(maxsize=8)
def load_model(model_name: str) -> Any:
    """Load and cache a trained sklearn Pipeline from artifacts."""
    if model_name not in MODEL_SLUGS:
        raise ValueError(f"Unknown model {model_name!r}. Choose from: {MODEL_NAMES}")
    model_path = ARTIFACTS_DIR / f"{MODEL_SLUGS[model_name]}.joblib"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model artifact not found: {model_path}. Run `python -m src.train` first."
        )
    return joblib.load(model_path)


@lru_cache(maxsize=1)
def load_thresholds() -> dict[str, float]:
    """Load and cache saved decision thresholds per model."""
    thr_path = ARTIFACTS_DIR / "threshold.json"
    if not thr_path.exists():
        raise FileNotFoundError(
            f"Threshold artifact not found: {thr_path}. Run `python -m src.train` first."
        )
    return json.loads(thr_path.read_text(encoding="utf-8"))


def clear_caches() -> None:
    """Clear cached models and thresholds (e.g. after retraining)."""
    load_model.cache_clear()
    load_thresholds.cache_clear()


def _is_blank_or_na(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, str) and val.strip() == "":
        return True
    try:
        return bool(pd.isna(val))
    except (TypeError, ValueError):
        return False


def _prepare_record(features: dict[str, Any]) -> tuple[dict[str, float | None], list[str]]:
    """Normalise a validated feature dict to float/None and list imputed features."""
    cleaned: dict[str, float | None] = {}
    imputed: list[str] = []
    for feat in FEATURES:
        val = features.get(feat, None)
        if _is_blank_or_na(val):
            cleaned[feat] = None
            imputed.append(feat)
        else:
            cleaned[feat] = float(val)
    return cleaned, imputed


def predict_one(
    features: dict[str, Any],
    model_name: str = "Logistic Regression",
) -> dict[str, Any]:
    """Predict diabetes probability, label, and risk band for one patient record."""
    ok, errors = validate_input(features)
    if not ok:
        raise ValueError("Invalid input: " + "; ".join(errors))

    cleaned, imputed = _prepare_record(features)
    row_df = pd.DataFrame([{f: (np.nan if cleaned[f] is None else cleaned[f]) for f in FEATURES}])

    model = load_model(model_name)
    thresholds = load_thresholds()
    threshold = float(thresholds[model_name])

    prob = float(model.predict_proba(row_df)[0, 1])
    label = int(prob >= threshold)

    return {
        "model": model_name,
        "probability": prob,
        "label": label,
        "risk_band": risk_band(prob),
        "threshold": threshold,
        "imputed_features": imputed,
    }


def predict_batch(
    df: pd.DataFrame,
    model_name: str = "Logistic Regression",
) -> pd.DataFrame:
    """Run batch predictions on a DataFrame, validating each row without crashing."""
    if df.empty:
        out = df.copy()
        out["probability"] = pd.Series(dtype=float)
        out["label"] = pd.Series(dtype="Int64")
        out["risk_band"] = pd.Series(dtype=object)
        out["validation_error"] = pd.Series(dtype=object)
        return out

    col_lookup = {str(c).strip().lower(): c for c in df.columns}
    canonical_map: dict[str, str] = {}
    missing_cols: list[str] = []
    for feat in FEATURES:
        key = feat.lower()
        if key not in col_lookup:
            missing_cols.append(feat)
        else:
            canonical_map[feat] = col_lookup[key]

    if missing_cols:
        raise ValueError(
            f"Missing required feature columns: {', '.join(missing_cols)}"
        )

    model = load_model(model_name)
    thresholds = load_thresholds()
    threshold = float(thresholds[model_name])

    probs: list[float] = [np.nan] * len(df)
    labels: list[Any] = [pd.NA] * len(df)
    bands: list[str | None] = [None] * len(df)
    row_errors: list[str] = [""] * len(df)

    valid_indices: list[int] = []
    valid_rows: list[dict[str, float]] = []

    for pos, (_, row) in enumerate(df.iterrows()):
        record: dict[str, Any] = {}
        for feat in FEATURES:
            raw_val = row[canonical_map[feat]]
            if _is_blank_or_na(raw_val):
                record[feat] = None
            else:
                if feat in ZERO_AS_MISSING:
                    try:
                        if float(raw_val) == 0.0:
                            record[feat] = None
                            continue
                    except (TypeError, ValueError):
                        pass
                record[feat] = raw_val

        ok, errs = validate_input(record)
        if not ok:
            row_errors[pos] = "; ".join(errs)
            continue

        cleaned, _ = _prepare_record(record)
        valid_indices.append(pos)
        valid_rows.append({f: (np.nan if cleaned[f] is None else cleaned[f]) for f in FEATURES})

    if valid_rows:
        valid_df = pd.DataFrame(valid_rows, columns=FEATURES)
        pred_probs = model.predict_proba(valid_df)[:, 1]
        for pos, prob in zip(valid_indices, pred_probs):
            p = float(prob)
            probs[pos] = p
            labels[pos] = int(p >= threshold)
            bands[pos] = risk_band(p)

    result = df.copy()
    result["probability"] = probs
    result["label"] = pd.Series(labels, index=result.index, dtype="Int64")
    result["risk_band"] = bands
    result["validation_error"] = row_errors
    return result

