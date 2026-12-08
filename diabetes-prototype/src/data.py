"""Data loading, zero-as-missing cleaning, and input validation."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import COLUMNS, DATA_PATH, FEATURE_META, FEATURES, ZERO_AS_MISSING


def load_data(path: str | Path | None = None) -> pd.DataFrame:
    """Load the Pima Indians Diabetes CSV (no header) and assign column names."""
    csv_path = Path(path) if path is not None else DATA_PATH
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at {csv_path}")
    return pd.read_csv(csv_path, header=None, names=COLUMNS)


def clean_zeros(df: pd.DataFrame) -> pd.DataFrame:
    """Replace 0 with NaN only in ZERO_AS_MISSING columns; never modify Pregnancies."""
    cleaned = df.copy()
    cols_present = [c for c in ZERO_AS_MISSING if c in cleaned.columns]
    if cols_present:
        cleaned[cols_present] = cleaned[cols_present].replace(0, np.nan)
    return cleaned


def _is_missing(value: Any) -> bool:
    """Return True if value is None, empty string, or NaN."""
    if value is None:
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def validate_input(record: dict[str, Any]) -> tuple[bool, list[str]]:
    """Validate a single feature dictionary against types and hard ranges.

    Returns (ok, errors). None/missing is permitted only for ZERO_AS_MISSING
    features; Pregnancies, DiabetesPedigreeFunction, and Age are required.
    """
    errors: list[str] = []

    if not isinstance(record, dict):
        return False, ["Input record must be a dictionary."]

    for feat in FEATURES:
        meta = FEATURE_META[feat]
        val = record.get(feat, None)

        if _is_missing(val):
            if meta["optional"]:
                continue
            errors.append(f"{feat} is required and cannot be missing.")
            continue

        if isinstance(val, bool):
            errors.append(f"{feat} must be a number, not a boolean.")
            continue

        try:
            num = float(val)
        except (TypeError, ValueError):
            errors.append(f"{feat} must be numeric (got {val!r}).")
            continue

        if not np.isfinite(num):
            errors.append(f"{feat} must be a finite number.")
            continue

        min_v, max_v = meta["min"], meta["max"]
        if num < min_v or num > max_v:
            errors.append(
                f"{feat} must be between {min_v} and {max_v} {meta['unit']} (got {num:g})."
            )

    return len(errors) == 0, errors

