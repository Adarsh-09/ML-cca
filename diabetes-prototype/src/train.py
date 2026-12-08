"""Model training, tuning, evaluation, threshold selection, and artifact export."""

from datetime import datetime, timezone
import json
import platform
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split

from src.config import (
    ARTIFACTS_DIR,
    DATA_PATH,
    FEATURES,
    MODEL_NAMES,
    MODEL_SLUGS,
    RANDOM_STATE,
    TARGET,
    ZERO_AS_MISSING,
)
from src.data import clean_zeros, load_data
from src.pipeline import build_pipeline, get_param_grid


def _compute_classification_metrics(
    y_true: pd.Series | np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute binary classification metrics at a given probability threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    return {
        "threshold": round(float(threshold), 2),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "specificity": specificity,
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _select_threshold(y_true: np.ndarray, oof_probs: np.ndarray) -> tuple[float, str]:
    """Select highest threshold with recall >= 0.75 on OOF probabilities, else max F2."""
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    valid_thresholds: list[float] = []
    f2_scores: list[float] = []

    for t in grid:
        preds = (oof_probs >= t).astype(int)
        rec = recall_score(y_true, preds, zero_division=0)
        if rec >= 0.75:
            valid_thresholds.append(float(t))
        f2_scores.append(float(fbeta_score(y_true, preds, beta=2, zero_division=0)))

    if valid_thresholds:
        return round(max(valid_thresholds), 2), "max_threshold_recall>=0.75"

    best_idx = int(np.argmax(f2_scores))
    return round(float(grid[best_idx]), 2), "max_f2_fallback"


def train_all(verbose: bool = True) -> dict[str, Any]:
    """Run full training, tuning, test evaluation, threshold selection, and refit."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = load_data(DATA_PATH)
    clean_df = clean_zeros(raw_df)

    X = clean_df[FEATURES].copy()
    y = clean_df[TARGET].astype(int).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    metrics_out: dict[str, Any] = {}
    thresholds_out: dict[str, float] = {}
    best_params_out: dict[str, Any] = {}
    eval_models: dict[str, Any] = {}

    for model_name in MODEL_NAMES:
        pipe = build_pipeline(model_name)
        grid = get_param_grid(model_name)

        gs = GridSearchCV(
            estimator=pipe,
            param_grid=grid,
            cv=cv,
            scoring="roc_auc",
            n_jobs=-1,
            refit=True,
        )
        gs.fit(X_train, y_train)

        eval_model = gs.best_estimator_
        eval_models[model_name] = eval_model

        # Out-of-fold probabilities on training set only for threshold selection
        oof_probs = cross_val_predict(
            clone(eval_model),
            X_train,
            y_train,
            cv=cv,
            method="predict_proba",
            n_jobs=-1,
        )[:, 1]
        tuned_threshold, threshold_rule = _select_threshold(y_train.to_numpy(), oof_probs)
        thresholds_out[model_name] = tuned_threshold

        # Single evaluation on held-out test set
        test_probs = eval_model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, test_probs)

        metrics_out[model_name] = {
            "cv_roc_auc": float(gs.best_score_),
            "threshold_rule": threshold_rule,
            "default_0.5": _compute_classification_metrics(y_test, test_probs, 0.5),
            "tuned": _compute_classification_metrics(y_test, test_probs, tuned_threshold),
            "roc_curve": {
                "fpr": [round(float(v), 5) for v in fpr],
                "tpr": [round(float(v), 5) for v in tpr],
            },
        }

        clean_params = {
            k.replace("clf__", ""): (v if v is not None else "None")
            for k, v in gs.best_params_.items()
        }
        best_params_out[model_name] = {
            "params": clean_params,
            "cv_roc_auc": float(gs.best_score_),
            "grid_size": int(np.prod([len(v) for v in grid.values()])),
        }

        # Refit best hyperparameters on the FULL cleaned dataset for deployment
        final_model = clone(eval_model)
        final_model.fit(X, y)
        slug = MODEL_SLUGS[model_name]
        joblib.dump(final_model, ARTIFACTS_DIR / f"{slug}.joblib")

    # Global feature importance from evaluation models
    rf_eval = eval_models["Random Forest"]
    lr_eval = eval_models["Logistic Regression"]

    rf_impurity = rf_eval.named_steps["clf"].feature_importances_
    perm = permutation_importance(
        rf_eval,
        X_test,
        y_test,
        n_repeats=30,
        random_state=RANDOM_STATE,
        scoring="roc_auc",
        n_jobs=-1,
    )
    lr_coefs = lr_eval.named_steps["clf"].coef_[0]

    importance_out = {
        "rf_impurity": {
            feat: float(val) for feat, val in zip(FEATURES, rf_impurity)
        },
        "rf_permutation": {
            feat: {"mean": float(m), "std": float(s)}
            for feat, m, s in zip(FEATURES, perm.importances_mean, perm.importances_std)
        },
        "lr_coefficients": {
            feat: float(val) for feat, val in zip(FEATURES, lr_coefs)
        },
    }

    missing_counts = {col: int(clean_df[col].isna().sum()) for col in FEATURES}
    zero_counts_raw = {col: int((raw_df[col] == 0).sum()) for col in ZERO_AS_MISSING + ["Pregnancies"]}

    train_summary_out = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_rows": int(len(clean_df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "class_balance": {
            "0": int((y == 0).sum()),
            "1": int((y == 1).sum()),
        },
        "train_class_balance": {
            "0": int((y_train == 0).sum()),
            "1": int((y_train == 1).sum()),
        },
        "test_class_balance": {
            "0": int((y_test == 0).sum()),
            "1": int((y_test == 1).sum()),
        },
        "missing_counts": missing_counts,
        "zero_counts_raw": zero_counts_raw,
        "versions": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
    }

    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(metrics_out, indent=2), encoding="utf-8")
    (ARTIFACTS_DIR / "threshold.json").write_text(json.dumps(thresholds_out, indent=2), encoding="utf-8")
    (ARTIFACTS_DIR / "importance.json").write_text(json.dumps(importance_out, indent=2), encoding="utf-8")
    (ARTIFACTS_DIR / "best_params.json").write_text(json.dumps(best_params_out, indent=2), encoding="utf-8")
    (ARTIFACTS_DIR / "train_summary.json").write_text(json.dumps(train_summary_out, indent=2), encoding="utf-8")

    if verbose:
        _print_summary(metrics_out, train_summary_out)

    return {
        "metrics": metrics_out,
        "thresholds": thresholds_out,
        "importance": importance_out,
        "best_params": best_params_out,
        "train_summary": train_summary_out,
    }


def _print_summary(metrics: dict[str, Any], summary: dict[str, Any]) -> None:
    """Print a concise summary table of test-set metrics to stdout."""
    print(
        f"Dataset: {summary['n_rows']} rows | "
        f"Class 0/1: {summary['class_balance']['0']}/{summary['class_balance']['1']} | "
        f"Train/Test: {summary['n_train']}/{summary['n_test']}"
    )
    header = (
        f"{'Model':<21} {'CV AUC':>7} {'AUC':>7} "
        f"{'Acc@0.5':>8} {'Rec@0.5':>8} {'Thr':>6} {'Acc@Thr':>8} {'Rec@Thr':>8} {'F1@Thr':>7}"
    )
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    for name in MODEL_NAMES:
        m = metrics[name]
        d = m["default_0.5"]
        t = m["tuned"]
        print(
            f"{name:<21} {m['cv_roc_auc']:>7.3f} {d['roc_auc']:>7.3f} "
            f"{d['accuracy']:>8.3f} {d['recall']:>8.3f} {t['threshold']:>6.2f} "
            f"{t['accuracy']:>8.3f} {t['recall']:>8.3f} {t['f1']:>7.3f}"
        )
    print("-" * len(header))


if __name__ == "__main__":
    train_all(verbose=True)

