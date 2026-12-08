"""Streamlit entry point for the Diabetes Prediction System prototype."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    ARTIFACTS_DIR,
    DATA_PATH,
    DISCLAIMER_TEXT,
    FEATURE_META,
    FEATURES,
    MODEL_DESCRIPTIONS,
    MODEL_NAMES,
    PROJECT_ROOT,
    TARGET,
    ZERO_AS_MISSING,
)
from src.data import clean_zeros, load_data, validate_input
from src.explain import explain_one, load_global_importance, what_if
from src.predict import artifacts_exist, clear_caches, load_model, predict_batch, predict_one
from src.train import train_all

st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon=":material/health_and_safety:",
    layout="wide",
)

PRESETS: dict[str, dict[str, Any]] = {
    "Low-risk example": {
        "Pregnancies": 1,
        "Glucose": 85.0,
        "BloodPressure": 68.0,
        "SkinThickness": 20.0,
        "Insulin": 75.0,
        "BMI": 22.0,
        "DiabetesPedigreeFunction": 0.25,
        "Age": 25,
    },
    "Borderline example": {
        "Pregnancies": 2,
        "Glucose": 128.0,
        "BloodPressure": 76.0,
        "SkinThickness": 28.0,
        "Insulin": 130.0,
        "BMI": 31.5,
        "DiabetesPedigreeFunction": 0.45,
        "Age": 36,
    },
    "High-risk example": {
        "Pregnancies": 5,
        "Glucose": 190.0,
        "BloodPressure": 90.0,
        "SkinThickness": 35.0,
        "Insulin": 220.0,
        "BMI": 40.0,
        "DiabetesPedigreeFunction": 0.90,
        "Age": 55,
    },
}


@st.cache_resource(max_entries=8)
def get_cached_model(model_name: str) -> Any:
    """Cache loaded sklearn pipeline in Streamlit resource cache."""
    return load_model(model_name)


@st.cache_data
def get_dataset(treat_zeros_as_missing: bool) -> pd.DataFrame:
    """Load and optionally clean zero-coded missing values."""
    df = load_data(DATA_PATH)
    return clean_zeros(df) if treat_zeros_as_missing else df


@st.cache_data
def get_json_artifact(filename: str) -> dict[str, Any]:
    """Load a JSON artifact from artifacts/."""
    path = ARTIFACTS_DIR / filename
    return json.loads(path.read_text(encoding="utf-8"))


def _apply_preset(preset_values: dict[str, Any]) -> None:
    """Populate session state widget keys from a patient preset."""
    for feat, val in preset_values.items():
        st.session_state[f"inp_{feat}"] = val
        if feat in ZERO_AS_MISSING:
            st.session_state[f"unk_{feat}"] = False


def _init_form_state() -> None:
    """Initialize form widget state once."""
    for feat in FEATURES:
        if f"inp_{feat}" not in st.session_state:
            st.session_state[f"inp_{feat}"] = FEATURE_META[feat]["default"]
        if feat in ZERO_AS_MISSING and f"unk_{feat}" not in st.session_state:
            st.session_state[f"unk_{feat}"] = False


def _risk_color(band: str) -> str:
    return {
        "Low": "green",
        "Moderate": "orange",
        "High": "red",
        "Very high": "red",
    }.get(band, "gray")


def _render_missing_artifacts_gate() -> None:
    """Show a training prompt when artifacts are missing."""
    st.error(
        "Trained model artifacts were not found in `artifacts/`.",
        title="Models not trained yet",
        icon=":material/error:",
    )
    st.write(
        "Click the button below to run the training pipeline (`python -m src.train`) "
        "and generate all models and evaluation metrics."
    )
    if st.button("Train models now", type="primary", icon=":material/model_training:"):
        with st.spinner("Training and tuning all 5 models (this takes ~20-60 seconds)..."):
            train_all(verbose=False)
            clear_caches()
            st.cache_data.clear()
            st.cache_resource.clear()
        st.success("Training complete! Reloading app...")
        st.rerun()


def render_predict_page(selected_model: str) -> None:
    """Page 1: Single-patient risk prediction, explanation, and what-if analysis."""
    _init_form_state()
    st.header("Single-patient diabetes risk prediction")

    st.caption("Load an example patient profile:")
    p_cols = st.columns(3)
    for col, (preset_name, preset_vals) in zip(p_cols, PRESETS.items()):
        with col:
            if st.button(preset_name, width="stretch"):
                _apply_preset(preset_vals)

    st.divider()
    left_col, right_col = st.columns([1.05, 1.15], gap="large")

    with left_col:
        st.subheader("Patient measurements")
        patient_input: dict[str, Any] = {}

        c1, c2 = st.columns(2)
        for idx, feat in enumerate(FEATURES):
            meta = FEATURE_META[feat]
            target_col = c1 if idx % 2 == 0 else c2
            with target_col:
                with st.container(border=True):
                    is_unknown = False
                    if meta["optional"]:
                        is_unknown = st.checkbox(
                            f"{meta['label']}: not measured",
                            key=f"unk_{feat}",
                            help="Check if this measurement is unavailable (will be imputed with training median).",
                        )

                    label_text = f"{meta['label']} ({meta['unit']})"
                    if feat == "DiabetesPedigreeFunction":
                        val = st.number_input(
                            label_text,
                            min_value=float(meta["min"]),
                            max_value=float(meta["max"]),
                            step=float(meta["step"]),
                            key=f"inp_{feat}",
                            help=meta["help"],
                            disabled=is_unknown,
                        )
                    elif meta["is_int"]:
                        val = st.slider(
                            label_text,
                            min_value=int(meta["min"]),
                            max_value=int(meta["max"]),
                            step=int(meta["step"]),
                            key=f"inp_{feat}",
                            help=meta["help"],
                            disabled=is_unknown,
                        )
                    else:
                        val = st.slider(
                            label_text,
                            min_value=float(meta["min"]),
                            max_value=float(meta["max"]),
                            step=float(meta["step"]),
                            key=f"inp_{feat}",
                            help=meta["help"],
                            disabled=is_unknown,
                        )

                    patient_input[feat] = None if is_unknown else val

    with right_col:
        st.subheader("Prediction & explanation")
        ok, errors = validate_input(patient_input)
        if not ok:
            for err in errors:
                st.error(err, icon=":material/error:")
            return

        # Warm resource cache for selected model
        get_cached_model(selected_model)
        result = predict_one(patient_input, selected_model)
        prob = result["probability"]
        band = result["risk_band"]
        band_color = _risk_color(band)
        label_str = "Diabetic (1)" if result["label"] == 1 else "Not diabetic (0)"

        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted probability", f"{prob * 100:.1f}%")
        m2.metric("Predicted class", label_str)
        m3.metric("Decision threshold", f"{result['threshold']:.2f}")

        st.progress(min(max(prob, 0.0), 1.0), text=f"Risk band: :{band_color}[**{band}**]")

        if result["imputed_features"]:
            st.warning(
                "These values were not provided and were replaced by the training median: "
                + ", ".join(result["imputed_features"]),
                icon=":material/info:",
            )

        exp = explain_one(patient_input, selected_model)
        contribs_df = pd.DataFrame(exp["contributions"])
        contribs_df["display_label"] = contribs_df.apply(
            lambda r: f"{r['label']} (imputed)" if r["imputed"] else r["label"],
            axis=1,
        )
        contribs_df = contribs_df.sort_values("contribution", key=lambda s: s.abs(), ascending=True)
        contribs_df["direction"] = np.where(
            contribs_df["contribution"] >= 0,
            "Increases risk",
            "Decreases risk",
        )

        fig_exp = px.bar(
            contribs_df,
            x="contribution",
            y="display_label",
            color="direction",
            orientation="h",
            color_discrete_map={"Increases risk": "#E45756", "Decreases risk": "#4C78A8"},
            labels={"contribution": f"Contribution ({exp['unit']})", "display_label": ""},
            title="Feature contributions for this prediction",
        )
        fig_exp.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10), legend_title_text="")
        st.plotly_chart(
            fig_exp,
            width="stretch",
            alt=f"Horizontal bar chart of per-feature contributions for {selected_model}.",
        )
        if exp["is_approximate"]:
            st.caption(
                "Approximate local sensitivity: each bar shows the change in predicted probability "
                "when moving that feature from the training median to the patient's value."
            )
        else:
            st.caption(
                f"Exact Logistic Regression log-odds contributions (intercept = {exp['intercept']:.3f}, "
                f"total log-odds = {exp['log_odds']:.3f})."
            )

    st.divider()
    st.subheader("What-if sensitivity analysis")
    wf_col1, wf_col2 = st.columns([1, 3])
    with wf_col1:
        wf_feature = st.selectbox(
            "Feature to vary",
            options=FEATURES,
            index=FEATURES.index("Glucose"),
        )
        meta_wf = FEATURE_META[wf_feature]
        grid_vals = np.linspace(float(meta_wf["min"]), float(meta_wf["max"]), 60)
        wf_df = what_if(patient_input, wf_feature, grid_vals, selected_model)
        current_val = patient_input[wf_feature]
        if current_val is None:
            imp_medians = get_cached_model(selected_model).named_steps["imp"].statistics_
            current_val = float(imp_medians[FEATURES.index(wf_feature)])
            st.caption(f"Current value is imputed median ({current_val:.1f}).")
        else:
            st.caption(f"Current value: {float(current_val):.2f} {meta_wf['unit']}")

    with wf_col2:
        fig_wf = go.Figure()
        fig_wf.add_trace(
            go.Scatter(
                x=wf_df[wf_feature],
                y=wf_df["probability"],
                mode="lines",
                name="Predicted probability",
                line=dict(color="#4C78A8", width=3),
            )
        )
        fig_wf.add_hline(
            y=result["threshold"],
            line_dash="dash",
            line_color="#F58518",
            annotation_text=f"Threshold ({result['threshold']:.2f})",
        )
        fig_wf.add_vline(
            x=float(current_val),
            line_dash="dot",
            line_color="#E45756",
            annotation_text="Current",
        )
        fig_wf.update_layout(
            height=300,
            margin=dict(l=10, r=10, t=30, b=10),
            xaxis_title=f"{meta_wf['label']} ({meta_wf['unit']})",
            yaxis_title="Predicted probability",
            yaxis=dict(range=[0, 1]),
        )
        st.plotly_chart(
            fig_wf,
            width="stretch",
            alt=f"Line chart showing how predicted probability varies with {wf_feature}.",
        )


def render_compare_page() -> None:
    """Page 2: Test-set model comparison, ROC curves, and confusion matrices."""
    st.header("Compare models on held-out test set (n = 154)")
    metrics = get_json_artifact("metrics.json")

    st.info(
        "Note: With only 154 test rows, small metric differences between top models are within sampling noise.",
        icon=":material/info:",
    )

    mode = st.segmented_control(
        "Evaluation threshold",
        options=["Tuned threshold (OOF recall >= 0.75)", "Default threshold (0.50)"],
        default="Tuned threshold (OOF recall >= 0.75)",
    )
    key = "tuned" if mode and mode.startswith("Tuned") else "default_0.5"

    rows = []
    for name in MODEL_NAMES:
        m = metrics[name][key]
        rows.append(
            {
                "Model": name,
                "Threshold": m["threshold"],
                "CV ROC-AUC": round(metrics[name]["cv_roc_auc"], 3),
                "Test ROC-AUC": round(m["roc_auc"], 3),
                "Accuracy": round(m["accuracy"], 3),
                "Precision": round(m["precision"], 3),
                "Recall": round(m["recall"], 3),
                "F1": round(m["f1"], 3),
                "Specificity": round(m["specificity"], 3),
            }
        )
    table_df = pd.DataFrame(rows)
    st.dataframe(
        table_df,
        hide_index=True,
        width="stretch",
        alt="Table comparing test-set classification metrics across all 5 models.",
    )

    c1, c2 = st.columns(2)
    with c1:
        melt_df = table_df.melt(
            id_vars=["Model"],
            value_vars=["Accuracy", "Precision", "Recall", "F1", "Specificity", "Test ROC-AUC"],
            var_name="Metric",
            value_name="Score",
        )
        fig_bar = px.bar(
            melt_df,
            x="Model",
            y="Score",
            color="Metric",
            barmode="group",
            title=f"Metric comparison ({key})",
        )
        fig_bar.update_layout(height=380, yaxis=dict(range=[0, 1.05]), margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(
            fig_bar,
            width="stretch",
            alt="Grouped bar chart comparing model metrics on the test set.",
        )

    with c2:
        fig_roc = go.Figure()
        for name in MODEL_NAMES:
            rc = metrics[name]["roc_curve"]
            auc_val = metrics[name]["default_0.5"]["roc_auc"]
            fig_roc.add_trace(
                go.Scatter(
                    x=rc["fpr"],
                    y=rc["tpr"],
                    mode="lines",
                    name=f"{name} (AUC = {auc_val:.3f})",
                )
            )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random chance",
                line=dict(dash="dash", color="gray"),
            )
        )
        fig_roc.update_layout(
            title="ROC curves (test set)",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            height=380,
            margin=dict(l=10, r=10, t=40, b=10),
        )
        st.plotly_chart(
            fig_roc,
            width="stretch",
            alt="ROC curves for all 5 models on the test set.",
        )

    st.subheader("Confusion matrix")
    cm_model = st.selectbox("Select model for confusion matrix", MODEL_NAMES, index=0)
    cm_data = metrics[cm_model][key]
    z = [[cm_data["tn"], cm_data["fp"]], [cm_data["fn"], cm_data["tp"]]]
    fig_cm = px.imshow(
        z,
        x=["Predicted 0 (No)", "Predicted 1 (Yes)"],
        y=["Actual 0 (No)", "Actual 1 (Yes)"],
        text_auto=True,
        color_continuous_scale="Blues",
        title=f"{cm_model} confusion matrix (threshold = {cm_data['threshold']:.2f})",
    )
    fig_cm.update_layout(height=320, coloraxis_showscale=False, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(
        fig_cm,
        width="content",
        alt=f"Confusion matrix heatmap for {cm_model}.",
    )

    # Optional nested CV table if nested.json exists
    nested_candidates = [PROJECT_ROOT / "nested.json", PROJECT_ROOT.parent / "nested.json"]
    nested_path = next((p for p in nested_candidates if p.exists()), None)
    if nested_path is not None:
        st.subheader("Nested cross-validation reference (5x2 repeated)")
        nested = json.loads(nested_path.read_text(encoding="utf-8"))
        nested_rows = []
        for name, vals in nested.items():
            nested_rows.append(
                {
                    "Model": name,
                    "Accuracy": f"{vals['acc'][0]:.3f} +/- {vals['acc'][1]:.3f}",
                    "Precision": f"{vals['prec'][0]:.3f} +/- {vals['prec'][1]:.3f}",
                    "Recall": f"{vals['rec'][0]:.3f} +/- {vals['rec'][1]:.3f}",
                    "F1": f"{vals['f1'][0]:.3f} +/- {vals['f1'][1]:.3f}",
                    "ROC-AUC": f"{vals['auc'][0]:.3f} +/- {vals['auc'][1]:.3f}",
                }
            )
        st.dataframe(
            pd.DataFrame(nested_rows),
            hide_index=True,
            width="stretch",
            alt="Nested cross-validation summary table.",
        )


def render_importance_page() -> None:
    """Page 3: Global feature importance across RF and Logistic Regression."""
    st.header("Global feature importance")
    imp = load_global_importance()

    rf_imp = pd.Series(imp["rf_impurity"]).sort_values(ascending=True)
    rf_perm_mean = pd.Series({k: v["mean"] for k, v in imp["rf_permutation"].items()}).sort_values(ascending=True)
    rf_perm_std = pd.Series({k: v["std"] for k, v in imp["rf_permutation"].items()})
    lr_coef = pd.Series(imp["lr_coefficients"]).sort_values(ascending=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        fig1 = px.bar(
            x=rf_imp.values,
            y=rf_imp.index,
            orientation="h",
            title="Random Forest (Gini impurity)",
            labels={"x": "Importance", "y": ""},
            color_discrete_sequence=["#54A24B"],
        )
        fig1.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig1, width="stretch", alt="Random Forest Gini impurity feature importance.")

    with c2:
        fig2 = go.Figure(
            go.Bar(
                x=rf_perm_mean.values,
                y=rf_perm_mean.index,
                orientation="h",
                error_x=dict(type="data", array=rf_perm_std[rf_perm_mean.index].values),
                marker_color="#4C78A8",
            )
        )
        fig2.update_layout(
            title="RF permutation (test ROC-AUC drop)",
            xaxis_title="Mean AUC drop",
            height=360,
            margin=dict(l=10, r=10, t=40, b=10),
        )
        st.plotly_chart(fig2, width="stretch", alt="Random Forest permutation importance on the test set.")

    with c3:
        colors = ["#E45756" if v < 0 else "#72B7B2" for v in lr_coef.values]
        fig3 = go.Figure(
            go.Bar(
                x=lr_coef.values,
                y=lr_coef.index,
                orientation="h",
                marker_color=colors,
            )
        )
        fig3.update_layout(
            title="Logistic Regression (std. coefficients)",
            xaxis_title="Standardised coefficient",
            height=360,
            margin=dict(l=10, r=10, t=40, b=10),
        )
        st.plotly_chart(fig3, width="stretch", alt="Standardised Logistic Regression coefficients.")

    top_rf = rf_imp.sort_values(ascending=False).index.tolist()
    top_perm = rf_perm_mean.sort_values(ascending=False).index.tolist()
    top_lr = lr_coef.reindex(lr_coef.abs().sort_values(ascending=False).index).index.tolist()

    st.subheader("Key takeaway")
    st.write(
        f"Across all three importance views, **{top_rf[0]}** is the strongest predictor "
        f"(RF Gini = {rf_imp[top_rf[0]]:.3f}, RF permutation ΔAUC = {rf_perm_mean[top_rf[0]]:.3f}, "
        f"LR std. coef = {lr_coef[top_rf[0]]:.3f}). "
        f"For Random Forest impurity, the next most influential features are **{top_rf[1]}** ({rf_imp[top_rf[1]]:.3f}) "
        f"and **{top_rf[2]}** ({rf_imp[top_rf[2]]:.3f}); for permutation importance they are "
        f"**{top_perm[1]}** ({rf_perm_mean[top_perm[1]]:.3f}) and **{top_perm[2]}** ({rf_perm_mean[top_perm[2]]:.3f}); "
        f"and for Logistic Regression magnitude they are **{top_lr[1]}** ({lr_coef[top_lr[1]]:.3f}) "
        f"and **{top_lr[2]}** ({lr_coef[top_lr[2]]:.3f})."
    )


def render_explorer_page() -> None:
    """Page 4: Dataset exploration, zero-as-missing audit, distributions, correlations."""
    st.header("Data explorer")
    treat_missing = st.toggle("Treat zeros as missing (NaN) in clinical measurements", value=True)
    df = get_dataset(treat_missing)
    raw_df = get_dataset(False)

    c1, c2, c3 = st.columns(3)
    c1.metric("Total rows", f"{len(df)}")
    c2.metric("Diabetic (1)", f"{int((df[TARGET] == 1).sum())} ({(df[TARGET] == 1).mean() * 100:.1f}%)")
    c3.metric("Non-diabetic (0)", f"{int((df[TARGET] == 0).sum())} ({(df[TARGET] == 0).mean() * 100:.1f}%)")

    st.dataframe(
        df.head(50),
        hide_index=True,
        width="stretch",
        alt="Preview of the first 50 rows of the Pima Indians Diabetes dataset.",
    )

    col_a, col_b = st.columns(2)
    with col_a:
        vc = df[TARGET].value_counts().sort_index()
        fig_cls = px.bar(
            x=["Non-diabetic (0)", "Diabetic (1)"],
            y=[int(vc.get(0, 0)), int(vc.get(1, 0))],
            color=["Non-diabetic (0)", "Diabetic (1)"],
            color_discrete_map={"Non-diabetic (0)": "#4C78A8", "Diabetic (1)": "#E45756"},
            labels={"x": "Outcome", "y": "Count"},
            title="Class balance",
        )
        fig_cls.update_layout(showlegend=False, height=320, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_cls, width="stretch", alt="Bar chart showing class balance.")

    with col_b:
        zero_counts = pd.Series(
            {col: int((raw_df[col] == 0).sum()) for col in ZERO_AS_MISSING + ["Pregnancies"]}
        ).sort_values(ascending=True)
        fig_zeros = px.bar(
            x=zero_counts.values,
            y=zero_counts.index,
            orientation="h",
            labels={"x": "Zero-coded records", "y": ""},
            title="Zero values per feature in raw CSV",
            color_discrete_sequence=["#F58518"],
        )
        fig_zeros.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_zeros, width="stretch", alt="Bar chart of zero-coded values per feature.")

    st.subheader("Feature distribution by outcome")
    hist_feat = st.selectbox("Select feature", FEATURES, index=1)
    plot_df = df[[hist_feat, TARGET]].dropna().copy()
    plot_df["OutcomeLabel"] = plot_df[TARGET].map({0: "Non-diabetic (0)", 1: "Diabetic (1)"})
    fig_hist = px.histogram(
        plot_df,
        x=hist_feat,
        color="OutcomeLabel",
        barmode="overlay",
        nbins=30,
        opacity=0.65,
        color_discrete_map={"Non-diabetic (0)": "#4C78A8", "Diabetic (1)": "#E45756"},
        title=f"{hist_feat} distribution by outcome",
    )
    fig_hist.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10), legend_title_text="")
    st.plotly_chart(fig_hist, width="stretch", alt=f"Histogram of {hist_feat} grouped by diabetes outcome.")

    st.subheader("Correlation heatmap")
    corr = df.corr(numeric_only=True).round(2)
    fig_corr = px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Pearson correlation matrix",
    )
    fig_corr.update_layout(height=480, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig_corr, width="stretch", alt="Correlation heatmap of dataset features and outcome.")


def render_batch_page(selected_model: str) -> None:
    """Page 5: Batch CSV upload, validation, prediction, and CSV download."""
    st.header("Batch prediction")
    st.write(
        "Upload a CSV containing the 8 feature columns (case-insensitive). "
        "Zeros in Glucose, BloodPressure, SkinThickness, Insulin, and BMI or blank cells are treated as missing."
    )

    template_df = pd.DataFrame(
        [PRESETS["Low-risk example"], PRESETS["Borderline example"], PRESETS["High-risk example"]],
        columns=FEATURES,
    )
    st.download_button(
        label="Download template CSV",
        data=template_df.to_csv(index=False).encode("utf-8"),
        file_name="diabetes_batch_template.csv",
        mime="text/csv",
        icon=":material/download:",
    )

    uploaded = st.file_uploader("Upload patient CSV", type=["csv"])
    if uploaded is None:
        return

    try:
        input_df = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read CSV: {exc}", icon=":material/error:")
        return

    try:
        out_df = predict_batch(input_df, selected_model)
    except ValueError as exc:
        st.error(str(exc), icon=":material/error:")
        return

    invalid_df = out_df[out_df["validation_error"] != ""]
    valid_df = out_df[out_df["validation_error"] == ""]

    c1, c2, c3 = st.columns(3)
    c1.metric("Total rows", len(out_df))
    c2.metric("Valid rows predicted", len(valid_df))
    c3.metric("Invalid rows", len(invalid_df))

    if not valid_df.empty:
        band_counts = (
            valid_df["risk_band"]
            .value_counts()
            .reindex(["Low", "Moderate", "High", "Very high"], fill_value=0)
        )
        st.subheader("Risk band summary")
        b_cols = st.columns(4)
        for col, (band_name, cnt) in zip(b_cols, band_counts.items()):
            col.metric(band_name, int(cnt))

    if not invalid_df.empty:
        st.warning(
            f"{len(invalid_df)} row(s) failed validation and were skipped (see `validation_error` column).",
            icon=":material/warning:",
        )

    st.dataframe(
        out_df,
        hide_index=True,
        width="stretch",
        alt="Batch prediction results table with probability, label, risk band, and validation errors.",
    )

    st.download_button(
        label="Download predictions CSV",
        data=out_df.to_csv(index=False).encode("utf-8"),
        file_name="diabetes_predictions.csv",
        mime="text/csv",
        type="primary",
        icon=":material/download:",
    )


def render_about_page() -> None:
    """Page 6: Pipeline methodology, threshold selection, and limitations."""
    st.header("About this prototype")
    summary = get_json_artifact("train_summary.json")
    best_params = get_json_artifact("best_params.json")

    st.subheader("Pipeline & data handling")
    st.write(
        "Each model is packaged as a single scikit-learn `Pipeline` so preprocessing statistics are "
        "learned strictly from training folds without test-set leakage:"
    )
    st.markdown(
        "- **Zero-as-missing cleaning:** Zeros in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI` "
        "are converted to `NaN`. Zeros in `Pregnancies` are kept as valid counts.\n"
        "- **Imputation:** `SimpleImputer(strategy='median')` replaces missing values inside the pipeline.\n"
        "- **Scaling:** `StandardScaler` is applied for Logistic Regression, KNN, and Naive Bayes; tree models use unscaled values.\n"
        "- **Hyperparameter tuning:** 5-fold stratified cross-validation optimising ROC-AUC on the 80% training split (614 rows).\n"
        "- **Threshold selection:** Chosen from out-of-fold training probabilities (`cross_val_predict`) as the highest threshold "
        "achieving recall >= 0.75 (or max F2 if none reaches 0.75). The 20% test set (154 rows) is never used to tune thresholds.\n"
        "- **Final deployment models:** After evaluation, best hyperparameters are refit on the full 768-row cleaned dataset."
    )

    st.subheader("Best hyperparameters")
    bp_rows = [
        {"Model": name, "Best CV ROC-AUC": round(info["cv_roc_auc"], 3), "Hyperparameters": json.dumps(info["params"])}
        for name, info in best_params.items()
    ]
    st.dataframe(pd.DataFrame(bp_rows), hide_index=True, width="stretch", alt="Best hyperparameters per model.")

    st.subheader("Limitations")
    st.markdown(
        "- **Small dataset:** 768 records (154 in the held-out test set), so metric differences between top models are within sampling noise.\n"
        "- **Population scope:** Collected from female patients of Pima Indian heritage aged 21+; predictions may not generalise to other demographics.\n"
        "- **Educational use only:** This system is not clinically validated and must not be used for diagnosis or treatment."
    )
    st.caption(
        f"Last trained (UTC): {summary['trained_at_utc']} | "
        f"scikit-learn {summary['versions']['scikit_learn']} | "
        f"Python {summary['versions']['python']}"
    )


def main() -> None:
    """Main Streamlit app entrypoint."""
    st.warning(DISCLAIMER_TEXT, icon=":material/warning:")

    if not artifacts_exist():
        _render_missing_artifacts_gate()
        return

    with st.sidebar:
        st.title("Navigation")
        page = st.radio(
            "Go to",
            options=[
                "Predict",
                "Compare Models",
                "Feature Importance",
                "Data Explorer",
                "Batch Prediction",
                "About",
            ],
            label_visibility="collapsed",
        )
        st.divider()
        selected_model = st.selectbox(
            "Active model",
            options=MODEL_NAMES,
            index=0,
            help="Logistic Regression is the default because it is dependable and directly explainable.",
        )
        st.caption(MODEL_DESCRIPTIONS[selected_model])

    if page == "Predict":
        render_predict_page(selected_model)
    elif page == "Compare Models":
        render_compare_page()
    elif page == "Feature Importance":
        render_importance_page()
    elif page == "Data Explorer":
        render_explorer_page()
    elif page == "Batch Prediction":
        render_batch_page(selected_model)
    elif page == "About":
        render_about_page()


if __name__ == "__main__":
    main()

