"""Streamlit entry point for the Diabetes Prediction System prototype."""

import json
from typing import Any

import numpy as np
import pandas as pd
import plotly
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
from ui import components as ui
from ui.hero import build_hero_html
from ui.theme import (
    AMBER,
    AXIS,
    BAND_ORDER,
    BAND_STYLE,
    CORAL,
    DATA_ACCENT,
    DATA_MUTED,
    DATA_PLUM,
    DATA_SECOND,
    DIABETIC,
    DIVERGING_SCALE,
    EMERALD,
    FOREST,
    LAVENDER,
    MODEL_COLORS,
    NON_DIABETIC,
    OUTCOME_COLORS,
    SEQUENTIAL_SCALE,
    SURFACE,
    TEAL,
    TEXT_1,
    TEXT_2,
    TEXT_3,
    inject_css,
    render_html,
    show_chart,
)

st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon=":material/health_and_safety:",
    layout="wide",
    initial_sidebar_state="auto",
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
PRESET_ICONS = {
    "Low-risk example": ":material/favorite:",
    "Borderline example": ":material/balance:",
    "High-risk example": ":material/warning:",
}

PAGES: list[tuple[str, str, str]] = [
    ("Predict", "predict", ":material/monitor_heart:"),
    ("Compare Models", "compare", ":material/leaderboard:"),
    ("Feature Importance", "importance", ":material/insights:"),
    ("Data Explorer", "explorer", ":material/dataset:"),
    ("Batch Prediction", "batch", ":material/upload_file:"),
    ("About", "about", ":material/info:"),
]
PAGE_ICON = {name: ico for name, _, ico in PAGES}
PAGE_SLUG = {name: slug for name, slug, _ in PAGES}
OUTCOME_LABELS = {0: "Non-diabetic (0)", 1: "Diabetic (1)"}


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------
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


@st.cache_data
def get_reference() -> dict[str, dict[str, Any]]:
    """Reference bands per feature (clinical where standard, else cohort quartiles)."""
    return ui.build_reference(get_dataset(True))


@st.cache_data
def get_hero_stats() -> dict[str, Any]:
    """Real cohort statistics shown in the hero."""
    df = get_dataset(True)
    metrics = get_json_artifact("metrics.json")
    best_model = max(MODEL_NAMES, key=lambda n: metrics[n]["default_0.5"]["roc_auc"])
    medians = {
        feat: (float(df.loc[df[TARGET] == 0, feat].median()), float(df.loc[df[TARGET] == 1, feat].median()))
        for feat in ["Glucose", "Insulin", "BMI", "BloodPressure"]
    }
    return {
        "n": int(len(df)),
        "pct_diabetic": float((df[TARGET] == 1).mean() * 100),
        "best_model": best_model,
        "best_auc": float(metrics[best_model]["default_0.5"]["roc_auc"]),
        "medians": medians,
        "glucose_hist": {
            "non": ui.glucose_hist_points(df.loc[df[TARGET] == 0, "Glucose"].to_numpy(dtype=float)),
            "dia": ui.glucose_hist_points(df.loc[df[TARGET] == 1, "Glucose"].to_numpy(dtype=float)),
        },
    }


def _model_medians(model_name: str) -> dict[str, float]:
    stats = get_cached_model(model_name).named_steps["imp"].statistics_
    return {feat: float(stats[i]) for i, feat in enumerate(FEATURES)}


# ---------------------------------------------------------------------------
# Form state
# ---------------------------------------------------------------------------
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


def _slider_format(feat: str) -> str:
    meta = FEATURE_META[feat]
    if meta["is_int"]:
        return "%d"
    step = float(meta["step"])
    if step >= 1:
        return "%.0f"
    if step >= 0.1:
        return "%.1f"
    return "%.2f"


# ---------------------------------------------------------------------------
# Artifact gate
# ---------------------------------------------------------------------------
def _artifact_load_error() -> str | None:
    """Try loading every saved model; return an error message if any fails.

    Saved .joblib files can fail to load when the installed scikit-learn or
    Python version differs from the one used for training. Retraining fixes it.
    """
    for name in MODEL_NAMES:
        try:
            load_model(name)
        except Exception as exc:  # noqa: BLE001 - any unpickling failure means retrain
            clear_caches()
            return f"Could not load the saved {name} model ({type(exc).__name__}: {exc})."
    return None


def _render_missing_artifacts_gate(reason: str | None = None) -> None:
    """Show a training prompt when artifacts are missing or cannot be loaded."""
    render_html(
        ui.page_header(
            "Setup required",
            "Train the models to get started",
            "The prediction engine needs its trained model files before the platform can open.",
        )
    )
    if reason is None:
        st.error(
            "Trained model artifacts were not found in `artifacts/`.",
            title="Models not trained yet",
            icon=":material/error:",
        )
    else:
        st.error(
            f"{reason} This usually means the models were trained with a different "
            "Python or scikit-learn version. Retrain to rebuild them for your setup.",
            title="Saved models could not be loaded",
            icon=":material/error:",
        )
    st.write(
        "Click the button below to run the training pipeline (`python -m src.train`) "
        "and generate all models and evaluation metrics."
    )
    if st.button("Train models now", type="primary", icon=":material/model_training:"):
        placeholder = st.empty()
        placeholder.markdown(ui.skeleton(5), unsafe_allow_html=True)
        with st.spinner("Training and tuning all 5 models (this takes ~20-60 seconds)..."):
            train_all(verbose=False)
            clear_caches()
            st.cache_data.clear()
            st.cache_resource.clear()
        placeholder.empty()
        st.success("Training complete! Reloading app...")
        st.rerun()


# ---------------------------------------------------------------------------
# Page 1: Predict
# ---------------------------------------------------------------------------
def render_predict_page(selected_model: str, reduce_motion: bool) -> None:
    """Page 1: Single-patient risk prediction, explanation, and what-if analysis."""
    _init_form_state()
    ref = get_reference()

    # Hero HTML is generated from our own template and dataset numbers only (trusted).
    render_html(build_hero_html(get_hero_stats(), reduce_motion))

    render_html(
        ui.section(
            "Patient assessment",
            "Adjust each measurement or load an example profile. Reference bands give clinical context only; "
            "the model always uses the raw values you enter.",
            "activity",
        )
    )
    p_cols = st.columns(3)
    for col, (preset_name, preset_vals) in zip(p_cols, PRESETS.items()):
        with col:
            st.button(
                preset_name,
                width="stretch",
                icon=PRESET_ICONS[preset_name],
                on_click=_apply_preset,
                args=(preset_vals,),
                key=f"preset_{preset_name}",
            )

    left_col, right_col = st.columns([1.4, 1], gap="large")

    with left_col:
        patient_input: dict[str, Any] = {}
        c1, c2 = st.columns(2, gap="medium")
        for idx, feat in enumerate(FEATURES):
            meta = FEATURE_META[feat]
            target_col = c1 if idx < len(FEATURES) // 2 else c2  # fill columns top-to-bottom (keeps mobile order)
            with target_col:
                with st.container(key=f"feat_{feat}"):
                    is_unknown = bool(st.session_state.get(f"unk_{feat}", False)) if meta["optional"] else False
                    current = st.session_state[f"inp_{feat}"]
                    median_val = _model_medians(selected_model)[feat]
                    render_html(ui.feature_header(feat, None if is_unknown else current, median_val, ref))

                    label_text = f"{meta['label']} ({meta['unit']})"
                    if meta["is_int"]:
                        val = st.slider(
                            label_text,
                            min_value=int(meta["min"]),
                            max_value=int(meta["max"]),
                            step=int(meta["step"]),
                            key=f"inp_{feat}",
                            help=meta["help"],
                            disabled=is_unknown,
                            format=_slider_format(feat),
                            label_visibility="collapsed",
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
                            format=_slider_format(feat),
                            label_visibility="collapsed",
                        )
                    if meta["optional"]:
                        st.toggle(
                            "Not measured",
                            key=f"unk_{feat}",
                            help="Turn on if this measurement is unavailable (it will be imputed with the training median).",
                        )

                    patient_input[feat] = None if is_unknown else val

    with right_col:
        with st.container(key="result_panel"):
            ok, errors = validate_input(patient_input)
            if not ok:
                for err in errors:
                    render_html(ui.callout(err, "crit", "octagon"))
                return

            # Warm resource cache for selected model
            get_cached_model(selected_model)
            result = predict_one(patient_input, selected_model)
            render_html(ui.result_panel(result, MODEL_COLORS[selected_model]))

            if result["imputed_features"]:
                names = ", ".join(FEATURE_META[f]["label"] for f in result["imputed_features"])
                render_html(
                    ui.callout(
                        f"<b>Imputed values:</b> {names} were not provided and were replaced by the training median.",
                        "warn",
                        "info",
                    )
                )

            exp = explain_one(patient_input, selected_model)
            if exp["is_approximate"]:
                method_note = (
                    "Approximate local sensitivity: each bar shows the change in predicted probability "
                    "when moving that feature from the training median to the patient's value."
                )
            else:
                method_note = (
                    f"Exact Logistic Regression log-odds contributions (intercept = {exp['intercept']:.3f}, "
                    f"total log-odds = {exp['log_odds']:.3f})."
                )
            render_html(
                '<div class="mx-card mx-contrib-card" style="margin-top:2px">'
                f'<h4><span class="mx-h4-ico">{ui.icon("chart", 16)}</span>Feature contributions for this prediction</h4>'
                f'<p class="mx-muted" style="margin-bottom:10px">Hover a row for details. {method_note}</p>'
                f"{ui.contribution_bars(exp, _model_medians(selected_model))}"
                '<p class="mx-muted" style="margin-top:12px">These show how this model weighted the inputs for this '
                "patient. They are statistical associations, not medical causes.</p></div>"
            )

    render_html(
        ui.section(
            "What-if sensitivity analysis",
            "Vary one measurement across its full range while holding the others fixed, and watch the predicted probability respond.",
            "sparkles",
        )
    )
    wf_col1, wf_col2 = st.columns([1, 3], gap="large")
    with wf_col1:
        wf_feature = st.selectbox(
            "Feature to vary",
            options=FEATURES,
            index=FEATURES.index("Glucose"),
            format_func=lambda f: FEATURE_META[f]["label"],
            key="wf_feature",
        )
        meta_wf = FEATURE_META[wf_feature]
        grid_vals = np.linspace(float(meta_wf["min"]), float(meta_wf["max"]), 60)
        wf_df = what_if(patient_input, wf_feature, grid_vals, selected_model)
        current_val = patient_input[wf_feature]
        if current_val is None:
            imp_medians = get_cached_model(selected_model).named_steps["imp"].statistics_
            current_val = float(imp_medians[FEATURES.index(wf_feature)])
            current_note = f"Current value is imputed median ({current_val:.1f})."
        else:
            current_note = f"Current value: {float(current_val):.2f} {meta_wf['unit']}"
        cur_prob = float(np.interp(float(current_val), wf_df[wf_feature], wf_df["probability"]))
        p_lo, p_hi = float(wf_df["probability"].min()), float(wf_df["probability"].max())
        render_html(
            '<div class="mx-card mx-readout">'
            f'<div class="mx-muted">{current_note}</div>'
            f'<div class="mx-readout-num">{cur_prob * 100:.1f}%</div>'
            f'<div class="mx-muted">predicted probability at the current value</div>'
            '<div class="mx-readout-range" aria-hidden="true"><div class="mx-side-auc-track">'
            f'<div class="mx-side-auc-fill" style="left:{p_lo * 100:.1f}%;width:{max(p_hi - p_lo, 0.004) * 100:.1f}%"></div>'
            f'<div class="mx-readout-dot" style="left:{cur_prob * 100:.1f}%"></div></div></div>'
            f'<div class="mx-muted" style="margin-top:8px">Range on curve: {p_lo * 100:.1f}% '
            f'&ndash; {p_hi * 100:.1f}% (bar shows 0&ndash;100%)</div></div>'
        )

    with wf_col2:
        thr = result["threshold"]
        fig_wf = go.Figure()
        fig_wf.add_hrect(
            y0=thr, y1=1, fillcolor="rgba(214,113,94,0.07)", line_width=0,
            annotation_text="Predicted class 1 region", annotation_position="top left",
            annotation_font=dict(color=TEXT_3, size=11),
        )
        fig_wf.add_trace(
            go.Scatter(
                x=wf_df[wf_feature],
                y=wf_df["probability"],
                mode="lines",
                name="Predicted probability",
                line=dict(color=DATA_ACCENT, width=2.4),
                fill="tozeroy",
                fillcolor="rgba(0,125,98,0.09)",
                hovertemplate=f"{meta_wf['label']}: %{{x:.2f}} {meta_wf['unit']}<br>Probability: %{{y:.1%}}<extra></extra>",
            )
        )
        fig_wf.add_trace(
            go.Scatter(
                x=[float(current_val)], y=[cur_prob], mode="markers", name="Current",
                marker=dict(size=12, color=SURFACE, line=dict(color=FOREST, width=2.5)),
                hovertemplate="Current value<br>%{x:.2f} &rarr; %{y:.1%}<extra></extra>",
            )
        )
        fig_wf.add_hline(
            y=thr,
            line_dash="dash",
            line_color=TEXT_2,
            line_width=1,
            annotation_text=f"Threshold ({thr:.2f})",
            annotation_font=dict(color=TEXT_2, size=11),
        )
        fig_wf.add_vline(x=float(current_val), line_dash="dot", line_width=1, line_color=AMBER)
        fig_wf.update_layout(
            title=f"Predicted probability vs {meta_wf['label']} ({selected_model})",
            xaxis_title=f"{meta_wf['label']} ({meta_wf['unit']})",
            yaxis_title="Predicted probability",
            yaxis=dict(range=[0, 1], tickformat=".0%"),
            showlegend=False,
            hovermode="x unified",
            margin=dict(r=28),
        )
        show_chart(fig_wf, f"Line chart showing how predicted probability varies with {wf_feature}.", height=330)


# ---------------------------------------------------------------------------
# Page 2: Compare models
# ---------------------------------------------------------------------------
def render_compare_page(selected_model: str) -> None:
    """Page 2: Test-set model comparison, ROC curves, and confusion matrices."""
    metrics = get_json_artifact("metrics.json")
    render_html(
        ui.page_header(
            "Model performance",
            "Compare models on held-out test set (n = 154)",
            "Five tuned classifiers, each evaluated once on the same 154 held-out patients (54 diabetic, 100 non-diabetic). "
            "The model selected in the sidebar is highlighted.",
            [ui.chip(f"Active: <b>{selected_model}</b>", MODEL_COLORS[selected_model])],
        )
    )

    mode = st.segmented_control(
        "Evaluation threshold",
        options=["Tuned threshold (OOF recall >= 0.75)", "Default threshold (0.50)"],
        default="Tuned threshold (OOF recall >= 0.75)",
        key="cmp_mode",
    )
    key = "tuned" if mode and mode.startswith("Tuned") else "default_0.5"

    metric_keys = [("roc_auc", "AUC"), ("accuracy", "accuracy"), ("recall", "recall"), ("precision", "precision"), ("f1", "F1")]
    best = {k: max(MODEL_NAMES, key=lambda n: metrics[n][key][k]) for k, _ in metric_keys}
    cards = []
    for i, name in enumerate(MODEL_NAMES):
        tags = [f"Top {label}" for k, label in metric_keys if best[k] == name]
        cards.append(
            ui.model_card(name, MODEL_COLORS[name], name == selected_model, metrics[name][key], metrics[name]["cv_roc_auc"], tags, i)
        )
    render_html(ui.grid(cards, 165))
    render_html(
        ui.callout(
            "Note: With only 154 test rows, small metric differences between top models are within sampling noise.",
            "info",
        )
    )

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
    metric_cols = ["Accuracy", "Precision", "Recall", "F1", "Specificity", "Test ROC-AUC"]

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        melt_df = table_df.melt(id_vars=["Model"], value_vars=metric_cols, var_name="Metric", value_name="Score")
        fig_bar = px.bar(
            melt_df,
            x="Metric",
            y="Score",
            color="Model",
            barmode="group",
            color_discrete_map=MODEL_COLORS,
            category_orders={"Model": MODEL_NAMES, "Metric": metric_cols},
            title=f"Metric comparison ({key})",
        )
        fig_bar.update_traces(hovertemplate="%{fullData.name}<br>%{x}: %{y:.3f}<extra></extra>", marker_line_width=0)
        fig_bar.update_layout(
            yaxis=dict(range=[0, 1.05]), xaxis_title="",
            legend=dict(orientation="h", y=-0.18, x=0),
        )
        show_chart(fig_bar, "Grouped bar chart comparing model metrics on the test set.", height=420)

    with c2:
        radar_metrics = ["Accuracy", "Precision", "Recall", "F1", "Specificity", "Test ROC-AUC"]
        fig_radar = go.Figure()
        for name in MODEL_NAMES:
            r = table_df.loc[table_df["Model"] == name, radar_metrics].iloc[0].tolist()
            active = name == selected_model
            color = MODEL_COLORS[name]
            fig_radar.add_trace(
                go.Scatterpolar(
                    r=r + [r[0]],
                    theta=radar_metrics + [radar_metrics[0]],
                    name=name,
                    line=dict(color=color, width=2.6 if active else 1.3),
                    fill="toself",
                    opacity=1 if active else 0.7,
                    hovertemplate=f"{name}<br>%{{theta}}: %{{r:.3f}}<extra></extra>",
                )
            )
        for tr in fig_radar.data:
            hexc = tr.line.color.lstrip("#")
            rgb = tuple(int(hexc[i:i + 2], 16) for i in (0, 2, 4))
            tr.fillcolor = f"rgba({rgb[0]},{rgb[1]},{rgb[2]},{0.14 if tr.name == selected_model else 0.02})"
        fig_radar.update_layout(
            title="Performance profile (radar)",
            polar=dict(
                radialaxis=dict(range=[0.4, 0.9], tickformat=".1f", angle=0, tickangle=0, tickfont=dict(size=9)),
                angularaxis=dict(rotation=90, direction="clockwise"),
            ),
            legend=dict(orientation="h", y=-0.12, x=0),
        )
        show_chart(fig_radar, "Radar chart comparing each model's metric profile.", height=420)

    c3, c4 = st.columns([1.25, 1], gap="medium")
    with c3:
        fig_roc = go.Figure()
        fig_roc.add_trace(
            go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random chance", line=dict(dash="dash", width=1, color=AXIS))
        )
        for name in MODEL_NAMES:
            rc = metrics[name]["roc_curve"]
            auc_val = metrics[name]["default_0.5"]["roc_auc"]
            active = name == selected_model
            fig_roc.add_trace(
                go.Scatter(
                    x=rc["fpr"],
                    y=rc["tpr"],
                    mode="lines",
                    name=f"{name} (AUC = {auc_val:.3f})",
                    line=dict(color=MODEL_COLORS[name], width=2.8 if active else 1.5, shape="hv"),
                    opacity=1 if active else 0.75,
                    hovertemplate=f"{name}<br>FPR %{{x:.2f}} &middot; TPR %{{y:.2f}}<extra></extra>",
                )
            )
        fig_roc.update_layout(
            title="ROC curves (test set)",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            legend=dict(x=0.42, y=0.04, bgcolor="rgba(255,255,255,0.9)", bordercolor="#E7E4DB", borderwidth=1),
        )
        show_chart(fig_roc, "ROC curves for all 5 models on the test set.", height=420)

    with c4:
        cm_model = st.selectbox(
            "Select model for confusion matrix", MODEL_NAMES, index=MODEL_NAMES.index(selected_model), key="cm_model"
        )
        cm_data = metrics[cm_model][key]
        z = [[cm_data["tn"], cm_data["fp"]], [cm_data["fn"], cm_data["tp"]]]
        fig_cm = go.Figure(
            go.Heatmap(
                z=z,
                x=["Predicted 0 (No)", "Predicted 1 (Yes)"],
                y=["Actual 0 (No)", "Actual 1 (Yes)"],
                text=[["True negative", "False positive"], ["False negative", "True positive"]],
                texttemplate="%{text}<br><b>%{z}</b>",
                textfont=dict(size=14),
                colorscale=SEQUENTIAL_SCALE,
                showscale=False,
                xgap=4,
                ygap=4,
                hovertemplate="%{y} / %{x}: %{z}<extra></extra>",
            )
        )
        fig_cm.update_layout(
            title=dict(text=f"{cm_model} confusion matrix", subtitle=dict(text=f"threshold = {cm_data['threshold']:.2f}", font=dict(size=11))),
            yaxis=dict(autorange="reversed", showgrid=False, showline=False, ticks=""),
            xaxis=dict(showgrid=False, side="bottom", showline=False, ticks=""),
            margin=dict(t=84),
        )
        show_chart(fig_cm, f"Confusion matrix heatmap for {cm_model}.", height=340)

    render_html(ui.section("Detailed metrics table", "Sortable; bars show each score on a 0-1 scale.", "grid"))
    prog = {c: st.column_config.ProgressColumn(c, min_value=0.0, max_value=1.0, format="%.3f") for c in metric_cols + ["CV ROC-AUC"]}
    st.dataframe(
        table_df,
        hide_index=True,
        width="stretch",
        column_config=prog,
        alt="Table comparing test-set classification metrics across all 5 models.",
    )

    # Optional nested CV table if nested.json exists
    nested_candidates = [PROJECT_ROOT / "nested.json", PROJECT_ROOT.parent / "nested.json"]
    nested_path = next((p for p in nested_candidates if p.exists()), None)
    if nested_path is not None:
        render_html(ui.section("Nested cross-validation reference (5x2 repeated)", "", "layers"))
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


# ---------------------------------------------------------------------------
# Page 3: Feature importance
# ---------------------------------------------------------------------------
def render_importance_page() -> None:
    """Page 3: Global feature importance across RF and Logistic Regression."""
    imp = load_global_importance()
    ref = get_reference()

    rf_imp = pd.Series(imp["rf_impurity"]).sort_values(ascending=True)
    rf_perm_mean = pd.Series({k: v["mean"] for k, v in imp["rf_permutation"].items()}).sort_values(ascending=True)
    rf_perm_std = pd.Series({k: v["std"] for k, v in imp["rf_permutation"].items()})
    lr_coef = pd.Series(imp["lr_coefficients"]).sort_values(ascending=True)

    # consensus: mean of per-method magnitudes normalised to the top feature
    gini_n = rf_imp / rf_imp.max()
    perm_n = rf_perm_mean.clip(lower=0) / max(rf_perm_mean.max(), 1e-9)
    lr_n = lr_coef.abs() / lr_coef.abs().max()
    consensus = ((gini_n + perm_n + lr_n) / 3).sort_values(ascending=False)
    rank_gini = rf_imp.rank(ascending=False).astype(int)
    rank_perm = rf_perm_mean.rank(ascending=False).astype(int)
    rank_lr = lr_coef.abs().rank(ascending=False).astype(int)

    render_html(
        ui.page_header(
            "Explainability",
            "Global feature importance",
            "Which measurements the models rely on most, from three complementary views: Random Forest impurity, "
            "Random Forest permutation on the test set, and standardised Logistic Regression coefficients.",
            [ui.chip(f"Strongest signal: <b>{FEATURE_META[consensus.index[0]]['label']}</b>", AMBER)],
        )
    )

    left, right = st.columns([1.15, 1], gap="large")
    with left:
        rows = [
            (
                FEATURE_META[f]["label"],
                f"Gini #{rank_gini[f]} · Perm #{rank_perm[f]} · LR #{rank_lr[f]}",
                float(consensus[f]),
                f"{consensus[f]:.2f}",
            )
            for f in consensus.index
        ]
        render_html(
            '<div class="mx-card"><h4>Consensus ranking</h4>'
            '<p class="mx-muted" style="margin-bottom:14px">Average of the three methods, each scaled so its top feature = 1.00.</p>'
            f"{ui.rank_bars(rows)}</div>"
        )

    with right:
        with st.container(key="card_featexplain"):
            feat = st.selectbox(
                "Explore a feature",
                FEATURES,
                index=FEATURES.index(consensus.index[0]),
                format_func=lambda f: FEATURE_META[f]["label"],
                key="imp_feature",
            )
            meta = FEATURE_META[feat]
            coef = float(lr_coef[feat])
            direction = (
                "Higher values push Logistic Regression toward a diabetic prediction."
                if coef > 0
                else "Higher values push Logistic Regression toward a non-diabetic prediction."
            )
            tiles = ui.grid(
                [
                    ui.stat_tile("RF Gini", f"{rf_imp[feat]:.3f}", f"rank #{rank_gini[feat]} of 8", "layers", DATA_ACCENT, 0),
                    ui.stat_tile(
                        "Permutation", f"{rf_perm_mean[feat]:.3f}",
                        f"AUC drop ± {rf_perm_std[feat]:.3f} · rank #{rank_perm[feat]}", "target", DATA_SECOND, 1,
                    ),
                    ui.stat_tile("LR coef", f"{coef:+.3f}", f"rank #{rank_lr[feat]} by size", "activity", DIABETIC if coef > 0 else NON_DIABETIC, 2),
                ],
                118,
            )
            render_html(
                f'<div style="display:flex;gap:12px;align-items:center;margin:6px 0 10px">'
                f'<div class="mx-feat-ico">{ui.icon(ui.FEATURE_ICONS[feat], 20)}</div>'
                f'<div><div class="mx-feat-name">{meta["label"]}</div><div class="mx-feat-unit">{meta["unit"]}</div></div></div>'
                f'<p style="color:var(--text-2);font-size:.86rem;margin:0 0 12px">{meta["help"]} {direction}</p>'
                f'<div class="mx-compact">{tiles}</div>'
                f'<p class="mx-muted" style="margin:12px 0 6px">{ref[feat]["source"]}</p>'
                '<p class="mx-muted" style="margin:0 0 8px">Importance describes how much these models rely on a feature in this '
                "dataset. It does not establish medical causation.</p>"
            )

    render_html(ui.section("Importance by method", "Hover the bars for exact values.", "chart"))
    c1, c2, c3 = st.columns(3, gap="medium")
    labels_of = lambda idx: [FEATURE_META[f]["label"] for f in idx]  # noqa: E731
    with c1:
        fig1 = go.Figure(
            go.Bar(
                x=rf_imp.values, y=labels_of(rf_imp.index), orientation="h", marker_color=DATA_ACCENT,
                hovertemplate="%{y}: %{x:.3f}<extra></extra>",
            )
        )
        fig1.update_layout(title="Random Forest (Gini impurity)", xaxis_title="Importance", margin=dict(r=28))
        show_chart(fig1, "Random Forest Gini impurity feature importance.", height=380)

    with c2:
        fig2 = go.Figure(
            go.Bar(
                x=rf_perm_mean.values,
                y=labels_of(rf_perm_mean.index),
                orientation="h",
                error_x=dict(type="data", array=rf_perm_std[rf_perm_mean.index].values, color=TEXT_2, thickness=1, width=3),
                marker_color=DATA_SECOND,
                hovertemplate="%{y}: %{x:.3f} AUC drop<extra></extra>",
            )
        )
        fig2.update_layout(title="RF permutation (test ROC-AUC drop)", xaxis_title="Mean AUC drop", margin=dict(r=28))
        show_chart(fig2, "Random Forest permutation importance on the test set.", height=380)

    with c3:
        colors = [DIABETIC if v > 0 else NON_DIABETIC for v in lr_coef.values]
        fig3 = go.Figure(
            go.Bar(
                x=lr_coef.values, y=labels_of(lr_coef.index), orientation="h", marker_color=colors,
                hovertemplate="%{y}: %{x:+.3f}<extra></extra>",
            )
        )
        fig3.update_layout(
            title="Logistic Regression (std. coefficients)",
            xaxis_title="Standardised coefficient",
            annotations=[
                dict(
                    text=f"<span style='color:{DIABETIC}'>■</span> raises risk  <span style='color:{NON_DIABETIC}'>■</span> lowers risk",
                    x=1, y=1.0, xref="paper", yref="paper", showarrow=False, xanchor="right", yanchor="bottom", font=dict(size=11, color=TEXT_2),
                )
            ],
            margin=dict(r=28, t=70),
        )
        show_chart(fig3, "Standardised Logistic Regression coefficients.", height=380)

    top_rf = rf_imp.sort_values(ascending=False).index.tolist()
    top_perm = rf_perm_mean.sort_values(ascending=False).index.tolist()
    top_lr = lr_coef.reindex(lr_coef.abs().sort_values(ascending=False).index).index.tolist()

    render_html(ui.section("Key takeaway", "", "sparkles"))
    render_html(
        ui.callout(
            f"Across all three importance views, <b>{top_rf[0]}</b> is the strongest predictor "
            f"(RF Gini = {rf_imp[top_rf[0]]:.3f}, RF permutation &Delta;AUC = {rf_perm_mean[top_rf[0]]:.3f}, "
            f"LR std. coef = {lr_coef[top_rf[0]]:.3f}). "
            f"For Random Forest impurity, the next most influential features are <b>{top_rf[1]}</b> ({rf_imp[top_rf[1]]:.3f}) "
            f"and <b>{top_rf[2]}</b> ({rf_imp[top_rf[2]]:.3f}); for permutation importance they are "
            f"<b>{top_perm[1]}</b> ({rf_perm_mean[top_perm[1]]:.3f}) and <b>{top_perm[2]}</b> ({rf_perm_mean[top_perm[2]]:.3f}); "
            f"and for Logistic Regression magnitude they are <b>{top_lr[1]}</b> ({lr_coef[top_lr[1]]:.3f}) "
            f"and <b>{top_lr[2]}</b> ({lr_coef[top_lr[2]]:.3f}).",
            "info",
            "sparkles",
        )
    )


# ---------------------------------------------------------------------------
# Page 4: Data explorer
# ---------------------------------------------------------------------------
def render_explorer_page() -> None:
    """Page 4: Dataset exploration, zero-as-missing audit, distributions, correlations."""
    render_html(
        ui.page_header(
            "Dataset analytics",
            "Data explorer",
            "The Pima Indians Diabetes dataset: 768 female patients of Pima Indian heritage aged 21+, "
            "8 clinical measurements and a diabetes outcome.",
        )
    )
    treat_missing = st.toggle("Treat zeros as missing (NaN) in clinical measurements", value=True, key="exp_missing")
    df = get_dataset(treat_missing)
    raw_df = get_dataset(False)

    n = len(df)
    n_dia = int((df[TARGET] == 1).sum())
    n_non = int((df[TARGET] == 0).sum())
    n_missing = int(df[FEATURES].isna().sum().sum())
    complete = int(df[FEATURES].notna().all(axis=1).sum())
    render_html(
        ui.grid(
            [
                ui.stat_tile("Total rows", ui.count_int(n), "patient records", "database", TEAL, 0),
                ui.stat_tile("Diabetic (1)", ui.count_int(n_dia), f"{n_dia / n * 100:.1f}% of records", "activity", CORAL, 1),
                ui.stat_tile("Non-diabetic (0)", ui.count_int(n_non), f"{n_non / n * 100:.1f}% of records", "shield", EMERALD, 2),
                ui.stat_tile(
                    "Missing values", ui.count_int(n_missing),
                    f"{n_missing / (n * len(FEATURES)) * 100:.1f}% of feature cells", "alert", AMBER, 3,
                ),
                ui.stat_tile("Complete rows", ui.count_int(complete), "no missing measurement", "check", LAVENDER, 4),
            ],
            180,
        )
    )

    tabs = st.tabs(
        [
            ":material/donut_large: Overview",
            ":material/bar_chart: Distributions",
            ":material/scatter_plot: Relationships",
            ":material/grid_on: Correlations",
            ":material/rule: Data quality",
            ":material/table: Raw data",
        ]
    )

    with tabs[0]:
        col_a, col_b = st.columns(2, gap="medium")
        with col_a:
            vc = df[TARGET].value_counts().sort_index()
            fig_cls = go.Figure(
                go.Pie(
                    labels=["Non-diabetic (0)", "Diabetic (1)"],
                    values=[int(vc.get(0, 0)), int(vc.get(1, 0))],
                    hole=0.62,
                    marker=dict(colors=[NON_DIABETIC, DIABETIC], line=dict(color=SURFACE, width=2)),
                    textinfo="percent",
                    insidetextorientation="horizontal",
                    textfont=dict(color=SURFACE),
                    hovertemplate="%{label}: %{value} (%{percent})<extra></extra>",
                    sort=False,
                )
            )
            fig_cls.update_layout(
                title="Class balance",
                showlegend=True,
                legend=dict(orientation="h", y=-0.05, x=0.5, xanchor="center"),
                annotations=[dict(text=f"<b>{n}</b><br>patients", showarrow=False, font=dict(size=16, color=TEXT_1))],
            )
            show_chart(fig_cls, "Donut chart showing class balance.", height=360)

        with col_b:
            zero_counts = pd.Series(
                {col: int((raw_df[col] == 0).sum()) for col in ZERO_AS_MISSING + ["Pregnancies"]}
            ).sort_values(ascending=True)
            fig_zeros = go.Figure(
                go.Bar(
                    x=zero_counts.values,
                    y=zero_counts.index,
                    orientation="h",
                    marker_color=[DATA_MUTED if c != "Pregnancies" else DATA_PLUM for c in zero_counts.index],
                    text=zero_counts.values,
                    textposition="outside",
                    textfont=dict(color=TEXT_2),
                    hovertemplate="%{y}: %{x} zero-coded records<extra></extra>",
                )
            )
            fig_zeros.update_layout(
                title=dict(text="Zero values per feature in raw CSV", subtitle=dict(text="amber = treated as missing · coral = valid zero (Pregnancies)", font=dict(size=11))),
                margin=dict(t=76),
                xaxis=dict(title="Zero-coded records", range=[0, float(zero_counts.max()) * 1.15]),
            )
            show_chart(fig_zeros, "Bar chart of zero-coded values per feature.", height=360)

    with tabs[1]:
        render_html(ui.section("Feature distribution by outcome", "", "chart"))
        hist_feat = st.selectbox("Select feature", FEATURES, index=1, format_func=lambda f: FEATURE_META[f]["label"], key="hist_feat")
        plot_df = df[[hist_feat, TARGET]].dropna().copy()
        plot_df["Outcome"] = plot_df[TARGET].map(OUTCOME_LABELS)
        h1, h2 = st.columns([1.6, 1], gap="medium")
        with h1:
            fig_hist = px.histogram(
                plot_df,
                x=hist_feat,
                color="Outcome",
                barmode="overlay",
                nbins=30,
                opacity=0.62,
                color_discrete_map=OUTCOME_COLORS,
                category_orders={"Outcome": list(OUTCOME_COLORS)},
                title=f"{hist_feat} distribution by outcome",
            )
            fig_hist.update_traces(marker_line_width=0)
            fig_hist.update_layout(
                legend=dict(orientation="h", y=-0.18, x=0, title=dict(text="")), yaxis_title="Patients", margin=dict(b=40)
            )
            show_chart(fig_hist, f"Histogram of {hist_feat} grouped by diabetes outcome.", height=380)
        with h2:
            fig_box = go.Figure()
            for label in OUTCOME_LABELS.values():
                # "Outcome" now holds the text label (it was mapped above), so filter on the label
                vals = plot_df.loc[plot_df["Outcome"] == label, hist_feat]
                fig_box.add_trace(
                    go.Violin(
                        y=vals, name=label, box_visible=True, meanline_visible=True, points=False,
                        line_color=OUTCOME_COLORS[label], fillcolor=OUTCOME_COLORS[label], opacity=0.55,
                    )
                )
            fig_box.update_layout(title="Spread by outcome", showlegend=False, yaxis_title=FEATURE_META[hist_feat]["unit"])
            show_chart(fig_box, f"Violin plot of {hist_feat} by outcome.", height=380)

    with tabs[2]:
        render_html(ui.section("Feature relationships", "Pick two measurements to see how they co-vary for each outcome.", "sparkles"))
        r1, r2 = st.columns(2)
        x_feat = r1.selectbox("X axis", FEATURES, index=FEATURES.index("Glucose"), format_func=lambda f: FEATURE_META[f]["label"], key="rel_x")
        y_feat = r2.selectbox("Y axis", FEATURES, index=FEATURES.index("BMI"), format_func=lambda f: FEATURE_META[f]["label"], key="rel_y")
        sc_df = df[[x_feat, y_feat, TARGET]].dropna().copy()
        sc_df["Outcome"] = sc_df[TARGET].map(OUTCOME_LABELS)
        fig_sc = px.scatter(
            sc_df, x=x_feat, y=y_feat, color="Outcome", color_discrete_map=OUTCOME_COLORS,
            category_orders={"Outcome": list(OUTCOME_COLORS)}, opacity=0.75,
            title=f"{FEATURE_META[y_feat]['label']} vs {FEATURE_META[x_feat]['label']} ({len(sc_df)} complete rows)",
        )
        fig_sc.update_traces(marker=dict(size=8, line=dict(color=SURFACE, width=1)))
        fig_sc.update_layout(legend=dict(orientation="h", y=1.08, x=1, xanchor="right"))
        show_chart(fig_sc, f"Scatter plot of {y_feat} against {x_feat} coloured by outcome.", height=460)

    with tabs[3]:
        render_html(ui.section("Correlation heatmap", "Pearson correlation; coral = positive, teal = negative.", "grid"))
        corr = df.corr(numeric_only=True).round(2)
        fig_corr = px.imshow(
            corr,
            text_auto=True,
            color_continuous_scale=DIVERGING_SCALE,
            zmin=-1,
            zmax=1,
            title="Pearson correlation matrix",
            aspect="auto",
        )
        fig_corr.update_traces(xgap=2, ygap=2, textfont=dict(color=TEXT_1, size=11))
        fig_corr.update_layout(coloraxis_colorbar=dict(thickness=10, outlinewidth=0, tickfont=dict(color=TEXT_2)), margin=dict(r=50))
        show_chart(fig_corr, "Correlation heatmap of dataset features and outcome.", height=520)

    with tabs[4]:
        render_html(ui.section("Missing-value audit", "How many measurements are unavailable, and where they cluster.", "alert"))
        if not treat_missing:
            render_html(ui.callout("Zeros are currently kept as values, so nothing is flagged as missing. Turn on the toggle above to audit missingness.", "warn"))
        miss = (df[FEATURES].isna().mean() * 100).sort_values(ascending=True)
        q1, q2 = st.columns([1, 1.4], gap="medium")
        with q1:
            fig_m = go.Figure(
                go.Bar(
                    x=miss.values, y=[FEATURE_META[f]["label"] for f in miss.index], orientation="h",
                    marker_color=DATA_MUTED, text=[f"{v:.1f}%" for v in miss.values], textposition="outside",
                    textfont=dict(color=TEXT_2), hovertemplate="%{y}: %{x:.1f}% missing<extra></extra>",
                )
            )
            fig_m.update_layout(
                title="Missing share per feature", xaxis=dict(title="% of records", range=[0, max(60, miss.max() * 1.25)]), margin=dict(r=40)
            )
            show_chart(fig_m, "Bar chart of missing-value percentage per feature.", height=400)
        with q2:
            ordered = df.sort_values(TARGET).reset_index(drop=True)
            mat = ordered[FEATURES].isna().astype(int).T
            fig_mat = go.Figure(
                go.Heatmap(
                    z=mat.values,
                    y=[FEATURE_META[f]["label"] for f in FEATURES],
                    colorscale=[[0, "#F5F3EE"], [1, DATA_MUTED]],
                    showscale=False,
                    hovertemplate="Row %{x} · %{y}: %{z}<extra>1 = missing</extra>",
                )
            )
            boundary = int((ordered[TARGET] == 0).sum())
            fig_mat.add_vline(x=boundary - 0.5, line_color=TEXT_1, line_width=1.2, line_dash="dot")
            fig_mat.update_layout(
                title="Missingness map (each column = one patient)",
                xaxis=dict(title="Patients sorted by outcome (left of dotted line: non-diabetic, right: diabetic)", showgrid=False),
                margin=dict(b=50),
                yaxis=dict(showgrid=False),
            )
            show_chart(fig_mat, "Heatmap showing which patients are missing which measurements.", height=400)

    with tabs[5]:
        render_html(ui.section("Dataset preview", f"First 50 of {n} rows.", "grid"))
        st.dataframe(
            df.head(50),
            hide_index=True,
            width="stretch",
            alt="Preview of the first 50 rows of the Pima Indians Diabetes dataset.",
        )


# ---------------------------------------------------------------------------
# Page 5: Batch prediction
# ---------------------------------------------------------------------------
def render_batch_page(selected_model: str) -> None:
    """Page 5: Batch CSV upload, validation, prediction, and CSV download."""
    render_html(
        ui.page_header(
            "Population screening",
            "Batch prediction",
            "Upload a CSV containing the 8 feature columns (case-insensitive). "
            "Zeros in Glucose, BloodPressure, SkinThickness, Insulin, and BMI or blank cells are treated as missing.",
            [ui.chip(f"Scoring with <b>{selected_model}</b>", MODEL_COLORS[selected_model])],
        )
    )

    uploaded_state = st.session_state.get("batch_upload") is not None
    render_html(
        ui.steps(
            [
                ("Download the template", "A CSV with the 8 required columns and three example patients."),
                ("Upload your CSV", "Drag and drop below. Each row is validated; bad rows are skipped, not fatal."),
                ("Review and export", "Inspect risk bands and download every row with its prediction."),
            ],
            done_upto=2 if uploaded_state else 0,
        )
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

    uploaded = st.file_uploader("Upload patient CSV", type=["csv"], key="batch_upload")
    if uploaded is None:
        render_html(
            ui.callout(
                "No file yet. Drop a CSV above to score a whole cohort with the active model. Results appear here.",
                "info",
                "upload",
            )
        )
        return

    skeleton_slot = st.empty()
    skeleton_slot.markdown(ui.skeleton(5), unsafe_allow_html=True)
    progress = st.progress(0, text="Reading CSV...")
    with st.status("Processing batch...", expanded=False) as status:
        st.write("Reading CSV")
        try:
            input_df = pd.read_csv(uploaded)
        except Exception as exc:
            status.update(label="Could not read the file", state="error")
            progress.empty()
            skeleton_slot.empty()
            st.error(f"Could not read CSV: {exc}", icon=":material/error:")
            return
        progress.progress(35, text=f"Validating {len(input_df)} rows...")
        st.write(f"Validating {len(input_df)} rows against the 8 required features")
        try:
            out_df = predict_batch(input_df, selected_model)
        except ValueError as exc:
            status.update(label="Validation failed", state="error")
            progress.empty()
            skeleton_slot.empty()
            st.error(str(exc), icon=":material/error:")
            return
        progress.progress(90, text=f"Scoring with {selected_model}...")
        st.write(f"Scored valid rows with {selected_model}")
        status.update(label=f"Batch complete: {len(out_df)} rows processed with {selected_model}", state="complete")
    progress.progress(100, text="Done")
    skeleton_slot.empty()

    with st.expander(f"Preview uploaded data (first {min(20, len(input_df))} of {len(input_df)} rows)", icon=":material/visibility:"):
        st.dataframe(input_df.head(20), hide_index=True, width="stretch", alt="Preview of the uploaded CSV.")

    invalid_df = out_df[out_df["validation_error"] != ""]
    valid_df = out_df[out_df["validation_error"] == ""]

    render_html(
        ui.grid(
            [
                ui.stat_tile("Total rows", ui.count_int(len(out_df)), "in uploaded file", "database", TEAL, 0),
                ui.stat_tile("Valid rows predicted", ui.count_int(len(valid_df)), "scored by the model", "check", EMERALD, 1),
                ui.stat_tile("Invalid rows", ui.count_int(len(invalid_df)), "skipped (see validation_error)", "alert", AMBER, 2),
            ],
            200,
        )
    )

    if not valid_df.empty:
        band_counts = (
            valid_df["risk_band"]
            .value_counts()
            .reindex(BAND_ORDER, fill_value=0)
        )
        render_html(ui.section("Risk band summary", "", "target"))
        render_html(ui.band_tiles({b: int(c) for b, c in band_counts.items()}))

        thr = float(json.loads((ARTIFACTS_DIR / "threshold.json").read_text(encoding="utf-8"))[selected_model])
        fig_dist = go.Figure()
        for b in BAND_ORDER:
            vals = valid_df.loc[valid_df["risk_band"] == b, "probability"]
            if len(vals):
                fig_dist.add_trace(
                    go.Histogram(
                        x=vals, name=b, marker_color=BAND_STYLE[b]["color"], xbins=dict(start=0, end=1, size=0.05),
                        hovertemplate=f"{b}: %{{y}} patients<extra></extra>",
                    )
                )
        fig_dist.add_vline(x=thr, line_dash="dash", line_width=1, line_color=TEXT_1, annotation_text=f"threshold {thr:.2f}", annotation_font=dict(color=TEXT_2))
        fig_dist.update_layout(
            barmode="stack", title="Distribution of predicted probabilities",
            xaxis=dict(title="Predicted probability", range=[0, 1], tickformat=".0%"),
            yaxis=dict(title="Patients", tickformat="d", rangemode="tozero", dtick=max(1, int(np.ceil(len(valid_df) / 8)))),
            legend=dict(orientation="h", y=1.1, x=0, xanchor="left", traceorder="normal"),
            margin=dict(t=80),
        )
        show_chart(fig_dist, "Histogram of predicted probabilities coloured by risk band.", height=340)

    if not invalid_df.empty:
        render_html(
            ui.callout(
                f"{len(invalid_df)} row(s) failed validation and were skipped (see <b>validation_error</b> column).",
                "warn",
                "alert",
            )
        )

    render_html(ui.section("Prediction results", "", "grid"))
    st.dataframe(
        out_df,
        hide_index=True,
        width="stretch",
        column_config={
            "probability": st.column_config.ProgressColumn("probability", min_value=0.0, max_value=1.0, format="%.3f"),
            "label": st.column_config.NumberColumn("label", help="1 = predicted diabetic at the model's tuned threshold"),
            "risk_band": st.column_config.TextColumn("risk_band"),
            "validation_error": st.column_config.TextColumn("validation_error", width="medium"),
        },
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


# ---------------------------------------------------------------------------
# Page 6: About
# ---------------------------------------------------------------------------
def render_about_page() -> None:
    """Page 6: Pipeline methodology, threshold selection, and limitations."""
    summary = get_json_artifact("train_summary.json")
    best_params = get_json_artifact("best_params.json")

    render_html(
        ui.page_header(
            "Platform overview",
            "About this prototype",
            "An educational machine-learning system that estimates diabetes risk from eight routine clinical measurements, "
            "compares five classifiers, and explains every prediction.",
        )
    )
    render_html(
        ui.grid(
            [
                f'<div class="mx-card mx-tint" style="--i:0;--accent:{TEAL}"><h4><span class="mx-h4-ico">{ui.icon("target", 16)}</span>What it does</h4><p>Predicts the probability that a patient has diabetes, '
                "assigns a risk band, and applies a tuned decision threshold per model.</p></div>",
                f'<div class="mx-card mx-tint" style="--i:1;--accent:{LAVENDER}"><h4><span class="mx-h4-ico">{ui.icon("sparkles", 16)}</span>How it explains</h4><p>Exact log-odds contributions for Logistic Regression, '
                "local sensitivity for the other models, plus global importance and what-if curves.</p></div>",
                f'<div class="mx-card mx-tint" style="--i:2;--accent:{AMBER}"><h4><span class="mx-h4-ico">{ui.icon("users", 16)}</span>Who it is for</h4><p>Students and practitioners learning applied ML on tabular '
                "health data. It is not a clinical tool.</p></div>",
            ],
            240,
        )
    )

    render_html(ui.section("Pipeline & data handling", "Each model is a single scikit-learn Pipeline, so preprocessing is learned only from training folds.", "layers"))
    render_html(
        ui.pipeline(
            [
                ("Raw CSV", "768 rows &times; 8 features + Outcome"),
                ("Zero-as-missing", "0 &rarr; NaN in Glucose, BP, Skin, Insulin, BMI"),
                ("Median imputation", "SimpleImputer fit inside each fold"),
                ("Scaling", "StandardScaler for LR, KNN, Naive Bayes"),
                ("Tuned classifier", "GridSearchCV, 5-fold stratified, ROC-AUC"),
                ("OOF threshold", "Highest threshold with recall &ge; 0.75"),
                ("Prediction", "Probability, class, risk band, explanation"),
            ]
        )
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

    render_html(ui.section("Dataset", "", "database"))
    miss = summary["missing_counts"]
    render_html(
        ui.grid(
            [
                ui.stat_tile("Records", ui.count_int(summary["n_rows"]), "Pima Indians Diabetes", "database", TEAL, 0),
                ui.stat_tile("Train / test", f"{summary['n_train']} / {summary['n_test']}", "stratified 80/20 split", "layers", LAVENDER, 1),
                ui.stat_tile(
                    "Class balance", f"{summary['class_balance']['0']} / {summary['class_balance']['1']}",
                    "non-diabetic / diabetic", "users", CORAL, 2,
                ),
                ui.stat_tile(
                    "Most missing", f"{miss['Insulin']}", f"Insulin values missing ({miss['SkinThickness']} for skin thickness)",
                    "alert", AMBER, 3,
                ),
            ],
            200,
        )
    )

    render_html(ui.section("Model architecture", "Best hyperparameters found by cross-validated grid search.", "cpu"))
    cards = []
    for i, (name, info) in enumerate(best_params.items()):
        scaled = name in {"Logistic Regression", "KNN", "Naive Bayes"}
        chain = "Imputer &rarr; Scaler &rarr; Classifier" if scaled else "Imputer &rarr; Classifier"
        params = "".join(f'<span class="mx-tag">{k} = {v}</span>' for k, v in info["params"].items())
        cards.append(
            f'<div class="mx-card mx-model" style="--mc:{MODEL_COLORS[name]};--i:{i}">'
            f'<div class="mx-model-name"><i></i>{name}</div>'
            f'<p style="margin:8px 0">{MODEL_DESCRIPTIONS[name]}</p>'
            f'<div class="mx-muted">{chain}</div>'
            f'<div class="mx-model-tags">{params}</div>'
            f'<div class="mx-muted" style="margin-top:10px">CV ROC-AUC <b style="color:var(--ink)">{info["cv_roc_auc"]:.3f}</b>'
            f' &middot; {info["grid_size"]} candidates</div></div>'
        )
    render_html(ui.grid(cards, 165))

    render_html(ui.section("Best hyperparameters", "", "grid"))
    bp_rows = [
        {"Model": name, "Best CV ROC-AUC": round(info["cv_roc_auc"], 3), "Hyperparameters": json.dumps(info["params"])}
        for name, info in best_params.items()
    ]
    st.dataframe(pd.DataFrame(bp_rows), hide_index=True, width="stretch", alt="Best hyperparameters per model.")

    render_html(ui.section("Technology stack", "", "cpu"))
    v = summary["versions"]
    stack = [
        ("Python", v["python"]), ("scikit-learn", v["scikit_learn"]), ("pandas", v["pandas"]), ("NumPy", v["numpy"]),
        ("joblib", v["joblib"]), ("Streamlit", st.__version__), ("Plotly", plotly.__version__),
    ]
    stack_tones = [TEAL, LAVENDER, AMBER, EMERALD, CORAL, TEAL, LAVENDER]
    render_html('<div class="mx-chips">' + "".join(ui.chip(f"<b>{n_}</b> {ver}", c) for (n_, ver), c in zip(stack, stack_tones)) + "</div>")
    render_html('<p class="mx-muted" style="margin-top:8px">Python, scikit-learn, pandas, NumPy and joblib versions are those used for training.</p>')

    render_html(ui.section("Limitations & responsible AI", "", "shield"))
    render_html(
        ui.grid(
            [
                f'<div class="mx-card mx-tint" style="--i:0;--accent:{LAVENDER}"><h4><span class="mx-h4-ico">{ui.icon("users", 16)}</span>Small dataset</h4><p>768 records (154 in the held-out test set), '
                "so metric differences between top models are within sampling noise.</p></div>",
                f'<div class="mx-card mx-tint" style="--i:1;--accent:{TEAL}"><h4><span class="mx-h4-ico">{ui.icon("target", 16)}</span>Population scope</h4><p>Collected from female patients of Pima '
                "Indian heritage aged 21+; predictions may not generalise to other demographics.</p></div>",
                f'<div class="mx-card mx-tint" style="--i:2;--accent:{CORAL}"><h4><span class="mx-h4-ico">{ui.icon("octagon", 16)}</span>Educational use only</h4><p>This system is not clinically '
                "validated and must not be used for diagnosis or treatment.</p></div>",
                f'<div class="mx-card mx-tint" style="--i:3;--accent:{EMERALD}"><h4><span class="mx-h4-ico">{ui.icon("info", 16)}</span>Not causal</h4><p>Feature contributions and importance describe '
                "model behaviour on this dataset, not medical cause and effect.</p></div>",
                f'<div class="mx-card mx-tint" style="--i:4;--accent:{AMBER}"><h4><span class="mx-h4-ico">{ui.icon("alert", 16)}</span>Threshold trade-off</h4><p>Tuning for recall &ge; 0.75 catches more '
                "diabetic patients but also raises false positives.</p></div>",
            ],
            170,
        )
    )
    st.caption(
        f"Last trained (UTC): {summary['trained_at_utc']} | "
        f"scikit-learn {summary['versions']['scikit_learn']} | "
        f"Python {summary['versions']['python']}"
    )


# ---------------------------------------------------------------------------
# Shell
# ---------------------------------------------------------------------------
def _render_sidebar() -> tuple[str, str]:
    metrics = get_json_artifact("metrics.json")
    summary = get_json_artifact("train_summary.json")
    with st.sidebar:
        render_html(ui.sidebar_brand())
        render_html(ui.side_label("Navigation", TEAL))
        page = st.radio(
            "Go to",
            options=[name for name, _, _ in PAGES],
            format_func=lambda p: f"{PAGE_ICON[p]} {p}",
            label_visibility="collapsed",
            key="nav_page",
            width="stretch",
        )
        render_html(ui.side_label("Active model", MODEL_COLORS[st.session_state.get("active_model", MODEL_NAMES[0])]))
        selected_model = st.selectbox(
            "Active model",
            options=MODEL_NAMES,
            index=0,
            help="Logistic Regression is the default because it is dependable and directly explainable.",
            label_visibility="collapsed",
            key="active_model",
        )
        m = metrics[selected_model]
        render_html(
            ui.side_model_card(
                selected_model,
                MODEL_COLORS[selected_model],
                MODEL_DESCRIPTIONS[selected_model],
                m["default_0.5"]["roc_auc"],
                m["cv_roc_auc"],
                m["tuned"]["threshold"],
            )
        )
        render_html(ui.side_label("System", EMERALD))
        trained = summary["trained_at_utc"][:16].replace("T", " ")
        render_html(ui.side_status(len(MODEL_NAMES), trained, summary["versions"]["scikit_learn"]))
        st.toggle(
            "Reduce motion",
            key="reduce_motion",
            help="Turns off animations and transitions (the app also follows your system's reduced-motion setting).",
        )
    return page, selected_model


def main() -> None:
    """Main Streamlit app entrypoint."""
    reduce_motion = bool(st.session_state.get("reduce_motion", False))
    inject_css(reduce_motion)
    render_html(ui.disclaimer(DISCLAIMER_TEXT))

    if not artifacts_exist():
        _render_missing_artifacts_gate()
        return

    load_error = _artifact_load_error()
    if load_error is not None:
        _render_missing_artifacts_gate(load_error)
        return

    page, selected_model = _render_sidebar()

    with st.container(key=f"page_{PAGE_SLUG[page]}"):
        if page == "Predict":
            render_predict_page(selected_model, reduce_motion)
        elif page == "Compare Models":
            render_compare_page(selected_model)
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
