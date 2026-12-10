"""Reusable HTML building blocks for the clinical UI.

Every function returns an HTML string that the app renders with ``render_html``.
All dynamic text is escaped. Visual state is always paired with a text label
so nothing relies on colour alone.
"""

from __future__ import annotations

import math
from html import escape
from typing import Any, Iterable

import numpy as np
import pandas as pd

from src.config import FEATURE_META, FEATURES
from ui.theme import AMBER, BAND_ORDER, BAND_STYLE, CORAL, DIABETIC, EMERALD, LAVENDER, MODEL_COLORS, NON_DIABETIC, TEAL

# ---------------------------------------------------------------------------
# Icons (24x24 line icons, stroke = currentColor)
# ---------------------------------------------------------------------------
_ICONS: dict[str, str] = {
    "pregnancy": '<circle cx="12" cy="4.6" r="2.3"/><path d="M10.2 21v-5.2l-1.6-1.7a2.8 2.8 0 0 1 .1-3.9L10.4 8.6h2.2a4.4 4.4 0 0 1 4.4 4.4v.2a4.4 4.4 0 0 1-4.4 4.4h-.5V21"/>',
    "droplet": '<path d="M12 2.8S6 9.3 6 14a6 6 0 0 0 12 0c0-4.7-6-11.2-6-11.2z"/><path d="M9.4 14.6a2.7 2.7 0 0 0 2.6 2.7"/>',
    "heartpulse": '<path d="M19.6 12.7 12 20.2l-7.6-7.5A4.9 4.9 0 0 1 12 6.4a4.9 4.9 0 0 1 7.6 6.3z"/><path d="M3.2 12.2h4.1l1.6-2.9 2.6 5.4 1.7-2.5h7.6"/>',
    "ruler": '<rect x="2.5" y="8" width="19" height="8" rx="1.6"/><path d="M6.5 8v3M10 8v4.2M13.5 8v3M17 8v4.2"/>',
    "syringe": '<path d="m18.5 2.5 3 3M20 4l-4.2 4.2M13.6 6l4.4 4.4M16.4 8.8 8 17.2l-3.6.4.4-3.6 8.4-8.4M10 11.8l1.6 1.6M7.8 14l1.6 1.6M4.8 17.6 2.5 21.5"/>',
    "scale": '<rect x="3" y="3" width="18" height="18" rx="4"/><path d="M7.6 9.6a6 6 0 0 1 8.8 0"/><path d="m12 12.4 1.9-2.6"/>',
    "dna": '<path d="M7 3c0 5.6 10 6.4 10 12 0 3-1.6 4.7-3.3 6"/><path d="M17 3c0 5.6-10 6.4-10 12 0 3 1.6 4.7 3.3 6"/><path d="M8.6 6.2h6.8M9.4 17.8h5.2M10 9.6h4M10 14.4h4"/>',
    "calendar": '<rect x="3" y="4.6" width="18" height="16.4" rx="2.4"/><path d="M3 9.6h18M8 2.6v4M16 2.6v4M7.6 13.6h2M14.4 13.6h2M7.6 17.2h2"/>',
    "info": '<circle cx="12" cy="12" r="9.2"/><path d="M12 11v5.4M12 7.6h.01"/>',
    "alert": '<path d="M10.3 3.9 2 18.3A2 2 0 0 0 3.7 21h16.6a2 2 0 0 0 1.7-2.7L13.7 3.9a2 2 0 0 0-3.4 0z"/><path d="M12 9.4v4.2M12 17h.01"/>',
    "check": '<circle cx="12" cy="12" r="9.2"/><path d="m8 12.3 2.7 2.7L16.2 9.4"/>',
    "octagon": '<path d="M7.9 2.5h8.2l5.4 5.4v8.2l-5.4 5.4H7.9l-5.4-5.4V7.9z"/><path d="M12 7.6v5.4M12 16.4h.01"/>',
    "chart": '<path d="M3.5 3.5v17h17"/><rect x="7" y="11" width="3" height="6.5" rx="1"/><rect x="12" y="7" width="3" height="10.5" rx="1"/><rect x="17" y="13" width="3" height="4.5" rx="1"/>',
    "activity": '<path d="M3 12h4l3-8 4 16 3-8h4"/>',
    "layers": '<path d="m12 2.8 9.2 4.8L12 12.4 2.8 7.6z"/><path d="m2.8 12 9.2 4.8 9.2-4.8M2.8 16.4l9.2 4.8 9.2-4.8"/>',
    "database": '<ellipse cx="12" cy="5.4" rx="8" ry="2.8"/><path d="M4 5.4v13.2c0 1.6 3.6 2.8 8 2.8s8-1.2 8-2.8V5.4M4 12c0 1.6 3.6 2.8 8 2.8s8-1.2 8-2.8"/>',
    "cpu": '<rect x="5" y="5" width="14" height="14" rx="2.4"/><rect x="9" y="9" width="6" height="6" rx="1"/><path d="M9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3"/>',
    "upload": '<path d="M12 15.5V3.5M7 8.4l5-4.9 5 4.9"/><path d="M4 15v3.2A2.8 2.8 0 0 0 6.8 21h10.4a2.8 2.8 0 0 0 2.8-2.8V15"/>',
    "shield": '<path d="M12 2.8 4.4 5.7v5.9c0 4.7 3.2 8.4 7.6 9.6 4.4-1.2 7.6-4.9 7.6-9.6V5.7z"/><path d="m8.8 12 2.3 2.3 4.2-4.6"/>',
    "target": '<circle cx="12" cy="12" r="9.2"/><circle cx="12" cy="12" r="5.4"/><circle cx="12" cy="12" r="1.6"/>',
    "users": '<circle cx="9" cy="8" r="3.4"/><path d="M2.6 20.4c.6-3.4 3.2-5.6 6.4-5.6s5.8 2.2 6.4 5.6"/><path d="M16 4.9a3.4 3.4 0 0 1 0 6.3M18 14.9c1.9.7 3.1 2.6 3.4 5.5"/>',
    "sparkles": '<path d="M12 3.2 13.8 9l5.8 1.8-5.8 1.8L12 18.4l-1.8-5.8L4.4 10.8 10.2 9z"/><path d="M19 3v3.4M17.3 4.7h3.4"/>',
    "flask": '<path d="M9.4 2.8h5.2M10.2 2.8v6.1L4.6 18.4a1.9 1.9 0 0 0 1.6 2.8h11.6a1.9 1.9 0 0 0 1.6-2.8L13.8 8.9V2.8"/><path d="M7.4 14.4h9.2"/>',
    "grid": '<rect x="3.5" y="3.5" width="7" height="7" rx="1.6"/><rect x="13.5" y="3.5" width="7" height="7" rx="1.6"/><rect x="3.5" y="13.5" width="7" height="7" rx="1.6"/><rect x="13.5" y="13.5" width="7" height="7" rx="1.6"/>',
    "pancreas": '<path d="M3.5 13.2c1.6-2.8 4.6-3.6 7.4-3.4 2.4.2 4.2-.9 6-2.2 1.6-1.1 3.6-.4 3.6 1.6 0 2-1.8 3.2-3.8 3.9-2.6.9-4.4 2.9-7.4 3.3-2.6.4-4.6-.6-5.8-3.2z"/><circle cx="8.6" cy="12.8" r=".8"/><circle cx="12.4" cy="12.4" r=".8"/><circle cx="16" cy="10.4" r=".8"/>',
}

FEATURE_ICONS: dict[str, str] = {
    "Pregnancies": "pregnancy",
    "Glucose": "droplet",
    "BloodPressure": "heartpulse",
    "SkinThickness": "ruler",
    "Insulin": "syringe",
    "BMI": "scale",
    "DiabetesPedigreeFunction": "dna",
    "Age": "calendar",
}


def icon(name: str, size: int = 18, stroke: float = 1.8) -> str:
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        f'stroke-width="{stroke}" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        f"{_ICONS[name]}</svg>"
    )


# ---------------------------------------------------------------------------
# Reference ranges
# ---------------------------------------------------------------------------
# Clinical ranges are general adult guideline values shown only for context.
# Where no standard clinical range exists for this measurement, the cohort's
# own quartiles (from the training data) are shown instead and labelled so.
_CLINICAL: dict[str, dict[str, Any]] = {
    "Glucose": {
        "bands": [(0, 140, "Normal", "ok"), (140, 200, "Impaired tolerance", "warn"), (200, 1e9, "Diabetes range", "crit")],
        "source": "ADA criteria for 2-hour OGTT plasma glucose: <140 normal, 140-199 impaired glucose tolerance, >=200 diabetes range.",
    },
    "BloodPressure": {
        "bands": [(0, 60, "Low", "warn"), (60, 80, "Normal", "ok"), (80, 90, "Stage 1 high", "warn"), (90, 1e9, "Stage 2 high", "crit")],
        "source": "ACC/AHA 2017 diastolic categories: <80 normal, 80-89 stage 1, >=90 stage 2 hypertension; <60 is low.",
    },
    "BMI": {
        "bands": [(0, 18.5, "Underweight", "warn"), (18.5, 25, "Healthy", "ok"), (25, 30, "Overweight", "warn"), (30, 1e9, "Obesity", "crit")],
        "source": "WHO adult BMI classes: <18.5 underweight, 18.5-24.9 healthy, 25-29.9 overweight, >=30 obesity.",
    },
    "Insulin": {
        "bands": [(0, 16, "Below typical", "warn"), (16, 166, "Typical range", "ok"), (166, 1e9, "Above typical", "warn")],
        "source": "Typical 2-hour serum insulin after a glucose load is roughly 16-166 uU/mL; laboratory ranges vary.",
    },
}


def build_reference(clean_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Return per-feature reference bands (clinical where standard, else cohort quartiles)."""
    ref: dict[str, dict[str, Any]] = {}
    for feat in FEATURES:
        if feat in _CLINICAL:
            ref[feat] = {"kind": "clinical", **_CLINICAL[feat]}
            continue
        s = clean_df[feat].dropna()
        q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
        ref[feat] = {
            "kind": "cohort",
            "bands": [
                (-1e9, q1, "Below cohort middle", "info"),
                (q1, q3, "Cohort middle 50%", "info mid"),
                (q3, 1e9, "Above cohort middle", "info"),
            ],
            "source": (
                f"No single clinical cut-off applies. The track shows this cohort's middle 50% "
                f"({_fmt(feat, q1)}-{_fmt(feat, q3)} {FEATURE_META[feat]['unit']}) from the 768 training records."
            ),
        }
    return ref


def classify(feat: str, value: float, ref: dict[str, dict[str, Any]]) -> tuple[str, str]:
    for lo, hi, label, cls in ref[feat]["bands"]:
        if lo <= value < hi:
            return label, cls.split()[0]
    lo, hi, label, cls = ref[feat]["bands"][-1]
    return label, cls.split()[0]


def _decimals(feat: str) -> int:
    meta = FEATURE_META[feat]
    if meta["is_int"]:
        return 0
    step = float(meta["step"])
    return 0 if step >= 1 else max(0, -int(math.floor(math.log10(step))))


def _fmt(feat: str, value: float) -> str:
    d = _decimals(feat)
    return f"{value:.{d}f}"


# ---------------------------------------------------------------------------
# Layout pieces
# ---------------------------------------------------------------------------
def disclaimer(text: str) -> str:
    return f'<div class="mx-disclaimer" role="note">{icon("alert", 17)}<span>{escape(text)}</span></div>'


def chip(text: str, dot: str | None = None) -> str:
    d = f'<i style="background:{dot}"></i>' if dot else ""
    return f'<span class="mx-chip">{d}{text}</span>'


def page_header(eyebrow: str, title: str, sub: str, chips: Iterable[str] = ()) -> str:
    chips_html = "".join(chips)
    right = f'<div class="mx-chips">{chips_html}</div>' if chips_html else ""
    return (
        f'<div class="mx-page-head"><div><div class="mx-eyebrow">{escape(eyebrow)}</div>'
        f'<h1 class="mx-title">{escape(title)}</h1><p class="mx-sub">{sub}</p></div>{right}</div>'
    )


# Section icons take a colour from their meaning, so a page is never one accent.
_SECTION_TONE: dict[str, str] = {
    "activity": TEAL,
    "sparkles": LAVENDER,
    "chart": TEAL,
    "grid": LAVENDER,
    "alert": AMBER,
    "layers": EMERALD,
    "database": TEAL,
    "target": CORAL,
    "shield": EMERALD,
    "cpu": LAVENDER,
    "flask": AMBER,
    "users": CORAL,
}


def section(title: str, sub: str = "", ico: str = "activity", tone: str | None = None) -> str:
    p = f"<p>{sub}</p>" if sub else ""
    color = tone or _SECTION_TONE.get(ico, TEAL)
    return (
        f'<div class="mx-section" style="--sc:{color}"><h3><span class="mx-ico">{icon(ico, 19)}</span>'
        f"{escape(title)}</h3>{p}</div>"
    )


def callout(text: str, kind: str = "info", ico: str = "info") -> str:
    return f'<div class="mx-callout {kind}">{icon(ico, 17)}<div>{text}</div></div>'


def count_pct(value: float) -> str:
    """Animated percentage (value in 0-1) with an accessible text twin."""
    tenths = int(round(value * 1000))
    return (
        f'<span class="mx-count pct" style="--t:{tenths}" aria-hidden="true"></span>'
        f'<span class="sr-only">{value * 100:.1f}%</span>'
    )


def count_int(value: int) -> str:
    return f'<span class="mx-count-int" style="--t:{int(value)}" aria-hidden="true"></span><span class="sr-only">{int(value)}</span>'


def stat_tile(label: str, value_html: str, sub: str = "", ico: str = "activity", accent: str = TEAL, i: int = 0) -> str:
    return (
        f'<div class="mx-card mx-stat" style="--i:{i};--accent:{accent}">'
        f'<div class="mx-stat-top"><span>{escape(label)}</span><span class="mx-stat-ico">{icon(ico, 18)}</span></div>'
        f'<div class="mx-stat-val">{value_html}</div><div class="mx-stat-sub">{sub}</div></div>'
    )


def grid(items: Iterable[str], min_width: int = 200) -> str:
    return f'<div class="mx-grid" style="--min:{min_width}px">{"".join(items)}</div>'


def skeleton(lines: int = 4) -> str:
    widths = [92, 76, 84, 60, 70, 88]
    rows = "".join(f'<div style="width:{widths[i % len(widths)]}%"></div>' for i in range(lines))
    return f'<div class="mx-card"><div class="mx-skel" aria-label="Loading">{rows}</div></div>'


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
_LOGO = (
    '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" aria-hidden="true">'
    '<path d="M12 2.6S5.6 9.4 5.6 14.2a6.4 6.4 0 0 0 12.8 0C18.4 9.4 12 2.6 12 2.6z" stroke="currentColor" stroke-width="1.6"/>'
    '<path d="M7.6 14.4h2.2l1.2-2.4 1.9 4.2 1.2-1.8h2.3" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>'
    "</svg>"
)


def sidebar_brand() -> str:
    return (
        f'<div class="mx-brand"><div class="mx-brand-logo">{_LOGO}</div><div>'
        '<div class="mx-brand-name">Diabetes Prediction System</div>'
        '<div class="mx-brand-sub">Metabolic risk analytics</div></div></div>'
    )


def side_label(text: str, color: str = TEAL) -> str:
    return f'<div class="mx-side-label" style="--sl:{color}">{escape(text)}</div>'


def side_model_card(name: str, color: str, desc: str, test_auc: float, cv_auc: float, threshold: float) -> str:
    return (
        f'<div class="mx-side-card mx-side-model" style="--mc:{color}">'
        f'<div class="mx-side-model-head"><i></i><b>{escape(name)}</b><span>Active</span></div>'
        f'<div class="mx-side-model-body">{escape(desc)}'
        f'<div class="mx-side-auc"><div class="mx-side-auc-top"><span>Test ROC-AUC</span><b>{test_auc:.3f}</b></div>'
        f'<div class="mx-side-auc-track"><div class="mx-side-auc-fill" style="width:{test_auc * 100:.1f}%"></div></div></div>'
        '<div class="mx-side-stats">'
        f'<div class="mx-side-stat"><span>CV AUC</span><strong>{cv_auc:.3f}</strong></div>'
        f'<div class="mx-side-stat"><span>Threshold</span><strong>{threshold:.2f}</strong></div>'
        "</div></div></div>"
    )


def side_status(n_models: int, trained_at: str, sklearn_version: str) -> str:
    bars = "".join(
        f'<i style="background:{c};--i:{i}" title="{escape(n)}"></i>' for i, (n, c) in enumerate(MODEL_COLORS.items())
    )
    return (
        '<div class="mx-side-card"><div class="mx-status"><span class="mx-status-dot"></span>'
        f"<span><b>Models ready</b> &middot; {n_models} of {n_models} loaded</span></div>"
        f'<div class="mx-status-models" aria-hidden="true">{bars}</div>'
        f'<div class="mx-status-meta">Trained {escape(trained_at)} UTC<br>scikit-learn {escape(sklearn_version)} &middot; leak-free pipelines</div></div>'
    )


# ---------------------------------------------------------------------------
# Predict page
# ---------------------------------------------------------------------------
def feature_header(feat: str, value: float | None, median: float, ref: dict[str, dict[str, Any]]) -> str:
    meta = FEATURE_META[feat]
    lo_s, hi_s = float(meta["min"]), float(meta["max"])
    span = hi_s - lo_s
    unknown = value is None
    shown = median if unknown else float(value)

    # range track segments clipped to the slider range
    segs = []
    status_label, status_cls = classify(feat, shown, ref)
    for lo, hi, label, cls in ref[feat]["bands"]:
        a, b = max(lo, lo_s), min(hi, hi_s)
        if b <= a:
            continue
        width = (b - a) / span * 100
        active = (not unknown) and a <= shown < b or (not unknown and shown >= hi_s and b == hi_s)
        segs.append(
            f'<div class="mx-range-seg {cls}{" active" if active else ""}" style="width:{width:.2f}%" title="{escape(label)}"></div>'
        )
    pos = min(max((shown - lo_s) / span * 100, 0), 100)
    marker_cls = "mx-range-marker off" if unknown else "mx-range-marker"

    if unknown:
        val_html = f'<strong class="mx-dim">&mdash;</strong><small>median {_fmt(feat, median)} used</small>'
        pill = f'<span class="mx-pill off">{icon("info", 12, 2.2)}Not measured</span>'
    else:
        val_html = f"<strong>{_fmt(feat, shown)}</strong><small>{escape(meta['unit'])}</small>"
        pill_icon = {"ok": "check", "warn": "alert", "crit": "octagon", "info": "info"}[status_cls]
        pill = f'<span class="mx-pill {status_cls}">{icon(pill_icon, 12, 2.2)}{escape(status_label)}</span>'

    tip = f"{escape(meta['help'])}<span class='mx-tip-src'>{escape(ref[feat]['source'])}</span>"
    scale = f"{_fmt(feat, lo_s)} &ndash; {_fmt(feat, hi_s)} {escape(meta['unit'])}"
    kind = "clinical reference" if ref[feat]["kind"] == "clinical" else "cohort quartiles"
    return (
        f'<div class="mx-feat-head"><div class="mx-feat-ico">{icon(FEATURE_ICONS[feat], 18, 1.6)}</div>'
        f'<div><div class="mx-feat-name">{escape(meta["label"])}'
        f'<span class="mx-info" tabindex="0" role="button" aria-label="About {escape(meta["label"])}">i<span class="mx-tip" role="tooltip">{tip}</span></span></div>'
        f'<div class="mx-feat-unit">{kind}</div></div>'
        f'<div class="mx-feat-val">{val_html}</div></div>'
        f'<div class="mx-range"><div class="mx-range-track">{"".join(segs)}'
        f'<div class="{marker_cls}" style="left:{pos:.2f}%"></div></div>'
        f'<div class="mx-range-foot">{pill}<span class="mx-range-scale">{scale}</span></div></div>'
    )


def result_panel(result: dict[str, Any], model_color: str) -> str:
    prob = float(result["probability"])
    thr = float(result["threshold"])
    band = result["risk_band"]
    bs = BAND_STYLE[band]
    r = 74
    circ = 2 * math.pi * r
    off = circ * (1 - prob)
    # threshold tick, measured clockwise from 12 o'clock (the svg is rotated -90deg)
    ang = thr * 2 * math.pi
    x1, y1 = 100 + 64 * math.cos(ang), 100 + 64 * math.sin(ang)
    x2, y2 = 100 + 84 * math.cos(ang), 100 + 84 * math.sin(ang)

    positive = int(result["label"]) == 1
    cls_title = "Positive screen" if positive else "Negative screen"
    cls_sub = "Model predicts diabetic (class 1)" if positive else "Model predicts not diabetic (class 0)"
    cmp_word = "at or above" if positive else "below"
    note = (
        f"The predicted probability of <b>{prob * 100:.1f}%</b> is {cmp_word} this model's tuned decision threshold "
        f"of <b>{thr * 100:.0f}%</b>, so it predicts <b>class {result['label']}</b>. "
        "The risk category is read from the probability alone."
    )

    segs = "".join(
        f'<div class="{"on" if b == band else ""}" style="background:{BAND_STYLE[b]["color"]};--i:{i}"></div>'
        for i, b in enumerate(BAND_ORDER)
    )
    labels = "".join(
        f'<span class="{"on" if b == band else ""}">{escape(b)}<small>{rng}</small></span>'
        for b, rng in zip(BAND_ORDER, ["0-25%", "25-50%", "50-75%", "75-100%"])
    )

    return (
        f'<div class="mx-card mx-result" style="--band-color:{bs["color"]};--band-tint:{bs["tint"]};--band-border:{bs["border"]}" '
        f'role="status" aria-live="polite">'
        f'<div class="mx-result-head"><span class="mx-eyebrow">Assessment result</span>'
        f'<span class="mx-result-model"><i style="background:{model_color}"></i>{escape(result["model"])}</span></div>'
        f'<div class="mx-result-body"><div class="mx-result-top">'
        f'<div class="mx-gauge" style="--circ:{circ:.2f};--off:{off:.2f}">'
        f'<svg viewBox="0 0 200 200" aria-hidden="true"><circle class="face" cx="100" cy="100" r="{r - 9}"/>'
        f'<circle class="track" cx="100" cy="100" r="{r}"/>'
        f'<circle class="bar" cx="100" cy="100" r="{r}" stroke="{bs["color"]}"/>'
        f'<line class="thr" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}"/></svg>'
        f'<div class="mx-gauge-center"><div class="mx-gauge-num">{count_pct(prob)}</div>'
        f'<div class="mx-gauge-cap">probability</div></div></div>'
        f'<div class="mx-result-info">'
        f'<div class="mx-band">{icon(bs["icon"], 16, 2)}{escape(band)} risk</div>'
        f'<div class="mx-result-class">{cls_title}<small>{cls_sub}</small></div>'
        f'<dl class="mx-kv"><dt>Threshold</dt><dd>{thr:.2f}<span class="mx-thr-key" title="Shown as the forest-green tick on the ring"></span></dd>'
        f'<dt>Predicted class</dt><dd>{int(result["label"])}</dd></dl>'
        f"</div></div>"
        f'<div class="mx-riskbar" aria-hidden="true"><div class="mx-riskbar-track">{segs}</div>'
        f'<div class="mx-riskbar-thr" style="left:{thr * 100:.1f}%"><em>threshold</em></div>'
        f'<div class="mx-riskbar-pin" style="left:{prob * 100:.1f}%"></div>'
        f'<div class="mx-riskbar-labels">{labels}</div></div>'
        f'<p class="mx-class-note">{note}</p></div></div>'
    )


def contribution_bars(exp: dict[str, Any], medians: dict[str, float]) -> str:
    contribs = exp["contributions"]
    approx = exp["is_approximate"]
    max_abs = max((abs(c["contribution"]) for c in contribs), default=0.0) or 1.0
    rows = []
    for i, c in enumerate(contribs):
        feat = c["feature"]
        meta = FEATURE_META[feat]
        val = float(c["contribution"])
        width = abs(val) / max_abs * 50
        up = val > 0
        direction = "up" if up else "down"
        value_txt = f"{_fmt(feat, c['value'])} {meta['unit']}"
        imputed = '<span class="mx-imputed">imputed</span>' if c["imputed"] else ""
        if approx:
            num = f"{val * 100:+.1f} pts"
            if c["imputed"]:
                tip = f"{escape(meta['label'])} was not measured, so the training median was used and it contributes nothing here."
            else:
                tip = (
                    f"Moving {escape(meta['label'])} from the training median ({_fmt(feat, medians[feat])}) to "
                    f"{escape(value_txt)} changes this model's predicted probability by <b>{val * 100:+.1f} percentage points</b>."
                )
        else:
            num = f"{val:+.2f}"
            tip = (
                f"{escape(meta['label'])} = {escape(value_txt)} adds <b>{val:+.2f}</b> to the model's log-odds, "
                f"compared with an average training patient. {'Pushes toward class 1.' if up else 'Pushes toward class 0.'}"
            )
        arrow = "&#9650;" if up else "&#9660;"
        word = "raises" if up else "lowers"
        bar = f'<div class="mx-crow-bar {direction}" style="width:{width:.2f}%"></div>' if abs(val) > 0 else ""
        rows.append(
            f'<div class="mx-crow" style="--i:{i}" tabindex="0" aria-label="{escape(meta["label"])} {word} predicted risk by {escape(num)}">'
            f'<div class="mx-crow-label">{escape(meta["label"])}{imputed}<small>{escape(value_txt)}</small></div>'
            f'<div class="mx-crow-track">{bar}</div>'
            f'<div class="mx-crow-val {direction}"><span class="arrow">{arrow}</span>{escape(num)}</div>'
            f'<div class="mx-tip">{tip}</div></div>'
        )
    legend = (
        '<div class="mx-contrib-legend">'
        f'<span><i style="background:{DIABETIC}"></i>&#9650; Raises the model\'s predicted risk</span>'
        f'<span><i style="background:{NON_DIABETIC}"></i>&#9660; Lowers the model\'s predicted risk</span>'
        "</div>"
    )
    return f'{legend}<div class="mx-contrib">{"".join(rows)}</div>'


# ---------------------------------------------------------------------------
# Compare / importance / about pieces
# ---------------------------------------------------------------------------
def model_card(name: str, color: str, active: bool, metrics: dict[str, float], cv_auc: float, tags: list[str], i: int) -> str:
    bars = []
    for label, key in [("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "recall"), ("F1", "f1"), ("Specificity", "specificity")]:
        v = float(metrics[key])
        bars.append(
            f'<div class="mx-mbar"><span>{label}</span><div class="mx-mbar-track">'
            f'<div class="mx-mbar-fill" style="width:{v * 100:.1f}%;--i:{i}"></div></div><b>{v:.3f}</b></div>'
        )
    badge = '<span class="mx-badge">Active</span>' if active else ""
    tag_html = "".join(f'<span class="mx-tag best">{escape(t)}</span>' for t in tags)
    tag_html += f'<span class="mx-tag">CV AUC {cv_auc:.3f}</span><span class="mx-tag">thr {metrics["threshold"]:.2f}</span>'
    return (
        f'<div class="mx-card mx-model{" active" if active else ""}" style="--mc:{color};--i:{i}">'
        f'<div class="mx-model-head"><div class="mx-model-name"><i></i>{escape(name)}</div>{badge}</div>'
        f'<div class="mx-model-auc">{float(metrics["roc_auc"]):.3f}</div><div class="mx-model-auc-cap">Test ROC-AUC</div>'
        f'{"".join(bars)}<div class="mx-model-tags">{tag_html}</div></div>'
    )


def rank_bars(rows: list[tuple[str, str, float, str]]) -> str:
    out = []
    for i, (name, sub, frac, val) in enumerate(rows):
        out.append(
            f'<div class="mx-rank-row" style="--i:{i}"><div class="mx-rank-no">{i + 1:02d}</div>'
            f'<div class="mx-rank-name">{escape(name)}<small>{escape(sub)}</small></div>'
            f'<div class="mx-rank-track"><div class="mx-rank-fill" style="width:{max(frac, 0.02) * 100:.1f}%"></div></div>'
            f'<div class="mx-rank-val">{escape(val)}</div></div>'
        )
    return f'<div class="mx-rank">{"".join(out)}</div>'


def pipeline(nodes: list[tuple[str, str]]) -> str:
    items = "".join(
        f'<div class="mx-pipe-node" style="--i:{i}"><div class="mx-pipe-step">STEP {i + 1:02d}</div>'
        f'<div class="mx-pipe-title">{escape(t)}</div><div class="mx-pipe-desc">{d}</div></div>'
        for i, (t, d) in enumerate(nodes)
    )
    return f'<div class="mx-card"><div class="mx-pipe">{items}</div></div>'


def steps(items: list[tuple[str, str]], done_upto: int = 0) -> str:
    out = "".join(
        f'<div class="mx-card mx-step{" done" if i < done_upto else ""}" style="--i:{i}"><div class="mx-step-no">{i + 1}</div>'
        f'<div><h4>{escape(t)}</h4><p>{d}</p></div></div>'
        for i, (t, d) in enumerate(items)
    )
    return f'<div class="mx-steps">{out}</div>'


def band_tiles(counts: dict[str, int]) -> str:
    tiles = []
    for i, b in enumerate(BAND_ORDER):
        bs = BAND_STYLE[b]
        ico = {"check": "check", "alert": "alert", "octagon": "octagon"}[bs["icon"]]
        tiles.append(stat_tile(f"{b} risk", count_int(counts.get(b, 0)), "patients in this band", ico, bs["color"], i))
    return grid(tiles, 170)


def glucose_hist_points(values: np.ndarray, lo: float = 40, hi: float = 200, bins: int = 16) -> list[float]:
    """Normalised histogram heights (0-1) for a sparkline."""
    counts, _ = np.histogram(values[~np.isnan(values)], bins=bins, range=(lo, hi))
    peak = counts.max() or 1
    return [float(c) / peak for c in counts]
