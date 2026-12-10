"""Theme: global CSS injection, colour tokens, and the Plotly chart template.

Visual language: a colourful clinical look on warm ivory. White cards, a forest
green anchor, and a small family of purposeful accents (teal, emerald, amber,
coral, lavender) each with one job. Soft tints instead of gradients; no glows.
"""

from pathlib import Path
from typing import Any

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

_CSS_PATH = Path(__file__).with_name("styles.css")

# ---------------------------------------------------------------------------
# Brand accents (UI chrome: icons, tints, badges, navigation)
# ---------------------------------------------------------------------------
FOREST = "#263C35"  # anchor: active navigation, headers, primary buttons
TEAL = "#3D9180"  # interactive (sliders, links, focus)
EMERALD = "#62A68A"  # healthy / low risk
AMBER = "#D99B48"  # glucose, moderate risk
CORAL = "#C97868"  # blood pressure, elevated risk
LAVENDER = "#8A83B8"  # BMI and analytical indicators
MINT = "#DCEBE3"  # soft tint
SAND = "#E8D8B9"  # soft warm tint

PAPER = "#F7F5EF"  # page background (warm ivory)
SURFACE = "#FFFFFF"  # cards
HIGHLIGHT = "#EEF4EF"  # subtle highlight fill (mint-leaning)
BORDER = "#E5E3DA"  # hairlines
TEXT_1 = "#1F2D28"  # primary ink (forest-black)
TEXT_2 = "#66706A"  # secondary ink
TEXT_3 = "#88908A"  # tertiary / captions (large or non-essential text only)
SAGE = TEAL  # kept as an alias for older call sites
SAGE_DEEP = FOREST

GRID = "#EEECE5"
AXIS = "#D7D4CA"

# ---------------------------------------------------------------------------
# Data colours (chart marks). Derived from the brand hues and validated with
# the dataviz palette checker on #FFFFFF (light mode): lightness band, chroma
# floor, adjacent CVD and normal-vision separation all pass. The emerald step
# carries a contrast WARN, so model charts always ship labels / a table view.
# ---------------------------------------------------------------------------
MODEL_COLORS: dict[str, str] = {
    "Logistic Regression": "#007D62",  # teal
    "KNN": "#B77610",  # amber
    "Naive Bayes": "#5CB572",  # emerald
    "Decision Tree": "#6355A2",  # lavender
    "Random Forest": "#D6715E",  # coral
}
NON_DIABETIC = "#006D4D"  # outcome 0, and "lowers predicted risk"
DIABETIC = "#D6715E"  # outcome 1, and "raises predicted risk"
OUTCOME_COLORS = {"Non-diabetic (0)": NON_DIABETIC, "Diabetic (1)": DIABETIC}

DATA_ACCENT = "#007D62"  # single-series charts (teal)
DATA_SECOND = "#6355A2"  # a second single-series chart on the same page (lavender)
DATA_MUTED = "#B77610"  # "attention" series (missingness, zero codes) (amber)
DATA_PLUM = "#D6715E"  # coral

# Risk band status colours: emerald, amber, coral-red, deep red. Validated as a
# set (CVD + normal-vision separation pass); amber is below 3:1 on white, so
# bands always ship with an icon + text label, never colour alone.
BAND_STYLE: dict[str, dict[str, str]] = {
    "Low": {"color": "#2C8A63", "tint": "#E7F3EC", "border": "#BADBC9", "icon": "check"},
    "Moderate": {"color": "#D6A23A", "tint": "#FCF3E0", "border": "#EFD7A4", "icon": "alert"},
    "High": {"color": "#C9533F", "tint": "#FAE8E3", "border": "#EBC0B6", "icon": "alert"},
    "Very high": {"color": "#8E2A2F", "tint": "#F5E1E1", "border": "#DDB0B2", "icon": "octagon"},
}
BAND_ORDER = ["Low", "Moderate", "High", "Very high"]

# Diverging scale for correlations: teal - warm neutral - coral.
DIVERGING_SCALE = [[0.0, "#0B6F5C"], [0.25, "#8CC2B3"], [0.5, "#F5F3EE"], [0.75, "#EBB3A5"], [1.0, "#B8533F"]]
# Sequential single-hue scale (mint -> teal -> forest) for counts.
SEQUENTIAL_SCALE = [[0.0, "#EEF5F1"], [0.45, "#8FC4B3"], [1.0, "#1E5B4C"]]

_REDUCED_MOTION_CSS = """
<style>
*, *::before, *::after {
  animation-duration: 0.001ms !important; animation-delay: 0ms !important;
  animation-iteration-count: 1 !important; transition-duration: 0.001ms !important;
  scroll-behavior: auto !important;
}
</style>
"""

FONT_BODY = "Inter, 'Segoe UI', system-ui, -apple-system, sans-serif"
FONT_DISPLAY = "Manrope, Inter, 'Segoe UI', system-ui, sans-serif"


def _css_text() -> str:
    return _CSS_PATH.read_text(encoding="utf-8")


def render_html(markup: str) -> None:
    """Render trusted, app-generated HTML (styles + inline SVG) without sanitisation.

    Streamlit's ``st.html`` sanitiser strips <style> and <svg>, so raw HTML blocks
    are rendered through markdown instead. Every string passed here is built by
    ``ui.components`` / ``ui.hero`` from fixed templates with all dynamic text
    escaped, and contains no scripts.
    """
    st.markdown(markup, unsafe_allow_html=True)


def inject_css(reduce_motion: bool = False) -> None:
    """Inject the global stylesheet (and the reduced-motion override if requested)."""
    render_html(f"<style>{_css_text()}</style>")
    if reduce_motion:
        render_html(_REDUCED_MOTION_CSS)


def _register_plotly_template() -> None:
    axis = dict(
        gridcolor=GRID,
        gridwidth=1,
        zerolinecolor=AXIS,
        linecolor=AXIS,
        showline=True,
        ticks="outside",
        ticklen=4,
        tickcolor=AXIS,
        tickfont=dict(color=TEXT_2, size=11),
        title=dict(font=dict(color=TEXT_2, size=12)),
        automargin=True,
    )
    template = go.layout.Template(
        layout=dict(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family=FONT_BODY, color=TEXT_2, size=12),
            title=dict(font=dict(family=FONT_DISPLAY, color=TEXT_1, size=15), x=0.015, xanchor="left", xref="container", y=0.97, yanchor="top"),
            colorway=list(MODEL_COLORS.values()),
            xaxis=axis,
            yaxis=dict(axis, showline=False, ticks=""),
            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT_2, size=11), title=dict(text="")),
            hoverlabel=dict(
                bgcolor=SURFACE,
                bordercolor=BORDER,
                font=dict(color=TEXT_1, family=FONT_BODY, size=12),
            ),
            margin=dict(l=14, r=18, t=60, b=16),
            bargap=0.3,
            bargroupgap=0.1,
            barcornerradius=3,
            hovermode="closest",
            polar=dict(
                bgcolor="rgba(0,0,0,0)",
                radialaxis=dict(gridcolor=GRID, linecolor=AXIS, tickfont=dict(color=TEXT_3, size=10)),
                angularaxis=dict(gridcolor=GRID, linecolor=AXIS, tickfont=dict(color=TEXT_2, size=11)),
            ),
        )
    )
    pio.templates["clinical_light"] = template
    pio.templates.default = "clinical_light"


_register_plotly_template()

_CHART_CONFIG: dict[str, Any] = {
    "displaylogo": False,
    "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d", "toggleSpikelines"],
    "responsive": True,
}


def show_chart(fig: go.Figure, alt: str, height: int | None = None, key: str | None = None) -> None:
    """Render a Plotly figure with the platform template (bypassing Streamlit's theme)."""
    fig.update_layout(template="clinical_light")
    if height is not None:
        fig.update_layout(height=height)
    st.plotly_chart(fig, theme=None, width="stretch", config=_CHART_CONFIG, alt=alt, key=key)
