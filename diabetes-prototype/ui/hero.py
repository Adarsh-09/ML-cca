"""Predict-page hero: editorial introduction plus a textbook-style anatomical plate.

The plate is a hand-built SVG of the upper abdominal viscera in anterior view,
coloured in natural textbook tones (liver red-brown, gallbladder green, spleen
plum, pancreas golden-orange). The stomach is drawn translucent and the part of
the pancreas behind it is traced with a dashed "hidden line". Coloured leader
lines label each organ, and a magnified inset shows an islet of Langerhans.
It is rendered inline (no iframe, no script); motion is CSS-only and is
disabled by the reduced-motion setting. Every number shown comes from the real
dataset / training artifacts.
"""

from __future__ import annotations

import math
import random
from html import escape
from typing import Any

from ui.theme import DIABETIC, MODEL_COLORS, NON_DIABETIC

# ---------------------------------------------------------------------------
# Plate geometry (viewBox 0 0 560 500; body midline x = 280)
# ---------------------------------------------------------------------------
_TORSO_L = "M200,0 C186,36 166,66 158,108 C150,152 150,204 156,252 C160,292 158,332 150,372 C144,404 140,444 138,500"
_TORSO_R = "M360,0 C374,36 394,66 402,108 C410,152 410,204 404,252 C400,292 402,332 410,372 C416,404 420,444 422,500"
_TORSO_CLIP = (
    "M200,0 C186,36 166,66 158,108 C150,152 150,204 156,252 C160,292 158,332 150,372 C144,404 140,444 138,500 "
    "L422,500 C420,444 416,404 410,372 C402,332 400,292 404,252 C410,204 410,152 402,108 C394,66 374,36 360,0 Z"
)

_LIVER = (
    "M172,150 C180,126 214,110 258,108 C300,106 336,114 354,126 C362,132 358,141 348,145 "
    "C328,152 302,160 285,170 C267,182 253,200 237,214 C219,228 197,237 182,233 "
    "C171,229 166,211 166,191 C166,173 168,160 172,150 Z"
)
_LIVER_SHADE = (
    "M182,233 C197,237 219,228 237,214 C253,200 267,182 285,170 C302,160 328,152 348,145 "
    "C330,156 306,166 290,178 C272,192 258,210 240,224 C222,236 200,242 182,233 Z"
)
_GALLBLADDER = "M219,203 C212,213 212,230 220,237 C228,242 238,234 238,223 C238,214 232,206 226,201 Z"
_STOMACH = (
    "M318,140 C330,123 362,121 380,135 C396,148 400,177 394,205 C388,233 367,256 339,264 "
    "C314,270 291,263 279,252 C271,245 270,237 276,233 C284,229 297,235 311,235 "
    "C331,235 348,225 354,205 C360,185 352,166 338,160 C328,156 320,152 318,140 Z"
)
_ESOPHAGUS = "M306,96 C310,112 316,126 324,138"
_SPLEEN = "M382,160 C396,164 404,186 402,210 C400,230 392,240 384,236 C376,230 374,208 375,190 C376,172 377,160 382,160 Z"
_DUODENUM = "M277,240 C258,238 238,240 230,254 C222,268 222,292 228,306 C236,320 262,325 286,321 C298,319 306,311 308,299"
_PANCREAS = (
    "M241,262 C236,276 238,296 248,304 C258,311 270,306 277,298 C285,288 300,282 318,276 "
    "C340,268 362,252 380,236 C388,228 392,220 386,215 C380,211 372,217 362,226 "
    "C344,240 322,250 302,256 C290,260 280,262 272,259 C264,256 256,252 248,254 C244,256 242,258 241,262 Z"
)
_PANC_DUCT = "M382,222 C360,240 330,258 300,268 C284,274 270,278 256,282 C248,284 242,285 235,285"
_BILE_DUCT = "M228,206 C232,224 236,248 236,266 C236,274 236,280 235,285"
_PORTAL_VEIN = "M272,262 C268,244 262,226 252,206"
_SPLENIC_VEIN = "M380,226 C352,246 318,262 274,266"
_KIDNEY_R = "M214,262 C232,262 240,280 238,300 C236,322 228,338 212,338 C196,338 190,318 192,298 C194,278 198,262 214,262 Z"
_KIDNEY_L = "M350,250 C366,250 372,270 370,290 C368,312 360,326 346,326 C332,326 326,308 328,288 C330,268 336,250 350,250 Z"


def _ribs() -> str:
    """Faint rib bands and costal cartilage, engraving style."""
    out = []
    for k in range(7):
        y0 = 6 + k * 21
        drop = 34 + k * 9
        for side in (-1, 1):
            sx = 280 + side * 13
            ex = 280 + side * (118 + min(k, 3) * 4)
            ey = y0 + drop
            c1x, c1y = 280 + side * 48, y0 - 6
            c2x, c2y = 280 + side * 98, y0 + drop * 0.35
            out.append(
                f'<path d="M{sx},{y0} C{c1x},{c1y} {c2x},{c2y:.1f} {ex},{ey}" />'
                f'<path d="M{sx},{y0 + 8} C{c1x},{c1y + 8} {c2x},{c2y + 8:.1f} {ex},{ey + 8}" />'
            )
    return "".join(out)


def _islet_cells() -> str:
    """Procedural (seeded) cells for the islet inset: acini around a pale islet."""
    rnd = random.Random(7)
    cx, cy, r_inset, r_islet = 474, 392, 60, 27
    acini, islet = [], []
    step = 12.5
    y = cy - r_inset
    row = 0
    while y <= cy + r_inset:
        x = cx - r_inset + (step / 2 if row % 2 else 0)
        while x <= cx + r_inset:
            px, py = x + rnd.uniform(-2, 2), y + rnd.uniform(-2, 2)
            d = math.hypot(px - cx, py - cy)
            if d < r_inset + 6:
                rr = rnd.uniform(5.2, 6.4)
                if d < r_islet - 3:
                    alpha = d > r_islet - 11 and rnd.random() < 0.45
                    cls = "hx-alpha" if alpha else "hx-beta"
                    islet.append(
                        f'<circle class="{cls}" cx="{px:.1f}" cy="{py:.1f}" r="{rr - 0.6:.1f}"/>'
                        f'<circle class="hx-nuc" cx="{px + 0.6:.1f}" cy="{py - 0.4:.1f}" r="1.5"/>'
                    )
                elif d > r_islet + 2:
                    acini.append(
                        f'<circle class="hx-acinus" cx="{px:.1f}" cy="{py:.1f}" r="{rr:.1f}"/>'
                        f'<circle class="hx-nuc-a" cx="{px + rnd.uniform(-1.5, 1.5):.1f}" cy="{py + 2:.1f}" r="1.5"/>'
                    )
            x += step
        y += step * 0.87
        row += 1
    capillary = (
        f'<path class="hx-cap" d="M{cx - 40},{cy + 30} C{cx - 18},{cy + 10} {cx - 10},{cy + 14} {cx + 2},{cy - 2} '
        f'C{cx + 12},{cy - 16} {cx + 24},{cy - 20} {cx + 44},{cy - 34}"/>'
    )
    return (
        f'<g clip-path="url(#hxInsetClip)"><rect x="{cx - r_inset}" y="{cy - r_inset}" width="{2 * r_inset}" '
        f'height="{2 * r_inset}" class="hx-inset-bg"/>{"".join(acini)}'
        f'<circle class="hx-islet-bg" cx="{cx}" cy="{cy}" r="{r_islet}"/>{"".join(islet)}{capillary}</g>'
    )


def _label(px: float, py: float, tx: float, ty: float, title: str, sub: str, anchor: str, i: int, tone: str) -> str:
    """Coloured leader line from an organ point to a label, textbook style."""
    elbow_x = tx + (10 if anchor == "start" else -10) * -1
    sub_html = f'<tspan x="{tx}" dy="13" class="hx-lab-sub">{escape(sub)}</tspan>' if sub else ""
    return (
        f'<g class="hx-ann t-{tone}" style="--i:{i}">'
        f'<path class="hx-leader" pathLength="1" d="M{px},{py} L{elbow_x},{ty - 4} L{tx + (-4 if anchor == "start" else 4)},{ty - 4}"/>'
        f'<circle class="hx-pt" cx="{px}" cy="{py}" r="2.6"/>'
        f'<text x="{tx}" y="{ty}" text-anchor="{anchor}" class="hx-lab">{escape(title)}{sub_html}</text></g>'
    )


def _radial(gid: str, stops: list[tuple[float, str]], cx: str = "38%", cy: str = "32%", r: str = "75%") -> str:
    st = "".join(f'<stop offset="{o}" stop-color="{c}"/>' for o, c in stops)
    return f'<radialGradient id="{gid}" cx="{cx}" cy="{cy}" r="{r}">{st}</radialGradient>'


_RUGAE = (
    "M330,150 C350,160 366,178 372,200",
    "M322,168 C338,176 350,192 352,212",
    "M370,146 C382,166 386,190 380,214",
    "M300,250 C320,252 340,246 356,232",
)


def _plate_svg() -> str:
    ann = [
        _label(204, 168, 128, 150, "Liver", "", "end", 0, "liver"),
        _label(226, 226, 128, 212, "Gallbladder", "", "end", 1, "gall"),
        _label(224, 270, 128, 262, "Duodenum", "", "end", 2, "duo"),
        _label(252, 292, 128, 318, "Pancreas, head", "sits in the duodenal loop", "end", 3, "panc"),
        _label(370, 170, 432, 138, "Stomach", "shown translucent", "start", 4, "stom"),
        _label(396, 214, 432, 196, "Spleen", "", "start", 5, "spleen"),
        _label(348, 250, 432, 252, "Pancreas, body & tail", "dashed: behind the stomach", "start", 6, "panc"),
        _label(286, 404, 128, 392, "Abdominal aorta", "with inferior vena cava", "end", 7, "aorta"),
    ]
    defs = (
        "<defs>"
        f'<clipPath id="hxTorso"><path d="{_TORSO_CLIP}"/></clipPath>'
        '<clipPath id="hxInsetClip"><circle cx="474" cy="392" r="60"/></clipPath>'
        + _radial("hxGSkin", [(0, "#FFF8EF"), (0.7, "#FBEEDF"), (1, "#F5E1CB")], "50%", "40%", "70%")
        + _radial("hxGLiver", [(0, "#D98A6E"), (0.45, "#B65E46"), (1, "#7F3426")])
        + _radial("hxGGall", [(0, "#B5CF84"), (1, "#5E8238")], "40%", "30%", "80%")
        + _radial("hxGStomach", [(0, "#F7CBBE"), (0.6, "#EBA08F"), (1, "#CF7767")], "45%", "35%", "75%")
        + _radial("hxGSpleen", [(0, "#B4708A"), (1, "#6E2F4B")], "35%", "30%", "85%")
        + _radial("hxGPanc", [(0, "#FBD98F"), (0.5, "#F1B456"), (1, "#D98828")], "45%", "35%", "80%")
        + _radial("hxGKidney", [(0, "#D49384"), (1, "#A35A4D")], "40%", "35%", "80%")
        + '<pattern id="hxHatch" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(38)">'
        '<line x1="0" y1="0" x2="0" y2="5" stroke="#5E2418" stroke-width=".7" stroke-opacity=".35"/></pattern>'
        '<pattern id="hxLob" width="9" height="8" patternUnits="userSpaceOnUse">'
        '<circle cx="2.5" cy="2.5" r="2.4" fill="none" stroke="#B0661C" stroke-width=".6" stroke-opacity=".55"/>'
        '<circle cx="7" cy="6.2" r="2.2" fill="none" stroke="#B0661C" stroke-width=".6" stroke-opacity=".55"/></pattern>'
        "</defs>"
    )
    rugae = "".join(f'<path class="hx-stomach-rugae" d="{d}"/>' for d in _RUGAE)
    return (
        '<svg class="hx-plate" viewBox="0 0 560 500" role="img" '
        'aria-labelledby="hxTitle hxDesc" preserveAspectRatio="xMidYMid meet">'
        '<title id="hxTitle">Upper abdominal organs, anterior view</title>'
        '<desc id="hxDesc">Textbook-style colour illustration of the liver, gallbladder, stomach (translucent), spleen, '
        "duodenum and golden-orange pancreas, with a magnified islet of Langerhans showing insulin-producing beta cells.</desc>"
        f"{defs}"
        # torso & ribs (context, faint)
        '<g class="hx-body">'
        f'<path class="hx-skin" d="{_TORSO_CLIP}"/>'
        f'<g clip-path="url(#hxTorso)"><g class="hx-ribs">{_ribs()}</g>'
        '<path class="hx-sternum" d="M269,0 L291,0 L292,128 C292,140 286,150 280,154 C274,150 268,140 268,128 Z"/>'
        f'<path class="hx-kidney" d="{_KIDNEY_R}"/><path class="hx-kidney" d="{_KIDNEY_L}"/>'
        '<rect class="hx-ivc" x="259" y="150" width="13" height="350" rx="6"/>'
        '<rect class="hx-aorta" x="280" y="146" width="12" height="354" rx="6"/>'
        "</g>"
        f'<path class="hx-outline" d="{_TORSO_L}"/><path class="hx-outline" d="{_TORSO_R}"/>'
        "</g>"
        # viscera, back to front
        '<g class="hx-organs">'
        f'<path class="hx-spleen" d="{_SPLEEN}"/>'
        f'<path class="hx-vein" d="{_SPLENIC_VEIN}"/>'
        f'<path class="hx-vein" d="{_PORTAL_VEIN}"/>'
        '<g class="hx-panc">'
        f'<path class="hx-pancreas" d="{_PANCREAS}"/>'
        f'<path d="{_PANCREAS}" fill="url(#hxLob)"/>'
        f'<path class="hx-duct" d="{_PANC_DUCT}"/>'
        f'<path class="hx-duct-flow" d="{_PANC_DUCT}"/>'
        "</g>"
        f'<path class="hx-duo-o" d="{_DUODENUM}"/><path class="hx-duo" d="{_DUODENUM}"/>'
        f'<path class="hx-bile" d="{_BILE_DUCT}"/>'
        f'<path class="hx-eso" d="{_ESOPHAGUS}"/>'
        f'<path class="hx-stomach" d="{_STOMACH}"/>{rugae}'
        # hidden-line convention: the pancreas outline continues, dashed, behind the stomach
        f'<path class="hx-panc-behind" d="{_PANCREAS}"/>'
        f'<path class="hx-panc-halo" d="{_PANCREAS}"/>'
        f'<path class="hx-liver" d="{_LIVER}"/>'
        f'<path d="{_LIVER_SHADE}" fill="url(#hxHatch)"/>'
        '<path class="hx-falciform" d="M262,110 C262,140 258,170 254,198"/>'
        f'<path class="hx-gall" d="{_GALLBLADDER}"/>'
        "</g>"
        # magnification marker + inset
        '<g class="hx-mag">'
        '<circle class="hx-mag-ring" cx="352" cy="252" r="9"/>'
        '<path class="hx-mag-line" d="M359,258 L428,356"/><path class="hx-mag-line" d="M346,260 L420,404"/>'
        f'<circle class="hx-inset-ring" cx="474" cy="392" r="61.5"/>{_islet_cells()}'
        '<text class="hx-lab" x="474" y="470" text-anchor="middle">Islet of Langerhans</text>'
        '<g class="hx-key">'
        '<circle class="hx-beta" cx="424" cy="482" r="4"/><text class="hx-lab-sub" x="431" y="485" style="fill:#8A4E12">&#946; insulin</text>'
        '<circle class="hx-alpha" cx="482" cy="482" r="4"/><text class="hx-lab-sub" x="489" y="485" style="fill:#9A4A1C">&#945; glucagon</text>'
        "</g></g>"
        f'<g class="hx-anns">{"".join(ann)}</g>'
        "</svg>"
    )


def _ico(path: str) -> str:
    return (
        '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{path}</svg>'
    )


_I_USERS = '<circle cx="9" cy="8" r="3.4"/><path d="M2.6 20.4c.6-3.4 3.2-5.6 6.4-5.6s5.8 2.2 6.4 5.6"/><path d="M16 4.9a3.4 3.4 0 0 1 0 6.3M18 14.9c1.9.7 3.1 2.6 3.4 5.5"/>'
_I_DROP = '<path d="M12 2.8S6 9.3 6 14a6 6 0 0 0 12 0c0-4.7-6-11.2-6-11.2z"/>'
_I_LAYERS = '<path d="m12 2.8 9.2 4.8L12 12.4 2.8 7.6z"/><path d="m2.8 12 9.2 4.8 9.2-4.8M2.8 16.4l9.2 4.8 9.2-4.8"/>'
_I_TARGET = '<circle cx="12" cy="12" r="9.2"/><circle cx="12" cy="12" r="5.4"/><circle cx="12" cy="12" r="1.6"/>'
_I_PULSE = '<path d="M3 12h4l3-8 4 16 3-8h4"/>'

# identity colours of the eight measurements (same as the assessment cards)
_FEATURE_TONES = ["#3D9180", "#CC8B34", "#C46A57", "#4F9A7B", "#4F9A7B", "#766FAE", "#766FAE", "#3D9180"]
# medians table rows: label, key, unit, decimals, identity colour
_MED_ROWS = [
    ("Plasma glucose", "Glucose", "mg/dL", 0, "#CC8B34"),
    ("Serum insulin", "Insulin", "&micro;U/mL", 0, "#4F9A7B"),
    ("Body mass index", "BMI", "kg/m&sup2;", 1, "#766FAE"),
    ("Diastolic pressure", "BloodPressure", "mm Hg", 0, "#C46A57"),
]


def _stats(stats: dict[str, Any]) -> str:
    pct = float(stats["pct_diabetic"])
    feat_ticks = "".join(
        f'<i style="background:{c};height:{h}px;--i:{i}"></i>'
        for i, (c, h) in enumerate(zip(_FEATURE_TONES, [8, 14, 11, 9, 12, 13, 7, 10]))
    )
    model_dots = "".join(f'<i style="background:{c};--i:{i}"></i>' for i, c in enumerate(MODEL_COLORS.values()))
    return (
        '<dl class="hx-stats">'
        '<div class="hx-stat t-mint" style="--i:0">'
        f'<div class="hx-stat-top"><span class="hx-stat-ico">{_ico(_I_USERS)}</span>'
        f'<span class="hx-ind hx-ind-feat" title="8 measurements per record" aria-hidden="true">{feat_ticks}</span></div>'
        f'<dt>Patient records</dt><dd>{stats["n"]:,}</dd><span class="hx-stat-note">8 measures each</span></div>'
        '<div class="hx-stat t-coral" style="--i:1">'
        f'<div class="hx-stat-top"><span class="hx-stat-ico">{_ico(_I_DROP)}</span>'
        '<svg class="hx-ring" viewBox="0 0 26 26" aria-hidden="true"><circle class="bg" cx="13" cy="13" r="10"/>'
        f'<circle class="fg" cx="13" cy="13" r="10" pathLength="1" style="stroke-dashoffset:{1 - pct / 100:.3f}"/></svg></div>'
        f'<dt>With diabetes</dt><dd>{pct:.1f}<small>%</small></dd><span class="hx-stat-note">prevalence</span></div>'
        '<div class="hx-stat t-lav" style="--i:2">'
        f'<div class="hx-stat-top"><span class="hx-stat-ico">{_ico(_I_LAYERS)}</span>'
        f'<span class="hx-ind hx-ind-dots" aria-hidden="true">{model_dots}</span></div>'
        '<dt>Tuned models</dt><dd>5</dd><span class="hx-stat-note">5-fold CV tuned</span></div>'
        '<div class="hx-stat t-amber" style="--i:3">'
        f'<div class="hx-stat-top"><span class="hx-stat-ico">{_ico(_I_TARGET)}</span></div>'
        f'<dt>Best ROC-AUC</dt><dd>{stats["best_auc"]:.3f}</dd>'
        f'<span class="hx-ind-bar" aria-hidden="true"><b style="width:{stats["best_auc"] * 100:.1f}%"></b></span>'
        f'<span class="hx-stat-note">{escape(stats["best_model"])}</span></div>'
        "</dl>"
    )


def build_hero_html(stats: dict[str, Any], reduce_motion: bool = False) -> str:
    """Return the hero markup (trusted, generated from fixed templates and dataset numbers)."""
    med = stats["medians"]
    med_rows = "".join(
        f"<tr><th scope='row'><i style='background:{tone}'></i>{label}</th>"
        f"<td>{med[key][0]:.{d}f}</td><td>{med[key][1]:.{d}f}</td><td class='hx-unit'>{unit}</td></tr>"
        for label, key, unit, d, tone in _MED_ROWS
    )
    rm = " hx-rm" if reduce_motion else ""
    underline = (
        '<svg viewBox="0 0 100 10" preserveAspectRatio="none" aria-hidden="true">'
        '<path pathLength="1" d="M2,7 C22,2.5 48,2 98,5.5"/></svg>'
    )
    return (
        f'<section class="hx{rm}" aria-label="Introduction"><span class="hx-dots" aria-hidden="true"></span>'
        '<div class="hx-copy">'
        f'<span class="hx-tag"><i>{_ico(_I_PULSE).replace("15", "12")}</i>Diabetes risk assessment &middot; educational prototype</span>'
        f'<h1 class="hx-title">Understand your <em>metabolic{underline}</em> health.</h1>'
        '<p class="hx-lead">Eight routine clinical measurements, five tuned machine-learning models, and a clear account '
        "of how each value shaped the estimate. Built on a published research cohort and intended for learning, "
        "not diagnosis.</p>"
        f"{_stats(stats)}"
        '<table class="hx-med"><caption>Cohort medians by outcome</caption>'
        f"<thead><tr><th scope='col'></th><th scope='col'><i style='background:{NON_DIABETIC}'></i>Without diabetes</th>"
        f"<th scope='col'><i style='background:{DIABETIC}'></i>With diabetes</th>"
        "<th scope='col'></th></tr></thead>"
        f"<tbody>{med_rows}</tbody></table>"
        "</div>"
        '<figure class="hx-fig">'
        f"{_plate_svg()}"
        '<figcaption><b>Fig. 1</b> Upper abdominal organs, anterior view. The pancreas lies behind the stomach; '
        "clusters of endocrine cells within it, the islets of Langerhans, release insulin and glucagon to regulate "
        "blood glucose.</figcaption>"
        "</figure>"
        "</section>"
    )
