"""Flipkart CSAT Intelligence — Production Streamlit Deployment Application."""

from __future__ import annotations

import html
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Tuple

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

from src.config import DATA_PATH, MODELS_DIR, REPORTS_DIR
from src.data_cleaning import clean_base_dataframe, load_raw_data
from src.predict import CSATPredictor
from src.text_preprocessing import extract_text_meta_features, preprocess_remark

# ---------------------------------------------------------------------------
# 1. Page Configuration & Theme State (MUST be first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Flipkart CSAT Intelligence",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="collapsed",
)

if "theme" not in st.session_state:
    st.session_state.theme = "light"


def toggle_theme() -> None:
    st.session_state.theme = "dark" if st.session_state.theme == "light" else "light"


IS_DARK = st.session_state.theme == "dark"

# ---------------------------------------------------------------------------
# 2. Design System CSS (Zinc / shadcn Minimal SaaS Chrome)
# ---------------------------------------------------------------------------
BG = "#09090b" if IS_DARK else "#ffffff"
BG_SUBTLE = "#0c0c0f" if IS_DARK else "#f9fafb"
CARD = "#0c0c0f" if IS_DARK else "#ffffff"
CARD_HOVER = "#131316" if IS_DARK else "#f4f4f5"
BORDER = "#1e1e24" if IS_DARK else "#e4e4e7"
BORDER_SUBTLE = "#16161a" if IS_DARK else "#f0f0f2"
TEXT = "#fafafa" if IS_DARK else "#09090b"
TEXT_MUTED = "#a1a1aa" if IS_DARK else "#71717a"
TEXT_DIM = "#71717a" if IS_DARK else "#a1a1aa"
GREEN = "#22c55e" if IS_DARK else "#16a34a"
GREEN_BG = "rgba(34,197,94,0.12)" if IS_DARK else "rgba(22,163,74,0.08)"
RED = "#ef4444" if IS_DARK else "#dc2626"
RED_BG = "rgba(239,68,68,0.12)" if IS_DARK else "rgba(220,38,38,0.08)"
AMBER = "#f59e0b" if IS_DARK else "#d97706"
AMBER_BG = "rgba(245,158,11,0.12)" if IS_DARK else "rgba(217,119,6,0.08)"
SHADOW = "none" if IS_DARK else "0 1px 3px rgba(0,0,0,0.04), 0 1px 2px rgba(0,0,0,0.03)"
GRID_COLOR = "rgba(255,255,255,0.06)" if IS_DARK else "rgba(0,0,0,0.06)"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {{
    --bg: {BG};
    --bg-subtle: {BG_SUBTLE};
    --card: {CARD};
    --card-hover: {CARD_HOVER};
    --border: {BORDER};
    --border-subtle: {BORDER_SUBTLE};
    --text: {TEXT};
    --text-muted: {TEXT_MUTED};
    --text-dim: {TEXT_DIM};
    --accent: #2563eb;
    --accent-muted: #1d4ed8;
    --green: {GREEN};
    --green-muted: {GREEN_BG};
    --red: {RED};
    --red-muted: {RED_BG};
    --amber: {AMBER};
    --amber-muted: {AMBER_BG};
    --shadow: {SHADOW};
    --radius: 10px;
}}

/* Hide default Streamlit chrome */
header[data-testid="stHeader"], #MainMenu, footer, [data-testid="stToolbar"],
[data-testid="stDecoration"], [data-testid="stStatusWidget"], .stDeployButton,
div[data-testid="stSidebarCollapsedControl"] {{
    display: none !important;
}}

html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"], .main,
.block-container, section[data-testid="stMain"] {{
    background-color: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
}}

.block-container {{
    padding: 1.75rem 2.25rem 3rem !important;
    max-width: 1360px !important;
}}

[data-testid="stHorizontalBlock"] {{
    gap: 1.25rem !important;
}}
[data-testid="stVerticalBlock"] > div:has(> [data-testid="stHorizontalBlock"]) {{
    margin-bottom: 0.45rem !important;
}}

/* Form controls, inputs & z-index layering */
div[data-baseweb="select"], div[data-baseweb="popover"] {{
    position: relative;
    z-index: 30 !important;
}}
div[data-baseweb="select"] > div,
.stTextInput input, .stTextArea textarea, .stNumberInput input {{
    background-color: var(--card) !important;
    color: var(--text) !important;
    border-color: var(--border) !important;
    border-radius: 8px !important;
    transition: border-color 0.18s ease, box-shadow 0.18s ease !important;
}}
div[data-baseweb="select"] > div:hover,
.stTextInput input:hover, .stTextArea textarea:hover {{
    border-color: var(--accent) !important;
}}
label, .stMarkdown p, .stSlider label {{
    color: var(--text) !important;
}}

/* Buttons */
.stButton > button, .stDownloadButton > button {{
    background-color: var(--card) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
    font-size: 0.84rem !important;
    transition: all 0.18s ease !important;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{
    background-color: var(--card-hover) !important;
    border-color: var(--accent) !important;
    transform: translateY(-1px);
}}
.stButton > button[kind="primary"] {{
    background-color: var(--accent) !important;
    color: #ffffff !important;
    border-color: var(--accent) !important;
}}
.stButton > button[kind="primary"]:hover {{
    background-color: var(--accent-muted) !important;
}}

/* Pill-style tabs */
button[data-baseweb="tab"] {{
    background: transparent !important;
    color: var(--text-muted) !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
    padding: 0.55rem 1.05rem !important;
    border: 1px solid transparent !important;
    border-radius: 7px !important;
    transition: all 0.18s ease !important;
}}
button[data-baseweb="tab"]:hover {{
    color: var(--text) !important;
}}
button[data-baseweb="tab"][aria-selected="true"] {{
    color: var(--text) !important;
    background: var(--card) !important;
    border-color: var(--border) !important;
    box-shadow: var(--shadow);
}}
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] {{
    display: none !important;
}}
[data-baseweb="tab-list"] {{
    gap: 4px !important;
    background: var(--bg-subtle) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    padding: 4px !important;
    margin-bottom: 1.1rem !important;
}}

/* Brand header */
.brand-wrap {{
    display: flex;
    align-items: center;
    gap: 0.75rem;
    margin-bottom: 0.25rem;
}}
.brand-logo {{
    width: 34px;
    height: 34px;
    border-radius: 8px;
    background: linear-gradient(135deg, #2563eb, #1d4ed8);
    color: #ffffff;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-weight: 700;
    font-size: 1rem;
}}
.brand-name {{
    font-size: 1.35rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: var(--text);
}}
.brand-sub {{
    font-size: 0.82rem;
    color: var(--text-muted);
    margin-bottom: 0.85rem;
}}

/* Cards & Tables */
.metric-card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.25rem 1.35rem;
    box-shadow: var(--shadow);
    transition: border-color 0.18s ease, transform 0.18s ease;
}}
.metric-card:hover {{
    border-color: var(--accent);
}}
.metric-label {{
    font-size: 0.78rem;
    color: var(--text-muted);
    font-weight: 500;
    margin-bottom: 0.25rem;
}}
.metric-value {{
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 1.68rem;
    font-weight: 700;
    color: var(--text);
    letter-spacing: -0.03em;
}}
.metric-delta {{
    font-size: 0.74rem;
    font-weight: 500;
    margin-top: 0.45rem;
    padding: 2px 8px;
    border-radius: 6px;
    display: inline-flex;
    align-items: center;
    gap: 4px;
}}
.delta-up {{ color: var(--green); background: var(--green-muted); }}
.delta-down {{ color: var(--red); background: var(--red-muted); }}
.delta-warn {{ color: var(--amber); background: var(--amber-muted); }}
.delta-neutral {{ color: var(--text-muted); background: var(--bg-subtle); }}

.panel-card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.25rem 1.35rem;
    box-shadow: var(--shadow);
    margin-bottom: 1rem;
}}
.chart-wrap {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.25rem 1.25rem 0.65rem;
    box-shadow: var(--shadow);
    margin-bottom: 1rem;
}}
.chart-title {{
    font-size: 0.92rem;
    font-weight: 600;
    color: var(--text);
    margin-bottom: 0.15rem;
}}
.chart-subtitle {{
    font-size: 0.76rem;
    color: var(--text-muted);
    margin-bottom: 0.85rem;
}}

.table-scroll {{
    overflow-x: auto;
    position: relative;
    z-index: 1;
}}
.data-table {{
    width: 100%;
    border-collapse: separate;
    border-spacing: 0;
    font-size: 0.8rem;
}}
.data-table th {{
    text-align: left;
    padding: 0.65rem 0.75rem;
    color: var(--text-muted);
    font-weight: 600;
    font-size: 0.71rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    border-bottom: 1px solid var(--border);
    white-space: nowrap;
}}
.data-table td {{
    padding: 0.62rem 0.75rem;
    color: var(--text);
    border-bottom: 1px solid var(--border-subtle);
}}
.data-table tr:hover td {{
    background-color: var(--bg-subtle);
}}
.data-table tr:last-child td {{
    border-bottom: none;
}}
.mono {{
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.78rem;
}}

.badge {{
    display: inline-block;
    padding: 3px 9px;
    border-radius: 6px;
    font-size: 0.72rem;
    font-weight: 600;
    white-space: nowrap;
}}
.badge-green {{ color: var(--green); background: var(--green-muted); }}
.badge-red {{ color: var(--red); background: var(--red-muted); }}
.badge-amber {{ color: var(--amber); background: var(--amber-muted); }}
.badge-blue {{ color: var(--accent); background: rgba(37,99,235,0.12); }}

.code-chip {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.76rem;
    padding: 0.25rem 0.55rem;
    border-radius: 6px;
    background: var(--bg-subtle);
    border: 1px solid var(--border);
    color: var(--text);
    display: inline-block;
}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# 3. Helper UI Components & Altair Theme Config
# ---------------------------------------------------------------------------
def metric_card(label: str, value: str, delta: str | None = None, delta_type: str = "up") -> None:
    arrow = "↑" if delta_type == "up" else ("↓" if delta_type == "down" else "→")
    delta_html = f'<div class="metric-delta delta-{delta_type}">{arrow} {html.escape(delta)}</div>' if delta else ""
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{html.escape(label)}</div>
            <div class="metric-value">{html.escape(value)}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_altair(chart: alt.Chart, height: int = 290) -> alt.Chart:
    return (
        chart.properties(height=height)
        .configure_view(strokeWidth=0, fill="transparent")
        .configure(background="transparent")
        .configure_axis(
            labelColor=TEXT_MUTED,
            titleColor=TEXT_MUTED,
            gridColor=GRID_COLOR,
            domainColor=BORDER,
            tickColor=BORDER,
            labelFont="DM Sans",
            titleFont="DM Sans",
            labelFontSize=11,
            titleFontSize=11,
        )
        .configure_legend(
            labelColor=TEXT_MUTED,
            titleColor=TEXT,
            labelFont="DM Sans",
            titleFont="DM Sans",
        )
    )


def render_chart_card(title: str, subtitle: str, chart: alt.Chart, height: int = 290) -> None:
    st.markdown(
        f'<div class="chart-wrap"><div class="chart-title">{html.escape(title)}</div>'
        f'<div class="chart-subtitle">{html.escape(subtitle)}</div>',
        unsafe_allow_html=True,
    )
    st.altair_chart(style_altair(chart, height=height), width="stretch")
    st.markdown("</div>", unsafe_allow_html=True)


def risk_badge_html(action: str) -> str:
    if action == "HIGH_RISK_ESCALATE":
        return '<span class="badge badge-red">HIGH RISK · ESCALATE</span>'
    if action == "MEDIUM_RISK_CALLBACK":
        return '<span class="badge badge-amber">MEDIUM RISK · CALLBACK</span>'
    return '<span class="badge badge-green">LOW RISK · STANDARD</span>'


# ---------------------------------------------------------------------------
# 4. Cached Loaders (Pipeline, Reports, and Historical Dataset)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_predictor() -> Tuple[CSATPredictor, Dict[str, Any]]:
    model_path = MODELS_DIR / "flipkart_csat_pipeline.joblib"
    meta_path = MODELS_DIR / "model_metadata.json"
    predictor = CSATPredictor(model_path)
    meta: Dict[str, Any] = {}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return predictor, meta


@st.cache_data
def load_reports() -> Dict[str, pd.DataFrame]:
    reports: Dict[str, pd.DataFrame] = {}
    for key, fname in [
        ("benchmark", "model_benchmark.csv"),
        ("bootstrap", "bootstrap_ci.csv"),
        ("slices", "slice_analysis.csv"),
        ("shap", "treeshap_top40.csv"),
    ]:
        p = REPORTS_DIR / fname
        if p.exists():
            reports[key] = pd.read_csv(p)
    return reports


@st.cache_data
def load_raw_dataset() -> pd.DataFrame | None:
    if not Path(DATA_PATH).exists():
        return None
    return load_raw_data(DATA_PATH)


@st.cache_data
def load_eda_dataset() -> pd.DataFrame | None:
    raw = load_raw_dataset()
    if raw is None:
        return None
    clean = clean_base_dataframe(raw)
    clean["is_satisfied"] = (clean["CSAT Score"] >= 4).astype(int)
    clean["is_csat1"] = (clean["CSAT Score"] == 1).astype(int)
    return clean


@st.cache_data
def get_sample_batch(sample_n: int, random_state: int = 42) -> pd.DataFrame | None:
    raw = load_raw_dataset()
    if raw is None:
        return None
    return raw.sample(n=min(sample_n, len(raw)), random_state=random_state).reset_index(drop=True)


def compute_single_ticket_shap(
    predictor: CSATPredictor, ticket_df: pd.DataFrame, top_k: int = 10
) -> pd.DataFrame:
    """Compute exact native TreeSHAP drivers for a single ticket (XGBoost or LightGBM)."""
    fe = predictor.pipeline.named_steps["features"]
    wrapper = predictor.pipeline.named_steps["classifier"]
    tree_model = wrapper.estimator if hasattr(wrapper, "estimator") else wrapper
    X_mat = fe.transform(ticket_df)
    feat_names = fe.get_feature_names_out()
    n_feat = len(feat_names)

    model_name = type(tree_model).__name__
    if "XGB" in model_name:
        dmat = xgb.DMatrix(X_mat)
        contribs = np.asarray(tree_model.get_booster().predict(dmat, pred_contribs=True))[0]
    elif "LGBM" in model_name:
        from scipy import sparse as sp

        raw_c = tree_model.predict(X_mat, pred_contrib=True)
        if isinstance(raw_c, list) or (isinstance(raw_c, np.ndarray) and raw_c.dtype == object):
            per_cls = [c.toarray() if sp.issparse(c) else np.asarray(c) for c in list(raw_c)]
            contribs = np.stack(per_cls, axis=1)[0]
        else:
            arr = raw_c.toarray() if sp.issparse(raw_c) else np.asarray(raw_c)
            contribs = arr.reshape(1, 5, n_feat + 1)[0]
    else:
        raise ValueError(f"Unsupported estimator type for TreeSHAP: {model_name}")

    # Dissatisfaction risk shift ~ CSAT=1 contribution minus CSAT=5 contribution
    csat1_contrib = contribs[0, :n_feat]
    csat5_contrib = contribs[4, :n_feat]
    risk_shift = csat1_contrib - csat5_contrib
    df_local = pd.DataFrame(
        {
            "feature": feat_names,
            "risk_push": risk_shift,
            "abs_impact": np.abs(risk_shift),
            "csat1_logodds": csat1_contrib,
            "csat5_logodds": csat5_contrib,
        }
    ).sort_values("abs_impact", ascending=False).head(top_k)
    df_local["direction"] = np.where(
        df_local["risk_push"] >= 0, "Increases Risk (Toward CSAT 1)", "Reduces Risk (Toward CSAT 5)"
    )
    return df_local


# Load core resources safely
try:
    predictor, model_meta = load_predictor()
    reports = load_reports()
    eda_df = load_eda_dataset()
except Exception as exc:
    st.error(f"Startup error loading model or reports: {exc}")
    st.stop()

# Option vocabularies derived from dataset (with safe defaults if CSV omitted)
if eda_df is not None:
    CHANNELS = sorted(eda_df["channel_name"].unique().tolist())
    CATEGORIES = sorted(eda_df["category"].unique().tolist())
    SUBCATS_BY_CAT = (
        eda_df.groupby("category")["Sub-category"]
        .apply(lambda s: sorted(s.unique().tolist()))
        .to_dict()
    )
    PRODUCT_CATS = sorted(eda_df["Product_category"].unique().tolist())
    MANAGERS = sorted(eda_df["Manager"].unique().tolist())
    SUPERVISORS = sorted(eda_df["Supervisor"].unique().tolist())
    AGENTS = sorted(eda_df["Agent_name"].value_counts().head(100).index.tolist()) + ["Unseen New Agent"]
    CITIES = ["Missing"] + sorted(
        [c for c in eda_df["Customer_City"].value_counts().head(60).index.tolist() if c != "Missing"]
    )
else:
    CHANNELS = ["Inbound", "Outcall", "Email"]
    CATEGORIES = ["Returns", "Order Related", "Product Queries", "Cancellation", "Refund Related"]
    SUBCATS_BY_CAT = {c: ["General Enquiry"] for c in CATEGORIES}
    PRODUCT_CATS = ["Missing", "Electronics", "LifeStyle", "Mobile", "Furniture", "Home Appliences"]
    MANAGERS = ["Emily Chen", "John Smith", "Michael Lee", "Jennifer Nguyen", "William Kim", "Olivia Tan"]
    SUPERVISORS = ["Dylan Kim", "Mason Gupta", "Olivia Wang", "Jackson Park"]
    AGENTS = ["Vicki Collins", "Richard Buchanan", "Duane Norman", "Unseen New Agent"]
    CITIES = ["Missing", "HYDERABAD", "NEW DELHI", "PUNE", "MUMBAI", "BANGALORE", "JAIPUR"]

TENURES = ["On Job Training", "0-30", "31-60", "61-90", ">90"]
SHIFTS = ["Morning", "Evening", "Afternoon", "Split", "Night"]

# ---------------------------------------------------------------------------
# 5. Brand Header & Theme Toggle
# ---------------------------------------------------------------------------
head_left, head_right = st.columns([8.5, 1.5])
with head_left:
    st.markdown(
        """
        <div class="brand-wrap">
            <div class="brand-logo">FK</div>
            <span class="brand-name">Flipkart CSAT Intelligence</span>
        </div>
        <div class="brand-sub">
            Multi-Class Customer Satisfaction Predictor · Negation-Aware NLP · Native TreeSHAP Triage
        </div>
        """,
        unsafe_allow_html=True,
    )
with head_right:
    theme_label = "☀️ Light" if IS_DARK else "🌙 Dark"
    st.button(theme_label, on_click=toggle_theme, width="stretch")

# ---------------------------------------------------------------------------
# 6. Navigation Tabs
# ---------------------------------------------------------------------------
tab_predict, tab_batch, tab_eda, tab_model = st.tabs(
    [
        "Live Ticket Predictor",
        "Batch Scoring & Triage",
        "EDA & Operational Insights",
        "Model Benchmark & TreeSHAP",
    ]
)

# ===========================================================================
# TAB 1: LIVE SINGLE-TICKET PREDICTOR + REAL-TIME TREESHAP EXPLAINABILITY
# ===========================================================================
with tab_predict:
    # Preset scenario buttons for instant demo testing
    PRESETS = {
        "happy": {
            "channel": "Outcall",
            "category": "Returns",
            "subcat": "Return request",
            "prod_cat": "LifeStyle",
            "price": 799.0,
            "resp_min": 3,
            "order_days": 5,
            "city": "JAIPUR",
            "tenure": "61-90",
            "shift": "Split",
            "manager": "Emily Chen",
            "supervisor": "Dylan Kim",
            "agent": "Vicki Collins",
            "remarks": "Very good and quick support, thank you!",
        },
        "angry": {
            "channel": "Email",
            "category": "Cancellation",
            "subcat": "Seller Cancelled Order",
            "prod_cat": "Mobile",
            "price": 24999.0,
            "resp_min": 570,
            "order_days": 11,
            "city": "PUNE",
            "tenure": "On Job Training",
            "shift": "Morning",
            "manager": "Olivia Tan",
            "supervisor": "Olivia Wang",
            "agent": "Unseen New Agent",
            "remarks": "Not resolved at all, worst pathetic delay on my mobile order!",
        },
        "presurvey": {
            "channel": "Inbound",
            "category": "Order Related",
            "subcat": "Installation/demo",
            "prod_cat": "Home Appliences",
            "price": 18500.0,
            "resp_min": 180,
            "order_days": 7,
            "city": "HYDERABAD",
            "tenure": "On Job Training",
            "shift": "Morning",
            "manager": "William Kim",
            "supervisor": "Jackson Park",
            "agent": "Duane Norman",
            "remarks": "",
        },
    }

    def _apply_preset(preset_key: str) -> None:
        p = PRESETS[preset_key]
        st.session_state["active_preset"] = preset_key
        st.session_state["w_channel"] = p["channel"] if p["channel"] in CHANNELS else CHANNELS[0]
        st.session_state["w_category"] = p["category"] if p["category"] in CATEGORIES else CATEGORIES[0]
        subs = SUBCATS_BY_CAT.get(st.session_state["w_category"], ["General Enquiry"])
        st.session_state["w_subcat"] = p["subcat"] if p["subcat"] in subs else subs[0]
        st.session_state["w_prod_cat"] = p["prod_cat"] if p["prod_cat"] in PRODUCT_CATS else PRODUCT_CATS[0]
        st.session_state["w_price"] = float(p["price"])
        st.session_state["w_resp_min"] = int(p["resp_min"])
        st.session_state["w_order_days"] = int(p["order_days"])
        st.session_state["w_city"] = p["city"] if p["city"] in CITIES else CITIES[0]
        st.session_state["w_tenure"] = p["tenure"] if p["tenure"] in TENURES else TENURES[0]
        st.session_state["w_shift"] = p["shift"] if p["shift"] in SHIFTS else SHIFTS[0]
        st.session_state["w_manager"] = p["manager"] if p["manager"] in MANAGERS else MANAGERS[0]
        st.session_state["w_sup"] = p["supervisor"] if p["supervisor"] in SUPERVISORS else SUPERVISORS[0]
        st.session_state["w_agent"] = p["agent"] if p["agent"] in AGENTS else AGENTS[0]
        st.session_state["w_remarks"] = str(p["remarks"])

    if "w_channel" not in st.session_state:
        _apply_preset("angry")

    p_col1, p_col2, p_col3, p_col4 = st.columns([1.4, 1.4, 1.6, 5.6])
    with p_col1:
        st.button(
            "Load High-Risk Angry Email",
            key="btn_preset_angry",
            on_click=_apply_preset,
            args=("angry",),
            width="stretch",
        )
    with p_col2:
        st.button(
            "Load Happy Fast Outcall",
            key="btn_preset_happy",
            on_click=_apply_preset,
            args=("happy",),
            width="stretch",
        )
    with p_col3:
        st.button(
            "Load Pre-Survey (No Text)",
            key="btn_preset_presurvey",
            on_click=_apply_preset,
            args=("presurvey",),
            width="stretch",
        )

    col_form, col_result = st.columns([1.08, 1.0])

    with col_form:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.markdown("#### Support Interaction Telemetry")

        r1c1, r1c2, r1c3 = st.columns(3)
        with r1c1:
            channel_val = st.selectbox("Channel", CHANNELS, key="w_channel")
        with r1c2:
            category_val = st.selectbox("Category", CATEGORIES, key="w_category")
        with r1c3:
            avail_subs = SUBCATS_BY_CAT.get(category_val, ["General Enquiry"])
            if st.session_state.get("w_subcat") not in avail_subs:
                st.session_state["w_subcat"] = avail_subs[0]
            subcat_val = st.selectbox("Sub-category", avail_subs, key="w_subcat")

        r2c1, r2c2, r2c3 = st.columns(3)
        with r2c1:
            prod_cat_val = st.selectbox("Product Category", PRODUCT_CATS, key="w_prod_cat")
        with r2c2:
            item_price_val = st.number_input(
                "Item Price (INR)", min_value=0.0, max_value=250000.0, step=250.0, key="w_price"
            )
        with r2c3:
            city_val = st.selectbox("Customer City", CITIES, key="w_city")

        r3c1, r3c2 = st.columns(2)
        with r3c1:
            resp_min_val = st.slider(
                "Response Latency (minutes)", min_value=0, max_value=1440, step=1, key="w_resp_min"
            )
        with r3c2:
            order_days_val = st.slider(
                "Order-to-Issue Age (days)", min_value=0, max_value=60, step=1, key="w_order_days"
            )

        r4c1, r4c2, r4c3 = st.columns(3)
        with r4c1:
            tenure_val = st.selectbox("Agent Tenure", TENURES, key="w_tenure")
        with r4c2:
            shift_val = st.selectbox("Agent Shift", SHIFTS, key="w_shift")
        with r4c3:
            manager_val = st.selectbox("Manager", MANAGERS, key="w_manager")

        r5c1, r5c2 = st.columns(2)
        with r5c1:
            sup_val = st.selectbox("Supervisor", SUPERVISORS, key="w_sup")
        with r5c2:
            agent_val = st.selectbox("Agent Name", AGENTS, key="w_agent")

        remarks_val = st.text_area(
            "Customer Remarks (Leave blank for Pre-Survey Operational Scoring)",
            height=85,
            placeholder="e.g., Not resolved at all, technician never visited...",
            key="w_remarks",
        )
        st.markdown("</div>", unsafe_allow_html=True)

    # Assemble live synthetic record matching raw schema
    issue_dt = datetime(2023, 8, 20, 11, 30)
    responded_dt = issue_dt + timedelta(minutes=int(resp_min_val))
    order_dt = issue_dt - timedelta(days=int(order_days_val))
    has_order_meta = prod_cat_val != "Missing" or item_price_val > 0

    ticket_dict = {
        "Unique id": "live-ui-ticket",
        "channel_name": channel_val,
        "category": category_val,
        "Sub-category": subcat_val,
        "Customer Remarks": remarks_val.strip() if remarks_val.strip() else np.nan,
        "Order_id": "live-order-1" if has_order_meta else np.nan,
        "order_date_time": order_dt.strftime("%d/%m/%Y %H:%M") if has_order_meta else np.nan,
        "Issue_reported at": issue_dt.strftime("%d/%m/%Y %H:%M"),
        "issue_responded": responded_dt.strftime("%d/%m/%Y %H:%M"),
        "Survey_response_Date": responded_dt.strftime("%d-%b-%y"),
        "Customer_City": np.nan if city_val == "Missing" else city_val,
        "Product_category": np.nan if prod_cat_val == "Missing" else prod_cat_val,
        "Item_price": item_price_val if has_order_meta else np.nan,
        "connected_handling_time": np.nan,
        "Agent_name": agent_val,
        "Supervisor": sup_val,
        "Manager": manager_val,
        "Tenure Bucket": tenure_val,
        "Agent Shift": shift_val,
    }
    ticket_df = pd.DataFrame([ticket_dict])
    pred_res = predictor.predict_df(ticket_df).iloc[0]
    local_shap = compute_single_ticket_shap(predictor, ticket_df, top_k=10)
    nlp_meta = extract_text_meta_features(ticket_df["Customer Remarks"]).iloc[0]

    with col_result:
        pred_score = int(pred_res["predicted_csat"])
        exp_csat = float(pred_res.get("expected_csat", pred_score))
        dissat_pct = float(pred_res["dissatisfaction_risk_prob"]) * 100.0
        severe_pct = float(pred_res["severe_risk_prob"]) * 100.0
        action_tier = str(pred_res["recommended_action"])

        k1, k2, k3 = st.columns(3)
        with k1:
            metric_card(
                "Predicted CSAT",
                f"{pred_score} / 5",
                delta=f"{'Satisfied' if pred_score >= 4 else 'At Risk'} · E[CSAT] {exp_csat:.2f}",
                delta_type="up" if pred_score >= 4 else "down",
            )
        with k2:
            metric_card(
                "Dissatisfaction Risk",
                f"{dissat_pct:.1f}%",
                delta="P(CSAT <= 3)",
                delta_type="down" if dissat_pct >= 50 else ("warn" if dissat_pct >= 30 else "up"),
            )
        with k3:
            metric_card(
                "Severe Risk (1-2★)",
                f"{severe_pct:.1f}%",
                delta="P(CSAT <= 2)",
                delta_type="down" if severe_pct >= 40 else "neutral",
            )

        st.markdown(
            f"""
            <div class="panel-card" style="margin-top:0.5rem; display:flex; justify-content:space-between; align-items:center;">
                <div>
                    <div style="font-size:0.78rem; color:var(--text-muted); font-weight:500;">AUTOMATED TRIAGE DECISION</div>
                    <div style="font-size:0.95rem; font-weight:600; margin-top:0.15rem;">
                        {"Immediate senior Outcall retention escalation recommended" if action_tier=="HIGH_RISK_ESCALATE" else ("Proactive quality callback queued within SLA" if action_tier=="MEDIUM_RISK_CALLBACK" else "Standard automated survey resolution")}
                    </div>
                </div>
                <div>{risk_badge_html(action_tier)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Class Probability Distribution Chart
        prob_df = pd.DataFrame(
            {
                "CSAT": [f"CSAT {i}" for i in range(1, 6)],
                "Probability": [float(pred_res[f"prob_csat_{i}"]) * 100 for i in range(1, 6)],
                "Color": ["#dc2626", "#f59e0b", "#eab308", "#22c55e", "#2563eb"],
            }
        )
        prob_chart = (
            alt.Chart(prob_df)
            .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
            .encode(
                x=alt.X("CSAT:N", sort=[f"CSAT {i}" for i in range(1, 6)], title=None),
                y=alt.Y("Probability:Q", title="Class Probability (%)", scale=alt.Scale(domain=[0, 100])),
                color=alt.Color("Color:N", scale=None, legend=None),
                tooltip=[alt.Tooltip("CSAT:N"), alt.Tooltip("Probability:Q", format=".2f", title="Prob (%)")],
            )
        )
        render_chart_card(
            "Predicted CSAT Probability Profile (1–5)",
            "Calibrated multiclass probabilities from the XGBoost champion pipeline",
            prob_chart,
            height=205,
        )

        # Live Local TreeSHAP Explanation Chart
        shap_chart = (
            alt.Chart(local_shap)
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
            .encode(
                y=alt.Y("feature:N", sort=alt.SortField("abs_impact", order="descending"), title=None),
                x=alt.X("risk_push:Q", title="CSAT=1 vs CSAT=5 Log-Odds Push (+ = Higher Risk)"),
                color=alt.condition(
                    alt.datum.risk_push > 0, alt.value("#dc2626"), alt.value("#16a34a")
                ),
                tooltip=[
                    alt.Tooltip("feature:N", title="Feature"),
                    alt.Tooltip("risk_push:Q", format="+.4f", title="Risk Shift"),
                    alt.Tooltip("direction:N", title="Effect"),
                ],
            )
        )
        render_chart_card(
            "Live Local TreeSHAP Attribution (This Ticket)",
            "Exact per-feature contribution pushing this specific interaction toward CSAT 1 vs CSAT 5",
            shap_chart,
            height=230,
        )

        # NLP Diagnostics Strip
        cleaned_preview = preprocess_remark(remarks_val) if remarks_val.strip() else "(empty — pre-survey mode)"
        st.markdown(
            f"""
            <div class="panel-card">
                <div style="font-size:0.78rem; color:var(--text-muted); font-weight:600; margin-bottom:0.35rem;">NEGATION-AWARE NLP SIGNAL TRACE</div>
                <div style="font-size:0.82rem; margin-bottom:0.4rem;">
                    <b>Normalized Tokens:</b> <span class="code-chip">{html.escape(cleaned_preview)}</span>
                </div>
                <div class="mono" style="color:var(--text-muted);">
                    Polarity: <b>{nlp_meta['lex_polarity_score']:+.3f}</b> &nbsp;|&nbsp;
                    Pos Words: <b>{int(nlp_meta['lex_pos_count'])}</b> &nbsp;|&nbsp;
                    Neg Words: <b>{int(nlp_meta['lex_neg_count'])}</b> &nbsp;|&nbsp;
                    Negations: <b>{int(nlp_meta['lex_negation_count'])}</b> &nbsp;|&nbsp;
                    Char Len: <b>{int(nlp_meta['remarks_char_len'])}</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ===========================================================================
# TAB 2: BATCH SCORING & RETENTION TRIAGE QUEUE
# ===========================================================================
with tab_batch:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.markdown("#### Upload Support Ticket Batch or Run Sample Dataset Scoring")
    b_col1, b_col2 = st.columns([2.2, 1.0])
    with b_col1:
        uploaded = st.file_uploader("Upload CSV (Customer_support_data schema)", type=["csv"])
    with b_col2:
        sample_n = st.selectbox("Sample Size (if using local dataset)", [250, 500, 1000], index=0)
    st.markdown("</div>", unsafe_allow_html=True)

    batch_df: pd.DataFrame | None = None
    if uploaded is not None:
        try:
            batch_df = pd.read_csv(uploaded, low_memory=False)
        except Exception as err:
            st.error(f"Could not parse uploaded CSV: {err}")
    elif eda_df is not None:
        batch_df = get_sample_batch(sample_n)

    if batch_df is not None:
        try:
            with st.spinner(f"Scoring {len(batch_df):,} support interactions..."):
                scored = predictor.predict_df(batch_df)
                combined = pd.concat([batch_df.reset_index(drop=True), scored.reset_index(drop=True)], axis=1)

            high_n = int((combined["recommended_action"] == "HIGH_RISK_ESCALATE").sum())
            med_n = int((combined["recommended_action"] == "MEDIUM_RISK_CALLBACK").sum())
            pred_sat_rate = float((combined["predicted_csat"] >= 4).mean() * 100)
            mean_risk = float(combined["dissatisfaction_risk_prob"].mean() * 100)

            bk1, bk2, bk3, bk4 = st.columns(4)
            with bk1:
                metric_card("Tickets Scored", f"{len(combined):,}", delta="Batch complete", delta_type="up")
            with bk2:
                metric_card("High-Risk Escalations", f"{high_n:,}", delta=f"{high_n/len(combined)*100:.1f}% (>=60% risk)", delta_type="down")
            with bk3:
                metric_card("Medium Callback Queue", f"{med_n:,}", delta=f"{med_n/len(combined)*100:.1f}% (35-60% risk)", delta_type="warn")
            with bk4:
                metric_card("Predicted CSAT 4-5 Rate", f"{pred_sat_rate:.1f}%", delta=f"Avg Risk: {mean_risk:.1f}%", delta_type="neutral")

            bc1, bc2 = st.columns(2)
            with bc1:
                hist_chart = (
                    alt.Chart(combined)
                    .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3, color="#2563eb")
                    .encode(
                        x=alt.X("dissatisfaction_risk_prob:Q", bin=alt.Bin(maxbins=20), title="Dissatisfaction Risk Probability"),
                        y=alt.Y("count():Q", title="Ticket Count"),
                        tooltip=[alt.Tooltip("count():Q", title="Tickets")],
                    )
                )
                render_chart_card(
                    "Dissatisfaction Risk Score Distribution",
                    "Bimodal risk separation between low-risk satisfied interactions and high-risk escalations",
                    hist_chart,
                    height=260,
                )
            with bc2:
                cat_tmp = combined.copy()
                cat_tmp["category"] = cat_tmp["category"].astype("string").fillna("Missing").str.strip()
                cat_risk = (
                    cat_tmp.groupby("category", as_index=False)
                    .agg(tickets=("dissatisfaction_risk_prob", "count"), mean_risk=("dissatisfaction_risk_prob", "mean"))
                    .sort_values("mean_risk", ascending=False)
                )
                cat_chart = (
                    alt.Chart(cat_risk)
                    .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color="#dc2626")
                    .encode(
                        y=alt.Y("category:N", sort="-x", title=None),
                        x=alt.X("mean_risk:Q", title="Mean Predicted Dissatisfaction Risk", axis=alt.Axis(format="%")),
                        tooltip=["category:N", "tickets:Q", alt.Tooltip("mean_risk:Q", format=".1%")],
                    )
                )
                render_chart_card(
                    "Predicted Dissatisfaction Risk by Category",
                    "Categories ranked by average predicted P(CSAT <= 3)",
                    cat_chart,
                    height=260,
                )

            # Filterable HTML Triage Queue Table
            combined["_ch_norm"] = combined["channel_name"].astype("string").fillna("Missing").str.strip().astype(str)
            avail_channels = sorted(combined["_ch_norm"].unique().tolist())
            f1, f2, f3 = st.columns([1.2, 1.2, 1.0])
            with f1:
                tier_filter = st.multiselect(
                    "Filter Action Tier",
                    ["HIGH_RISK_ESCALATE", "MEDIUM_RISK_CALLBACK", "LOW_RISK_STANDARD"],
                    default=["HIGH_RISK_ESCALATE", "MEDIUM_RISK_CALLBACK"],
                )
            with f2:
                ch_filter = st.multiselect("Filter Channel", avail_channels, default=avail_channels)
            with f3:
                export_df = combined.drop(columns=["_ch_norm"], errors="ignore")
                csv_bytes = export_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download Full Scored CSV",
                    data=csv_bytes,
                    file_name="flipkart_csat_predictions.csv",
                    mime="text/csv",
                    width="stretch",
                )

            view_df = combined[
                combined["recommended_action"].isin(tier_filter) & combined["_ch_norm"].isin(ch_filter)
            ].sort_values("dissatisfaction_risk_prob", ascending=False).head(25)

            rows_html = ""
            for r_idx, (_, row) in enumerate(view_df.iterrows(), start=1):
                rem_raw = "" if pd.isna(row.get("Customer Remarks")) else str(row.get("Customer Remarks"))
                rem_short = (rem_raw[:70] + "…") if len(rem_raw) > 70 else (rem_raw or "—")
                uid_raw = row.get("Unique id")
                uid_disp = f"row-{r_idx}" if pd.isna(uid_raw) or not str(uid_raw).strip() else str(uid_raw).strip()[:12] + "…"
                rows_html += (
                    "<tr>"
                    f"<td class='mono'>{html.escape(uid_disp)}</td>"
                    f"<td>{html.escape(str(row.get('_ch_norm', 'Missing')))}</td>"
                    f"<td>{html.escape(str(row.get('category', 'Missing')))}</td>"
                    f"<td>{html.escape(str(row.get('Sub-category', 'Missing')))}</td>"
                    f"<td>{html.escape(rem_short)}</td>"
                    f"<td class='mono'><b>{int(row['predicted_csat'])}</b></td>"
                    f"<td class='mono'>{float(row['dissatisfaction_risk_prob'])*100:.1f}%</td>"
                    f"<td>{risk_badge_html(str(row['recommended_action']))}</td>"
                    "</tr>"
                )

            st.markdown(
                f"""
                <div class="panel-card">
                    <div class="chart-title">Priority Retention Triage Queue (Top {len(view_df)} Matching Tickets)</div>
                    <div class="chart-subtitle">Sorted by descending dissatisfaction probability P(CSAT <= 3)</div>
                    <div class="table-scroll">
                        <table class="data-table">
                            <thead>
                                <tr>
                                    <th>Ticket ID</th><th>Channel</th><th>Category</th><th>Sub-category</th>
                                    <th>Customer Remarks</th><th>Pred CSAT</th><th>Risk %</th><th>Action</th>
                                </tr>
                            </thead>
                            <tbody>{rows_html or '<tr><td colspan="8">No rows match the selected filters.</td></tr>'}</tbody>
                        </table>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        except ValueError as err:
            st.warning(f"Schema validation error in batch input: {err}")
        except Exception as err:
            st.error(f"Batch scoring failed: {err}")

# ===========================================================================
# TAB 3: EDA & OPERATIONAL INSIGHTS (85,907 INTERACTIONS)
# ===========================================================================
with tab_eda:
    if eda_df is None:
        st.info("Place `Customer_support_data.csv` in the project root to view interactive historical EDA.")
    else:
        ef1, ef2 = st.columns(2)
        with ef1:
            eda_ch = st.multiselect("Filter Support Channel", CHANNELS, default=CHANNELS, key="eda_ch")
        with ef2:
            eda_ten = st.multiselect("Filter Tenure Bucket", TENURES, default=TENURES, key="eda_ten")

        fdf = eda_df[eda_df["channel_name"].isin(eda_ch) & eda_df["Tenure Bucket"].isin(eda_ten)]
        if len(fdf) == 0:
            st.warning("No interactions match the current filters.")
        else:
            ek1, ek2, ek3, ek4 = st.columns(4)
            with ek1:
                metric_card("Total Interactions", f"{len(fdf):,}", delta="Aug 01–31, 2023", delta_type="neutral")
            with ek2:
                metric_card("Mean CSAT Score", f"{fdf['CSAT Score'].mean():.3f}", delta="Scale 1.0–5.0", delta_type="up")
            with ek3:
                sat_p = fdf["is_satisfied"].mean() * 100
                sat_delta_type = "up" if sat_p >= 85 else ("warn" if sat_p >= 80 else "down")
                metric_card("Satisfaction Rate (4–5★)", f"{sat_p:.2f}%", delta="Target >= 85%", delta_type=sat_delta_type)
            with ek4:
                c1_p = fdf["is_csat1"].mean() * 100
                metric_card("Severe 1-Star Rate", f"{c1_p:.2f}%", delta=f"{int(fdf['is_csat1'].sum()):,} tickets", delta_type="down")

            ec1, ec2 = st.columns(2)
            with ec1:
                rt_sub = fdf[fdf["response_time_minutes"].notna()].copy()
                rt_sub["SLA Tier"] = pd.cut(
                    rt_sub["response_time_minutes"],
                    bins=[-0.1, 5, 15, 60, 240, 1e9],
                    labels=["<=5m", "5-15m", "15-60m", "1-4h", ">4h"],
                ).astype(str)
                sla_agg = (
                    rt_sub.groupby("SLA Tier", as_index=False)
                    .agg(tickets=("CSAT Score", "count"), mean_csat=("CSAT Score", "mean"), sat_rate=("is_satisfied", "mean"))
                )
                sla_order = ["<=5m", "5-15m", "15-60m", "1-4h", ">4h"]
                sla_chart = (
                    alt.Chart(sla_agg)
                    .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                    .encode(
                        x=alt.X("SLA Tier:N", sort=sla_order, title="Response Latency Bucket"),
                        y=alt.Y("mean_csat:Q", title="Mean CSAT Score", scale=alt.Scale(domain=[3.0, 4.7])),
                        color=alt.Color("mean_csat:Q", scale=alt.Scale(scheme="redyellowgreen"), legend=None),
                        tooltip=[
                            "SLA Tier:N",
                            alt.Tooltip("tickets:Q", format=","),
                            alt.Tooltip("mean_csat:Q", format=".2f", title="Mean CSAT"),
                            alt.Tooltip("sat_rate:Q", format=".1%", title="Satisfied %"),
                        ],
                    )
                )
                render_chart_card(
                    "Response Time SLA Cliff",
                    "CSAT drops monotonically once initial response exceeds 5–15 minutes",
                    sla_chart,
                    height=275,
                )

            with ec2:
                top_cats = fdf["category"].value_counts().head(6).index.tolist()
                cc_agg = (
                    fdf[fdf["category"].isin(top_cats)]
                    .groupby(["category", "channel_name"], as_index=False)
                    .agg(mean_csat=("CSAT Score", "mean"), tickets=("CSAT Score", "count"))
                )
                hm_chart = (
                    alt.Chart(cc_agg)
                    .mark_rect(cornerRadius=4)
                    .encode(
                        x=alt.X("channel_name:N", title="Channel"),
                        y=alt.Y("category:N", title=None),
                        color=alt.Color("mean_csat:Q", scale=alt.Scale(scheme="redyellowgreen", domain=[3.1, 4.45]), title="Mean CSAT"),
                        tooltip=["category:N", "channel_name:N", alt.Tooltip("mean_csat:Q", format=".3f"), alt.Tooltip("tickets:Q", format=",")],
                    )
                )
                render_chart_card(
                    "Channel × Top Category CSAT Heatmap",
                    "Email + Product Queries exhibits the sharpest channel-category friction (3.10 CSAT)",
                    hm_chart,
                    height=275,
                )

            ec3, ec4 = st.columns(2)
            with ec3:
                daily_agg = (
                    fdf.groupby("survey_dt", as_index=False)
                    .agg(tickets=("CSAT Score", "count"), mean_csat=("CSAT Score", "mean"))
                    .sort_values("survey_dt")
                )
                daily_agg["date_label"] = pd.to_datetime(daily_agg["survey_dt"]).dt.strftime("%b %d, %Y")
                daily_chart = (
                    alt.Chart(daily_agg)
                    .mark_line(point=True, color="#2563eb", strokeWidth=2.5)
                    .encode(
                        x=alt.X("survey_dt:T", title="Survey Date (Aug 2023)", axis=alt.Axis(format="%b %d")),
                        y=alt.Y("mean_csat:Q", title="Daily Mean CSAT", scale=alt.Scale(domain=[4.0, 4.45])),
                        tooltip=["date_label:N", alt.Tooltip("tickets:Q", format=","), alt.Tooltip("mean_csat:Q", format=".3f")],
                    )
                )
                render_chart_card(
                    "Daily CSAT Trend (August 2023)",
                    "Satisfaction improves across the final week of August (4.16–4.20 to 4.31–4.36)",
                    daily_chart,
                    height=265,
                )

            with ec4:
                sub_agg = (
                    fdf.groupby("Sub-category", as_index=False)
                    .agg(tickets=("CSAT Score", "count"), mean_csat=("CSAT Score", "mean"), csat1_rate=("is_csat1", "mean"))
                )
                worst_subs = sub_agg[sub_agg["tickets"] >= 100].sort_values("mean_csat", ascending=True).head(10)
                sub_chart = (
                    alt.Chart(worst_subs)
                    .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color="#dc2626")
                    .encode(
                        y=alt.Y("Sub-category:N", sort="x", title=None),
                        x=alt.X("mean_csat:Q", title="Mean CSAT Score", scale=alt.Scale(domain=[3.0, 4.5])),
                        tooltip=[
                            "Sub-category:N",
                            alt.Tooltip("tickets:Q", format=","),
                            alt.Tooltip("mean_csat:Q", format=".2f"),
                            alt.Tooltip("csat1_rate:Q", format=".1%", title="1-Star %"),
                        ],
                    )
                )
                render_chart_card(
                    "Bottom 10 Sub-Categories (Volume >= 100)",
                    "Technician Visit, Seller Cancelled Order, and Installation/demo lead dissatisfaction",
                    sub_chart,
                    height=265,
                )

# ===========================================================================
# TAB 4: MODEL BENCHMARK, BOOTSTRAP CIs, SLICES & TREESHAP
# ===========================================================================
with tab_model:
    bench_df = reports.get("benchmark")
    boot_df = reports.get("bootstrap")
    slice_df = reports.get("slices")
    shap_df = reports.get("shap")

    champ_name = str(model_meta.get("best_model_name", "XGBoost Champion"))
    test_met = model_meta.get("test_metrics", {})
    roc_val = float(test_met.get("dissat_roc_auc", 0.0))
    pr_val = float(test_met.get("dissat_pr_auc", 0.0))
    qwk_val = float(test_met.get("quadratic_kappa", 0.0))
    acc_val = float(test_met.get("accuracy", 0.0))
    ll_val = float(test_met.get("log_loss", 0.0))
    brier_val = float(test_met.get("dissat_brier_score", 0.0))
    test_n = int(model_meta.get("test_rows", 17182))

    roc_ci_delta = "Held-out test ROC-AUC"
    if boot_df is not None and not boot_df.empty:
        b_col = "metric" if "metric" in boot_df.columns else boot_df.columns[0]
        roc_rows = boot_df[boot_df[b_col].astype(str) == "dissat_roc_auc"]
        if not roc_rows.empty:
            r0 = roc_rows.iloc[0]
            lo = r0.get("ci_lower_95", r0.get("ci_low_95"))
            hi = r0.get("ci_upper_95", r0.get("ci_high_95"))
            if pd.notna(lo) and pd.notna(hi):
                roc_ci_delta = f"95% CI [{float(lo):.4f}, {float(hi):.4f}]"

    ops_auc_str = ""
    if bench_df is not None:
        ops_match = bench_df[bench_df["model"].str.contains("Operational-Only", na=False)]
        if not ops_match.empty:
            ops_auc_str = f" | Ops-Only AUC: {float(ops_match.iloc[0]['dissat_roc_auc']):.4f}"

    cal_label = (
        f"Calibrated (alpha={float(model_meta.get('decision_prior_alpha', 0.0)):.2f})"
        if model_meta.get("calibration_method") == "oof_multinomial_logistic_matrix"
        else "Standard Weighting"
    )

    mk1, mk2, mk3, mk4 = st.columns(4)
    with mk1:
        metric_card("Champion Model", champ_name, delta=cal_label, delta_type="up")
    with mk2:
        metric_card("Dissat ROC-AUC", f"{roc_val:.4f}", delta=roc_ci_delta, delta_type="up")
    with mk3:
        metric_card("Calibration Loss", f"{ll_val:.4f}", delta=f"Brier: {brier_val:.4f} | PR-AUC: {pr_val:.4f}", delta_type="up")
    with mk4:
        metric_card("Quadratic Kappa", f"{qwk_val:.4f}", delta=f"Acc: {acc_val*100:.2f}%{ops_auc_str}", delta_type="up")

    mc1, mc2 = st.columns(2)
    with mc1:
        if bench_df is not None:
            key_models = [
                "Naive Majority Baseline",
                "Logistic Regression (Default)",
                "Random Forest (Tuned + Balanced Subsample)",
                "LightGBM (CV Tuned + Sqrt-Balanced)",
                "XGBoost (Tuned + Sqrt-Balanced)",
                "XGBoost (Tuned + Matrix Calibrated)",
                "LightGBM (Operational-Only Pre-Survey Ablation)",
                "LightGBM (Temporal Split Aug 25-31)",
            ]
            b_sub = bench_df[bench_df["model"].isin(key_models)].melt(
                id_vars=["model"],
                value_vars=["dissat_roc_auc", "dissat_pr_auc", "quadratic_kappa"],
                var_name="Metric",
                value_name="Score",
            )
            bench_chart = (
                alt.Chart(b_sub)
                .mark_bar(cornerRadiusTopRight=3, cornerRadiusBottomRight=3)
                .encode(
                    y=alt.Y("model:N", sort=key_models, title=None),
                    x=alt.X("Score:Q", scale=alt.Scale(domain=[0, 0.9])),
                    color=alt.Color("Metric:N", scale=alt.Scale(range=["#2563eb", "#16a34a", "#f59e0b"])),
                    yOffset="Metric:N",
                    tooltip=["model:N", "Metric:N", alt.Tooltip("Score:Q", format=".4f")],
                )
            )
            render_chart_card(
                "Model Paradigm, Calibration, Ablation & Temporal Benchmark",
                "Comparing linear, bagging, GBDT, calibrated XGBoost, pre-survey, and temporal holdout",
                bench_chart,
                height=340,
            )

    with mc2:
        if shap_df is not None:
            top15_shap = shap_df.head(15).copy()
            shap_bar = (
                alt.Chart(top15_shap)
                .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color="#2563eb")
                .encode(
                    y=alt.Y("feature:N", sort="-x", title=None),
                    x=alt.X("mean_abs_shap:Q", title="Mean |TreeSHAP| Log-Odds Contribution"),
                    tooltip=[
                        "feature:N",
                        alt.Tooltip("mean_abs_shap:Q", format=".4f", title="Global Mean |SHAP|"),
                        alt.Tooltip("shap_csat_1:Q", format=".4f", title="CSAT=1 Impact"),
                        alt.Tooltip("shap_csat_5:Q", format=".4f", title="CSAT=5 Impact"),
                    ],
                )
            )
            render_chart_card(
                "Top 15 Native TreeSHAP Global Drivers",
                "Lexical polarity, response latency, sub-category, agent history, and remark length dominate",
                shap_bar,
                height=340,
            )

    if bench_df is not None:
        bench_rows = ""
        for _, r in bench_df.iterrows():
            is_champ = str(r["model"]) == champ_name
            badge = '<span class="badge badge-blue">CHAMPION</span>' if is_champ else ""
            brier_cell = f"{r['dissat_brier_score']:.4f}" if "dissat_brier_score" in r and pd.notna(r["dissat_brier_score"]) else "—"
            bench_rows += (
                "<tr>"
                f"<td><b>{html.escape(str(r['model']))}</b> {badge}</td>"
                f"<td class='mono'>{r['accuracy']:.4f}</td>"
                f"<td class='mono'>{r['balanced_accuracy']:.4f}</td>"
                f"<td class='mono'>{r['macro_f1']:.4f}</td>"
                f"<td class='mono'>{r['quadratic_kappa']:.4f}</td>"
                f"<td class='mono'>{r['log_loss']:.4f}</td>"
                f"<td class='mono'>{brier_cell}</td>"
                f"<td class='mono'><b>{r['dissat_roc_auc']:.4f}</b></td>"
                f"<td class='mono'>{r['dissat_pr_auc']:.4f}</td>"
                "</tr>"
            )
        st.markdown(
            f"""
            <div class="panel-card">
                <div class="chart-title">Complete Model Evaluation Matrix (Test Set N = {test_n:,})</div>
                <div class="chart-subtitle">Evaluated across identical fixed stratified split plus chronological holdout</div>
                <div class="table-scroll">
                    <table class="data-table">
                        <thead>
                            <tr>
                                <th>Model</th><th>Accuracy</th><th>Bal Acc</th><th>Macro F1</th>
                                <th>Quad Kappa</th><th>LogLoss</th><th>Brier</th><th>Dissat ROC-AUC</th><th>Dissat PR-AUC</th>
                            </tr>
                        </thead>
                        <tbody>{bench_rows}</tbody>
                    </table>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if boot_df is not None and not boot_df.empty:
        boot_tbl = boot_df.copy()
        metric_col = "metric" if "metric" in boot_tbl.columns else boot_tbl.columns[0]
        boot_rows = ""
        for _, r in boot_tbl.iterrows():
            est = r.get("mean", r.get("estimate", 0.0))
            std_v = r.get("std", 0.0)
            lo = r.get("ci_lower_95", r.get("ci_low_95", 0.0))
            hi = r.get("ci_upper_95", r.get("ci_high_95", 0.0))
            boot_rows += (
                "<tr>"
                f"<td><b>{html.escape(str(r[metric_col]))}</b></td>"
                f"<td class='mono'>{float(est):.4f}</td>"
                f"<td class='mono'>{float(std_v):.4f}</td>"
                f"<td class='mono'>{float(lo):.4f}</td>"
                f"<td class='mono'>{float(hi):.4f}</td>"
                "</tr>"
            )
        st.markdown(
            f"""
            <div class="panel-card">
                <div class="chart-title">Bootstrap 95% Confidence Intervals ({html.escape(champ_name)})</div>
                <div class="chart-subtitle">Non-parametric stratified test-set resampling uncertainty bounds (300 iterations)</div>
                <div class="table-scroll">
                    <table class="data-table">
                        <thead>
                            <tr><th>Metric</th><th>Mean</th><th>Std</th><th>95% CI Lower</th><th>95% CI Upper</th></tr>
                        </thead>
                        <tbody>{boot_rows}</tbody>
                    </table>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if slice_df is not None:
        s_rows = ""
        for _, r in slice_df.head(14).iterrows():
            s_rows += (
                "<tr>"
                f"<td>{html.escape(str(r['slice_feature']))}</td>"
                f"<td><b>{html.escape(str(r['slice_value']))}</b></td>"
                f"<td class='mono'>{int(r['n_samples']):,}</td>"
                f"<td class='mono'>{float(r['actual_sat_rate'])*100:.1f}%</td>"
                f"<td class='mono'>{float(r['accuracy']):.4f}</td>"
                f"<td class='mono'>{float(r['quadratic_kappa']):.4f}</td>"
                f"<td class='mono'>{float(r['dissat_roc_auc']):.4f}</td>"
                "</tr>"
            )
        st.markdown(
            f"""
            <div class="panel-card">
                <div class="chart-title">Operational Slice Error Analysis ({html.escape(champ_name)})</div>
                <div class="chart-subtitle">Verifying consistent discrimination across support channels, tenure tiers, and categories</div>
                <div class="table-scroll">
                    <table class="data-table">
                        <thead>
                            <tr>
                                <th>Slice Group</th><th>Segment</th><th>Test N</th><th>Actual Sat %</th>
                                <th>Accuracy</th><th>Quad Kappa</th><th>Dissat ROC-AUC</th>
                            </tr>
                        </thead>
                        <tbody>{s_rows}</tbody>
                    </table>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
