"""Lambert Family Mandate | Belgian Tax-Aware Portfolio Simulator (Group BX)."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import engine

# ---------------------------------------------------------------------------
# Page configuration (must be first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Lambert Family Mandate | Tax-Aware Simulator",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Design palette & typography tokens (Swiss/Belgian private bank)
# ---------------------------------------------------------------------------
NAVY = "#0F2537"
EMERALD = "#1B7A5A"
EMERALD_TINT = "#E9F5F0"
EMERALD_TEXT = "#005139"
BRASS = "#B89352"
BRASS_TINT = "#FFF4E3"
BRASS_TEXT = "#7A5B22"
SLATE = "#8C96A5"
STEEL_BLUE = "#6B8CAE"
CRIMSON = "#C43E3E"
CRIMSON_TINT = "#FDECEC"
CRIMSON_TEXT = "#8F1D1D"
NAVY_TINT = "#E8F2FF"
BG_SURFACE = "#F7F8FA"
CARD_BG = "#FFFFFF"
SUBTLE_BG = "#EEF1F7"
BORDER_COLOR = "#E6E9EF"
TEXT_MUTED = "#555F6D"

TOB_OPTIONS: dict[str, float] = {
    "0.12% — EEA Non-Belgian": 0.0012,
    "0.35% — Non-EEA": 0.0035,
    "1.32% — Belgian FSMA-Registered": 0.0132,
}

BASELINE_PARAMS: dict[str, Any] = {
    "eq_pct": 35,
    "band_pct": 5,
    "sw_acc": True,
    "sw_bands": True,
    "sw_smart": True,
    "sw_harvest": False,
    "tob_label": "0.12% — EEA Non-Belgian",
    "cgt_pct": 10,
    "cgt_exemp": 20_000,
    "bill_eur": 40_000,
}

PRESETS: dict[str, dict[str, Any]] = {
    "Prospectus Baseline": dict(BASELINE_PARAMS),
    "Growth Tilt (50/40/10)": {
        **BASELINE_PARAMS,
        "eq_pct": 50,
    },
    "Belgian ETF (1.32% TOB)": {
        **BASELINE_PARAMS,
        "tob_label": "1.32% — Belgian FSMA-Registered",
    },
    "Max Tax Opt (+Harvest)": {
        **BASELINE_PARAMS,
        "sw_harvest": True,
    },
}


# ---------------------------------------------------------------------------
# Session state helpers
# ---------------------------------------------------------------------------
def init_session_state() -> None:
    """Initialize sidebar widget state keys once."""
    for key, val in BASELINE_PARAMS.items():
        if key not in st.session_state:
            st.session_state[key] = val


def apply_preset(preset_name: str) -> None:
    """Apply a named scenario preset to session state."""
    for key, val in PRESETS[preset_name].items():
        st.session_state[key] = val


def current_params() -> dict[str, Any]:
    """Read active parameter values from session state."""
    return {key: st.session_state[key] for key in BASELINE_PARAMS}


def is_baseline(params: dict[str, Any]) -> bool:
    """Check whether active parameters match the Prospectus Baseline exactly."""
    return all(params[k] == v for k, v in BASELINE_PARAMS.items())


def matching_preset(params: dict[str, Any]) -> str | None:
    """Return preset name if active parameters match one of the four presets."""
    for name, cfg in PRESETS.items():
        if all(params[k] == v for k, v in cfg.items()):
            return name
    return None


def _plotly_stretch_kw() -> dict[str, Any]:
    """Return non-deprecated full-width argument for st.plotly_chart."""
    try:
        parts = tuple(int(x) for x in st.__version__.split(".")[:2])
        if parts >= (1, 50):
            return {"width": "stretch"}
    except Exception:
        pass
    return {"use_container_width": True}


# ---------------------------------------------------------------------------
# Secrets & cached API loader
# ---------------------------------------------------------------------------
def _get_fred_api_key() -> str | None:
    """Resolve FRED_API_KEY from Streamlit secrets or env var without error."""
    try:
        secret_val = st.secrets.get("FRED_API_KEY")
        if secret_val:
            return str(secret_val)
    except Exception:
        pass
    return os.getenv("FRED_API_KEY")


@st.cache_data(
    ttl=86400,
    show_spinner="Fetching live Yahoo Finance & FRED market data...",
)
def get_market_data() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Cached wrapper around live Yahoo Finance & FRED data loader."""
    return engine.load_market_data(fred_api_key=_get_fred_api_key())


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def fmt_eur(val: float, signed: bool = False) -> str:
    """Format euro amounts cleanly without decimal noise on KPI cards/tables."""
    if np.isnan(val):
        return "—"
    if signed:
        sign = "+" if val >= 0 else "-"
        return f"{sign}€{abs(val):,.0f}"
    return f"€{val:,.0f}" if val >= 0 else f"-€{abs(val):,.0f}"


def fmt_pct(val: float, signed: bool = False, decimals: int = 2) -> str:
    """Format decimal fraction as percentage string."""
    if np.isnan(val):
        return "—"
    fmt = f"{{:{'+' if signed else ''}.{decimals}%}}"
    return fmt.format(val)


def fmt_num(val: float, decimals: int = 2) -> str:
    """Format ratio metric or em-dash when NaN."""
    if np.isnan(val):
        return "—"
    return f"{val:.{decimals}f}"


# ---------------------------------------------------------------------------
# Custom CSS injection
# ---------------------------------------------------------------------------
def inject_css() -> None:
    """Inject private-wealth typography, card borders, tabs, and sidebar styles."""
    css = """
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap" rel="stylesheet">
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');
  html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #0F2537;
  }
  .stApp {
    background-color: #F7F8FA;
  }
  #MainMenu, footer, [data-testid="stDeployButton"], [data-testid="stDecoration"], [data-testid="stToolbarActions"] {
    visibility: hidden !important;
    display: none !important;
  }
  header[data-testid="stHeader"] {
    background: transparent !important;
    height: 2.2rem !important;
  }
  .block-container {
    padding-top: 1.15rem !important;
    padding-bottom: 2rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
    max-width: 1460px;
  }
  section[data-testid="stSidebar"] {
    background-color: #FFFFFF !important;
    border-right: 1px solid #E6E9EF !important;
    min-width: 300px !important;
    max-width: 315px !important;
  }
  section[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.05rem !important;
  }
  .sb-header {
    padding-bottom: 0.65rem;
    border-bottom: 1px solid #E6E9EF;
    margin-bottom: 0.8rem;
  }
  .sb-brand-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
  }
  .sb-brand {
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    color: #0F2537;
    text-transform: uppercase;
  }
  .sb-dot {
    width: 8px;
    height: 8px;
    border-radius: 9999px;
    background-color: #1B7A5A;
    display: inline-block;
  }
  .sb-subtitle {
    font-size: 0.74rem;
    color: #555F6D;
    margin-top: 0.18rem;
  }
  .sb-section-title {
    font-size: 0.70rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #555F6D;
    margin: 0.7rem 0 0.45rem 0;
  }
  .sb-pill-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: #F7F8FA;
    border: 1px solid #E6E9EF;
    border-radius: 6px;
    padding: 0.34rem 0.6rem;
    font-size: 0.75rem;
    color: #555F6D;
    margin-top: -0.2rem;
    margin-bottom: 0.65rem;
    font-variant-numeric: tabular-nums;
  }
  .sb-pill-val {
    color: #0F2537;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
  }
  .sb-micro {
    font-size: 0.72rem;
    color: #555F6D;
    margin-top: -0.55rem;
    margin-bottom: 0.55rem;
    line-height: 1.3;
  }
  .sb-divider {
    border-top: 1px solid #E6E9EF;
    margin: 0.7rem 0 0.5rem 0;
  }
  section[data-testid="stSidebar"] .stButton > button {
    font-size: 0.72rem !important;
    font-weight: 500 !important;
    padding: 0.36rem 0.42rem !important;
    border-radius: 7px !important;
    line-height: 1.22 !important;
    min-height: 2.65rem !important;
    height: auto !important;
    white-space: normal !important;
    word-break: break-word !important;
  }
  section[data-testid="stSidebar"] .stButton > button p {
    font-size: 0.72rem !important;
    line-height: 1.22 !important;
    white-space: normal !important;
    margin: 0 !important;
  }
  section[data-testid="stSidebar"] .stButton > button[kind="secondary"] {
    background-color: #FFFFFF !important;
    color: #0F2537 !important;
    border: 1px solid #E6E9EF !important;
  }
  section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
    background-color: #EEF1F7 !important;
    border-color: #CFD5E0 !important;
  }
  section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background-color: #0F2537 !important;
    color: #FFFFFF !important;
    border: 1px solid #0F2537 !important;
  }
  .exec-header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-start;
    gap: 0.75rem;
    margin-bottom: 0.85rem;
  }
  h1.exec-title, .exec-title {
    font-family: 'Playfair Display', Georgia, 'Times New Roman', serif !important;
    font-size: 1.85rem !important;
    font-weight: 600 !important;
    line-height: 1.18 !important;
    letter-spacing: -0.02em !important;
    color: #0F2537 !important;
    margin: 0 !important;
    padding: 0 !important;
  }
  .exec-subtitle {
    font-size: 0.84rem;
    color: #555F6D;
    margin-top: 0.25rem;
    font-variant-numeric: tabular-nums;
  }
  .exec-pills {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.5rem;
    padding-top: 0.2rem;
  }
  .status-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.28rem 0.78rem;
    border-radius: 9999px;
    font-size: 0.76rem;
    font-weight: 500;
    white-space: nowrap;
  }
  .pill-emerald {
    background: #E9F5F0;
    color: #005139;
    border: 1px solid rgba(27, 122, 90, 0.22);
  }
  .pill-brass {
    background: #FFF4E3;
    color: #7A5B22;
    border: 1px solid rgba(184, 147, 82, 0.35);
  }
  .pill-muted {
    background: #EEF1F7;
    color: #555F6D;
    border: 1px solid #E6E9EF;
  }
  .dot-emerald {
    width: 7px;
    height: 7px;
    border-radius: 9999px;
    background: #1B7A5A;
    display: inline-block;
  }
  .dot-brass {
    width: 7px;
    height: 7px;
    border-radius: 9999px;
    background: #B89352;
    display: inline-block;
  }
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.85rem;
    margin-bottom: 0.85rem;
  }
  @media (max-width: 1100px) {
    .kpi-grid {
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }
  }
  @media (max-width: 600px) {
    .kpi-grid {
      grid-template-columns: 1fr;
    }
  }
  .kpi-card {
    background: #FFFFFF;
    border: 1px solid #E6E9EF;
    border-radius: 10px;
    padding: 0.95rem 1.05rem;
    box-shadow: 0 1px 3px rgba(15, 37, 55, 0.04);
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 0.45rem;
  }
  .kpi-label {
    font-size: 0.76rem;
    font-weight: 500;
    color: #555F6D;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .kpi-value {
    font-size: 1.55rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: #0F2537;
    line-height: 1.15;
    font-variant-numeric: tabular-nums;
  }
  .kpi-badge {
    display: inline-flex;
    align-items: center;
    padding: 0.16rem 0.5rem;
    border-radius: 5px;
    font-size: 0.72rem;
    font-weight: 500;
    font-variant-numeric: tabular-nums;
    width: fit-content;
  }
  .badge-emerald {
    background: #E9F5F0;
    color: #005139;
  }
  .badge-crimson {
    background: #FDECEC;
    color: #8F1D1D;
  }
  .badge-navy {
    background: #E8F2FF;
    color: #0F2537;
  }
  .badge-brass {
    background: #FFF4E3;
    color: #7A5B22;
  }
  .takeaway-banner {
    background: #FFFFFF;
    border: 1px solid #E6E9EF;
    border-left: 4px solid #0F2537;
    border-radius: 8px;
    padding: 0.72rem 1rem;
    margin-bottom: 0.9rem;
    font-size: 0.84rem;
    line-height: 1.45;
    color: #0F2537;
    box-shadow: 0 1px 2px rgba(15, 37, 55, 0.03);
  }
  .takeaway-kicker {
    font-size: 0.70rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #555F6D;
    margin-right: 0.5rem;
  }
  div[data-testid="stTabs"] [role="tablist"] {
    gap: 1.8rem;
    border-bottom: 1px solid #E6E9EF;
    padding-bottom: 0;
    margin-bottom: 0.9rem;
  }
  div[data-testid="stTabs"] button[role="tab"] {
    background: transparent !important;
    border: none !important;
    border-bottom: 2px solid transparent !important;
    border-radius: 0 !important;
    padding: 0.45rem 0.1rem 0.65rem 0.1rem !important;
    color: #555F6D !important;
    font-size: 0.86rem !important;
    font-weight: 500 !important;
  }
  div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    color: #0F2537 !important;
    font-weight: 600 !important;
    border-bottom: 2px solid #0F2537 !important;
  }
  div[data-testid="stTabs"] [data-baseweb="tab-highlight"] {
    background-color: #0F2537 !important;
  }
  div[data-testid="stTabs"] [data-baseweb="tab-border"] {
    background-color: transparent !important;
  }
  div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF !important;
    border: 1px solid #E6E9EF !important;
    border-radius: 10px !important;
    box-shadow: 0 1px 3px rgba(15, 37, 55, 0.04) !important;
    padding: 0.35rem 0.55rem !important;
  }
  .card-header-row {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.5rem;
    margin-bottom: 0.35rem;
  }
  h3.card-title, .card-title {
    font-family: 'Playfair Display', Georgia, 'Times New Roman', serif !important;
    font-size: 1.05rem !important;
    font-weight: 600 !important;
    color: #0F2537 !important;
    margin: 0 !important;
    padding: 0 !important;
  }
  .card-caption {
    font-size: 0.75rem;
    color: #555F6D;
  }
  .legend-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    align-items: center;
  }
  .legend-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    background: #F7F8FA;
    border: 1px solid #E6E9EF;
    border-radius: 9999px;
    padding: 0.16rem 0.55rem;
    font-size: 0.73rem;
    color: #555F6D;
  }
  .inst-table-wrap {
    width: 100%;
    overflow-x: auto;
  }
  .inst-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.79rem;
    font-variant-numeric: tabular-nums;
  }
  .inst-table th {
    text-align: left;
    font-size: 0.71rem;
    font-weight: 600;
    color: #555F6D;
    padding: 0.45rem 0.32rem;
    border-bottom: 1px solid #E6E9EF;
    white-space: nowrap;
  }
  .inst-table th.num, .inst-table td.num {
    text-align: right;
  }
  .inst-table td {
    padding: 0.43rem 0.32rem;
    border-bottom: 1px solid #E6E9EF;
    color: #0F2537;
    vertical-align: middle;
  }
  .inst-table tr:last-child td {
    border-bottom: none;
  }
  .inst-table tr.active-row {
    background-color: #F4F7FA;
  }
  .td-muted {
    color: #555F6D !important;
  }
  .td-strong {
    font-weight: 600;
    color: #0F2537;
  }
  .td-emerald {
    font-weight: 600;
    color: #1B7A5A !important;
  }
  .td-crimson {
    font-weight: 600;
    color: #C43E3E !important;
  }
  .status-chip {
    display: inline-block;
    padding: 0.16rem 0.55rem;
    border-radius: 5px;
    font-size: 0.71rem;
    font-weight: 600;
    letter-spacing: 0.03em;
  }
  .chip-pass {
    background: #E9F5F0;
    color: #005139;
  }
  .chip-breach {
    background: #FDECEC;
    color: #8F1D1D;
  }
  .method-box {
    font-size: 0.82rem;
    line-height: 1.55;
    color: #0F2537;
  }
  .method-box h4 {
    font-size: 0.80rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #555F6D;
    margin: 0.6rem 0 0.3rem 0;
  }
  .method-box ul {
    margin: 0.2rem 0 0.6rem 1.1rem;
    padding: 0;
  }
  .method-box li {
    margin-bottom: 0.25rem;
  }
  .disclaimer-note {
    background: #F7F8FA;
    border: 1px solid #E6E9EF;
    border-radius: 6px;
    padding: 0.55rem 0.75rem;
    font-size: 0.76rem;
    color: #555F6D;
    margin-top: 0.65rem;
  }
</style>
""".strip()
    st.html(css)


# ---------------------------------------------------------------------------
# Sidebar rendering
# ---------------------------------------------------------------------------
def render_sidebar(params: dict[str, Any]) -> None:
    """Render persistent private-wealth sidebar control panel."""
    stretch_kw = _plotly_stretch_kw()
    with st.sidebar:
        st.markdown(
            """
<div class="sb-header">
  <div class="sb-brand-row">
    <span class="sb-brand">LAMBERT MANDATE</span>
    <span class="sb-dot" title="Simulation Engine Active"></span>
  </div>
  <div class="sb-subtitle">2270 Financial Modeling · Group BX</div>
</div>
<div class="sb-section-title">Scenario Presets</div>
            """,
            unsafe_allow_html=True,
        )

        active_preset = matching_preset(params)
        preset_names = list(PRESETS.keys())

        row1_c1, row1_c2 = st.columns(2, gap="small")
        with row1_c1:
            st.button(
                preset_names[0],
                key="preset_0",
                type="primary" if active_preset == preset_names[0] else "secondary",
                on_click=apply_preset,
                args=(preset_names[0],),
                **stretch_kw,
            )
        with row1_c2:
            st.button(
                preset_names[1],
                key="preset_1",
                type="primary" if active_preset == preset_names[1] else "secondary",
                on_click=apply_preset,
                args=(preset_names[1],),
                **stretch_kw,
            )

        row2_c1, row2_c2 = st.columns(2, gap="small")
        with row2_c1:
            st.button(
                preset_names[2],
                key="preset_2",
                type="primary" if active_preset == preset_names[2] else "secondary",
                on_click=apply_preset,
                args=(preset_names[2],),
                **stretch_kw,
            )
        with row2_c2:
            st.button(
                preset_names[3],
                key="preset_3",
                type="primary" if active_preset == preset_names[3] else "secondary",
                on_click=apply_preset,
                args=(preset_names[3],),
                **stretch_kw,
            )

        st.markdown('<div class="sb-section-title">Allocation &amp; Drift</div>', unsafe_allow_html=True)

        st.slider(
            "Equity Target Weight",
            min_value=20,
            max_value=60,
            step=5,
            format="%d%%",
            key="eq_pct",
        )
        eq_pct = int(st.session_state["eq_pct"])
        bd_pct = 90 - eq_pct
        cs_pct = 10
        st.markdown(
            f'<div class="sb-pill-row"><span>Target Mix</span><span class="sb-pill-val">{eq_pct}% Eq / {bd_pct}% Bonds / {cs_pct}% Cash</span></div>',
            unsafe_allow_html=True,
        )

        st.slider(
            "Rebalancing Tolerance Band",
            min_value=2,
            max_value=10,
            step=1,
            format="±%d%%",
            key="band_pct",
        )
        band_pct = int(st.session_state["band_pct"])
        if st.session_state["sw_bands"]:
            corridor_label = "Active Drift Corridor"
            corridor_val = f"{max(0, eq_pct - band_pct)}%–{min(100, eq_pct + band_pct)}%"
        else:
            corridor_label = "Rebalance Schedule"
            corridor_val = "Quarterly (Bands OFF)"
        st.markdown(
            f'<div class="sb-pill-row"><span>{corridor_label}</span><span class="sb-pill-val">{corridor_val}</span></div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="sb-divider"></div><div class="sb-section-title">Tax-Aware Switches</div>',
            unsafe_allow_html=True,
        )

        st.toggle("Accumulating UCITS ETF", key="sw_acc")
        st.markdown(
            '<div class="sb-micro">Avoids 30% dividend withholding tax</div>',
            unsafe_allow_html=True,
        )

        st.toggle("Tolerance-Band Rebalancing", key="sw_bands")
        st.markdown(
            '<div class="sb-micro">Defers TOB &amp; realized capital gains</div>',
            unsafe_allow_html=True,
        )

        st.toggle("Smart Withdrawal Order", key="sw_smart")
        st.markdown(
            '<div class="sb-micro">Draws cash &amp; bonds before equities</div>',
            unsafe_allow_html=True,
        )

        st.toggle("Dec €20k Gain Harvesting", key="sw_harvest")
        st.markdown(
            '<div class="sb-micro">Steps up cost basis within annual cap</div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="sb-divider"></div>', unsafe_allow_html=True)
        with st.expander("Belgian 2026 Tax & Cash-Flow Settings", expanded=False):
            st.selectbox(
                "Accumulating ETF TOB Rate",
                options=list(TOB_OPTIONS.keys()),
                key="tob_label",
            )
            st.slider(
                "Capital Gains Tax Rate",
                min_value=0,
                max_value=20,
                step=1,
                format="%d%%",
                key="cgt_pct",
            )
            st.slider(
                "Annual Couple CGT Exemption (€)",
                min_value=0,
                max_value=40_000,
                step=2_000,
                format="€%d",
                key="cgt_exemp",
            )
            st.slider(
                "Annual September Education Bill (€)",
                min_value=0,
                max_value=80_000,
                step=5_000,
                format="€%d",
                key="bill_eur",
            )

        st.markdown('<div style="height: 0.45rem;"></div>', unsafe_allow_html=True)
        st.button(
            "Reset to Prospectus Baseline",
            key="reset_btn",
            type="secondary",
            on_click=apply_preset,
            args=("Prospectus Baseline",),
            **stretch_kw,
        )


# ---------------------------------------------------------------------------
# Plotly chart builders
# ---------------------------------------------------------------------------
def _base_plotly_layout(height: int, y_title: str = "") -> dict[str, Any]:
    """Return consistent Swiss/Belgian private-bank Plotly layout kwargs."""
    return {
        "height": height,
        "margin": dict(l=12, r=12, t=12, b=8),
        "plot_bgcolor": CARD_BG,
        "paper_bgcolor": CARD_BG,
        "font": dict(family="Inter, sans-serif", size=11.5, color=TEXT_MUTED),
        "hovermode": "x unified",
        "hoverlabel": dict(
            bgcolor=NAVY,
            bordercolor=NAVY,
            font=dict(family="Inter, sans-serif", size=12, color="#FFFFFF"),
        ),
        "xaxis": dict(
            showgrid=False,
            zeroline=False,
            linecolor=BORDER_COLOR,
            tickfont=dict(color=TEXT_MUTED, size=11),
            hoverformat="%b %Y",
        ),
        "yaxis": dict(
            title=dict(text=y_title, font=dict(size=11.5, color=TEXT_MUTED)),
            showgrid=True,
            gridcolor=BORDER_COLOR,
            gridwidth=1,
            zeroline=False,
            linecolor="rgba(0,0,0,0)",
            tickfont=dict(color=TEXT_MUTED, size=11),
        ),
        "showlegend": False,
    }


def make_cumulative_chart(
    cum_df: pd.DataFrame,
) -> go.Figure:
    """Create Cumulative Performance (Growth of €1) interactive Plotly chart."""
    fig = go.Figure()

    stress_windows = [
        ("2008-01-01", "2009-03-31", "2008 GFC", 1.01, "bottom"),
        ("2020-02-01", "2020-04-30", "2020 COVID", 1.01, "bottom"),
        ("2022-01-01", "2022-10-31", "2022 Rate Shock", 0.92, "top"),
    ]
    for x0, x1, label, y_pos, y_anch in stress_windows:
        fig.add_vrect(
            x0=x0,
            x1=x1,
            fillcolor=SUBTLE_BG,
            opacity=0.65,
            layer="below",
            line_width=0,
        )
        mid_x = pd.Timestamp(x0) + (pd.Timestamp(x1) - pd.Timestamp(x0)) / 2
        fig.add_annotation(
            x=mid_x,
            y=y_pos,
            yref="paper",
            text=label,
            showarrow=False,
            font=dict(size=10, color=TEXT_MUTED, family="Inter, sans-serif"),
            yanchor=y_anch,
        )

    traces = [
        (
            "World Equities in EUR",
            STEEL_BLUE,
            1.4,
            "dot",
        ),
        (
            "Tax-Aware (Gross)",
            BRASS,
            1.8,
            "dash",
        ),
        (
            "Naive (Net)",
            SLATE,
            1.8,
            "solid",
        ),
        (
            "Tax-Aware (Net)",
            NAVY,
            2.5,
            "solid",
        ),
    ]
    for col, color, width, dash in traces:
        fig.add_trace(
            go.Scatter(
                x=cum_df.index,
                y=cum_df[col],
                name=col,
                mode="lines",
                line=dict(color=color, width=width, dash=dash),
                hovertemplate="%{fullData.name}: <b>€%{y:.2f}</b><extra></extra>",
            )
        )

    layout = _base_plotly_layout(height=320, y_title="Growth of €1")
    layout["margin"] = dict(l=12, r=12, t=26, b=8)
    layout["yaxis"]["tickprefix"] = "€"
    layout["yaxis"]["tickformat"] = ".2f"
    fig.update_layout(**layout)
    return fig


def make_wealth_after_bills_chart(
    taxaware: pd.DataFrame,
    naive: pd.DataFrame,
    bill_eur: int,
) -> go.Figure:
    """Create Portfolio Value After Education Bills (€) comparison chart."""
    fig = go.Figure()

    if bill_eur > 0:
        fig.add_vrect(
            x0="2006-09-01",
            x1="2019-09-30",
            fillcolor=EMERALD_TINT,
            opacity=0.55,
            layer="below",
            line_width=0,
        )
        fig.add_annotation(
            x="2013-03-01",
            y=0.98,
            yref="paper",
            text="Tuition Window (2006–2019)",
            showarrow=False,
            font=dict(size=10, color=EMERALD_TEXT, family="Inter, sans-serif"),
            yanchor="top",
        )

    fig.add_trace(
        go.Scatter(
            x=naive.index,
            y=naive["value"],
            name="Naive (Net)",
            mode="lines",
            line=dict(color=SLATE, width=1.9),
            hovertemplate="Naive (Net): <b>€%{y:,.0f}</b><extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=taxaware.index,
            y=taxaware["value"],
            name="Tax-Aware (Net)",
            mode="lines",
            line=dict(color=NAVY, width=2.5),
            fill="tonexty",
            fillcolor="rgba(15, 37, 55, 0.07)",
            hovertemplate="Tax-Aware (Net): <b>€%{y:,.0f}</b><extra></extra>",
        )
    )

    layout = _base_plotly_layout(height=290, y_title="Portfolio Value (€)")
    layout["yaxis"]["tickprefix"] = "€"
    layout["yaxis"]["tickformat"] = ",.2s"
    fig.update_layout(**layout)
    return fig


def make_attribution_waterfall(attr_df: pd.DataFrame) -> go.Figure:
    """Create sequential switch-by-switch post-liquidation EUR value added waterfall."""
    steps = attr_df[attr_df["step"] != "Naive Baseline"].copy()
    labels = steps["step"].tolist() + ["Total 4-Switch Value Added"]
    values = steps["incremental_eur"].tolist() + [
        float(steps["cumulative_eur"].iloc[-1])
    ]
    measures = ["relative"] * len(steps) + ["total"]
    cum_positions = steps["cumulative_eur"].tolist() + [
        float(steps["cumulative_eur"].iloc[-1])
    ]

    text_vals = [fmt_eur(v, signed=True) for v in values]

    fig = go.Figure(
        go.Waterfall(
            orientation="h",
            measure=measures,
            y=labels,
            x=values,
            text=text_vals,
            textposition="outside",
            cliponaxis=False,
            textfont=dict(size=11, color=NAVY, family="Inter, sans-serif"),
            connector=dict(line=dict(color=BORDER_COLOR, width=1, dash="dot")),
            increasing=dict(marker=dict(color=EMERALD)),
            decreasing=dict(marker=dict(color=CRIMSON)),
            totals=dict(marker=dict(color=NAVY)),
            hovertemplate="%{y}: <b>%{text}</b><extra></extra>",
        )
    )

    min_cum = min(cum_positions + [0.0])
    max_cum = max(cum_positions + [10_000.0])
    span = max(max_cum - min_cum, 10_000.0)
    x_pad_left = min_cum - span * 0.14 if min_cum < 0 else -span * 0.04
    x_pad_right = max_cum + span * 0.34

    fig.update_layout(
        height=310,
        margin=dict(l=12, r=56, t=12, b=10),
        plot_bgcolor=CARD_BG,
        paper_bgcolor=CARD_BG,
        font=dict(family="Inter, sans-serif", size=11.5, color=NAVY),
        yaxis=dict(
            autorange="reversed",
            showgrid=False,
            tickfont=dict(color=NAVY, size=11),
        ),
        xaxis=dict(
            range=[x_pad_left, x_pad_right],
            showgrid=True,
            gridcolor=BORDER_COLOR,
            zeroline=True,
            zerolinecolor=SLATE,
            tickprefix="€",
            tickformat=",.2s",
            nticks=5,
            title=dict(
                text="Incremental Post-Liquidation Wealth vs. Naive (€)",
                font=dict(size=11, color=TEXT_MUTED),
            ),
        ),
        showlegend=False,
    )
    return fig


def _fmt_short_eur(val: float) -> str:
    """Compact label for grouped bar tops so adjacent values never collide."""
    if abs(val) >= 1_000:
        return f"€{val / 1000:.1f}k"
    return f"€{val:,.0f}"


def make_drag_comparison_chart(
    naive_drag: dict[str, float],
    taxaware_drag: dict[str, float],
    cgt_pct: int,
) -> go.Figure:
    """Create grouped bar chart comparing total taxes & TOB paid by category."""
    categories = [
        "Dividend<br>WHT (30%)",
        "Interest<br>WHT (30%)",
        f"Annual CGT<br>({cgt_pct}%)",
        "TOB<br>Friction",
        "Liquidation<br>CGT + TOB",
    ]
    raw_keys = [
        "Dividend WHT",
        "Interest WHT",
        "Annual CGT",
        "TOB Friction",
        "Liquidation CGT + TOB",
    ]
    naive_vals = [naive_drag[k] for k in raw_keys]
    ta_vals = [taxaware_drag[k] for k in raw_keys]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Naive (Net)",
            x=categories,
            y=naive_vals,
            marker_color=SLATE,
            text=[_fmt_short_eur(v) for v in naive_vals],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(size=10, color=TEXT_MUTED),
            hovertemplate="Naive: <b>€%{y:,.0f}</b><extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Tax-Aware (Net)",
            x=categories,
            y=ta_vals,
            marker_color=NAVY,
            text=[_fmt_short_eur(v) for v in ta_vals],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(size=10, color=NAVY),
            hovertemplate="Tax-Aware: <b>€%{y:,.0f}</b><extra></extra>",
        )
    )

    max_y = max(naive_vals + ta_vals + [10_000.0]) * 1.22
    layout = _base_plotly_layout(height=310, y_title="Cumulative Drag (€)")
    layout["margin"] = dict(l=12, r=12, t=22, b=12)
    layout["barmode"] = "group"
    layout["bargap"] = 0.24
    layout["bargroupgap"] = 0.14
    layout["yaxis"]["range"] = [0, max_y]
    layout["yaxis"]["tickprefix"] = "€"
    layout["yaxis"]["tickformat"] = ",.2s"
    layout["xaxis"]["hoverformat"] = None
    layout["xaxis"]["tickangle"] = 0
    layout["showlegend"] = True
    layout["legend"] = dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="right",
        x=1.0,
        font=dict(size=11),
    )
    fig.update_layout(**layout)
    return fig


def make_tob_sensitivity_bar(
    sens_df: pd.DataFrame, active_rate: float
) -> go.Figure:
    """Create horizontal bar chart comparing Net Value Added across TOB regimes."""
    colors = [
        NAVY if abs(r - active_rate) < 1e-6 else SLATE
        for r in sens_df["rate"]
    ]
    short_names = {
        0.0012: "0.12% EEA",
        0.0035: "0.35% Non-EEA",
        0.0132: "1.32% Belgian",
    }
    labels = [
        short_names.get(float(row["rate"]), row["rate_label"])
        for _, row in sens_df.iterrows()
    ]
    vals = sens_df["value_added_eur"].tolist()
    texts = [fmt_eur(v, signed=True) for v in vals]

    fig = go.Figure(
        go.Bar(
            orientation="h",
            y=labels,
            x=vals,
            marker_color=colors,
            text=texts,
            textposition="outside",
            cliponaxis=False,
            textfont=dict(size=11, color=NAVY),
            hovertemplate="%{y}: <b>%{text}</b><extra></extra>",
        )
    )
    min_v = min(vals + [0.0])
    max_v = max(vals + [10_000.0])
    span = max(max_v - min_v, 10_000.0)
    fig.update_layout(
        height=195,
        margin=dict(l=8, r=58, t=10, b=10),
        plot_bgcolor=CARD_BG,
        paper_bgcolor=CARD_BG,
        font=dict(family="Inter, sans-serif", size=11, color=NAVY),
        yaxis=dict(autorange="reversed", showgrid=False),
        xaxis=dict(
            range=[
                min_v - span * 0.18 if min_v < 0 else -span * 0.04,
                max_v + span * 0.36,
            ],
            showgrid=True,
            gridcolor=BORDER_COLOR,
            zeroline=True,
            zerolinecolor=SLATE,
            tickprefix="€",
            tickformat=",.2s",
            tickangle=0,
            nticks=5,
            title=dict(
                text="Post-Liquidation Value Added vs. Naive (€)",
                font=dict(size=10.5, color=TEXT_MUTED),
            ),
        ),
        showlegend=False,
    )
    return fig


def make_drawdown_chart(
    dd_taxaware: pd.Series, dd_naive: pd.Series
) -> go.Figure:
    """Create Underwater Drawdown Profile (%) with -15% Lambert mandate ceiling."""
    fig = go.Figure()

    for x0, x1 in [
        ("2008-01-01", "2009-03-31"),
        ("2020-02-01", "2020-04-30"),
        ("2022-01-01", "2022-10-31"),
    ]:
        fig.add_vrect(
            x0=x0,
            x1=x1,
            fillcolor=SUBTLE_BG,
            opacity=0.6,
            layer="below",
            line_width=0,
        )

    fig.add_trace(
        go.Scatter(
            x=dd_naive.index,
            y=dd_naive * 100.0,
            name="Naive (Net)",
            mode="lines",
            line=dict(color=SLATE, width=1.7),
            hovertemplate="Naive (Net): <b>%{y:.2f}%</b><extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=dd_taxaware.index,
            y=dd_taxaware * 100.0,
            name="Tax-Aware (Net)",
            mode="lines",
            line=dict(color=NAVY, width=2.4),
            fill="tozeroy",
            fillcolor="rgba(15, 37, 55, 0.06)",
            hovertemplate="Tax-Aware (Net): <b>%{y:.2f}%</b><extra></extra>",
        )
    )

    fig.add_hline(
        y=-15.0,
        line_dash="dash",
        line_color=CRIMSON,
        line_width=2.0,
        annotation_text="Lambert Max Drawdown Limit (-15.0%)",
        annotation_position="bottom right",
        annotation_font=dict(size=11, color=CRIMSON, family="Inter, sans-serif"),
    )

    min_dd = float(min(dd_taxaware.min(), dd_naive.min()) * 100.0)
    y_floor = min(-18.0, np.floor(min_dd * 1.12))

    layout = _base_plotly_layout(height=290, y_title="Drawdown from Peak (%)")
    layout["yaxis"]["range"] = [y_floor, 1.0]
    layout["yaxis"]["ticksuffix"] = "%"
    layout["showlegend"] = True
    layout["legend"] = dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="right",
        x=1.0,
        font=dict(size=11),
    )
    fig.update_layout(**layout)
    return fig


# ---------------------------------------------------------------------------
# Main application flow
# ---------------------------------------------------------------------------
def main() -> None:
    init_session_state()
    inject_css()

    params = current_params()
    render_sidebar(params)

    try:
        data, _raw, meta = get_market_data()
    except Exception as exc:
        st.error(
            f"Unable to fetch live Yahoo Finance / FRED market data: {exc}"
        )
        st.stop()

    # Unpack active mandate & tax configuration
    w_eq = params["eq_pct"] / 100.0
    w_bd = (90 - params["eq_pct"]) / 100.0
    w_cs = 0.10
    band_half = params["band_pct"] / 100.0
    band_low = max(0.0, w_eq - band_half)
    band_high = min(1.0, w_eq + band_half)

    tob_acc_rate = TOB_OPTIONS[params["tob_label"]]
    cgt_rate = params["cgt_pct"] / 100.0
    cgt_exemp = float(params["cgt_exemp"])
    bill_eur = float(params["bill_eur"])

    shared_mandate_kwargs: dict[str, Any] = dict(
        w_equity=w_eq,
        w_bonds=w_bd,
        w_cash=w_cs,
        band_low=band_low,
        band_high=band_high,
        withdrawal=bill_eur,
        cgt_rate=cgt_rate,
        cgt_exemption=cgt_exemp,
        tob_acc=tob_acc_rate,
    )

    # Run active Tax-Aware, Naive Benchmark, and Gross simulations
    taxaware, taxaware_sum = engine.backtest(
        data,
        accumulating=params["sw_acc"],
        bands=params["sw_bands"],
        smart_withdrawals=params["sw_smart"],
        harvest=params["sw_harvest"],
        taxes=True,
        **shared_mandate_kwargs,
    )
    naive, naive_sum = engine.backtest(
        data,
        accumulating=False,
        bands=False,
        smart_withdrawals=False,
        harvest=False,
        taxes=True,
        **shared_mandate_kwargs,
    )
    gross, gross_sum = engine.backtest(
        data,
        accumulating=params["sw_acc"],
        bands=params["sw_bands"],
        smart_withdrawals=params["sw_smart"],
        harvest=params["sw_harvest"],
        taxes=False,
        **shared_mandate_kwargs,
    )

    rf, mkt, infl = data["rf"], data["eq_tr"], data["infl"]
    perf_ta = engine.performance(
        taxaware["net_ret"], mkt, rf, b=naive["net_ret"], infl=infl
    )
    perf_nv = engine.performance(naive["net_ret"], mkt, rf, infl=infl)
    perf_gr = engine.performance(gross["net_ret"], mkt, rf, infl=infl)

    costs_ta = engine.costs(taxaware, taxaware_sum)
    costs_nv = engine.costs(naive, naive_sum)

    extra_wealth = (
        taxaware_sum["wealth_after_liquidation"]
        - naive_sum["wealth_after_liquidation"]
    )
    ann_value_added = float(
        12.0 * (taxaware["net_ret"] - naive["net_ret"]).mean()
    )
    vol_ta = float(perf_ta["Volatility"])
    mdd_ta = float(perf_ta["Max drawdown"])
    forced_sales = int(costs_ta["Septembers selling equities"])
    total_withdrawn = float(taxaware["withdrawal"].sum())

    # -----------------------------------------------------------------------
    # 1. Executive Header Bar
    # -----------------------------------------------------------------------
    baseline_flag = is_baseline(params)
    preset_match = matching_preset(params)
    if baseline_flag:
        scenario_pill = (
            '<span class="status-pill pill-emerald">'
            '<span class="dot-emerald"></span>Prospectus Baseline</span>'
        )
    else:
        label_txt = (
            f"Custom · {preset_match}" if preset_match else "Custom Scenario"
        )
        scenario_pill = (
            f'<span class="status-pill pill-brass">'
            f'<span class="dot-brass"></span>{label_txt}</span>'
        )

    st.markdown(
        f"""
<div class="exec-header">
  <div>
    <h1 class="exec-title">Lambert Family Tax-Aware Portfolio</h1>
    <div class="exec-subtitle">Belgian 2026 Tax Regime · €1.20M Mandate · {meta['start_date']} – {meta['end_date']} ({meta['n_months']} Months)</div>
  </div>
  <div class="exec-pills">
    {scenario_pill}
    <span class="status-pill pill-muted">API Verified: Yahoo &amp; {meta['fred_source']}</span>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )

    # -----------------------------------------------------------------------
    # 2. 4-Card KPI Strip
    # -----------------------------------------------------------------------
    k1_cls = "badge-emerald" if extra_wealth >= 0 else "badge-crimson"
    k2_cls = "badge-emerald" if ann_value_added >= 0 else "badge-crimson"
    vol_ok = 0.05 <= vol_ta <= 0.08
    k3_cls = "badge-navy" if vol_ok else "badge-crimson"
    k3_badge = "Target: 5.0% – 8.0%" if vol_ok else "Outside 5.0%–8.0% Band"
    sales_ok = forced_sales == 0
    k4_cls = "badge-emerald" if sales_ok else "badge-crimson"
    tuition_badge = (
        f"€{total_withdrawn / 1000:,.0f}k Tuition Covered"
        if total_withdrawn > 0
        else "No Tuition Withdrawals"
    )

    st.markdown(
        f"""
<div class="kpi-grid">
  <div class="kpi-card">
    <div class="kpi-label">Post-Liquidation Value Added</div>
    <div class="kpi-value">{fmt_eur(extra_wealth, signed=True)}</div>
    <span class="kpi-badge {k1_cls}">vs. Naive Benchmark</span>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">Annualized Net Value Added</div>
    <div class="kpi-value">{ann_value_added:+.2%} / yr</div>
    <span class="kpi-badge {k2_cls}">Net of Taxes &amp; TOB</span>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">Annualized Volatility</div>
    <div class="kpi-value">{vol_ta:.2%}</div>
    <span class="kpi-badge {k3_cls}">{k3_badge}</span>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">Forced Equity Sales (Bills)</div>
    <div class="kpi-value">{forced_sales} / {engine.DEFAULT_N_WITHDRAWALS} yrs</div>
    <span class="kpi-badge {k4_cls}">{tuition_badge}</span>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )

    # -----------------------------------------------------------------------
    # 3. Dynamic Executive Takeaway Banner
    # -----------------------------------------------------------------------
    wealth_verb = "adds" if extra_wealth >= 0 else "trails by"
    vol_phrase = (
        f"keeps volatility inside the 5%–8% mandate band ({vol_ta:.2%})"
        if vol_ok
        else f"places volatility outside the 5%–8% target ({vol_ta:.2%})"
    )
    dd_phrase = (
        f"stays within the -15% drawdown ceiling (-{mdd_ta:.2%})"
        if mdd_ta < 0.15
        else f"breaches the -15% drawdown ceiling (-{mdd_ta:.2%}, driven by 2008/2022 stress)"
    )
    bill_phrase = (
        f"without selling equities in any of the {engine.DEFAULT_N_WITHDRAWALS} September tuition windows."
        if forced_sales == 0
        else f"with forced equity sales in {forced_sales} of {engine.DEFAULT_N_WITHDRAWALS} September tuition windows."
    )

    st.markdown(
        f"""
<div class="takeaway-banner">
  <span class="takeaway-kicker">Executive Summary</span>
  At <strong>{params['eq_pct']}% Equities / {90 - params['eq_pct']}% Bonds / 10% Cash</strong>, the active strategy
  {wealth_verb} <strong>{fmt_eur(abs(extra_wealth)) if extra_wealth < 0 else fmt_eur(extra_wealth, signed=True)}</strong>
  in post-liquidation family wealth ({ann_value_added:+.2%}/yr vs. Naive), {vol_phrase}, {dd_phrase},
  and funds €{total_withdrawn:,.0f} in education bills {bill_phrase}
</div>
        """,
        unsafe_allow_html=True,
    )

    # -----------------------------------------------------------------------
    # 4. Three Underline Tabs
    # -----------------------------------------------------------------------
    tab_perf, tab_tax, tab_score = st.tabs(
        [
            "Performance & Wealth",
            "Tax Attribution & Friction",
            "Mandate Scorecard & Methodology",
        ]
    )

    stretch_kw = _plotly_stretch_kw()

    # ==================== TAB 1: Performance & Wealth ====================
    with tab_perf:
        cum_df = pd.DataFrame(
            {
                "Tax-Aware (Net)": engine.cumulative(taxaware["net_ret"]),
                "Naive (Net)": engine.cumulative(naive["net_ret"]),
                "Tax-Aware (Gross)": engine.cumulative(gross["net_ret"]),
                "World Equities in EUR": engine.cumulative(mkt),
            }
        )

        with st.container(border=True):
            st.markdown(
                """
<div class="card-header-row">
  <h3 class="card-title">Cumulative Performance (Growth of €1, Withdrawals Excluded)</h3>
  <div class="legend-pills">
    <span class="legend-pill"><span style="width:14px;height:2.5px;background:#0F2537;display:inline-block;"></span>Tax-Aware (Net)</span>
    <span class="legend-pill"><span style="width:14px;height:2px;background:#8C96A5;display:inline-block;"></span>Naive (Net)</span>
    <span class="legend-pill"><span style="width:14px;border-top:2px dashed #B89352;display:inline-block;"></span>Tax-Aware (Gross)</span>
    <span class="legend-pill"><span style="width:14px;border-top:2px dotted #6B8CAE;display:inline-block;"></span>World Equities (EUR)</span>
  </div>
</div>
                """,
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                make_cumulative_chart(cum_df),
                key="cum_perf_chart",
                config={"displayModeBar": False},
                **stretch_kw,
            )

        col_left, col_right = st.columns([1.15, 0.85], gap="medium")

        with col_left:
            with st.container(border=True):
                st.markdown(
                    f"""
<div class="card-header-row">
  <h3 class="card-title">Portfolio Value After Education Bills (€)</h3>
  <div class="legend-pills">
    <span class="legend-pill"><span style="width:12px;height:2.5px;background:#0F2537;display:inline-block;"></span>Tax-Aware Net</span>
    <span class="legend-pill"><span style="width:12px;height:2px;background:#8C96A5;display:inline-block;"></span>Naive Net</span>
  </div>
</div>
                    """,
                    unsafe_allow_html=True,
                )
                st.plotly_chart(
                    make_wealth_after_bills_chart(
                        taxaware, naive, int(bill_eur)
                    ),
                    key="wealth_bills_chart",
                    config={"displayModeBar": False},
                    **stretch_kw,
                )

        with col_right:
            with st.container(border=True):
                st.markdown(
                    """
<div class="card-header-row">
  <h3 class="card-title">Risk &amp; Return Summary</h3>
  <span class="card-caption">20-Year Realized (Monthly Simple Returns)</span>
</div>
                    """,
                    unsafe_allow_html=True,
                )

                rows_html = [
                    (
                        "Annualized Return",
                        fmt_pct(perf_ta["Annualized return"]),
                        fmt_pct(perf_nv["Annualized return"]),
                        fmt_pct(perf_gr["Annualized return"]),
                        "",
                    ),
                    (
                        "Volatility",
                        fmt_pct(perf_ta["Volatility"]),
                        fmt_pct(perf_nv["Volatility"]),
                        fmt_pct(perf_gr["Volatility"]),
                        "",
                    ),
                    (
                        "Sharpe Ratio",
                        fmt_num(perf_ta["Sharpe ratio"]),
                        fmt_num(perf_nv["Sharpe ratio"]),
                        fmt_num(perf_gr["Sharpe ratio"]),
                        "",
                    ),
                    (
                        "Beta (vs. World Eq)",
                        fmt_num(perf_ta["Beta"]),
                        fmt_num(perf_nv["Beta"]),
                        fmt_num(perf_gr["Beta"]),
                        "",
                    ),
                    (
                        "Alpha (p.a.)",
                        fmt_pct(perf_ta["Alpha (annualized)"], signed=True),
                        fmt_pct(perf_nv["Alpha (annualized)"], signed=True),
                        fmt_pct(perf_gr["Alpha (annualized)"], signed=True),
                        "td-emerald"
                        if perf_ta["Alpha (annualized)"] >= 0
                        else "td-crimson",
                    ),
                    (
                        "Information Ratio (vs. Naive)",
                        fmt_num(perf_ta["Information ratio"]),
                        "—",
                        "—",
                        "",
                    ),
                    (
                        "Max Drawdown",
                        f"-{perf_ta['Max drawdown']:.2%}",
                        f"-{perf_nv['Max drawdown']:.2%}",
                        f"-{perf_gr['Max drawdown']:.2%}",
                        "",
                    ),
                    (
                        "Real Return (vs. Belgian HICP)",
                        fmt_pct(
                            perf_ta["Real return (minus Belgian HICP)"],
                            signed=True,
                        ),
                        fmt_pct(
                            perf_nv["Real return (minus Belgian HICP)"],
                            signed=True,
                        ),
                        fmt_pct(
                            perf_gr["Real return (minus Belgian HICP)"],
                            signed=True,
                        ),
                        "td-emerald"
                        if perf_ta["Real return (minus Belgian HICP)"] > 0
                        else "td-crimson",
                    ),
                    (
                        "Post-Liquidation Wealth",
                        fmt_eur(taxaware_sum["wealth_after_liquidation"]),
                        fmt_eur(naive_sum["wealth_after_liquidation"]),
                        fmt_eur(gross_sum["wealth_after_liquidation"]),
                        "td-strong",
                    ),
                ]

                body_trs = "\n".join(
                    f'<tr><td>{m}</td>'
                    f'<td class="num td-strong {cls}">{ta_v}</td>'
                    f'<td class="num td-muted">{nv_v}</td>'
                    f'<td class="num td-muted">{gr_v}</td></tr>'
                    for m, ta_v, nv_v, gr_v, cls in rows_html
                )

                st.markdown(
                    f"""
<div class="inst-table-wrap">
<table class="inst-table">
  <thead>
    <tr>
      <th>Metric</th>
      <th class="num">Tax-Aware</th>
      <th class="num">Naive</th>
      <th class="num">Gross</th>
    </tr>
  </thead>
  <tbody>
    {body_trs}
  </tbody>
</table>
</div>
                    """.strip(),
                    unsafe_allow_html=True,
                )

    # ==================== TAB 2: Tax Attribution & Friction ====================
    with tab_tax:
        attr_df = engine.switch_attribution_sequential(
            data, **shared_mandate_kwargs
        )
        naive_drag = engine.drag_breakdown(naive, naive_sum)
        ta_drag = engine.drag_breakdown(taxaware, taxaware_sum)

        t2_left, t2_right = st.columns([1.05, 0.95], gap="medium")

        with t2_left:
            with st.container(border=True):
                st.markdown(
                    """
<div class="card-header-row">
  <h3 class="card-title">Switch-by-Switch Value Added (Post-Liquidation)</h3>
  <span class="card-caption">Sequential attribution from Naive Benchmark</span>
</div>
                    """,
                    unsafe_allow_html=True,
                )
                st.plotly_chart(
                    make_attribution_waterfall(attr_df),
                    key="attr_waterfall_chart",
                    config={"displayModeBar": False},
                    **stretch_kw,
                )

        with t2_right:
            with st.container(border=True):
                total_nv_drag = sum(naive_drag.values())
                total_ta_drag = sum(ta_drag.values())
                drag_saved = total_nv_drag - total_ta_drag
                save_cls = "badge-emerald" if drag_saved >= 0 else "badge-crimson"
                st.markdown(
                    f"""
<div class="card-header-row">
  <h3 class="card-title">Tax &amp; Transaction Cost Drag Breakdown</h3>
  <span class="kpi-badge {save_cls}">Direct Drag Saved: {fmt_eur(drag_saved, signed=True)}</span>
</div>
                    """,
                    unsafe_allow_html=True,
                )
                st.plotly_chart(
                    make_drag_comparison_chart(
                        naive_drag, ta_drag, int(params["cgt_pct"])
                    ),
                    key="drag_comp_chart",
                    config={"displayModeBar": False},
                    **stretch_kw,
                )

        sens_df = engine.tob_sensitivity_table(
            data,
            naive,
            naive_sum,
            accumulating=True,
            bands=params["sw_bands"],
            smart_withdrawals=params["sw_smart"],
            harvest=params["sw_harvest"],
            **shared_mandate_kwargs,
        )

        with st.container(border=True):
            st.markdown(
                """
<div class="card-header-row">
  <h3 class="card-title">Belgian TOB Regime Sensitivity (Accumulating ETF Domicile)</h3>
  <span class="card-caption">Impact of 0.12%, 0.35%, and 1.32% TOB tiers on active allocation &amp; switches</span>
</div>
                """,
                unsafe_allow_html=True,
            )

            s_col1, s_col2 = st.columns([1.15, 0.85], gap="medium")
            with s_col1:
                sens_trs = []
                for _, r in sens_df.iterrows():
                    is_active = abs(float(r["rate"]) - tob_acc_rate) < 1e-6
                    row_cls = ' class="active-row"' if is_active else ""
                    active_tag = (
                        ' <span class="kpi-badge badge-navy" style="margin-left:4px;">Active</span>'
                        if is_active
                        else ""
                    )
                    va_cls = (
                        "td-emerald"
                        if float(r["value_added_eur"]) >= 0
                        else "td-crimson"
                    )
                    sens_trs.append(
                        f"<tr{row_cls}>"
                        f"<td><strong>{r['rate_label']}</strong> · {r['regime']}{active_tag}</td>"
                        f'<td class="num td-muted">{r["cap"]}</td>'
                        f'<td class="num">{fmt_eur(float(r["tob_paid"]))}</td>'
                        f'<td class="num">{fmt_eur(float(r["wealth_after_liquidation"]))}</td>'
                        f'<td class="num {va_cls}">{fmt_eur(float(r["value_added_eur"]), signed=True)} ({float(r["ann_value_added"]):+.2%}/yr)</td>'
                        f"</tr>"
                    )
                st.markdown(
                    f"""
<div class="inst-table-wrap">
<table class="inst-table">
  <thead>
    <tr>
      <th>TOB Regime</th>
      <th class="num">Cap / Trade</th>
      <th class="num">Total TOB Paid</th>
      <th class="num">Wealth After Liq.</th>
      <th class="num">Net Value Added</th>
    </tr>
  </thead>
  <tbody>
    {''.join(sens_trs)}
  </tbody>
</table>
</div>
                    """.strip(),
                    unsafe_allow_html=True,
                )

            with s_col2:
                st.plotly_chart(
                    make_tob_sensitivity_bar(sens_df, tob_acc_rate),
                    key="tob_sens_chart",
                    config={"displayModeBar": False},
                    **stretch_kw,
                )

    # ==================== TAB 3: Mandate Scorecard & Methodology ====================
    with tab_score:
        dd_ta = engine.drawdown_series(taxaware["net_ret"])
        dd_nv = engine.drawdown_series(naive["net_ret"])

        with st.container(border=True):
            st.markdown(
                """
<div class="card-header-row">
  <h3 class="card-title">Underwater Drawdown Profile (%)</h3>
  <span class="card-caption">Peak-to-trough rolling drawdown vs. -15.0% Lambert family loss limit</span>
</div>
                """,
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                make_drawdown_chart(dd_ta, dd_nv),
                key="drawdown_chart",
                config={"displayModeBar": False},
                **stretch_kw,
            )

        score_rows = engine.build_scorecard(
            perf_ta,
            costs_ta,
            extra_wealth,
            n_withdrawals=engine.DEFAULT_N_WITHDRAWALS,
        )
        n_pass = sum(1 for row in score_rows if row["passed"])
        summary_cls = "badge-emerald" if n_pass == len(score_rows) else "badge-brass"

        with st.container(border=True):
            st.markdown(
                f"""
<div class="card-header-row">
  <h3 class="card-title">Lambert Family Mandate Scorecard</h3>
  <span class="kpi-badge {summary_cls}">{n_pass} / {len(score_rows)} Objectives Passed</span>
</div>
                """,
                unsafe_allow_html=True,
            )

            sc_trs = []
            for row in score_rows:
                chip = (
                    '<span class="status-chip chip-pass">PASS</span>'
                    if row["passed"]
                    else '<span class="status-chip chip-breach">BREACH</span>'
                )
                val_cls = "td-strong" if row["passed"] else "td-crimson"
                sc_trs.append(
                    f"<tr>"
                    f"<td>{row['objective']}</td>"
                    f'<td class="td-muted">{row["target"]}</td>'
                    f'<td class="num {val_cls}">{row["measured"]}</td>'
                    f'<td class="num">{chip}</td>'
                    f"</tr>"
                )
            st.markdown(
                f"""
<div class="inst-table-wrap">
<table class="inst-table">
  <thead>
    <tr>
      <th>Client Mandate Objective</th>
      <th>Pass Criterion</th>
      <th class="num">Measured (Tax-Aware Net)</th>
      <th class="num">Status</th>
    </tr>
  </thead>
  <tbody>
    {''.join(sc_trs)}
  </tbody>
</table>
</div>
                """.strip(),
                unsafe_allow_html=True,
            )

        with st.container(border=True):
            st.markdown(
                """
<div class="card-header-row">
  <h3 class="card-title">Methodology, Data Sources &amp; Disclosures</h3>
  <span class="card-caption">2270 Financial Modeling · MSc Finance · Group BX</span>
</div>
                """,
                unsafe_allow_html=True,
            )

            m_col1, m_col2 = st.columns(2, gap="large")
            with m_col1:
                st.markdown(
                    """
<div class="method-box">
  <h4>Belgian 2026 Tax Regime &amp; Engine Mechanics</h4>
  <ul>
    <li><strong>Retroactive Regime:</strong> Belgian 2026 tax rules are applied consistently across the full Jan 2006 – Dec 2025 sample on a €1.20M mandate.</li>
    <li><strong>Withholding Taxes (30%):</strong> Levied on distributing ETF dividends, bond interest, and positive cash interest; accumulating UCITS ETFs avoid annual dividend withholding.</li>
    <li><strong>TOB Transaction Tax:</strong> Charged per buy/sell trade with statutory caps (0.12% cap €1,300; 0.35% cap €1,600; 1.32% cap €4,000), including initial purchase and final liquidation.</li>
    <li><strong>Capital Gains Tax (10%):</strong> Assessed annually in December on realized equity &amp; bond gains above the €20,000 couple exemption (average-cost basis), plus final liquidation CGT.</li>
  </ul>
</div>
                    """,
                    unsafe_allow_html=True,
                )

            with m_col2:
                st.markdown(
                    """
<div class="method-box">
  <h4>API Data Pipeline &amp; Portfolio Conventions</h4>
  <ul>
    <li><strong>Yahoo Finance (<code>yfinance</code>):</strong> 60% <code>SPY</code> + 40% <code>EFA</code> monthly <code>Adj Close</code> &amp; <code>Close</code> (<code>auto_adjust=False</code>), converted to EUR via <code>EURUSD=X</code>.</li>
    <li><strong>FRED Series:</strong> Belgian 10-yr yield (<code>IRLTLT01BEM156N</code>), Euro 3-month rate (<code>IR3TIB01EZM156N</code>), and Belgian HICP (<code>CP0000BEM086NEST</code>).</li>
    <li><strong>Return &amp; Alignment:</strong> Simple monthly returns with <code>.shift(1)</code> no-look-ahead alignment and Lecture 2 duration approximation (<code>D = 4</code>) for bonds.</li>
    <li><strong>Group BX Credits:</strong> Alexis Moreno, Benjamin Di Prima, Luka Semedo Glod, Matin Hemmati, Marguerite de La Roche, Rodrigo Antonio dos Santos Ferro.</li>
  </ul>
  <div class="disclaimer-note">
    <strong>Disclaimer — Not Tax Advice:</strong> Built strictly for academic simulation in 2270 Financial Modeling. Historical backtests and modeled 2026 Belgian tax rules do not constitute personalized financial, legal, or tax advice.
  </div>
</div>
                    """,
                    unsafe_allow_html=True,
                )


if __name__ == "__main__":
    main()
