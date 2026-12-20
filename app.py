"""
BharatQuant — Indian Stock Market Direction Prediction Terminal & Data Science Lab
Built with Streamlit, Plotly, Scikit-Learn, SciPy, and Quant Finance APIs.
"""

import html
import os
import sys
from datetime import datetime
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Ensure project root is importable
root_dir = os.path.dirname(os.path.abspath(__file__))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.data_ingestion import IndianMarketDataLoader, INDIAN_TICKERS
from src.predictor import LiveIndianMarketPredictor
from src.backtester import DirectionalStrategyBacktester
from src.eda_engine import InvestigativeDataScienceEngine

# Streamlit Page Setup
st.set_page_config(
    page_title="BharatQuant | Indian Market Direction Terminal",
    page_icon=":material/monitoring:",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==============================================================================
# ANIMATED QUANTITATIVE TERMINAL STYLESHEET
# ==============================================================================
TERMINAL_CSS = """
<style>
@keyframes fadeSlideDown {
    0% { opacity: 0; transform: translateY(-14px); }
    100% { opacity: 1; transform: translateY(0); }
}

@keyframes fadeSlideUp {
    0% { opacity: 0; transform: translateY(16px); }
    100% { opacity: 1; transform: translateY(0); }
}

@keyframes driverSlideIn {
    0% { opacity: 0; transform: translateX(-10px); }
    100% { opacity: 1; transform: translateX(0); }
}

@keyframes gradientShift {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

@keyframes livePulse {
    0% { transform: scale(0.9); box-shadow: 0 0 0 0 rgba(63, 185, 80, 0.75); }
    70% { transform: scale(1.0); box-shadow: 0 0 0 9px rgba(63, 185, 80, 0); }
    100% { transform: scale(0.9); box-shadow: 0 0 0 0 rgba(63, 185, 80, 0); }
}

@keyframes ambientDrift {
    0% { background-position: 0% 0%, 100% 0%, 50% 100%; }
    50% { background-position: 18% 12%, 82% 16%, 44% 88%; }
    100% { background-position: 0% 0%, 100% 0%, 50% 100%; }
}

@keyframes signalGlowBull {
    0%, 100% { box-shadow: 0 0 18px rgba(63, 185, 80, 0.22), inset 0 0 14px rgba(63, 185, 80, 0.08); }
    50% { box-shadow: 0 0 30px rgba(63, 185, 80, 0.42), inset 0 0 20px rgba(63, 185, 80, 0.14); }
}

@keyframes signalGlowBear {
    0%, 100% { box-shadow: 0 0 18px rgba(248, 81, 73, 0.22), inset 0 0 14px rgba(248, 81, 73, 0.08); }
    50% { box-shadow: 0 0 30px rgba(248, 81, 73, 0.42), inset 0 0 20px rgba(248, 81, 73, 0.14); }
}

@keyframes signalGlowNeutral {
    0%, 100% { box-shadow: 0 0 18px rgba(210, 153, 34, 0.20), inset 0 0 14px rgba(210, 153, 34, 0.08); }
    50% { box-shadow: 0 0 28px rgba(210, 153, 34, 0.36), inset 0 0 18px rgba(210, 153, 34, 0.14); }
}

@keyframes tickerScroll {
    0% { transform: translateX(0); }
    100% { transform: translateX(-50%); }
}

@keyframes shimmerSweep {
    0% { transform: translateX(-100%); }
    100% { transform: translateX(220%); }
}

@keyframes barGrow {
    0% { transform: scaleX(0); }
    100% { transform: scaleX(1); }
}

/* Ambient Terminal Backdrop */
.stApp {
    background-color: #090d14;
    background-image:
        radial-gradient(ellipse 55% 42% at 12% 8%, rgba(56, 139, 253, 0.11), transparent 65%),
        radial-gradient(ellipse 48% 38% at 88% 4%, rgba(163, 113, 247, 0.10), transparent 65%),
        radial-gradient(ellipse 60% 35% at 50% 98%, rgba(63, 185, 80, 0.06), transparent 65%);
    background-size: 130% 130%, 130% 130%, 130% 130%;
    animation: ambientDrift 18s ease-in-out infinite;
    color: #e6edf3;
}

/* Scrolling Live Market Marquee */
.ticker-wrap {
    width: 100%;
    overflow: hidden;
    background: rgba(13, 19, 31, 0.78);
    border: 1px solid rgba(48, 62, 87, 0.65);
    border-radius: 10px;
    padding: 8px 0;
    margin-bottom: 14px;
    backdrop-filter: blur(10px);
    mask-image: linear-gradient(90deg, transparent, #000 5%, #000 95%, transparent);
    -webkit-mask-image: linear-gradient(90deg, transparent, #000 5%, #000 95%, transparent);
}
.ticker-track {
    display: flex;
    width: max-content;
    animation: tickerScroll 28s linear infinite;
}
.ticker-wrap:hover .ticker-track {
    animation-play-state: paused;
}
.ticker-item {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 0 22px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    color: #c9d1d9;
    border-right: 1px solid rgba(48, 62, 87, 0.55);
    white-space: nowrap;
}
.ticker-sym {
    color: #79c0ff;
    font-weight: 700;
    letter-spacing: 0.4px;
}
.ticker-up { color: #3fb950; font-weight: 600; }
.ticker-dn { color: #f85149; font-weight: 600; }
.ticker-flat { color: #8b949e; font-weight: 600; }

/* Glassmorphism Hero Header */
.terminal-header {
    position: relative;
    overflow: hidden;
    background: linear-gradient(135deg, rgba(17, 24, 39, 0.92), rgba(11, 16, 25, 0.88));
    border: 1px solid rgba(56, 82, 122, 0.55);
    border-radius: 16px;
    padding: 22px 28px;
    margin-bottom: 18px;
    box-shadow: 0 12px 36px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.05);
    backdrop-filter: blur(14px);
    animation: fadeSlideDown 0.55s cubic-bezier(0.22, 1, 0.36, 1) both;
}
.terminal-header::before {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 2px;
    background: linear-gradient(90deg, #58a6ff, #bc8cff, #3fb950, #58a6ff);
    background-size: 200% 100%;
    animation: gradientShift 6s ease infinite;
}
.terminal-header::after {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    width: 35%;
    height: 100%;
    background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.035), transparent);
    animation: shimmerSweep 7s ease-in-out infinite;
    pointer-events: none;
}
.header-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 14px;
    position: relative;
    z-index: 1;
}
.title-gradient {
    background: linear-gradient(90deg, #58a6ff, #79c0ff, #bc8cff, #3fb950, #58a6ff);
    background-size: 260% 260%;
    animation: gradientShift 7s ease infinite;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    font-size: 2.05rem;
    font-weight: 800;
    letter-spacing: -0.6px;
    line-height: 1.15;
}
.header-subtitle {
    color: #94a3b8;
    font-size: 0.92rem;
    margin-top: 6px;
}
.chip-target {
    color: #79c0ff;
    font-weight: 700;
}
.chip-horizon {
    color: #c4b5fd;
    font-weight: 600;
}
.live-pill {
    display: inline-flex;
    align-items: center;
    gap: 9px;
    background: rgba(63, 185, 80, 0.12);
    border: 1px solid rgba(63, 185, 80, 0.45);
    color: #7ee787;
    padding: 7px 15px;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 700;
    letter-spacing: 0.4px;
    font-family: 'JetBrains Mono', monospace;
}
.live-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #3fb950;
    animation: livePulse 2s ease-in-out infinite;
    flex-shrink: 0;
}

/* Primary Run Button Micro-Interaction */
.st-key-run_predict button {
    position: relative;
    overflow: hidden;
    background: linear-gradient(135deg, #2563eb, #3b82f6 55%, #6366f1) !important;
    border: 1px solid rgba(147, 197, 253, 0.4) !important;
    font-weight: 700 !important;
    letter-spacing: 0.2px;
    box-shadow: 0 6px 20px rgba(37, 99, 235, 0.35);
    transition: transform 0.22s ease, box-shadow 0.22s ease, filter 0.22s ease;
}
.st-key-run_predict button:hover {
    transform: translateY(-2px);
    box-shadow: 0 10px 26px rgba(59, 130, 246, 0.5);
    filter: brightness(1.08);
}
.st-key-run_predict button:active {
    transform: translateY(0);
}

/* Animated KPI Cards */
.kpi-card {
    position: relative;
    overflow: hidden;
    background: linear-gradient(160deg, rgba(20, 28, 43, 0.90), rgba(13, 19, 31, 0.86));
    border: 1px solid rgba(48, 62, 87, 0.72);
    border-radius: 14px;
    padding: 15px 18px;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.32);
    backdrop-filter: blur(10px);
    transition: transform 0.25s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.25s ease, box-shadow 0.25s ease;
    animation: fadeSlideUp 0.55s cubic-bezier(0.22, 1, 0.36, 1) both;
}
.kpi-card::before {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 2px;
    background: var(--accent, #58a6ff);
    opacity: 0.75;
    transition: opacity 0.25s ease;
}
.kpi-card:hover {
    transform: translateY(-4px);
    border-color: var(--accent, #58a6ff);
    box-shadow: 0 12px 28px rgba(0, 0, 0, 0.42), 0 0 18px rgba(88, 166, 255, 0.14);
}
.kpi-card:hover::before {
    opacity: 1;
}
.kpi-label {
    color: #94a3b8;
    font-size: 0.74rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.7px;
    margin-bottom: 6px;
}
.kpi-value {
    font-size: 1.52rem;
    font-weight: 700;
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    line-height: 1.2;
    color: #f1f5f9;
}
.delta-pill {
    display: inline-block;
    margin-top: 8px;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
}
.delta-up { background: rgba(63, 185, 80, 0.14); color: #3fb950; border: 1px solid rgba(63, 185, 80, 0.3); }
.delta-dn { background: rgba(248, 81, 73, 0.14); color: #f85149; border: 1px solid rgba(248, 81, 73, 0.3); }
.delta-flat { background: rgba(139, 148, 158, 0.14); color: #94a3b8; border: 1px solid rgba(139, 148, 158, 0.25); }

/* Glowing Direction Signal Banners */
.signal-badge {
    border-radius: 12px;
    padding: 15px 22px;
    font-size: 1.28rem;
    font-weight: 800;
    text-align: center;
    letter-spacing: 0.9px;
    font-family: 'JetBrains Mono', monospace;
    animation: fadeSlideUp 0.55s ease both;
}
.signal-badge-bullish {
    background: linear-gradient(135deg, rgba(46, 160, 67, 0.24), rgba(46, 160, 67, 0.08));
    border: 1.5px solid #3fb950;
    color: #56d364;
    animation: fadeSlideUp 0.5s ease both, signalGlowBull 3s ease-in-out infinite;
}
.signal-badge-bearish {
    background: linear-gradient(135deg, rgba(248, 81, 73, 0.24), rgba(248, 81, 73, 0.08));
    border: 1.5px solid #f85149;
    color: #ff7b72;
    animation: fadeSlideUp 0.5s ease both, signalGlowBear 3s ease-in-out infinite;
}
.signal-badge-neutral {
    background: linear-gradient(135deg, rgba(210, 153, 34, 0.24), rgba(210, 153, 34, 0.08));
    border: 1.5px solid #d29922;
    color: #e3b341;
    animation: fadeSlideUp 0.5s ease both, signalGlowNeutral 3s ease-in-out infinite;
}

/* Probability Split Bar */
.prob-wrap {
    margin-top: 14px;
    padding: 12px 14px;
    border-radius: 11px;
    background: rgba(17, 24, 39, 0.72);
    border: 1px solid rgba(48, 62, 87, 0.6);
}
.prob-labels {
    display: flex;
    justify-content: space-between;
    font-size: 0.78rem;
    font-family: 'JetBrains Mono', monospace;
    font-weight: 600;
    margin-bottom: 7px;
}
.prob-track {
    display: flex;
    width: 100%;
    height: 10px;
    border-radius: 999px;
    overflow: hidden;
    background: #1f2937;
    transform-origin: left center;
    animation: barGrow 0.75s cubic-bezier(0.22, 1, 0.36, 1) both;
}
.prob-bull {
    background: linear-gradient(90deg, #238636, #3fb950);
    transition: width 0.6s ease;
}
.prob-bear {
    background: linear-gradient(90deg, #f85149, #da3633);
    transition: width 0.6s ease;
}

/* Compact Model CV Health Strip */
.cv-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px;
    margin-top: 12px;
}
.cv-mini {
    background: rgba(17, 24, 39, 0.75);
    border: 1px solid rgba(48, 62, 87, 0.6);
    border-radius: 10px;
    padding: 10px 12px;
    text-align: center;
    transition: border-color 0.2s ease, transform 0.2s ease;
}
.cv-mini:hover {
    border-color: #58a6ff;
    transform: translateY(-2px);
}
.cv-mini-label {
    color: #94a3b8;
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 0.6px;
    font-weight: 600;
}
.cv-mini-val {
    color: #e6edf3;
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.05rem;
    font-weight: 700;
    margin-top: 3px;
}

/* Factor Attribution Cards */
.driver-card {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    padding: 11px 15px;
    border-radius: 0 10px 10px 0;
    margin-bottom: 9px;
    border: 1px solid rgba(48, 62, 87, 0.45);
    border-left-width: 4px;
    transition: transform 0.2s ease, background 0.2s ease;
    animation: driverSlideIn 0.45s cubic-bezier(0.22, 1, 0.36, 1) both;
}
.driver-card:hover {
    transform: translateX(4px);
}
.driver-bull {
    background: rgba(46, 160, 67, 0.09);
    border-left-color: #3fb950;
}
.driver-bull:hover {
    background: rgba(46, 160, 67, 0.15);
}
.driver-bear {
    background: rgba(248, 81, 73, 0.09);
    border-left-color: #f85149;
}
.driver-bear:hover {
    background: rgba(248, 81, 73, 0.15);
}
.driver-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.76rem;
    font-weight: 600;
    color: #c9d1d9;
    background: rgba(15, 23, 42, 0.7);
    border: 1px solid rgba(48, 62, 87, 0.65);
    padding: 3px 9px;
    border-radius: 999px;
    white-space: nowrap;
}

/* Support / Resistance Price Position Bar */
.levels-bar-card {
    margin-top: 14px;
    padding: 14px 16px;
    border-radius: 12px;
    background: rgba(17, 24, 39, 0.72);
    border: 1px solid rgba(48, 62, 87, 0.65);
}
.levels-track {
    position: relative;
    height: 8px;
    border-radius: 999px;
    background: linear-gradient(90deg, #3fb950 0%, #58a6ff 50%, #f85149 100%);
    margin: 14px 0 8px 0;
}
.levels-marker {
    position: absolute;
    top: -5px;
    width: 18px;
    height: 18px;
    border-radius: 50%;
    background: #f8fafc;
    border: 3px solid #3b82f6;
    box-shadow: 0 0 12px rgba(88, 166, 255, 0.8);
    transform: translateX(-50%);
    transition: left 0.6s cubic-bezier(0.22, 1, 0.36, 1);
}
.levels-endpoints {
    display: flex;
    justify-content: space-between;
    font-size: 0.74rem;
    font-family: 'JetBrains Mono', monospace;
    color: #94a3b8;
}

/* Polished Section Card Styling for Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 10px;
    padding: 4px 2px 8px 2px;
}
.stTabs [data-baseweb="tab"] {
    background: rgba(17, 24, 39, 0.85);
    border: 1px solid rgba(48, 62, 87, 0.75);
    border-radius: 10px;
    padding: 9px 18px;
    color: #94a3b8;
    font-weight: 600;
    transition: transform 0.2s ease, border-color 0.2s ease, color 0.2s ease, background 0.2s ease;
}
.stTabs [data-baseweb="tab"]:hover {
    color: #e6edf3;
    border-color: rgba(88, 166, 255, 0.55);
    transform: translateY(-1px);
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(37, 99, 235, 0.28), rgba(99, 102, 241, 0.18)) !important;
    border-color: #58a6ff !important;
    color: #79c0ff !important;
    box-shadow: 0 4px 16px rgba(56, 139, 253, 0.2);
}

/* Sidebar Title Accent */
.sidebar-brand {
    padding: 10px 14px;
    border-radius: 12px;
    background: linear-gradient(135deg, rgba(56, 139, 253, 0.15), rgba(163, 113, 247, 0.10));
    border: 1px solid rgba(88, 166, 255, 0.35);
    margin-bottom: 14px;
}
.sidebar-brand-title {
    font-weight: 800;
    font-size: 1.05rem;
    letter-spacing: 0.4px;
    color: #e6edf3;
}
.sidebar-brand-sub {
    color: #94a3b8;
    font-size: 0.74rem;
    margin-top: 2px;
}

/* Respect Reduced Motion Preferences */
@media (prefers-reduced-motion: reduce) {
    .stApp, .ticker-track, .terminal-header, .terminal-header::before,
    .terminal-header::after, .title-gradient, .live-dot, .kpi-card,
    .signal-badge, .prob-track, .driver-card {
        animation: none !important;
        transition: none !important;
    }
}
</style>
"""

st.html(TERMINAL_CSS)


def _style_plotly_fig(fig: go.Figure, title: str = "", height: int = 380, hovermode: str = "closest") -> go.Figure:
    """Apply consistent dark quantitative terminal styling to Plotly figures."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#e6edf3")) if title else None,
        paper_bgcolor="rgba(13, 19, 31, 0.72)",
        plot_bgcolor="rgba(17, 24, 39, 0.78)",
        font=dict(color="#c9d1d9", family="Inter, sans-serif", size=12),
        height=height,
        hovermode=hovermode,
        hoverlabel=dict(bgcolor="#111827", bordercolor="#3b82f6", font=dict(color="#f1f5f9", family="JetBrains Mono, monospace")),
        margin=dict(l=20, r=20, t=44 if title else 24, b=24),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, bgcolor="rgba(0,0,0,0)")
    )
    fig.update_xaxes(gridcolor="rgba(51, 65, 85, 0.45)", zerolinecolor="rgba(71, 85, 105, 0.6)")
    fig.update_yaxes(gridcolor="rgba(51, 65, 85, 0.45)", zerolinecolor="rgba(71, 85, 105, 0.6)")
    return fig


def _fmt_macro(m_snap: dict, key: str, fmt: str, prefix: str = ""):
    entry = m_snap.get(key)
    if not entry or entry.get("value") is None:
        return "N/A", None
    return f"{prefix}{format(entry['value'], fmt)}", float(entry.get("change_pct", 0.0))


def _delta_pill_html(chg: float | None, suffix: str = "", invert_color: bool = False) -> str:
    if chg is None:
        return '<span class="delta-pill delta-flat">Unavailable</span>'
    is_good = chg <= 0 if invert_color else chg >= 0
    cls = "delta-up" if is_good else "delta-dn"
    arrow = "▲" if chg > 0 else ("▼" if chg < 0 else "•")
    return f'<span class="delta-pill {cls}">{arrow} {chg:+.2f}%{suffix}</span>'


@st.cache_resource
def get_system_components():
    """Cache the quantitative data loader, predictor, and EDA engine singletons."""
    loader = IndianMarketDataLoader()
    predictor = LiveIndianMarketPredictor(data_loader=loader)
    backtester = DirectionalStrategyBacktester()
    eda_engine = InvestigativeDataScienceEngine()
    return loader, predictor, backtester, eda_engine


loader, predictor, backtester, eda_engine = get_system_components()


@st.cache_data(ttl=300, show_spinner=False)
def load_market_and_factors(
    ticker: str,
    period: str,
    start_date: str | None,
    end_date: str | None,
    cache_nonce: int = 0
):
    """Cache target OHLCV, aligned macro series, and engineered factors across tabs."""
    target_df, macro_df = loader.fetch_comprehensive_dataset(
        ticker, period=period, start_date=start_date, end_date=end_date, force_refresh=(cache_nonce > 0)
    )
    features_df = predictor.factor_engine.calculate_factors(target_df, macro_df)
    return target_df, macro_df, features_df


# ==============================================================================
# SIDEBAR: Target Asset Selector, Date Horizon & Factor Choice
# ==============================================================================
with st.sidebar:
    st.html("""
<div class="sidebar-brand">
    <div class="sidebar-brand-title">BHARATQUANT LAB</div>
    <div class="sidebar-brand-sub">NSE Multi-Factor ANN Terminal</div>
</div>
""")

    st.markdown("#### :material/candlestick_chart: Market navigator")
    selection_mode = st.radio(
        "Asset selection method",
        ["Preset Indian Watchlist", "Custom NSE Symbol"],
        label_visibility="collapsed"
    )

    if selection_mode == "Preset Indian Watchlist":
        selected_name = st.selectbox("Select benchmark / stock", list(INDIAN_TICKERS.keys()), index=0)
        selected_ticker = INDIAN_TICKERS[selected_name]
    else:
        custom_input = st.text_input(
            "Enter NSE ticker (e.g., WIPRO.NS, AXISBANK.NS)",
            value="WIPRO.NS"
        ).strip().upper()
        if custom_input and not custom_input.endswith(".NS") and not custom_input.startswith("^"):
            selected_ticker = f"{custom_input}.NS"
        else:
            selected_ticker = custom_input or "^NSEI"
        selected_name = selected_ticker

    st.markdown("#### :material/calendar_month: Training data horizon")
    date_mode = st.radio(
        "Date range selection",
        ["Preset Period", "Custom Year-to-Year"],
        index=0,
        label_visibility="collapsed"
    )

    start_date = None
    end_date = None
    lookback_period = "3y"

    if date_mode == "Preset Period":
        lookback_period = st.selectbox("Historical horizon", ["1y", "2y", "3y", "5y"], index=2)
    else:
        current_year = datetime.now().year
        y_col1, y_col2 = st.columns(2)
        with y_col1:
            start_year = st.number_input("Start year", min_value=2018, max_value=current_year, value=min(2021, current_year), step=1)
        with y_col2:
            end_year = st.number_input("End year", min_value=start_year, max_value=current_year, value=current_year, step=1)

        start_date = f"{start_year}-01-01"
        end_date = f"{end_year}-12-31"
        st.caption(f"Training range: `{start_date}` to `{end_date}`")

    st.markdown("#### :material/hub: ANN factor selection")
    factor_families = predictor.factor_engine.get_factor_families()

    with st.expander("Factor families", expanded=True, icon=":material/layers:"):
        sel_families = []
        for fam_name in factor_families.keys():
            if st.checkbox(fam_name, value=True):
                sel_families.append(fam_name)

    all_family_factors = []
    for fam in sel_families:
        all_family_factors.extend(factor_families[fam])
    if not all_family_factors:
        all_family_factors = [f for fam in factor_families.values() for f in fam]

    with st.expander("Fine-tuned feature overrides", expanded=False, icon=":material/tune:"):
        active_factors = st.multiselect(
            "Included features in neural network",
            options=all_family_factors,
            default=all_family_factors
        )

    if not active_factors:
        st.warning("At least one factor is required; defaulting to all active family factors.", icon=":material/warning:")
        active_factors = all_family_factors

    st.caption(f"Active ANN features: **{len(active_factors)}**")

    st.markdown("#### :material/settings: Signal settings")
    rebalance_threshold = st.slider("Confidence threshold (%)", min_value=50, max_value=70, value=55, step=1)
    force_refresh = st.checkbox("Retrain & bypass cache", value=False)

# ==============================================================================
# MAIN HEADER & PREDICTION EXECUTION
# ==============================================================================
safe_name = html.escape(selected_name)
safe_ticker = html.escape(selected_ticker)
time_display = f"{start_date} to {end_date}" if start_date else lookback_period
safe_horizon = html.escape(time_display)

st.html(f"""
<div class="terminal-header">
    <div class="header-row">
        <div>
            <div class="title-gradient">BHARATQUANT TERMINAL</div>
            <div class="header-subtitle">
                Multi-Factor ANN Market Direction Engine &bull;
                Target: <span class="chip-target">{safe_name} ({safe_ticker})</span> &bull;
                Horizon: <span class="chip-horizon">{safe_horizon}</span>
            </div>
        </div>
        <div class="live-pill">
            <span class="live-dot"></span>
            ANN ACTIVE &bull; {len(active_factors)} FACTORS
        </div>
    </div>
</div>
""")

col_btn, col_info = st.columns([1.2, 2.8], vertical_alignment="center")
with col_btn:
    run_predict = st.button("Run real-time prediction", icon=":material/bolt:", type="primary", width="stretch", key="run_predict")

should_refresh = force_refresh or run_predict
if "refresh_nonce" not in st.session_state:
    st.session_state["refresh_nonce"] = 0
if should_refresh:
    st.session_state["refresh_nonce"] += 1

with st.spinner(f"Ingesting market quotes, computing {len(active_factors)} factors, and running ANN inference for {selected_ticker}..."):
    try:
        shared_target_df, shared_macro_df, shared_features_df = load_market_and_factors(
            selected_ticker,
            lookback_period,
            start_date,
            end_date,
            cache_nonce=st.session_state["refresh_nonce"] if should_refresh else 0
        )
        prediction = predictor.predict_market_direction(
            selected_ticker,
            selected_factors=active_factors,
            period=lookback_period,
            start_date=start_date,
            end_date=end_date,
            confidence_threshold=rebalance_threshold / 100.0,
            force_refresh=should_refresh
        )
    except Exception as e:
        st.error(f"Failed to generate prediction for {selected_ticker}: {e}", icon=":material/error:")
        st.stop()

m_metrics = prediction.get("model_metrics", {})
with col_info:
    if m_metrics:
        st.caption(
            f"Last updated: `{prediction.get('timestamp', 'N/A')}` · "
            f"Walk-forward CV accuracy: **{m_metrics.get('cv_accuracy', 0) * 100:.1f}%** · "
            f"Regime: **{prediction.get('market_regime', 'N/A')}**"
        )

# ==============================================================================
# SCROLLING LIVE MARKET MARQUEE & KPI CARDS
# ==============================================================================
m_snap = prediction.get("macro_snapshot", {})
vix_txt, vix_chg = _fmt_macro(m_snap, "vix", ".2f")
usdinr_txt, usdinr_chg = _fmt_macro(m_snap, "usdinr", ".2f", "₹")
crude_txt, crude_chg = _fmt_macro(m_snap, "crude", ".2f", "$")
sp_txt, sp_chg = _fmt_macro(m_snap, "sp500", ",.1f")

curr_price = prediction["current_price"]
pct_chg = prediction["pct_change"]
signal = prediction["signal"]
conf = prediction["confidence_pct"]
prob_bull = prediction["prob_bullish"]
prob_bear = prediction["prob_bearish"]


def _marquee_item(sym: str, val: str, chg: float | None) -> str:
    if chg is None:
        return f'<span class="ticker-item"><span class="ticker-sym">{html.escape(sym)}</span> {html.escape(val)} <span class="ticker-flat">--</span></span>'
    cls = "ticker-up" if chg > 0 else ("ticker-dn" if chg < 0 else "ticker-flat")
    return f'<span class="ticker-item"><span class="ticker-sym">{html.escape(sym)}</span> {html.escape(val)} <span class="{cls}">{chg:+.2f}%</span></span>'


marquee_entries = "".join([
    _marquee_item(selected_ticker, f"₹{curr_price:,.2f}", pct_chg),
    _marquee_item("INDIA VIX", vix_txt, vix_chg),
    _marquee_item("USD/INR", usdinr_txt, usdinr_chg),
    _marquee_item("BRENT", crude_txt, crude_chg),
    _marquee_item("S&P 500", sp_txt, sp_chg),
    _marquee_item("SIGNAL", f"{signal} ({conf:.1f}%)", None),
    _marquee_item("REGIME", prediction.get("market_regime", "N/A"), None),
])

st.html(f"""
<div class="ticker-wrap">
    <div class="ticker-track">
        {marquee_entries}{marquee_entries}
    </div>
</div>
""")

p_accent = "#3fb950" if pct_chg >= 0 else "#f85149"
v_accent = "#58a6ff" if vix_chg is None else ("#f85149" if vix_chg > 0 else "#3fb950")
u_accent = "#58a6ff" if usdinr_chg is None else ("#f85149" if usdinr_chg > 0 else "#3fb950")
c_accent = "#bc8cff" if crude_chg is None else ("#f85149" if crude_chg > 0 else "#3fb950")
s_accent = "#58a6ff" if sp_chg is None else ("#3fb950" if sp_chg >= 0 else "#f85149")

kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
with kpi1:
    st.html(f"""
<div class="kpi-card" style="--accent: {p_accent}; animation-delay: 0.04s;">
    <div class="kpi-label">{safe_ticker} close</div>
    <div class="kpi-value" style="color: {p_accent};">₹{curr_price:,.2f}</div>
    {_delta_pill_html(pct_chg, " today")}
</div>
""")
with kpi2:
    st.html(f"""
<div class="kpi-card" style="--accent: {v_accent}; animation-delay: 0.10s;">
    <div class="kpi-label">India VIX (fear)</div>
    <div class="kpi-value">{vix_txt}</div>
    {_delta_pill_html(vix_chg, " shift", invert_color=True)}
</div>
""")
with kpi3:
    st.html(f"""
<div class="kpi-card" style="--accent: {u_accent}; animation-delay: 0.16s;">
    <div class="kpi-label">USD / INR</div>
    <div class="kpi-value">{usdinr_txt}</div>
    {_delta_pill_html(usdinr_chg, "", invert_color=True)}
</div>
""")
with kpi4:
    st.html(f"""
<div class="kpi-card" style="--accent: {c_accent}; animation-delay: 0.22s;">
    <div class="kpi-label">Brent crude ($/bbl)</div>
    <div class="kpi-value">{crude_txt}</div>
    {_delta_pill_html(crude_chg, "", invert_color=True)}
</div>
""")
with kpi5:
    st.html(f"""
<div class="kpi-card" style="--accent: {s_accent}; animation-delay: 0.28s;">
    <div class="kpi-label">US S&amp;P 500 cues</div>
    <div class="kpi-value">{sp_txt}</div>
    {_delta_pill_html(sp_chg, " overnight")}
</div>
""")

st.space("small")

# ==============================================================================
# TOP-LEVEL NAVIGATION TABS
# ==============================================================================
main_tab1, main_tab2, main_tab3, main_tab4 = st.tabs([
    ":material/bolt: Direction predictor",
    ":material/science: Data science lab",
    ":material/show_chart: Strategy backtest",
    ":material/history: Audit logs"
])

# ==============================================================================
# TAB 1: DIRECTION PREDICTOR & TECHNICAL SIGNALS
# ==============================================================================
with main_tab1:
    col_gauge, col_details = st.columns([1.15, 1.85], gap="medium")

    with col_gauge:
        st.subheader("Directional probability gauge", icon=":material/speed:")

        gauge_fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob_bull,
            number={"suffix": "%", "font": {"size": 34, "color": "#f1f5f9", "family": "JetBrains Mono, monospace"}},
            title={"text": "Bullish Probability", "font": {"size": 12, "color": "#94a3b8"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#64748b", "tickfont": {"color": "#94a3b8", "size": 10}},
                "bar": {"color": "#3fb950" if prob_bull >= 50 else "#f85149", "thickness": 0.28},
                "bgcolor": "rgba(17, 24, 39, 0.85)",
                "borderwidth": 1,
                "bordercolor": "#1f2a3d",
                "steps": [
                    {"range": [0, 45], "color": "rgba(248, 81, 73, 0.24)"},
                    {"range": [45, 55], "color": "rgba(210, 153, 34, 0.22)"},
                    {"range": [55, 100], "color": "rgba(63, 185, 80, 0.24)"}
                ],
                "threshold": {
                    "line": {"color": "#f8fafc", "width": 3},
                    "thickness": 0.86,
                    "value": prob_bull
                }
            }
        ))
        gauge_fig.update_layout(
            paper_bgcolor="rgba(13, 19, 31, 0.65)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=20, r=20, t=34, b=8),
            height=245
        )
        st.plotly_chart(gauge_fig, width="stretch", alt="Bullish probability gauge chart")

        if signal == "BULLISH":
            badge_cls = "signal-badge-bullish"
            sig_icon = "▲"
        elif signal == "BEARISH":
            badge_cls = "signal-badge-bearish"
            sig_icon = "▼"
        else:
            badge_cls = "signal-badge-neutral"
            sig_icon = "◆"

        safe_regime = html.escape(prediction["market_regime"])
        st.html(f"""
<div class="signal-badge {badge_cls}">
    {sig_icon} {html.escape(signal)} &bull; {conf:.1f}%
</div>
<div class="prob-wrap">
    <div class="prob-labels">
        <span style="color: #3fb950;">BULLISH {prob_bull:.1f}%</span>
        <span style="color: #f85149;">BEARISH {prob_bear:.1f}%</span>
    </div>
    <div class="prob-track">
        <div class="prob-bull" style="width: {max(0.0, min(100.0, prob_bull)):.1f}%;"></div>
        <div class="prob-bear" style="width: {max(0.0, min(100.0, prob_bear)):.1f}%;"></div>
    </div>
    <div style="text-align: center; color: #94a3b8; font-size: 0.78rem; margin-top: 8px;">
        Market regime: <strong style="color: #e6edf3;">{safe_regime}</strong>
    </div>
</div>
""")

        if m_metrics:
            st.html(f"""
<div class="cv-grid">
    <div class="cv-mini">
        <div class="cv-mini-label">CV Acc</div>
        <div class="cv-mini-val" style="color: #58a6ff;">{m_metrics.get('cv_accuracy', 0) * 100:.1f}%</div>
    </div>
    <div class="cv-mini">
        <div class="cv-mini-label">F1</div>
        <div class="cv-mini-val" style="color: #3fb950;">{m_metrics.get('cv_f1', 0) * 100:.1f}%</div>
    </div>
    <div class="cv-mini">
        <div class="cv-mini-label">ROC AUC</div>
        <div class="cv-mini-val" style="color: #bc8cff;">{m_metrics.get('cv_roc_auc', 0) * 100:.1f}%</div>
    </div>
    <div class="cv-mini">
        <div class="cv-mini-label">Samples</div>
        <div class="cv-mini-val">{m_metrics.get('sample_count', 0)}</div>
    </div>
</div>
""")

    with col_details:
        st.subheader("Multi-factor attribution breakdown", icon=":material/analytics:")
        tab_bull, tab_bear, tab_levels = st.tabs([
            ":material/trending_up: Bullish catalysts",
            ":material/trending_down: Bearish headwinds",
            ":material/adjust: Support & resistance"
        ])

        with tab_bull:
            bull_drivers = prediction["attribution"]["bullish_drivers"]
            if bull_drivers:
                cards_html = []
                for idx, b in enumerate(bull_drivers):
                    delay = 0.04 * idx
                    cards_html.append(
                        f'<div class="driver-card driver-bull" style="animation-delay: {delay:.2f}s;">'
                        f'<div><strong style="color: #56d364;">{html.escape(str(b["factor"]))}</strong>'
                        f'<div style="color: #cbd5e1; font-size: 0.84rem; margin-top: 2px;">{html.escape(str(b["desc"]))}</div></div>'
                        f'<span class="driver-val">{html.escape(str(b["value"]))}</span></div>'
                    )
                st.html("".join(cards_html))
            else:
                st.info("No significant bullish catalysts detected in the current candle.", icon=":material/info:")

        with tab_bear:
            bear_drivers = prediction["attribution"]["bearish_drivers"]
            if bear_drivers:
                cards_html = []
                for idx, b in enumerate(bear_drivers):
                    delay = 0.04 * idx
                    cards_html.append(
                        f'<div class="driver-card driver-bear" style="animation-delay: {delay:.2f}s;">'
                        f'<div><strong style="color: #ff7b72;">{html.escape(str(b["factor"]))}</strong>'
                        f'<div style="color: #cbd5e1; font-size: 0.84rem; margin-top: 2px;">{html.escape(str(b["desc"]))}</div></div>'
                        f'<span class="driver-val">{html.escape(str(b["value"]))}</span></div>'
                    )
                st.html("".join(cards_html))
            else:
                st.info("No significant bearish headwinds detected in the current candle.", icon=":material/info:")

        with tab_levels:
            lv = prediction["levels"]
            l_col1, l_col2, l_col3 = st.columns(3)
            with l_col1:
                st.metric("Support 1 (S1)", f"₹{lv['support_1']:,.2f}", border=True)
                st.metric("Support 2 (S2)", f"₹{lv['support_2']:,.2f}", border=True)
            with l_col2:
                st.metric("Central pivot", f"₹{lv['pivot']:,.2f}", border=True)
                st.metric("ATR stop-loss band", f"±₹{lv['atr_stop_loss_dist']:,.2f}", border=True)
            with l_col3:
                st.metric("Resistance 1 (R1)", f"₹{lv['resistance_1']:,.2f}", border=True)
                st.metric("Resistance 2 (R2)", f"₹{lv['resistance_2']:,.2f}", border=True)

            s2 = float(lv["support_2"])
            r2 = float(lv["resistance_2"])
            span = max(r2 - s2, 1e-6)
            pos_pct = max(2.0, min(98.0, ((curr_price - s2) / span) * 100.0))
            st.html(f"""
<div class="levels-bar-card">
    <div style="display: flex; justify-content: space-between; font-size: 0.78rem; color: #cbd5e1;">
        <span>Price position inside pivot range</span>
        <strong style="font-family: 'JetBrains Mono', monospace; color: #79c0ff;">₹{curr_price:,.2f}</strong>
    </div>
    <div class="levels-track">
        <div class="levels-marker" style="left: {pos_pct:.1f}%;"></div>
    </div>
    <div class="levels-endpoints">
        <span>S2: ₹{s2:,.2f}</span>
        <span>Pivot: ₹{lv['pivot']:,.2f}</span>
        <span>R2: ₹{r2:,.2f}</span>
    </div>
</div>
""")

    st.space("small")
    st.subheader("Candlestick price action & technical overlays", icon=":material/candlestick_chart:")

    target_df = shared_target_df.tail(252)
    if not target_df.empty:
        c = target_df["Close"]
        ema_21 = c.ewm(span=21, adjust=False).mean()
        ema_50 = c.ewm(span=50, adjust=False).mean()
        ema_200 = c.ewm(span=200, adjust=False).mean()

        sma_20 = c.rolling(20).mean()
        std_20 = c.rolling(20).std()
        bb_hi = sma_20 + 2 * std_20
        bb_lo = sma_20 - 2 * std_20

        chart_fig = make_subplots(
            rows=2, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.05,
            row_heights=[0.74, 0.26],
            subplot_titles=(f"{selected_ticker} Candlestick with EMA Ribbons & Bollinger Bands", "Volume Dynamics")
        )

        chart_fig.add_trace(go.Candlestick(
            x=target_df.index,
            open=target_df["Open"],
            high=target_df["High"],
            low=target_df["Low"],
            close=target_df["Close"],
            name="Price",
            increasing_line_color="#3fb950",
            decreasing_line_color="#f85149"
        ), row=1, col=1)

        chart_fig.add_trace(go.Scatter(x=target_df.index, y=ema_21, line=dict(color="#58a6ff", width=1.6), name="EMA 21"), row=1, col=1)
        chart_fig.add_trace(go.Scatter(x=target_df.index, y=ema_50, line=dict(color="#d29922", width=1.6), name="EMA 50"), row=1, col=1)
        chart_fig.add_trace(go.Scatter(x=target_df.index, y=ema_200, line=dict(color="#bc8cff", width=1.6), name="EMA 200"), row=1, col=1)

        chart_fig.add_trace(go.Scatter(x=target_df.index, y=bb_hi, line=dict(color="rgba(148, 163, 184, 0.42)", width=1, dash="dot"), name="BB Upper"), row=1, col=1)
        chart_fig.add_trace(go.Scatter(x=target_df.index, y=bb_lo, line=dict(color="rgba(148, 163, 184, 0.42)", width=1, dash="dot"), fill="tonexty", fillcolor="rgba(88, 166, 255, 0.05)", name="BB Lower"), row=1, col=1)

        vol_colors = np.where(target_df["Close"] >= target_df["Open"], "#3fb950", "#f85149")
        chart_fig.add_trace(go.Bar(
            x=target_df.index,
            y=target_df["Volume"],
            marker_color=vol_colors,
            opacity=0.65,
            name="Volume"
        ), row=2, col=1)

        _style_plotly_fig(chart_fig, height=520, hovermode="x unified")
        chart_fig.update_layout(xaxis_rangeslider_visible=False)
        st.plotly_chart(chart_fig, width="stretch", alt=f"Candlestick and volume chart for {selected_ticker}")

# ==============================================================================
# TAB 2: INVESTIGATIVE DATA SCIENCE & CORRELATION LAB
# ==============================================================================
with main_tab2:
    st.subheader("Exploratory data science & multi-asset lab", icon=":material/science:")
    st.caption(
        f"Statistical distributions, cross-asset correlations, factor predictive power, and calendar seasonality for **{selected_name} ({selected_ticker})**."
    )

    eda_target = shared_target_df
    eda_macro = shared_macro_df
    eda_features = shared_features_df
    daily_returns = eda_target["Close"].pct_change().dropna()

    sub_eda1, sub_eda2, sub_eda3, sub_eda4 = st.tabs([
        ":material/grid_on: Cross-asset correlation",
        ":material/bar_chart: Distribution & tail risk",
        ":material/scatter_plot: Factor IC & regression",
        ":material/calendar_today: Seasonality"
    ])

    with sub_eda1:
        corr_col_left, corr_col_right = st.columns([1.2, 1.8], gap="medium")

        with corr_col_left:
            corr_method = st.segmented_control(
                "Correlation method",
                options=["pearson", "spearman"],
                default="pearson",
                key="lab_corr_method"
            ) or "pearson"
            corr_matrix = eda_engine.compute_correlation_matrix(
                eda_target, eda_macro, target_label=selected_ticker, method=corr_method
            )
            st.caption("Pairwise return correlation matrix")
            st.dataframe(
                corr_matrix.style.background_gradient(cmap="coolwarm", vmin=-1.0, vmax=1.0).format("{:+.3f}"),
                height=320,
                width="stretch",
                alt="Cross-asset correlation matrix table"
            )

        with corr_col_right:
            heat_fig = go.Figure(data=go.Heatmap(
                z=corr_matrix.values,
                x=corr_matrix.columns,
                y=corr_matrix.index,
                colorscale="RdBu",
                zmin=-1.0,
                zmax=1.0,
                text=np.round(corr_matrix.values, 2),
                texttemplate="%{text}",
                colorbar=dict(title="Corr")
            ))
            _style_plotly_fig(heat_fig, title=f"Cross-Asset Return Correlation ({corr_method.capitalize()})", height=380)
            st.plotly_chart(heat_fig, width="stretch", alt="Cross-asset return correlation heatmap")

        st.markdown("#### Rolling correlation dynamics (60-day window)")
        st.caption("Track how relationships between the target asset and macro drivers shift across regimes.")

        macro_pick = st.selectbox(
            "Select macro factor",
            list(eda_macro.columns),
            index=0,
            key="rolling_macro_selector"
        )
        if macro_pick:
            roll_series = eda_engine.compute_rolling_correlation(eda_target["Close"], eda_macro[macro_pick], window=60)
            roll_fig = go.Figure()
            roll_fig.add_trace(go.Scatter(
                x=roll_series.index,
                y=roll_series.values,
                mode="lines",
                line=dict(color="#bc8cff", width=2.2),
                fill="tozeroy",
                fillcolor="rgba(188, 140, 255, 0.08)",
                name=f"60d Rolling Corr ({selected_ticker} vs {macro_pick})"
            ))
            roll_fig.add_hline(y=0.0, line_dash="dash", line_color="#8b949e", opacity=0.7)
            _style_plotly_fig(roll_fig, title=f"60-Day Rolling Correlation: {selected_ticker} vs {macro_pick.replace('_', ' ').title()}", height=320, hovermode="x unified")
            roll_fig.update_yaxes(title_text="Correlation", range=[-1.05, 1.05])
            st.plotly_chart(roll_fig, width="stretch", alt="60-day rolling correlation chart")

    with sub_eda2:
        dist_stats = eda_engine.compute_distribution_stats(daily_returns)
        if dist_stats:
            d1, d2, d3, d4, d5 = st.columns(5)
            d1.metric("Daily mean return", f"{dist_stats['mean_daily_return_pct']:+.3f}%", border=True)
            d2.metric("Annualized volatility", f"{dist_stats['annualized_volatility_pct']:.2f}%", border=True)
            d3.metric("Skewness", f"{dist_stats['skewness']:+.3f}", border=True)
            d4.metric("Excess kurtosis", f"{dist_stats['kurtosis']:+.3f}", border=True)
            d5.metric("Historical VaR (95%)", f"{dist_stats['var_95_pct']:+.2f}%", f"CVaR: {dist_stats['cvar_95_pct']:+.2f}%", border=True)

            ret_pct = daily_returns.values * 100.0
            hist_fig = go.Figure()
            hist_fig.add_trace(go.Histogram(
                x=ret_pct,
                nbinsx=60,
                histnorm="probability density",
                name="Empirical Returns",
                marker_color="#58a6ff",
                opacity=0.68
            ))

            ret_std = max(float(np.std(ret_pct)), 1e-9)
            ret_mean = float(np.mean(ret_pct))
            x_grid = np.linspace(ret_pct.min(), ret_pct.max(), 250)
            pdf_curve = (1.0 / (ret_std * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x_grid - ret_mean) / ret_std) ** 2)
            hist_fig.add_trace(go.Scatter(
                x=x_grid,
                y=pdf_curve,
                mode="lines",
                line=dict(color="#f85149", width=2.4),
                name="Fitted Gaussian"
            ))

            _style_plotly_fig(hist_fig, title=f"{selected_ticker} Daily Return Distribution vs Normal Bell Curve", height=390)
            hist_fig.update_xaxes(title_text="Daily Return (%)")
            hist_fig.update_yaxes(title_text="Probability Density")
            st.plotly_chart(hist_fig, width="stretch", alt="Daily return histogram vs normal distribution")

            if not dist_stats["is_normal"]:
                st.warning(
                    f"Jarque-Bera stat: **{dist_stats['jarque_bera_stat']}** (n={dist_stats['count']}) — "
                    f"Non-normal distribution with excess kurtosis of **{dist_stats['kurtosis']:.2f}** (significant fat-tail risk).",
                    title="Normality test: fat tails detected",
                    icon=":material/warning:"
                )
            else:
                st.success(
                    f"Jarque-Bera stat: **{dist_stats['jarque_bera_stat']}** (n={dist_stats['count']}) — Consistent with Gaussian normality.",
                    title="Normality test passed",
                    icon=":material/check_circle:"
                )

    with sub_eda3:
        st.caption("Evaluate whether a factor exhibits predictive power over next-day forward return ($R_{t+1}$).")

        f_candidates = [c for c in eda_features.columns if c not in ["fwd_return", "direction_label", "binary_label", "Close", "Open", "High", "Low", "Volume"]]
        f_pick = st.selectbox("Select factor to test", f_candidates, index=0, key="factor_reg_picker")

        if f_pick:
            reg_dict = eda_engine.analyze_factor_predictability(eda_features, f_pick)
            if reg_dict:
                rc1, rc2, rc3, rc4 = st.columns(4)
                rc1.metric("Information coeff (IC)", f"{reg_dict['information_coefficient']:+.4f}", border=True)
                rc2.metric("Variance explained (R²)", f"{reg_dict['r_squared']:.4f}", border=True)
                rc3.metric("Regression slope (β)", f"{reg_dict['slope']:+.4f}", border=True)
                stat_label = "Significant (p < 0.05)" if reg_dict["is_statistically_significant"] else "Not significant"
                rc4.metric("p-value", f"{reg_dict['p_value']:.4f}", stat_label, border=True)

                x_vals = reg_dict["x_values"]
                y_vals = reg_dict["y_values"] * 100.0
                line_vals = (reg_dict["intercept"] + reg_dict["slope"] * x_vals) * 100.0

                scat_plot = go.Figure()
                scat_plot.add_trace(go.Scatter(
                    x=x_vals,
                    y=y_vals,
                    mode="markers",
                    marker=dict(color="#58a6ff", size=6, opacity=0.55),
                    name="Daily Observations"
                ))
                scat_plot.add_trace(go.Scatter(
                    x=x_vals,
                    y=line_vals,
                    mode="lines",
                    line=dict(color="#f85149", width=2.4),
                    name="OLS Linear Fit"
                ))
                _style_plotly_fig(scat_plot, title=f"{f_pick} vs Next-Day Return (Rank IC: {reg_dict['information_coefficient']:+.4f})", height=380)
                scat_plot.update_xaxes(title_text=f"{f_pick} Value")
                scat_plot.update_yaxes(title_text="Next-Day Forward Return (%)")
                st.plotly_chart(scat_plot, width="stretch", alt=f"Scatter regression of {f_pick} against next-day return")

        st.markdown("#### All factors ranked by Information Coefficient")
        ic_table = eda_engine.compute_factor_rank_ic_table(eda_features)
        if not ic_table.empty:
            st.dataframe(
                ic_table.style.background_gradient(subset=["Information Coefficient (IC)"], cmap="coolwarm", vmin=-0.15, vmax=0.15),
                height=340,
                width="stretch",
                hide_index=True,
                alt="Factor Information Coefficient ranking table"
            )

    with sub_eda4:
        cal_stats = eda_engine.compute_seasonality_stats(daily_returns)
        dow_df = cal_stats["day_of_week"]
        moy_df = cal_stats["month_of_year"]

        sc1, sc2 = st.columns(2, gap="medium")
        with sc1:
            if not dow_df.empty:
                dow_bar = go.Figure(data=go.Bar(
                    x=dow_df.index,
                    y=dow_df["Mean"],
                    marker_color=["#3fb950" if v >= 0 else "#f85149" for v in dow_df["Mean"]],
                    text=[f"{v:+.2f}% (Win: {w:.0f}%)" for v, w in zip(dow_df["Mean"], dow_df["WinRate"])],
                    textposition="outside"
                ))
                _style_plotly_fig(dow_bar, title="Average Daily Return by Day of Week", height=360)
                dow_bar.update_yaxes(title_text="Mean Return (%)")
                st.plotly_chart(dow_bar, width="stretch", alt="Day of week average return chart")
            else:
                st.info("Insufficient data for day-of-week seasonality.", icon=":material/info:")

        with sc2:
            if not moy_df.empty:
                moy_bar = go.Figure(data=go.Bar(
                    x=moy_df.index,
                    y=moy_df["Mean"],
                    marker_color=["#3fb950" if v >= 0 else "#f85149" for v in moy_df["Mean"]],
                    text=[f"{v:+.2f}%" for v in moy_df["Mean"]],
                    textposition="outside"
                ))
                _style_plotly_fig(moy_bar, title="Average Return by Month of Year", height=360)
                moy_bar.update_yaxes(title_text="Mean Return (%)")
                st.plotly_chart(moy_bar, width="stretch", alt="Monthly average return chart")
            else:
                st.info("Insufficient data for monthly seasonality.", icon=":material/info:")

# ==============================================================================
# TAB 3: STRATEGY BACKTEST PERFORMANCE
# ==============================================================================
with main_tab3:
    st.subheader("Quantitative strategy backtest", icon=":material/show_chart:")
    st.caption(
        f"Long-only simulation for **{selected_ticker}** using a 1-day causal shift and 0.05% transaction cost. "
        "Because this evaluates the trained model across the selected training window, treat the curve as "
        "in-sample fit alongside the walk-forward CV metrics."
    )

    with st.spinner("Simulating directional execution..."):
        try:
            factor_hist = shared_features_df
            model_obj = predictor.get_or_train_model(
                selected_ticker,
                selected_factors=active_factors,
                period=lookback_period,
                start_date=start_date,
                end_date=end_date,
                features_df=factor_hist
            )

            sim_results = backtester.run_backtest(
                features_df=factor_hist,
                model_engine=model_obj,
                confidence_threshold=rebalance_threshold / 100.0
            )

            b_metrics = sim_results["metrics"]
            sim_df = sim_results["simulation_df"]

            bk1, bk2, bk3, bk4, bk5 = st.columns(5)
            bk1.metric("Strategy return", f"{b_metrics['strategy_total_return_pct']:+.2f}%", f"Benchmark: {b_metrics['benchmark_total_return_pct']:+.2f}%", border=True)
            bk2.metric("Strategy CAGR", f"{b_metrics['strategy_cagr_pct']:+.2f}%", f"Benchmark: {b_metrics['benchmark_cagr_pct']:+.2f}%", border=True)
            bk3.metric("Sharpe ratio", f"{b_metrics['strategy_sharpe']:.2f}", f"Benchmark: {b_metrics['benchmark_sharpe']:.2f}", border=True)
            bk4.metric("Max drawdown", f"{b_metrics['strategy_max_drawdown_pct']:.2f}%", f"Benchmark: {b_metrics['benchmark_max_drawdown_pct']:.2f}%", border=True)
            bk5.metric("Win rate", f"{b_metrics['win_rate_pct']:.1f}%", f"Exposure: {b_metrics['exposure_pct']}%", border=True)

            eq_fig = go.Figure()
            eq_fig.add_trace(go.Scatter(
                x=sim_df.index,
                y=sim_df["cum_strategy"],
                mode="lines",
                line=dict(color="#3fb950", width=2.5),
                fill="tozeroy",
                fillcolor="rgba(63, 185, 80, 0.08)",
                name="ANN Quantitative Strategy"
            ))
            eq_fig.add_trace(go.Scatter(
                x=sim_df.index,
                y=sim_df["cum_benchmark"],
                mode="lines",
                line=dict(color="#58a6ff", width=1.9, dash="dash"),
                name="Benchmark (Buy & Hold)"
            ))

            _style_plotly_fig(eq_fig, title=f"Cumulative Growth of ₹1.00 Invested ({selected_ticker})", height=420, hovermode="x unified")
            eq_fig.update_yaxes(title_text="Portfolio Multiple (₹)")
            st.plotly_chart(eq_fig, width="stretch", alt="Strategy vs benchmark equity curve")

        except Exception as e:
            st.warning(f"Could not complete backtest simulation: {e}", icon=":material/warning:")

# ==============================================================================
# TAB 4: AUDIT LOGS
# ==============================================================================
with main_tab4:
    st.subheader("Automated prediction audit logs", icon=":material/history:")
    log_file = os.path.join(root_dir, "predictions_log.csv")
    if os.path.exists(log_file):
        try:
            audit_df = pd.read_csv(log_file).tail(30).iloc[::-1]
            st.caption(f"Showing the most recent {len(audit_df)} recorded predictions.")
            st.dataframe(audit_df, width="stretch", hide_index=True, alt="Prediction audit log table")
        except Exception as e:
            st.warning(f"Could not read prediction audit log: {e}", icon=":material/warning:")
    else:
        st.info("No prediction logs recorded yet. Run `automated_runner.py` to start logging.", icon=":material/info:")
