import streamlit as st
import pandas as pd
import plotly.express as px

# -----------------------------
# Cache clearing button
# -----------------------------
if st.button("Clear Cache"):
    st.cache_data.clear()
    st.cache_resource.clear()
    st.rerun()

# -----------------------------
# Data loading
# -----------------------------
@st.cache_data
def load_data():
    beh = pd.read_csv(
        "data/curated/investor_behavior_features.csv", parse_dates=["date"]
    )
    drift = pd.read_csv("data/curated/drift_signals.csv", parse_dates=["date"])
    risk = pd.read_csv("data/curated/risk_metrics.csv", parse_dates=["date"])
    try:
        mlscores = pd.read_csv(
            "data/curated/ml_future_risk_scores.csv", parse_dates=["date"]
        )
    except FileNotFoundError:
        mlscores = pd.DataFrame(columns=["user_id", "date", "future_high_risk_prob"])
    
    try:
        segments = pd.read_csv(
            "data/curated/investor_segments.csv", parse_dates=["date"]
        )
    except FileNotFoundError:
        segments = pd.DataFrame(columns=["user_id", "date", "risk_state", "segment"])

    return beh, drift, risk, mlscores, segments


beh, drift, risk, mlscores, segments = load_data()
beh = beh.sort_values(["user_id", "date"])
drift = drift.sort_values(["user_id", "date"])
risk = risk.sort_values(["user_id", "date"])
mlscores = mlscores.sort_values(["user_id", "date"])

# -----------------------------
# Sidebar and filters
# -----------------------------
st.sidebar.title("Risk Dashboard v3")
st.title("Risk Dashboard v3")

investor_ids = sorted(beh["user_id"].unique())
user_id = st.sidebar.selectbox("Select Investor", investor_ids)

behu = beh[beh["user_id"] == user_id].copy()
driftu = drift[drift["user_id"] == user_id].copy()
risku = risk[risk["user_id"] == user_id].copy()
mlu = mlscores[mlscores["user_id"] == user_id].copy()

if mlu.empty:
    mlu = risku[["user_id", "date"]].copy()
    mlu["future_high_risk_prob"] = 0.0

latest_beh = behu.iloc[-1]
latest_drift = driftu.iloc[-1]
latest_risk = risku.iloc[-1]
latest_ml = mlu.iloc[-1]

freq_recent_col = "freq_30d" if "freq_30d" in behu.columns else "freq_7d"
pnl_vol_col = "pnl_vol_30d" if "pnl_vol_30d" in risku.columns else "pnl_vol_7d"

tab_overview, tab_behavior, tab_drift, tab_segments = st.tabs(
    ["Overview", "Behavior & P&L Volatility", "Drift Alerts", "Segmented Investors"]
)

# -----------------------------
# Overview tab
# -----------------------------
with tab_overview:
    st.subheader(f"Investor {user_id} Overview")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Risk State", latest_drift["risk_state"])
    col2.metric(
        "Recent Trades 30d",
        int(latest_beh.get("freq_30d", latest_beh.get("freq_7d", 0))),
    )
    col3.metric("Concentration HHI", f"{latest_beh['concentration_hhi']:.2f}")
    col4.metric(
        "Future High-Risk Prob 7d",
        f"{latest_ml.get('future_high_risk_prob', 0.0):.2f}",
    )

    st.markdown("### Performance")
    fig_pnl = px.line(risku, x="date", y="cum_pnl", title="Cumulative P&L")
    st.plotly_chart(fig_pnl, use_container_width=True)

    fig_dd = px.line(risku, x="date", y="drawdown", title="Drawdown")
    st.plotly_chart(fig_dd, use_container_width=True)

    st.markdown("### Key Risk Metrics (Latest)")
    st.write(
        {
            "daily_pnl": float(latest_risk["daily_pnl"]),
            "pnl_vol_30d": float(latest_risk[pnl_vol_col]),
            "max_drawdown_90d": float(latest_risk["max_drawdown_90d"]),
        }
    )

# -----------------------------
# Behavior tab
# -----------------------------
with tab_behavior:
    st.subheader(f"Investor {user_id} Trading Behavior & Volatility")

    st.markdown("### Trading Intensity")
    fig_trades = px.line(behu, x="date", y="trades_per_day", title="Trades per Day")
    st.plotly_chart(fig_trades, use_container_width=True)

    fig_freq = px.line(
        behu,
        x="date",
        y=freq_recent_col,
        title=f"Recent Trading Frequency ({freq_recent_col})",
    )
    st.plotly_chart(fig_freq, use_container_width=True)

    st.markdown("### P&L Volatility")
    fig_vol = px.line(
        risku,
        x="date",
        y=pnl_vol_col,
        title=f"P&L Volatility ({pnl_vol_col})",
    )
    st.plotly_chart(fig_vol, use_container_width=True)

    st.markdown("### Concentration HHI")
    fig_conc = px.line(
        behu,
        x="date",
        y="concentration_hhi",
        title="Portfolio Concentration (Herfindahl Index)",
    )
    st.plotly_chart(fig_conc, use_container_width=True)

# -----------------------------
# Drift tab
# -----------------------------
with tab_drift:
    st.subheader(f"Investor {user_id} Behavior Drift Alerts")

    st.markdown("### Frequency Drift Ratio")
    fig_drift = px.line(
        driftu,
        x="date",
        y="freq_drift_ratio",
        title="Frequency Drift Ratio: Recent vs Baseline",
    )
    fig_drift.add_hline(
        y=1.5,
        line_dash="dash",
        line_color="red",
        annotation_text="Drift Threshold",
        annotation_position="top left",
    )
    st.plotly_chart(fig_drift, use_container_width=True)

    st.markdown("### Flags and Risk State (Recent 90 days)")
    last_rows = (
        driftu.merge(mlu, on=["user_id", "date"], how="left")
        .sort_values("date")
        .tail(90)
    )

    st.dataframe(
        last_rows[
            [
                "date",
                "trades_per_day",
                "concentration_hhi",
                pnl_vol_col,
                "is_freq_drift",
                "is_concentrated",
                "is_high_vol",
                "risk_state",
                "future_high_risk_prob",
            ]
        ]
    )

    flags_on = []
    if latest_drift.get("is_freq_drift", False):
        flags_on.append("trading frequency is much higher than baseline")
    if latest_drift.get("is_concentrated", False):
        flags_on.append("portfolio is highly concentrated")
    if latest_drift.get("is_high_vol", False):
        flags_on.append("P&L volatility is in a high regime")

    st.markdown("### Insights")
    if flags_on:
        st.write("Current behavior indicates that " + "; ".join(flags_on) + ".")
    else:
        st.write("Current behavior is within normal ranges for this investor.")

# -----------------------------
# Segments tab
# -----------------------------
with tab_segments:
    st.subheader("Segmented Investors")
    latest_segments = (
        segments.sort_values(["user_id", "date"])
        .groupby("user_id")
        .tail(1)
    )
    st.markdown("### Current Segment per Investor")
    st.dataframe(latest_segments[["user_id", "risk_state", "segment"]])
    seg_counts = latest_segments["segment"].value_counts().reset_index()
    seg_counts.columns = ["segment", "count"]
    fig_seg = px.bar(
        seg_counts,
        x="segment",
        y="count",
        title="Number of Investors per Segment",
        text="count",
    )
    st.plotly_chart(fig_seg, use_container_width=True)