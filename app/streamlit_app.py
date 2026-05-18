"""Regime-Aware Bitcoin Forecasting Dashboard.

Interactive Streamlit application for analyzing regime detection
results, model performance, and backtest equity curves.

Usage:
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

# ── Page Configuration ───────────────────────────────────────────
st.set_page_config(
    page_title="Bitcoin Regime Forecaster",
    page_icon="₿",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_DIR = Path("data/processed")
MODEL_DIR = Path("models")


@st.cache_data
def load_data() -> dict[str, pd.DataFrame | dict | None]:
    """Load all processed data files."""
    result: dict[str, pd.DataFrame | dict | None] = {}

    aligned_path = DATA_DIR / "aligned_dataset.csv"
    if aligned_path.exists():
        df = pd.read_csv(
            aligned_path, index_col="timestamp", parse_dates=True
        )
        result["aligned"] = df
    else:
        result["aligned"] = None

    features_path = DATA_DIR / "stationary_features.csv"
    if features_path.exists():
        df = pd.read_csv(
            features_path, index_col="timestamp", parse_dates=True
        )
        result["features"] = df
    else:
        result["features"] = None

    bt_path = DATA_DIR / "backtest_result.csv"
    if bt_path.exists():
        df = pd.read_csv(bt_path, index_col=0, parse_dates=True)
        result["backtest"] = df
    else:
        result["backtest"] = None

    report_path = DATA_DIR / "evaluation_report.json"
    if report_path.exists():
        with open(report_path) as f:
            result["report"] = json.load(f)
    else:
        result["report"] = None

    tbm_path = DATA_DIR / "tbm_events.csv"
    if tbm_path.exists():
        result["tbm"] = pd.read_csv(tbm_path, parse_dates=True)
    else:
        result["tbm"] = None

    return result


def render_sidebar() -> str:
    """Render sidebar navigation."""
    st.sidebar.title("₿ Regime Forecaster")
    st.sidebar.markdown("---")
    page = st.sidebar.radio(
        "Navigation",
        [
            "📊 Market Overview",
            "🔧 Feature Analysis",
            "🎯 Model Performance",
            "📈 Backtest Results",
            "🏷️ Label Distribution",
        ],
    )
    st.sidebar.markdown("---")
    st.sidebar.info(
        "**Bitcoin Regime-Aware Forecasting System**\n\n"
        "Production-grade ML pipeline for regime detection "
        "and probabilistic forecasting."
    )
    return page


def page_market_overview(
    data: dict[str, pd.DataFrame | dict | None],
) -> None:
    """Market overview with price and indicators."""
    st.title("📊 Market Overview")
    aligned = data.get("aligned")
    if aligned is None or not isinstance(aligned, pd.DataFrame):
        st.warning("No aligned data. Run the pipeline first.")
        return

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Data Points", f"{len(aligned):,}")
    with col2:
        dr = (
            f"{aligned.index[0].date()} → "
            f"{aligned.index[-1].date()}"
        )
        st.metric("Date Range", dr)
    with col3:
        st.metric(
            "Last Close",
            f"${aligned['close'].iloc[-1]:,.2f}",
        )
    with col4:
        ret = (
            aligned["close"].iloc[-1]
            / aligned["close"].iloc[0] - 1
        )
        st.metric("Total Return", f"{ret:.1%}")

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        vertical_spacing=0.03, row_heights=[0.7, 0.3],
    )
    fig.add_trace(
        go.Candlestick(
            x=aligned.index,
            open=aligned["open"],
            high=aligned["high"],
            low=aligned["low"],
            close=aligned["close"],
            name="BTC/USDT",
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Bar(
            x=aligned.index, y=aligned["volume"],
            name="Volume",
            marker_color="rgba(100, 150, 255, 0.3)",
        ),
        row=2, col=1,
    )
    fig.update_layout(
        height=600, template="plotly_dark",
        xaxis_rangeslider_visible=False,
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)

    if "fear_greed_value" in aligned.columns:
        st.subheader("Fear & Greed Index")
        fig_fgi = go.Figure()
        fig_fgi.add_trace(go.Scatter(
            x=aligned.index,
            y=aligned["fear_greed_value"],
            mode="lines", fill="tozeroy",
            line={"color": "#ff6b6b"}, name="FGI",
        ))
        fig_fgi.add_hline(
            y=25, line_dash="dash", line_color="red",
            annotation_text="Extreme Fear",
        )
        fig_fgi.add_hline(
            y=75, line_dash="dash", line_color="green",
            annotation_text="Extreme Greed",
        )
        fig_fgi.update_layout(
            height=300, template="plotly_dark",
        )
        st.plotly_chart(fig_fgi, use_container_width=True)


def page_feature_analysis(
    data: dict[str, pd.DataFrame | dict | None],
) -> None:
    """Feature analysis page."""
    st.title("🔧 Feature Analysis")
    features = data.get("features")
    if features is None or not isinstance(features, pd.DataFrame):
        st.warning("No features data. Run the pipeline first.")
        return

    numeric_cols = features.select_dtypes(
        include=[np.number]
    ).columns.tolist()

    st.subheader("Feature Statistics")
    st.dataframe(
        features[numeric_cols].describe().round(4),
        use_container_width=True,
    )

    selected = st.selectbox(
        "Select feature to visualize:", numeric_cols,
    )
    if selected:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=features.index, y=features[selected],
            mode="lines", name=selected, line={"width": 1},
        ))
        fig.update_layout(
            title=selected, height=400,
            template="plotly_dark",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Missing Values")
    nulls = features[numeric_cols].isnull().sum()
    nulls_pct = (nulls / len(features) * 100).round(2)
    null_df = pd.DataFrame({
        "Count": nulls, "Percentage": nulls_pct,
    })
    null_df = null_df[null_df["Count"] > 0].sort_values(
        "Count", ascending=False,
    )
    if len(null_df) > 0:
        st.dataframe(null_df, use_container_width=True)
    else:
        st.success("No missing values in features!")


def page_model_performance(
    data: dict[str, pd.DataFrame | dict | None],
) -> None:
    """Model performance page."""
    st.title("🎯 Model Performance")
    report = data.get("report")
    if report is None or not isinstance(report, dict):
        st.warning("No evaluation report. Run the pipeline first.")
        return

    clf = report.get("classification", {})
    if clf:
        st.subheader("Classification Metrics")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Accuracy", f"{clf.get('accuracy', 0):.3f}")
        with c2:
            st.metric("F1", f"{clf.get('f1_weighted', 0):.3f}")
        with c3:
            st.metric(
                "Precision",
                f"{clf.get('precision_weighted', 0):.3f}",
            )
        with c4:
            st.metric(
                "Log Loss", f"{clf.get('log_loss', 0):.3f}",
            )

    fin = report.get("financial", {})
    if fin:
        st.subheader("Financial Metrics")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric(
                "Sharpe", f"{fin.get('sharpe_ratio', 0):.2f}",
            )
        with c2:
            st.metric(
                "Max DD", f"{fin.get('max_drawdown', 0):.2%}",
            )
        with c3:
            st.metric(
                "Total Ret", f"{fin.get('total_return', 0):.2%}",
            )
        with c4:
            st.metric(
                "Calmar", f"{fin.get('calmar_ratio', 0):.2f}",
            )

    regime = report.get("regime_analysis", {})
    if regime:
        st.subheader("Regime-Conditional Performance")
        st.dataframe(
            pd.DataFrame(regime).T, use_container_width=True,
        )


def page_backtest_results(
    data: dict[str, pd.DataFrame | dict | None],
) -> None:
    """Backtest results page."""
    st.title("📈 Backtest Results")
    bt = data.get("backtest")
    if bt is None or not isinstance(bt, pd.DataFrame):
        st.warning("No backtest results. Run the pipeline first.")
        return

    st.subheader("Equity Curve")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=bt.index, y=bt["equity"], mode="lines",
        name="Equity", line={"color": "#00d4aa", "width": 2},
        fill="tozeroy",
    ))
    fig.update_layout(
        height=400, template="plotly_dark",
        yaxis_title="Equity ($)",
    )
    st.plotly_chart(fig, use_container_width=True)

    rolling_max = bt["equity"].cummax()
    dd = (bt["equity"] - rolling_max) / rolling_max
    st.subheader("Drawdown")
    fig_dd = go.Figure()
    fig_dd.add_trace(go.Scatter(
        x=bt.index, y=dd, mode="lines",
        fill="tozeroy", line={"color": "#ff6b6b"},
    ))
    fig_dd.update_layout(
        height=300, template="plotly_dark",
        yaxis_tickformat=".1%",
    )
    st.plotly_chart(fig_dd, use_container_width=True)

    st.subheader("Cost Breakdown")
    costs = {
        "Commission": float(bt["commission_costs"].sum()),
        "Slippage": float(bt["slippage_costs"].sum()),
        "Funding": float(bt["funding_costs"].sum()),
    }
    fig_c = go.Figure(data=[go.Pie(
        labels=list(costs.keys()),
        values=list(costs.values()), hole=0.4,
    )])
    fig_c.update_layout(height=350, template="plotly_dark")
    st.plotly_chart(fig_c, use_container_width=True)


def page_label_distribution(
    data: dict[str, pd.DataFrame | dict | None],
) -> None:
    """Label distribution page."""
    st.title("🏷️ Label Distribution")
    tbm = data.get("tbm")
    if tbm is None or not isinstance(tbm, pd.DataFrame):
        st.warning("No TBM events. Run the pipeline first.")
        return

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Label Distribution")
        lc = tbm["label"].value_counts()
        lmap = {-1: "Short", 0: "Neutral", 1: "Long"}
        fig = go.Figure(data=[go.Bar(
            x=[lmap.get(l, str(l)) for l in lc.index],
            y=lc.values,
            marker_color=["#ff6b6b", "#ffd93d", "#6bcb77"],
        )])
        fig.update_layout(height=400, template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.subheader("Barrier Type")
        bc = tbm["barrier_type"].value_counts()
        fig2 = go.Figure(data=[go.Pie(
            labels=bc.index, values=bc.values, hole=0.3,
        )])
        fig2.update_layout(height=400, template="plotly_dark")
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Return Distribution by Label")
    for lv in sorted(tbm["label"].unique()):
        sub = tbm[tbm["label"] == lv]
        st.write(
            f"**Label {lv}**: "
            f"mean={sub['ret'].mean():.4f}, "
            f"std={sub['ret'].std():.4f}, "
            f"n={len(sub)}"
        )


def main() -> None:
    """Main dashboard entry point."""
    data = load_data()
    page = render_sidebar()

    if page == "📊 Market Overview":
        page_market_overview(data)
    elif page == "🔧 Feature Analysis":
        page_feature_analysis(data)
    elif page == "🎯 Model Performance":
        page_model_performance(data)
    elif page == "📈 Backtest Results":
        page_backtest_results(data)
    elif page == "🏷️ Label Distribution":
        page_label_distribution(data)


if __name__ == "__main__":
    main()
