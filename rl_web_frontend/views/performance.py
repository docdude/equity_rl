"""Performance page — QuantStats tearsheets from backtest results or Alpaca history."""
from __future__ import annotations

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

try:
    import quantstats as qs
    QS_AVAILABLE = True
except ImportError:
    QS_AVAILABLE = False

from alpaca.trading.requests import GetPortfolioHistoryRequest
from backtest.utils.quantstats_metrics import quick_metrics
from rl_web_frontend.app_utils import get_account_manager, metric_card, restore_from_disk_if_needed, backtest_selector_sidebar

_MONTH_NAMES = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
    7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
}


def _add_cpcv_gap_annotations(fig, returns, seg_boundaries, seg_date_ranges):
    """Mark each CPCV test segment with green/red dashed boundary lines.

      • green dashed vline at start of each test segment
      • red dashed vline at end of each test segment
      • centered "CPCV gap  Nd" annotation between adjacent segments
    """
    if not seg_date_ranges:
        return
    n = len(returns)
    # seg_boundaries are 1-based into account_values; for returns (0-based), shift by -1
    seg_starts = [0] + [b - 1 for b in seg_boundaries]
    seg_ends = [b - 2 for b in seg_boundaries] + [n - 1]

    for si in range(len(seg_date_ranges)):
        s_idx = max(0, min(seg_starts[si], n - 1))
        e_idx = max(0, min(seg_ends[si], n - 1))
        fig.add_vline(x=returns.index[s_idx], line_dash="dash",
                      line_color="green", opacity=0.7, line_width=2)
        fig.add_vline(x=returns.index[e_idx], line_dash="dash",
                      line_color="red", opacity=0.7, line_width=2)

        # Segment label at top
        mid_date = returns.index[s_idx] + (returns.index[e_idx] - returns.index[s_idx]) / 2
        fig.add_annotation(
            x=mid_date, y=0.95, yref="paper",
            text=f"CPCV Test {si + 1}<br>{seg_date_ranges[si][0][:10]} → {seg_date_ranges[si][1][:10]}",
            showarrow=False,
            font=dict(size=9, color="#1565C0"),
            bgcolor="rgba(227,242,253,0.85)",
            bordercolor="#1565C0", borderwidth=1, borderpad=3,
            xanchor="center", yanchor="top",
        )

    # Gap annotations between consecutive segments
    for gi in range(len(seg_date_ranges) - 1):
        prev_e = max(0, min(seg_ends[gi], n - 1))
        next_s = max(0, min(seg_starts[gi + 1], n - 1))
        prev_end_dt = pd.Timestamp(seg_date_ranges[gi][1])
        next_start_dt = pd.Timestamp(seg_date_ranges[gi + 1][0])
        gap_days = (next_start_dt - prev_end_dt).days
        mid_date = returns.index[prev_e] + (returns.index[next_s] - returns.index[prev_e]) / 2
        fig.add_annotation(
            x=mid_date, y=0.5, yref="paper",
            text=f"CPCV gap<br>{gap_days}d",
            showarrow=False,
            font=dict(size=10, color="gray"),
            bgcolor="rgba(255,255,255,0.8)",
            bordercolor="gray", borderwidth=1,
            xanchor="center", yanchor="middle",
        )


def _returns_from_backtest_result(result) -> pd.Series:
    """Convert BacktestResult daily_returns to a pd.Series with date index.

    For CPCV backtests the test dates are non-contiguous (gaps between
    folds).  We keep the *real* dates so QuantStats headers are accurate,
    and annotate segment boundaries in the equity-curve chart separately.
    """
    daily = pd.Series(result.daily_returns)

    if result.dates is not None and len(result.dates) >= len(result.daily_returns):
        daily.index = pd.to_datetime(result.dates[: len(result.daily_returns)])
    else:
        daily.index = pd.date_range("2020-01-01", periods=len(daily), freq="B")

    daily.name = "returns"
    return daily


def _returns_from_alpaca(broker, period: str = "3M") -> pd.Series | None:
    """Pull portfolio history from Alpaca and compute daily returns."""
    try:
        req = GetPortfolioHistoryRequest(period=period, timeframe="1D")
        history = broker.trading_client.get_portfolio_history(req)
        equity = np.array(history.equity, dtype=float)
        timestamps = history.timestamp
        returns = np.diff(equity) / equity[:-1]
        dates = pd.to_datetime(timestamps[1:], unit="s")
        return pd.Series(returns, index=dates, name="returns")
    except Exception as e:
        st.warning(f"Could not fetch portfolio history: {e}")
        return None


def render_performance():
    st.title("📈 Performance Analytics")

    # ── Restore backtest from disk on reload ────────────────────────────
    restore_from_disk_if_needed()

    # Data source tabs
    source_tab = st.sidebar.radio(
        "Data Source",
        ["Backtest Result", "Alpaca Account History"],
    )

    returns = None

    if source_tab == "Backtest Result":
        # ── Saved-backtest selector ─────────────────────────────────────────
        backtest_selector_sidebar(key_prefix="perf_")

        if "bt_result" in st.session_state:
            result = st.session_state["bt_result"]
            returns = _returns_from_backtest_result(result)
            st.sidebar.success(f"Using backtest: {st.session_state.get('bt_ckpt_name', '')}")
        else:
            st.info("Run a backtest first, then return here to analyse.")
            if st.button("📊 Go to Backtest Page", key="perf_goto_backtest"):
                st.query_params["nav"] = "backtest"
                st.rerun()
            return
    else:
        mgr = get_account_manager()
        accounts = mgr.list_accounts()
        if not accounts:
            st.warning("No accounts configured.")
            return
        selected = st.sidebar.selectbox("Account", accounts, key="perf_account")
        period = st.sidebar.selectbox("Period", ["1W", "1M", "3M", "6M", "1A"], index=2)
        try:
            broker = mgr.get_broker(selected)
            returns = _returns_from_alpaca(broker, period)
        except Exception as e:
            st.error(f"Connection error: {e}")
            return

    if returns is None or len(returns) < 2:
        st.warning("Not enough data to analyse.")
        return

    # Benchmark
    benchmark = st.sidebar.text_input("Benchmark", "SPY")

    # ── Quick metrics ───────────────────────────────────────────────────
    metrics = quick_metrics(returns, benchmark=benchmark if benchmark else None)

    cols = st.columns(7)
    metric_card(cols[0], "CAGR", metrics.get("cagr"), fmt="{:+.2%}")
    metric_card(cols[1], "Sharpe", metrics.get("sharpe"), fmt="{:.3f}")
    metric_card(cols[2], "Sortino", metrics.get("sortino"), fmt="{:.3f}")
    metric_card(cols[3], "Calmar", metrics.get("calmar"), fmt="{:.3f}")
    metric_card(cols[4], "Max DD", metrics.get("max_dd"), fmt="{:.2%}")
    metric_card(cols[5], "Volatility", metrics.get("volatility"), fmt="{:.2%}")
    metric_card(cols[6], "Win Rate", metrics.get("win_rate"), fmt="{:.1%}")

    if "alpha" in metrics:
        c1, c2 = st.columns(2)
        metric_card(c1, "Alpha", metrics["alpha"], fmt="{:+.4f}")
        metric_card(c2, "Beta", metrics.get("beta"), fmt="{:.3f}")

    st.divider()

    # ── Tabs ────────────────────────────────────────────────────────────
    tab_equity, tab_returns, tab_dd, tab_monthly = st.tabs(
        ["Equity Curve", "Returns", "Drawdown", "Monthly"]
    )

    # Check for CPCV segments from backtest result
    bt_result = st.session_state.get("bt_result")
    seg_boundaries = getattr(bt_result, "segment_boundaries", []) if bt_result else []
    seg_date_ranges = getattr(bt_result, "segment_date_ranges", []) if bt_result else []

    with tab_equity:
        cumulative = (1 + returns).cumprod()
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=cumulative.index, y=cumulative.values,
            mode="lines", name="Portfolio",
            line=dict(color="#2196F3", width=2),
        ))
        if seg_boundaries and source_tab == "Backtest Result":
            _add_cpcv_gap_annotations(fig, returns, seg_boundaries, seg_date_ranges)
        fig.update_layout(title="Cumulative Returns", yaxis_title="Growth of $1", height=450)
        st.plotly_chart(fig, width='stretch')

    with tab_returns:
        fig = go.Figure()
        colors = ["#4CAF50" if r > 0 else "#F44336" for r in returns.values]
        fig.add_trace(go.Bar(
            x=returns.index, y=returns.values * 100,
            marker_color=colors, name="Daily Return",
        ))
        if seg_boundaries and source_tab == "Backtest Result":
            _add_cpcv_gap_annotations(fig, returns, seg_boundaries, seg_date_ranges)
        fig.update_layout(title="Daily Returns (%)", yaxis_title="%", height=400)
        st.plotly_chart(fig, width='stretch')

    with tab_dd:
        cumulative = (1 + returns).cumprod()
        peak = cumulative.cummax()
        drawdown = (cumulative - peak) / peak * 100
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=drawdown.index, y=drawdown.values,
            fill="tozeroy", line=dict(color="#F44336"),
            name="Drawdown",
        ))
        if seg_boundaries and source_tab == "Backtest Result":
            _add_cpcv_gap_annotations(fig, returns, seg_boundaries, seg_date_ranges)
        fig.update_layout(title="Drawdown (%)", yaxis_title="%", height=400)
        st.plotly_chart(fig, width='stretch')

    with tab_monthly:
        if QS_AVAILABLE:
            try:
                monthly = qs.utils.aggregate_returns(returns, "monthly")
                if isinstance(monthly, pd.Series):
                    monthly = monthly.to_frame("return")
                monthly.index = monthly.index.map(
                    lambda m: _MONTH_NAMES.get(int(m), m)
                )
                st.dataframe(monthly.style.format("{:.2%}"), width='stretch')
            except Exception as e:
                st.warning(f"Monthly aggregation failed: {e}")
        else:
            st.info("Install quantstats for monthly return heatmap: `pip install quantstats`")

    # ── Full HTML tearsheet ─────────────────────────────────────────────
    if QS_AVAILABLE:
        st.divider()
        with st.expander("📋 Full QuantStats Tearsheet"):
            try:
                import tempfile, os
                tmp = tempfile.mktemp(suffix=".html")
                qs.reports.html(returns, benchmark=benchmark, output=tmp)
                with open(tmp, "r") as f:
                    html = f.read()
                os.unlink(tmp)
                st.components.v1.html(html, height=5000, scrolling=True)
            except Exception as e:
                st.warning(f"Could not generate HTML tearsheet: {e}")
