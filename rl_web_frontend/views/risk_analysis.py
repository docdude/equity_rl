"""Risk Analysis page — VaR, CVaR, Kelly, drawdown, turbulence."""
from __future__ import annotations

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from performance_analysis.risk_manager import (
    calculate_risk_metrics,
)
from rl_web_frontend.app_utils import get_account_manager, metric_card, restore_from_disk_if_needed, backtest_selector_sidebar


def _get_returns() -> pd.Series | None:
    """Get returns from backtest result or session state."""
    if "bt_result" in st.session_state:
        result = st.session_state["bt_result"]
        daily = pd.Series(result.daily_returns)
        if result.dates is not None and len(result.dates) >= len(daily):
            daily.index = pd.to_datetime(result.dates[: len(daily)])
        return daily
    return None


def render_risk_analysis():
    st.title("🛡️ Risk Analysis")

    # ── Restore backtest from disk on reload ────────────────────────────
    restore_from_disk_if_needed()

    source = st.sidebar.radio("Data Source", ["Backtest Result", "Alpaca Account"])

    returns = None

    if source == "Backtest Result":
        # ── Saved-backtest selector ─────────────────────────────────────
        backtest_selector_sidebar(key_prefix="risk_")

        returns = _get_returns()
        if returns is None:
            st.info("Run a backtest first, then return here to analyse.")
            if st.button("📊 Go to Backtest Page", key="risk_goto_backtest"):
                st.query_params["nav"] = "backtest"
                st.rerun()
            return
    else:
        mgr = get_account_manager()
        accounts = mgr.list_accounts()
        if not accounts:
            st.warning("No accounts configured.")
            return
        selected = st.sidebar.selectbox("Account", accounts, key="risk_account")
        period = st.sidebar.selectbox("Period", ["1M", "3M", "6M", "1A"], index=1)
        try:
            broker = mgr.get_broker(selected)
            from alpaca.trading.requests import GetPortfolioHistoryRequest
            req = GetPortfolioHistoryRequest(period=period, timeframe="1D")
            history = broker.trading_client.get_portfolio_history(req)
            equity = np.array(history.equity, dtype=float)
            timestamps = history.timestamp
            returns = pd.Series(
                np.diff(equity) / equity[:-1],
                index=pd.to_datetime(timestamps[1:], unit="s"),
            )
        except Exception as e:
            st.error(f"Error: {e}")
            return

    if returns is None or len(returns) < 5:
        st.warning("Not enough data for risk analysis.")
        return

    # ── Risk Metrics ────────────────────────────────────────────────────
    risk = calculate_risk_metrics(returns)

    st.subheader("Risk Metrics")
    cols = st.columns(6)
    metric_card(cols[0], "VaR 95%", risk.var_95, fmt="{:.4f}")
    metric_card(cols[1], "VaR 99%", risk.var_99, fmt="{:.4f}")
    metric_card(cols[2], "CVaR 95%", risk.cvar_95, fmt="{:.4f}")
    metric_card(cols[3], "CVaR 99%", risk.cvar_99, fmt="{:.4f}")
    metric_card(cols[4], "Max Drawdown", risk.max_drawdown, fmt="{:.2%}")
    metric_card(cols[5], "Current DD", risk.current_drawdown, fmt="{:.2%}")

    cols2 = st.columns(4)
    metric_card(cols2[0], "Sharpe", risk.sharpe_ratio, fmt="{:.3f}")
    metric_card(cols2[1], "Sortino", risk.sortino_ratio, fmt="{:.3f}")
    metric_card(cols2[2], "Kelly Fraction", risk.kelly_fraction, fmt="{:.3f}")
    metric_card(cols2[3], "Optimal Leverage", risk.optimal_leverage, fmt="{:.2f}")

    st.divider()

    # ── CPCV segment info ─────────────────────────────────────────────
    bt_result = st.session_state.get("bt_result")
    seg_boundaries = getattr(bt_result, "segment_boundaries", []) if bt_result else []
    seg_date_ranges = getattr(bt_result, "segment_date_ranges", []) if bt_result else []

    # ── Risk Profile Radar ──────────────────────────────────────────────
    st.subheader("Risk Profile")

    # Normalize metrics to 0-1 scale for radar (higher = better)
    def _clamp01(v):
        return max(0.0, min(1.0, v))

    radar_cats = [
        "Sharpe", "Sortino", "Calmar",
        "Drawdown\nResilience", "Tail Risk\n(CVaR)", "Win Rate",
    ]
    win_rate = np.mean(returns > 0) if len(returns) > 0 else 0
    radar_vals = [
        _clamp01(risk.sharpe_ratio / 3.0),         # 3.0 = excellent
        _clamp01(risk.sortino_ratio / 4.0),         # 4.0 = excellent
        _clamp01(risk.calmar_ratio / 3.0),          # 3.0 = excellent
        _clamp01(1.0 + risk.max_drawdown),          # -1.0=worst → 0, 0=best → 1
        _clamp01(1.0 + risk.cvar_95 * 10),          # scale CVaR; less negative = better
        _clamp01(win_rate),
    ]
    radar_vals.append(radar_vals[0])  # close the polygon
    radar_cats_closed = radar_cats + [radar_cats[0]]

    fig_radar = go.Figure()
    fig_radar.add_trace(go.Scatterpolar(
        r=radar_vals, theta=radar_cats_closed,
        fill="toself", fillcolor="rgba(33,150,243,0.2)",
        line=dict(color="#2196F3", width=2),
        name="Strategy",
    ))
    fig_radar.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True, range=[0, 1],
                showticklabels=True,
                tickvals=[0.25, 0.5, 0.75, 1.0],
                ticktext=["0.25", "0.50", "0.75", "1.00"],
                tickfont=dict(size=9, color="gray"),
            ),
        ),
        showlegend=False, height=350,
        margin=dict(l=60, r=60, t=30, b=30),
    )
    st.plotly_chart(fig_radar, width='stretch')

    st.divider()

    # ── Tabs ────────────────────────────────────────────────────────────
    tab_dd, tab_var, tab_sizing = st.tabs(
        ["Drawdown Analysis", "Value at Risk", "Position Sizing"]
    )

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
        fig.add_hline(y=risk.max_drawdown * 100, line_dash="dash",
                      annotation_text=f"Max DD: {risk.max_drawdown:.2%}")
        if seg_boundaries and source == "Backtest Result":
            from rl_web_frontend.views.performance import _add_cpcv_gap_annotations
            _add_cpcv_gap_annotations(fig, returns, seg_boundaries, seg_date_ranges)
        fig.update_layout(title="Drawdown Profile", yaxis_title="%", height=400)
        st.plotly_chart(fig, width='stretch')

        # Drawdown duration
        in_dd = drawdown < 0
        dd_starts = in_dd & ~in_dd.shift(1, fill_value=False)
        dd_ends = ~in_dd & in_dd.shift(1, fill_value=False)
        n_drawdowns = dd_starts.sum()
        st.caption(f"Total drawdown periods: {n_drawdowns}")

    with tab_var:
        # Returns distribution with VaR lines
        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=returns.values * 100, nbinsx=50,
            marker_color="#4CAF50", name="Daily Returns",
        ))
        fig.add_vline(x=risk.var_95 * 100, line_dash="dash", line_color="orange",
                      annotation_text=f"VaR 95%: {risk.var_95:.4f}")
        fig.add_vline(x=risk.var_99 * 100, line_dash="dash", line_color="red",
                      annotation_text=f"VaR 99%: {risk.var_99:.4f}")
        fig.update_layout(
            title="Return Distribution with VaR",
            xaxis_title="Daily Return (%)",
            height=400,
        )
        st.plotly_chart(fig, width='stretch')

        # Tail risk table
        st.subheader("Tail Risk")
        tail_data = {
            "Metric": ["VaR 95%", "VaR 99%", "CVaR 95%", "CVaR 99%"],
            "Value": [risk.var_95, risk.var_99, risk.cvar_95, risk.cvar_99],
            "Interpretation": [
                f"5% chance of losing more than {abs(risk.var_95):.2%} in a day",
                f"1% chance of losing more than {abs(risk.var_99):.2%} in a day",
                f"Expected loss in worst 5% of days: {abs(risk.cvar_95):.2%}",
                f"Expected loss in worst 1% of days: {abs(risk.cvar_99):.2%}",
            ],
        }
        st.dataframe(pd.DataFrame(tail_data), width='stretch', hide_index=True)

    with tab_sizing:
        st.subheader("Enhanced Position Sizing")

        from kelly_positioning.position_sizing_kelly import (
            EnhancedKellyPositionSizer, KellyConfig,
        )

        equity = st.number_input(
            "Portfolio Equity ($)", 10_000, 10_000_000, 1_000_000,
            key="kelly_equity",
        )

        sc1, sc2, sc3 = st.columns(3)
        kelly_method = sc1.selectbox(
            "Kelly Method",
            ["classical", "bayesian", "empirical", "combinatorial"],
            index=2,
            help=(
                "classical: standard formula · "
                "bayesian: conjugate priors with decay · "
                "empirical: MLE (robust for equity) · "
                "combinatorial: purged CV (Lopez de Prado)"
            ),
        )
        kelly_frac = sc2.slider(
            "Kelly Fraction", 0.05, 1.0, 0.25, 0.05,
            help="Fractional Kelly — 0.25 (¼) is the Lopez de Prado default",
        )
        regime_adjust = sc3.checkbox("Regime Adjust", value=True)

        config = KellyConfig(
            method=kelly_method,
            kelly_fraction=kelly_frac,
            regime_adjust=regime_adjust,
            detrend_returns=True,
        )
        sizer = EnhancedKellyPositionSizer(config)

        # ── Single-asset result from backtest returns ───────────────────
        result = sizer.calculate_position_size(returns)

        st.markdown("#### Portfolio-Level Kelly (from backtest returns)")
        kc1, kc2, kc3, kc4 = st.columns(4)
        metric_card(kc1, "Raw Kelly", result.kelly_raw, fmt="{:.4f}")
        metric_card(kc2, "Adjusted Kelly", result.kelly_adjusted, fmt="{:.4f}")
        metric_card(kc3, "Position Size", result.position_size, fmt="{:.2%}")
        metric_card(kc4, "Position $", equity * result.position_size, fmt="${:,.0f}")

        det_cols = st.columns(4)
        metric_card(det_cols[0], "Win Rate", result.win_rate, fmt="{:.2%}")
        metric_card(det_cols[1], "Sharpe", result.sharpe_ratio, fmt="{:.3f}")
        ci_lo, ci_hi = result.confidence_interval
        metric_card(det_cols[2], "CI",
                    f"[{ci_lo:.3f}, {ci_hi:.3f}]", fmt="{}")
        metric_card(det_cols[3], "Regime", result.regime, fmt="{}")

        if result.adjustments_applied:
            st.caption(
                "Adjustments: " + " → ".join(result.adjustments_applied)
            )

        st.divider()

        # ── Comparison table across methods ─────────────────────────────
        st.markdown("#### Method Comparison")
        comp_rows = []
        for m in ["classical", "bayesian", "empirical", "combinatorial"]:
            s = EnhancedKellyPositionSizer(
                KellyConfig(method=m, kelly_fraction=kelly_frac,
                            regime_adjust=False, detrend_returns=True)
            )
            r = s.calculate_position_size(returns)
            comp_rows.append({
                "Method": m.title(),
                "Raw Kelly": round(r.kelly_raw, 4),
                "Adjusted": round(r.kelly_adjusted, 4),
                "Position %": f"{r.position_size:.2%}",
                "Position $": f"${equity * r.position_size:,.0f}",
                "Sharpe": round(r.sharpe_ratio, 3),
            })
        st.dataframe(
            pd.DataFrame(comp_rows), width="stretch", hide_index=True,
        )

        st.divider()

        # ── Legacy simple sizing ────────────────────────────────────────
        st.markdown("#### Quick Reference")
        risk_per_trade = st.slider(
            "Risk per Trade (%)", 0.1, 5.0, 1.0, key="rpt_slider",
        ) / 100

        st.markdown(f"""
        | Method | Recommended Size |
        |--------|-----------------|
        | Enhanced Kelly ({kelly_method}, {kelly_frac:.0%}) | ${equity * result.position_size:,.0f} |
        | Fixed Fractional ({risk_per_trade:.1%} risk) | ${equity * risk_per_trade:,.0f} per trade |
        | Optimal f | {risk.optimal_leverage:.2f}× leverage |
        """)
