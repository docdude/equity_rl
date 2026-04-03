"""Backtest page — run offline backtests for ElegantRL and FinRL models."""
from __future__ import annotations

import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
import json

# ElegantRL backtester
from rl_models.backtesters.backtester_rl import (
    Backtester,
    BacktestResult,
    load_npz_data,
    compute_metrics,
    compute_equal_weight_baseline,
    compare_to_baseline,
    _split_contiguous_segments,
)

# ElegantRL ensemble backtester
from rl_models.backtesters.ensemble_backtester import (
    EnsembleBacktester,
    EnsembleResult,
    AdaptiveTurbulenceClassifier,
    REGIME_LOW,
    REGIME_MED,
    REGIME_HIGH,
    REGIME_NAMES,
    DEFAULT_WEIGHTS_3MODEL,
    DEFAULT_TURBULENCE_THRESHOLDS,
    TURBULENCE_COL,
)

# FinRL backtester
from rl_models.backtesters.backtester_finrl import (
    FinRLBacktester,
    FinRLBacktestResult,
    load_finrl_npz,
    compute_finrl_metrics,
)

# Unified dataset manager
from rl_models.datasets.manager import get_dataset_manager

from rl_web_frontend.app_utils import metric_card
from rl_web_frontend.backtest_cache import save_backtest as _save_bt

# ── Constants ───────────────────────────────────────────────────────────────
RL_DIR = Path("rl_models/elegantRL")
FINRL_DIR = Path("rl_models/finRL")
DATASETS_DIR = Path("rl_models/datasets/elegantrl")
DEFAULT_NPZ = DATASETS_DIR / "dow28_daily_2021_2023.npz"

# ── Regime presets ──────────────────────────────────────────────────────────
# Each entry: (start_date, end_date, description, category)
# category: "cpcv" = within CPCV dataset NPZ, "holdout" = requires download
_REGIME_PRESETS: dict[str, tuple[str, str, str, str]] = {
    # ── CPCV OOS (2021–2023) — each model tested only on its out-of-fold days ──
    "2021 Bull (Jan–Nov)":      ("2021-01-04", "2021-11-30", "Post-COVID melt-up, SPY +27%", "cpcv"),
    "2022 Bear (Jan–Oct)":      ("2022-01-03", "2022-10-14", "Fed hike cycle, SPY -25%", "cpcv"),
    "2022 Q4 Rally":            ("2022-10-14", "2022-12-30", "Bear market rally, SPY +14%", "cpcv"),
    "2023 Recovery (full)":     ("2023-01-03", "2023-12-29", "AI-led rebound, SPY +24%", "cpcv"),
    "2023 Q3 Pullback":        ("2023-07-03", "2023-09-29", "Rates scare, SPY -8%", "cpcv"),
    # ── Holdout OOS — fully unseen, requires download ──
    "2020 COVID Crash":         ("2020-02-19", "2020-03-23", "Fastest bear market ever, SPY -34%", "holdout"),
    "2020 V-Recovery":          ("2020-03-23", "2020-08-31", "Fed bazooka recovery, SPY +55%", "holdout"),
    "2020 Full Year":           ("2020-01-02", "2020-12-31", "Pandemic year, SPY +16%", "holdout"),
    "2024 Bull (full)":         ("2024-01-02", "2024-12-31", "Election year rally, SPY +23%", "holdout"),
    "2024 H1 Grind Higher":    ("2024-01-02", "2024-06-28", "Mag-7 driven, steady climb", "holdout"),
    "2024 Q4 Trump Rally":     ("2024-11-01", "2024-12-31", "Post-election momentum", "holdout"),
    "2025 Tariff Crash":        ("2025-01-02", "2025-04-15", "Trade war escalation, sharp selloff", "holdout"),
    "2025 H1":                  ("2025-01-02", "2025-06-30", "Tariff uncertainty + recovery", "holdout"),
    "2025 Full Year":           ("2025-01-02", "2025-12-31", "Full 2025 (downloads to date)", "holdout"),
}


def _find_meta_files() -> dict[str, Path]:
    """Find split_*_meta.json files."""
    return {
        p.stem: p
        for p in sorted(RL_DIR.glob("split_*_meta.json"))
    }


def _find_checkpoints_for_split(split_idx: int) -> list[Path]:
    """Auto-discover all actor checkpoint files for a given split.

    Naming convention: any .pt file matching *split{N}*actor*.pt
    e.g.  dow28_split4_actor_state_dict.pt
          dow28_split4_actor_v2_state_dict.pt
    """
    candidates = sorted(RL_DIR.glob(f"*split{split_idx}*actor*.pt"))
    return candidates


def _find_vec_normalize_for_split(split_idx: int) -> Path | None:
    """Auto-discover the VecNormalize file for a split.

    Naming convention: *split{N}*vec_normalize*.pt
    """
    candidates = sorted(RL_DIR.glob(f"*split{split_idx}*vec_normalize*.pt"))
    return candidates[0] if candidates else None


@st.cache_data
def _load_npz_cached(npz_path: str):
    """Load and cache NPZ data (close, tech, dates, tickers)."""
    close, tech, dates, tickers = load_npz_data(npz_path)
    return close, tech, dates, tickers


def _plot_equity_curve(result: BacktestResult, title: str = "Equity Curve"):
    """Plot equity curve with drawdown.

    Uses actual dates as x-axis when available, creating a natural visual gap
    between non-contiguous CPCV segments.  Falls back to integer indices.
    """
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        row_heights=[0.7, 0.3],
        vertical_spacing=0.05,
    )

    acct = result.account_values.astype(float).copy()
    bl = result.baseline_values.astype(float).copy() if result.baseline_values is not None else None

    # Drawdown
    peak = np.maximum.accumulate(acct)
    dd = (acct - peak) / peak * 100

    # Use date x-axis when dates are available (creates natural gap)
    _use_dates = (result.dates is not None and len(result.dates) >= len(acct) - 1)
    if _use_dates:
        all_dates_dt = pd.to_datetime(result.dates)

    # Segment ranges in account_values space
    seg_starts_idx = [0] + (result.segment_boundaries or [])
    seg_ends_idx = (result.segment_boundaries or []) + [len(acct)]

    # Plot per-segment traces so the line breaks at gaps
    for si in range(len(seg_starts_idx)):
        s, e = seg_starts_idx[si], seg_ends_idx[si]
        show = (si == 0)

        if _use_dates:
            # dates[i] corresponds to acct[i+1]; acct[0] is initial (no date)
            if s == 0:
                ds, de = 0, e - 1
                seg_acct = acct[1:e]
                seg_dd = dd[1:e]
                seg_bl = bl[1:e] if bl is not None else None
            else:
                ds, de = s - 1, e - 1
                seg_acct = acct[s:e]
                seg_dd = dd[s:e]
                seg_bl = bl[s:min(e, len(bl))] if bl is not None else None
            seg_x = list(all_dates_dt[ds:de])
        else:
            seg_x = list(range(s, e))
            seg_acct = acct[s:e]
            seg_dd = dd[s:e]
            seg_bl = bl[s:min(e, len(bl))] if bl is not None else None

        fig.add_trace(
            go.Scatter(x=seg_x, y=seg_acct, name="Portfolio Value",
                       legendgroup="portfolio", showlegend=show,
                       line=dict(color="#2196F3", width=2)),
            row=1, col=1,
        )
        if seg_bl is not None and len(seg_bl) > 0:
            fig.add_trace(
                go.Scatter(x=seg_x[:len(seg_bl)], y=seg_bl,
                           name="EW Buy-Hold",
                           legendgroup="baseline", showlegend=show,
                           line=dict(color="#FF9800", width=2, dash="dash")),
                row=1, col=1,
            )
        fig.add_trace(
            go.Scatter(x=seg_x, y=seg_dd, name="Drawdown %",
                       legendgroup="drawdown", showlegend=show,
                       fill="tozeroy", line=dict(color="#F44336", width=1)),
            row=2, col=1,
        )

    # Mark each CPCV test segment: green dashed at start, red dashed at end
    if result.segment_date_ranges:
        n_pts = len(acct)
        seg_starts = [0] + (result.segment_boundaries or [])
        seg_ends = [(b - 1) for b in (result.segment_boundaries or [])] + [n_pts - 1]

        for si in range(len(result.segment_date_ranges)):
            s_idx = max(0, min(seg_starts[si], n_pts - 1))
            e_idx = max(0, min(seg_ends[si], n_pts - 1))

            if _use_dates:
                x_s = all_dates_dt[min(max(s_idx - 1, 0), len(all_dates_dt) - 1)]
                x_e = all_dates_dt[min(max(e_idx - 1, 0), len(all_dates_dt) - 1)]
            else:
                x_s, x_e = s_idx, e_idx

            for row_i in (1, 2):
                fig.add_vline(x=x_s, line_dash="dash", line_color="green",
                              opacity=0.7, line_width=2, row=row_i, col=1)
                fig.add_vline(x=x_e, line_dash="dash", line_color="red",
                              opacity=0.7, line_width=2, row=row_i, col=1)

            if _use_dates:
                x_seg_mid = x_s + (x_e - x_s) / 2
            else:
                x_seg_mid = (s_idx + e_idx) / 2

            fig.add_annotation(
                x=x_seg_mid, y=0.95, yref="paper",
                text=f"CPCV Test {si + 1}<br>{result.segment_date_ranges[si][0][:10]} → {result.segment_date_ranges[si][1][:10]}",
                showarrow=False,
                font=dict(size=9, color="#1565C0"),
                bgcolor="rgba(227,242,253,0.85)",
                bordercolor="#1565C0", borderwidth=1, borderpad=3,
                xanchor="center", yanchor="top",
            )

        # Gap annotations between consecutive segments
        for gi in range(len(result.segment_date_ranges) - 1):
            prev_end_dt = pd.Timestamp(result.segment_date_ranges[gi][1])
            next_start_dt = pd.Timestamp(result.segment_date_ranges[gi + 1][0])
            gap_days = (next_start_dt - prev_end_dt).days
            if gap_days > 0:
                if _use_dates:
                    prev_e = max(0, min(seg_ends[gi], n_pts - 1))
                    next_s = max(0, min(seg_starts[gi + 1], n_pts - 1))
                    x_prev = all_dates_dt[min(max(prev_e - 1, 0), len(all_dates_dt) - 1)]
                    x_next = all_dates_dt[min(max(next_s - 1, 0), len(all_dates_dt) - 1)]
                    x_mid = x_prev + (x_next - x_prev) / 2
                else:
                    prev_e = max(0, min(seg_ends[gi], n_pts - 1))
                    next_s = max(0, min(seg_starts[gi + 1], n_pts - 1))
                    x_mid = (prev_e + next_s) / 2
                fig.add_annotation(
                    x=x_mid, y=0.5, yref="paper",
                    text=f"CPCV gap<br>{gap_days}d",
                    showarrow=False,
                    font=dict(size=9, color="gray"),
                    bgcolor="rgba(255,255,255,0.8)",
                    bordercolor="gray", borderwidth=1,
                    xanchor="center", yanchor="middle",
                )

    fig.update_layout(
        title=title, height=550, showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    if not _use_dates:
        # Manual date tick labels only needed in integer-index mode
        tickvals = []
        ticktext = []
        if result.segment_date_ranges:
            seg_starts = [0] + result.segment_boundaries
            seg_ends = result.segment_boundaries + [len(acct) - 1]
            tickvals.append(0)
            ticktext.append(result.segment_date_ranges[0][0][:10])
            for i, ((seg_x0, seg_x1), (d_start, d_end)) in enumerate(
                zip(zip(seg_starts, seg_ends), result.segment_date_ranges)
            ):
                mid = (seg_x0 + seg_x1) // 2
                tickvals.append(mid)
                ticktext.append(d_start[:10] if mid == 0 else
                               f"mid: {result.dates[mid - 1][:10]}"
                               if result.dates is not None and mid - 1 < len(result.dates)
                               else f"day {mid}")
                if i < len(result.segment_boundaries):
                    b = result.segment_boundaries[i]
                    tickvals.append(b)
                    ticktext.append(d_end[:10])
                    if i + 1 < len(result.segment_date_ranges):
                        tickvals.append(b + 1)
                        ticktext.append(result.segment_date_ranges[i + 1][0][:10])
            tickvals.append(len(acct) - 1)
            ticktext.append(result.segment_date_ranges[-1][1][:10])
            seen = set()
            deduped_vals, deduped_text = [], []
            for v, t in zip(tickvals, ticktext):
                if v not in seen:
                    seen.add(v)
                    deduped_vals.append(v)
                    deduped_text.append(t)
            tickvals, ticktext = deduped_vals, deduped_text
        elif result.dates is not None and len(result.dates) > 0:
            tickvals.append(0)
            ticktext.append(result.dates[0][:10])
            mid = len(acct) // 2
            if mid > 0 and mid < len(result.dates):
                tickvals.append(mid)
                ticktext.append(result.dates[mid - 1][:10])
            tickvals.append(len(acct) - 1)
            ticktext.append(result.dates[-1][:10])
        if tickvals:
            for r in (1, 2):
                fig.update_xaxes(
                    tickvals=tickvals, ticktext=ticktext,
                    tickangle=-30, tickfont=dict(size=10),
                    row=r, col=1,
                )
    fig.update_xaxes(title_text="Trading Day", row=2, col=1)
    fig.update_yaxes(title_text="Portfolio Value ($)", row=1, col=1)
    fig.update_yaxes(title_text="Drawdown %", row=2, col=1)
    return fig


def _plot_daily_returns(result: BacktestResult):
    """Histogram of daily returns."""
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=result.daily_returns * 100,
        nbinsx=50,
        marker_color="#4CAF50",
        name="Daily Returns",
    ))
    fig.update_layout(
        title="Daily Returns Distribution",
        xaxis_title="Return (%)",
        yaxis_title="Frequency",
        height=350,
    )
    return fig


def _plot_action_heatmap(result: BacktestResult, tickers: list[str] | None = None):
    """Heatmap of raw actions over time, one subplot per CPCV segment."""
    if result.actions_history.shape[0] == 0:
        return None

    actions = result.actions_history
    dates = result.dates
    n_stocks = actions.shape[1]
    y_labels = tickers if tickers and len(tickers) == n_stocks else [f"Stock {i}" for i in range(n_stocks)]

    # Split into segments (actions aligns with daily_returns / dates)
    seg_starts = [0] + [b - 1 for b in (result.segment_boundaries or [])]
    seg_ends = [b - 1 for b in (result.segment_boundaries or [])] + [actions.shape[0]]
    n_segs = len(seg_starts)

    fig = make_subplots(
        rows=1, cols=n_segs, shared_yaxes=True,
        column_widths=[seg_ends[i] - seg_starts[i] for i in range(n_segs)],
        horizontal_spacing=0.04,
        subplot_titles=[
            f"CPCV Test {i+1}" if result.segment_date_ranges
            else f"Segment {i+1}"
            for i in range(n_segs)
        ],
    )

    for si in range(n_segs):
        s, e = seg_starts[si], seg_ends[si]
        seg_actions = actions[s:e]

        # Subsample within segment if too wide
        if seg_actions.shape[0] > 200:
            step = seg_actions.shape[0] // 200
            idx = np.arange(0, seg_actions.shape[0], step)
            seg_actions = seg_actions[idx]
            if dates is not None and len(dates) > s:
                seg_dates = dates[s:e][idx]
            else:
                seg_dates = None
        else:
            seg_dates = dates[s:e] if dates is not None and len(dates) >= e else None

        if seg_dates is not None and len(seg_dates) == seg_actions.shape[0]:
            x_labels = list(pd.to_datetime(seg_dates))
        else:
            x_labels = list(range(s, s + seg_actions.shape[0]))

        fig.add_trace(
            go.Heatmap(
                z=seg_actions.T,
                x=x_labels,
                y=y_labels,
                colorscale="RdBu",
                zmid=0,
                showscale=(si == n_segs - 1),
            ),
            row=1, col=si + 1,
        )

    fig.update_layout(
        title="Action Heatmap (stocks × time)",
        height=400 + (50 if n_segs > 1 else 0),
    )
    for si in range(n_segs):
        fig.update_xaxes(title_text="Date", row=1, col=si + 1)
    fig.update_yaxes(title_text="Stock", row=1, col=1)
    return fig


def _render_holdings_tab(
    result: BacktestResult,
    tickers: list[str] | None,
    test_indices: np.ndarray,
    close_ary: np.ndarray,
):
    """Holdings tab: portfolio composition over time + final allocation."""
    n_stocks = result.shares_history.shape[1]
    stock_names = (
        tickers if tickers and len(tickers) == n_stocks
        else [f"Stock {i}" for i in range(n_stocks)]
    )

    # ── Reconstruct per-stock market value using test-set close prices ──
    # shares_history has len = n_trading_days (from run_segments, [1:] sliced)
    # We need close prices aligned to the same trading days.
    segments = _split_contiguous_segments(test_indices)
    # For each segment, close prices come from days [1:] (day 0 is initial state)
    seg_closes = []
    for seg_idx in segments:
        seg_closes.append(close_ary[seg_idx][1:])
    aligned_close = np.concatenate(seg_closes, axis=0)

    n_days = min(len(result.shares_history), len(aligned_close))
    shares = result.shares_history[:n_days]
    closes = aligned_close[:n_days]

    # Per-stock market value: shares × price
    stock_values = shares * closes  # (n_days, n_stocks)
    total_stock = stock_values.sum(axis=1)

    # Cash from raw history (per-segment correct)
    cash = result.cash_history[:n_days]
    total = total_stock + cash

    # ── 1) Stacked area: top-10 stocks + "Other" + Cash ────────────────
    # Rank by average position value
    avg_value = stock_values.mean(axis=0)
    top_k = min(10, n_stocks)
    top_idx = np.argsort(avg_value)[::-1][:top_k]
    other_idx = np.argsort(avg_value)[::-1][top_k:]

    fig_comp = go.Figure()

    # Use date x-axis when dates available (creates natural visual gap)
    _use_dates = (result.dates is not None and len(result.dates) >= n_days)
    if _use_dates:
        all_dates_dt = pd.to_datetime(result.dates[:n_days])

    # Segment ranges in shares/close space (0-based, exclusive end)
    if result.segment_boundaries:
        comp_seg_starts = [0] + [b - 1 for b in result.segment_boundaries]
        comp_seg_ends = [b - 1 for b in result.segment_boundaries] + [n_days]
    else:
        comp_seg_starts = [0]
        comp_seg_ends = [n_days]

    colors = [
        "#2196F3", "#4CAF50", "#FF9800", "#F44336", "#9C27B0",
        "#00BCD4", "#FFEB3B", "#795548", "#607D8B", "#E91E63",
    ]

    for seg_i in range(len(comp_seg_starts)):
        s, e = comp_seg_starts[seg_i], comp_seg_ends[seg_i]
        if _use_dates:
            seg_x = list(all_dates_dt[s:e])
        else:
            seg_x = list(range(s, e))
        group = f"seg{seg_i}"
        show = (seg_i == 0)

        # Cash first (bottom of stack)
        fig_comp.add_trace(go.Scatter(
            x=seg_x, y=cash[s:e], name="Cash",
            stackgroup=group, legendgroup="cash", showlegend=show,
            line=dict(width=0), fillcolor="rgba(158,158,158,0.4)",
        ))

        # "Other stocks" combined
        if len(other_idx) > 0:
            other_val = stock_values[s:e, other_idx].sum(axis=1)
            fig_comp.add_trace(go.Scatter(
                x=seg_x, y=other_val,
                name=f"Other ({len(other_idx)} stocks)",
                stackgroup=group, legendgroup="other", showlegend=show,
                line=dict(width=0), fillcolor="rgba(200,200,200,0.4)",
            ))

        # Top stocks (each gets its own color)
        for rank, si in enumerate(top_idx):
            fig_comp.add_trace(go.Scatter(
                x=seg_x, y=stock_values[s:e, si],
                name=stock_names[si],
                stackgroup=group,
                legendgroup=f"stock_{si}", showlegend=show,
                line=dict(width=0.5),
                fillcolor=colors[rank % len(colors)],
            ))

    # Mark each CPCV test segment: green dashed at start, red dashed at end
    if result.segment_date_ranges:
        for si in range(len(result.segment_date_ranges)):
            s_idx = comp_seg_starts[si]
            e_idx = max(0, comp_seg_ends[si] - 1)  # inclusive end

            if _use_dates:
                x_s = all_dates_dt[min(s_idx, len(all_dates_dt) - 1)]
                x_e = all_dates_dt[min(e_idx, len(all_dates_dt) - 1)]
            else:
                x_s, x_e = s_idx, e_idx

            fig_comp.add_vline(x=x_s, line_dash="dash", line_color="green",
                               opacity=0.7, line_width=2)
            fig_comp.add_vline(x=x_e, line_dash="dash", line_color="red",
                               opacity=0.7, line_width=2)

            if _use_dates:
                x_seg_mid = x_s + (x_e - x_s) / 2
            else:
                x_seg_mid = (s_idx + e_idx) / 2

            fig_comp.add_annotation(
                x=x_seg_mid, y=0.95, yref="paper",
                text=f"CPCV Test {si + 1}<br>{result.segment_date_ranges[si][0][:10]} → {result.segment_date_ranges[si][1][:10]}",
                showarrow=False,
                font=dict(size=8, color="#1565C0"),
                bgcolor="rgba(227,242,253,0.85)",
                bordercolor="#1565C0", borderwidth=1, borderpad=3,
                xanchor="center", yanchor="top",
            )

        for gi in range(len(result.segment_date_ranges) - 1):
            prev_end_dt = pd.Timestamp(result.segment_date_ranges[gi][1])
            next_start_dt = pd.Timestamp(result.segment_date_ranges[gi + 1][0])
            gap_days = (next_start_dt - prev_end_dt).days
            if gap_days > 0:
                prev_e = max(0, comp_seg_ends[gi] - 1)
                next_s = comp_seg_starts[gi + 1]
                if _use_dates:
                    x_prev = all_dates_dt[min(prev_e, len(all_dates_dt) - 1)]
                    x_next = all_dates_dt[min(next_s, len(all_dates_dt) - 1)]
                    x_mid = x_prev + (x_next - x_prev) / 2
                else:
                    x_mid = (prev_e + next_s) / 2
                fig_comp.add_annotation(
                    x=x_mid, y=0.5, yref="paper",
                    text=f"CPCV gap<br>{gap_days}d",
                    showarrow=False,
                    font=dict(size=8, color="gray"),
                    bgcolor="rgba(255,255,255,0.8)",
                    bordercolor="gray", borderwidth=1,
                    xanchor="center", yanchor="middle",
                )

    fig_comp.update_layout(
        title="Portfolio Composition (Top 10 Stocks + Cash)",
        xaxis_title="Date" if _use_dates else "Trading Day",
        yaxis_title="Value ($)",
        height=450,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    st.plotly_chart(fig_comp, width='stretch')
    if result.segment_boundaries:
        st.caption(
            "Each CPCV segment starts fresh at $1M initial capital. "
            "See Equity Curve for chained cumulative performance."
        )

    # ── 2) Final allocation pie ─────────────────────────────────────────
    col_pie, col_table = st.columns([1, 1])

    final_stock_val = stock_values[-1]
    final_cash = cash[-1]
    final_total = final_stock_val.sum() + final_cash

    with col_pie:
        # Only show stocks with > 0.5% allocation
        alloc_pct = final_stock_val / (final_total + 1e-9) * 100
        mask = alloc_pct > 0.5
        pie_labels = [stock_names[i] for i in range(n_stocks) if mask[i]]
        pie_values = list(final_stock_val[mask])

        small_sum = final_stock_val[~mask].sum()
        if small_sum > 0:
            pie_labels.append("Other")
            pie_values.append(small_sum)
        pie_labels.append("Cash")
        pie_values.append(final_cash)

        fig_pie = go.Figure(data=go.Pie(
            labels=pie_labels, values=pie_values,
            textinfo="label+percent", hole=0.3,
        ))
        fig_pie.update_layout(
            title="Final Allocation", height=350,
            showlegend=False,
        )
        st.plotly_chart(fig_pie, width='stretch')

    with col_table:
        st.markdown("**Final Holdings**")
        rows = []
        for i in np.argsort(final_stock_val)[::-1]:
            if final_stock_val[i] > 0:
                rows.append({
                    "Ticker": stock_names[i],
                    "Shares": int(shares[-1, i]),
                    "Price": f"${closes[-1, i]:.2f}",
                    "Value": f"${final_stock_val[i]:,.0f}",
                    "Weight": f"{alloc_pct[i]:.1f}%",
                })
        if final_cash > 0:
            rows.append({
                "Ticker": "CASH",
                "Shares": None,
                "Price": "",
                "Value": f"${final_cash:,.0f}",
                "Weight": f"{final_cash / (final_total + 1e-9) * 100:.1f}%",
            })
        st.dataframe(
            pd.DataFrame(rows), width='stretch', hide_index=True,
        )

    # ── 3) Concentration metrics ────────────────────────────────────────
    st.markdown("**Portfolio Concentration**")
    conc_cols = st.columns(4)
    nonzero = (final_stock_val > 0).sum()
    top1_pct = final_stock_val.max() / (final_total + 1e-9) * 100
    top5_pct = np.sort(final_stock_val)[::-1][:5].sum() / (final_total + 1e-9) * 100
    cash_pct_final = final_cash / (final_total + 1e-9) * 100
    conc_cols[0].metric("Positions", f"{nonzero}/{n_stocks}")
    conc_cols[1].metric("Top 1 Weight", f"{top1_pct:.1f}%")
    conc_cols[2].metric("Top 5 Weight", f"{top5_pct:.1f}%")
    conc_cols[3].metric("Cash Weight", f"{cash_pct_final:.1f}%")


# ── Regime classification ───────────────────────────────────────────────
def _classify_regime(cumulative_return_pct: float) -> tuple[str, str]:
    """Classify market regime by cumulative return. Returns (label, color)."""
    if cumulative_return_pct > 5:
        return "BULL", "rgba(76,175,80,0.08)"
    elif cumulative_return_pct < -2:
        return "BEAR", "rgba(244,67,54,0.08)"
    else:
        return "FLAT", "rgba(255,193,7,0.08)"


def _render_dataset_explorer(
    close_ary: np.ndarray,
    all_dates: np.ndarray,
    train_indices: list[int],
    test_indices: np.ndarray,
    tickers: list[str],
):
    """Dataset Explorer: full dataset with IS/OOS regions and regime map."""
    with st.expander("🔍 Dataset Explorer — IS/OOS Regions & Market Regime", expanded=False):
        n_days, n_stocks = close_ary.shape
        dates_pd = pd.to_datetime(all_dates)

        # Equal-weight index (each stock normalised to 1, averaged, scaled to 100)
        norm_close = close_ary / close_ary[0]
        ew_index = norm_close.mean(axis=1) * 100

        fig = go.Figure()

        # ── Quarterly regime background bands ───────────────────────────
        ew_series = pd.Series(ew_index, index=dates_pd)
        quarter_periods = dates_pd.to_period("Q")
        unique_quarters = sorted(set(quarter_periods))

        regime_rows = []
        for qp in unique_quarters:
            mask = quarter_periods == qp
            q_vals = ew_series[mask]
            if len(q_vals) < 2:
                continue
            q_start = q_vals.index[0]
            q_end = q_vals.index[-1]
            q_ret = (q_vals.iloc[-1] / q_vals.iloc[0] - 1) * 100
            regime, color = _classify_regime(q_ret)
            regime_rows.append({
                "Quarter": str(qp),
                "Start": q_start.strftime("%Y-%m-%d"),
                "End": q_end.strftime("%Y-%m-%d"),
                "Return": f"{q_ret:+.1f}%",
                "Regime": regime,
            })
            fig.add_vrect(
                x0=q_start, x1=q_end,
                fillcolor=color, line_width=0, layer="below",
            )
            mid = q_start + (q_end - q_start) / 2
            fig.add_annotation(
                x=mid, y=1.02, yref="paper",
                text=regime, showarrow=False,
                font=dict(size=9, color="gray"),
            )

        # ── IS (training) shaded regions ────────────────────────────────
        train_segs = _split_contiguous_segments(np.array(train_indices))
        for seg in train_segs:
            fig.add_vrect(
                x0=dates_pd[seg[0]], x1=dates_pd[seg[-1]],
                fillcolor="rgba(244,67,54,0.15)", line_width=0,
                annotation_text="IS", annotation_position="top left",
                annotation_font_size=10, annotation_font_color="red",
            )

        # ── OOS (test) shaded regions ───────────────────────────────────
        test_segs = _split_contiguous_segments(test_indices)
        for seg in test_segs:
            fig.add_vrect(
                x0=dates_pd[seg[0]], x1=dates_pd[seg[-1]],
                fillcolor="rgba(76,175,80,0.15)", line_width=0,
                annotation_text="OOS", annotation_position="top left",
                annotation_font_size=10, annotation_font_color="green",
            )

        # ── Equal-weight index line (on top) ────────────────────────────
        fig.add_trace(go.Scatter(
            x=dates_pd, y=ew_index,
            name="EW DJIA-28 Index",
            line=dict(color="#1565C0", width=2),
        ))

        fig.update_layout(
            title="Dataset Overview — Equal-Weight DJIA-28 Index",
            xaxis=dict(
                rangeslider=dict(visible=True, thickness=0.05),
                title="Date",
            ),
            yaxis_title="Index Value (100 = start)",
            height=450,
            margin=dict(t=60, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.06),
        )

        st.plotly_chart(fig, width='stretch')
        st.caption(
            "🔴 Red shading = In-Sample (training) · "
            "🟢 Green shading = Out-of-Sample (test) · "
            "Background tint = quarterly regime (BULL / FLAT / BEAR)"
        )

        # Regime summary table
        if regime_rows:
            st.markdown(
                "**Quarterly Regime Classification** "
                "(>+5% BULL · −2% to +5% FLAT · <−2% BEAR)"
            )
            st.dataframe(
                pd.DataFrame(regime_rows),
                width='stretch', hide_index=True,
            )


# ── Custom OOS download pipeline ────────────────────────────────────────
TICKERS = [
    "AAPL", "AMGN", "AXP", "BA", "CAT", "CRM", "CSCO", "CVX", "DIS",
    "GS", "HD", "HON", "IBM", "INTC", "JNJ", "JPM", "KO", "MCD", "MMM",
    "MRK", "MSFT", "NKE", "PG", "TRV", "UNH", "V", "VZ", "WMT",
]
TECH_INDICATORS = [
    "macd", "boll_ub", "boll_lb", "rsi_30", "cci_30", "dx_30",
    "close_30_sma", "close_60_sma",
]
# Legacy path (backwards compat) — new datasets go to rl_models/datasets/
CUSTOM_OOS_DIR = RL_DIR / "custom_oos"


def _list_custom_oos_npz() -> dict[str, Path]:
    """Find previously downloaded custom OOS NPZ files (both legacy + unified)."""
    dsmgr = get_dataset_manager()
    result: dict[str, Path] = {}
    # Legacy location
    if CUSTOM_OOS_DIR.exists():
        for p in sorted(CUSTOM_OOS_DIR.glob("*.npz")):
            result[p.stem] = p
    # Unified datasets location
    for name, path in dsmgr.list_oos_datasets("elegantrl").items():
        if name not in result:
            result[name] = path
    return result


def _download_custom_oos(
    start_date: str, end_date: str,
    api_key: str, api_secret: str,
    progress_callback=None,
) -> Path:
    """Download fresh Alpaca data and build NPZ using the same pipeline as training.

    Downloads an extra ~400 calendar days before start_date so that
    calculate_turbulence() (252-day rolling covariance) produces valid
    Mahalanobis turbulence values for the requested OOS period.  The
    lookback rows are trimmed after array construction.

    Saves to unified datasets dir: rl_models/datasets/elegantrl/oos/
    Returns path to the saved NPZ.
    """
    from alpaca_trading.processor_alpaca import AlpacaProcessor

    # 400 calendar days ≈ 265 trading days (need 252 + buffer)
    TURBULENCE_LOOKBACK_CALENDAR_DAYS = 400

    dsmgr = get_dataset_manager()
    oos_dir = dsmgr.get_config("elegantrl").oos_dir
    oos_dir.mkdir(parents=True, exist_ok=True)
    npz_name = f"oos_{start_date}_{end_date}.npz"
    npz_path = oos_dir / npz_name

    if npz_path.exists():
        return npz_path

    def _log(msg):
        if progress_callback:
            progress_callback(msg)

    # Lookback: 400 calendar days ≈ 265 trading days (need 252 + buffer)
    lookback_start = (
        pd.Timestamp(start_date) - pd.Timedelta(days=TURBULENCE_LOOKBACK_CALENDAR_DAYS)
    ).strftime("%Y-%m-%d")

    # 1. Download (with lookback for Mahalanobis turbulence)
    _log(f"Downloading from {lookback_start} (includes {TURBULENCE_LOOKBACK_CALENDAR_DAYS}-day turbulence lookback)...")
    dp = AlpacaProcessor(API_KEY=api_key, API_SECRET=api_secret)
    df = dp.download_data(
        ticker_list=TICKERS,
        start_date=lookback_start,
        end_date=end_date,
        time_interval="1D",
    )
    _log(f"Downloaded {len(df)} rows (lookback + OOS)")

    # 2. Clean
    df = dp.clean_data(df)
    _log("Cleaned data")

    # 3. Technical indicators
    df = dp.add_technical_indicator(df, TECH_INDICATORS)
    _log(f"Added {len(TECH_INDICATORS)} indicators")

    # 4. VIX
    try:
        df = dp.add_vix(df)
        if "VIXY" in df.columns and "vix" not in df.columns:
            df = df.rename(columns={"VIXY": "vix"})
        _log("Added VIX")
    except Exception:
        df["vix"] = 0
        _log("VIX unavailable — filled with 0")

    # 5. Turbulence (computed on full lookback + OOS range)
    try:
        df = dp.add_turbulence(df)
        _log("Added turbulence")
    except Exception:
        df["turbulence"] = 0
        _log("Turbulence unavailable — filled with 0")

    # 6. Final cleanup
    df = df.fillna(0).replace([np.inf, -np.inf], 0)
    if "timestamp" in df.columns:
        df = df.drop(columns=["timestamp"])
    if "date" not in df.columns:
        raise ValueError("No 'date' column after cleaning")

    # 7. Build arrays (same logic as df_to_arrays)
    if not pd.api.types.is_datetime64_any_dtype(df["date"]):
        df["date"] = pd.to_datetime(df["date"])
    dates = sorted(df["date"].unique())
    tickers = sorted(df["tic"].unique())
    num_days = len(dates)

    close_ary = (
        df.pivot_table(index="date", columns="tic", values="close", aggfunc="first")
        .reindex(columns=tickers)
        .values.astype(np.float32)
    )

    tech_arys = []
    for tech in TECH_INDICATORS:
        if tech in df.columns:
            tech_arys.append(
                df.pivot_table(index="date", columns="tic", values=tech, aggfunc="first")
                .reindex(columns=tickers)
                .values.astype(np.float32)
            )
    if tech_arys:
        tech_ary = np.stack(tech_arys, axis=-1).reshape(num_days, -1)
    else:
        tech_ary = np.zeros((num_days, len(tickers)), dtype=np.float32)

    market_indicators = []
    if "vix" in df.columns:
        vix_ary = df.groupby("date")["vix"].first().reindex(dates).values.astype(np.float32)
        market_indicators.append(vix_ary.reshape(-1, 1))
    if "turbulence" in df.columns:
        turb_ary = df.groupby("date")["turbulence"].first().reindex(dates).values.astype(np.float32)
        market_indicators.append(turb_ary.reshape(-1, 1))
    if market_indicators:
        tech_ary = np.concatenate([tech_ary, np.concatenate(market_indicators, axis=1)], axis=1)

    close_ary = np.nan_to_num(close_ary, nan=0.0)
    tech_ary = np.nan_to_num(tech_ary, nan=0.0)
    dates_ary = np.array([str(d)[:10] for d in dates])
    tickers_ary = np.array(tickers)

    # 8. Trim lookback rows — keep only the requested OOS period
    oos_mask = dates_ary >= start_date
    n_lookback = int((~oos_mask).sum())
    if n_lookback > 0:
        close_ary = close_ary[oos_mask]
        tech_ary = tech_ary[oos_mask]
        dates_ary = dates_ary[oos_mask]
        _log(f"Trimmed {n_lookback} lookback days (turbulence warmup)")

    np.savez_compressed(
        str(npz_path),
        close_ary=close_ary,
        tech_ary=tech_ary,
        dates_ary=dates_ary,
        tickers_ary=tickers_ary,
    )
    _log(f"Saved: {close_ary.shape[0]} days × {close_ary.shape[1]} stocks → {npz_name}")
    return npz_path


def render_backtest():
    st.title("📊 RL Backtest")

    # ── Model type selector ────────────────────────────────────────────
    _model_labels = {
        "elegantrl": "ElegantRL (DOW-28 Daily)",
        "ensemble": "Ensemble (Multi-Model)",
        "finrl": "FinRL (DOW-29 Intraday)",
    }
    model_type = st.radio(
        "Model", list(_model_labels.keys()),
        format_func=lambda x: _model_labels[x],
        horizontal=True, key="bt_model_type",
    )

    if model_type == "finrl":
        _render_finrl_backtest()
        return

    if model_type == "ensemble":
        _render_ensemble_backtest()
        return

    # ══════════════════════════════════════════════════════════════════════
    # ElegantRL backtest flow (original)
    # ══════════════════════════════════════════════════════════════════════

    # ── Custom OOS Download (before dataset load) ──────────────────────
    with st.expander("⬇️ Download Custom OOS Dataset", expanded=False):
        st.caption(
            "Download fresh Alpaca data for a date range outside the training set. "
            "Uses the same 28 DJIA stocks and feature pipeline. "
            "An extra ~400 calendar days are fetched before the start date "
            "to warm up the Mahalanobis turbulence covariance (252-day rolling window)."
        )
        dl_c1, dl_c2 = st.columns(2)
        oos_start = dl_c1.date_input(
            "OOS Start", value=pd.Timestamp("2024-01-02"),
            key="oos_dl_start",
        )
        oos_end = dl_c2.date_input(
            "OOS End", value=pd.Timestamp("2024-12-31"),
            key="oos_dl_end",
        )

        # API credentials: prefer env vars, allow override
        env_key = os.environ.get("ALPACA_API_KEY", os.environ.get("ALPACA_API_KEY_SPLIT4", ""))
        env_secret = os.environ.get("ALPACA_API_SECRET", os.environ.get("ALPACA_API_SECRET_SPLIT4", ""))
        api_key = st.text_input("Alpaca API Key", value=env_key, type="password", key="oos_api_key")
        api_secret = st.text_input("Alpaca API Secret", value=env_secret, type="password", key="oos_api_secret")

        # Check if already exists
        target_name = f"oos_{oos_start}_{oos_end}.npz"
        _elegantrl_oos_dir = get_dataset_manager().get_config("elegantrl").oos_dir
        target_path = _elegantrl_oos_dir / target_name
        force_redownload = False
        if target_path.exists():
            st.success(f"✅ Already downloaded: {target_name}")
            force_redownload = st.checkbox(
                "Force re-download (e.g. to fix zero turbulence from old version)",
                key="oos_force_redownload",
            )

        if st.button("📥 Download & Build NPZ", key="oos_dl_btn"):
            if not api_key or not api_secret:
                st.error("Alpaca API credentials required")
            elif oos_start >= oos_end:
                st.error("Start must be before end")
            else:
                if force_redownload and target_path.exists():
                    target_path.unlink()
                status = st.empty()
                with st.spinner("Downloading from Alpaca SIP (includes turbulence lookback)..."):
                    try:
                        result_path = _download_custom_oos(
                            str(oos_start), str(oos_end),
                            api_key, api_secret,
                            progress_callback=lambda msg: status.caption(msg),
                        )
                        st.success(f"✅ Saved: {result_path.name}")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Download failed: {e}")

        # Show existing custom NPZ files
        existing = _list_custom_oos_npz()
        if existing:
            st.markdown(f"**Available custom datasets** ({len(existing)})")
            for name, path in existing.items():
                sz = path.stat().st_size / 1024
                st.caption(f"📄 {name}.npz ({sz:.0f} KB)")

    # ── Dataset selection ───────────────────────────────────────────────
    npz_options: dict[str, Path] = {"CPCV OOS (2021–2023)": DEFAULT_NPZ}
    for name, path in _list_custom_oos_npz().items():
        label = name.replace("oos_", "Holdout ").replace("_", " → ", 1)
        npz_options[label] = path

    if len(npz_options) > 1:
        npz_label = st.selectbox("Dataset", list(npz_options.keys()), key="npz_select")
        npz_path = npz_options[npz_label]
    else:
        npz_path = DEFAULT_NPZ

    if not npz_path.exists():
        st.error(f"Dataset not found: {npz_path}")
        return

    close, tech, all_dates, tickers = _load_npz_cached(str(npz_path))
    n_days, n_stocks = close.shape

    # ── Sidebar controls ────────────────────────────────────────────────
    st.sidebar.header("Backtest Settings")

    is_custom_oos = npz_path != DEFAULT_NPZ

    # Meta file selection (required — determines checkpoint)
    meta_files = _find_meta_files()
    if not meta_files:
        st.error("No split_*_meta.json files found in rl_models/elegantRL/")
        return

    meta_name = st.sidebar.selectbox("CPCV Split", list(meta_files.keys()),
                                     format_func=lambda s: s.replace("_", " ").title())
    meta_path = meta_files[meta_name]

    with open(meta_path) as f:
        meta = json.load(f)

    split_idx = meta["split_idx"]
    train_indices_set = set(meta["train_indices"])

    # Auto-discover checkpoints + VecNormalize for this split
    ckpt_candidates = _find_checkpoints_for_split(split_idx)
    if not ckpt_candidates:
        st.error(
            f"No checkpoint found for split {split_idx}. "
            f"Place a file matching `*split{split_idx}*actor*.pt` in "
            f"`{RL_DIR}/`."
        )
        return

    if len(ckpt_candidates) == 1:
        ckpt = ckpt_candidates[0]
    else:
        ckpt_name = st.sidebar.selectbox(
            "Checkpoint",
            [c.name for c in ckpt_candidates],
            key=f"ckpt_split{split_idx}",
        )
        ckpt = RL_DIR / ckpt_name

    vec_norm = _find_vec_normalize_for_split(split_idx)

    st.sidebar.markdown(f"**Checkpoint**: `{ckpt.name}`")
    vn_label = vec_norm.name if vec_norm else "None"
    st.sidebar.markdown(f"**VecNormalize**: `{vn_label}`")
    st.sidebar.caption(f"Dataset: {n_days} days × {n_stocks} stocks")

    if is_custom_oos:
        # ── Custom OOS mode: all data is OOS ────────────────────────────
        test_indices = np.arange(n_days)
        st.sidebar.success(
            f"🆕 Custom OOS: {all_dates[0]} → {all_dates[-1]} ({n_days}d) — "
            "entirely out-of-sample"
        )

        # Train Guard — show training ranges for context
        train_indices_arr = np.array(meta["train_indices"])
        train_segs = _split_contiguous_segments(train_indices_arr)
        # Map train indices to the *original* dataset dates for display
        orig_close, orig_tech, orig_dates, _ = _load_npz_cached(str(DEFAULT_NPZ))
        with st.sidebar.expander("🛡️ Train Guard — IS Periods (original dataset)", expanded=False):
            for i, seg in enumerate(train_segs):
                ts, te = str(orig_dates[seg[0]]), str(orig_dates[seg[-1]])
                st.caption(f"IS {i+1}: {ts} → {te} ({len(seg)}d)")
            st.caption(
                f"Model trained on {len(train_indices_arr)} days from original dataset. "
                "This custom OOS data is entirely new."
            )
        st.sidebar.success("✅ No IS/OOS overlap (custom dataset)")

        active_test_indices = test_indices
        range_mode = None  # not applicable

    else:
        # ── Standard meta-driven mode ───────────────────────────────────
        test_indices = np.array(meta["test_indices"])

        # Map test indices to dates for date pickers
        test_dates_str = all_dates[test_indices]
        test_dates_pd = pd.to_datetime(test_dates_str)
        min_test_date = test_dates_pd.min().date()
        max_test_date = test_dates_pd.max().date()

        # Show each OOS segment separately
        _test_segs = _split_contiguous_segments(test_indices)
        _seg_lines = []
        for _i, _seg in enumerate(_test_segs):
            _sd = str(all_dates[_seg[0]])[:10]
            _ed = str(all_dates[_seg[-1]])[:10]
            _seg_lines.append(f"OOS {_i+1}: {_sd} → {_ed} ({len(_seg)}d)")
        st.sidebar.caption(
            "**Test periods** (train excluded)  \n" + "  \n".join(_seg_lines)
        )

        # ── Train Guard ─────────────────────────────────────────────────
        train_indices_arr = np.array(meta["train_indices"])
        train_segs = _split_contiguous_segments(train_indices_arr)
        train_date_ranges = [
            (str(all_dates[seg[0]]), str(all_dates[seg[-1]]))
            for seg in train_segs
        ]

        with st.sidebar.expander("🛡️ Train Guard — In-Sample Periods", expanded=True):
            for i, (ts, te) in enumerate(train_date_ranges):
                n_seg_days = len(train_segs[i])
                st.caption(f"IS {i+1}: {ts} → {te} ({n_seg_days}d)")
            pct_is = len(train_indices_arr) / n_days * 100
            st.caption(
                f"Total: {len(train_indices_arr)} IS / {n_days} dataset ({pct_is:.0f}%)"
            )

        # Date range mode
        range_mode = st.sidebar.radio(
            "Date Range",
            ["All test periods", "Custom date range", "Preset regime"],
        )

        # Regime presets
        active_test_indices = test_indices
        if range_mode == "Custom date range":
            col_s, col_e = st.sidebar.columns(2)
            start_date = col_s.date_input(
                "Start", min_test_date,
                min_value=min_test_date, max_value=max_test_date,
            )
            end_date = col_e.date_input(
                "End", max_test_date,
                min_value=min_test_date, max_value=max_test_date,
            )
            if start_date > end_date:
                st.sidebar.error("Start date must be before end date")
                return

            mask = (test_dates_pd >= pd.Timestamp(start_date)) & (
                test_dates_pd <= pd.Timestamp(end_date)
            )
            active_test_indices = test_indices[mask]

            if len(active_test_indices) == 0:
                st.sidebar.error("No test days in the selected range")
                return
            st.sidebar.caption(f"Selected: {len(active_test_indices)} test days")

        elif range_mode == "Preset regime":
            # Build formatted options with category grouping
            regime_names = list(_REGIME_PRESETS.keys())
            regime_name = st.sidebar.selectbox(
                "Regime", regime_names, key="regime_preset",
                format_func=lambda n: (
                    f"📊 {n}" if _REGIME_PRESETS[n][3] == "cpcv"
                    else f"⬇️ {n}"
                ),
            )
            r_start, r_end, r_desc, r_cat = _REGIME_PRESETS[regime_name]
            st.sidebar.caption(r_desc)

            if r_cat == "holdout":
                # ── OOS regime: needs separate dataset ──────────────
                dsmgr = get_dataset_manager()
                oos_dir = dsmgr.get_config("elegantrl").oos_dir
                npz_name = f"oos_{r_start}_{r_end}.npz"
                regime_npz = oos_dir / npz_name

                if regime_npz.exists():
                    st.sidebar.success(f"✅ OOS data ready: {npz_name}")
                    # Switch to OOS dataset & re-derive indices
                    oos_close, oos_tech, oos_dates, _ = _load_npz_cached(str(regime_npz))
                    oos_n_days = oos_close.shape[0]
                    # Store the OOS override in session state for the backtest run
                    st.session_state["_regime_oos"] = {
                        "npz_path": str(regime_npz),
                        "close": oos_close,
                        "tech": oos_tech,
                        "dates": oos_dates,
                        "test_indices": np.arange(oos_n_days),
                        "regime_name": regime_name,
                    }
                    active_test_indices = np.arange(oos_n_days)
                    st.sidebar.info(
                        f"🆕 OOS regime: {oos_dates[0]} → {oos_dates[-1]} "
                        f"({oos_n_days}d) — entirely out-of-sample"
                    )
                else:
                    st.session_state.pop("_regime_oos", None)
                    st.sidebar.warning(
                        f"⚠️ OOS dataset not downloaded yet: {npz_name}"
                    )
                    # Auto-download with stored credentials
                    env_key = os.environ.get(
                        "ALPACA_API_KEY",
                        os.environ.get("ALPACA_API_KEY_SPLIT4", ""),
                    )
                    env_secret = os.environ.get(
                        "ALPACA_API_SECRET",
                        os.environ.get("ALPACA_API_SECRET_SPLIT4", ""),
                    )
                    if env_key and env_secret:
                        if st.sidebar.button(
                            f"📥 Download {regime_name} data",
                            key=f"regime_dl_{regime_name}",
                            width='stretch',
                        ):
                            with st.spinner(
                                f"Downloading {regime_name} from Alpaca..."
                            ):
                                try:
                                    _download_custom_oos(
                                        r_start, r_end,
                                        env_key, env_secret,
                                    )
                                    st.sidebar.success("✅ Downloaded!")
                                    st.rerun()
                                except Exception as e:
                                    st.sidebar.error(f"Download failed: {e}")
                    else:
                        st.sidebar.info(
                            "Set ALPACA_API_KEY env var or download "
                            "via the OOS expander above."
                        )
                    return  # can't proceed without data
            else:
                # ── In-dataset regime: filter existing OOS indices ───
                st.session_state.pop("_regime_oos", None)
                mask = (
                    (test_dates_pd >= pd.Timestamp(r_start))
                    & (test_dates_pd <= pd.Timestamp(r_end))
                )
                active_test_indices = test_indices[mask]
                n_avail = int(mask.sum())

                if n_avail == 0:
                    st.sidebar.warning(
                        f"⚠️ No OOS days for this split in "
                        f"{regime_name}. Try a different split."
                    )
                else:
                    regime_dates = test_dates_pd[mask]
                    st.sidebar.caption(
                        f"{regime_dates.min().date()} → "
                        f"{regime_dates.max().date()} "
                        f"({n_avail} OOS days)"
                    )
        else:
            st.session_state.pop("_regime_oos", None)

        # IS/OOS overlap check
        is_overlap = set(active_test_indices.tolist()) & train_indices_set
        if "_regime_oos" in st.session_state:
            st.sidebar.success("✅ No IS/OOS overlap (OOS dataset)")
        elif is_overlap:
            overlap_dates = sorted(all_dates[list(is_overlap)])
            st.sidebar.error(
                f"⚠️ {len(is_overlap)} selected days overlap with training data! "
                f"First: {overlap_dates[0]}"
            )
        else:
            st.sidebar.success("✅ No IS/OOS overlap")

    # Backtest parameters (from meta defaults, user-overridable)
    env_p = meta.get("env_params", {})
    initial_amount = st.sidebar.number_input(
        "Initial Amount ($)", 1000, 10_000_000,
        int(env_p.get("initial_amount", 1_000_000)), step=100_000,
    )
    max_stock = st.sidebar.number_input(
        "Max Stock (action scale)", 1, 1000,
        int(env_p.get("max_stock", 100)),
    )
    cost_pct = st.sidebar.number_input(
        "Transaction Cost %", 0.0, 1.0,
        float(env_p.get("cost_pct", 0.001)) * 100, step=0.01,
    ) / 100

    # ── Run backtest ────────────────────────────────────────────────────
    run_btn = st.sidebar.button("🚀 Run Backtest", type="primary", use_container_width=True)

    if run_btn:
        # If an OOS regime override is active, use its data
        regime_oos = st.session_state.get("_regime_oos")
        bt_close = regime_oos["close"] if regime_oos else close
        bt_tech = regime_oos["tech"] if regime_oos else tech
        bt_dates = regime_oos["dates"] if regime_oos else all_dates
        bt_indices = regime_oos["test_indices"] if regime_oos else active_test_indices

        bt = Backtester(
            initial_amount=initial_amount,
            max_stock=max_stock,
            cost_pct=cost_pct,
            action_dim=bt_close.shape[1],
            device="cpu",
        )

        with st.spinner("Running backtest..."):
            result = bt.run_segments(
                checkpoint_path=str(ckpt),
                close_ary=bt_close,
                tech_ary=bt_tech,
                test_indices=bt_indices,
                vec_normalize_path=str(vec_norm) if vec_norm else None,
                dates=bt_dates,
            )

        # ── Equal-weight buy-and-hold baseline (same 28 stocks) ─────
        ew_values, ew_return = compute_equal_weight_baseline(
            bt_close, bt_indices, initial_amount,
        )
        ew_bl = compare_to_baseline(
            result.account_values, ew_values, ew_return,
            result.final_return * 100,
        )
        result.alpha = ew_bl["alpha"]
        result.first_beat_day = ew_bl["first_beat_day"]
        result.days_beating = ew_bl["days_beating"]
        result.pct_beating = ew_bl["pct_beating"]
        result.baseline_values = ew_values
        result.baseline_return = ew_bl["baseline_return"]

        # Store result in session state for persistence across reruns
        st.session_state["bt_result"] = result
        st.session_state["bt_ckpt_name"] = ckpt.name
        st.session_state["bt_test_indices"] = active_test_indices
        st.session_state["bt_tickers"] = tickers
        st.session_state["bt_close_ary"] = close

        # Persist to disk so analytics survives page reloads
        _bt_label = f"ElegantRL Split {split_idx}"
        _bt_acct = f"elegantrl_split{split_idx}"
        _save_bt(
            result=result, tickers=tickers,
            close_ary=close, test_indices=active_test_indices,
            model_type="elegantrl", label=_bt_label,
            account_key=_bt_acct,
        )
        st.session_state["bt_cache_label"] = _bt_label

    # ── Dataset Explorer (always visible once a split is selected) ──────
    explorer_train = [] if is_custom_oos else meta["train_indices"]
    explorer_test = active_test_indices
    _render_dataset_explorer(
        close, all_dates, explorer_train, explorer_test, tickers,
    )

    # ── Display results ─────────────────────────────────────────────────
    if "bt_result" not in st.session_state:
        st.info("Configure settings in the sidebar and click **Run Backtest**.")
        return

    result: BacktestResult = st.session_state["bt_result"]
    ckpt_name = st.session_state.get("bt_ckpt_name", "")

    st.subheader(f"Results — {ckpt_name}")

    # Metric cards
    cols = st.columns(7)
    metric_card(cols[0], "Final Return", result.final_return, fmt="{:+.2%}")
    metric_card(cols[1], "Ann. Return", result.ann_return, fmt="{:+.2%}")
    metric_card(cols[2], "Sharpe", result.sharpe, fmt="{:.3f}")
    metric_card(cols[3], "Sortino", result.sortino, fmt="{:.3f}")
    metric_card(cols[4], "Calmar", result.calmar, fmt="{:.3f}")
    metric_card(cols[5], "Max DD", result.max_drawdown, fmt="{:.2%}")
    metric_card(cols[6], "Win Rate", result.win_rate, fmt="{:.1%}")

    # EW buy-hold baseline row
    if result.alpha is not None:
        st.markdown("**vs EW Buy-Hold (same 28 stocks)**")
        bcols = st.columns(4)
        metric_card(bcols[0], "EW Return", result.baseline_return / 100, fmt="{:+.2%}")
        metric_card(bcols[1], "Alpha", result.alpha / 100, fmt="{:+.2%}")
        metric_card(bcols[2], "Days Beating", result.days_beating, fmt="{}")
        metric_card(bcols[3], "% Beating", result.pct_beating / 100, fmt="{:.1%}")

    # Segment info
    if result.segment_boundaries:
        n_segs = len(result.segment_boundaries) + 1
        st.markdown(f"**CPCV Segments: {n_segs}** — lines break at segment boundaries")
        seg_cols = st.columns(min(n_segs, 4))
        for i, (s, e) in enumerate(result.segment_date_ranges):
            seg_cols[i % len(seg_cols)].caption(f"Seg {i}: {s} → {e}")

    st.divider()

    # Charts
    tab_equity, tab_returns, tab_actions, tab_holdings, tab_data = st.tabs(
        ["Equity Curve", "Returns", "Actions", "Holdings", "Raw Data"]
    )

    with tab_equity:
        fig = _plot_equity_curve(result, title=f"Equity Curve — {ckpt_name}")
        st.plotly_chart(fig, width='stretch')

    with tab_returns:
        fig = _plot_daily_returns(result)
        st.plotly_chart(fig, width='stretch')

        # Rolling Sharpe
        if len(result.daily_returns) > 21:
            rolling_ret = pd.Series(result.daily_returns)
            rolling_sharpe = (
                rolling_ret.rolling(21).mean() / rolling_ret.rolling(21).std()
            ) * np.sqrt(252)
            fig_rs = go.Figure()
            _rs_use_dates = (result.dates is not None and len(result.dates) >= len(rolling_sharpe))
            if _rs_use_dates:
                _rs_dates_dt = pd.to_datetime(result.dates[:len(rolling_sharpe)])
                _rs_seg_starts = [0] + [b - 1 for b in (result.segment_boundaries or [])]
                _rs_seg_ends = [b - 1 for b in (result.segment_boundaries or [])] + [len(rolling_sharpe)]
                for _si in range(len(_rs_seg_starts)):
                    _s, _e = _rs_seg_starts[_si], _rs_seg_ends[_si]
                    fig_rs.add_trace(go.Scatter(
                        x=list(_rs_dates_dt[_s:_e]),
                        y=rolling_sharpe.values[_s:_e], mode="lines",
                        name="21-day Rolling Sharpe",
                        legendgroup="rs", showlegend=(_si == 0),
                        line=dict(color="#FF9800"),
                    ))
            else:
                fig_rs.add_trace(go.Scatter(
                    y=rolling_sharpe.values, mode="lines",
                    name="21-day Rolling Sharpe",
                    line=dict(color="#FF9800"),
                ))
            if result.segment_date_ranges and _rs_use_dates:
                for _si in range(len(result.segment_date_ranges)):
                    _s_idx = _rs_seg_starts[_si]
                    _e_idx = max(0, _rs_seg_ends[_si] - 1)
                    _x_s = _rs_dates_dt[min(_s_idx, len(_rs_dates_dt) - 1)]
                    _x_e = _rs_dates_dt[min(_e_idx, len(_rs_dates_dt) - 1)]
                    fig_rs.add_vline(x=_x_s, line_dash="dash", line_color="green", opacity=0.7, line_width=2)
                    fig_rs.add_vline(x=_x_e, line_dash="dash", line_color="red", opacity=0.7, line_width=2)
            fig_rs.update_layout(title="Rolling Sharpe (21-day)", height=300)
            st.plotly_chart(fig_rs, width='stretch')

    with tab_actions:
        fig = _plot_action_heatmap(result, tickers=tickers)
        if fig:
            st.plotly_chart(fig, width='stretch')
        else:
            st.info("No action data available")

        # Action statistics
        if result.action_int_history.shape[0] > 0:
            st.subheader("Action Statistics")
            acts = result.action_int_history
            stock_names = tickers if tickers and len(tickers) == acts.shape[1] else [f"Stock {i}" for i in range(acts.shape[1])]
            act_df = pd.DataFrame({
                "Stock": stock_names,
                "Mean Action": acts.mean(axis=0),
                "Std Action": acts.std(axis=0),
                "Buy Days": (acts > 0).sum(axis=0),
                "Sell Days": (acts < 0).sum(axis=0),
                "Hold Days": (acts == 0).sum(axis=0),
            })
            st.dataframe(act_df, width='stretch', hide_index=True)

    with tab_holdings:
        _render_holdings_tab(result, tickers, active_test_indices, close)

    with tab_data:
        st.subheader("Account Values")
        av_df = pd.DataFrame({"account_value": result.account_values})
        if result.dates is not None and len(result.dates) >= len(result.account_values) - 1:
            av_df["date"] = ["start"] + list(result.dates)
        st.dataframe(av_df, width='stretch', hide_index=True)

        # Download CSV
        csv = av_df.to_csv(index=False)
        st.download_button(
            "📥 Download CSV",
            csv,
            file_name=f"backtest_{ckpt_name}.csv",
            mime="text/csv",
        )

    # ── Compare multiple checkpoints ────────────────────────────────────
    st.divider()
    with st.expander("🔄 Compare Checkpoints"):
        st.caption("Run backtests with different checkpoints, then compare here.")
        if "bt_comparisons" not in st.session_state:
            st.session_state["bt_comparisons"] = {}

        if st.button("Save current result for comparison"):
            st.session_state["bt_comparisons"][ckpt_name] = {
                "account_values": result.account_values,
                "sharpe": result.sharpe,
                "final_return": result.final_return,
                "max_drawdown": result.max_drawdown,
            }
            st.success(f"Saved {ckpt_name}")

        comps = st.session_state["bt_comparisons"]
        if len(comps) >= 2:
            fig = go.Figure()
            for name, data in comps.items():
                fig.add_trace(go.Scatter(
                    y=data["account_values"], mode="lines", name=name,
                ))
            fig.update_layout(
                title="Checkpoint Comparison",
                yaxis_title="Portfolio Value ($)",
                height=400,
            )
            st.plotly_chart(fig, width='stretch')

            comp_df = pd.DataFrame([
                {"Checkpoint": name, "Sharpe": d["sharpe"],
                 "Return": d["final_return"], "Max DD": d["max_drawdown"]}
                for name, d in comps.items()
            ])
            st.dataframe(comp_df, width='stretch', hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════
# Ensemble backtest
# ═══════════════════════════════════════════════════════════════════════════

def _render_ensemble_backtest():
    """Ensemble backtest — blend multiple ElegantRL actors by turbulence regime."""

    st.markdown(
        "Run **multiple ElegantRL actors** simultaneously and blend their actions "
        "using turbulence-based regime weighting."
    )

    # ── Dataset ──────────────────────────────────────────────────────────
    npz_options: dict[str, Path] = {"CPCV OOS (2021–2023)": DEFAULT_NPZ}
    for name, path in _list_custom_oos_npz().items():
        label = name.replace("oos_", "Holdout ").replace("_", " → ", 1)
        npz_options[label] = path

    if len(npz_options) > 1:
        npz_label = st.selectbox("Dataset", list(npz_options.keys()), key="ens_npz_select")
        npz_path = npz_options[npz_label]
    else:
        npz_path = DEFAULT_NPZ

    if not npz_path.exists():
        st.error(f"Dataset not found: {npz_path}")
        return

    close, tech, all_dates, tickers = _load_npz_cached(str(npz_path))
    n_days, n_stocks = close.shape
    is_custom_oos = npz_path != DEFAULT_NPZ

    # ── Discover available splits ────────────────────────────────────────
    meta_files = _find_meta_files()
    if not meta_files:
        st.error("No split_*_meta.json files found in rl_models/elegantRL/")
        return

    st.sidebar.header("Ensemble Settings")

    # ── Model selection ──────────────────────────────────────────────────
    st.sidebar.subheader("Models — Training Profile")

    # Load training dataset for regime characterisation & in-sample turbulence
    _train_close, _train_tech, _train_dates, _ = _load_npz_cached(str(DEFAULT_NPZ))

    available_splits = {}
    for mname, mpath in meta_files.items():
        with open(mpath) as f:
            m = json.load(f)
        si = m["split_idx"]
        ckpts = _find_checkpoints_for_split(si)
        vn = _find_vec_normalize_for_split(si)
        if ckpts:
            # Compute per-segment training regime metadata
            train_idx = np.array(m["train_indices"])
            train_segs = _split_contiguous_segments(train_idx)
            n_segs = len(train_segs)

            # Per-segment: dates, return, drawdown, regime tag
            seg_infos = []
            regime_counts = {"bear": 0, "bull": 0, "flat": 0}
            worst_dd = 0.0
            for seg in train_segs:
                seg_close = _train_close[seg].mean(axis=1)
                seg_ret = float((seg_close[-1] / seg_close[0] - 1) * 100)
                peak = np.maximum.accumulate(seg_close)
                seg_dd = float(((seg_close - peak) / peak).min() * 100)
                worst_dd = min(worst_dd, seg_dd)
                # Classify by drawdown exposure, not just net return
                # A segment with +9% net but -22% DD trained through a bear
                pct_in_dd10 = float((((seg_close - peak) / peak) < -0.10).sum()
                                    / len(seg) * 100)
                if seg_dd < -15 or pct_in_dd10 > 20:
                    seg_regime = "bear"
                elif seg_ret > 12 and seg_dd > -10:
                    seg_regime = "bull"
                else:
                    seg_regime = "flat"
                regime_counts[seg_regime] += 1
                seg_infos.append({
                    "dates": f"{_train_dates[seg[0]][:7]}→{_train_dates[seg[-1]][:7]}",
                    "days": len(seg),
                    "ret": seg_ret,
                    "dd": seg_dd,
                    "regime": seg_regime,
                })

            # Overall regime = dominant regime across segments
            if regime_counts["bear"] > regime_counts["bull"]:
                regime_tag = "🐻 Bear-trained"
            elif regime_counts["bull"] > regime_counts["bear"]:
                regime_tag = "🐂 Bull-trained"
            elif regime_counts["bear"] > 0 and regime_counts["bull"] > 0:
                regime_tag = "🔀 Mixed"
            else:
                regime_tag = "⚖️ Sideways"

            # Ensemble role hint — what this model is good for
            if "Bear" in regime_tag:
                role_hint = "defensive — weight ↑ in high vol"
            elif "Bull" in regime_tag:
                role_hint = "growth — weight ↑ in low vol"
            elif "Mixed" in regime_tag:
                role_hint = "all-weather — balanced weight"
            else:
                role_hint = "balanced — even across regimes"

            available_splits[si] = {
                "meta_name": mname,
                "meta": m,
                "checkpoints": ckpts,
                "vec_normalize": vn,
                "regime_tag": regime_tag,
                "role_hint": role_hint,
                "seg_infos": seg_infos,
                "n_segs": n_segs,
                "train_days": len(train_idx),
                "worst_dd": worst_dd,
            }

    if len(available_splits) < 2:
        st.error("Need at least 2 splits with checkpoints for ensemble mode.")
        return

    # Checkboxes per split with regime metadata
    selected_splits = []
    selected_ckpts = []
    selected_vns = []
    selected_labels = []

    for si in sorted(available_splits.keys()):
        info = available_splits[si]
        tag = info["regime_tag"]

        # Build trader-friendly training summary
        total_days = info["train_days"]
        dd_str = f", DD {info['worst_dd']:.0f}%" if info["worst_dd"] < -5 else ""
        if info["n_segs"] == 1:
            seg = info["seg_infos"][0]
            mkt_dir = "↑" if seg["ret"] > 2 else ("↓" if seg["ret"] < -2 else "→")
            seg_summary = f"Trained {total_days}d ({seg['dates']}) · mkt {mkt_dir}{abs(seg['ret']):.0f}%{dd_str}"
        else:
            dirs = []
            for s in info["seg_infos"]:
                if s["ret"] > 2:
                    dirs.append(f"↑{s['ret']:.0f}%")
                elif s["ret"] < -2:
                    dirs.append(f"↓{abs(s['ret']):.0f}%")
                else:
                    dirs.append("flat")
            seg_summary = f"Trained {total_days}d ({info['n_segs']} periods) · mkt: {', '.join(dirs)}{dd_str}"

        checked = st.sidebar.checkbox(
            f"Split {si}  {tag}",
            value=True, key=f"ens_split_{si}",
        )
        st.sidebar.caption(
            f"  {seg_summary}\n  Use: {info['role_hint']}"
        )
        if checked:
            # If multiple checkpoints, let user pick
            if len(info["checkpoints"]) > 1:
                ckpt_name = st.sidebar.selectbox(
                    f"  Split {si} checkpoint",
                    [c.name for c in info["checkpoints"]],
                    key=f"ens_ckpt_{si}",
                )
                ckpt = RL_DIR / ckpt_name
            else:
                ckpt = info["checkpoints"][0]

            selected_splits.append(si)
            selected_ckpts.append(str(ckpt))
            selected_vns.append(str(info["vec_normalize"]) if info["vec_normalize"] else None)
            selected_labels.append(f"Split {si}")

    n_models = len(selected_splits)
    if n_models < 2:
        st.sidebar.warning("Select at least 2 models.")
        return

    st.sidebar.caption(f"{n_models} models selected: {', '.join(selected_labels)}")

    # ── Regime weight table ──────────────────────────────────────────────
    st.sidebar.subheader("Regime Detection")

    regime_mode = st.sidebar.radio(
        "Mode",
        ["fixed", "adaptive"],
        format_func={"fixed": "Fixed Thresholds", "adaptive": "Adaptive Quantile (FinRL)"}.get,
        horizontal=True, key="ens_regime_mode",
        help=(
            "**Fixed**: Static turbulence thresholds. "
            "**Adaptive**: Rolling mean vs in-sample quantiles "
            "(matches FinRL ensemble training script)."
        ),
    )

    # Common: in-sample turbulence from training indices
    # Needed for adaptive mode; also shown as reference for fixed mode
    _all_train_indices = set()
    for si in selected_splits:
        _all_train_indices.update(available_splits[si]["meta"]["train_indices"])
    # Use full training dataset tech (not OOS slice) for in-sample turbulence
    _full_turb = _train_tech[:, TURBULENCE_COL]
    _insample_turb = _full_turb[sorted(_all_train_indices)] \
        if _all_train_indices else _full_turb

    adaptive_classifier = None
    turb_lo = float(DEFAULT_TURBULENCE_THRESHOLDS[0])
    turb_hi = float(DEFAULT_TURBULENCE_THRESHOLDS[1])

    if regime_mode == "fixed":
        turb_lo = st.sidebar.number_input(
            "Low → Medium threshold",
            0.0, 500.0,
            float(DEFAULT_TURBULENCE_THRESHOLDS[0]),
            step=1.0, key="ens_turb_lo",
            help="Turbulence below this = Low regime (P50 of training data)",
        )
        turb_hi = st.sidebar.number_input(
            "Medium → High threshold",
            0.0, 500.0,
            float(DEFAULT_TURBULENCE_THRESHOLDS[1]),
            step=1.0, key="ens_turb_hi",
            help="Turbulence above this = High regime (P90 of training data)",
        )
    else:
        # Adaptive quantile settings
        st.sidebar.caption(
            "Uses rolling turbulence mean vs in-sample quantiles. "
            "When rolling mean > P_high → volatile (tighter thresholds). "
            "Otherwise → calm (relaxed thresholds, capped at P_cap)."
        )
        q_high = st.sidebar.slider(
            "Upper quantile (P_high)",
            0.50, 0.99, 0.90, 0.01,
            key="ens_q_high",
            help="In-sample quantile for volatile detection",
        )
        q_low = st.sidebar.slider(
            "Lower quantile (P_low)",
            0.10, 0.80, 0.50, 0.01,
            key="ens_q_low",
            help="In-sample quantile for low→medium boundary",
        )
        q_cap = st.sidebar.slider(
            "Cap quantile (P_cap)",
            0.90, 1.00, 0.99, 0.01,
            key="ens_q_cap",
            help="Hard cap to prevent extreme outlier thresholds",
        )
        lookback = st.sidebar.number_input(
            "Rolling lookback (days)",
            5, 252, 20, step=5,
            key="ens_lookback",
            help="Window for computing rolling turbulence mean (20d reacts to crashes; 63 ≈ 1 quarter)",
        )

        # Show computed in-sample quantiles
        _p_lo = float(np.quantile(_insample_turb, q_low))
        _p_hi = float(np.quantile(_insample_turb, q_high))
        _p_cap = float(np.quantile(_insample_turb, q_cap))
        st.sidebar.caption(
            f"In-sample: P{q_low*100:.0f}={_p_lo:.1f}  "
            f"P{q_high*100:.0f}={_p_hi:.1f}  "
            f"P{q_cap*100:.0f}={_p_cap:.1f}  "
            f"({len(_insample_turb)} train days)"
        )

        adaptive_classifier = AdaptiveTurbulenceClassifier(
            insample_turbulence=_insample_turb,
            quantile_high=q_high,
            quantile_low=q_low,
            quantile_cap=q_cap,
            lookback=lookback,
        )

    # Editable weight table
    st.sidebar.markdown("**Per-regime model weights** (must sum to 1.0)")

    regime_weights = {}
    regime_labels = [
        (REGIME_LOW, "🟢 Low Vol"),
        (REGIME_MED, "🟡 Medium Vol"),
        (REGIME_HIGH, "🔴 High Vol"),
    ]

    # ── Data-driven weight optimization ──────────────────────────────────
    # Run each model solo on the selected dataset, classify each day's
    # regime, compute per-model mean daily return per regime, then derive
    # weights via softmax so the best performer in each regime gets the
    # most weight.  Cached in session_state to avoid re-running.
    _regime_tag = regime_mode
    if regime_mode == "adaptive":
        _regime_tag += f"_{q_high}_{q_low}_{q_cap}_{lookback}"
    else:
        _regime_tag += f"_{turb_lo}_{turb_hi}"
    _opt_cache_key = f"opt_w_{'-'.join(map(str, selected_splits))}_{_regime_tag}"

    def _optimize_weights() -> dict[int, list[float]]:
        """Derive regime weights from per-model solo performance."""
        import math as _math

        n = len(selected_splits)
        # Classify each day's regime
        _turb = tech[:, TURBULENCE_COL]
        _buf: list[float] = []
        _day_reg = []
        for tv in _turb:
            if adaptive_classifier:
                # Use a temporary copy to avoid polluting the real classifier
                _buf.append(float(tv))
                _win = _buf[-20:]
                _rm = float(np.mean(_win))
                _phi = adaptive_classifier.insample_p_high
                _pcp = adaptive_classifier.insample_p_cap
                _plo = adaptive_classifier.insample_p_low
                _ehi = _phi if _rm > _phi else (_phi + _pcp) / 2
                _ehi = min(_ehi, _pcp)
                _elo = _plo * (_ehi / (_pcp + 1e-9))
                if tv >= _ehi:
                    _day_reg.append(REGIME_HIGH)
                elif tv >= _elo:
                    _day_reg.append(REGIME_MED)
                else:
                    _day_reg.append(REGIME_LOW)
            else:
                if tv >= turb_hi:
                    _day_reg.append(REGIME_HIGH)
                elif tv >= turb_lo:
                    _day_reg.append(REGIME_MED)
                else:
                    _day_reg.append(REGIME_LOW)
        _day_reg = np.array(_day_reg)

        # Run each model solo
        model_regime_ret: dict[int, dict[int, float]] = {}
        for idx, si in enumerate(selected_splits):
            _bt = Backtester(
                initial_amount=1_000_000, max_stock=100, cost_pct=0.001,
                action_dim=close.shape[1], device="cpu",
            )
            _ckpt = str(selected_ckpts[idx])
            _vn = str(selected_vns[idx]) if selected_vns[idx] else None
            _res = _bt.run(
                checkpoint_path=_ckpt, close_ary=close, tech_ary=tech,
                vec_normalize_path=_vn, dates=all_dates,
            )
            _acct = np.array(_res.account_values)
            _dret = np.diff(_acct) / _acct[:-1] * 100
            _reg_aligned = _day_reg[1:]
            model_regime_ret[si] = {}
            for rid in [REGIME_LOW, REGIME_MED, REGIME_HIGH]:
                mask = _reg_aligned == rid
                model_regime_ret[si][rid] = float(_dret[mask].mean()) if mask.sum() > 0 else 0.0

        # Softmax with temperature=0.1 (moderate concentration)
        _temp = 0.1
        opt_w: dict[int, list[float]] = {}
        for rid in [REGIME_LOW, REGIME_MED, REGIME_HIGH]:
            rets = [model_regime_ret[si][rid] for si in selected_splits]
            exp_r = [_math.exp(r / _temp) for r in rets]
            _total = sum(exp_r)
            w = [round(e / _total, 2) for e in exp_r]
            w[-1] = round(1.0 - sum(w[:-1]), 2)
            opt_w[rid] = w
        return opt_w

    # Optimize button
    if st.sidebar.button("⚡ Optimize Weights", key="opt_weights_btn",
                         help="Run each model solo, measure per-regime returns, derive optimal weights"):
        with st.sidebar:
            with st.spinner("Running solo backtests..."):
                st.session_state[_opt_cache_key] = _optimize_weights()

    # Use optimized weights if available, else heuristic defaults
    _optimized = st.session_state.get(_opt_cache_key)

    def _default_w(regime_id: int) -> list[float]:
        if _optimized:
            return _optimized[regime_id]

        tags = [available_splits[si]["regime_tag"] for si in selected_splits]
        n_bear = sum(1 for t in tags if "Bear" in t)
        n_bull = sum(1 for t in tags if "Bull" in t)

        if n_bear == 0 and n_bull == 0:
            return [1.0 / n_models] * n_models

        raw = []
        for t in tags:
            if regime_id == REGIME_HIGH:
                if "Bear" in t:
                    raw.append(3.0)
                elif "Bull" in t:
                    raw.append(0.5)
                else:
                    raw.append(1.0)
            elif regime_id == REGIME_LOW:
                if "Bull" in t:
                    raw.append(3.0)
                elif "Bear" in t:
                    raw.append(0.5)
                else:
                    raw.append(1.0)
            else:  # REGIME_MED — slight bear lean
                if "Bear" in t:
                    raw.append(1.5)
                elif "Bull" in t:
                    raw.append(0.8)
                else:
                    raw.append(1.0)
        total = sum(raw)
        weights = [round(r / total, 2) for r in raw]
        weights[-1] = round(1.0 - sum(weights[:-1]), 2)
        return weights

    if _optimized:
        st.sidebar.caption("✅ Weights optimized from solo backtest performance")

    weight_error = False
    for rid, rlabel in regime_labels:
        defaults = _default_w(rid)
        cols = st.sidebar.columns(n_models + 1)
        cols[0].markdown(f"**{rlabel}**")
        w_list = []
        for i in range(n_models):
            val = cols[i + 1].number_input(
                selected_labels[i],
                0.0, 1.0, defaults[i], step=0.05,
                key=f"ens_w_{rid}_{i}",
                label_visibility="collapsed" if rid != REGIME_LOW else "visible",
            )
            w_list.append(val)
        w_sum = sum(w_list)
        if abs(w_sum - 1.0) > 0.02:
            st.sidebar.error(f"{rlabel}: weights sum to {w_sum:.2f}, should be 1.0")
            weight_error = True
        regime_weights[rid] = w_list

    # Weight column headers
    if n_models <= 5:
        header_cols = st.sidebar.columns(n_models + 1)
        header_cols[0].caption("")
        for i, lbl in enumerate(selected_labels):
            header_cols[i + 1].caption(lbl)

    # ── Test indices ─────────────────────────────────────────────────────
    # Collect per-model OOS indices for OOS-aware blending.
    # For custom OOS datasets, all models are unseen → every model is active
    # on every day, enabling full turbulence-weighted blending.
    per_model_test_indices = []
    if is_custom_oos:
        # All data is OOS for every model
        all_oos = np.arange(n_days)
        for _ in selected_splits:
            per_model_test_indices.append(all_oos)
        st.sidebar.success(
            f"Holdout OOS: {all_dates[0]} → {all_dates[-1]} ({n_days}d) — "
            f"all {n_models} models active every day"
        )
    else:
        all_test_sets = []
        for si in selected_splits:
            ti = np.array(available_splits[si]["meta"]["test_indices"])
            per_model_test_indices.append(ti)
            all_test_sets.append(set(ti.tolist()))

        union_count = len(set.union(*all_test_sets))
        inter_count = len(set.intersection(*all_test_sets))

        # Count days with N models OOS
        from collections import Counter
        _day_model_counts = Counter()
        for day in set.union(*all_test_sets):
            _n_oos = sum(1 for s in all_test_sets if day in s)
            _day_model_counts[_n_oos] += 1

        st.sidebar.caption(f"Union: {union_count}d")
        _blend_info = []
        for n_active in sorted(_day_model_counts.keys()):
            cnt = _day_model_counts[n_active]
            pct = cnt / union_count * 100
            _blend_info.append(f"{n_active} model{'s' if n_active > 1 else ''}: {cnt}d ({pct:.0f}%)")
        st.sidebar.caption("Blending: " + " · ".join(_blend_info))

        if union_count == 0:
            st.error("No OOS days in the union of selected models.")
            return

    # ── Backtest parameters ──────────────────────────────────────────────
    env_p = available_splits[selected_splits[0]]["meta"].get("env_params", {})
    initial_amount = st.sidebar.number_input(
        "Initial Amount ($)", 1000, 10_000_000,
        int(env_p.get("initial_amount", 1_000_000)), step=100_000,
        key="ens_initial_amount",
    )
    max_stock = st.sidebar.number_input(
        "Max Stock (action scale)", 1, 1000,
        int(env_p.get("max_stock", 100)),
        key="ens_max_stock",
    )
    cost_pct = st.sidebar.number_input(
        "Transaction Cost %", 0.0, 1.0,
        float(env_p.get("cost_pct", 0.001)) * 100, step=0.01,
        key="ens_cost_pct",
    ) / 100

    # ── Run ──────────────────────────────────────────────────────────────
    run_btn = st.sidebar.button(
        "🚀 Run Ensemble Backtest", type="primary",
        use_container_width=True, disabled=weight_error,
    )

    if run_btn and not weight_error:
        ebt = EnsembleBacktester(
            initial_amount=initial_amount,
            max_stock=max_stock,
            cost_pct=cost_pct,
            action_dim=close.shape[1],
            device="cpu",
            turbulence_thresholds=(turb_lo, turb_hi),
            regime_weights=regime_weights,
            adaptive_classifier=adaptive_classifier,
        )

        with st.spinner(f"Running ensemble backtest ({n_models} models)..."):
            ens_result = ebt.run_segments(
                checkpoint_paths=selected_ckpts,
                close_ary=close,
                tech_ary=tech,
                per_model_test_indices=per_model_test_indices,
                vec_normalize_paths=selected_vns,
                model_labels=selected_labels,
                dates=all_dates,
            )

        result = ens_result.result

        # ── Equal-weight buy-and-hold baseline (same stocks) ─────────
        # Derive union test indices
        _union_test = np.array(sorted(
            set().union(*(set(ti.tolist()) for ti in per_model_test_indices))
        ))
        ew_values, ew_return = compute_equal_weight_baseline(
            close, _union_test, initial_amount,
        )
        ew_bl = compare_to_baseline(
            result.account_values, ew_values, ew_return,
            result.final_return * 100,
        )
        result.alpha = ew_bl["alpha"]
        result.first_beat_day = ew_bl["first_beat_day"]
        result.days_beating = ew_bl["days_beating"]
        result.pct_beating = ew_bl["pct_beating"]
        result.baseline_values = ew_values
        result.baseline_return = ew_bl["baseline_return"]

        # Store for display + analytics
        st.session_state["ens_result"] = ens_result
        st.session_state["bt_result"] = result
        st.session_state["bt_tickers"] = tickers
        st.session_state["bt_close_ary"] = close
        st.session_state["bt_test_indices"] = _union_test
        st.session_state["bt_ckpt_name"] = f"Ensemble ({', '.join(selected_labels)})"

        lbl = f"Ensemble {'+'.join(f'S{s}' for s in selected_splits)}"
        _save_bt(
            result=result, tickers=tickers,
            close_ary=close, test_indices=_union_test,
            model_type="ensemble", label=lbl,
            account_key="ensemble",
        )
        st.session_state["bt_cache_label"] = lbl

    # ── Display ──────────────────────────────────────────────────────────
    if "ens_result" not in st.session_state:
        st.info("Configure ensemble settings in the sidebar and click **Run Ensemble Backtest**.")
        return

    ens_result: EnsembleResult = st.session_state["ens_result"]
    result: BacktestResult = ens_result.result

    st.subheader(f"Ensemble Results — {', '.join(ens_result.per_model_labels)}")

    # ── Metric cards ─────────────────────────────────────────────────────
    cols = st.columns(7)
    metric_card(cols[0], "Final Return", result.final_return, fmt="{:+.2%}")
    metric_card(cols[1], "Ann. Return", result.ann_return, fmt="{:+.2%}")
    metric_card(cols[2], "Sharpe", result.sharpe, fmt="{:.3f}")
    metric_card(cols[3], "Sortino", result.sortino, fmt="{:.3f}")
    metric_card(cols[4], "Calmar", result.calmar, fmt="{:.3f}")
    metric_card(cols[5], "Max DD", result.max_drawdown, fmt="{:.2%}")
    metric_card(cols[6], "Win Rate", result.win_rate, fmt="{:.1%}")

    # EW buy-hold baseline
    if result.alpha is not None:
        st.markdown("**vs EW Buy-Hold (same stocks)**")
        bcols = st.columns(4)
        metric_card(bcols[0], "EW Return", result.baseline_return / 100, fmt="{:+.2%}")
        metric_card(bcols[1], "Alpha", result.alpha / 100, fmt="{:+.2%}")
        metric_card(bcols[2], "Days Beating", result.days_beating, fmt="{}")
        metric_card(bcols[3], "% Beating", result.pct_beating / 100, fmt="{:.1%}")

    # Regime distribution summary (visible without opening Regime tab)
    if ens_result.regime_history is not None:
        _rh = ens_result.regime_history
        _rtotal = len(_rh)
        _rlow = int((_rh == REGIME_LOW).sum())
        _rmed = int((_rh == REGIME_MED).sum())
        _rhigh = int((_rh == REGIME_HIGH).sum())
        _mode_lbl = "Adaptive" if ens_result.regime_mode == "adaptive" else "Fixed"
        st.markdown(
            f"**Regime ({_mode_lbl}):** "
            f"🟢 Low {_rlow} ({_rlow/_rtotal*100:.0f}%) · "
            f"🟡 Med {_rmed} ({_rmed/_rtotal*100:.0f}%) · "
            f"🔴 High {_rhigh} ({_rhigh/_rtotal*100:.0f}%)"
        )

    # Segment info
    if result.segment_boundaries:
        n_segs = len(result.segment_boundaries) + 1
        st.markdown(f"**CPCV Segments: {n_segs}**")
        seg_cols = st.columns(min(n_segs, 4))
        for i, (s, e) in enumerate(result.segment_date_ranges):
            seg_cols[i % len(seg_cols)].caption(f"Seg {i}: {s} → {e}")

    st.divider()

    # ── Charts ───────────────────────────────────────────────────────────
    tab_equity, tab_regime, tab_compare, tab_returns, tab_weights, tab_data = st.tabs(
        ["Equity Curve", "Regime Timeline", "Model Comparison", "Returns", "Weight Analysis", "Raw Data"]
    )

    # ── 1) Equity Curve (ensemble + individual overlays) ─────────────────
    with tab_equity:
        fig = make_subplots(
            rows=2, cols=1, shared_xaxes=True,
            row_heights=[0.7, 0.3], vertical_spacing=0.05,
        )

        # Use date x-axis when dates are available (creates natural gap)
        _has_solo_dates = bool(ens_result.per_model_dates)
        _use_date_x = (
            result.dates is not None
            and len(result.dates) > 0
        )

        if _use_date_x:
            all_dates_dt = pd.to_datetime(result.dates)
            # dates is 1 shorter than account_values (no date for initial value)
            x_ens = list(all_dates_dt)
            y_ens = result.account_values[1:]
        else:
            x_ens = list(range(len(result.account_values)))
            y_ens = result.account_values

        # Drawdown (full array, will be sliced per segment)
        running_max = np.maximum.accumulate(result.account_values)
        dd_full = (result.account_values - running_max) / running_max * 100

        # Segment ranges for split traces
        ens_seg_starts = [0] + (result.segment_boundaries or [])
        ens_seg_ends = (result.segment_boundaries or []) + [len(result.account_values)]

        # Plot per-segment traces for ensemble + drawdown
        for seg_i in range(len(ens_seg_starts)):
            s, e = ens_seg_starts[seg_i], ens_seg_ends[seg_i]
            show = (seg_i == 0)
            if _use_date_x:
                # dates array is offset by 1 from account_values
                ds = max(0, s - 1) if s > 0 else 0
                de = min(e - 1, len(result.dates))
                seg_x = list(all_dates_dt[ds:de])
                seg_y = y_ens[ds:de]
                seg_dd = dd_full[s:e][1:] if s == 0 else dd_full[s:e]
                seg_dd = seg_dd[:len(seg_x)]
            else:
                seg_x = list(range(s, e))
                seg_y = y_ens[s:e]
                seg_dd = dd_full[s:e]

            fig.add_trace(
                go.Scatter(x=seg_x, y=seg_y, name="Ensemble",
                           legendgroup="ensemble", showlegend=show,
                           line=dict(color="#2196F3", width=3)),
                row=1, col=1,
            )
            fig.add_trace(
                go.Scatter(x=seg_x[:len(seg_dd)], y=seg_dd, name="Drawdown %",
                           legendgroup="drawdown", showlegend=show,
                           fill="tozeroy", line=dict(color="#F44336")),
                row=2, col=1,
            )

        # Per-model solo lines
        model_colors = ["#FF9800", "#4CAF50", "#F44336", "#9C27B0", "#00BCD4"]
        for i, (eq, lbl) in enumerate(
            zip(ens_result.per_model_equity, ens_result.per_model_labels)
        ):
            if _has_solo_dates and i < len(ens_result.per_model_dates):
                solo_d = ens_result.per_model_dates[i]
                if solo_d is not None and len(eq) == len(solo_d) + 1:
                    fig.add_trace(
                        go.Scatter(x=list(pd.to_datetime(solo_d)), y=eq[1:],
                                   name=f"{lbl} (OOS)",
                                   line=dict(color=model_colors[i % len(model_colors)],
                                             width=1.5, dash="dash")),
                        row=1, col=1,
                    )
            elif not _use_date_x and len(eq) == len(x_ens):
                fig.add_trace(
                    go.Scatter(x=x_ens, y=eq,
                               name=lbl,
                               line=dict(color=model_colors[i % len(model_colors)],
                                         width=1.5, dash="dash")),
                    row=1, col=1,
                )

        # EW Buy-Hold baseline (split per segment for visual gap)
        if result.baseline_values is not None:
            bl_full = result.baseline_values.astype(float).copy()
            for seg_i in range(len(ens_seg_starts)):
                s, e = ens_seg_starts[seg_i], ens_seg_ends[seg_i]
                show_bl = (seg_i == 0)
                if _use_date_x:
                    ds = max(0, s - 1) if s > 0 else 0
                    de = min(e - 1, len(result.dates))
                    seg_bl_x = list(all_dates_dt[ds:de])
                    seg_bl_y = bl_full[1:e] if s == 0 else bl_full[s:e]
                    seg_bl_y = seg_bl_y[:len(seg_bl_x)]
                else:
                    seg_bl_x = list(range(s, e))
                    seg_bl_y = bl_full[s:min(e, len(bl_full))]
                if len(seg_bl_y) > 0:
                    fig.add_trace(
                        go.Scatter(x=seg_bl_x[:len(seg_bl_y)], y=seg_bl_y,
                                   name="EW Buy-Hold",
                                   legendgroup="ew_baseline", showlegend=show_bl,
                                   line=dict(color="gray", width=1.5, dash="dot")),
                        row=1, col=1,
                    )

        # Mark each CPCV test segment: green dashed at start, red dashed at end
        if result.segment_date_ranges:
            n_ens = len(x_ens)
            # segment_boundaries are in account_values space (1 longer than dates)
            # When using date x-axis, shift by -1 to get dates-space indices
            if _use_date_x:
                _sb = result.segment_boundaries or []
                seg_starts = [0] + [b - 1 for b in _sb]
                seg_ends = [b - 2 for b in _sb] + [n_ens - 1]
            else:
                seg_starts = [0] + (result.segment_boundaries or [])
                seg_ends = [(b - 1) for b in (result.segment_boundaries or [])] + [n_ens - 1]

            for si in range(len(result.segment_date_ranges)):
                s_idx = max(0, min(seg_starts[si], n_ens - 1))
                e_idx = max(0, min(seg_ends[si], n_ens - 1))
                if _use_date_x:
                    x_s = all_dates_dt[min(s_idx, len(all_dates_dt) - 1)]
                    x_e = all_dates_dt[min(e_idx, len(all_dates_dt) - 1)]
                else:
                    x_s, x_e = s_idx, e_idx
                for row_i in (1, 2):
                    fig.add_vline(x=x_s, line_dash="dash", line_color="green",
                                  opacity=0.7, line_width=2, row=row_i, col=1)
                    fig.add_vline(x=x_e, line_dash="dash", line_color="red",
                                  opacity=0.7, line_width=2, row=row_i, col=1)
                if _use_date_x:
                    x_seg_mid = x_s + (x_e - x_s) / 2
                else:
                    x_seg_mid = (s_idx + e_idx) / 2
                fig.add_annotation(
                    x=x_seg_mid, y=0.95, yref="paper",
                    text=f"CPCV Test {si + 1}<br>{result.segment_date_ranges[si][0][:10]} → {result.segment_date_ranges[si][1][:10]}",
                    showarrow=False,
                    font=dict(size=9, color="#1565C0"),
                    bgcolor="rgba(227,242,253,0.85)",
                    bordercolor="#1565C0", borderwidth=1, borderpad=3,
                    xanchor="center", yanchor="top",
                )

            for gi in range(len(result.segment_date_ranges) - 1):
                prev_end_dt = pd.Timestamp(result.segment_date_ranges[gi][1])
                next_start_dt = pd.Timestamp(result.segment_date_ranges[gi + 1][0])
                gap_days = (next_start_dt - prev_end_dt).days
                if gap_days > 0:
                    prev_e = max(0, min(seg_ends[gi], n_ens - 1))
                    next_s = max(0, min(seg_starts[gi + 1], n_ens - 1))
                    if _use_date_x:
                        x_prev = all_dates_dt[min(prev_e, len(all_dates_dt) - 1)]
                        x_next = all_dates_dt[min(next_s, len(all_dates_dt) - 1)]
                        x_mid = x_prev + (x_next - x_prev) / 2
                    else:
                        x_mid = (prev_e + next_s) / 2
                if gap_days > 0:
                    fig.add_annotation(
                        x=x_mid, y=0.5, yref="paper",
                        text=f"CPCV gap<br>{gap_days}d",
                        showarrow=False,
                        font=dict(size=9, color="gray"),
                        bgcolor="rgba(255,255,255,0.8)",
                        bordercolor="gray", borderwidth=1,
                        xanchor="center", yanchor="middle",
                    )

        fig.update_layout(
            title="Ensemble Equity Curve (solid) vs Individual Models (dashed)",
            height=550,
            yaxis_title="Portfolio Value ($)",
            yaxis2_title="Drawdown %",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
        )
        st.plotly_chart(fig, width='stretch')

    # ── 2) Regime Timeline ───────────────────────────────────────────────
    with tab_regime:
        if ens_result.regime_history is not None and ens_result.turbulence_history is not None:
            fig_reg = make_subplots(
                rows=2, cols=1, shared_xaxes=True,
                row_heights=[0.6, 0.4], vertical_spacing=0.08,
                subplot_titles=("Turbulence & Regime Bands", "Regime Classification"),
            )

            # Use dates for x-axis when available (ensemble dates[1:] aligns with history arrays)
            _reg_dates = result.dates
            if _reg_dates is not None and len(_reg_dates) == len(ens_result.turbulence_history):
                _reg_dates_dt = pd.to_datetime(_reg_dates)
                x_r = list(_reg_dates_dt)
            else:
                _reg_dates_dt = None
                x_r = list(range(len(ens_result.turbulence_history)))

            # Turbulence line
            fig_reg.add_trace(
                go.Scatter(
                    x=x_r, y=ens_result.turbulence_history,
                    name="Turbulence", line=dict(color="#2196F3", width=1.5),
                ),
                row=1, col=1,
            )

            # Threshold lines — adaptive or fixed
            is_adaptive = ens_result.regime_mode == "adaptive"
            if is_adaptive and ens_result.threshold_high_history is not None:
                # Adaptive: draw dynamic threshold bands
                fig_reg.add_trace(
                    go.Scatter(
                        x=x_r, y=ens_result.threshold_high_history,
                        name="High threshold (adaptive)",
                        line=dict(color="red", width=1, dash="dash"),
                    ),
                    row=1, col=1,
                )
                fig_reg.add_trace(
                    go.Scatter(
                        x=x_r, y=ens_result.threshold_low_history,
                        name="Low threshold (adaptive)",
                        line=dict(color="orange", width=1, dash="dash"),
                    ),
                    row=1, col=1,
                )
            else:
                # Fixed: static horizontal lines
                fig_reg.add_hline(
                    y=turb_lo, line_dash="dash", line_color="orange",
                    annotation_text=f"Low→Med ({turb_lo:.0f})",
                    row=1, col=1,
                )
                fig_reg.add_hline(
                    y=turb_hi, line_dash="dash", line_color="red",
                    annotation_text=f"Med→High ({turb_hi:.0f})",
                    row=1, col=1,
                )

            # Regime colored bars
            regime_colors = {REGIME_LOW: "#4CAF50", REGIME_MED: "#FF9800", REGIME_HIGH: "#F44336"}
            regime_names_display = {REGIME_LOW: "Low", REGIME_MED: "Medium", REGIME_HIGH: "High"}
            fig_reg.add_trace(
                go.Bar(
                    x=x_r,
                    y=[1] * len(x_r),
                    marker_color=[regime_colors[r] for r in ens_result.regime_history],
                    showlegend=False,
                ),
                row=2, col=1,
            )

            # Regime distribution
            unique, counts = np.unique(ens_result.regime_history, return_counts=True)
            regime_dist = {int(u): int(c) for u, c in zip(unique, counts)}
            total = len(ens_result.regime_history)
            dist_text = " · ".join(
                f"{regime_names_display.get(r, '?')}: {regime_dist.get(r, 0)} ({regime_dist.get(r, 0)/total*100:.0f}%)"
                for r in [REGIME_LOW, REGIME_MED, REGIME_HIGH]
            )
            mode_label = "Adaptive Quantile" if is_adaptive else "Fixed"
            fig_reg.update_layout(
                title=f"Regime Distribution ({mode_label}) — {dist_text}",
                height=450,
                yaxis2_showticklabels=False,
            )

            # Mark each CPCV test segment: green dashed at start, red dashed at end
            if result.segment_date_ranges:
                n_reg = len(_reg_dates) if _reg_dates is not None else (
                    len(ens_result.turbulence_history) if ens_result.turbulence_history is not None else 100)
                seg_starts_r = [0] + (result.segment_boundaries or [])
                seg_ends_r = [(b - 1) for b in (result.segment_boundaries or [])] + [n_reg - 1]
                # Regime arrays are offset by 1 from account_values (no initial entry)
                for si in range(len(result.segment_date_ranges)):
                    s_idx = max(0, min(seg_starts_r[si] - 1 if seg_starts_r[si] > 0 else 0, n_reg - 1))
                    e_idx = max(0, min(seg_ends_r[si] - 1, n_reg - 1))
                    if _reg_dates_dt is not None and len(_reg_dates_dt) > 0:
                        x_s = _reg_dates_dt[min(s_idx, len(_reg_dates_dt) - 1)]
                        x_e = _reg_dates_dt[min(e_idx, len(_reg_dates_dt) - 1)]
                    else:
                        x_s, x_e = s_idx, e_idx
                    for row_i in (1, 2):
                        fig_reg.add_vline(x=x_s, line_dash="dash", line_color="green",
                                          opacity=0.7, line_width=2, row=row_i, col=1)
                        fig_reg.add_vline(x=x_e, line_dash="dash", line_color="red",
                                          opacity=0.7, line_width=2, row=row_i, col=1)
                    if _reg_dates_dt is not None and len(_reg_dates_dt) > 0:
                        x_seg_mid = x_s + (x_e - x_s) / 2
                    else:
                        x_seg_mid = (s_idx + e_idx) / 2
                    fig_reg.add_annotation(
                        x=x_seg_mid, y=0.95, yref="paper",
                        text=f"CPCV Test {si + 1}<br>{result.segment_date_ranges[si][0][:10]} → {result.segment_date_ranges[si][1][:10]}",
                        showarrow=False,
                        font=dict(size=9, color="#1565C0"),
                        bgcolor="rgba(227,242,253,0.85)",
                        bordercolor="#1565C0", borderwidth=1, borderpad=3,
                        xanchor="center", yanchor="top",
                    )

                for gi in range(len(result.segment_date_ranges) - 1):
                    prev_e = max(0, min(seg_ends_r[gi] - 1, n_reg - 1))
                    next_s = max(0, min(seg_starts_r[gi + 1] - 1 if seg_starts_r[gi + 1] > 0 else 0, n_reg - 1))
                    prev_end_dt = pd.Timestamp(result.segment_date_ranges[gi][1])
                    next_start_dt = pd.Timestamp(result.segment_date_ranges[gi + 1][0])
                    gap_days = (next_start_dt - prev_end_dt).days
                    if _reg_dates_dt is not None and len(_reg_dates_dt) > 0:
                        x_prev = _reg_dates_dt[min(prev_e, len(_reg_dates_dt) - 1)]
                        x_next = _reg_dates_dt[min(next_s, len(_reg_dates_dt) - 1)]
                        x_mid = x_prev + (x_next - x_prev) / 2
                    else:
                        x_mid = (prev_e + next_s) / 2
                    if gap_days > 0:
                        fig_reg.add_annotation(
                            x=x_mid, y=0.5, yref="paper",
                            text=f"CPCV gap<br>{gap_days}d",
                            showarrow=False,
                            font=dict(size=9, color="gray"),
                            bgcolor="rgba(255,255,255,0.8)",
                            bordercolor="gray", borderwidth=1,
                            xanchor="center", yanchor="middle",
                        )

            st.plotly_chart(fig_reg, width='stretch')

            # Adaptive threshold stats
            if is_adaptive and ens_result.threshold_high_history is not None:
                tc1, tc2, tc3 = st.columns(3)
                th = ens_result.threshold_high_history
                tl = ens_result.threshold_low_history
                tc1.metric("Avg High Threshold", f"{np.mean(th):.1f}")
                tc2.metric("Avg Low Threshold", f"{np.mean(tl):.1f}")
                tc3.metric("Threshold Switches",
                           f"{np.sum(np.diff(th) != 0)}")
                st.caption(
                    "Adaptive thresholds tighten when rolling turbulence mean > "
                    "in-sample P_high (volatile market) and relax when calm."
                )
        else:
            st.info("No regime data available.")

    # ── 3) Model Comparison ──────────────────────────────────────────────
    with tab_compare:
        if ens_result.per_model_equity:
            # Metrics table
            comp_rows = []
            for i, (eq, lbl) in enumerate(
                zip(ens_result.per_model_equity, ens_result.per_model_labels)
            ):
                m = compute_metrics(eq)
                n_oos_days = len(eq) - 1  # account_values length minus initial
                comp_rows.append({
                    "Model": lbl,
                    "OOS Days": n_oos_days,
                    "Return": f"{m['final_return']:+.2%}",
                    "Ann. Return": f"{m['ann_return']:+.2%}",
                    "Sharpe": f"{m['sharpe']:.3f}",
                    "Max DD": f"{m['max_drawdown']:.2%}",
                    "Win Rate": f"{m['win_rate']:.1%}",
                })
            # Add ensemble row
            comp_rows.append({
                "Model": "**Ensemble**",
                "OOS Days": len(result.account_values) - 1,
                "Return": f"{result.final_return:+.2%}",
                "Ann. Return": f"{result.ann_return:+.2%}",
                "Sharpe": f"{result.sharpe:.3f}",
                "Max DD": f"{result.max_drawdown:.2%}",
                "Win Rate": f"{result.win_rate:.1%}",
            })

            st.markdown("**Model Performance Comparison** *(each model on its own OOS days)*")
            st.dataframe(pd.DataFrame(comp_rows), width='stretch', hide_index=True)

            # Normalized equity overlay (with dates when available)
            fig_norm = go.Figure()
            _has_solo_d = bool(ens_result.per_model_dates)
            _use_d = (result.dates is not None and len(result.dates) > 0)

            norm_ens = result.account_values / result.account_values[0] * 100
            if _use_d:
                _norm_dates_dt = pd.to_datetime(result.dates)
                # Split ensemble trace per segment for visual gap
                _norm_seg_starts = [0] + [b - 1 for b in (result.segment_boundaries or [])]
                _norm_seg_ends = [b - 1 for b in (result.segment_boundaries or [])] + [len(result.dates)]
                for _si in range(len(_norm_seg_starts)):
                    _s, _e = _norm_seg_starts[_si], _norm_seg_ends[_si]
                    fig_norm.add_trace(
                        go.Scatter(x=list(_norm_dates_dt[_s:_e]), y=norm_ens[_s+1:_e+1],
                                   name="Ensemble",
                                   legendgroup="ensemble", showlegend=(_si == 0),
                                   line=dict(color="#2196F3", width=3)),
                    )
            else:
                fig_norm.add_trace(
                    go.Scatter(y=norm_ens, name="Ensemble",
                               line=dict(color="#2196F3", width=3)),
                )

            for i, (eq, lbl) in enumerate(
                zip(ens_result.per_model_equity, ens_result.per_model_labels)
            ):
                norm_eq = eq / eq[0] * 100
                if (_has_solo_d
                        and i < len(ens_result.per_model_dates)
                        and ens_result.per_model_dates[i] is not None):
                    solo_d = ens_result.per_model_dates[i]
                    if len(norm_eq) == len(solo_d) + 1:
                        fig_norm.add_trace(
                            go.Scatter(x=list(pd.to_datetime(solo_d)), y=norm_eq[1:],
                                       name=f"{lbl} (OOS)",
                                       line=dict(color=model_colors[i % len(model_colors)],
                                                 width=1.5, dash="dash")),
                        )
                    else:
                        fig_norm.add_trace(
                            go.Scatter(y=norm_eq, name=lbl,
                                       line=dict(color=model_colors[i % len(model_colors)],
                                                 width=1.5, dash="dash")),
                        )
                else:
                    fig_norm.add_trace(
                        go.Scatter(y=norm_eq, name=lbl,
                                   line=dict(color=model_colors[i % len(model_colors)],
                                             width=1.5, dash="dash")),
                    )

            # Gap markers for normalized performance
            if _use_d and result.segment_date_ranges:
                _n_norm = len(_norm_dates_dt)
                for _si in range(len(result.segment_date_ranges)):
                    _s_idx = _norm_seg_starts[_si]
                    _e_idx = max(0, _norm_seg_ends[_si] - 1)
                    _x_s = _norm_dates_dt[min(_s_idx, _n_norm - 1)]
                    _x_e = _norm_dates_dt[min(_e_idx, _n_norm - 1)]
                    fig_norm.add_vline(x=_x_s, line_dash="dash", line_color="green", opacity=0.7, line_width=2)
                    fig_norm.add_vline(x=_x_e, line_dash="dash", line_color="red", opacity=0.7, line_width=2)
                    _x_mid = _x_s + (_x_e - _x_s) / 2
                    fig_norm.add_annotation(
                        x=_x_mid, y=0.95, yref="paper",
                        text=f"CPCV Test {_si + 1}<br>{result.segment_date_ranges[_si][0][:10]} → {result.segment_date_ranges[_si][1][:10]}",
                        showarrow=False, font=dict(size=9, color="#1565C0"),
                        bgcolor="rgba(227,242,253,0.85)", bordercolor="#1565C0", borderwidth=1, borderpad=3,
                        xanchor="center", yanchor="top",
                    )
                for _gi in range(len(result.segment_date_ranges) - 1):
                    _prev_end_dt = pd.Timestamp(result.segment_date_ranges[_gi][1])
                    _next_start_dt = pd.Timestamp(result.segment_date_ranges[_gi + 1][0])
                    _gap_days = (_next_start_dt - _prev_end_dt).days
                    if _gap_days > 0:
                        _pe = max(0, _norm_seg_ends[_gi] - 1)
                        _ns = _norm_seg_starts[_gi + 1]
                        _x_prev = _norm_dates_dt[min(_pe, _n_norm - 1)]
                        _x_next = _norm_dates_dt[min(_ns, _n_norm - 1)]
                        fig_norm.add_annotation(
                            x=_x_prev + (_x_next - _x_prev) / 2, y=0.5, yref="paper",
                            text=f"CPCV gap<br>{_gap_days}d", showarrow=False,
                            font=dict(size=9, color="gray"), bgcolor="rgba(255,255,255,0.8)",
                            bordercolor="gray", borderwidth=1, xanchor="center", yanchor="middle",
                        )

            fig_norm.update_layout(
                title="Normalized Performance (100 = start)",
                yaxis_title="Index",
                height=400,
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
            )
            st.plotly_chart(fig_norm, width='stretch')

    # ── 4) Returns ───────────────────────────────────────────────────────
    with tab_returns:
        fig = _plot_daily_returns(result)
        st.plotly_chart(fig, width='stretch')

        if len(result.daily_returns) > 21:
            rolling_ret = pd.Series(result.daily_returns)
            rolling_sharpe = (
                rolling_ret.rolling(21).mean() / rolling_ret.rolling(21).std()
            ) * np.sqrt(252)
            fig_rs = go.Figure()
            _rs_use_dates = (result.dates is not None and len(result.dates) >= len(rolling_sharpe))
            if _rs_use_dates:
                _rs_dates_dt = pd.to_datetime(result.dates[:len(rolling_sharpe)])
                _rs_seg_starts = [0] + [b - 1 for b in (result.segment_boundaries or [])]
                _rs_seg_ends = [b - 1 for b in (result.segment_boundaries or [])] + [len(rolling_sharpe)]
                for _si in range(len(_rs_seg_starts)):
                    _s, _e = _rs_seg_starts[_si], _rs_seg_ends[_si]
                    fig_rs.add_trace(go.Scatter(
                        x=list(_rs_dates_dt[_s:_e]),
                        y=rolling_sharpe.values[_s:_e], mode="lines",
                        name="21-day Rolling Sharpe",
                        legendgroup="rs", showlegend=(_si == 0),
                        line=dict(color="#FF9800"),
                    ))
            else:
                fig_rs.add_trace(go.Scatter(
                    y=rolling_sharpe.values, mode="lines",
                    name="21-day Rolling Sharpe",
                    line=dict(color="#FF9800"),
                ))
            if result.segment_date_ranges and _rs_use_dates:
                for _si in range(len(result.segment_date_ranges)):
                    _s_idx = _rs_seg_starts[_si]
                    _e_idx = max(0, _rs_seg_ends[_si] - 1)
                    _x_s = _rs_dates_dt[min(_s_idx, len(_rs_dates_dt) - 1)]
                    _x_e = _rs_dates_dt[min(_e_idx, len(_rs_dates_dt) - 1)]
                    fig_rs.add_vline(x=_x_s, line_dash="dash", line_color="green", opacity=0.7, line_width=2)
                    fig_rs.add_vline(x=_x_e, line_dash="dash", line_color="red", opacity=0.7, line_width=2)
            fig_rs.update_layout(title="Rolling Sharpe (21-day)", height=300)
            st.plotly_chart(fig_rs, width='stretch')

    # ── 5) Weight Analysis ───────────────────────────────────────────────
    with tab_weights:
        if ens_result.weights_used is not None:
            _w_dates = result.dates
            _w_use_dates = (_w_dates is not None and len(_w_dates) == len(ens_result.weights_used))
            if _w_use_dates:
                _w_dates_dt = pd.to_datetime(_w_dates)
                _w_x = list(_w_dates_dt)
                # Segment ranges in dates space for gap splitting
                _w_seg_starts = [0] + [b - 1 for b in (result.segment_boundaries or [])]
                _w_seg_ends = [b - 1 for b in (result.segment_boundaries or [])] + [len(_w_dates)]
            else:
                _w_x = list(range(len(ens_result.weights_used)))

            # Active models per day (OOS mask effect)
            n_active_per_day = (ens_result.weights_used > 0).sum(axis=1)
            fig_active = go.Figure()
            if _w_use_dates and result.segment_boundaries:
                for _si in range(len(_w_seg_starts)):
                    _s, _e = _w_seg_starts[_si], _w_seg_ends[_si]
                    fig_active.add_trace(go.Bar(
                        x=list(_w_dates_dt[_s:_e]),
                        y=n_active_per_day[_s:_e],
                        marker_color=[
                            "#4CAF50" if n == 1 else "#FF9800" if n == 2 else "#2196F3"
                            for n in n_active_per_day[_s:_e]
                        ],
                        name="Active Models",
                        legendgroup="active", showlegend=(_si == 0),
                    ))
            else:
                fig_active.add_trace(go.Bar(
                    x=_w_x,
                    y=n_active_per_day,
                    marker_color=[
                        "#4CAF50" if n == 1 else "#FF9800" if n == 2 else "#2196F3"
                        for n in n_active_per_day
                    ],
                    name="Active Models",
                ))
            # Distribution annotation
            from collections import Counter
            _act_counts = Counter(int(x) for x in n_active_per_day)
            _act_text = " · ".join(
                f"{k}-model: {v}d ({v/len(n_active_per_day)*100:.0f}%)"
                for k, v in sorted(_act_counts.items())
            )
            fig_active.update_layout(
                title=f"Active (OOS) Models Per Day — {_act_text}",
                yaxis_title="# Models Active",
                yaxis=dict(dtick=1),
                height=250,
            )
            # Gap markers for active models
            if _w_use_dates and result.segment_date_ranges:
                for _si in range(len(result.segment_date_ranges)):
                    _s_idx = _w_seg_starts[_si]
                    _e_idx = max(0, _w_seg_ends[_si] - 1)
                    fig_active.add_vline(x=_w_dates_dt[min(_s_idx, len(_w_dates_dt) - 1)],
                                         line_dash="dash", line_color="green", opacity=0.7, line_width=2)
                    fig_active.add_vline(x=_w_dates_dt[min(_e_idx, len(_w_dates_dt) - 1)],
                                         line_dash="dash", line_color="red", opacity=0.7, line_width=2)
            st.plotly_chart(fig_active, width='stretch')

            # Effective weights over time (stacked area, split per segment)
            fig_w = go.Figure()
            if _w_use_dates and result.segment_boundaries:
                for _si in range(len(_w_seg_starts)):
                    _s, _e = _w_seg_starts[_si], _w_seg_ends[_si]
                    _grp = f"seg{_si}"
                    _show = (_si == 0)
                    for i, lbl in enumerate(ens_result.per_model_labels):
                        fig_w.add_trace(
                            go.Scatter(
                                x=list(_w_dates_dt[_s:_e]),
                                y=ens_result.weights_used[_s:_e, i],
                                name=lbl, stackgroup=_grp,
                                legendgroup=f"w_{i}", showlegend=_show,
                                line=dict(width=0.5),
                            )
                        )
            else:
                for i, lbl in enumerate(ens_result.per_model_labels):
                    fig_w.add_trace(
                        go.Scatter(
                            x=_w_x,
                            y=ens_result.weights_used[:, i],
                            name=lbl, stackgroup="one",
                            line=dict(width=0.5),
                        )
                    )
            fig_w.update_layout(
                title="Effective Model Weights Over Time (stacked, after OOS masking)",
                yaxis_title="Weight", yaxis_range=[0, 1],
                height=350,
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
            )
            # Gap markers for weights
            if _w_use_dates and result.segment_date_ranges:
                for _si in range(len(result.segment_date_ranges)):
                    _s_idx = _w_seg_starts[_si]
                    _e_idx = max(0, _w_seg_ends[_si] - 1)
                    _x_s = _w_dates_dt[min(_s_idx, len(_w_dates_dt) - 1)]
                    _x_e = _w_dates_dt[min(_e_idx, len(_w_dates_dt) - 1)]
                    fig_w.add_vline(x=_x_s, line_dash="dash", line_color="green", opacity=0.7, line_width=2)
                    fig_w.add_vline(x=_x_e, line_dash="dash", line_color="red", opacity=0.7, line_width=2)
                    _x_mid = _x_s + (_x_e - _x_s) / 2
                    fig_w.add_annotation(
                        x=_x_mid, y=0.95, yref="paper",
                        text=f"CPCV Test {_si + 1}<br>{result.segment_date_ranges[_si][0][:10]} → {result.segment_date_ranges[_si][1][:10]}",
                        showarrow=False, font=dict(size=8, color="#1565C0"),
                        bgcolor="rgba(227,242,253,0.85)", bordercolor="#1565C0", borderwidth=1, borderpad=3,
                        xanchor="center", yanchor="top",
                    )
            st.plotly_chart(fig_w, width='stretch')

            # Configured weight table
            st.markdown("**Configured Weight Table** *(before OOS masking)*")
            wt_rows = []
            for rid, rlabel in [(REGIME_LOW, "🟢 Low"), (REGIME_MED, "🟡 Medium"), (REGIME_HIGH, "🔴 High")]:
                row = {"Regime": rlabel}
                for i, lbl in enumerate(ens_result.per_model_labels):
                    row[lbl] = f"{regime_weights.get(rid, [0]*n_models)[i]:.0%}"
                wt_rows.append(row)
            st.dataframe(pd.DataFrame(wt_rows), width='stretch', hide_index=True)

            # Effective average weights summary
            avg_w = ens_result.weights_used.mean(axis=0)
            st.markdown("**Average Effective Weights** *(after OOS masking & renormalization)*")
            ew_cols = st.columns(len(ens_result.per_model_labels))
            for i, lbl in enumerate(ens_result.per_model_labels):
                active_days = int((ens_result.weights_used[:, i] > 0).sum())
                total_days = len(ens_result.weights_used)
                ew_cols[i].metric(
                    lbl,
                    f"{avg_w[i]:.1%}",
                    delta=f"active {active_days}/{total_days}d",
                )
        else:
            st.info("No weight data available.")

    # ── 6) Raw Data ──────────────────────────────────────────────────────
    with tab_data:
        st.subheader("Account Values")
        av_df = pd.DataFrame({"account_value": result.account_values})
        if result.dates is not None and len(result.dates) >= len(result.account_values) - 1:
            av_df["date"] = ["start"] + list(result.dates)
        st.dataframe(av_df, width='stretch', hide_index=True)

        csv = av_df.to_csv(index=False)
        st.download_button(
            "📥 Download CSV",
            csv,
            file_name="backtest_ensemble.csv",
            mime="text/csv",
        )


# ═══════════════════════════════════════════════════════════════════════════
# FinRL backtest
# ═══════════════════════════════════════════════════════════════════════════

def _render_finrl_backtest():
    """FinRL DOW-29 intraday backtest flow."""
    dsmgr = get_dataset_manager()
    cfg = dsmgr.get_config("finrl")

    # ── OOS download ────────────────────────────────────────────────────
    with st.expander("⬇️ Download FinRL OOS Dataset", expanded=False):
        st.caption(
            "Download 1-min intraday Alpaca data for 29 DOW stocks. "
            "Uses the same feature pipeline as FinRL training."
        )
        dl_c1, dl_c2 = st.columns(2)
        oos_start = dl_c1.date_input(
            "OOS Start", value=pd.Timestamp("2025-12-01"),
            key="finrl_oos_dl_start",
        )
        oos_end = dl_c2.date_input(
            "OOS End", value=pd.Timestamp("2025-12-31"),
            key="finrl_oos_dl_end",
        )

        env_key = os.environ.get("ALPACA_API_KEY", os.environ.get("ALPACA_API_KEY_FINRL", ""))
        env_secret = os.environ.get("ALPACA_API_SECRET", os.environ.get("ALPACA_API_SECRET_FINRL", ""))
        api_key = st.text_input("Alpaca API Key", value=env_key, type="password", key="finrl_oos_api_key")
        api_secret = st.text_input("Alpaca API Secret", value=env_secret, type="password", key="finrl_oos_api_secret")

        target_name = f"oos_{oos_start}_{oos_end}.npz"
        target_path = cfg.oos_dir / target_name
        if target_path.exists():
            st.success(f"✅ Already downloaded: {target_name}")

        if st.button("📥 Download & Build NPZ", key="finrl_oos_dl_btn"):
            if not api_key or not api_secret:
                st.error("Alpaca API credentials required")
            elif oos_start >= oos_end:
                st.error("Start must be before end")
            else:
                status = st.empty()
                with st.spinner("Downloading from Alpaca SIP (1-min)..."):
                    try:
                        result_path = dsmgr.download_oos(
                            "finrl", str(oos_start), str(oos_end),
                            api_key, api_secret,
                            progress_callback=lambda msg: status.caption(msg),
                        )
                        st.success(f"✅ Saved: {result_path.name}")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Download failed: {e}")

        existing = dsmgr.list_oos_datasets("finrl")
        if existing:
            st.markdown(f"**Available FinRL OOS datasets** ({len(existing)})")
            for name, path in existing.items():
                sz = path.stat().st_size / 1024
                st.caption(f"📄 {name}.npz ({sz:.0f} KB)")

    # ── Dataset selection ───────────────────────────────────────────────
    oos_datasets = dsmgr.list_oos_datasets("finrl")
    if not oos_datasets:
        st.info(
            "No FinRL OOS datasets found. Download one above to get started. "
            "FinRL data is 1-min intraday and must be downloaded from Alpaca."
        )
        return

    npz_options: dict[str, Path] = {}
    for name, path in oos_datasets.items():
        label = name.replace("oos_", "OOS ").replace("_", " → ", 1)
        npz_options[label] = path

    npz_label = st.selectbox("Dataset", list(npz_options.keys()), key="finrl_npz_select")
    npz_path = npz_options[npz_label]

    if not npz_path.exists():
        st.error(f"Dataset not found: {npz_path}")
        return

    price, tech, turb, dates, tickers = load_finrl_npz(str(npz_path))
    n_steps, n_stocks = price.shape

    # ── Sidebar controls ────────────────────────────────────────────────
    st.sidebar.header("FinRL Backtest Settings")
    st.sidebar.caption(f"Dataset: {n_steps:,} periods × {n_stocks} stocks")
    if dates is not None and len(dates) > 0:
        st.sidebar.caption(f"Range: {dates[0]} → {dates[-1]}")

    # Checkpoint
    ckpt_dir = FINRL_DIR / "papertrading_erl_v2_deploy"
    ckpt_path = ckpt_dir / "actor.pth"
    if not ckpt_path.exists():
        st.error(f"FinRL checkpoint not found: {ckpt_path}")
        return
    st.sidebar.markdown(f"**Checkpoint**: `{ckpt_path.name}`")

    initial_capital = st.sidebar.number_input(
        "Initial Capital ($)", 1000, 10_000_000, 100_000, step=10_000,
        key="finrl_initial_capital",
    )
    max_stock = st.sidebar.number_input(
        "Max Stock (action scale)", 1, 1000, 100,
        key="finrl_max_stock",
    )
    cost_pct = st.sidebar.number_input(
        "Transaction Cost %", 0.0, 1.0, 0.1, step=0.01,
        key="finrl_cost_pct",
    ) / 100

    run_btn = st.sidebar.button("🚀 Run FinRL Backtest", type="primary", use_container_width=True)

    if run_btn:
        bt = FinRLBacktester(
            initial_capital=initial_capital,
            max_stock=max_stock,
            buy_cost_pct=cost_pct,
            sell_cost_pct=cost_pct,
            state_dim=cfg.state_dim or 322,
            action_dim=cfg.action_dim or 29,
            device="cpu",
        )
        with st.spinner("Running FinRL backtest..."):
            result = bt.run(
                checkpoint_path=str(ckpt_path),
                price_array=price,
                tech_array=tech,
                turbulence_array=turb,
                dates=dates,
            )
        st.session_state["finrl_bt_result"] = result

        # ── Equal-weight buy-and-hold baseline (same stocks) ───────
        finrl_indices = np.arange(price.shape[0])
        ew_values, ew_return = compute_equal_weight_baseline(
            price, finrl_indices, initial_capital,
        )
        ew_bl = compare_to_baseline(
            result.account_values, ew_values, ew_return,
            result.final_return * 100,
        )
        result.alpha = ew_bl["alpha"]
        result.baseline_values = ew_values
        result.baseline_return = ew_bl["baseline_return"]

        # Also write to shared analytics keys so analytics page works
        st.session_state["bt_result"] = result
        st.session_state["bt_tickers"] = tickers
        st.session_state["bt_close_ary"] = price
        st.session_state["bt_test_indices"] = np.arange(price.shape[0])
        st.session_state["bt_ckpt_name"] = ckpt_path.name

        # Persist to disk
        _save_bt(
            result=result, tickers=tickers,
            close_ary=price, test_indices=np.arange(price.shape[0]),
            model_type="finrl", label="FinRL DOW-29",
            account_key="finrl_dow29",
        )
        st.session_state["bt_cache_label"] = "FinRL DOW-29"

    # ── Display results ─────────────────────────────────────────────────
    if "finrl_bt_result" not in st.session_state:
        st.info("Configure settings in the sidebar and click **Run FinRL Backtest**.")
        return

    result: FinRLBacktestResult = st.session_state["finrl_bt_result"]

    st.subheader("Results — FinRL DOW-29")

    cols = st.columns(7)
    metric_card(cols[0], "Final Return", result.final_return, fmt="{:+.2%}")
    metric_card(cols[1], "Ann. Return", result.ann_return, fmt="{:+.2%}")
    metric_card(cols[2], "Sharpe", result.sharpe, fmt="{:.3f}")
    metric_card(cols[3], "Sortino", result.sortino, fmt="{:.3f}")
    metric_card(cols[4], "Calmar", result.calmar, fmt="{:.3f}")
    metric_card(cols[5], "Max DD", result.max_drawdown, fmt="{:.2%}")
    metric_card(cols[6], "Win Rate", result.win_rate, fmt="{:.1%}")

    # EW buy-hold baseline row
    if result.alpha is not None:
        st.markdown("**vs EW Buy-Hold (same stocks)**")
        bcols = st.columns(3)
        metric_card(bcols[0], "EW Return",
                    result.baseline_return / 100, fmt="{:+.2%}")
        metric_card(bcols[1], "Alpha",
                    result.alpha / 100, fmt="{:+.2%}")
        metric_card(bcols[2], "Excess Return",
                    (result.final_return - result.baseline_return / 100),
                    fmt="{:+.2%}")

    st.divider()

    tab_equity, tab_returns, tab_actions, tab_data = st.tabs(
        ["Equity Curve", "Returns", "Actions", "Raw Data"]
    )

    with tab_equity:
        fig = make_subplots(
            rows=2, cols=1, shared_xaxes=True,
            row_heights=[0.7, 0.3], vertical_spacing=0.05,
        )
        x = list(range(len(result.account_values)))
        fig.add_trace(
            go.Scatter(x=x, y=result.account_values, name="Portfolio Value",
                       line=dict(color="#2196F3", width=2)),
            row=1, col=1,
        )
        # DJIA baseline
        if result.baseline_values is not None:
            bl = result.baseline_values
            if len(bl) < len(x):
                bl = np.append(bl, [bl[-1]] * (len(x) - len(bl)))
            elif len(bl) > len(x):
                bl = bl[:len(x)]
            fig.add_trace(
                go.Scatter(x=x, y=bl, name="EW Buy-Hold",
                           line=dict(color="#FF9800", width=2, dash="dash")),
                row=1, col=1,
            )
        # Drawdown
        running_max = np.maximum.accumulate(result.account_values)
        dd = (result.account_values - running_max) / running_max * 100
        fig.add_trace(
            go.Scatter(x=x, y=dd, name="Drawdown %",
                       fill="tozeroy", line=dict(color="#F44336")),
            row=2, col=1,
        )
        fig.update_layout(
            title="FinRL DOW-29 Equity Curve",
            height=500,
            yaxis_title="Portfolio Value ($)",
            yaxis2_title="Drawdown %",
        )
        st.plotly_chart(fig, width='stretch')

    with tab_returns:
        if len(result.daily_returns) > 0:
            fig = go.Figure()
            colors = ["green" if r >= 0 else "red" for r in result.daily_returns]
            fig.add_trace(go.Bar(y=result.daily_returns * 100, marker_color=colors, name="Return %"))
            fig.update_layout(title="Period Returns (%)", height=350, yaxis_title="Return %")
            st.plotly_chart(fig, width='stretch')

    with tab_actions:
        if result.action_history is not None and result.action_history.shape[0] > 0:
            acts = result.action_history
            stock_names = tickers if tickers and len(tickers) == acts.shape[1] else [f"Stock {i}" for i in range(acts.shape[1])]
            act_df = pd.DataFrame({
                "Stock": stock_names,
                "Mean Action": acts.mean(axis=0),
                "Std Action": acts.std(axis=0),
                "Buy Steps": (acts > 0).sum(axis=0),
                "Sell Steps": (acts < 0).sum(axis=0),
                "Hold Steps": (acts == 0).sum(axis=0),
            })
            st.dataframe(act_df, width='stretch', hide_index=True)

            # Action heatmap
            fig = go.Figure(data=go.Heatmap(
                z=acts.T, x=list(range(acts.shape[0])), y=stock_names,
                colorscale="RdYlGn", zmid=0,
            ))
            fig.update_layout(title="Action Heatmap", height=500)
            st.plotly_chart(fig, width='stretch')

    with tab_data:
        st.subheader("Account Values")
        av_df = pd.DataFrame({"account_value": result.account_values})
        if result.dates is not None and len(result.dates) >= len(result.account_values) - 1:
            av_df["date"] = ["start"] + list(result.dates[:len(result.account_values) - 1])
        st.dataframe(av_df, width='stretch', hide_index=True)

        csv = av_df.to_csv(index=False)
        st.download_button(
            "📥 Download CSV",
            csv,
            file_name="backtest_finrl.csv",
            mime="text/csv",
        )
