"""Analytics page — trade journal, P&L attribution, slippage,
signal analytics, correlation, Monte Carlo, alerts."""
from __future__ import annotations

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from rl_web_frontend.app_utils import get_account_manager, metric_card, load_cached_backtest, restore_from_disk_if_needed, backtest_selector_sidebar


# ─── helpers ────────────────────────────────────────────────────────────────

def _goto_backtest(key: str):
    """Show 'run a backtest first' message with nav button."""
    st.info("Run a backtest first, then return here.")
    if st.button("📊 Go to Backtest Page", key=key):
        st.query_params["nav"] = "backtest"
        st.rerun()

def _bt_result():
    return st.session_state.get("bt_result")


def _is_finrl(result) -> bool:
    """True if the stored result is a FinRL result (no shares_history)."""
    return not hasattr(result, "shares_history") or result.shares_history is None


def _get_actions(result):
    """Return the actions array from either ElegantRL or FinRL result."""
    if hasattr(result, "action_int_history") and result.action_int_history is not None:
        return result.action_int_history
    if hasattr(result, "action_history") and result.action_history is not None:
        return result.action_history
    return None


def _bt_extras():
    """Return (tickers, close_ary, test_indices) from session."""
    tickers = st.session_state.get("bt_tickers")
    close_ary = st.session_state.get("bt_close_ary")
    test_idx = st.session_state.get("bt_test_indices")
    return tickers, close_ary, test_idx


def _add_gap_markers(fig, seg_bounds, seg_ranges, x_axis,
                     dates=None, font_size=10):
    """Mark each CPCV test segment with green/red dashed boundary lines.

      • green dashed vline at start of each test segment
      • red dashed vline at end of each test segment
      • centered "CPCV gap  Nd" annotation between adjacent segments
    """
    if not seg_ranges:
        return
    n = len(x_axis)
    # seg_bounds are in account_values space (1 longer than dates/x_axis).
    # Shift: seg_starts use [b-1], seg_ends use [b-2] to stay in dates space.
    seg_starts = [0] + [b - 1 for b in (seg_bounds or [])]
    seg_ends = [b - 2 for b in (seg_bounds or [])] + [n - 1]

    for si in range(len(seg_ranges)):
        s_idx = max(0, min(seg_starts[si], n - 1))
        e_idx = max(0, min(seg_ends[si], n - 1))
        x_s = x_axis[s_idx] if dates is not None else s_idx
        x_e = x_axis[e_idx] if dates is not None else e_idx

        fig.add_vline(x=x_s, line_dash="dash", line_color="green",
                      opacity=0.7, line_width=2)
        fig.add_vline(x=x_e, line_dash="dash", line_color="red",
                      opacity=0.7, line_width=2)

        # Segment label at top
        if dates is not None:
            x_seg_mid = x_s + (x_e - x_s) / 2
        else:
            x_seg_mid = (s_idx + e_idx) / 2
        fig.add_annotation(
            x=x_seg_mid, y=0.95, yref="paper",
            text=f"CPCV Test {si + 1}<br>{seg_ranges[si][0][:10]} → {seg_ranges[si][1][:10]}",
            showarrow=False,
            font=dict(size=font_size - 1, color="#1565C0"),
            bgcolor="rgba(227,242,253,0.85)",
            bordercolor="#1565C0", borderwidth=1, borderpad=3,
            xanchor="center", yanchor="top",
        )

    # Gap annotations between consecutive segments
    for gi in range(len(seg_ranges) - 1):
        prev_e = max(0, min(seg_ends[gi], n - 1))
        next_s = max(0, min(seg_starts[gi + 1], n - 1))
        prev_end_dt = pd.Timestamp(seg_ranges[gi][1])
        next_start_dt = pd.Timestamp(seg_ranges[gi + 1][0])
        gap_days = (next_start_dt - prev_end_dt).days

        if dates is not None:
            x_mid = x_axis[prev_e] + (x_axis[next_s] - x_axis[prev_e]) / 2
        else:
            x_mid = (prev_e + next_s) / 2
        fig.add_annotation(
            x=x_mid, y=0.5, yref="paper",
            text=f"CPCV gap<br>{gap_days}d",
            showarrow=False,
            font=dict(size=font_size, color="gray"),
            bgcolor="rgba(255,255,255,0.8)",
            bordercolor="gray", borderwidth=1,
            xanchor="center", yanchor="middle",
        )


def _split_contiguous(indices):
    """Split an index array into contiguous segments."""
    if len(indices) == 0:
        return []
    segs, cur = [], [indices[0]]
    for i in range(1, len(indices)):
        if indices[i] == indices[i - 1] + 1:
            cur.append(indices[i])
        else:
            segs.append(np.array(cur))
            cur = [indices[i]]
    segs.append(np.array(cur))
    return segs


def _aligned_closes(close_ary, test_indices):
    """Align close prices to test trading days (skip day-0 per segment)."""
    segs = _split_contiguous(test_indices)
    parts = [close_ary[s][1:] for s in segs]
    return np.concatenate(parts, axis=0)


# ═══════════════════════════════════════════════════════════════════════════
# TAB 1 — Trade Journal
# ═══════════════════════════════════════════════════════════════════════════

def _render_trade_journal(broker):
    from rl_web_frontend.trade_journal import (
        load_all_entries, update_fills,
    )

    st.subheader("Trade Journal")

    # ── Data source toggle ──────────────────────────────────────────────
    source = st.radio(
        "View",
        ["Broker Orders", "RL Signal Journal", "Both"],
        horizontal=True, key="tj_source",
    )

    col_refresh, col_sync = st.columns(2)
    with col_refresh:
        if st.button("🔄 Refresh", key="tj_refresh"):
            st.rerun()
    with col_sync:
        if source in ("RL Signal Journal", "Both"):
            if st.button(
                "📥 Sync Fills", key="tj_sync"
            ):
                if broker:
                    n = update_fills(broker)
                    st.success(f"Updated {n} fill(s).")
                else:
                    st.warning("No broker connected.")

    # ── Build combined dataframe ────────────────────────────────────────
    frames = []

    # Broker orders (Alpaca history)
    if source in ("Broker Orders", "Both") and broker:
        try:
            orders = broker.get_orders(
                status="all", limit=500)
            if orders:
                broker_rows = []
                for o in orders:
                    broker_rows.append({
                        "timestamp": (
                            o.submitted_at.isoformat()
                            if o.submitted_at else ""
                        ),
                        "ticker": o.symbol,
                        "side": o.side.value.upper(),
                        "shares": o.qty,
                        "order_type": o.order_type.value,
                        "status": o.status.value.upper(),
                        "fill_price": (
                            float(o.avg_fill_price)
                            if o.avg_fill_price else None
                        ),
                        "fill_qty": o.filled_qty,
                        "filled_at": (
                            o.filled_at.isoformat()
                            if o.filled_at else None
                        ),
                        "limit_price": o.limit_price,
                        "order_id": o.order_id,
                        "source": "broker",
                    })
                frames.append(pd.DataFrame(broker_rows))
        except Exception as exc:
            st.warning(f"Could not fetch orders: {exc}")

    # RL signal journal entries
    if source in ("RL Signal Journal", "Both"):
        entries = load_all_entries()
        if entries:
            df_j = pd.DataFrame(entries)
            df_j["source"] = "rl_journal"
            frames.append(df_j)

    if not frames:
        if not broker:
            st.warning(
                "No broker connected — select an "
                "account in the sidebar."
            )
        else:
            st.info("No orders or journal entries found.")
        return

    df = pd.concat(frames, ignore_index=True)

    # ── Column selection based on source ────────────────────────────────
    if source == "Broker Orders":
        show_cols = [
            "timestamp", "ticker", "side", "shares",
            "order_type", "status", "fill_price",
            "fill_qty", "filled_at", "limit_price",
        ]
    elif source == "RL Signal Journal":
        show_cols = [
            "timestamp", "ticker", "side", "shares",
            "signal_price", "confidence", "raw_action",
            "model_shares", "fill_price", "fill_qty",
            "slippage_bps", "turbulence", "account",
        ]
    else:
        show_cols = [
            "timestamp", "ticker", "side", "shares",
            "source", "status", "signal_price",
            "confidence", "fill_price", "fill_qty",
            "slippage_bps", "turbulence",
        ]
    show_cols = [c for c in show_cols if c in df.columns]
    df_show = df[show_cols].copy()

    # ── Filters ─────────────────────────────────────────────────────────
    fc1, fc2, fc3 = st.columns(3)
    tickers = sorted(df_show["ticker"].dropna().unique())
    sel_tickers = fc1.multiselect(
        "Ticker", tickers, default=[], key="tj_ticker"
    )
    sides = ["BUY", "SELL"]
    sel_sides = fc2.multiselect(
        "Side", sides, default=[], key="tj_side",
    )
    if "status" in df_show.columns:
        statuses = sorted(
            df_show["status"].dropna().unique())
        sel_status = fc3.multiselect(
            "Status", statuses, default=[],
            key="tj_status",
        )
    else:
        sel_status = []

    mask = pd.Series(True, index=df_show.index)
    if sel_tickers:
        mask &= df_show["ticker"].isin(sel_tickers)
    if sel_sides:
        mask &= df_show["side"].isin(sel_sides)
    if sel_status and "status" in df_show.columns:
        mask &= df_show["status"].isin(sel_status)
    df_show = df_show[mask]

    # ── Summary metrics ─────────────────────────────────────────────────
    mc = st.columns(5)
    metric_card(mc[0], "Total Trades",
                len(df_show), fmt="{}")
    buys = df_show[df_show["side"] == "BUY"]
    sells = df_show[df_show["side"] == "SELL"]
    metric_card(mc[1], "Buys", len(buys), fmt="{}")
    metric_card(mc[2], "Sells", len(sells), fmt="{}")

    if "fill_price" in df_show.columns:
        fills = df_show["fill_price"].dropna()
        metric_card(
            mc[3], "Filled",
            int(fills.count()), fmt="{}",
        )
    if "slippage_bps" in df_show.columns:
        avg_slip = df_show["slippage_bps"].dropna().mean()
        metric_card(
            mc[4], "Avg Slippage",
            avg_slip if pd.notna(avg_slip) else None,
            fmt="{:.1f} bps",
        )
    elif "confidence" in df_show.columns:
        avg_conf = df_show["confidence"].dropna().mean()
        metric_card(
            mc[4], "Avg Confidence",
            avg_conf if pd.notna(avg_conf) else None,
            fmt="{:.4f}",
        )

    # ── Table ───────────────────────────────────────────────────────────
    col_cfg = {}
    for c in ("signal_price", "fill_price", "limit_price"):
        if c in df_show.columns:
            col_cfg[c] = st.column_config.NumberColumn(
                format="$%.2f")

    st.dataframe(
        df_show.sort_values("timestamp", ascending=False),
        width="stretch",
        hide_index=True,
        column_config=col_cfg,
    )

    # Export
    csv = df_show.to_csv(index=False)
    st.download_button(
        "⬇️ Export CSV", csv,
        "trade_journal.csv", "text/csv",
        key="tj_export",
    )


# ═══════════════════════════════════════════════════════════════════════════
# TAB 2 — Trade Charts (per-ticker price + buy/sell markers)
# ═══════════════════════════════════════════════════════════════════════════

def _render_trade_charts():
    st.subheader("Trade Charts — Backtest")

    result = _bt_result()
    tickers, close_ary, test_idx = _bt_extras()
    if result is None or close_ary is None:
        _goto_backtest("tc_goto_bt")
        return

    actions_raw = _get_actions(result)
    if actions_raw is None:
        st.warning("No action history available for this backtest.")
        return

    n_stocks = close_ary.shape[1]
    stock_names = (
        tickers if tickers and len(tickers) == n_stocks
        else [f"Stock {i}" for i in range(n_stocks)]
    )
    closes = _aligned_closes(close_ary, test_idx)
    n_days = min(len(actions_raw), len(closes))
    actions = actions_raw[:n_days]
    closes = closes[:n_days]

    dates = None
    if result.dates is not None and len(result.dates) >= n_days:
        dates = pd.to_datetime(result.dates[:n_days])

    # Segment boundary info for gap markers
    seg_bounds = getattr(result, "segment_boundaries", [])
    seg_ranges = getattr(result, "segment_date_ranges", [])

    # Unique key suffix so widgets reset when backtest changes
    _bt_key = st.session_state.get("bt_cache_label", "default")

    # Let user pick tickers to chart
    sel = st.multiselect(
        "Select tickers to chart",
        stock_names,
        default=stock_names[:3],
        key=f"tc_tickers_{_bt_key}",
    )
    cols_per_row = st.radio(
        "Columns", [1, 2, 3], index=1,
        horizontal=True, key=f"tc_cols_{_bt_key}",
    )

    if not sel:
        return

    # Build charts
    for chunk_start in range(0, len(sel), cols_per_row):
        chunk = sel[chunk_start:chunk_start + cols_per_row]
        cols = st.columns(len(chunk))
        for col, tkr in zip(cols, chunk):
            idx = stock_names.index(tkr)
            with col:
                _single_trade_chart(
                    tkr, closes[:, idx],
                    actions[:, idx], dates,
                    seg_bounds, seg_ranges,
                )


def _single_trade_chart(ticker, prices, actions, dates,
                        seg_bounds=None, seg_ranges=None):
    """Price chart with buy/sell markers and segment gap lines."""
    x = dates if dates is not None else np.arange(len(prices))

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=prices, mode="lines",
        name="Price", line=dict(color="#636EFA"),
    ))

    # Buy markers (action > 0)
    buy_mask = actions > 0
    if buy_mask.any():
        fig.add_trace(go.Scatter(
            x=x[buy_mask] if dates is not None
            else np.where(buy_mask)[0],
            y=prices[buy_mask],
            mode="markers",
            name="BUY",
            marker=dict(
                symbol="triangle-up", size=9,
                color="lime", line=dict(
                    width=1, color="darkgreen")),
        ))

    # Sell markers (action < 0)
    sell_mask = actions < 0
    if sell_mask.any():
        fig.add_trace(go.Scatter(
            x=x[sell_mask] if dates is not None
            else np.where(sell_mask)[0],
            y=prices[sell_mask],
            mode="markers",
            name="SELL",
            marker=dict(
                symbol="triangle-down", size=9,
                color="red", line=dict(
                    width=1, color="darkred")),
        ))

    # Segment boundary gap markers
    if seg_bounds:
        _add_gap_markers(fig, seg_bounds, seg_ranges, x,
                         dates=dates, font_size=8)

    fig.update_layout(
        title=ticker,
        height=320,
        margin=dict(l=40, r=20, t=40, b=30),
        showlegend=True,
        legend=dict(
            orientation="h", yanchor="bottom",
            y=1.02, xanchor="right", x=1),
        xaxis_title=None,
        yaxis_title="Price",
    )
    st.plotly_chart(fig, width="stretch")


# ═══════════════════════════════════════════════════════════════════════════
# TAB 3 — P&L Attribution
# ═══════════════════════════════════════════════════════════════════════════

def _render_pnl_attribution():
    st.subheader("P&L Attribution — Per-Ticker")

    result = _bt_result()
    tickers, close_ary, test_idx = _bt_extras()
    if result is None or close_ary is None:
        _goto_backtest("pnl_goto_bt")
        return

    if _is_finrl(result):
        st.info("P&L Attribution requires per-share position tracking "
                "(ElegantRL backtests only).")
        _goto_backtest("pnl_finrl_bt")
        return

    n_stocks = result.shares_history.shape[1]
    stock_names = (
        tickers if tickers and len(tickers) == n_stocks
        else [f"Stock {i}" for i in range(n_stocks)]
    )
    closes = _aligned_closes(close_ary, test_idx)
    n_days = min(len(result.shares_history), len(closes))
    shares = result.shares_history[:n_days]
    closes = closes[:n_days]

    dates = None
    if result.dates is not None and len(result.dates) >= n_days:
        dates = pd.to_datetime(result.dates[:n_days])

    # Segment boundary info
    seg_bounds = getattr(result, "segment_boundaries", [])
    seg_ranges = getattr(result, "segment_date_ranges", [])

    # Per-ticker daily P&L = shares[t] * (close[t] - close[t-1])
    price_diff = np.diff(closes, axis=0)  # (n_days-1, n_stocks)

    # Zero out price_diff at segment boundaries — the gap between the
    # last price of one segment and the first of the next is NOT a real
    # return.  Boundary index b means row b-1 in price_diff.
    for b in seg_bounds:
        if 0 < b < len(price_diff) + 1:
            price_diff[b - 1] = 0.0

    held_shares = shares[1:]              # shift to match diff
    if len(held_shares) > len(price_diff):
        held_shares = held_shares[:len(price_diff)]
    daily_pnl = held_shares * price_diff  # (n_days-1, n_stocks)

    total_pnl = daily_pnl.sum(axis=0)    # per-stock total
    cumulative = np.cumsum(daily_pnl, axis=0)

    # Sort by total P&L
    order = np.argsort(total_pnl)[::-1]

    # ── Summary bar chart ───────────────────────────────────────────────
    names_sorted = [stock_names[i] for i in order]
    pnl_sorted = total_pnl[order]
    colors = [
        "green" if v >= 0 else "red" for v in pnl_sorted
    ]

    fig_bar = go.Figure(go.Bar(
        x=names_sorted, y=pnl_sorted,
        marker_color=colors,
        text=[f"${v:,.0f}" for v in pnl_sorted],
        textposition="outside",
    ))
    fig_bar.update_layout(
        title="Total P&L by Ticker",
        yaxis_title="P&L ($)",
        height=400,
        margin=dict(l=40, r=20, t=40, b=80),
    )
    st.plotly_chart(fig_bar, width="stretch")

    # ── Cumulative P&L lines (top/bottom 5) ─────────────────────────────
    top_n = min(5, n_stocks)
    top_idx = order[:top_n]
    bot_idx = order[-top_n:][::-1]
    show_idx = list(dict.fromkeys(
        list(top_idx) + list(bot_idx)))

    x_axis = dates[1:] if dates is not None else np.arange(
        cumulative.shape[0])

    fig_cum = go.Figure()
    for i in show_idx:
        fig_cum.add_trace(go.Scatter(
            x=x_axis, y=cumulative[:, i],
            mode="lines", name=stock_names[i],
        ))

    # Add gap markers to cumulative chart
    # x_axis is dates[1:] (price_diff space = dates shifted by 1),
    # so boundaries need an extra -1 shift vs normal dates-space.
    if seg_bounds:
        _adj_bounds = [b - 1 for b in seg_bounds if b - 1 > 0]
        _add_gap_markers(fig_cum, _adj_bounds, seg_ranges, x_axis,
                         dates=dates[1:] if dates is not None else None)

    fig_cum.update_layout(
        title="Cumulative P&L (top & bottom contributors)",
        yaxis_title="Cumulative P&L ($)",
        height=400,
        margin=dict(l=40, r=20, t=40, b=30),
    )
    st.plotly_chart(fig_cum, width="stretch")

    # ── Attribution table ───────────────────────────────────────────────
    attr_rows = []
    portfolio_total = total_pnl.sum()
    for i in order:
        pnl_i = total_pnl[i]
        attr_rows.append({
            "Ticker": stock_names[i],
            "Total P&L": round(pnl_i, 2),
            "% of Total": (
                f"{pnl_i / portfolio_total:.1%}"
                if portfolio_total != 0 else "—"
            ),
            "Avg Daily P&L": round(
                daily_pnl[:, i].mean(), 2),
            "P&L Volatility": round(
                daily_pnl[:, i].std(), 2),
            "Win Days": int(
                (daily_pnl[:, i] > 0).sum()),
            "Loss Days": int(
                (daily_pnl[:, i] < 0).sum()),
        })

    st.dataframe(
        pd.DataFrame(attr_rows),
        width="stretch", hide_index=True,
        column_config={
            "Total P&L": st.column_config.NumberColumn(
                format="$%.2f"),
            "Avg Daily P&L": st.column_config.NumberColumn(
                format="$%.2f"),
            "P&L Volatility": st.column_config.NumberColumn(
                format="$%.2f"),
        },
    )


# ═══════════════════════════════════════════════════════════════════════════
# TAB 4 — Execution Quality / Slippage
# ═══════════════════════════════════════════════════════════════════════════

def _render_slippage():
    st.subheader("Execution Quality & Slippage")

    from rl_web_frontend.trade_journal import load_all_entries

    entries = load_all_entries()
    if not entries:
        st.info(
            "No journal entries — execute trades from "
            "the Trading page first."
        )
        return

    df = pd.DataFrame(entries)
    filled = df.dropna(subset=["fill_price", "signal_price"])
    if filled.empty:
        st.warning(
            "No fills recorded yet. Click "
            "'📥 Sync Fills from Broker' on the "
            "Trade Journal tab."
        )
        return

    filled = filled.copy()
    filled["slippage_bps"] = filled["slippage_bps"].astype(float)

    # Summary metrics
    mc = st.columns(4)
    metric_card(
        mc[0], "Avg Slippage",
        filled["slippage_bps"].mean(), fmt="{:.1f} bps",
    )
    metric_card(
        mc[1], "Median Slippage",
        filled["slippage_bps"].median(), fmt="{:.1f} bps",
    )
    metric_card(
        mc[2], "Worst Slippage",
        filled["slippage_bps"].max(), fmt="{:.1f} bps",
    )
    metric_card(
        mc[3], "Total Cost",
        (
            (filled["fill_price"] - filled["signal_price"])
            * filled["shares"]
        ).sum(),
        fmt="${:,.2f}",
    )

    # Slippage distribution
    fig_hist = go.Figure(go.Histogram(
        x=filled["slippage_bps"],
        nbinsx=30,
        marker_color="#636EFA",
    ))
    fig_hist.add_vline(
        x=0, line_dash="dash", line_color="white")
    fig_hist.add_vline(
        x=filled["slippage_bps"].mean(),
        line_dash="dot", line_color="orange",
        annotation_text="Mean",
    )
    fig_hist.update_layout(
        title="Slippage Distribution",
        xaxis_title="Slippage (bps)",
        yaxis_title="Count",
        height=350,
    )
    st.plotly_chart(fig_hist, width="stretch")

    # Slippage by ticker
    by_ticker = (
        filled.groupby("ticker")["slippage_bps"]
        .agg(["mean", "median", "std", "count"])
        .reset_index()
        .sort_values("mean", ascending=False)
    )
    by_ticker.columns = [
        "Ticker", "Mean (bps)", "Median (bps)",
        "Std (bps)", "Trades",
    ]
    st.dataframe(
        by_ticker, width="stretch", hide_index=True)

    # Slippage by side
    by_side = (
        filled.groupby("side")["slippage_bps"]
        .agg(["mean", "median", "count"])
        .reset_index()
    )
    by_side.columns = [
        "Side", "Mean (bps)", "Median (bps)", "Trades"]
    st.dataframe(
        by_side, width="stretch", hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════
# TAB 5 — Signal Analytics
# ═══════════════════════════════════════════════════════════════════════════

def _render_signal_analytics():
    st.subheader("Signal Analytics — Backtest")

    result = _bt_result()
    tickers, close_ary, test_idx = _bt_extras()
    if result is None or close_ary is None:
        _goto_backtest("sig_goto_bt")
        return

    actions_raw = _get_actions(result)
    if actions_raw is None:
        st.warning("No action history available for this backtest.")
        return

    n_stocks = close_ary.shape[1]
    stock_names = (
        tickers if tickers and len(tickers) == n_stocks
        else [f"Stock {i}" for i in range(n_stocks)]
    )
    closes = _aligned_closes(close_ary, test_idx)
    n_days = min(len(actions_raw), len(closes))
    # Use continuous actions if available, otherwise fall back to int
    if hasattr(result, "actions_history") and result.actions_history is not None:
        actions = result.actions_history[:n_days]
    else:
        actions = actions_raw[:n_days]
    act_int = actions_raw[:n_days]
    closes = closes[:n_days]

    # Forward returns (1-day)
    fwd_ret = np.zeros_like(closes)
    fwd_ret[:-1] = (closes[1:] - closes[:-1]) / (
        closes[:-1] + 1e-9)

    # ── Hit rate by action magnitude ────────────────────────────────────
    st.markdown("#### Hit Rate by Signal Strength")
    st.caption(
        "For each confidence bucket, what fraction of "
        "trades had a positive 1-day forward return?"
    )

    flat_actions = actions.flatten()
    flat_fwd = fwd_ret.flatten()
    abs_actions = np.abs(flat_actions)

    # Only consider non-zero actions
    nonzero = abs_actions > 1e-6
    abs_nz = abs_actions[nonzero]
    fwd_nz = flat_fwd[nonzero]
    sign_nz = np.sign(flat_actions[nonzero])

    # Directional return: positive if action direction
    # matches forward return direction
    directional = fwd_nz * sign_nz

    # Bucket by quintile of |action|
    if len(abs_nz) > 20:
        quantiles = np.percentile(
            abs_nz, [0, 20, 40, 60, 80, 100])
        bucket_labels = [
            "Q1 (weak)", "Q2", "Q3", "Q4",
            "Q5 (strong)",
        ]
        bucket_idx = np.digitize(
            abs_nz, quantiles[1:-1])  # 0-4

        hit_rows = []
        for b in range(5):
            mask = bucket_idx == b
            if mask.sum() == 0:
                continue
            dr = directional[mask]
            hit_rows.append({
                "Bucket": bucket_labels[b],
                "# Signals": int(mask.sum()),
                "Hit Rate": f"{(dr > 0).mean():.1%}",
                "Avg Dir Return": f"{dr.mean():.4f}",
                "Avg |Action|": f"{abs_nz[mask].mean():.4f}",
            })
        st.dataframe(
            pd.DataFrame(hit_rows),
            width="stretch", hide_index=True,
        )
    else:
        st.warning("Not enough non-zero actions for bucketing.")

    # ── Turnover ────────────────────────────────────────────────────────
    st.markdown("#### Portfolio Turnover")
    # Turnover = sum(|delta_shares * price|) / total_asset
    if _is_finrl(result):
        # FinRL has no shares_history; approximate turnover from actions
        turnover_approx = np.abs(act_int).sum(axis=1)
        tc1, tc2, tc3 = st.columns(3)
        active_days = (act_int != 0).any(axis=1).sum()
        metric_card(tc1, "Avg |Action| / Day", turnover_approx.mean(), fmt="{:.1f}")
        metric_card(tc2, "Active Trading Days", int(active_days), fmt="{}")
        metric_card(tc3, "Total Days", len(act_int), fmt="{}")
        st.caption("Exact turnover % requires per-share position tracking (ElegantRL only).")
    else:
        shares_h = result.shares_history[
            :min(len(result.shares_history), n_days + 1)]
        delta_shares = np.abs(np.diff(shares_h, axis=0))
        if len(delta_shares) > len(closes):
            delta_shares = delta_shares[:len(closes)]
        if len(closes) > len(delta_shares):
            closes_t = closes[:len(delta_shares)]
        else:
            closes_t = closes
        turnover_dollar = (delta_shares * closes_t).sum(axis=1)
        total_val = (
            shares_h[:len(closes_t)] * closes_t
        ).sum(axis=1) + result.cash_history[:len(closes_t)]
        turnover_pct = turnover_dollar / (
            np.abs(total_val) + 1e-9)

        dates = None
        if result.dates is not None:
            dates = pd.to_datetime(
                result.dates[:len(turnover_pct)])

        tc1, tc2, tc3 = st.columns(3)
        metric_card(
            tc1, "Avg Daily Turnover",
            turnover_pct.mean(), fmt="{:.2%}",
        )
        metric_card(
            tc2, "Annualised Turnover",
            turnover_pct.mean() * 252, fmt="{:.1%}",
        )
        active_days = (act_int != 0).any(axis=1).sum()
        metric_card(
            tc3, "Active Trading Days",
            int(active_days), fmt="{}",
        )

        x_to = dates if dates is not None else np.arange(
            len(turnover_pct))
        fig_to = go.Figure(go.Bar(
            x=x_to, y=turnover_pct,
            marker_color="#636EFA",
        ))
        fig_to.update_layout(
            title="Daily Turnover %",
            yaxis_title="Turnover",
            height=300,
            margin=dict(l=40, r=20, t=40, b=30),
        )
        st.plotly_chart(fig_to, width="stretch")


# ═══════════════════════════════════════════════════════════════════════════
# TAB 6 — Correlation & Exposure
# ═══════════════════════════════════════════════════════════════════════════

def _render_correlation():
    st.subheader("Correlation & Concentration")

    result = _bt_result()
    tickers, close_ary, test_idx = _bt_extras()
    if result is None or close_ary is None:
        _goto_backtest("corr_goto_bt")
        return

    n_stocks = close_ary.shape[1]
    stock_names = (
        tickers if tickers and len(tickers) == n_stocks
        else [f"Stock {i}" for i in range(n_stocks)]
    )
    closes = _aligned_closes(close_ary, test_idx)

    finrl = _is_finrl(result)
    if finrl:
        n_days = len(closes)
        shares = None
    else:
        n_days = min(len(result.shares_history), len(closes))
        shares = result.shares_history[:n_days]
    closes = closes[:n_days]

    # Per-stock returns
    stock_rets = np.diff(closes, axis=0) / (
        closes[:-1] + 1e-9)
    df_rets = pd.DataFrame(
        stock_rets, columns=stock_names)

    # ── Correlation heatmap ─────────────────────────────────────────────
    st.markdown("#### Return Correlation (held stocks)")
    # Only show stocks that are actively held
    if shares is not None:
        avg_holding = shares.mean(axis=0)
        held_mask = avg_holding > 0.5
    else:
        # FinRL: use action_history to proxy "held"
        ah = _get_actions(result)
        if ah is not None:
            held_mask = (np.abs(ah).mean(axis=0) > 0.1)
        else:
            held_mask = np.ones(n_stocks, dtype=bool)
    held_names = [
        stock_names[i] for i in range(n_stocks)
        if held_mask[i]
    ]
    if len(held_names) < 2:
        st.warning("Fewer than 2 actively held stocks.")
        return

    corr = df_rets[held_names].corr()
    fig_corr = go.Figure(go.Heatmap(
        z=corr.values, x=held_names, y=held_names,
        colorscale="RdBu_r", zmin=-1, zmax=1,
        text=np.round(corr.values, 2),
        texttemplate="%{text}",
    ))
    fig_corr.update_layout(
        height=max(400, len(held_names) * 25),
        margin=dict(l=60, r=20, t=20, b=60),
    )
    st.plotly_chart(fig_corr, width="stretch")

    # ── Concentration (HHI) ─────────────────────────────────────────────
    st.markdown("#### Portfolio Concentration (HHI)")
    if shares is None:
        st.info("HHI concentration requires per-share position tracking "
                "(ElegantRL backtests only).")
        return

    stock_values = shares * closes
    total_val = stock_values.sum(axis=1, keepdims=True)
    weights = stock_values / (
        np.abs(total_val) + 1e-9)

    # HHI per day
    hhi = (weights ** 2).sum(axis=1)
    dates_hhi = None
    if result.dates is not None:
        dates_hhi = pd.to_datetime(
            result.dates[:len(hhi)])

    hc1, hc2, hc3 = st.columns(3)
    metric_card(
        hc1, "Avg HHI", hhi.mean(), fmt="{:.4f}")
    metric_card(
        hc2, "Max HHI", hhi.max(), fmt="{:.4f}")
    eff_n = 1.0 / (hhi.mean() + 1e-9)
    metric_card(
        hc3, "Effective # Stocks",
        eff_n, fmt="{:.1f}",
    )

    x_hhi = (
        dates_hhi if dates_hhi is not None
        else np.arange(len(hhi))
    )
    fig_hhi = go.Figure(go.Scatter(
        x=x_hhi, y=hhi, mode="lines",
        fill="tozeroy",
        line=dict(color="#EF553B"),
    ))
    fig_hhi.add_hline(
        y=1.0 / n_stocks,
        line_dash="dash", line_color="green",
        annotation_text="Equal-weight",
    )

    # Segment gap markers
    seg_bounds = getattr(result, "segment_boundaries", [])
    seg_ranges = getattr(result, "segment_date_ranges", [])
    if seg_bounds:
        _add_gap_markers(fig_hhi, seg_bounds, seg_ranges, x_hhi,
                         dates=dates_hhi)

    fig_hhi.update_layout(
        title="Daily HHI (lower = more diversified)",
        yaxis_title="HHI",
        height=300,
        margin=dict(l=40, r=20, t=40, b=30),
    )
    st.plotly_chart(fig_hhi, width="stretch")


# ═══════════════════════════════════════════════════════════════════════════
# TAB 7 — Monte Carlo
# ═══════════════════════════════════════════════════════════════════════════

def _render_monte_carlo():
    st.subheader("Monte Carlo Forward Simulation")

    result = _bt_result()
    if result is None:
        _goto_backtest("mc_goto_bt")
        return

    returns = pd.Series(result.daily_returns)
    if len(returns) < 20:
        st.warning("Need at least 20 daily returns.")
        return

    mc1, mc2, mc3 = st.columns(3)
    n_sims = mc1.number_input(
        "Simulations", 100, 10000, 1000,
        step=100, key="mc_nsims",
    )
    n_days = mc2.number_input(
        "Horizon (days)", 21, 504, 252,
        step=21, key="mc_horizon",
    )
    initial = mc3.number_input(
        "Initial ($)", 10_000, 10_000_000,
        1_000_000, key="mc_initial",
    )

    if st.button("Run Simulation", key="mc_run"):
        rng = np.random.default_rng(42)
        sims = np.zeros((n_sims, n_days + 1))
        sims[:, 0] = initial

        # Block bootstrap (block size ~21 days)
        block_size = 21
        ret_arr = returns.values

        for sim in range(n_sims):
            idx = rng.integers(
                0, len(ret_arr) - block_size,
                size=(n_days // block_size) + 1,
            )
            sampled = np.concatenate(
                [ret_arr[i:i + block_size] for i in idx]
            )[:n_days]
            cum = np.cumprod(1 + sampled)
            sims[sim, 1:] = initial * cum

        # ── Fan chart ───────────────────────────────────────────────────
        pcts = [5, 25, 50, 75, 95]
        percentiles = np.percentile(sims, pcts, axis=0)

        fig = go.Figure()
        x = np.arange(n_days + 1)

        # 5-95 band
        fig.add_trace(go.Scatter(
            x=x, y=percentiles[4],
            mode="lines", line=dict(width=0),
            showlegend=False,
        ))
        fig.add_trace(go.Scatter(
            x=x, y=percentiles[0],
            mode="lines", line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(99,110,250,0.15)",
            name="5th–95th",
        ))
        # 25-75 band
        fig.add_trace(go.Scatter(
            x=x, y=percentiles[3],
            mode="lines", line=dict(width=0),
            showlegend=False,
        ))
        fig.add_trace(go.Scatter(
            x=x, y=percentiles[1],
            mode="lines", line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(99,110,250,0.3)",
            name="25th–75th",
        ))
        # Median
        fig.add_trace(go.Scatter(
            x=x, y=percentiles[2],
            mode="lines",
            line=dict(color="#636EFA", width=2),
            name="Median",
        ))
        fig.add_hline(
            y=initial, line_dash="dash",
            line_color="white",
            annotation_text="Start",
        )
        fig.update_layout(
            title=f"Monte Carlo ({n_sims:,} sims, "
                  f"{n_days}d horizon)",
            xaxis_title="Trading Days",
            yaxis_title="Portfolio Value ($)",
            height=450,
            margin=dict(l=40, r=20, t=40, b=30),
        )
        st.plotly_chart(fig, width="stretch")

        # ── Summary statistics ──────────────────────────────────────────
        final_vals = sims[:, -1]
        final_rets = (final_vals / initial) - 1

        sc = st.columns(5)
        metric_card(
            sc[0], "Median Return",
            np.median(final_rets), fmt="{:+.1%}",
        )
        metric_card(
            sc[1], "5th Pct Return",
            np.percentile(final_rets, 5),
            fmt="{:+.1%}",
        )
        metric_card(
            sc[2], "95th Pct Return",
            np.percentile(final_rets, 95),
            fmt="{:+.1%}",
        )
        # Probability of loss
        p_loss = (final_rets < 0).mean()
        metric_card(
            sc[3], "P(Loss)", p_loss, fmt="{:.1%}")
        # Max drawdown distribution
        dd_per_sim = []
        for sim in range(n_sims):
            peak = np.maximum.accumulate(sims[sim])
            dd = (sims[sim] - peak) / (peak + 1e-9)
            dd_per_sim.append(dd.min())
        med_dd = np.median(dd_per_sim)
        metric_card(
            sc[4], "Median Max DD",
            med_dd, fmt="{:.1%}",
        )

        # ── Drawdown distribution histogram ─────────────────────────────
        fig_dd = go.Figure(go.Histogram(
            x=dd_per_sim, nbinsx=50,
            marker_color="#EF553B",
        ))
        fig_dd.update_layout(
            title="Max Drawdown Distribution",
            xaxis_title="Max Drawdown",
            yaxis_title="Count",
            height=300,
        )
        st.plotly_chart(fig_dd, width="stretch")


# ═══════════════════════════════════════════════════════════════════════════
# TAB 8 — Alerts / Guardrails
# ═══════════════════════════════════════════════════════════════════════════

def _render_alerts():
    st.subheader("Alerts & Guardrails")

    # Load or init thresholds
    if "alert_config" not in st.session_state:
        st.session_state["alert_config"] = {
            "max_daily_loss_pct": 2.0,
            "max_drawdown_pct": 10.0,
            "max_position_pct": 25.0,
            "max_concentration_hhi": 0.25,
            "min_cash_pct": 5.0,
        }
    cfg = st.session_state["alert_config"]

    st.markdown("#### Configure Thresholds")
    ac1, ac2 = st.columns(2)
    cfg["max_daily_loss_pct"] = ac1.number_input(
        "Max Daily Loss (%)", 0.5, 20.0,
        cfg["max_daily_loss_pct"], 0.5,
        key="alert_daily_loss",
    )
    cfg["max_drawdown_pct"] = ac1.number_input(
        "Max Drawdown (%)", 1.0, 50.0,
        cfg["max_drawdown_pct"], 1.0,
        key="alert_max_dd",
    )
    cfg["max_position_pct"] = ac2.number_input(
        "Max Single Position (%)", 5.0, 100.0,
        cfg["max_position_pct"], 5.0,
        key="alert_max_pos",
    )
    cfg["min_cash_pct"] = ac2.number_input(
        "Min Cash Reserve (%)", 0.0, 50.0,
        cfg["min_cash_pct"], 1.0,
        key="alert_min_cash",
    )

    st.divider()
    st.markdown("#### Current Status")

    # Check against live account if available
    mgr = get_account_manager()
    accounts = mgr.list_accounts()
    if not accounts:
        st.info("No accounts configured.")
        return

    sel = st.selectbox(
        "Account", accounts, key="alert_account")
    broker = mgr.get_broker(sel)
    if not broker:
        st.warning("Could not connect to broker.")
        return

    try:
        acct = broker.get_account()
        positions = broker.get_positions()
    except Exception:
        st.error("Failed to fetch account data.")
        return

    equity = float(acct.equity)
    cash = float(acct.cash)
    last_equity = float(acct.last_equity)
    daily_pnl_pct = (
        (equity - last_equity) / last_equity * 100
        if last_equity > 0 else 0
    )

    alerts = []

    # Daily loss check
    if daily_pnl_pct < -cfg["max_daily_loss_pct"]:
        alerts.append(
            f"🔴 **Daily loss** {daily_pnl_pct:+.2f}% "
            f"exceeds {cfg['max_daily_loss_pct']:.1f}% "
            f"threshold"
        )

    # Cash reserve check
    cash_pct = cash / equity * 100 if equity > 0 else 0
    if cash_pct < cfg["min_cash_pct"]:
        alerts.append(
            f"🟡 **Cash reserve** {cash_pct:.1f}% "
            f"below {cfg['min_cash_pct']:.1f}% minimum"
        )

    # Position concentration
    if positions:
        for p in positions:
            mv = abs(float(p.market_value))
            pct = mv / equity * 100 if equity > 0 else 0
            if pct > cfg["max_position_pct"]:
                alerts.append(
                    f"🟠 **{p.symbol}** is "
                    f"{pct:.1f}% of portfolio "
                    f"(limit: "
                    f"{cfg['max_position_pct']:.0f}%)"
                )

    # Display
    if alerts:
        st.error(
            f"**{len(alerts)} alert(s) triggered:**"
        )
        for a in alerts:
            st.markdown(f"- {a}")
    else:
        st.success("✅ All guardrails within limits.")

    # Status table
    status_rows = [
        {
            "Check": "Daily P&L",
            "Current": f"{daily_pnl_pct:+.2f}%",
            "Threshold": (
                f">{cfg['max_daily_loss_pct']:.1f}% loss"
            ),
            "Status": (
                "🔴 ALERT"
                if daily_pnl_pct
                < -cfg["max_daily_loss_pct"]
                else "✅ OK"
            ),
        },
        {
            "Check": "Cash Reserve",
            "Current": f"{cash_pct:.1f}%",
            "Threshold": (
                f"<{cfg['min_cash_pct']:.1f}%"
            ),
            "Status": (
                "🟡 WARN"
                if cash_pct < cfg["min_cash_pct"]
                else "✅ OK"
            ),
        },
    ]
    if positions:
        max_pos = max(
            positions,
            key=lambda p: abs(float(p.market_value)),
        )
        max_pct = (
            abs(float(max_pos.market_value))
            / equity * 100
            if equity > 0 else 0
        )
        status_rows.append({
            "Check": f"Largest Position ({max_pos.symbol})",
            "Current": f"{max_pct:.1f}%",
            "Threshold": (
                f">{cfg['max_position_pct']:.0f}%"
            ),
            "Status": (
                "🟠 ALERT"
                if max_pct > cfg["max_position_pct"]
                else "✅ OK"
            ),
        })
    st.dataframe(
        pd.DataFrame(status_rows),
        width="stretch", hide_index=True,
    )


# ═══════════════════════════════════════════════════════════════════════════
# Main render
# ═══════════════════════════════════════════════════════════════════════════

def render_analytics():
    st.title("📊 Analytics")

    # ── Restore backtest from disk on reload ────────────────────────────
    restore_from_disk_if_needed()

    mgr = get_account_manager()
    accounts = mgr.list_accounts()
    broker = None
    if accounts:
        sel = st.sidebar.selectbox(
            "Account (for journal/alerts)",
            accounts, key="analytics_account",
        )
        broker = mgr.get_broker(sel)

    # ── Saved-backtest selector ─────────────────────────────────────────
    backtest_selector_sidebar(key_prefix="analytics_")

    tabs = st.tabs([
        "📓 Trade Journal",
        "📈 Trade Charts",
        "💰 P&L Attribution",
        "⚡ Slippage",
        "🎯 Signal Analytics",
        "🔗 Correlation",
        "🎲 Monte Carlo",
        "🚨 Alerts",
    ])

    with tabs[0]:
        _render_trade_journal(broker)
    with tabs[1]:
        _render_trade_charts()
    with tabs[2]:
        _render_pnl_attribution()
    with tabs[3]:
        _render_slippage()
    with tabs[4]:
        _render_signal_analytics()
    with tabs[5]:
        _render_correlation()
    with tabs[6]:
        _render_monte_carlo()
    with tabs[7]:
        _render_alerts()
