"""Trading page — live positions/orders, discretionary order entry, RL trade."""
from __future__ import annotations

import os
import streamlit as st
import pandas as pd
import numpy as np
import logging
from datetime import datetime

from rl_web_frontend.app_utils import get_account_manager, metric_card

log = logging.getLogger(__name__)


# ── Status helpers ──────────────────────────────────────────────────────────

def _status_emoji(status: str) -> str:
    return {
        "SUBMITTED": "🔵", "ACCEPTED": "🟢", "FILLED": "✅",
        "CANCELLED": "🚫", "CANCELED": "🚫", "REJECTED": "❌",
        "EXPIRED": "⏰", "PENDING": "⏳", "PARTIAL": "⚡",
        "NEW": "🔵", "PARTIALLY_FILLED": "⚡", "PENDING_NEW": "⏳",
    }.get(status.upper(), "❓")


# ── Live positions fragment ─────────────────────────────────────────────────

@st.fragment(run_every=5)
def _positions_fragment() -> None:
    """Auto-refreshing positions table (every 5s)."""
    broker = st.session_state.get("trading_positions_broker")
    if broker is None:
        st.warning("Broker not available")
        return

    c_status, c_ts = st.columns([1, 3])
    c_status.markdown("🟢 **Live**")
    c_ts.caption(f"Last update: {datetime.now().strftime('%H:%M:%S')}")

    try:
        raw_positions = broker.trading_client.get_all_positions()
    except Exception as e:
        st.error(f"Error fetching positions: {e}")
        return

    if not raw_positions:
        st.info("No open positions")
        return

    rows = []
    for pos in raw_positions:
        rows.append({
            "Symbol": pos.symbol,
            "Qty": float(pos.qty),
            "Side": str(pos.side).capitalize(),
            "Avg Entry": float(pos.avg_entry_price),
            "Current": float(pos.current_price),
            "Market Value": float(pos.market_value),
            "Today P/L (%)": float(pos.unrealized_intraday_plpc) * 100,
            "Today P/L ($)": float(pos.unrealized_intraday_pl),
            "Total P/L (%)": float(pos.unrealized_plpc) * 100,
            "Total P/L ($)": float(pos.unrealized_pl),
        })

    df = pd.DataFrame(rows)
    column_config = {
        "Avg Entry": st.column_config.NumberColumn(format="$%.2f"),
        "Current": st.column_config.NumberColumn(format="$%.2f"),
        "Market Value": st.column_config.NumberColumn(format="$%.2f"),
        "Today P/L (%)": st.column_config.NumberColumn(format="%.2f%%"),
        "Today P/L ($)": st.column_config.NumberColumn(format="$%.2f"),
        "Total P/L (%)": st.column_config.NumberColumn(format="%.2f%%"),
        "Total P/L ($)": st.column_config.NumberColumn(format="$%.2f"),
    }
    st.dataframe(df, width='stretch', hide_index=True, column_config=column_config)

    c1, c2, c3, c4 = st.columns(4)
    metric_card(c1, "Total Market Value",
                sum(float(p.market_value) for p in raw_positions), fmt="${:,.2f}")
    metric_card(c2, "Today's P/L",
                sum(float(p.unrealized_intraday_pl) for p in raw_positions), fmt="${:+,.2f}")
    metric_card(c3, "Total Unrealized P/L",
                sum(float(p.unrealized_pl) for p in raw_positions), fmt="${:+,.2f}")
    metric_card(c4, "Positions", len(raw_positions), fmt="{}")


# ── Live orders fragment ────────────────────────────────────────────────────

@st.fragment(run_every=5)
def _orders_fragment() -> None:
    """Auto-refreshing orders table (every 5s)."""
    broker = st.session_state.get("trading_orders_broker")
    if broker is None:
        st.warning("Broker not available")
        return

    c_status, c_ts = st.columns([1, 3])
    c_status.markdown("🟢 **Live**")
    c_ts.caption(f"Last update: {datetime.now().strftime('%H:%M:%S')}")

    try:
        orders = broker.get_orders(status="all", limit=500)
    except Exception as e:
        st.error(f"Error fetching orders: {e}")
        return

    if not orders:
        st.info("No orders found")
        return

    # Status filter
    all_statuses = sorted({o.status.value.upper() for o in orders})
    status_filter = st.multiselect(
        "Filter by status", all_statuses, default=[], key="trd_order_status_filter",
    )
    filtered = orders
    if status_filter:
        filtered = [o for o in orders if o.status.value.upper() in status_filter]

    if not filtered:
        st.info("No orders match the selected filters")
        return

    st.caption(f"Showing {len(filtered)} of {len(orders)} orders")

    rows = []
    for o in filtered:
        rows.append({
            "Asset": o.symbol,
            "Side": o.side.value.upper(),
            "Order Type": o.order_type.value,
            "Qty": o.qty,
            "Filled Qty": o.filled_qty,
            "Avg. Fill Price": o.avg_fill_price,
            "Status": f"{_status_emoji(o.status.value)} {o.status.value.upper()}",
            "Source": o.order_class or "simple",
            "Submitted At": o.submitted_at,
            "Filled At": o.filled_at,
        })

    df = pd.DataFrame(rows)
    column_config = {
        "Avg. Fill Price": st.column_config.NumberColumn(format="$%.2f"),
        "Submitted At": st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm:ss"),
        "Filled At": st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm:ss"),
    }
    st.dataframe(df, width='stretch', hide_index=True, column_config=column_config)

    # Summary metrics
    filled = sum(1 for o in filtered if "FILL" in o.status.value.upper())
    pending = sum(1 for o in filtered if o.status.value.upper() in (
        "NEW", "ACCEPTED", "SUBMITTED", "PENDING_NEW"))
    cancelled = sum(1 for o in filtered if "CANCEL" in o.status.value.upper())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total", len(filtered))
    c2.metric("✅ Filled", filled)
    c3.metric("⏳ Pending", pending)
    c4.metric("❌ Cancelled", cancelled)


# ── Discretionary trading panel ─────────────────────────────────────────────

def _render_trade_panel(broker) -> None:
    """Alpaca-style discretionary trading panel."""
    st.subheader("📝 Place Order")

    # ── Symbol search ───────────────────────────────────────────────────
    symbol = st.text_input(
        "Symbol", value="", placeholder="Search symbol (e.g. AAPL)",
        key="trade_symbol",
    ).strip().upper()

    if not symbol:
        st.info("Enter a symbol to start.")
        return

    # Fetch quote for estimate
    quote = broker.get_quote(symbol)
    last_price = None
    if quote:
        bid, ask = quote["bid"], quote["ask"]
        last_price = (bid + ask) / 2
        st.markdown(
            f"**{symbol}** — Bid: `${bid:.2f}` · Ask: `${ask:.2f}` · "
            f"Mid: `${last_price:.2f}`"
        )
    else:
        # Try last trade as fallback
        last_price = broker.get_current_price(symbol)
        if last_price:
            st.markdown(f"**{symbol}** — Last: `${last_price:.2f}`")
        else:
            st.warning(f"Could not fetch quote for {symbol}")

    st.divider()

    # ── Side ────────────────────────────────────────────────────────────
    side = st.radio("Side", ["Buy", "Sell"], horizontal=True, key="trade_side")

    # ── Order type ──────────────────────────────────────────────────────
    order_type = st.selectbox(
        "Order Type",
        ["Market", "Limit", "Stop", "Stop Limit", "Trailing Stop"],
        key="trade_order_type",
    )

    # ── Quantity mode ───────────────────────────────────────────────────
    qty_mode = st.radio(
        "Quantity in", ["Shares", "Dollars"], horizontal=True, key="trade_qty_mode",
    )

    qty_val = None
    notional_val = None
    if qty_mode == "Shares":
        qty_val = st.number_input(
            "Shares", min_value=0.0001, value=1.0, step=1.0,
            format="%.4f", key="trade_qty",
        )
    else:
        notional_val = st.number_input(
            "Dollar amount ($)", min_value=1.0, value=100.0, step=10.0,
            format="%.2f", key="trade_notional",
        )

    # ── Price fields (conditional) ──────────────────────────────────────
    limit_price = None
    stop_price = None
    trail_percent = None
    trail_price = None

    if order_type == "Limit":
        limit_price = st.number_input(
            "Limit Price ($)", min_value=0.01,
            value=last_price if last_price else 100.0,
            step=0.01, format="%.2f", key="trade_limit_price",
        )

    elif order_type == "Stop":
        stop_price = st.number_input(
            "Stop Price ($)", min_value=0.01,
            value=last_price if last_price else 100.0,
            step=0.01, format="%.2f", key="trade_stop_price",
        )

    elif order_type == "Stop Limit":
        col_sp, col_lp = st.columns(2)
        with col_sp:
            stop_price = st.number_input(
                "Stop Price ($)", min_value=0.01,
                value=last_price if last_price else 100.0,
                step=0.01, format="%.2f", key="trade_sl_stop",
            )
        with col_lp:
            limit_price = st.number_input(
                "Limit Price ($)", min_value=0.01,
                value=last_price if last_price else 100.0,
                step=0.01, format="%.2f", key="trade_sl_limit",
            )

    elif order_type == "Trailing Stop":
        trail_type = st.radio(
            "Trailing by", ["Percent", "Price"], horizontal=True,
            key="trade_trail_type",
        )
        if trail_type == "Percent":
            trail_percent = st.number_input(
                "Trail (%)", min_value=0.01, value=1.0, step=0.1,
                format="%.2f", key="trade_trail_pct",
            )
        else:
            trail_price = st.number_input(
                "Trail Amount ($)", min_value=0.01, value=1.0, step=0.1,
                format="%.2f", key="trade_trail_amt",
            )

    # ── Time in force ───────────────────────────────────────────────────
    tif_options = ["Day", "GTC", "IOC", "FOK"]
    if order_type == "Market":
        tif_options = ["Day", "GTC", "IOC", "FOK", "OPG", "CLS"]
    tif = st.selectbox("Time in Force", tif_options, key="trade_tif")

    # ── Extended hours ──────────────────────────────────────────────────
    extended_hours = False
    if order_type == "Limit":
        extended_hours = st.checkbox("Extended Hours", key="trade_ext_hours")

    # ── Estimated cost ──────────────────────────────────────────────────
    st.divider()
    est_price = limit_price or last_price
    if est_price:
        if qty_mode == "Shares" and qty_val:
            est_cost = qty_val * est_price
            st.markdown(f"**Estimated Cost:** `${est_cost:,.2f}` "
                        f"({qty_val:.4g} shares × ${est_price:.2f})")
        elif qty_mode == "Dollars" and notional_val:
            est_shares = notional_val / est_price
            st.markdown(f"**Estimated Shares:** `{est_shares:,.4f}` "
                        f"(${notional_val:,.2f} ÷ ${est_price:.2f})")

    # ── Review & Submit ─────────────────────────────────────────────────
    st.divider()
    st.markdown("**Review Order**")

    order_summary = {
        "Symbol": symbol,
        "Side": side,
        "Type": order_type,
        "Time in Force": tif,
    }
    if qty_mode == "Shares":
        order_summary["Shares"] = f"{qty_val:.4g}"
    else:
        order_summary["Notional"] = f"${notional_val:,.2f}"
    if limit_price:
        order_summary["Limit Price"] = f"${limit_price:.2f}"
    if stop_price:
        order_summary["Stop Price"] = f"${stop_price:.2f}"
    if trail_percent:
        order_summary["Trail %"] = f"{trail_percent:.2f}%"
    if trail_price:
        order_summary["Trail $"] = f"${trail_price:.2f}"
    if extended_hours:
        order_summary["Extended Hours"] = "Yes"

    for k, v in order_summary.items():
        st.markdown(f"  **{k}:** {v}")

    # Submit button
    btn_label = f"{'🟢 Buy' if side == 'Buy' else '🔴 Sell'} {symbol}"
    btn_type = "primary" if side == "Buy" else "secondary"

    if st.button(btn_label, type=btn_type, use_container_width=True, key="trade_submit"):
        _submit_order(
            broker, symbol=symbol, side=side, order_type=order_type,
            qty_val=qty_val, notional_val=notional_val, qty_mode=qty_mode,
            limit_price=limit_price, stop_price=stop_price,
            trail_percent=trail_percent, trail_price=trail_price,
            tif=tif, extended_hours=extended_hours,
        )


def _submit_order(
    broker, *, symbol, side, order_type, qty_val, notional_val, qty_mode,
    limit_price, stop_price, trail_percent, trail_price, tif, extended_hours,
) -> None:
    """Submit order via the Alpaca trading client directly."""
    from alpaca.trading.requests import (
        MarketOrderRequest, LimitOrderRequest, StopOrderRequest,
        StopLimitOrderRequest, TrailingStopOrderRequest,
    )
    from alpaca.trading.enums import OrderSide as AlpacaOrderSide, TimeInForce

    alpaca_side = AlpacaOrderSide.BUY if side == "Buy" else AlpacaOrderSide.SELL
    alpaca_tif = TimeInForce[tif.upper()]

    # Common kwargs
    common = dict(
        symbol=symbol,
        side=alpaca_side,
        time_in_force=alpaca_tif,
    )
    if qty_mode == "Shares":
        common["qty"] = qty_val
    else:
        common["notional"] = notional_val

    try:
        if order_type == "Market":
            req = MarketOrderRequest(**common, extended_hours=extended_hours)

        elif order_type == "Limit":
            req = LimitOrderRequest(**common, limit_price=round(limit_price, 2),
                                    extended_hours=extended_hours)

        elif order_type == "Stop":
            # Notional not supported for stop orders
            if "notional" in common:
                st.error("Dollar-based orders not supported for Stop orders. Use Shares.")
                return
            req = StopOrderRequest(**common, stop_price=round(stop_price, 2))

        elif order_type == "Stop Limit":
            if "notional" in common:
                st.error("Dollar-based orders not supported for Stop Limit orders. Use Shares.")
                return
            req = StopLimitOrderRequest(
                **common,
                stop_price=round(stop_price, 2),
                limit_price=round(limit_price, 2),
            )

        elif order_type == "Trailing Stop":
            if "notional" in common:
                st.error("Dollar-based orders not supported for Trailing Stop orders. Use Shares.")
                return
            trail_kwargs = {}
            if trail_percent:
                trail_kwargs["trail_percent"] = trail_percent
            elif trail_price:
                trail_kwargs["trail_price"] = trail_price
            req = TrailingStopOrderRequest(**common, **trail_kwargs)
        else:
            st.error(f"Unknown order type: {order_type}")
            return

        order = broker.trading_client.submit_order(req)
        st.success(
            f"✅ Order submitted! ID: `{order.id}` — "
            f"{side} {symbol} ({order_type})"
        )
        log.info(f"Discretionary order placed: {side} {symbol} id={order.id}")

    except Exception as e:
        st.error(f"❌ Order failed: {e}")
        log.error(f"Order submission error: {e}")


# ── Controls ────────────────────────────────────────────────────────────────

def _render_controls(broker, account_name, cfg):
    """Trading control buttons."""
    st.subheader("Trading Controls")

    st.warning(
        "⚠️ These actions execute immediately "
        "on the connected account."
    )

    col1, col2 = st.columns(2)

    with col1:
        if st.button("🔄 Cancel All Open Orders",
                      use_container_width=True):
            try:
                broker.cancel_all_orders()
                st.success("All open orders cancelled.")
            except Exception as e:
                st.error(f"Error: {e}")

    with col2:
        if st.button("📊 Refresh Account",
                      use_container_width=True):
            st.rerun()

    st.divider()

    st.subheader("Flatten Positions")
    st.caption("Close all positions in the selected account.")
    if st.button("🛑 Flatten All Positions",
                  type="secondary",
                  use_container_width=True):
        confirm = st.checkbox(
            "I confirm I want to close all positions")
        if confirm:
            try:
                broker.close_all_positions()
                st.success("All positions closed.")
            except Exception as e:
                st.error(f"Error: {e}")

    st.divider()
    st.subheader("Account Info")
    st.json({
        "account": account_name,
        "model_type": cfg.model_type,
        "data_mode": cfg.data_mode,
        "checkpoint": cfg.checkpoint,
        "paper": cfg.paper,
    })


# ── Ticker lists ────────────────────────────────────────────────────────────

DOW_28_TICKERS = [
    "AAPL", "AMGN", "AXP", "BA", "CAT", "CRM", "CSCO", "CVX",
    "DIS", "GS", "HD", "HON", "IBM", "INTC", "JNJ", "JPM",
    "KO", "MCD", "MMM", "MRK", "MSFT", "NKE", "PG", "TRV",
    "UNH", "V", "VZ", "WMT",
]

DOW_29_TICKERS = [
    "AAPL", "AMGN", "AMZN", "AXP", "BA", "CAT", "CRM", "CSCO",
    "CVX", "DIS", "GS", "HD", "HON", "IBM", "INTC", "JNJ",
    "JPM", "KO", "MCD", "MMM", "MRK", "MSFT", "NKE", "PG",
    "TRV", "UNH", "V", "VZ", "WMT",
]

TICKER_MAP = {"DOW_28": DOW_28_TICKERS, "DOW_29": DOW_29_TICKERS}


def _get_tickers(cfg):
    return TICKER_MAP.get(cfg.tickers, DOW_28_TICKERS)


def _load_adapter(cfg):
    """Create and load the right adapter for an account config."""
    if cfg.model_type == "elegantrl":
        from strategies.rl.elegantrl_adapter import (
            ElegantRLAdapter,
        )
        adapter = ElegantRLAdapter()
        adapter.load_model(
            checkpoint_path=cfg.checkpoint,
            vec_normalize_path=(
                cfg.vec_normalize if cfg.vec_normalize else None
            ),
        )
    elif cfg.model_type == "ensemble":
        from strategies.rl.ensemble_adapter import (
            EnsembleAdapter,
        )
        adapter = EnsembleAdapter(
            regime_weights=cfg.regime_weights or None,
            regime_mode=cfg.regime_mode,
        )
        adapter.load_models(
            checkpoint_paths=[m.checkpoint for m in cfg.models],
            vec_normalize_paths=[
                m.vec_normalize or None for m in cfg.models
            ],
            model_labels=[m.label for m in cfg.models],
        )
    elif cfg.model_type == "finrl":
        from strategies.rl.finrl_adapter import FinRLAdapter
        adapter = FinRLAdapter()
        adapter.load_model(checkpoint_path=cfg.checkpoint)
    else:
        raise ValueError(f"Unknown model_type: {cfg.model_type}")
    return adapter


# ── RL Trade tab ────────────────────────────────────────────────────────────

def _render_rl_trade(broker, account_name, cfg) -> None:
    """RL model inference → review signals → manual execution."""
    st.subheader("🤖 RL Model Trading")

    tickers = _get_tickers(cfg)

    if cfg.model_type == "ensemble":
        model_names = ", ".join(m.label for m in cfg.models)
        st.markdown(
            f"**Mode**: `ensemble` · "
            f"**Models**: {model_names} · "
            f"**Regime**: `{cfg.regime_mode}` · "
            f"**Tickers**: {len(tickers)}"
        )
    else:
        st.markdown(
            f"**Model**: `{cfg.model_type}` · "
            f"**Data**: `{cfg.data_mode}` · "
            f"**Tickers**: {len(tickers)} · "
            f"**Checkpoint**: `{cfg.checkpoint}`"
        )

    st.divider()

    # ── Step 1: Run inference ───────────────────────────────────────────
    st.markdown("### Step 1 — Run Inference")
    st.caption(
        "Fetch live market data, sync portfolio, "
        "and run the RL model to generate trade signals."
    )

    if st.button("🧠 Run Model Inference",
                  type="primary",
                  use_container_width=True,
                  key="rl_run_inference"):
        _run_inference(broker, cfg, tickers)

    # ── Step 2: Review signals ──────────────────────────────────────────
    result = st.session_state.get("rl_prediction_result")
    cycle = st.session_state.get("rl_cycle_data")

    if result is None:
        st.info(
            "Click **Run Model Inference** above to "
            "generate trade signals."
        )
        return

    st.divider()
    st.markdown("### Step 2 — Review Signals")

    # Summary metrics
    signals = result.signals
    buys = [s for s in signals if s.action > 0]
    sells = [s for s in signals if s.action < 0]
    holds = [s for s in signals if s.action == 0]

    mc = st.columns(6)
    mc[0].metric("Total Signals", len(signals))
    mc[1].metric("🟢 Buys", len(buys))
    mc[2].metric("🔴 Sells", len(sells))
    mc[3].metric("⚪ Holds", len(holds))
    mc[4].metric("Turbulence",
                 f"{result.turbulence:.2f}")
    mc[5].metric("Sell-All?",
                 "🚨 YES" if result.turbulence_sell_all
                 else "No")

    if result.turbulence_sell_all:
        st.error(
            "⚠️ Turbulence circuit breaker triggered — "
            "model recommends selling all positions."
        )

    # Ensemble details panel
    meta = result.metadata or {}
    if meta.get("adapter") == "ensemble":
        with st.expander("🔀 Ensemble Details", expanded=True):
            ec = st.columns(4)
            ec[0].metric("Regime", meta.get("regime", "?").upper())
            ec[1].metric("Models", meta.get("n_models", 0))
            ec[2].metric("Turb Lo", f"{meta.get('turb_threshold_lo', 0):.1f}")
            ec[3].metric("Turb Hi", f"{meta.get('turb_threshold_hi', 0):.1f}")

            # Per-model weight + signal breakdown
            per_model = meta.get("per_model", {})
            if per_model:
                import pandas as pd
                rows = []
                for label, info in per_model.items():
                    rows.append({
                        "Model": label,
                        "Weight": f"{info['weight']:.0%}",
                        "Buys": info["n_buy"],
                        "Sells": info["n_sell"],
                        "Mean Action": f"{info['mean_action']:.4f}",
                    })
                st.dataframe(
                    pd.DataFrame(rows),
                    use_container_width=True,
                    hide_index=True,
                )

    # Portfolio context
    if cycle:
        pc = st.columns(3)
        metric_card(pc[0], "Cash",
                    cycle["cash"], fmt="${:,.2f}")
        metric_card(pc[1], "Total Assets",
                    cycle["total_asset"], fmt="${:,.2f}")
        metric_card(pc[2], "Positions",
                    cycle["num_positions"], fmt="{}")

    # Signals table
    active_signals = [s for s in signals if s.action != 0]
    if not active_signals:
        st.info("Model suggests no trades at this time.")
        return

    # ── Optional Kelly position sizing ──────────────────────────────────
    kelly_enabled = False
    kelly_scale = {}  # ticker → kelly shares
    with st.expander("⚙️ Kelly Position Sizing", expanded=False):
        kelly_enabled = st.toggle("Apply Kelly sizing", value=False,
                                  key="kelly_toggle")
        if kelly_enabled:
            from kelly_positioning.position_sizing_kelly import (
                EnhancedKellyPositionSizer, KellyConfig,
            )
            kc1, kc2 = st.columns(2)
            k_method = kc1.selectbox(
                "Method",
                ["classical", "bayesian", "empirical", "combinatorial"],
                index=2, key="kelly_method_trade",
            )
            k_frac = kc2.slider(
                "Fraction", 0.05, 1.0, 0.25, 0.05,
                key="kelly_frac_trade",
            )
            total_equity = cycle["total_asset"] if cycle else 100_000

            # Use backtest returns if available, else skip
            bt_returns = None
            if "bt_result" in st.session_state:
                bt = st.session_state["bt_result"]
                bt_returns = pd.Series(bt.daily_returns)

            if bt_returns is not None and len(bt_returns) > 30:
                sizer = EnhancedKellyPositionSizer(
                    KellyConfig(method=k_method, kelly_fraction=k_frac,
                                regime_adjust=True, detrend_returns=True)
                )
                kr = sizer.calculate_position_size(bt_returns)
                alloc_pct = kr.position_size
                st.caption(
                    f"Kelly alloc: **{alloc_pct:.2%}** of "
                    f"${total_equity:,.0f} = "
                    f"**${total_equity * alloc_pct:,.0f}** "
                    f"(regime: {kr.regime})"
                )
                # Distribute Kelly $ across signals weighted by confidence
                total_conf = sum(abs(s.confidence) for s in active_signals)
                if total_conf > 0:
                    kelly_budget = total_equity * alloc_pct
                    for s in active_signals:
                        weight = abs(s.confidence) / total_conf
                        price = broker.get_current_price(s.ticker)
                        if price and price > 0:
                            kelly_scale[s.ticker] = max(
                                1, int(kelly_budget * weight / price))
            else:
                st.warning(
                    "Run a backtest first — Kelly needs historical returns."
                )
                kelly_enabled = False

    sig_rows = []
    for s in sorted(active_signals,
                    key=lambda x: abs(x.action),
                    reverse=True):
        side = "BUY" if s.action > 0 else "SELL"
        # Try to get current price for est. value
        price = broker.get_current_price(s.ticker)
        model_shares = abs(s.action)
        shares = (kelly_scale.get(s.ticker, model_shares)
                 if kelly_enabled else model_shares)
        est_val = shares * price if price else None

        row = {
            "Ticker": s.ticker,
            "Side": f"{'🟢' if s.action > 0 else '🔴'} {side}",
            "Shares": shares,
            "Raw Action": round(s.raw_action, 4),
            "Confidence": round(s.confidence, 4),
            "Price": price,
            "Est. Value": est_val,
            "_select": True,
        }
        if kelly_enabled:
            row["Model Shares"] = model_shares
        sig_rows.append(row)

    df_sig = pd.DataFrame(sig_rows)

    col_cfg = {
        "Price": st.column_config.NumberColumn(
            format="$%.2f"),
        "Est. Value": st.column_config.NumberColumn(
            format="$%.2f"),
        "_select": st.column_config.CheckboxColumn(
            "Execute", default=True,
            help="Uncheck to skip this signal"),
    }

    disabled_cols = [
        "Ticker", "Side", "Shares",
        "Raw Action", "Confidence",
        "Price", "Est. Value",
    ]
    if kelly_enabled:
        disabled_cols.append("Model Shares")

    edited = st.data_editor(
        df_sig,
        width=0,
        hide_index=True,
        column_config=col_cfg,
        disabled=disabled_cols,
        key="rl_signal_editor",
    )

    # Estimated total cost
    selected = edited[edited["_select"]]
    total_est = selected["Est. Value"].dropna().sum()
    st.markdown(
        f"**Selected**: {len(selected)} signals · "
        f"**Est. Total Value**: `${total_est:,.2f}`"
    )

    # ── Step 3: Execute ─────────────────────────────────────────────────
    st.divider()
    st.markdown("### Step 3 — Execute Orders")

    col_exec, col_cancel = st.columns(2)

    with col_exec:
        if st.button(
            "🚀 Execute Selected Signals",
            type="primary",
            use_container_width=True,
            key="rl_execute_signals",
        ):
            _execute_selected(broker, edited, active_signals)

    with col_cancel:
        if st.button(
            "🗑️ Clear Signals",
            use_container_width=True,
            key="rl_clear_signals",
        ):
            for k in ("rl_prediction_result",
                       "rl_cycle_data"):
                st.session_state.pop(k, None)
            st.rerun()


def _run_inference(broker, cfg, tickers) -> None:
    """Fetch data + run model prediction, store in session."""
    from strategies.rl.trade_loop import (
        RLTradeLoop, INDICATORS,
    )

    suffix = cfg.env_suffix
    api_key = os.environ.get(f"ALPACA_API_KEY_{suffix}", "")
    api_secret = os.environ.get(
        f"ALPACA_API_SECRET_{suffix}", "")

    with st.spinner("Loading model..."):
        adapter = _load_adapter(cfg)

    with st.spinner("Fetching market data & running inference..."):
        loop = RLTradeLoop(
            adapter=adapter,
            broker=broker,
            tickers=tickers,
            tech_indicators=INDICATORS,
            api_key=api_key,
            api_secret=api_secret,
            data_mode=cfg.data_mode,
            cancel_open_on_start=False,
        )

        try:
            prices, tech, turb = loop._fetch_data()
            cash, shares = loop._sync_portfolio()

            result = adapter.predict(
                cash=cash,
                shares=shares,
                close_prices=prices,
                tech_features=tech,
                tickers=tickers,
                turbulence=turb,
            )

            total_asset = cash + float(
                np.dot(prices, shares))

            st.session_state["rl_prediction_result"] = result
            st.session_state["rl_cycle_data"] = {
                "cash": cash,
                "total_asset": total_asset,
                "num_positions": int((shares > 0).sum()),
                "prices": prices,
                "shares": shares,
                "turbulence": turb,
            }

            n_buys = sum(
                1 for s in result.signals if s.action > 0)
            n_sells = sum(
                1 for s in result.signals if s.action < 0)
            st.success(
                f"✅ Inference complete — "
                f"{n_buys} buys, {n_sells} sells, "
                f"turbulence={turb:.2f}"
            )

        except Exception as e:
            st.error(f"❌ Inference failed: {e}")
            import traceback
            st.code(traceback.format_exc())


def _execute_selected(broker, edited_df, signals) -> None:
    """Execute selected signals via broker."""
    from broker_framework.broker_interface import OrderSide
    from rl_web_frontend.trade_journal import (
        TradeEntry, JournalBatch, save_batch,
    )
    import uuid

    selected = edited_df[edited_df["_select"]]
    if selected.empty:
        st.warning("No signals selected for execution.")
        return

    # Gather context for journal
    pred = st.session_state.get("rl_prediction_result")
    cycle = st.session_state.get("rl_cycle_data")
    turb = cycle["turbulence"] if cycle else 0.0
    turb_sell = pred.turbulence_sell_all if pred else False
    acct_name = st.session_state.get("trading_account", "")
    batch_id = uuid.uuid4().hex[:12]
    journal_entries: list[TradeEntry] = []

    placed = 0
    failed = 0

    # Sells first (free cash), then buys
    sell_rows = selected[
        selected["Side"].str.contains("SELL")]
    buy_rows = selected[
        selected["Side"].str.contains("BUY")]

    progress = st.progress(0)
    status = st.empty()
    total = len(sell_rows) + len(buy_rows)
    done = 0

    def _place_and_log(row, side_enum, side_str):
        ticker = row["Ticker"]
        qty = int(row["Shares"])
        status.markdown(f"{side_str}ing {qty} {ticker}...")
        oid = broker.place_order(
            symbol=ticker, qty=qty, side=side_enum)
        journal_entries.append(TradeEntry(
            order_id=oid,
            ticker=ticker,
            side=side_str.upper(),
            shares=qty,
            signal_price=row.get("Price"),
            raw_action=row.get("Raw Action", 0),
            confidence=row.get("Confidence", 0),
            model_shares=row.get("Model Shares"),
            turbulence=turb,
            account=acct_name,
        ))
        return oid is not None

    for _, row in sell_rows.iterrows():
        ok = _place_and_log(row, OrderSide.SELL, "Sell")
        placed += ok
        failed += (not ok)
        done += 1
        progress.progress(done / total if total else 1.0)

    for _, row in buy_rows.iterrows():
        ok = _place_and_log(row, OrderSide.BUY, "Buy")
        placed += ok
        failed += (not ok)
        done += 1
        progress.progress(done / total if total else 1.0)

    progress.empty()
    status.empty()

    if placed:
        st.success(
            f"✅ {placed} order(s) placed successfully.")
    if failed:
        st.error(f"❌ {failed} order(s) failed.")

    # Persist signal metadata to trade journal
    if journal_entries:
        try:
            save_batch(JournalBatch(
                batch_id=batch_id,
                account=acct_name,
                timestamp=journal_entries[0].timestamp,
                turbulence=turb,
                turbulence_sell_all=turb_sell,
                entries=journal_entries,
            ))
            st.caption("📓 Trade journal updated.")
        except Exception as exc:
            log.warning("Journal save failed: %s", exc)

    # Clear signals after execution
    for k in ("rl_prediction_result", "rl_cycle_data"):
        st.session_state.pop(k, None)


# ── Main render function ────────────────────────────────────────────────────

def render_trading():
    st.title("💹 RL Trading")

    mgr = get_account_manager()
    accounts = mgr.list_accounts()

    if not accounts:
        st.warning("No accounts configured.")
        return

    # ── Account selector ────────────────────────────────────────────────
    selected = st.sidebar.selectbox("Account", accounts, key="trading_account")
    cfg = mgr.get_config(selected)

    st.sidebar.markdown(f"""
    **Model**: `{cfg.model_type}`  
    **Mode**: `{cfg.data_mode}`  
    **Paper**: {'✅' if cfg.paper else '⚠️ LIVE'}
    """)

    # ── Connection status ───────────────────────────────────────────────
    try:
        broker = mgr.get_broker(selected)
        acct = broker.get_account_info()
    except Exception as e:
        st.error(f"Cannot connect to {selected}: {e}")
        return

    # Account summary
    cols = st.columns(4)
    metric_card(cols[0], "Equity", float(acct.equity), fmt="${:,.2f}")
    metric_card(cols[1], "Cash", float(acct.cash), fmt="${:,.2f}")
    metric_card(cols[2], "Buying Power", float(acct.buying_power), fmt="${:,.2f}")
    metric_card(cols[3], "Day P&L",
                float(acct.equity) - float(acct.last_equity),
                fmt="${:+,.2f}")

    st.divider()

    # ── Tabs ────────────────────────────────────────────────────────────
    tab_positions, tab_orders, tab_trade, tab_rl, tab_ctrls = st.tabs(
        ["💼 Positions", "📊 Orders", "📝 Trade",
         "🤖 RL Trade", "⚙️ Controls"]
    )

    with tab_positions:
        st.session_state["trading_positions_broker"] = broker
        _positions_fragment()

    with tab_orders:
        st.session_state["trading_orders_broker"] = broker
        _orders_fragment()

    with tab_trade:
        _render_trade_panel(broker)

    with tab_rl:
        _render_rl_trade(broker, selected, cfg)

    with tab_ctrls:
        _render_controls(broker, selected, cfg)
