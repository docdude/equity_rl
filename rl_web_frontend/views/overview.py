"""Overview page — account summaries, positions, orders, model status."""
from __future__ import annotations

import streamlit as st
import pandas as pd
import logging
from datetime import datetime
from pathlib import Path

from rl_web_frontend.app_utils import get_account_manager, metric_card

log = logging.getLogger(__name__)


# ── Status helpers ──────────────────────────────────────────────────────────

def _status_emoji(status: str) -> str:
    return {
        "SUBMITTED": "🔵", "ACCEPTED": "🟢", "FILLED": "✅",
        "CANCELLED": "🚫", "CANCELED": "🚫", "REJECTED": "❌",
        "EXPIRED": "⏰", "PENDING": "⏳", "PARTIAL": "⚡",
    }.get(status.upper(), "❓")


# ── Positions fragment (live-updating) ───────────────────────────────────────

@st.fragment(run_every=5)
def _positions_fragment() -> None:
    """Auto-refreshing positions table (every 5s).

    Reads broker from session_state so the fragment is self-contained.
    """
    broker = st.session_state.get("ov_positions_broker")
    if broker is None:
        st.warning("Broker not available")
        return

    # Live indicator
    c_status, c_ts = st.columns([1, 3])
    c_status.markdown("🟢 **Live**")
    c_ts.caption(
        f"Last update: {datetime.now().strftime('%H:%M:%S')}"
    )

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
        qty = float(pos.qty)
        current_price = float(pos.current_price)
        avg_entry = float(pos.avg_entry_price)
        market_value = float(pos.market_value)
        cost_basis = float(pos.cost_basis)
        total_pl = float(pos.unrealized_pl)
        total_pl_pct = float(pos.unrealized_plpc) * 100
        today_pl = float(pos.unrealized_intraday_pl)
        today_pl_pct = float(
            pos.unrealized_intraday_plpc
        ) * 100

        rows.append({
            "Asset": pos.symbol,
            "Price": current_price,
            "Qty": qty,
            "Side": str(pos.side).capitalize(),
            "Market Value": market_value,
            "Avg Entry": avg_entry,
            "Cost Basis": cost_basis,
            "Today's P/L (%)": today_pl_pct,
            "Today's P/L ($)": today_pl,
            "Total P/L (%)": total_pl_pct,
            "Total P/L ($)": total_pl,
        })

    df = pd.DataFrame(rows)

    column_config = {
        "Price": st.column_config.NumberColumn(
            format="$%.2f"),
        "Qty": st.column_config.NumberColumn(
            format="%.4g"),
        "Market Value": st.column_config.NumberColumn(
            format="$%.2f"),
        "Avg Entry": st.column_config.NumberColumn(
            format="$%.2f"),
        "Cost Basis": st.column_config.NumberColumn(
            format="$%.2f"),
        "Today's P/L (%)": st.column_config.NumberColumn(
            format="%.2f%%"),
        "Today's P/L ($)": st.column_config.NumberColumn(
            format="$%.2f"),
        "Total P/L (%)": st.column_config.NumberColumn(
            format="%.2f%%"),
        "Total P/L ($)": st.column_config.NumberColumn(
            format="$%.2f"),
    }

    st.dataframe(
        df, width='stretch', hide_index=True,
        column_config=column_config,
    )

    # Summary row
    c1, c2, c3, c4 = st.columns(4)
    metric_card(
        c1, "Total Market Value",
        df["Market Value"].sum(), fmt="${:,.2f}",
    )
    metric_card(
        c2, "Today's P/L",
        df["Today's P/L ($)"].sum(), fmt="${:+,.2f}",
    )
    metric_card(
        c3, "Total Unrealized P/L",
        df["Total P/L ($)"].sum(), fmt="${:+,.2f}",
    )
    metric_card(c4, "Positions", len(df), fmt="{}")


# ── Orders table ────────────────────────────────────────────────────────────

def _render_orders_table(broker) -> None:
    """Render orders table matching Alpaca UI layout with detail drill-down."""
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
        "Filter by status", all_statuses,
        default=[], key="ov_order_status_filter",
    )

    filtered = orders
    if status_filter:
        filtered = [o for o in orders if o.status.value.upper() in status_filter]

    if not filtered:
        st.info("No orders match the selected filters")
        return

    st.caption(f"Showing {len(filtered)} of {len(orders)} orders")

    # Build table rows
    rows = []
    for o in filtered:
        def _fmt_ts(ts):
            if ts is None:
                return None
            return ts

        rows.append({
            "Asset": o.symbol,
            "Order Type": o.order_type.value,
            "Side": o.side.value.upper(),
            "Qty": o.qty,
            "Filled Qty": o.filled_qty,
            "Avg. Fill Price": o.avg_fill_price,
            "Status": f"{_status_emoji(o.status.value)} {o.status.value.upper()}",
            "Source": o.order_class or "simple",
            "Submitted At": _fmt_ts(o.submitted_at),
            "Filled At": _fmt_ts(o.filled_at),
            "Expires At": _fmt_ts(o.expires_at),
            "_order_id": o.order_id,
        })

    df = pd.DataFrame(rows)
    display_cols = [c for c in df.columns if not c.startswith("_")]

    column_config = {
        "Avg. Fill Price": st.column_config.NumberColumn(format="$%.2f"),
        "Qty": st.column_config.NumberColumn(format="%d"),
        "Filled Qty": st.column_config.NumberColumn(format="%d"),
        "Submitted At": st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm:ss"),
        "Filled At": st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm:ss"),
        "Expires At": st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm:ss"),
    }

    event = st.dataframe(
        df[display_cols], width='stretch', hide_index=True,
        column_config=column_config,
        on_select="rerun", selection_mode="single-row",
        key="ov_orders_table",
    )

    # Drill-down on row click
    if event and hasattr(event, "selection") and event.selection.rows:
        sel_idx = event.selection.rows[0]
        order_id = rows[sel_idx]["_order_id"]
        # Find the full BrokerOrder object
        sel_order = next((o for o in filtered if o.order_id == order_id), None)
        if sel_order:
            _render_order_detail(sel_order)
    else:
        st.caption("💡 Click any row to view full order details")


def _render_order_detail(o) -> None:
    """Render inline order detail panel for a selected BrokerOrder."""
    st.markdown("---")
    st.markdown(f"### 📄 Order Detail — {o.symbol}")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("#### Order Information")
        st.markdown(f"""
**Order ID:** `{o.order_id}`  
**Status:** {_status_emoji(o.status.value)} {o.status.value.upper()}  
**Symbol:** {o.symbol}  
**Side:** {o.side.value.upper()}  
**Order Type:** {o.order_type.value}  
**Order Class:** {o.order_class or 'simple'}  
**Quantity:** {o.qty}  
**Filled Qty:** {o.filled_qty}  
**Avg Fill Price:** ${o.avg_fill_price or 0:.2f}  
**Limit Price:** ${o.limit_price or 0:.2f}  
**Stop Price:** ${o.stop_price or 0:.2f}  
**Time In Force:** {o.time_in_force}  
**Extended Hours:** {'Yes' if o.extended_hours else 'No'}  
        """)

    def _fmt(ts):
        if ts is None:
            return "—"
        try:
            return ts.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        except Exception:
            return str(ts)

    with c2:
        st.markdown("#### Lifecycle")
        st.markdown(f"""
**Created At:** {_fmt(o.created_at)}  
**Submitted At:** {_fmt(o.submitted_at)}  
**Filled At:** {_fmt(o.filled_at)}  
**Canceled At:** {_fmt(o.canceled_at)}  
**Expired At:** {_fmt(o.expired_at)}  
**Failed At:** {_fmt(o.failed_at)}  
**Replaced At:** {_fmt(o.replaced_at)}  
**Expires At:** {_fmt(o.expires_at)}  
        """)

        if o.replaces or o.replaced_by:
            st.markdown("#### Linkages")
            st.markdown(f"""
**Replaces:** {o.replaces or '—'}  
**Replaced By:** {o.replaced_by or '—'}  
            """)


# ── Main render function ────────────────────────────────────────────────────

def render_overview():
    st.title("🏠 RL Trading Overview")

    mgr = get_account_manager()
    account_names = mgr.list_accounts()

    if not account_names:
        st.warning("No RL accounts configured. Add accounts to `config/rl_accounts.yaml`.")
        return

    # ── Account summary metrics ─────────────────────────────────────────
    infos = mgr.get_all_account_info()
    connected = [i for i in infos if i.get("equity") is not None]
    total_equity = sum(i["equity"] for i in connected) if connected else None

    total_buying_power = sum(i["buying_power"] for i in connected) if connected else None
    daily_pnl = (
        sum(i["equity"] - i["last_equity"] for i in connected if i.get("last_equity") is not None)
        if connected else None
    )

    cols = st.columns(5)
    metric_card(cols[0], "Total Accounts", len(account_names), fmt="{}")
    metric_card(cols[1], "Total Equity", total_equity, fmt="${:,.2f}")
    metric_card(cols[2], "Total Cash",
        sum(i["cash"] for i in connected) if connected else None,
        fmt="${:,.2f}",
    )
    metric_card(cols[3], "Buying Power", total_buying_power, fmt="${:,.2f}")
    if daily_pnl is not None:
        sign = "+" if daily_pnl >= 0 else ""
        color = "green" if daily_pnl >= 0 else "red"
        cols[4].markdown(f"**Daily P&L**")
        cols[4].markdown(f":{color}[{sign}${daily_pnl:,.2f}]")
    else:
        metric_card(cols[4], "Daily P&L", None, fmt="${:,.2f}")

    st.divider()

    # ── Main tabs ───────────────────────────────────────────────────────
    tab_accounts, tab_positions, tab_orders, tab_checkpoints = st.tabs(
        ["📋 Accounts", "💼 Positions", "📊 Orders", "🗂️ Checkpoints"]
    )

    # ── Accounts tab ────────────────────────────────────────────────────
    with tab_accounts:
        for info in infos:
            name = info["name"]
            cfg = mgr.get_config(name)

            with st.expander(
                f"{'🟢' if info.get('equity') else '🔴'} {name}",
                expanded=True,
            ):
                c1, c2, c3, c4, c5 = st.columns(5)

                if info.get("equity") is not None:
                    metric_card(c1, "Equity", info["equity"], fmt="${:,.2f}")
                    metric_card(c2, "Cash", info["cash"], fmt="${:,.2f}")
                    metric_card(c3, "Buying Power", info["buying_power"], fmt="${:,.2f}")
                    acct_pnl = (
                        info["equity"] - info["last_equity"]
                        if info.get("last_equity") is not None else None
                    )
                    if acct_pnl is not None:
                        s = "+" if acct_pnl >= 0 else ""
                        clr = "green" if acct_pnl >= 0 else "red"
                        c4.markdown("**Daily P&L**")
                        c4.markdown(f":{clr}[{s}${acct_pnl:,.2f}]")
                    else:
                        metric_card(c4, "Daily P&L", None, fmt="${:,.2f}")
                else:
                    c1.warning(f"Not connected: {info.get('error', 'missing credentials')}")

                c5.markdown(f"""
                **Model**: `{cfg.model_type}`  
                **Mode**: `{cfg.data_mode}`  
                **Paper**: {'✅' if cfg.paper else '❌ LIVE'}  
                """)
                st.caption(cfg.description)
                st.caption(f"Checkpoint: `{cfg.checkpoint}`")

    # ── Positions tab (live-updating fragment) ──────────────────────────
    with tab_positions:
        if not connected:
            st.warning("No connected accounts to show positions for.")
        else:
            selected_acct = st.selectbox(
                "Account", [i["name"] for i in connected],
                key="ov_positions_account",
            )
            try:
                broker = mgr.get_broker(selected_acct)
                # Store in session_state for fragment access
                st.session_state["ov_positions_broker"] = broker
                _positions_fragment()
            except Exception as e:
                st.error(
                    f"Cannot connect to {selected_acct}: {e}"
                )

    # ── Orders tab ──────────────────────────────────────────────────────
    with tab_orders:
        if not connected:
            st.warning("No connected accounts to show orders for.")
        else:
            selected_acct = st.selectbox(
                "Account", [i["name"] for i in connected],
                key="ov_orders_account",
            )
            try:
                broker = mgr.get_broker(selected_acct)
                _render_orders_table(broker)
            except Exception as e:
                st.error(f"Cannot connect to {selected_acct}: {e}")

    # ── Checkpoints tab ─────────────────────────────────────────────────
    with tab_checkpoints:
        rl_dir = Path("rl_models")
        if rl_dir.exists():
            pt_files = sorted(rl_dir.rglob("*actor_state*.pt"))
            if pt_files:
                rows = []
                for p in pt_files:
                    stat = p.stat()
                    rows.append({
                        "File": str(p.relative_to(rl_dir)),
                        "Size (KB)": f"{stat.st_size / 1024:.1f}",
                        "Modified": pd.Timestamp(stat.st_mtime, unit="s").strftime(
                            "%Y-%m-%d %H:%M"
                        ),
                    })
                st.dataframe(pd.DataFrame(rows), width='stretch', hide_index=True)
            else:
                st.info("No .pt files found in rl_models/")
        else:
            st.info("rl_models/ directory not found")
