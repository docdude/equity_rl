"""Shared helpers for RL web frontend pages."""
from __future__ import annotations

import streamlit as st
from pathlib import Path

from alpaca_trading.account_manager import AlpacaAccountManager

CONFIG_PATH = Path("config/rl_accounts.yaml")


@st.cache_resource
def get_account_manager() -> AlpacaAccountManager:
    """Singleton AlpacaAccountManager loaded from config."""
    return AlpacaAccountManager(config_path=CONFIG_PATH)


def metric_card(col, label, value, fmt="{:.2%}", help_txt=None):
    """Render a metric card (matches ML app pattern)."""
    with col:
        if value is None:
            vstr = "—"
        else:
            try:
                vstr = fmt.format(value)
            except (ValueError, TypeError):
                vstr = str(value)
        col.metric(label, vstr, help=help_txt)


# ═══════════════════════════════════════════════════════════════════════════
# Shared backtest-cache helpers (used by analytics, performance, risk views)
# ═══════════════════════════════════════════════════════════════════════════

def load_cached_backtest(label: str) -> bool:
    """Load a saved backtest from disk into session state."""
    from rl_web_frontend.backtest_cache import list_saved, load_backtest
    for item in list_saved():
        if item["label"] == label:
            data = load_backtest(item["path"])
            if data is None:
                return False
            st.session_state["bt_result"] = data["result"]
            st.session_state["bt_tickers"] = data["tickers"]
            st.session_state["bt_close_ary"] = data["close_ary"]
            st.session_state["bt_test_indices"] = data["test_indices"]
            st.session_state["bt_ckpt_name"] = data["label"]
            st.session_state["bt_cache_label"] = label
            return True
    return False


def restore_from_disk_if_needed():
    """If no backtest in session state, try loading the latest from disk."""
    if "bt_result" in st.session_state:
        return
    from rl_web_frontend.backtest_cache import find_latest
    data = find_latest()
    if data is None:
        return
    st.session_state["bt_result"] = data["result"]
    st.session_state["bt_tickers"] = data["tickers"]
    st.session_state["bt_close_ary"] = data["close_ary"]
    st.session_state["bt_test_indices"] = data["test_indices"]
    st.session_state["bt_ckpt_name"] = data["label"]
    st.session_state["bt_cache_label"] = data["label"]


def backtest_selector_sidebar(key_prefix: str = ""):
    """Render a sidebar selectbox for choosing among saved backtests.

    Call after restore_from_disk_if_needed().  Triggers st.rerun() when
    the user picks a different backtest.
    """
    from rl_web_frontend.backtest_cache import list_saved
    saved = list_saved()
    if saved:
        labels = [s["label"] for s in saved]
        current = st.session_state.get("bt_cache_label")
        default_idx = labels.index(current) if current in labels else 0

        chosen = st.sidebar.selectbox(
            "Backtest result",
            labels,
            index=default_idx,
            format_func=lambda l: next(
                (f"{l}  ({s['timestamp'][:10]})" for s in saved if s['label'] == l),
                l,
            ),
            key=f"{key_prefix}bt_selector",
        )
        if chosen != st.session_state.get("bt_cache_label"):
            load_cached_backtest(chosen)
            st.rerun()
    elif "bt_result" not in st.session_state:
        st.sidebar.caption("No saved backtests — run one first.")
