#!/usr/bin/env python3
"""
RL Trading Dashboard — Streamlit App Entry Point

Separate app for RL model trading, backtesting, and analytics.
Manages multiple Alpaca accounts (one per RL model).
"""

import streamlit as st
import sys
import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from this directory (rl_web_frontend/.env)
load_dotenv(Path(__file__).parent / ".env")

# Add parent directory to Python path for imports
parent_dir = Path(__file__).parent.parent
sys.path.insert(0, str(parent_dir))

# Cloudflare Access integration
try:
    sys.path.insert(0, str(parent_dir / "web_frontend"))
    from cloudflare_auth import (
        show_user_info,
        require_authentication,
        is_admin_user,
        show_admin_status,
    )
    CLOUDFLARE_AVAILABLE = True
except ImportError:
    CLOUDFLARE_AVAILABLE = False

# Page modules
from views.overview import render_overview
from views.backtest import render_backtest
from views.trading import render_trading
from views.performance import render_performance
from views.risk_analysis import render_risk_analysis
from views.model_management import render_model_management
from views.analytics import render_analytics


def main():
    st.set_page_config(
        page_title="RL Trading Dashboard",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Auth
    skip_auth = os.getenv("STREAMLIT_BYPASS_AUTH", "false").lower() == "true"
    if CLOUDFLARE_AVAILABLE and not skip_auth:
        require_authentication()
        show_user_info()
        show_admin_status()
    elif skip_auth:
        st.sidebar.info("🔓 Auth bypassed (local dev)")

    # Sidebar navigation
    st.sidebar.title("🤖 RL Trading Dashboard")

    # Handle deferred navigation from Go-to-Backtest buttons
    _nav_redirect = st.query_params.get("nav")
    if _nav_redirect == "backtest":
        st.query_params.clear()
        st.session_state["rl_navigation"] = "📊 Backtest"

    _pages = [
        "🏠 Overview",
        "📊 Backtest",
        "💹 Trading",
        "📈 Performance",
        "🛡️ Risk Analysis",
        "📊 Analytics",
        "⚙️ Model Management",
    ]

    page = st.sidebar.selectbox(
        "Navigate to:",
        _pages,
        key="rl_navigation",
    )

    # Route
    if page == "🏠 Overview":
        render_overview()
    elif page == "📊 Backtest":
        render_backtest()
    elif page == "💹 Trading":
        render_trading()
    elif page == "📈 Performance":
        render_performance()
    elif page == "🛡️ Risk Analysis":
        render_risk_analysis()
    elif page == "📊 Analytics":
        render_analytics()
    elif page == "⚙️ Model Management":
        render_model_management()


if __name__ == "__main__":
    main()
