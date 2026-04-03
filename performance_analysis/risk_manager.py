# risk_manager.py - Advanced Risk Management Tools for ML Trading System
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict
from dataclasses import dataclass

# Import universal utilities
try:
    from performance_analysis.data_utils import (
        format_run_name,
        load_bt_run_data,
        list_backtests,
        list_all_backtests
    )
    USE_DATA_UTILS = True
except ImportError:
    USE_DATA_UTILS = False
    # Fallback if data_utils not available
    def format_run_name(run_path):
        """Fallback formatter"""
        return run_path.name
    
    def load_bt_run_data(run_path):
        """Fallback loader"""
        return {}
    
    def list_backtests(results_dir):
        """Fallback lister"""
        return []
    
    def list_all_backtests():
        """Fallback all lister"""
        return []


@dataclass
class RiskMetrics:
    """Container for risk metrics"""
    var_95: float
    var_99: float
    cvar_95: float
    cvar_99: float
    max_drawdown: float
    current_drawdown: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    kelly_fraction: float
    optimal_leverage: float
    correlation_to_market: float


class PositionSizer:
    """Advanced position sizing algorithms"""
    
    @staticmethod
    def kelly_criterion(win_prob: float, win_loss_ratio: float,
                        kelly_fraction: float = 0.25) -> float:
        """Calculate Kelly Criterion position size"""
        if win_loss_ratio <= 0:
            return 0.0
        kelly = (win_prob * win_loss_ratio - (1 - win_prob)) / win_loss_ratio
        # Cap at 100% with safety fraction
        return max(0, min(kelly * kelly_fraction, 1.0))
    
    @staticmethod
    def fixed_fractional(equity: float, risk_per_trade: float,
                         stop_loss: float) -> float:
        """Fixed fractional position sizing"""
        if stop_loss <= 0:
            return 0
        position_size = (equity * risk_per_trade) / stop_loss
        return position_size
    
    @staticmethod
    def volatility_based(equity: float, target_risk: float,
                         atr: float, atr_multiplier: float = 2.0) -> float:
        """Position size based on volatility (ATR)"""
        if atr <= 0:
            return 0
        stop_distance = atr * atr_multiplier
        position_size = (equity * target_risk) / stop_distance
        return position_size
    
    @staticmethod
    def optimal_f(returns: pd.Series, initial_capital: float = 10000) -> float:
        """Calculate Optimal f (Ralph Vince method)"""
        if len(returns) == 0:
            return 0.0
        
        # Grid search for optimal f
        f_values = np.linspace(0.01, 0.99, 100)
        twrs = []
        
        for f in f_values:
            equity = initial_capital
            for ret in returns:
                if ret < 0:
                    equity *= (1 + f * (ret / abs(returns.min())))
                else:
                    equity *= (1 + f * ret)
                if equity <= 0:
                    break
            twrs.append(equity)
        
        optimal_idx = np.argmax(twrs)
        return f_values[optimal_idx]


def calculate_risk_metrics(returns: pd.Series, benchmark: pd.Series = None,
                           risk_free_rate: float = 0.02) -> RiskMetrics:
    """Calculate comprehensive risk metrics"""
    
    if len(returns) == 0:
        # Return default metrics if no data
        return RiskMetrics(
            var_95=0, var_99=0, cvar_95=0, cvar_99=0,
            max_drawdown=0, current_drawdown=0,
            sharpe_ratio=0, sortino_ratio=0, calmar_ratio=0,
            kelly_fraction=0, optimal_leverage=0, correlation_to_market=0
        )
    
    # VaR and CVaR
    var_95 = np.percentile(returns, 5)
    var_99 = np.percentile(returns, 1)
    cvar_95 = (returns[returns <= var_95].mean()
               if (returns <= var_95).any() else 0)
    cvar_99 = (returns[returns <= var_99].mean()
               if (returns <= var_99).any() else 0)
    
    # Drawdown
    cumulative = (1 + returns).cumprod()
    running_max = cumulative.expanding().max()
    drawdown = (cumulative - running_max) / running_max
    max_drawdown = drawdown.min()
    current_drawdown = drawdown.iloc[-1]
    
    # Risk-adjusted returns
    returns_std = returns.std()
    if returns_std == 0:
        sharpe = 0
        sortino = 0
    else:
        excess_return = returns.mean() - risk_free_rate/252
        sharpe = excess_return / returns_std * np.sqrt(252)
        
        downside_returns = returns[returns < 0]
        downside_std = (downside_returns.std()
                        if len(downside_returns) > 0 else 1)
        sortino = excess_return / downside_std * np.sqrt(252)
    
    calmar = (returns.mean() * 252 / abs(max_drawdown)
              if max_drawdown != 0 else 0)
    
    # Kelly and optimal leverage
    win_rate = (returns > 0).mean()
    avg_win = returns[returns > 0].mean() if (returns > 0).any() else 0
    avg_loss = abs(returns[returns < 0].mean()) if (returns < 0).any() else 1
    
    win_loss_ratio = avg_win/avg_loss if avg_loss != 0 else 0
    kelly = PositionSizer.kelly_criterion(win_rate, win_loss_ratio)
    optimal_lev = PositionSizer.optimal_f(returns)
    
    # Market correlation
    corr_to_market = returns.corr(benchmark) if benchmark is not None else 0
    
    return RiskMetrics(
        var_95=var_95,
        var_99=var_99,
        cvar_95=cvar_95,
        cvar_99=cvar_99,
        max_drawdown=max_drawdown,
        current_drawdown=current_drawdown,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        calmar_ratio=calmar,
        kelly_fraction=kelly,
        optimal_leverage=optimal_lev,
        correlation_to_market=corr_to_market
    )


def render_risk_dashboard(
    returns: pd.Series = None,
    equity_curve: pd.Series = None,
    trades_df: pd.DataFrame = None,
    backtest_summary: Dict = None,
    benchmark: pd.Series = None,
    title: str = "⚠️ Risk Analysis Dashboard"
) -> None:
    """Render comprehensive risk management dashboard integrated with
    backtest data"""
    
    st.markdown(f"## {title}")
    
    # Handle data sources - prioritize what's available
    if returns is None and equity_curve is not None:
        # Calculate returns from equity curve
        returns = equity_curve.pct_change().dropna()
    elif returns is None and trades_df is not None:
        # Try to extract returns from trades if available
        if 'pnl' in trades_df.columns and 'date' in trades_df.columns:
            daily_pnl = trades_df.groupby('date')['pnl'].sum()
            # Simple approximation - this could be improved with actual equity curve
            returns = daily_pnl / 100000  # Assuming 100k portfolio
        else:
            st.warning("⚠️ Insufficient data for risk analysis. Need returns or equity curve data.")
            return
    elif returns is None:
        st.warning("⚠️ No return data available for risk analysis.")
        return
    
    # Calculate metrics
    metrics = calculate_risk_metrics(returns, benchmark)
    
    # Enhanced metrics display with context
    st.markdown("### 📊 **Risk Metrics Overview**")
    
    col1, col2, col3, col4, col5, col6 = st.columns(6)
    
    with col1:
        sharpe_color = "normal" if metrics.sharpe_ratio > 1 else "off"
        st.metric(
            "Sharpe Ratio", 
            f"{metrics.sharpe_ratio:.2f}",
            delta="Excellent" if metrics.sharpe_ratio > 2 else "Good" if metrics.sharpe_ratio > 1 else "Poor",
            help="Risk-adjusted return. >1 is good, >2 is excellent"
        )
    
    with col2:
        dd_color = "inverse" if abs(metrics.max_drawdown) > 0.2 else "normal"
        st.metric(
            "Max Drawdown", 
            f"{metrics.max_drawdown:.1%}",
            delta=f"Current: {metrics.current_drawdown:.1%}",
            help="Largest peak-to-trough decline. <10% is good, <20% acceptable"
        )
    
    with col3:
        st.metric(
            "VaR (95%)", 
            f"{metrics.var_95:.2%}",
            help="95% confidence worst daily loss"
        )
    
    with col4:
        st.metric(
            "CVaR (95%)", 
            f"{metrics.cvar_95:.2%}",
            help="Expected loss beyond VaR (tail risk)"
        )
    
    with col5:
        st.metric(
            "Sortino Ratio", 
            f"{metrics.sortino_ratio:.2f}",
            help="Risk-adjusted return (downside deviation only)"
        )
    
    with col6:
        st.metric(
            "Kelly %", 
            f"{metrics.kelly_fraction:.1%}",
            help="Optimal position size per Kelly Criterion"
        )
    
    # Risk level assessment
    risk_level = "LOW" if abs(metrics.max_drawdown) < 0.1 and metrics.sharpe_ratio > 1.5 else \
                "MODERATE" if abs(metrics.max_drawdown) < 0.2 and metrics.sharpe_ratio > 0.8 else \
                "HIGH"
    
    risk_color = {"LOW": "🟢", "MODERATE": "🟡", "HIGH": "🔴"}[risk_level]
    
    st.info(f"""
    **Risk Assessment:** {risk_color} **{risk_level} RISK**
    
    - **Sharpe Ratio:** {metrics.sharpe_ratio:.2f} ({'Excellent' if metrics.sharpe_ratio > 2 else 'Good' if metrics.sharpe_ratio > 1 else 'Needs Improvement'})
    - **Max Drawdown:** {metrics.max_drawdown:.1%} ({'Acceptable' if abs(metrics.max_drawdown) < 0.2 else 'Concerning'})
    - **Daily VaR:** {metrics.var_95:.2%} (1-in-20 worst day expectation)
    """)
    
    # Risk visualizations
    if len(returns) > 1:
        render_risk_charts(returns, equity_curve, metrics)
    
    # Position sizing calculator
    render_position_sizing_calculator(metrics, backtest_summary)
    
    # Risk recommendations
    render_risk_recommendations(metrics, backtest_summary)

def render_risk_charts(returns: pd.Series, equity_curve: pd.Series, metrics: RiskMetrics) -> None:
    """Render risk analysis charts"""
    
    st.markdown("### 📈 **Risk Analysis Charts**")
    
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            "Equity Curve & Drawdown", 
            "Returns Distribution",
            "Risk Profile Radar", 
            "Rolling Volatility"
        ),
        specs=[
            [{"secondary_y": True}, {"secondary_y": False}],
            [{"type": "polar"}, {"secondary_y": False}]
        ]
    )
    
    # 1. Equity curve and drawdown
    if equity_curve is not None:
        fig.add_trace(
            go.Scatter(
                x=equity_curve.index, 
                y=equity_curve, 
                name="Portfolio Value",
                line=dict(color="#1f77b4", width=2)
            ),
            row=1, col=1
        )
        
        # Calculate drawdown series
        running_max = equity_curve.expanding().max()
        dd = (equity_curve - running_max) / running_max * 100
        
        fig.add_trace(
            go.Scatter(
                x=dd.index, 
                y=dd, 
                name="Drawdown %",
                fill='tozeroy', 
                line=dict(color="red", width=1),
                yaxis="y2"
            ),
            row=1, col=1
        )
        
        fig.update_yaxes(title_text="Portfolio Value ($)", row=1, col=1, secondary_y=False)
        fig.update_yaxes(title_text="Drawdown (%)", row=1, col=1, secondary_y=True)
    
    # 2. Returns distribution with VaR/CVaR
    fig.add_trace(
        go.Histogram(
            x=returns * 100, 
            name="Daily Returns (%)", 
            nbinsx=30,
            marker_color="lightblue",
            opacity=0.7
        ),
        row=1, col=2
    )
    
    # Add VaR lines
    fig.add_vline(
        x=metrics.var_95 * 100, 
        line_dash="dash", 
        line_color="orange",
        annotation_text="VaR 95%", 
        row=1, col=2
    )
    fig.add_vline(
        x=metrics.cvar_95 * 100, 
        line_dash="dash", 
        line_color="red",
        annotation_text="CVaR 95%", 
        row=1, col=2
    )
    
    # 3. Risk profile radar chart
    categories = ['Sharpe', 'Sortino', 'Kelly%', 'Win Rate', 'Volatility']
    values = [
        min(abs(metrics.sharpe_ratio) / 3, 1),  # Normalize to 0-1
        min(abs(metrics.sortino_ratio) / 3, 1),
        metrics.kelly_fraction,
        (returns > 0).mean(),
        min(returns.std() * np.sqrt(252) / 0.5, 1)  # Volatility normalized
    ]
    
    fig.add_trace(
        go.Scatterpolar(
            r=values, 
            theta=categories, 
            fill='toself',
            name='Risk Profile',
            line=dict(color="#ff7f0e")
        ),
        row=2, col=1
    )
    
    # 4. Rolling volatility
    if len(returns) > 20:
        rolling_vol = returns.rolling(min(20, len(returns)//2)).std() * np.sqrt(252)
        fig.add_trace(
            go.Scatter(
                x=rolling_vol.index, 
                y=rolling_vol * 100,
                name="Rolling Volatility (%)", 
                line=dict(color="purple", width=2)
            ),
            row=2, col=2
        )
        
        fig.update_yaxes(title_text="Annualized Vol (%)", row=2, col=2)
    
    fig.update_layout(height=600, showlegend=True)
    st.plotly_chart(fig, use_container_width=True)

def render_position_sizing_calculator(metrics: RiskMetrics, backtest_summary: Dict = None) -> None:
    """Render interactive position sizing calculator"""
    
    st.markdown("### 💰 **Position Sizing Calculator**")
    
    # Get portfolio size from backtest if available
    default_portfolio = backtest_summary.get('start_value', 100000) if backtest_summary else 100000
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("**📊 Account Settings**")
        account_size = st.number_input(
            "Portfolio Size ($)", 
            value=int(default_portfolio), 
            step=1000,
            help="Total account value available for trading"
        )
        risk_per_trade = st.slider(
            "Risk per Trade (%)", 
            0.5, 5.0, 2.0, 0.1,
            help="Maximum % of portfolio to risk per trade"
        ) / 100
        
    with col2:
        st.markdown("**📈 Trade Settings**")
        entry_price = st.number_input(
            "Entry Price ($)", 
            value=100.0, 
            step=0.01,
            help="Expected entry price per share"
        )
        stop_loss = st.number_input(
            "Stop Loss Distance ($)", 
            value=2.0, 
            step=0.01,
            help="Distance from entry to stop loss"
        )
        current_atr = st.number_input(
            "Current ATR ($)", 
            value=1.5, 
            step=0.01,
            help="Average True Range for volatility-based sizing"
        )
        
    with col3:
        st.markdown("**🎯 Recommended Position Sizes**")
        
        # Calculate different position sizes
        if stop_loss > 0:
            fixed_size = PositionSizer.fixed_fractional(account_size, risk_per_trade, stop_loss)
            st.metric("Fixed Fractional", f"{fixed_size:,.0f} shares")
            
            fixed_dollar = fixed_size * entry_price
            st.caption(f"Total: ${fixed_dollar:,.0f} ({fixed_dollar/account_size:.1%} of portfolio)")
        
        if current_atr > 0:
            vol_size = PositionSizer.volatility_based(account_size, risk_per_trade, current_atr)
            st.metric("Volatility-Based", f"{vol_size:,.0f} shares") 
            
            vol_dollar = vol_size * entry_price
            st.caption(f"Total: ${vol_dollar:,.0f} ({vol_dollar/account_size:.1%} of portfolio)")
        
        if metrics.kelly_fraction > 0 and stop_loss > 0:
            kelly_size = account_size * metrics.kelly_fraction / stop_loss
            st.metric("Kelly Criterion", f"{kelly_size:,.0f} shares")
            
            kelly_dollar = kelly_size * entry_price  
            st.caption(f"Total: ${kelly_dollar:,.0f} ({kelly_dollar/account_size:.1%} of portfolio)")

def render_risk_recommendations(metrics: RiskMetrics, backtest_summary: Dict = None) -> None:
    """Render risk management recommendations"""
    
    st.markdown("### 🎯 **Risk Management Recommendations**")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**📋 Current Strategy Assessment**")
        
        recommendations = []
        
        # Sharpe ratio assessment
        if metrics.sharpe_ratio < 0.5:
            recommendations.append("🔴 **Low Sharpe Ratio:** Consider reducing position sizes or improving strategy selectivity")
        elif metrics.sharpe_ratio < 1.0:
            recommendations.append("🟡 **Moderate Sharpe:** Strategy shows promise, consider optimizing entry/exit criteria")
        else:
            recommendations.append("🟢 **Good Sharpe Ratio:** Strategy shows strong risk-adjusted returns")
        
        # Drawdown assessment  
        if abs(metrics.max_drawdown) > 0.25:
            recommendations.append("🔴 **High Drawdown:** Implement stricter stop losses or reduce leverage")
        elif abs(metrics.max_drawdown) > 0.15:
            recommendations.append("🟡 **Moderate Drawdown:** Monitor closely, consider position size limits")
        else:
            recommendations.append("🟢 **Controlled Drawdown:** Good risk management")
        
        # Kelly criterion assessment
        if metrics.kelly_fraction > 0.3:
            recommendations.append("🟡 **High Kelly %:** Strategy suggests high confidence, but consider position size caps for safety")
        elif metrics.kelly_fraction < 0.05:
            recommendations.append("🔴 **Low Kelly %:** Strategy may not have sufficient edge for current risk parameters")
        else:
            recommendations.append("🟢 **Balanced Kelly %:** Reasonable position sizing suggested")
        
        for rec in recommendations:
            st.markdown(rec)
    
    with col2:
        st.markdown("**🛡️ Risk Management Rules**")
        
        # Dynamic recommendations based on performance
        total_return = backtest_summary.get('total_return', 0) if backtest_summary else 0
        
        if total_return > 0.2:  # Strong performance
            st.success("""
            **Strong Performance Detected**
            - Maintain current strategy parameters
            - Consider gradual position size increases  
            - Monitor for overconfidence bias
            - Set profit-taking levels
            """)
        elif total_return < -0.1:  # Poor performance
            st.error("""
            **Underperformance Detected**
            - Reduce position sizes by 50%
            - Review and tighten entry criteria
            - Consider strategy pause/review
            - Implement stricter stop losses
            """)
        else:  # Moderate performance
            st.info("""
            **Standard Risk Management**
            - Risk 1-2% per trade maximum
            - Maintain stop losses at 2-3 ATR
            - Limit portfolio heat to 10%
            - Regular strategy review monthly
            """)
        
        # Position limits based on Kelly
        st.markdown("**📊 Recommended Limits**")
        safe_kelly = min(metrics.kelly_fraction * 0.5, 0.1)  # 50% of Kelly, max 10%
        st.write(f"• Max position size: {safe_kelly:.1%} of portfolio")
        st.write(f"• Portfolio heat limit: {min(safe_kelly * 5, 0.2):.1%}")
        st.write(f"• Daily loss limit: {metrics.var_95:.1%}")
        st.write(f"• Monthly review if DD > {abs(metrics.max_drawdown * 0.8):.1%}")


def _extract_risk_data_from_bt_run(bt_data: Dict) -> Dict:
    """Extract and transform bt_run_data into risk analysis format.
    
    This helper converts the centralized load_bt_run_data format into
    the format expected by risk analysis functions.
    
    Args:
        bt_data: Dictionary from load_bt_run_data()
        
    Returns:
        Dict with keys: returns, equity_curve, trades, positions, summary
    """
    risk_data = {}
    
    # Extract returns series
    if 'daily_returns_df' in bt_data and len(bt_data['daily_returns_df']) > 0:
        df = bt_data['daily_returns_df']
        if 'date' in df.columns and 'ret' in df.columns:
            df_copy = df.set_index('date') if df.index.name != 'date' else df
            risk_data['returns'] = df_copy['ret']
    
    # Extract equity curve
    if 'equity_df' in bt_data and len(bt_data['equity_df']) > 0:
        df = bt_data['equity_df']
        if 'date' in df.columns and 'equity' in df.columns:
            df_copy = df.set_index('date') if df.index.name != 'date' else df
            risk_data['equity_curve'] = df_copy['equity']
    
    # Extract trades (already DataFrame)
    if 'trades_df' in bt_data and len(bt_data['trades_df']) > 0:
        risk_data['trades'] = bt_data['trades_df']
    
    # Extract positions (already DataFrame)
    if 'positions_df' in bt_data and len(bt_data['positions_df']) > 0:
        risk_data['positions'] = bt_data['positions_df']
    
    # Extract summary
    if 'summary' in bt_data:
        risk_data['summary'] = bt_data['summary']
    
    return risk_data


def render_risk_dashboard_with_selector(
    results_dir: str = None,
    engine: str = None,
    selected_backtest_dir: str = None,
    show_all_engines: bool = False
) -> None:
    """Render risk dashboard with backtest run selector (supports both engines).
    
    Args:
        results_dir: Specific results directory path (e.g., "backtest/results/bt_runner").
                    Takes precedence over engine parameter.
        engine: Engine name ('bt_runner' or 'bt_threshold_sim'). 
                Used if results_dir not provided.
        selected_backtest_dir: Pre-selected backtest directory path
        show_all_engines: If True, show runs from all engines (for standalone use).
                         Default changed to False for context-aware usage.
    """
    from pathlib import Path
    
    # Priority: results_dir > engine > show_all_engines
    if results_dir:
        # Direct results directory provided (highest priority)
        available_runs = list_backtests(results_dir)
        engine_name = Path(results_dir).name
        selector_title = f"### 📂 Select Backtest Run ({engine_name})"
        no_results_msg = f"📊 No backtest results found in {results_dir}/"
    elif engine:
        # Engine name provided
        results_dir = f"backtest/results/{engine}"
        available_runs = list_backtests(results_dir)
        selector_title = f"### 📂 Select Backtest Run ({engine})"
        no_results_msg = f"📊 No {engine} results found in {results_dir}/"
    elif show_all_engines:
        # Show all engines (for standalone use)
        available_runs = list_all_backtests()
        selector_title = "### 📂 Select Backtest Run (All Engines)"
        no_results_msg = ("📊 No backtest results found in either "
                         "bt_runner or bt_threshold_sim directories.")
    else:
        # Default fallback to bt_runner
        results_dir = "backtest/results/bt_runner"
        available_runs = list_backtests(results_dir)
        selector_title = "### 📂 Select Backtest Run (bt_runner - default)"
        no_results_msg = "📊 No bt_runner results found in backtest/results/bt_runner/"
    
    if not available_runs:
        st.warning(no_results_msg)
        st.info("Run a backtest first to generate risk analysis data.")
        return
    
    # Backtest run selector
    st.markdown(selector_title)
    
    # Handle pre-selection
    if selected_backtest_dir:
        selected_path = Path(selected_backtest_dir)
        # Find matching index
        default_idx = next((i for i, run in enumerate(available_runs)
                           if str(run) == str(selected_path)), 0)
    else:
        default_idx = 0
    
    selected_path = st.selectbox(
        "Choose backtest run for risk analysis:",
        options=available_runs,
        index=default_idx,
        format_func=format_run_name,
        help="Select which backtest results to analyze for risk metrics"
    )
    
    # Load backtest data using centralized function
    st.info(f"📊 **Loaded data from**: {selected_path}")
    
    bt_data = load_bt_run_data(selected_path)
    
    if not bt_data:
        st.error("Failed to load backtest data")
        return
    
    # Transform data into risk analysis format
    risk_data = _extract_risk_data_from_bt_run(bt_data)
    
    # Extract data for risk analysis
    returns_data = risk_data.get('returns')
    equity_data = risk_data.get('equity_curve')
    trades_data = risk_data.get('trades')
    positions_data = risk_data.get('positions')
    summary_data = risk_data.get('summary', {})
    
    # Display data availability
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        returns_available = returns_data is not None and len(returns_data) > 0
        st.metric("Daily Returns", "✅ Available" if returns_available else "❌ Missing",
                 delta=f"{len(returns_data)} days" if returns_available else "0 days")
    
    with col2:
        equity_available = equity_data is not None and len(equity_data) > 0
        st.metric("Equity Curve", "✅ Available" if equity_available else "❌ Missing",
                 delta=f"{len(equity_data)} days" if equity_available else "0 days")
    
    with col3:
        trades_available = trades_data is not None and len(trades_data) > 0
        st.metric("Trades Data", "✅ Available" if trades_available else "❌ Missing",
                 delta=f"{len(trades_data)} trades" if trades_available else "0 trades")
    
    with col4:
        positions_available = positions_data is not None and len(positions_data) > 0
        st.metric("Positions Data", "✅ Available" if positions_available else "❌ Missing",
                 delta=f"{len(positions_data)} days" if positions_available else "0 days")
    
    # Render risk dashboard with real data
    if returns_available:
        render_risk_dashboard(
            returns=returns_data,
            equity_curve=equity_data,
            trades_df=trades_data,
            backtest_summary=summary_data,
            title=f"⚠️ Risk Analysis - {format_run_name(selected_path)}"
        )
        
        # Additional bt_runner specific analysis
        if trades_available:
            render_trades_analysis(trades_data, summary_data)
        
        if positions_available:
            render_positions_analysis(positions_data, summary_data)
    
    else:
        st.error("Cannot perform risk analysis without returns data")


def render_trades_analysis(trades_df: pd.DataFrame, summary: Dict) -> None:
    """Render detailed trades analysis from bt_runner data."""
    
    st.markdown("### 📈 **Trade-Level Analysis**")
    
    if trades_df is None or len(trades_df) == 0:
        st.info("No trades data available")
        return
    
    # Filter to completed trades (with PnL)
    completed_trades = trades_df[trades_df['pnl'].notna() & (trades_df['pnl'] != '')]
    
    if len(completed_trades) == 0:
        st.info("No completed trades with PnL data")
        return
    
    # Convert PnL to numeric
    completed_trades = completed_trades.copy()
    completed_trades['pnl'] = pd.to_numeric(completed_trades['pnl'], errors='coerce')
    completed_trades = completed_trades.dropna(subset=['pnl'])
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_trades = len(completed_trades)
        winning_trades = len(completed_trades[completed_trades['pnl'] > 0])
        win_rate = winning_trades / total_trades if total_trades > 0 else 0
        st.metric("Win Rate", f"{win_rate:.1%}", delta=f"{winning_trades}/{total_trades}")
    
    with col2:
        avg_win = completed_trades[completed_trades['pnl'] > 0]['pnl'].mean() if (completed_trades['pnl'] > 0).any() else 0
        st.metric("Avg Win", f"${avg_win:.2f}")
    
    with col3:
        avg_loss = completed_trades[completed_trades['pnl'] < 0]['pnl'].mean() if (completed_trades['pnl'] < 0).any() else 0
        st.metric("Avg Loss", f"${avg_loss:.2f}")
    
    with col4:
        profit_factor = abs(avg_win / avg_loss) if avg_loss != 0 else float('inf')
        st.metric("Profit Factor", f"{profit_factor:.2f}")
    
    # Trade distribution chart
    fig = go.Figure()
    
    fig.add_trace(go.Histogram(
        x=completed_trades['pnl'],
        nbinsx=20,
        name="Trade PnL Distribution",
        marker_color="lightblue",
        opacity=0.7
    ))
    
    fig.add_vline(x=0, line_dash="dash", line_color="black", annotation_text="Break-even")
    fig.add_vline(x=avg_win, line_dash="dot", line_color="green", annotation_text="Avg Win")
    fig.add_vline(x=avg_loss, line_dash="dot", line_color="red", annotation_text="Avg Loss")
    
    fig.update_layout(
        title="Trade PnL Distribution",
        xaxis_title="PnL ($)",
        yaxis_title="Number of Trades",
        height=400
    )
    
    st.plotly_chart(fig, use_container_width=True)


def render_positions_analysis(positions_df: pd.DataFrame, summary: Dict) -> None:
    """Render positions analysis from bt_runner data."""
    
    st.markdown("### 📊 **Position Utilization Analysis**")
    
    if positions_df is None or len(positions_df) == 0:
        st.info("No positions data available")
        return
    
    positions_df['date'] = pd.to_datetime(positions_df['date'])
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        max_positions = positions_df['open_positions'].max()
        st.metric("Max Positions", f"{max_positions}")
    
    with col2:
        avg_positions = positions_df['open_positions'].mean()
        st.metric("Avg Positions", f"{avg_positions:.1f}")
    
    with col3:
        utilization = positions_df[positions_df['open_positions'] > 0].shape[0] / len(positions_df)
        st.metric("Utilization", f"{utilization:.1%}", help="% of days with open positions")
    
    with col4:
        target_positions = summary.get('max_positions', 8)
        capacity_usage = max_positions / target_positions if target_positions > 0 else 0
        st.metric("Capacity Usage", f"{capacity_usage:.1%}", help="Max positions vs target")
    
    # Position count over time
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=positions_df['date'],
        y=positions_df['open_positions'],
        mode='lines+markers',
        name="Open Positions",
        line=dict(color="blue", width=2),
        marker=dict(size=4)
    ))
    
    fig.add_hline(
        y=target_positions, 
        line_dash="dash", 
        line_color="red",
        annotation_text=f"Target: {target_positions}"
    )
    
    fig.update_layout(
        title="Position Count Over Time",
        xaxis_title="Date",
        yaxis_title="Number of Open Positions",
        height=400
    )
    
    st.plotly_chart(fig, use_container_width=True)


# Backward compatibility alias
def render_bt_risk_manager_dashboard(
    selected_backtest_dir: str = None,
    results_dir: str = None
) -> None:
    """Legacy function name for backward compatibility.
    
    Use render_risk_dashboard_with_selector() for new code.
    
    Args:
        selected_backtest_dir: Pre-selected backtest directory path
        results_dir: Specific results directory to filter by (NEW)
    """
    if results_dir:
        # Context-aware mode: use provided results_dir
        render_risk_dashboard_with_selector(
            results_dir=results_dir,
            selected_backtest_dir=selected_backtest_dir,
            show_all_engines=False
        )
    else:
        # Legacy mode: default to bt_runner only
        render_risk_dashboard_with_selector(
            engine='bt_runner',
            selected_backtest_dir=selected_backtest_dir,
            show_all_engines=False
        )


if __name__ == "__main__":
    # Test with real backtest data from both engines
    st.set_page_config(
        page_title="Risk Management Dashboard",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.title("🛡️ Risk Management Dashboard - Multi-Engine Support")
    
    # Add engine selector in sidebar
    with st.sidebar:
        st.markdown("## ⚙️ Engine Selection")
        engine_mode = st.radio(
            "Select backtest engine:",
            options=["All Engines", "bt_runner", "bt_threshold_sim"],
            help="Choose which backtest engine results to analyze"
        )
    
    if engine_mode == "All Engines":
        render_risk_dashboard_with_selector(show_all_engines=True)
    else:
        render_risk_dashboard_with_selector(
            engine=engine_mode,
            show_all_engines=False
        )