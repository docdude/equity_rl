#!/usr/bin/env python3
"""
Data Loading Utilities for Performance Analysis
Centralized functions for ticker data loading, date constraints, and filtering.
"""

import streamlit as st
import pandas as pd
from pathlib import Path
from typing import Optional, Tuple
from datetime import date
import yaml

# Import centralized date utilities
try:
    from backtest.utils.date_utils import (
        get_available_signal_date_range, 
        get_available_data_date_range
    )
    USE_DATE_UTILS = True
except ImportError:
    USE_DATE_UTILS = False


@st.cache_data
def load_real_ticker_data(ticker: str) -> Optional[pd.DataFrame]:
    """
    Load real ticker data from project files.
    
    Args:
        ticker: Stock symbol to load
        
    Returns:
        DataFrame with ticker data or None if not found
    """
    try:
        file_path = Path(f"data_raw/{ticker}.parquet")
        if not file_path.exists():
            return None
        
        df = pd.read_parquet(file_path)
        # Convert date column to datetime if needed
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
        
        # Sort by date
        df = df.sort_values('date').reset_index(drop=True)
        
        # Add ticker column if not present
        if 'ticker' not in df.columns:
            df['ticker'] = ticker
            
        return df
    except Exception as e:
        st.error(f"Error loading {ticker}: {e}")
        return None


def get_date_constraints_for_ticker(ticker: str, use_signals: bool = True) -> Tuple[Optional[date], Optional[date]]:
    """
    Get available date range for a ticker using date_utils.
    
    Args:
        ticker: Stock symbol
        use_signals: Whether to prioritize signal date range
        
    Returns:
        Tuple of (start_date, end_date) as date objects, or (None, None)
    """
    try:
        if use_signals and USE_DATE_UTILS:
            # Use date_utils functions - Check signal date range first
            signal_start, signal_end = get_available_signal_date_range()
            if signal_start is not None and signal_end is not None:
                return signal_start.date(), signal_end.date()
        
        if USE_DATE_UTILS:
            # Fall back to data date range using date_utils
            data_start, data_end = get_available_data_date_range()
            if data_start is not None and data_end is not None:
                return data_start.date(), data_end.date()
        
        # Final fallback: use data from ticker file directly
        ticker_data = load_real_ticker_data(ticker)
        if ticker_data is not None and len(ticker_data) > 0:
            min_date = ticker_data['date'].min().date()
            max_date = ticker_data['date'].max().date()
            return min_date, max_date
            
        return None, None
        
    except Exception as e:
        st.warning(f"Could not determine date range: {e}")
        return None, None


def filter_data_by_date_range(df: pd.DataFrame, start_date, end_date) -> pd.DataFrame:
    """
    Filter dataframe by date range.
    
    Args:
        df: DataFrame with 'date' column
        start_date: Start date for filtering
        end_date: End date for filtering
        
    Returns:
        Filtered DataFrame
    """
    if df is None or len(df) == 0:
        return df
    
    # Convert dates to pandas timestamps for comparison
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)
    
    # Filter data
    filtered_df = df[
        (df['date'] >= start_ts) & (df['date'] <= end_ts)
    ].copy()
    
    return filtered_df


def get_available_tickers(data_dir: str = "data_raw") -> list:
    """
    Get list of available tickers from data directory.
    
    Args:
        data_dir: Directory containing ticker parquet files
        
    Returns:
        List of available ticker symbols
    """
    data_path = Path(data_dir)
    available_tickers = []
    
    if data_path.exists():
        available_tickers = [
            f.stem for f in data_path.glob("*.parquet") 
            if f.is_file()
        ]
        available_tickers.sort()
    
    return available_tickers


def validate_ticker_data(ticker: str, start_date, end_date) -> dict:
    """
    Validate ticker data availability for given date range.
    
    Args:
        ticker: Stock symbol
        start_date: Start date
        end_date: End date
        
    Returns:
        Dictionary with validation results
    """
    result = {
        'valid': False,
        'ticker': ticker,
        'data_points': 0,
        'actual_start': None,
        'actual_end': None,
        'message': ''
    }
    
    try:
        # Load ticker data
        df = load_real_ticker_data(ticker)
        if df is None or len(df) == 0:
            result['message'] = f"No data available for {ticker}"
            return result
        
        # Filter by date range
        filtered_df = filter_data_by_date_range(df, start_date, end_date)
        
        if len(filtered_df) == 0:
            result['message'] = f"No data for {ticker} in selected date range"
            return result
        
        result['valid'] = True
        result['data_points'] = len(filtered_df)
        result['actual_start'] = filtered_df['date'].min().date()
        result['actual_end'] = filtered_df['date'].max().date()
        result['message'] = f"Found {len(filtered_df)} data points"
        
    except Exception as e:
        result['message'] = f"Error validating {ticker}: {e}"
    
    return result

# ---- Small helpers -----------------------------------------------------------
def metric_card(col, label, value, fmt='{:.2%}', help_txt=None):
    """Helper to display a metric card in Streamlit with formatting."""
    with col:
        if value is None:
            vstr = "—"
        else:
            try:
                vstr = fmt.format(value) if fmt != '{}' else f"{value}"
            except Exception:
                vstr = str(value)
        col.metric(label, vstr, help=help_txt)


def format_run_name(run_path):
    """
    Universal run name formatter for backtest result selectboxes.
    
    Formats run directory names into human-readable descriptive strings showing:
    - Engine indicator (🎯 for bt_threshold_sim, 🔧 for bt_runner)
    - Creation date
    - Date range
    - Performance (return %)
    - Strategy parameters (strategy name, weighting, thresholds, hold days)
    
    Args:
        run_path: Path object pointing to backtest result directory
        
    Returns:
        Formatted string for display in selectbox
    """
    import json
    import datetime
    from pathlib import Path
    
    try:
        # Determine engine from path
        engine_emoji = '🎯' if 'bt_threshold_sim' in str(run_path) else '🔧'
        sfile = run_path / "summary.json"
        if sfile.exists():
            s = json.loads(sfile.read_text())
            start_date = s.get('start', '?')
            end_date = s.get('end', '?')
            return_pct = s.get('return_pct', 0)
            entry_threshold = s.get('entry_threshold', 0)
            exit_threshold = s.get('exit_threshold', 0)
            # Handle all three weighting methods
            if s.get('score_weighted', False):
                weight_type = "Score"
            elif s.get('equal_weight', False):
                weight_type = "Equal"
            else:
                weight_type = "None"
            hold_days = s.get('hold_days', '?')
            # Handle missing strategy field (for older backtest runs)
            strategy = s.get('strategy', 'Legacy')
            
            # Extract creation date from directory name (YYYYMMDD format)
            run_name = run_path.name
            if '_' in run_name and len(run_name.split('_')[0]) == 8:
                # Format: 20250929_160301_... -> 2025-09-29
                creation_date_str = run_name.split('_')[0]
                try:
                    creation_date = f"{creation_date_str[:4]}-{creation_date_str[4:6]}-{creation_date_str[6:8]}"
                    date_part = creation_date
                except:
                    date_part = creation_date_str[:10] if len(creation_date_str) >= 10 else creation_date_str
            else:
                # Fallback to file modification time
                mod_time = datetime.datetime.fromtimestamp(sfile.stat().st_mtime)
                date_part = mod_time.strftime("%Y-%m-%d")
            
            range_part = f"{start_date}→{end_date}"
            perf_part = f"{return_pct:+.2%}" if isinstance(return_pct, (int, float)) else str(return_pct)
            
            # Build parameter string with optional vol targeting and ATR
            param_parts = [
                strategy,
                weight_type,
                f"e{entry_threshold:.2f}_x{exit_threshold:.2f}",
                f"h{hold_days}"
            ]
            
            # Add volatility targeting if enabled
            if s.get('enable_vol_targeting', False):
                target_vol = s.get('target_vol', 0.15)
                param_parts.append(f"vol{int(target_vol*100)}")
            
            # Add ATR stop if enabled
            if s.get('use_atr_stop', False):
                atr_mult = s.get('atr_mult', 0)
                if atr_mult and atr_mult > 0:
                    param_parts.append(f"atr{atr_mult:.1f}")
            
            # Add take profit if used
            tp_mult = s.get('take_profit_mult', 0)
            if tp_mult and tp_mult > 0:
                param_parts.append(f"tp{tp_mult:.1f}")
            
            param_part = " | ".join(param_parts)
            return f"{engine_emoji} {date_part} | {range_part} | {perf_part} | {param_part}"
        return f"{engine_emoji} {run_path.name}"
    except Exception:
        engine_emoji = '🎯' if 'bt_threshold_sim' in str(run_path) else '🔧'
        return f"{engine_emoji} {run_path.name}"


@st.cache_data(ttl=10)
def list_backtests(results_dir, _cache_buster=None):
    """
    List backtest runs from a single engine directory.
    
    Args:
        results_dir: Path to results directory (e.g., 'backtest/results/bt_runner')
        _cache_buster: Optional cache invalidation parameter (use _ prefix to exclude from hash)
        
    Returns:
        List of Path objects to run directories, sorted by name (newest first)
    """
    runs = []
    p = Path(results_dir)
    if p.exists():
        for d in p.iterdir():
            # Skip archive folder
            if d.name == 'archive':
                continue
            if d.is_dir() and (d / "summary.json").exists():
                runs.append(d)
    
    return sorted(runs, key=lambda x: x.name, reverse=True)


@st.cache_data(ttl=10)
def list_all_backtests(_cache_buster=None):
    """
    List all available backtest runs from all engines.
    
    Searches both bt_runner and bt_threshold_sim directories.
    
    Args:
        _cache_buster: Optional cache invalidation parameter (use _ prefix to exclude from hash)
        
    Returns:
        List of Path objects to run directories from all engines,
        sorted by modification time (newest first)
    """
    runs = []
    import os
    workspace_root = Path(os.getcwd())
    
    # Search both backtest engines
    for engine in ['bt_runner', 'bt_threshold_sim']:
        results_dir = workspace_root / 'backtest' / 'results' / engine
        if results_dir.exists():
            for run_dir in results_dir.iterdir():
                # Skip archive folder
                if run_dir.name == 'archive':
                    continue
                if run_dir.is_dir() and (run_dir / 'summary.json').exists():
                    runs.append(run_dir)
    
    # Sort by modification time (newest first) - better for daily workflow
    return sorted(runs, key=lambda x: x.stat().st_mtime, reverse=True)

def load_bt_run_summary(run_path: Path) -> dict:
    """
    Load ONLY summary.json from a backtest run (lightweight).
    
    Use this when you only need configuration/metadata (thresholds, max_positions, etc.),
    not the full trade history or equity curve data. This is much faster and uses less memory
    than load_bt_run_data().
    
    Args:
        run_path: Path to the backtest run directory
        
    Returns:
        Dictionary with summary data, or empty dict if file not found or error occurs
        
    Example:
        >>> from pathlib import Path
        >>> summary = load_bt_run_summary(Path("backtest/results/bt_runner/20250101_120000"))
        >>> entry_threshold = summary.get('entry_threshold', 0.6)
        >>> max_positions = summary.get('max_positions', 10)
    
    Performance:
        - File size: ~5 KB
        - Load time: ~5ms
        - Compare to load_bt_run_data(): 126x smaller, 30x faster
    """
    import json
    from pathlib import Path
    
    # Convert to Path if string provided
    if isinstance(run_path, str):
        run_path = Path(run_path)
    
    summary_file = run_path / "summary.json"
    if summary_file.exists():
        try:
            with open(summary_file, "r") as f:
                return json.load(f)
        except Exception as e:
            print(f"Warning: Failed to load summary.json from {run_path}: {e}")
            return {}
    return {}


def render_run_details_expander(summary: dict, preset_name: str = None) -> None:
    """
    Render an expander with full run configuration details.
    
    Centralized function to display backtest run details in a consistent format
    across all UI modules (ml_alpha_backtest, transparent_backtest_ui, daily_workflow).
    
    Args:
        summary: Dictionary with backtest summary data (from load_bt_run_summary or load_bt_run_data)
        preset_name: Optional preset name to display (for ml_alpha_backtest)
    
    Example:
        >>> from performance_analysis.data_utils import load_bt_run_summary, render_run_details_expander
        >>> summary = load_bt_run_summary("backtest/results/bt_runner/run1")
        >>> render_run_details_expander(summary, preset_name="Aggressive")
    """
    import streamlit as st
    
    with st.expander("📋 Full Run Details", expanded=False):
        # Build configuration details dynamically
        config_details = ""
        
        # Add preset if provided (ML Alpha specific)
        if preset_name:
            config_details += f"**Preset**: {preset_name}\n"
        
        config_details += f"""**Strategy**: {summary.get('strategy', 'Legacy')}
**Date Range**: {summary.get('start', '?')} → {summary.get('end', '?')}

**Configuration**:
- Entry Threshold: {summary.get('entry_threshold', 'N/A')}
- Exit Threshold: {summary.get('exit_threshold', 'N/A')}
- Max Positions: {summary.get('max_positions', 'N/A')}
- Hold Days: {summary.get('hold_days', 'N/A')}
- Weight Type: {'Score-weighted' if summary.get('score_weighted') else ('Equal-weight' if summary.get('equal_weight') else 'No weighting')}
- Cash per Position: {summary.get('cash_per_position', 'N/A')}
- Commission (bps): {summary.get('commission_bps', 'N/A')}
- Start Cash: ${summary.get('start_cash', 0):,.0f}
- Final Value: ${summary.get('final_value', 0):,.2f}
- ATR Stop: {'Enabled' if summary.get('use_atr_stop') else 'Disabled'}"""
        
        # Add ATR Stop details if enabled
        if summary.get('use_atr_stop'):
            config_details += f"""
  • ATR Period: {summary.get('atr_period')}
  • ATR Multiplier: {summary.get('atr_mult')}
  • Take Profit Multiplier: {summary.get('take_profit_mult')}"""
        
        config_details += f"""
- Vol Targeting: {'Enabled' if summary.get('enable_vol_targeting') else 'Disabled'}"""
        
        # Add Vol Targeting details if enabled
        if summary.get('enable_vol_targeting'):
            config_details += f"""
  • Target Vol: {summary.get('target_vol')}
  • Vol Lookback: {summary.get('vol_lookback')}
  • Leverage Min: {summary.get('leverage_min')}
  • Leverage Max: {summary.get('leverage_max')}
  • Rebalance Threshold: {summary.get('rebalance_threshold')}
  • Use EWMA: {'Yes' if summary.get('use_ewma') else 'No'}"""
        
        config_details += """

**Performance**:
- Return: {return_pct:.2%}
- Sharpe (Annual): {sharpe_ann}
- Max Drawdown: {max_drawdown}
- Win Rate: {win_rate}
""".format(
            return_pct=summary.get('return_pct', 0),
            sharpe_ann=summary.get('sharpe_ann', 'N/A'),
            max_drawdown=summary.get('max_drawdown', 'N/A'),
            win_rate=summary.get('win_rate', 'N/A')
        )
        
        st.markdown(config_details)


def load_bt_run_data(run_path: Path) -> dict:
    """
    Load backtest run data from a directory (works for both bt_runner and bt_threshold_sim).
    
    Use this when you need complete analysis including trades, equity curve, and performance data.
    For config/metadata only, use load_bt_run_summary() for better performance.
    
    Args:
        run_path: Path to the backtest run directory
        
    Returns:
        Dictionary with:
        - 'summary': Dict from summary.json
        - 'trades_df': DataFrame with trade log (columns: dt, symbol, action, size, price, score, reason, pnl)
        - 'equity_df': DataFrame with equity curve (columns: date, equity)
        - 'daily_returns_df': DataFrame with daily returns (columns: date, ret)
        - 'drawdown_df': DataFrame with drawdown from peak (columns: date, drawdown)
        - 'positions_df': DataFrame with open position counts (columns: date, open_positions)
        - 'run_dir': String path to run directory
        
    Performance:
        - File size: ~630 KB (all CSVs)
        - Load time: ~150ms
        - Use load_bt_run_summary() if you only need config: 126x smaller, 30x faster
    """
    import json
    import pandas as pd
    
    data = {'run_dir': str(run_path)}
    
    # Load summary.json
    summary_file = run_path / "summary.json"
    if summary_file.exists():
        try:
            with open(summary_file, "r") as f:
                data['summary'] = json.load(f)
        except Exception as e:
            data['summary'] = {}
            print(f"Warning: Failed to load summary.json from {run_path}: {e}")
    else:
        data['summary'] = {}
    
    # Load trades.csv (date column is 'dt', not 'open_time'/'close_time')
    trades_file = run_path / "trades.csv"
    if trades_file.exists():
        try:
            data['trades_df'] = pd.read_csv(trades_file)
            # Convert dt column to datetime if it exists
            if 'dt' in data['trades_df'].columns:
                data['trades_df']['dt'] = pd.to_datetime(data['trades_df']['dt'])
        except Exception as e:
            data['trades_df'] = pd.DataFrame()
            print(f"Warning: Failed to load trades.csv from {run_path}: {e}")
    else:
        data['trades_df'] = pd.DataFrame()
    
    # Load equity.csv (NOT equity_curve.csv)
    equity_file = run_path / "equity.csv"
    if equity_file.exists():
        try:
            data['equity_df'] = pd.read_csv(equity_file, parse_dates=['date'])
        except Exception as e:
            data['equity_df'] = pd.DataFrame()
            print(f"Warning: Failed to load equity.csv from {run_path}: {e}")
    else:
        data['equity_df'] = pd.DataFrame()
    
    # Load daily_returns.csv
    daily_returns_file = run_path / "daily_returns.csv"
    if daily_returns_file.exists():
        try:
            data['daily_returns_df'] = pd.read_csv(daily_returns_file, parse_dates=['date'])
        except Exception as e:
            data['daily_returns_df'] = pd.DataFrame()
            print(f"Warning: Failed to load daily_returns.csv from {run_path}: {e}")
    else:
        data['daily_returns_df'] = pd.DataFrame()
    
    # Load drawdown.csv (was missing in original implementation)
    drawdown_file = run_path / "drawdown.csv"
    if drawdown_file.exists():
        try:
            data['drawdown_df'] = pd.read_csv(drawdown_file, parse_dates=['date'])
        except Exception as e:
            data['drawdown_df'] = pd.DataFrame()
            print(f"Warning: Failed to load drawdown.csv from {run_path}: {e}")
    else:
        data['drawdown_df'] = pd.DataFrame()
    
    # Load positions.csv
    positions_file = run_path / "positions.csv"
    if positions_file.exists():
        try:
            data['positions_df'] = pd.read_csv(positions_file, parse_dates=['date'])
        except Exception as e:
            data['positions_df'] = pd.DataFrame()
            print(f"Warning: Failed to load positions.csv from {run_path}: {e}")
    else:
        data['positions_df'] = pd.DataFrame()
    
    return data

def load_config_with_fallback(cfg_path):
    if Path(cfg_path).exists():
        return yaml.safe_load(Path(cfg_path).read_text())
    for alt_path in ['config.yaml', 'config/main.yaml']:
        p = Path(alt_path)
        if p.exists():
            return yaml.safe_load(p.read_text())
    raise FileNotFoundError(f"Config file not found: {cfg_path}")


def render_latest_scores_preview(cfg_path: str, signals_dir: str = None):
    """
    Display latest ML signal scores with unified cache support.
    
    Automatically tries unified cache first, falls back to legacy parquet files.
    
    Args:
        cfg_path: Path to config file for unified cache
        signals_dir: Directory containing signal parquet files (from config['paths']['signals'])
    
    Returns:
        DataFrame of latest scores or None if not found
    """
    import pandas as pd
    from pathlib import Path
    import streamlit as st
    
    # Try unified cache first
    USE_UNIFIED_CACHE = True
    latest_scores = None
    
    try:
        from backtest.signal_generation.signal_utils import get_latest_signals_for_ui
    except Exception:
        USE_UNIFIED_CACHE = False
    
    st.subheader("Latest Scores")
    
    if USE_UNIFIED_CACHE:
        try:
            latest_scores = get_latest_signals_for_ui(
                config_path=cfg_path, min_score=0.50, max_positions=50
            )
            if not latest_scores.empty:
                st.caption(f"Loaded {len(latest_scores)} signals from unified cache")
                st.dataframe(latest_scores.head(25), width='stretch')
                return latest_scores
            else:
                st.info("No recent signals found in cache, trying legacy method…")
                USE_UNIFIED_CACHE = False
        except Exception as e:
            st.error(f"Unified cache error: {e}")
            USE_UNIFIED_CACHE = False
    
    # Fallback to legacy parquet files
    if not USE_UNIFIED_CACHE and signals_dir:
        if Path(signals_dir).exists():
            # Exclude *_latest.parquet (contains all historical data)
            scores = sorted(
                [f for f in Path(signals_dir).glob('full_universe_*.parquet')
                 if not f.name.endswith('_latest.parquet')],
                reverse=True
            )
            if scores:
                latest_scores = pd.read_parquet(scores[0]).sort_values('score', ascending=False)
                st.caption(f"Loaded: {scores[0].name}")
                st.dataframe(latest_scores.head(25), width='stretch')
                return latest_scores
        else:
            st.warning(f"Signals directory not found: {signals_dir}")
    
    return latest_scores


def get_signal_date_constraints():
    """
    Get available signal date range with automatic fallback.
    
    Returns:
        Tuple of (min_allowed_date, max_allowed_date, default_start_date, default_end_date)
        Returns fallback dates if centralized utilities unavailable.
        Also displays info message to user.
    """
    import streamlit as st
    import pandas as pd
    from datetime import date
    
    # Try centralized utils
    try:
        from backtest.utils.date_utils import get_available_signal_date_range
        USE_CENTRALIZED_UTILS = True
    except Exception:
        USE_CENTRALIZED_UTILS = False
    
    if USE_CENTRALIZED_UTILS:
        try:
            signal_start, signal_end = get_available_signal_date_range("signals")
            if not (signal_start and signal_end):
                st.error("❌ No signal data available. Please generate signals first.")
                return None, None, None, None
            
            min_allowed_date = signal_start.date()
            max_allowed_date = signal_end.date()
            default_start_date = max(signal_start.date(), (signal_end - pd.Timedelta(days=180)).date())
            default_end_date = signal_end.date()
            
            st.info(f"📊 Available signals: {min_allowed_date} to {max_allowed_date} "
                    f"({(max_allowed_date - min_allowed_date).days} days)")
            
            return min_allowed_date, max_allowed_date, default_start_date, default_end_date
        except Exception as e:
            st.error(f"Failed to get signal date range: {e}")
            return None, None, None, None
    else:
        # Fallback constraints
        st.warning("⚠️ Centralized date utilities not available, using fallback constraints")
        min_allowed_date = date(2024, 1, 1)
        max_allowed_date = date(2025, 9, 25)
        default_start_date = date(2024, 1, 1)
        default_end_date = max_allowed_date
        
        return min_allowed_date, max_allowed_date, default_start_date, default_end_date
