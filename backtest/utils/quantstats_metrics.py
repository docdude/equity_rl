"""
QuantStats Integration Module

Provides enhanced portfolio analytics using QuantStats library.
Generates professional tearsheets and calculates advanced risk metrics.

Supports both backtest engines:
- bt_runner (ML Alpha backtests)
- bt_threshold_sim (Transparent backtests)

Usage:
    from backtest.utils.quantstats_metrics import (
        generate_quantstats_report,
        find_available_runs,
        get_latest_run
    )
    
    # Option 1: Use specific run directory
    metrics = generate_quantstats_report(
        backtest_result_dir='backtest/results/bt_runner/20251005_143022_ml_alpha',
        benchmark='SPY'
    )
    
    # Option 2: Auto-find latest run
    latest_run = get_latest_run()
    metrics = generate_quantstats_report(latest_run, benchmark='SPY')
    
    # Option 3: List all available runs
    runs = find_available_runs()
    print(f"Found {len(runs)} backtest runs")
"""

import json
from pathlib import Path
from typing import Optional, Dict, Any, List
from datetime import datetime

import numpy as np
import pandas as pd
import quantstats as qs


def generate_quantstats_report(
    backtest_result_dir: str,
    benchmark: str = 'SPY',
    output_filename: str = 'quantstats_report.html',
    rf: float = 0.0,
    grayscale: bool = False
) -> Dict[str, Any]:
    """
    Generate comprehensive QuantStats performance report
    
    Args:
        backtest_result_dir: Path to backtest results directory (contains daily_returns.csv)
        benchmark: Ticker symbol for benchmark comparison (default: SPY)
        output_filename: Name for output HTML tearsheet file
        rf: Risk-free rate for calculations (default: 0.0)
        grayscale: Generate grayscale charts (default: False)
    
    Returns:
        dict: Extended performance metrics including:
            - Risk-adjusted returns (Sharpe, Sortino, Calmar, Omega)
            - Risk metrics (VaR, CVaR, Ulcer Index, Max Drawdown)
            - Return metrics (CAGR, total return, avg win/loss)
            - Distribution stats (skew, kurtosis, tail ratio)
            - Benchmark comparison (alpha, beta, R², Information Ratio)
    
    Raises:
        FileNotFoundError: If daily_returns.csv doesn't exist in result directory
    
    Example:
        >>> metrics = generate_quantstats_report(
        ...     backtest_result_dir='backtest/results/run_20251005_123456',
        ...     benchmark='SPY'
        ... )
        >>> print(f"Sharpe: {metrics['sharpe_ratio']:.2f}")
        >>> print(f"Sortino: {metrics['sortino_ratio']:.2f}")
    """
    result_path = Path(backtest_result_dir)
    
    # Load daily returns CSV
    returns_csv = result_path / 'daily_returns.csv'
    if not returns_csv.exists():
        raise FileNotFoundError(
            f"No daily_returns.csv found in {backtest_result_dir}\n"
            f"Please ensure your backtest generates this file."
        )
    
    print(f"📂 Loading returns from: {returns_csv}")
    returns_df = pd.read_csv(returns_csv, parse_dates=['date'])
    returns_df = returns_df.set_index('date')
    
    # Ensure index is proper DatetimeIndex (QuantStats requires this)
    if not isinstance(returns_df.index, pd.DatetimeIndex):
        returns_df.index = pd.to_datetime(returns_df.index)
    
    # Extract return series (try multiple column names)
    # Match the column names used by both backtest engines
    returns = None
    for col in ['ret', 'pct_return', 'return', 'daily_return', 'returns', 'portfolio_return']:
        if col in returns_df.columns:
            returns = returns_df[col]
            print(f"✅ Found returns in column: '{col}'")
            break
    
    if returns is None:
        # Fallback: calculate from P&L and portfolio value
        if 'daily_pnl' in returns_df.columns and 'portfolio_value' in returns_df.columns:
            returns = returns_df['daily_pnl'] / returns_df['portfolio_value'].shift(1)
            print("⚠️  Calculated returns from daily_pnl / portfolio_value")
        else:
            available_cols = ', '.join(returns_df.columns)
            raise ValueError(
                f"Could not find return column in CSV. Available columns: {available_cols}"
            )
    
    # Remove NaN values
    returns = returns.dropna()
    
    if len(returns) == 0:
        raise ValueError("No valid returns data after removing NaN values")
    
    print(f"📊 Loaded {len(returns)} daily returns from {returns.index[0]} to {returns.index[-1]}")
    
    # Warn about data length requirements
    if len(returns) < 30:
        print(f"⚠️  Short time series ({len(returns)} days) - "
              "some metrics may be unreliable")
    
    if len(returns) < 126:
        print(f"⚠️  WARNING: Only {len(returns)} days of data!")
        print("   📊 Rolling plots require 126+ days (6 months) to display")
        print("   💡 Recommendation: Run backtests for 6-12 months")
        print("   ✅ Core metrics (Sharpe, Alpha, Beta) will still work")
    
    # Download and align benchmark BEFORE generating HTML report
    # This is critical for rolling plots to work correctly
    benchmark_series = None
    if benchmark:
        try:
            print(f"📥 Fetching {benchmark} benchmark data...")
            benchmark_series = qs.utils.download_returns(benchmark)
            
            # Align benchmark to returns period (critical for correct rolling plots)
            benchmark_series = benchmark_series[
                (benchmark_series.index >= returns.index[0]) &
                (benchmark_series.index <= returns.index[-1])
            ]
            print(f"✅ Aligned benchmark: {len(benchmark_series)} days")
        except Exception as e:
            print(f"⚠️  Benchmark download failed: {e}")
            benchmark_series = None
    
    # Generate HTML tearsheet with warning suppression
    output_path = result_path / output_filename
    print(f"📈 Generating QuantStats tearsheet...")
    
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=RuntimeWarning)
            # Pass aligned benchmark Series (not string) for rolling plots
            qs.reports.html(
                returns,
                benchmark=benchmark_series,  # Use aligned Series, not string
                rf=rf,
                grayscale=grayscale,
                output=str(output_path),
                title="ML Trading Strategy Performance Analysis"
            )
        print(f"✅ Generated HTML report: {output_path}")
    except Exception as e:
        print(f"⚠️  HTML report generation failed: {e}")
        print("Continuing with metrics calculation...")
    
    # Calculate extended metrics
    print("🔢 Calculating extended performance metrics...")
    
    extended_metrics = {}
    
    # Suppress warnings for all metric calculations (especially VaR on short series)
    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=RuntimeWarning)
        
        # Risk-adjusted returns
        try:
            extended_metrics['sharpe_ratio'] = float(
                qs.stats.sharpe(returns, rf=rf))
            extended_metrics['sortino_ratio'] = float(
                qs.stats.sortino(returns, rf=rf))
            extended_metrics['calmar_ratio'] = float(
                qs.stats.calmar(returns))
            extended_metrics['omega_ratio'] = float(
                qs.stats.omega(returns, rf=rf))
        except Exception as e:
            print(f"⚠️  Error calculating risk-adjusted returns: {e}")
        
        # Risk metrics (VaR/CVaR may fail on very short series)
        try:
            extended_metrics['max_drawdown'] = float(
                qs.stats.max_drawdown(returns))
            extended_metrics['var_95'] = float(
                qs.stats.value_at_risk(returns, sigma=2))
            extended_metrics['cvar_95'] = float(
                qs.stats.conditional_value_at_risk(returns, sigma=2))
            extended_metrics['ulcer_index'] = float(
                qs.stats.ulcer_index(returns))
        except Exception as e:
            print(f"⚠️  Error calculating risk metrics: {e}")
    
    # Return metrics
    try:
        extended_metrics['cagr'] = float(qs.stats.cagr(returns))
        extended_metrics['total_return'] = float(qs.stats.comp(returns))
        extended_metrics['avg_return'] = float(qs.stats.avg_return(returns))
        extended_metrics['avg_win'] = float(qs.stats.avg_win(returns))
        extended_metrics['avg_loss'] = float(qs.stats.avg_loss(returns))
    except Exception as e:
        print(f"⚠️  Error calculating return metrics: {e}")
    
    # Distribution statistics
    try:
        extended_metrics['volatility'] = float(qs.stats.volatility(returns))
        extended_metrics['skew'] = float(qs.stats.skew(returns))
        extended_metrics['kurtosis'] = float(qs.stats.kurtosis(returns))
        extended_metrics['tail_ratio'] = float(qs.stats.tail_ratio(returns))
    except Exception as e:
        print(f"⚠️  Error calculating distribution stats: {e}")
    
    # Win/loss metrics
    try:
        extended_metrics['win_rate'] = float(qs.stats.win_rate(returns))
        extended_metrics['profit_factor'] = float(qs.stats.profit_factor(returns))
        extended_metrics['payoff_ratio'] = float(qs.stats.payoff_ratio(returns))
    except Exception as e:
        print(f"⚠️  Error calculating win/loss metrics: {e}")
    
    # Consistency metrics
    try:
        extended_metrics['kelly_criterion'] = float(qs.stats.kelly_criterion(returns))
        extended_metrics['risk_of_ruin'] = float(qs.stats.risk_of_ruin(returns))
        extended_metrics['recovery_factor'] = float(qs.stats.recovery_factor(returns))
    except Exception as e:
        print(f"⚠️  Error calculating consistency metrics: {e}")
    
    # Benchmark comparison (if benchmark provided)
    if benchmark:
        print(f"📊 Comparing to benchmark: {benchmark}")
        try:
            # Get alpha and beta from greeks() function
            # greeks() returns a pandas Series with 'alpha' and 'beta'
            greeks = qs.stats.greeks(returns, benchmark=benchmark)
            extended_metrics['alpha'] = float(greeks['alpha'])
            extended_metrics['beta'] = float(greeks['beta'])
            
            # R-squared and Information Ratio are separate functions
            extended_metrics['r_squared'] = float(
                qs.stats.r_squared(returns, benchmark=benchmark)
            )
            extended_metrics['information_ratio'] = float(
                qs.stats.information_ratio(returns, benchmark=benchmark)
            )
            
            # Calculate tracking error manually
            # Tracking error = std dev of (portfolio returns - benchmark returns)
            try:
                # Download benchmark returns for the same period
                benchmark_returns = qs.utils.download_returns(benchmark)
                # Align to returns period
                benchmark_returns = benchmark_returns[
                    (benchmark_returns.index >= returns.index[0]) &
                    (benchmark_returns.index <= returns.index[-1])
                ]
                # Calculate tracking error (annualized)
                active_returns = returns - benchmark_returns
                tracking_error = float(
                    active_returns.std() * np.sqrt(252)
                )
                extended_metrics['tracking_error'] = tracking_error
            except Exception as te_error:
                print(f"⚠️  Could not calculate tracking error: {te_error}")
                extended_metrics['tracking_error'] = None
                
        except Exception as e:
            print(f"⚠️  Benchmark comparison failed: {e}")
            print(f"    This is normal if benchmark data isn't available")
    
    # Save extended metrics to JSON
    metrics_path = result_path / 'extended_metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(extended_metrics, f, indent=2, default=float)
    
    print(f"✅ Saved extended metrics: {metrics_path}")
    
    # Print summary
    print("\n" + "="*60)
    print("📊 EXTENDED PERFORMANCE METRICS SUMMARY")
    print("="*60)
    
    for key, value in extended_metrics.items():
        if isinstance(value, (int, float)):
            print(f"  {key:25s}: {value:>10.4f}")
        else:
            print(f"  {key:25s}: {value}")
    
    print("="*60 + "\n")
    
    return extended_metrics


def quick_metrics(returns: pd.Series, benchmark: Optional[str] = None) -> Dict[str, float]:
    """
    Calculate quick performance metrics without generating full report
    
    Args:
        returns: Daily returns series (indexed by date)
        benchmark: Optional benchmark ticker for comparison
    
    Returns:
        dict: Key performance metrics
    
    Example:
        >>> returns = pd.read_csv('daily_returns.csv', index_col='date', parse_dates=True)['return']
        >>> metrics = quick_metrics(returns, benchmark='SPY')
        >>> print(f"Sharpe: {metrics['sharpe']:.2f}")
    """
    metrics = {
        'sharpe': float(qs.stats.sharpe(returns)),
        'sortino': float(qs.stats.sortino(returns)),
        'calmar': float(qs.stats.calmar(returns)),
        'max_dd': float(qs.stats.max_drawdown(returns)),
        'cagr': float(qs.stats.cagr(returns)),
        'volatility': float(qs.stats.volatility(returns)),
        'win_rate': float(qs.stats.win_rate(returns)),
    }
    
    if benchmark:
        try:
            # Get alpha and beta from greeks() function
            greeks = qs.stats.greeks(returns, benchmark=benchmark)
            metrics['alpha'] = float(greeks['alpha'])
            metrics['beta'] = float(greeks['beta'])
        except Exception:
            pass
    
    return metrics


def compare_strategies(
    strategies_dict: Dict[str, pd.Series],
    benchmark: Optional[str] = None,
    output_dir: Optional[str] = None
) -> pd.DataFrame:
    """
    Compare multiple strategies side-by-side
    
    Args:
        strategies_dict: Dict of strategy_name -> returns_series
        benchmark: Optional benchmark ticker
        output_dir: Optional directory to save comparison CSV
    
    Returns:
        DataFrame with metrics comparison
    
    Example:
        >>> strategies = {
        ...     'ML_Strategy': ml_returns,
        ...     'Baseline': baseline_returns,
        ...     'SPY': spy_returns
        ... }
        >>> comparison = compare_strategies(strategies, benchmark='SPY')
        >>> print(comparison)
    """
    comparison = {}
    
    for name, returns in strategies_dict.items():
        comparison[name] = quick_metrics(returns, benchmark=benchmark)
    
    df = pd.DataFrame(comparison).T
    
    if output_dir:
        output_path = Path(output_dir) / 'strategy_comparison.csv'
        df.to_csv(output_path)
        print(f"✅ Saved comparison to: {output_path}")
    
    return df


def find_available_runs(sort_by_time: bool = True) -> List[Path]:
    """
    Find all available backtest runs from both bt_runner and bt_threshold_sim
    
    This uses the same unified approach as daily_workflow.py to discover
    runs from both backtest engines.
    
    Args:
        sort_by_time: Sort by modification time (newest first)
    
    Returns:
        List of Path objects pointing to run directories
    
    Example:
        >>> runs = find_available_runs()
        >>> print(f"Found {len(runs)} backtest runs")
        >>> for run in runs[:5]:
        ...     print(f"  - {run}")
    """
    runs = []
    
    # Check bt_runner directory (ML Alpha backtests - 🔧)
    bt_runner_dir = Path("backtest/results/bt_runner")
    if bt_runner_dir.exists():
        for d in bt_runner_dir.iterdir():
            if d.is_dir() and (d / "summary.json").exists():
                runs.append(d)
    
    # Check bt_threshold_sim directory (Transparent backtests - 🎯)
    bt_threshold_dir = Path("backtest/results/bt_threshold_sim")
    if bt_threshold_dir.exists():
        for d in bt_threshold_dir.iterdir():
            if d.is_dir() and (d / "summary.json").exists():
                runs.append(d)
    
    # Sort by modification time (newest first)
    if sort_by_time and runs:
        runs = sorted(runs, key=lambda x: x.stat().st_mtime, reverse=True)
    
    return runs


def get_latest_run(engine: Optional[str] = None) -> Optional[Path]:
    """
    Get the most recent backtest run directory
    
    Args:
        engine: Optional filter by engine ('bt_runner' or 'bt_threshold_sim')
                If None, returns latest from either engine
    
    Returns:
        Path to latest run directory, or None if no runs found
    
    Example:
        >>> latest = get_latest_run()
        >>> if latest:
        ...     metrics = generate_quantstats_report(latest)
        
        >>> # Get latest from specific engine
        >>> latest_ml = get_latest_run(engine='bt_runner')
        >>> latest_transparent = get_latest_run(engine='bt_threshold_sim')
    """
    runs = find_available_runs(sort_by_time=True)
    
    if not runs:
        return None
    
    if engine:
        # Filter by engine
        filtered = [r for r in runs if engine in str(r)]
        return filtered[0] if filtered else None
    
    return runs[0]


def format_run_info(run_path: Path) -> Dict[str, Any]:
    """
    Extract and format run information from summary.json
    
    Same format as used in daily_workflow.py for consistency
    
    Args:
        run_path: Path to run directory
    
    Returns:
        Dictionary with run information
    """
    info = {
        'path': run_path,
        'name': run_path.name,
        'engine': 'bt_threshold_sim' if 'bt_threshold_sim' in str(run_path) else 'bt_runner',
        'engine_emoji': '🎯' if 'bt_threshold_sim' in str(run_path) else '🔧',
    }
    
    summary_file = run_path / "summary.json"
    if summary_file.exists():
        try:
            summary = json.loads(summary_file.read_text())
            info.update({
                'start_date': summary.get('start', '?'),
                'end_date': summary.get('end', '?'),
                'return_pct': summary.get('return_pct', 0),
                'sharpe': summary.get('sharpe_ann', summary.get('sharpe_daily', None)),
                'max_drawdown': summary.get('max_drawdown', None),
                'entry_threshold': summary.get('entry_threshold', None),
                'exit_threshold': summary.get('exit_threshold', None),
                'hold_days': summary.get('hold_days', None),
                'strategy': summary.get('strategy', 'Legacy'),
                'weight_type': ("Score" if summary.get('score_weighted', False)
                               else ("Equal" if summary.get('equal_weight', False)
                                    else "None")),
            })
            
            # Extract creation date from directory name
            run_name = run_path.name
            if '_' in run_name and len(run_name.split('_')[0]) == 8:
                creation_date_str = run_name.split('_')[0]
                try:
                    date_str = f"{creation_date_str[:4]}-{creation_date_str[4:6]}-{creation_date_str[6:8]}"
                    info['creation_date'] = date_str
                except Exception:
                    info['creation_date'] = creation_date_str[:10] if len(creation_date_str) >= 10 else creation_date_str
            else:
                from datetime import datetime as dt
                mod_time = dt.fromtimestamp(summary_file.stat().st_mtime)
                info['creation_date'] = mod_time.strftime("%Y-%m-%d")
                
        except Exception as e:
            print(f"Warning: Could not parse summary.json for {run_path}: {e}")
    
    return info


def list_runs(detailed: bool = False) -> None:
    """
    Print list of available backtest runs
    
    Args:
        detailed: Show detailed information from summary.json
    
    Example:
        >>> list_runs()
        Found 12 backtest runs:
          1. 🔧 backtest/results/bt_runner/20251005_143022_ml_alpha
          2. 🎯 backtest/results/bt_threshold_sim/20251005_120330_transparent
          ...
        
        >>> list_runs(detailed=True)
        Found 12 backtest runs:
          1. 🔧 2025-10-05 | 2024-01-01→2025-10-04 | +18.5% | ML Alpha
          ...
    """
    runs = find_available_runs()
    
    if not runs:
        print("❌ No backtest runs found.")
        print("   Run a backtest using bt_runner or bt_threshold_sim first.")
        return
    
    print(f"Found {len(runs)} backtest runs:\n")
    
    for i, run in enumerate(runs, 1):
        if detailed:
            info = format_run_info(run)
            emoji = info['engine_emoji']
            date = info.get('creation_date', '?')
            start = info.get('start_date', '?')
            end = info.get('end_date', '?')
            ret = info.get('return_pct', 0)
            ret_str = f"{ret:+.1%}" if isinstance(ret, (int, float)) else str(ret)
            strategy = info.get('strategy', 'Unknown')
            
            print(f"  {i:2d}. {emoji} {date} | {start}→{end} | {ret_str} | {strategy}")
        else:
            emoji = '🎯' if 'bt_threshold_sim' in str(run) else '🔧'
            print(f"  {i:2d}. {emoji} {run}")
    
    print()


if __name__ == '__main__':
    """
    Command-line interface for QuantStats reports
    
    Usage examples:
        # Generate report for specific run
        python quantstats_metrics.py backtest/results/bt_runner/20251005_143022_ml_alpha SPY
        
        # Generate report for latest run
        python quantstats_metrics.py --latest
        
        # List all available runs
        python quantstats_metrics.py --list
        
        # List runs with details
        python quantstats_metrics.py --list --detailed
    """
    import sys
    
    if len(sys.argv) > 1:
        arg1 = sys.argv[1]
        
        # List runs
        if arg1 in ['--list', '-l']:
            detailed = '--detailed' in sys.argv or '-d' in sys.argv
            list_runs(detailed=detailed)
        
        # Use latest run
        elif arg1 in ['--latest', '-L']:
            latest = get_latest_run()
            if latest:
                benchmark = sys.argv[2] if len(sys.argv) > 2 else 'SPY'
                print(f"Using latest run: {latest}")
                metrics = generate_quantstats_report(str(latest), benchmark=benchmark)
            else:
                print("❌ No backtest runs found.")
        
        # Specific run directory
        else:
            result_dir = sys.argv[1]
            benchmark = sys.argv[2] if len(sys.argv) > 2 else 'SPY'
            
            print(f"Generating QuantStats report for: {result_dir}")
            metrics = generate_quantstats_report(result_dir, benchmark=benchmark)
    
    else:
        print("QuantStats Metrics - Command Line Interface")
        print("=" * 60)
        print()
        print("Usage:")
        print("  python quantstats_metrics.py <run_dir> [benchmark]")
        print("  python quantstats_metrics.py --latest [benchmark]")
        print("  python quantstats_metrics.py --list [--detailed]")
        print()
        print("Examples:")
        print("  # Specific run")
        print("  python quantstats_metrics.py backtest/results/bt_runner/20251005_143022_ml_alpha SPY")
        print()
        print("  # Latest run")
        print("  python quantstats_metrics.py --latest SPY")
        print()
        print("  # List all runs")
        print("  python quantstats_metrics.py --list")
        print("  python quantstats_metrics.py --list --detailed")
        print()
        print("Available runs:")
        list_runs()
