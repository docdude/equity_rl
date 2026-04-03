"""Standalone FinRL backtester — runs FinRL PPO actor through a StockTradingEnv-like simulation.

No finrl/elegantrl dependency — only torch + numpy.
Companion to rl_models/elegantRL/backtester_rl.py (ElegantRL version).

Usage:
    from rl_models.finRL.backtester_finrl import FinRLBacktester, load_finrl_npz

    price, tech, turb = load_finrl_npz("datasets/finrl/oos/oos_2025-06-01_2025-11-30.npz")
    bt = FinRLBacktester(initial_capital=100_000, max_stock=100)
    result = bt.run(
        checkpoint_path="rl_models/finRL/papertrading_erl_v2_deploy/actor.pth",
        price_array=price, tech_array=tech, turbulence_array=turb,
    )
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

log = logging.getLogger(__name__)


# ── Standalone actor (inference only) ───────────────────────────────────────

def _build_mlp(dims: list[int]) -> nn.Sequential:
    layers = []
    for i in range(len(dims) - 1):
        layers.extend([nn.Linear(dims[i], dims[i + 1]), nn.ReLU()])
    del layers[-1]
    return nn.Sequential(*layers)


class _ActorPPO(nn.Module):
    def __init__(self, state_dim: int, net_dims: list[int], action_dim: int):
        super().__init__()
        self.net = _build_mlp([state_dim, *net_dims, action_dim])
        self.action_std_log = nn.Parameter(
            torch.zeros((1, action_dim)), requires_grad=True
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state).tanh()


# ── State helpers (match FinRL StockTradingEnv) ─────────────────────────────

def _sigmoid_sign(ary: np.ndarray, thresh: float) -> np.ndarray:
    def sigmoid(x):
        return 1 / (1 + np.exp(-x * np.e)) - 0.5
    return sigmoid(ary / thresh) * thresh


# ── Result ──────────────────────────────────────────────────────────────────

@dataclass
class FinRLBacktestResult:
    """Outputs from a FinRL backtest run."""
    account_values: np.ndarray
    daily_returns: np.ndarray
    dates: np.ndarray | None

    final_return: float
    ann_return: float
    sharpe: float
    sortino: float
    calmar: float
    max_drawdown: float
    win_rate: float
    trading_days: float

    # Action history (n_steps × n_stocks)
    action_history: np.ndarray | None = None

    # Optional baseline
    baseline_values: np.ndarray | None = None
    baseline_return: float | None = None
    alpha: float | None = None


# ── NPZ loader ──────────────────────────────────────────────────────────────

def load_finrl_npz(
    npz_path: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, list[str] | None]:
    """Load FinRL-format NPZ.

    Returns:
        price_array, tech_array, turbulence_array, dates_array, tickers
    """
    ary = np.load(npz_path, allow_pickle=True)
    price = ary["price_array"]
    tech = ary["tech_array"]
    turb = ary["turbulence_array"]
    dates = ary["dates_array"] if "dates_array" in ary else None
    tickers = list(ary["tickers_array"]) if "tickers_array" in ary else None
    return price, tech, turb, dates, tickers


# ── Metrics ─────────────────────────────────────────────────────────────────

def compute_finrl_metrics(
    account_values: np.ndarray, periods_per_day: int = 1
) -> dict:
    """Compute standard backtest metrics from portfolio value series.

    For daily data, periods_per_day=1. For 1-min, periods_per_day=390.
    """
    total_return = (account_values[-1] / account_values[0]) - 1

    # Resample to daily if intraday
    if periods_per_day > 1:
        daily_values = account_values[::periods_per_day]
        if len(daily_values) < 2:
            daily_values = account_values
    else:
        daily_values = account_values

    daily_returns = np.diff(daily_values) / daily_values[:-1]
    daily_returns = np.nan_to_num(daily_returns, nan=0.0)

    # Sharpe (annualized)
    if len(daily_returns) > 1 and np.std(daily_returns) > 1e-10:
        sharpe = np.mean(daily_returns) / np.std(daily_returns) * np.sqrt(252)
    else:
        sharpe = 0.0

    # Sortino (annualized, downside-only)
    down_returns = daily_returns[daily_returns < 0]
    if len(down_returns) > 0 and np.std(down_returns) > 1e-10:
        sortino = np.mean(daily_returns) / np.std(down_returns) * np.sqrt(252)
    else:
        sortino = 0.0

    # Max drawdown
    running_max = np.maximum.accumulate(account_values)
    drawdowns = (account_values - running_max) / running_max
    max_drawdown = float(np.min(drawdowns))

    # Annualized return
    trading_days = len(account_values) / max(periods_per_day, 1)
    ann_return = (1 + total_return) ** (252 / max(trading_days, 1)) - 1

    # Calmar
    calmar = ann_return / abs(max_drawdown) if max_drawdown != 0 else 0.0

    # Win rate (daily)
    win_rate = float(np.mean(daily_returns > 0)) if len(daily_returns) > 0 else 0.0

    return {
        "final_return": float(total_return),
        "ann_return": float(ann_return),
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "calmar": float(calmar),
        "max_drawdown": max_drawdown,
        "win_rate": win_rate,
        "trading_days": float(trading_days),
    }


# ── Backtester ──────────────────────────────────────────────────────────────

class FinRLBacktester:
    """Simulate FinRL's StockTradingEnv with a loaded actor.

    Replicates the env step logic from FinRL_PaperTrading_v2.py's
    DRLAgent.DRL_prediction() and StockTradingEnv.
    """

    def __init__(
        self,
        initial_capital: float = 100_000,
        max_stock: int = 100,
        buy_cost_pct: float = 0.001,
        sell_cost_pct: float = 0.001,
        state_dim: int = 322,
        action_dim: int = 29,
        net_dims: list[int] | None = None,
        turbulence_thresh: float = 99.0,
        device: str = "cpu",
    ):
        self.initial_capital = initial_capital
        self.max_stock = max_stock
        self.buy_cost_pct = buy_cost_pct
        self.sell_cost_pct = sell_cost_pct
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.net_dims = net_dims or [32, 16]
        self.turbulence_thresh = turbulence_thresh
        self.device = device
        self.cash_norm = 2**-12 * (1_000_000 / initial_capital)

    def run(
        self,
        checkpoint_path: str,
        price_array: np.ndarray,
        tech_array: np.ndarray,
        turbulence_array: np.ndarray,
        dates: np.ndarray | None = None,
    ) -> FinRLBacktestResult:
        """Run offline backtest through the FinRL environment.

        Parameters
        ----------
        checkpoint_path : path to actor.pth
        price_array : (n_steps, n_stocks) close prices
        tech_array : (n_steps, n_stocks * n_indicators) technical features
        turbulence_array : (n_steps,) turbulence/vix values
        dates : optional (n_steps,) date labels

        Returns FinRLBacktestResult with portfolio values and metrics.
        """
        # Load actor
        actor = _ActorPPO(self.state_dim, self.net_dims, self.action_dim).to(self.device)
        sd = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        actor.load_state_dict(sd, strict=True)
        actor.eval()
        log.info("Loaded FinRL actor from %s", checkpoint_path)

        n_steps = price_array.shape[0]
        n_stocks = price_array.shape[1]

        # Initialize env state
        amount = self.initial_capital
        stocks = np.zeros(n_stocks, dtype=np.float32)
        stocks_cd = np.zeros(n_stocks, dtype=np.float32)

        account_values = [amount]
        action_history = []

        with torch.no_grad():
            for step in range(n_steps):
                prices = price_array[step].astype(np.float32)
                tech = tech_array[step].astype(np.float32)
                turb = float(turbulence_array[step])

                # Build state (matches FinRL StockTradingEnv.get_state)
                state = self._build_state(amount, stocks, stocks_cd, prices, tech, turb)
                state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device)
                action_t = actor(state_t.unsqueeze(0)).squeeze(0)
                raw_actions = action_t.cpu().numpy()
                action_int = (raw_actions * self.max_stock).astype(int)

                # Check turbulence
                if turb >= self.turbulence_thresh:
                    # Sell everything
                    for i in range(n_stocks):
                        if stocks[i] > 0:
                            sell_qty = int(stocks[i])
                            amount += prices[i] * sell_qty * (1 - self.sell_cost_pct)
                            stocks[i] = 0
                    action_int = np.zeros_like(action_int)
                else:
                    # Execute sell first, then buy (FinRL convention)
                    for i in range(n_stocks):
                        act = int(action_int[i])
                        if act < 0:  # sell
                            sell_qty = min(int(stocks[i]), -act)
                            if sell_qty > 0:
                                amount += prices[i] * sell_qty * (1 - self.sell_cost_pct)
                                stocks[i] -= sell_qty
                                stocks_cd[i] = 0

                    for i in range(n_stocks):
                        act = int(action_int[i])
                        if act > 0:  # buy
                            affordable = int(amount // (prices[i] * (1 + self.buy_cost_pct))) if prices[i] > 0 else 0
                            buy_qty = min(act, affordable)
                            if buy_qty > 0:
                                amount -= prices[i] * buy_qty * (1 + self.buy_cost_pct)
                                stocks[i] += buy_qty
                                stocks_cd[i] = 0

                # Update cooldown
                stocks_cd += 1

                # Record portfolio value
                total_asset = amount + (prices * stocks).sum()
                account_values.append(float(total_asset))
                action_history.append(action_int.copy())

        account_values = np.array(account_values, dtype=np.float64)
        action_history = np.array(action_history)

        # Compute metrics
        # If intraday (1-min), periods_per_day=390; if daily, =1
        # Detect from data density vs dates
        periods_per_day = 1  # default; caller can override
        metrics = compute_finrl_metrics(account_values, periods_per_day)

        # Daily returns (for daily data)
        daily_returns = np.diff(account_values) / account_values[:-1]
        daily_returns = np.nan_to_num(daily_returns, nan=0.0)

        return FinRLBacktestResult(
            account_values=account_values,
            daily_returns=daily_returns,
            dates=dates,
            action_history=action_history,
            **metrics,
        )

    def _build_state(
        self,
        cash: float,
        stocks: np.ndarray,
        stocks_cd: np.ndarray,
        prices: np.ndarray,
        tech: np.ndarray,
        turbulence: float,
    ) -> np.ndarray:
        """Build state vector matching FinRL StockTradingEnv.get_state()."""
        turb_scaled = (_sigmoid_sign(
            np.array([turbulence], dtype=np.float32),
            self.turbulence_thresh,
        ) * 2**-5).astype(np.float32)

        turb_bool = np.array(
            [1.0 if turbulence >= self.turbulence_thresh else 0.0],
            dtype=np.float32,
        )

        state = np.concatenate([
            np.array([cash * self.cash_norm], dtype=np.float32),
            turb_scaled,
            turb_bool,
            prices.astype(np.float32) * np.float32(2**-6),
            stocks.astype(np.float32) * np.float32(2**-6),
            stocks_cd.astype(np.float32),
            tech.astype(np.float32) * np.float32(2**-7),
        ]).astype(np.float32)

        return np.nan_to_num(state, nan=0.0, posinf=0.0, neginf=0.0)
