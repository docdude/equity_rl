"""Standalone backtester using the ElegantRL adapter.

No ElegantRL dependency — only torch + numpy.  Replicates the
StockTradingVecEnv trading simulation for offline evaluation / Streamlit UI.

Usage (programmatic):
    from backtester import Backtester, load_npz_data

    close, tech, dates = load_npz_data("datasets/alpaca_stock_data.numpy.npz")
    bt = Backtester(initial_amount=1e6, max_stock=100, cost_pct=0.001)
    results = bt.run(
        checkpoint_path="split_4/actor__....pt",
        vec_normalize_path="split_4/vec_normalize.pt",
        close_ary=close[test_indices],
        tech_ary=tech[test_indices],
        dates=dates[test_indices] if dates is not None else None,
    )

Usage (CLI):
    python backtester.py \\
        --checkpoint split_4/actor__000001450680_00236.741.pt \\
        --vec-normalize split_4/vec_normalize.pt \\
        --npz datasets/alpaca_stock_data.numpy.npz \\
        --meta split_4_meta.json
"""
from __future__ import annotations

import json
import argparse
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Standalone ActorPPO (identical to elegantrl_adapter._ActorPPO)
# ─────────────────────────────────────────────────────────────────────────────

class _ActorPPO(nn.Module):
    def __init__(self, state_dim: int, net_dims: list[int], action_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            *[layer for d_in, d_out in zip(
                [state_dim, *net_dims], [*net_dims, action_dim])
              for layer in (nn.Linear(d_in, d_out), nn.GELU())
            ][:-1]
        )
        self.register_buffer("state_avg", torch.zeros(state_dim))
        self.register_buffer("state_std", torch.ones(state_dim))
        self.register_buffer("action_std_log", torch.zeros(1, action_dim))

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        state = (state - self.state_avg) / self.state_std
        return self.net(state).tanh()


# ─────────────────────────────────────────────────────────────────────────────
# VecNormalize loader
# ─────────────────────────────────────────────────────────────────────────────

def _load_vec_normalize(path: str, device: str = "cpu") -> dict:
    state = torch.load(path, map_location=device, weights_only=False)
    obs_rms = state["obs_rms"]
    mean = obs_rms["mean"].to(device).float()
    var = obs_rms["var"].to(device).float()
    std = torch.sqrt(var + 1e-4)
    clip_obs = state.get("clip_obs", 10.0)
    return {"mean": mean, "std": std, "clip_obs": clip_obs}


def _normalize_obs(state: torch.Tensor, norm: dict) -> torch.Tensor:
    return torch.clamp(
        (state - norm["mean"]) / norm["std"],
        -norm["clip_obs"], norm["clip_obs"],
    )


# ─────────────────────────────────────────────────────────────────────────────
# DJIA baseline
# ─────────────────────────────────────────────────────────────────────────────

def fetch_djia_baseline(
    start_date: str,
    end_date: str,
    initial_amount: float = 1e6,
) -> tuple[np.ndarray | None, float | None]:
    """Fetch DJIA close prices via yfinance.

    Returns (account_values, total_return_pct) normalised to initial_amount,
    or (None, None) on failure.  Uses the same date range as
    eval_all_checkpoints (yfinance exclusive end — no buffer added).
    """
    try:
        import yfinance as yf
        df = yf.download("^DJI", start=start_date, end=end_date, auto_adjust=True, progress=False)
        if df.empty:
            return None, None
        close = df["Close"].values.flatten()
        values = close / close[0] * initial_amount
        ret = float((values[-1] / initial_amount - 1) * 100)
        return values, ret
    except Exception as e:
        log.warning("DJIA baseline not available: %s", e)
        return None, None


def compare_to_baseline(
    account_values: np.ndarray,
    baseline_values: np.ndarray,
    baseline_return: float,
    final_return_pct: float,
) -> dict:
    """Compute alpha, first beat day, days beating, pct beating."""
    alpha = final_return_pct - baseline_return

    strategy_pct = (account_values / account_values[0] - 1) * 100
    baseline_pct = (baseline_values / baseline_values[0] - 1) * 100

    min_len = min(len(strategy_pct), len(baseline_pct))
    beating_mask = strategy_pct[:min_len] > baseline_pct[:min_len]

    if beating_mask.any():
        first_beat_day = int(np.argmax(beating_mask))
        days_beating = int(beating_mask.sum())
        pct_beating = days_beating / min_len * 100
    else:
        first_beat_day = -1
        days_beating = 0
        pct_beating = 0.0

    return {
        "alpha": float(alpha),
        "first_beat_day": first_beat_day,
        "days_beating": days_beating,
        "pct_beating": float(pct_beating),
        "baseline_values": baseline_values,
        "baseline_return": float(baseline_return),
    }


def fetch_djia_baseline_segments(
    segment_date_ranges: list[tuple[str, str]],
    segment_boundaries: list[int],
    total_account_len: int,
    initial_amount: float = 1e6,
) -> tuple[np.ndarray | None, float | None]:
    """Fetch DJIA per CPCV segment and chain daily returns.

    Matches eval_all_checkpoints methodology: resample DJIA account values
    to match each segment's day count, then derive daily returns from the
    resampled curve and chain via cumprod.

    Returns (account_values, total_return_pct) or (None, None) on failure.
    """
    try:
        import yfinance as yf

        # Segment day counts: number of trading days (including start day)
        # account_values layout: [initial, seg0_returns..., seg1_returns..., ...]
        # seg_lens[i] = number of account_values entries in segment i
        starts = [0] + segment_boundaries
        ends = segment_boundaries + [total_account_len]
        seg_lens = [e - s for s, e in zip(starts, ends)]

        all_daily_returns = []
        for i, ((start_d, end_d), seg_len) in enumerate(zip(segment_date_ranges, seg_lens)):
            # num_days = trading days in this segment (matching eval_all_checkpoints)
            # For first seg: seg_len entries in account_values = 1 initial + (num_days-1) returns
            # So num_days = seg_len for first segment.
            # For subsequent: seg_len entries = seg_len returns → num_days = seg_len + 1
            if i == 0:
                num_days = seg_len              # includes the initial value point
            else:
                num_days = seg_len + 1          # seg_len is pure returns

            df = yf.download(
                "^DJI", start=start_d, end=end_d,
                auto_adjust=True, progress=False,
            )
            if df.empty or len(df) < 2:
                all_daily_returns.append(np.zeros(max(num_days - 1, 1)))
                continue

            close = df["Close"].values.flatten()
            # Resample account values to num_days points (eval_all method)
            bv = close / close[0] * initial_amount
            bv_x = np.linspace(0, num_days - 1, len(bv))
            bv_resampled = np.interp(np.arange(num_days), bv_x, bv)
            seg_bl_rets = np.diff(bv_resampled) / (bv_resampled[:-1] + 1e-9)
            all_daily_returns.append(seg_bl_rets)

        combined = np.concatenate(all_daily_returns)
        values = initial_amount * np.concatenate([[1.0], np.cumprod(1 + combined)])
        total_return = float((values[-1] / initial_amount - 1) * 100)
        return values, total_return
    except Exception as e:
        log.warning("DJIA segment baseline not available: %s", e)
        return None, None


def compute_equal_weight_baseline(
    close_ary: np.ndarray,
    test_indices: np.ndarray,
    initial_amount: float = 1e6,
) -> tuple[np.ndarray, float]:
    """Equal-weight buy-and-hold of the same stocks the model trades.

    Computes daily equal-weight portfolio returns from close_ary over the
    test_indices, splitting into contiguous segments and chaining returns.
    This is the correct apples-to-apples baseline: same stocks, same dates.

    Returns (account_values, total_return_pct).
    """
    segments = _split_contiguous_segments(test_indices)
    all_daily_returns = []
    for seg_indices in segments:
        seg_close = close_ary[seg_indices]           # (T, n_stocks)
        # Daily return per stock, then equal-weight average
        stock_returns = np.diff(seg_close, axis=0) / (seg_close[:-1] + 1e-12)
        ew_daily = np.mean(stock_returns, axis=1)    # (T-1,)
        all_daily_returns.append(ew_daily)

    combined = np.concatenate(all_daily_returns)
    values = initial_amount * np.concatenate([[1.0], np.cumprod(1 + combined)])
    total_return = float((values[-1] / initial_amount - 1) * 100)
    return values, total_return


# ─────────────────────────────────────────────────────────────────────────────
# Data loader
# ─────────────────────────────────────────────────────────────────────────────

def load_npz_data(
    npz_path: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, list[str] | None]:
    """Load close_ary, tech_ary, optionally dates_ary and tickers_ary from an NPZ file."""
    ary = np.load(npz_path, allow_pickle=True)
    close = ary["close_ary"]
    tech = ary["tech_ary"]
    dates = ary["dates_ary"] if "dates_ary" in ary else None
    tickers = list(ary["tickers_ary"]) if "tickers_ary" in ary else None
    return close, tech, dates, tickers


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class BacktestResult:
    """All outputs from a single backtest run."""

    account_values: np.ndarray
    daily_returns: np.ndarray
    dates: np.ndarray | None

    # Scalar metrics
    final_return: float        # (final / initial) - 1
    ann_return: float          # annualised
    sharpe: float              # annualised, risk-free = 0
    sortino: float             # annualised, downside-only
    calmar: float              # ann_return / |max_drawdown|
    max_drawdown: float        # worst peak-to-trough (negative)
    win_rate: float            # fraction of positive-return days

    # Per-day tracking
    shares_history: np.ndarray       # (n_days+1, n_stocks)
    cash_history: np.ndarray         # (n_days+1,)
    cash_pct: np.ndarray | None      # cash / total_asset per day (computed per-segment)
    actions_history: np.ndarray      # (n_days, n_stocks)  raw continuous
    action_int_history: np.ndarray   # (n_days, n_stocks)  scaled integer

    # Segment info for non-contiguous test sets (CPCV K>=2)
    segment_boundaries: list[int] = field(default_factory=list)  # indices into account_values where segments meet
    segment_date_ranges: list[tuple[str, str]] = field(default_factory=list)  # (start, end) per segment

    # DJIA baseline comparison (None if baseline not available)
    alpha: float | None = None              # strategy return - DJIA return (%)
    first_beat_day: int | None = None       # first day strategy > DJIA (-1 = never)
    days_beating: int | None = None         # total days strategy > DJIA
    pct_beating: float | None = None        # % of days beating
    baseline_values: np.ndarray | None = None
    baseline_return: float | None = None    # DJIA total return (%)


def compute_metrics(account_values: np.ndarray) -> dict:
    """Compute Sharpe, Sortino, Calmar, MaxDD, etc. from account values."""
    daily_returns = np.diff(account_values) / (account_values[:-1] + 1e-9)

    final_return = float((account_values[-1] / account_values[0]) - 1.0)

    sharpe = float(
        (np.mean(daily_returns) / (np.std(daily_returns) + 1e-8)) * np.sqrt(252)
    )

    neg_returns = daily_returns[daily_returns < 0]
    downside_std = np.std(neg_returns) if len(neg_returns) > 0 else 1e-9
    sortino = float(
        (np.mean(daily_returns) / (downside_std + 1e-9)) * np.sqrt(252)
    )

    peak = np.maximum.accumulate(account_values)
    drawdown = (account_values - peak) / peak
    max_drawdown = float(drawdown.min())

    n_days = max(len(daily_returns), 1)
    ann_return = float((1 + final_return) ** (252 / n_days) - 1)
    calmar = float(ann_return / (abs(max_drawdown) + 1e-9))

    win_rate = float(np.mean(daily_returns > 0)) if len(daily_returns) > 0 else 0.0

    return {
        "daily_returns": daily_returns,
        "final_return": final_return,
        "ann_return": ann_return,
        "sharpe": sharpe,
        "sortino": sortino,
        "calmar": calmar,
        "max_drawdown": max_drawdown,
        "win_rate": win_rate,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Backtester
# ─────────────────────────────────────────────────────────────────────────────

class Backtester:
    """Standalone trading simulation that mirrors StockTradingVecEnv logic.

    Parameters
    ----------
    initial_amount : float
        Starting cash.
    max_stock : int
        Action scaling factor (action * max_stock → share count).
    cost_pct : float
        Transaction cost as fraction of trade value.
    state_dim, action_dim, net_dims : int / list
        Actor network architecture (must match training).
    deadzone : float
        Actions with |a| < deadzone are zeroed (matches env's ±0.1 filter).
    device : str
        'cpu' or 'cuda:N'.
    """

    def __init__(
        self,
        initial_amount: float = 1e6,
        max_stock: int = 100,
        cost_pct: float = 1e-3,
        state_dim: int = 283,
        action_dim: int = 28,
        net_dims: list[int] | None = None,
        deadzone: float = 0.1,
        device: str = "cpu",
    ):
        self.initial_amount = initial_amount
        self.max_stock = max_stock
        self.cost_pct = cost_pct
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.net_dims = net_dims or [512, 256]
        self.deadzone = deadzone
        self.device = device

    # ── observation builder (matches StockTradingVecEnv.get_state) ──────

    def _load_actor(self, checkpoint_path: str) -> _ActorPPO:
        """Load actor from state_dict or full model save.

        Tries weights_only=True first (state_dict).  Falls back to
        weights_only=False (full pickle) and extracts the state_dict.
        """
        try:
            sd = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
            actor = _ActorPPO(self.state_dim, self.net_dims, self.action_dim).to(self.device)
            actor.load_state_dict(sd, strict=True)
            log.info("Loaded state_dict from %s", checkpoint_path)
            return actor
        except Exception:
            pass

        # Full model pickle — extract state_dict
        full_model = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        actor = _ActorPPO(self.state_dim, self.net_dims, self.action_dim).to(self.device)
        actor.load_state_dict(full_model.state_dict(), strict=True)
        log.info("Loaded full model from %s (extracted state_dict)", checkpoint_path)
        return actor

    @staticmethod
    def build_observation(
        cash: float,
        shares: np.ndarray,
        close: np.ndarray,
        tech: np.ndarray,
    ) -> np.ndarray:
        amount_feat = np.tanh(np.float32(cash) * 2**-18).reshape(1)
        shares_feat = np.tanh(shares.astype(np.float32) * 2**-10)
        close_feat = close.astype(np.float32) * 2**-7
        tech_feat = tech.astype(np.float32) * 2**-6
        return np.concatenate([amount_feat, shares_feat, close_feat, tech_feat]).astype(
            np.float32
        )

    # ── main entry point ────────────────────────────────────────────────

    def run(
        self,
        checkpoint_path: str,
        close_ary: np.ndarray,
        tech_ary: np.ndarray,
        vec_normalize_path: str | None = None,
        dates: np.ndarray | None = None,
    ) -> BacktestResult:
        """Run a backtest over the provided data.

        Parameters
        ----------
        checkpoint_path : str
            Path to actor state_dict (.pt).
        close_ary : np.ndarray, shape (n_days, n_stocks)
            Adjusted close prices for the evaluation period.
        tech_ary : np.ndarray, shape (n_days, n_tech)
            Technical indicators, aligned with close_ary rows.
        vec_normalize_path : str, optional
            Path to VecNormalize .pt file.
        dates : np.ndarray, optional
            Date strings aligned with close_ary rows.

        Returns
        -------
        BacktestResult
        """
        n_days, n_stocks = close_ary.shape
        assert n_stocks == self.action_dim, (
            f"close_ary has {n_stocks} stocks but action_dim={self.action_dim}"
        )

        # Load actor — supports both state_dict (.pt) and full model saves
        actor = self._load_actor(checkpoint_path)
        actor.eval()

        # Load VecNormalize
        normalizer = None
        if vec_normalize_path:
            normalizer = _load_vec_normalize(vec_normalize_path, self.device)

        # Initialise portfolio
        cash = self.initial_amount
        shares = np.zeros(n_stocks, dtype=np.float32)

        # Tracking arrays
        cash_history = [cash]
        shares_history = [shares.copy()]
        actions_history = []
        action_int_history = []
        account_values = [self.initial_amount]

        # Simulate day by day (day 0 is the initial state, trading on days 1..n-1)
        for day in range(1, n_days):
            # Build observation from PREVIOUS day's close (matches env: state
            # generated at end of previous step / at reset for day 0).
            obs = self.build_observation(cash, shares, close_ary[day - 1], tech_ary[day - 1])
            state_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)

            if normalizer:
                state_t = _normalize_obs(state_t, normalizer)

            with torch.no_grad():
                action_t = actor(state_t.unsqueeze(0)).squeeze(0)
            raw_action = action_t.cpu().numpy()  # in [-1, 1]

            # Apply deadzone (matches env)
            action = raw_action.copy()
            action[(action > -self.deadzone) & (action < self.deadzone)] = 0.0
            action_int = (action * self.max_stock).astype(int)

            actions_history.append(raw_action.copy())
            action_int_history.append(action_int.copy())

            # Execute trades on today's close price
            today_close = close_ary[day]

            # ── Sells first (matches env: iterate stocks, sell before buy) ──
            for i in range(n_stocks):
                if action_int[i] < 0 and shares[i] > 0:
                    sell_qty = min(int(shares[i]), -int(action_int[i]))
                    if sell_qty > 0:
                        cash += today_close[i] * sell_qty * (1 - self.cost_pct)
                        shares[i] -= sell_qty

            # ── Buys (clamped to affordable) ────────────────────────────────
            for i in range(n_stocks):
                if action_int[i] > 0:
                    price = today_close[i]
                    if price <= 0:
                        continue
                    max_affordable = int(max(cash, 0) // price)
                    buy_qty = min(max_affordable, int(action_int[i]))
                    if buy_qty > 0:
                        cash -= price * buy_qty * (1 + self.cost_pct)
                        shares[i] += buy_qty

            # Track
            total_asset = float((today_close * shares).sum() + cash)
            account_values.append(total_asset)
            cash_history.append(cash)
            shares_history.append(shares.copy())

        account_values = np.array(account_values)
        metrics = compute_metrics(account_values)

        return BacktestResult(
            account_values=account_values,
            daily_returns=metrics["daily_returns"],
            dates=dates,
            final_return=metrics["final_return"],
            ann_return=metrics["ann_return"],
            sharpe=metrics["sharpe"],
            sortino=metrics["sortino"],
            calmar=metrics["calmar"],
            max_drawdown=metrics["max_drawdown"],
            win_rate=metrics["win_rate"],
            shares_history=np.array(shares_history),
            cash_history=np.array(cash_history),
            cash_pct=np.array(cash_history) / (account_values + 1e-9),
            actions_history=np.array(actions_history),
            action_int_history=np.array(action_int_history),
        )

    def run_segments(
        self,
        checkpoint_path: str,
        close_ary: np.ndarray,
        tech_ary: np.ndarray,
        test_indices: np.ndarray,
        vec_normalize_path: str | None = None,
        dates: np.ndarray | None = None,
    ) -> BacktestResult:
        """Run backtest on potentially non-contiguous test indices.

        Splits indices into contiguous segments, runs each independently,
        then chains daily returns — matching eval_all_checkpoints logic.
        """
        segments = _split_contiguous_segments(test_indices)
        all_daily_returns = []
        all_dates = []
        all_shares = []
        all_cash = []
        all_cash_pct = []
        all_actions = []
        all_action_int = []
        segment_boundaries = []   # account_values index where each new segment starts
        segment_date_ranges = []  # (start_date, end_date) per segment
        cumulative_len = 0        # tracks position in chained account_values

        for seg_indices in segments:
            seg_close = close_ary[seg_indices]
            seg_tech = tech_ary[seg_indices]
            seg_dates = dates[seg_indices] if dates is not None else None

            result = self.run(
                checkpoint_path=checkpoint_path,
                close_ary=seg_close,
                tech_ary=seg_tech,
                vec_normalize_path=vec_normalize_path,
                dates=seg_dates,
            )

            n_returns = len(result.daily_returns)
            if cumulative_len > 0:
                # Mark where this segment starts in the chained account_values
                # +1 because account_values[0] is the initial value
                segment_boundaries.append(cumulative_len + 1)
            cumulative_len += n_returns

            if seg_dates is not None:
                segment_date_ranges.append((str(seg_dates[0]), str(seg_dates[-1])))

            all_daily_returns.append(result.daily_returns)
            if seg_dates is not None:
                # Skip first date (it's the initial state, no return)
                all_dates.append(seg_dates[1:])
            all_shares.append(result.shares_history[1:])
            all_cash.append(result.cash_history[1:])
            # Cash % computed from per-segment raw values (correct)
            seg_cash_pct = (result.cash_history[1:]
                           / (result.account_values[1:] + 1e-9))
            all_cash_pct.append(seg_cash_pct)
            all_actions.append(result.actions_history)
            all_action_int.append(result.action_int_history)

        daily_returns = np.concatenate(all_daily_returns)
        account_values = self.initial_amount * np.concatenate(
            [[1.0], np.cumprod(1 + daily_returns)]
        )
        metrics = compute_metrics(account_values)

        combined_dates = np.concatenate(all_dates) if all_dates else None

        return BacktestResult(
            account_values=account_values,
            daily_returns=daily_returns,
            dates=combined_dates,
            final_return=metrics["final_return"],
            ann_return=metrics["ann_return"],
            sharpe=metrics["sharpe"],
            sortino=metrics["sortino"],
            calmar=metrics["calmar"],
            max_drawdown=metrics["max_drawdown"],
            win_rate=metrics["win_rate"],
            shares_history=np.concatenate(all_shares),
            cash_history=np.concatenate(all_cash),
            cash_pct=np.concatenate(all_cash_pct),
            actions_history=np.concatenate(all_actions),
            action_int_history=np.concatenate(all_action_int),
            segment_boundaries=segment_boundaries,
            segment_date_ranges=segment_date_ranges,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Segment helper (from eval_all_checkpoints)
# ─────────────────────────────────────────────────────────────────────────────

def _split_contiguous_segments(indices: np.ndarray) -> list[np.ndarray]:
    """Split sorted index array into contiguous runs."""
    indices = np.sort(indices)
    if len(indices) == 0:
        return []
    breaks = np.where(np.diff(indices) > 1)[0]
    if len(breaks) == 0:
        return [indices]
    segments = []
    start = 0
    for b in breaks:
        segments.append(indices[start : b + 1])
        start = b + 1
    segments.append(indices[start:])
    return segments


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Standalone backtester (no ElegantRL)")
    parser.add_argument("--checkpoint", required=True, help="Actor state_dict .pt file")
    parser.add_argument("--vec-normalize", default=None, help="VecNormalize .pt file")
    parser.add_argument("--npz", required=True, help="Dataset NPZ (close_ary, tech_ary, dates_ary)")
    parser.add_argument("--meta", default=None, help="split_meta.json with test_indices")
    parser.add_argument("--beg", type=int, default=None, help="Start index (if no meta)")
    parser.add_argument("--end", type=int, default=None, help="End index (if no meta)")
    parser.add_argument("--initial-amount", type=float, default=1e6)
    parser.add_argument("--max-stock", type=int, default=100)
    parser.add_argument("--cost-pct", type=float, default=1e-3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--csv", default=None, help="Save account values to CSV")
    parser.add_argument("--no-baseline", action="store_true", help="Skip DJIA baseline")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    close, tech, dates, _tickers = load_npz_data(args.npz)
    log.info("Data: %d days × %d stocks", *close.shape)

    bt = Backtester(
        initial_amount=args.initial_amount,
        max_stock=args.max_stock,
        cost_pct=args.cost_pct,
        action_dim=close.shape[1],
        device=args.device,
    )

    if args.meta:
        with open(args.meta) as f:
            meta = json.load(f)
        test_indices = np.array(meta["test_indices"])
        log.info("Test indices from meta: %d days (%d segments)",
                 len(test_indices), len(_split_contiguous_segments(test_indices)))
        result = bt.run_segments(
            checkpoint_path=args.checkpoint,
            close_ary=close,
            tech_ary=tech,
            test_indices=test_indices,
            vec_normalize_path=args.vec_normalize,
            dates=dates,
        )
    else:
        beg = args.beg or 0
        end = args.end or close.shape[0]
        log.info("Test period: [%d, %d) = %d days", beg, end, end - beg)
        result = bt.run(
            checkpoint_path=args.checkpoint,
            close_ary=close[beg:end],
            tech_ary=tech[beg:end],
            vec_normalize_path=args.vec_normalize,
            dates=dates[beg:end] if dates is not None else None,
        )

    # Print summary
    print("\n" + "=" * 60)
    print("BACKTEST RESULTS")
    print("=" * 60)
    print(f"  Final Return:    {result.final_return * 100:+.2f}%")
    print(f"  Ann. Return:     {result.ann_return * 100:+.2f}%")
    print(f"  Sharpe:          {result.sharpe:.3f}")
    print(f"  Sortino:         {result.sortino:.3f}")
    print(f"  Calmar:          {result.calmar:.3f}")
    print(f"  Max Drawdown:    {result.max_drawdown * 100:.2f}%")
    print(f"  Win Rate:        {result.win_rate * 100:.1f}%")
    print(f"  Trading Days:    {len(result.daily_returns)}")
    if result.segment_boundaries:
        print(f"  Segments:        {len(result.segment_boundaries) + 1} "
              f"(boundaries at indices {result.segment_boundaries})")
        for i, (s, e) in enumerate(result.segment_date_ranges):
            print(f"    Segment {i}: {s} → {e}")

    # Compute EW buy-and-hold baseline (same stocks, same dates)
    if not args.no_baseline:
        _ew_indices = test_indices if args.meta else np.arange(beg, end)
        ew_values, ew_return = compute_equal_weight_baseline(
            close, _ew_indices, args.initial_amount,
        )
        ew_bl = compare_to_baseline(
            result.account_values, ew_values, ew_return,
            result.final_return * 100,
        )
        print(f"  --- vs EW Buy-Hold (same stocks) ---")
        print(f"  EW Return:       {ew_bl['baseline_return']:+.2f}%")
        print(f"  Alpha:           {ew_bl['alpha']:+.2f}%")
        print(f"  First Beat Day:  {ew_bl['first_beat_day']}")
        print(f"  Days Beating:    {ew_bl['days_beating']}/{len(result.daily_returns)} ({ew_bl['pct_beating']:.1f}%)")

    # Compute DJIA baseline if dates available
    if not args.no_baseline and result.dates is not None and len(result.dates) > 0:
        if result.segment_date_ranges:
            log.info("Fetching DJIA baseline per segment (%d segments) ...",
                     len(result.segment_date_ranges))
            bl_values, bl_return = fetch_djia_baseline_segments(
                result.segment_date_ranges,
                result.segment_boundaries,
                len(result.account_values),
                args.initial_amount,
            )
        else:
            start_d = str(result.dates[0])[:10]
            end_d = str(result.dates[-1])[:10]
            log.info("Fetching DJIA baseline %s to %s ...", start_d, end_d)
            bl_values, bl_return = fetch_djia_baseline(start_d, end_d, args.initial_amount)
            if bl_values is not None:
                # Resample account values, then derive returns (eval_all method)
                bv = bl_values
                bv_x = np.linspace(0, len(result.account_values) - 1, len(bv))
                bl_values = np.interp(np.arange(len(result.account_values)), bv_x, bv)
        if bl_values is not None:
            bl = compare_to_baseline(
                result.account_values, bl_values, bl_return,
                result.final_return * 100,
            )
            result.alpha = bl["alpha"]
            result.first_beat_day = bl["first_beat_day"]
            result.days_beating = bl["days_beating"]
            result.pct_beating = bl["pct_beating"]
            result.baseline_values = bl_values
            result.baseline_return = bl["baseline_return"]
            print(f"  --- vs DJIA ---")
            print(f"  DJIA Return:     {result.baseline_return:+.2f}%")
            print(f"  Alpha:           {result.alpha:+.2f}%")
            print(f"  First Beat Day:  {result.first_beat_day}")
            print(f"  Days Beating:    {result.days_beating}/{len(result.daily_returns)} ({result.pct_beating:.1f}%)")

    print("=" * 60)

    if args.csv:
        import pandas as pd
        df = pd.DataFrame({
            "account_value": result.account_values,
        })
        if result.dates is not None and len(result.dates) == len(result.account_values) - 1:
            df["date"] = ["start"] + result.dates.tolist()
        df.to_csv(args.csv, index=False)
        log.info("Saved account values to %s", args.csv)


if __name__ == "__main__":
    main()
