"""Ensemble backtester — turbulence-based regime blending of N actor models.

Loads multiple ElegantRL actors, runs all per timestep, classifies the market
regime from turbulence, and blends actions with regime-dependent weights.
Returns a standard BacktestResult so all downstream views (analytics,
performance, risk) work unchanged.

Two regime classification modes:
  - **fixed**: Static turbulence thresholds (P50, P90 defaults).
  - **adaptive**: Quantile-based, matching FinRL ensemble training script.
    Computes in-sample turbulence quantiles, then at each timestep compares
    a rolling mean against the in-sample P90 to dynamically tighten or
    loosen regime boundaries.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import torch

from rl_models.backtesters.backtester_rl import (
    _ActorPPO,
    _load_vec_normalize,
    _normalize_obs,
    _split_contiguous_segments,
    BacktestResult,
    Backtester,
    compute_metrics,
)

log = logging.getLogger(__name__)

# ── Turbulence column in tech_ary ────────────────────────────────────────
# Layout: 8 indicators × 28 stocks (224) + vix (1) + turbulence (1) = 226
TURBULENCE_COL = 225

# ── Regime enum ──────────────────────────────────────────────────────────
REGIME_LOW = 0
REGIME_MED = 1
REGIME_HIGH = 2
REGIME_NAMES = {REGIME_LOW: "low", REGIME_MED: "medium", REGIME_HIGH: "high"}

# ── Default weight tables ────────────────────────────────────────────────
# Keys: regime int → list of weights (order matches model list)
# Split 1 = ultra-defensive, Split 4 = growth, Split 7 = best risk-adjusted
DEFAULT_WEIGHTS_3MODEL = {
    REGIME_LOW:  [0.10, 0.50, 0.40],   # let growth engine run
    REGIME_MED:  [0.20, 0.30, 0.50],   # lean on best risk-adjusted
    REGIME_HIGH: [0.50, 0.10, 0.40],   # defensive + risk-adjusted
}

DEFAULT_TURBULENCE_THRESHOLDS = (16.40, 58.11)  # P50, P90 from training data


# ── Adaptive Turbulence Classifier ───────────────────────────────────────

class AdaptiveTurbulenceClassifier:
    """Quantile-based adaptive regime classifier (matches FinRL ensemble logic).

    At each timestep, maintains a rolling window of recent turbulence and
    compares the rolling mean against in-sample quantiles to dynamically
    adjust regime boundaries.

    Logic (from FinRL ensemble training):
        insample_threshold = quantile(insample_turbulence, quantile_high)  # P90
        if rolling_mean > insample_threshold:
            # Volatile market — tighten the circuit breaker
            effective_threshold = insample_threshold  (P90)
        else:
            # Calm market — relax the circuit breaker
            effective_threshold = quantile(insample_turbulence, 1.0)  (max)
        # Final cap at P99 to avoid extreme outlier spikes
        effective_threshold = min(effective_threshold, quantile(insample, 0.99))

    Regime classification uses the effective_threshold as the HIGH boundary
    and a lower quantile (quantile_low) as the LOW→MED boundary.

    Parameters
    ----------
    insample_turbulence : np.ndarray
        1-D array of turbulence values from the training period.
    quantile_high : float
        Upper quantile for volatile detection (default 0.90).
    quantile_low : float
        Lower quantile for low→medium boundary (default 0.50).
    quantile_cap : float
        Hard cap quantile to prevent extreme outlier thresholds (default 0.99).
    lookback : int
        Rolling window size in days for computing historical mean (default 63 ≈ 1 quarter).
    """

    def __init__(
        self,
        insample_turbulence: np.ndarray,
        quantile_high: float = 0.90,
        quantile_low: float = 0.50,
        quantile_cap: float = 0.99,
        lookback: int = 63,
    ):
        self.insample_turb = insample_turbulence.flatten()
        self.quantile_high = quantile_high
        self.quantile_low = quantile_low
        self.quantile_cap = quantile_cap
        self.lookback = lookback

        # Pre-compute in-sample quantiles
        self.insample_p_high = float(np.quantile(self.insample_turb, quantile_high))
        self.insample_p_low = float(np.quantile(self.insample_turb, quantile_low))
        self.insample_p_cap = float(np.quantile(self.insample_turb, quantile_cap))
        self.insample_max = float(np.quantile(self.insample_turb, 1.0))

        log.info(
            "AdaptiveTurbulence: P%.0f=%.2f  P%.0f=%.2f  P%.0f=%.2f  max=%.2f  lookback=%d",
            quantile_low * 100, self.insample_p_low,
            quantile_high * 100, self.insample_p_high,
            quantile_cap * 100, self.insample_p_cap,
            self.insample_max, lookback,
        )

        # Rolling buffer for test-period turbulence
        self._buffer: list[float] = []

    def reset(self):
        """Clear the rolling buffer (call between segments)."""
        self._buffer.clear()

    def classify(self, turbulence: float) -> tuple[int, float, float]:
        """Classify regime for current turbulence value.

        Uses a dual-threshold approach:
        - Rolling mean determines the *background* regime tendency (calm vs volatile)
        - Individual spikes can still trigger HIGH immediately (spike threshold = P90)

        In calm mode, the effective HIGH boundary is relaxed to a midpoint
        between P90 and P_cap so moderate turbulence stays MED but genuine
        spikes are caught. In volatile mode (rolling mean > P90), the HIGH
        boundary tightens to P90 for maximum defensiveness.

        Returns (regime_int, effective_low_threshold, effective_high_threshold).
        """
        self._buffer.append(turbulence)

        # Rolling mean over lookback window
        window = self._buffer[-self.lookback:]
        rolling_mean = float(np.mean(window))

        # Adaptive high threshold
        if rolling_mean > self.insample_p_high:
            # Volatile market — tighten to P90
            effective_high = self.insample_p_high
        else:
            # Calm market — relax to midpoint(P90, P_cap) instead of max
            # This still catches spikes while being more relaxed than full defense
            effective_high = (self.insample_p_high + self.insample_p_cap) / 2

        # Cap at P99 to avoid extreme outlier spikes
        effective_high = min(effective_high, self.insample_p_cap)

        # Low threshold: adaptive scaling proportional to effective_high
        ratio = effective_high / (self.insample_p_cap + 1e-9)
        effective_low = self.insample_p_low * ratio

        # Classify
        if turbulence >= effective_high:
            regime = REGIME_HIGH
        elif turbulence >= effective_low:
            regime = REGIME_MED
        else:
            regime = REGIME_LOW

        return regime, effective_low, effective_high


@dataclass
class EnsembleResult:
    """Extended result with per-model diagnostics."""

    # Standard result (works with all existing views)
    result: BacktestResult

    # Per-model raw actions: list of (n_days, n_stocks) arrays
    per_model_actions: list[np.ndarray] = field(default_factory=list)

    # Per-model hypothetical equity curves (each model solo)
    per_model_equity: list[np.ndarray] = field(default_factory=list)
    per_model_labels: list[str] = field(default_factory=list)
    per_model_dates: list[np.ndarray | None] = field(default_factory=list)

    # Regime timeline
    regime_history: np.ndarray | None = None        # (n_days,) ints
    turbulence_history: np.ndarray | None = None     # (n_days,) floats
    weights_used: np.ndarray | None = None           # (n_days, n_models)

    # Adaptive threshold tracking
    threshold_low_history: np.ndarray | None = None   # (n_days,) effective low thresholds
    threshold_high_history: np.ndarray | None = None  # (n_days,) effective high thresholds
    regime_mode: str = "fixed"                        # "fixed" or "adaptive"


class EnsembleBacktester:
    """Run N ElegantRL actors and blend actions by turbulence regime.

    Parameters
    ----------
    initial_amount : float
        Starting cash.
    max_stock : int
        Action scaling factor.
    cost_pct : float
        Transaction cost fraction.
    state_dim, action_dim, net_dims : int / list
        Actor architecture (must match training).
    deadzone : float
        Actions with |a| < deadzone are zeroed.
    device : str
        Torch device.
    turbulence_thresholds : tuple[float, float]
        (low→med, med→high) turbulence thresholds (used in 'fixed' mode).
    regime_weights : dict[int, list[float]]
        Regime → per-model weight list.
    turbulence_col : int
        Column index in tech_ary for turbulence.
    adaptive_classifier : AdaptiveTurbulenceClassifier, optional
        If provided, uses adaptive quantile-based regime detection instead
        of fixed thresholds.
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
        turbulence_thresholds: tuple[float, float] = DEFAULT_TURBULENCE_THRESHOLDS,
        regime_weights: dict[int, list[float]] | None = None,
        turbulence_col: int = TURBULENCE_COL,
        adaptive_classifier: AdaptiveTurbulenceClassifier | None = None,
    ):
        self.initial_amount = initial_amount
        self.max_stock = max_stock
        self.cost_pct = cost_pct
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.net_dims = net_dims or [512, 256]
        self.deadzone = deadzone
        self.device = device
        self.turb_lo, self.turb_hi = turbulence_thresholds
        self.regime_weights = regime_weights
        self.turbulence_col = turbulence_col
        self.adaptive = adaptive_classifier
        self.regime_mode = "adaptive" if adaptive_classifier else "fixed"

    # ── helpers ──────────────────────────────────────────────────────────

    def _load_actor(self, checkpoint_path: str) -> _ActorPPO:
        try:
            sd = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
            actor = _ActorPPO(self.state_dim, self.net_dims, self.action_dim).to(self.device)
            actor.load_state_dict(sd, strict=True)
            return actor
        except Exception:
            full_model = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            actor = _ActorPPO(self.state_dim, self.net_dims, self.action_dim).to(self.device)
            actor.load_state_dict(full_model.state_dict(), strict=True)
            return actor

    def _classify_regime(self, turbulence: float) -> tuple[int, float, float]:
        """Classify regime. Returns (regime, effective_low, effective_high).

        In adaptive mode, delegates to the AdaptiveTurbulenceClassifier.
        In fixed mode, uses static thresholds.
        """
        if self.adaptive:
            return self.adaptive.classify(turbulence)
        # Fixed mode
        if turbulence >= self.turb_hi:
            regime = REGIME_HIGH
        elif turbulence >= self.turb_lo:
            regime = REGIME_MED
        else:
            regime = REGIME_LOW
        return regime, self.turb_lo, self.turb_hi

    # ── main entry ───────────────────────────────────────────────────────

    def run(
        self,
        checkpoint_paths: list[str],
        close_ary: np.ndarray,
        tech_ary: np.ndarray,
        vec_normalize_paths: list[str | None],
        model_labels: list[str] | None = None,
        dates: np.ndarray | None = None,
    ) -> EnsembleResult:
        """Run ensemble backtest over the provided data.

        Parameters
        ----------
        checkpoint_paths : list[str]
            One actor checkpoint per model.
        close_ary : (n_days, n_stocks)
        tech_ary : (n_days, n_tech)
        vec_normalize_paths : list[str | None]
            One VecNormalize per model (can be None).
        model_labels : list[str], optional
            Display names for each model.
        dates : np.ndarray, optional

        Returns
        -------
        EnsembleResult
        """
        n_days, n_stocks = close_ary.shape
        n_models = len(checkpoint_paths)
        labels = model_labels or [f"Model {i}" for i in range(n_models)]

        # Validate weights
        weights = self.regime_weights or DEFAULT_WEIGHTS_3MODEL
        for regime, w in weights.items():
            if len(w) != n_models:
                raise ValueError(
                    f"Weight table regime {REGIME_NAMES.get(regime, regime)} has "
                    f"{len(w)} weights but {n_models} models provided"
                )

        # Load all actors + normalizers
        actors = []
        normalizers = []
        for i, ckpt in enumerate(checkpoint_paths):
            actor = self._load_actor(ckpt)
            actor.eval()
            actors.append(actor)

            vnp = vec_normalize_paths[i]
            norm = _load_vec_normalize(vnp, self.device) if vnp else None
            normalizers.append(norm)
            log.info("Loaded model %d: %s", i, labels[i])

        # ── Shared portfolio simulation ──────────────────────────────────
        cash = self.initial_amount
        shares = np.zeros(n_stocks, dtype=np.float32)

        # Tracking
        account_values = [self.initial_amount]
        cash_history = [cash]
        shares_history = [shares.copy()]
        actions_history = []         # blended
        action_int_history = []      # blended integer
        per_model_raw = [[] for _ in range(n_models)]
        regime_history = []
        turb_history = []
        weights_used = []
        thresh_low_history = []
        thresh_high_history = []

        # Reset adaptive classifier buffer for this segment
        if self.adaptive:
            self.adaptive.reset()

        for day in range(1, n_days):
            # Build observation from previous day
            obs = Backtester.build_observation(
                cash, shares, close_ary[day - 1], tech_ary[day - 1],
            )
            state_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)

            # Get each model's raw action
            model_actions = []
            for i in range(n_models):
                inp = state_t.clone()
                if normalizers[i]:
                    inp = _normalize_obs(inp, normalizers[i])
                with torch.no_grad():
                    act = actors[i](inp.unsqueeze(0)).squeeze(0)
                raw = act.cpu().numpy()
                model_actions.append(raw)
                per_model_raw[i].append(raw.copy())

            # Turbulence → regime → weights
            turb_val = float(tech_ary[day - 1, self.turbulence_col]) \
                if self.turbulence_col < tech_ary.shape[1] else 0.0
            regime, eff_lo, eff_hi = self._classify_regime(turb_val)
            w = np.array(weights[regime], dtype=np.float32)

            regime_history.append(regime)
            turb_history.append(turb_val)
            weights_used.append(w.copy())
            thresh_low_history.append(eff_lo)
            thresh_high_history.append(eff_hi)

            # Blend actions (weighted average of raw continuous actions)
            blended = np.zeros(n_stocks, dtype=np.float32)
            for i in range(n_models):
                blended += w[i] * model_actions[i]

            # Apply deadzone + scale
            action = blended.copy()
            action[(action > -self.deadzone) & (action < self.deadzone)] = 0.0
            action_int = (action * self.max_stock).astype(int)

            actions_history.append(blended.copy())
            action_int_history.append(action_int.copy())

            # Execute trades
            today_close = close_ary[day]

            # Sells first
            for i in range(n_stocks):
                if action_int[i] < 0 and shares[i] > 0:
                    sell_qty = min(int(shares[i]), -int(action_int[i]))
                    if sell_qty > 0:
                        cash += today_close[i] * sell_qty * (1 - self.cost_pct)
                        shares[i] -= sell_qty

            # Buys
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

            total_asset = float((today_close * shares).sum() + cash)
            account_values.append(total_asset)
            cash_history.append(cash)
            shares_history.append(shares.copy())

        account_values = np.array(account_values)
        metrics = compute_metrics(account_values)

        bt_result = BacktestResult(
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

        # ── Per-model solo equity curves (for comparison overlay) ────────
        single_bt = Backtester(
            initial_amount=self.initial_amount,
            max_stock=self.max_stock,
            cost_pct=self.cost_pct,
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            net_dims=self.net_dims,
            deadzone=self.deadzone,
            device=self.device,
        )
        per_model_equity = []
        for i, ckpt in enumerate(checkpoint_paths):
            solo = single_bt.run(
                checkpoint_path=ckpt,
                close_ary=close_ary,
                tech_ary=tech_ary,
                vec_normalize_path=vec_normalize_paths[i],
                dates=dates,
            )
            per_model_equity.append(solo.account_values)

        return EnsembleResult(
            result=bt_result,
            per_model_actions=[np.array(a) for a in per_model_raw],
            per_model_equity=per_model_equity,
            per_model_labels=labels,
            regime_history=np.array(regime_history),
            turbulence_history=np.array(turb_history),
            weights_used=np.array(weights_used),
            threshold_low_history=np.array(thresh_low_history),
            threshold_high_history=np.array(thresh_high_history),
            regime_mode=self.regime_mode,
        )

    def run_segments(
        self,
        checkpoint_paths: list[str],
        close_ary: np.ndarray,
        tech_ary: np.ndarray,
        per_model_test_indices: list[np.ndarray],
        vec_normalize_paths: list[str | None],
        model_labels: list[str] | None = None,
        dates: np.ndarray | None = None,
    ) -> EnsembleResult:
        """Run ensemble on per-model CPCV test indices with OOS masking.

        Each model has its own OOS (test) indices from CPCV. The ensemble
        trades on the UNION of all models' OOS days. On each day, only
        models whose OOS set includes that day contribute actions; other
        models are masked (weight=0) and their weights are re-normalized
        among the active models.

        Per-model solo equity curves are computed on each model's own OOS
        indices so they match standalone backtester results exactly.

        Parameters
        ----------
        checkpoint_paths : list[str]
            One actor checkpoint per model.
        close_ary : (n_days, n_stocks)
        tech_ary : (n_days, n_tech)
        per_model_test_indices : list[np.ndarray]
            Each element is the OOS index array for that model (into
            close_ary/tech_ary/dates).
        vec_normalize_paths : list[str | None]
        model_labels : list[str], optional
        dates : np.ndarray, optional
        """
        n_days_total, n_stocks = close_ary.shape
        n_models = len(checkpoint_paths)
        labels = model_labels or [f"Model {i}" for i in range(n_models)]

        if len(per_model_test_indices) != n_models:
            raise ValueError(
                f"per_model_test_indices has {len(per_model_test_indices)} entries "
                f"but {n_models} models provided"
            )

        # Validate weights
        weights = self.regime_weights or DEFAULT_WEIGHTS_3MODEL
        for regime, w in weights.items():
            if len(w) != n_models:
                raise ValueError(
                    f"Weight table regime {REGIME_NAMES.get(regime, regime)} has "
                    f"{len(w)} weights but {n_models} models provided"
                )

        # Build per-model OOS sets for O(1) lookup
        oos_sets = [set(idx.tolist()) for idx in per_model_test_indices]

        # Log IS/OOS overlap diagnostics
        for i in range(n_models):
            for j in range(i + 1, n_models):
                shared_oos = oos_sets[i] & oos_sets[j]
                log.info(
                    "OOS overlap: %s ∩ %s = %d days",
                    labels[i], labels[j], len(shared_oos),
                )

        # Union of all OOS indices → sorted trading calendar
        union_indices = sorted(set().union(*oos_sets))
        if not union_indices:
            raise ValueError("No OOS days in the union of all models' test indices")
        union_indices = np.array(union_indices, dtype=int)
        log.info(
            "Ensemble union: %d OOS days from %d models (full dataset: %d days)",
            len(union_indices), n_models, n_days_total,
        )

        # Split union into contiguous segments for gap handling
        segments = _split_contiguous_segments(union_indices)

        # Load all actors + normalizers once
        actors = []
        normalizers = []
        for i, ckpt in enumerate(checkpoint_paths):
            actor = self._load_actor(ckpt)
            actor.eval()
            actors.append(actor)
            vnp = vec_normalize_paths[i]
            norm = _load_vec_normalize(vnp, self.device) if vnp else None
            normalizers.append(norm)
            log.info("Loaded model %d: %s (OOS days: %d)", i, labels[i], len(oos_sets[i]))

        # ── Per-segment ensemble simulation ──────────────────────────────
        all_daily_returns = []
        all_dates = []
        all_shares = []
        all_cash = []
        all_cash_pct = []
        all_actions = []
        all_action_int = []
        all_regime = []
        all_turb = []
        all_weights = []
        all_thresh_lo = []
        all_thresh_hi = []
        all_per_model_actions = [[] for _ in range(n_models)]
        all_active_mask = []  # (n_days, n_models) bool — which models were active

        segment_boundaries = []
        segment_date_ranges = []
        cumulative_len = 0

        for seg_indices in segments:
            seg_close = close_ary[seg_indices]
            seg_tech = tech_ary[seg_indices]
            seg_dates = dates[seg_indices] if dates is not None else None
            n_seg_days = len(seg_indices)

            # Reset adaptive classifier buffer each segment
            if self.adaptive:
                self.adaptive.reset()

            # Portfolio state (fresh each segment — returns are chained)
            cash = self.initial_amount
            shares = np.zeros(n_stocks, dtype=np.float32)
            seg_account = [self.initial_amount]
            seg_cash_hist = [cash]
            seg_shares_hist = [shares.copy()]
            seg_actions = []
            seg_action_int = []
            seg_regime = []
            seg_turb = []
            seg_weights = []
            seg_thresh_lo = []
            seg_thresh_hi = []
            seg_per_model_act = [[] for _ in range(n_models)]
            seg_active_mask = []

            for t in range(1, n_seg_days):
                global_day = seg_indices[t]

                # Build observation from previous day
                obs = Backtester.build_observation(
                    cash, shares, seg_close[t - 1], seg_tech[t - 1],
                )
                state_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)

                # Check which models are OOS on this day
                active = np.array([global_day in oos_sets[i] for i in range(n_models)])

                # Get each model's raw action (compute all for diagnostics)
                model_actions = []
                for i in range(n_models):
                    inp = state_t.clone()
                    if normalizers[i]:
                        inp = _normalize_obs(inp, normalizers[i])
                    with torch.no_grad():
                        act = actors[i](inp.unsqueeze(0)).squeeze(0)
                    raw = act.cpu().numpy()
                    model_actions.append(raw)
                    seg_per_model_act[i].append(raw.copy())

                # Turbulence → regime → base weights
                turb_val = float(seg_tech[t - 1, self.turbulence_col]) \
                    if self.turbulence_col < seg_tech.shape[1] else 0.0
                regime, eff_lo, eff_hi = self._classify_regime(turb_val)
                base_w = np.array(weights[regime], dtype=np.float32)

                # Mask inactive models and re-normalize
                masked_w = base_w * active.astype(np.float32)
                w_sum = masked_w.sum()
                if w_sum > 0:
                    masked_w /= w_sum
                else:
                    # No model is OOS — this shouldn't happen if union is correct
                    # Fall back to equal-weight among all models
                    log.warning(
                        "Day %d (global %d): no OOS models active, using equal weights",
                        t, global_day,
                    )
                    masked_w = np.ones(n_models, dtype=np.float32) / n_models

                seg_regime.append(regime)
                seg_turb.append(turb_val)
                seg_weights.append(masked_w.copy())
                seg_thresh_lo.append(eff_lo)
                seg_thresh_hi.append(eff_hi)
                seg_active_mask.append(active.copy())

                # Blend actions (only active models contribute)
                blended = np.zeros(n_stocks, dtype=np.float32)
                for i in range(n_models):
                    blended += masked_w[i] * model_actions[i]

                # Apply deadzone + scale
                action = blended.copy()
                action[(action > -self.deadzone) & (action < self.deadzone)] = 0.0
                action_int = (action * self.max_stock).astype(int)

                seg_actions.append(blended.copy())
                seg_action_int.append(action_int.copy())

                # Execute trades
                today_close = seg_close[t]
                for i in range(n_stocks):
                    if action_int[i] < 0 and shares[i] > 0:
                        sell_qty = min(int(shares[i]), -int(action_int[i]))
                        if sell_qty > 0:
                            cash += today_close[i] * sell_qty * (1 - self.cost_pct)
                            shares[i] -= sell_qty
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

                total_asset = float((today_close * shares).sum() + cash)
                seg_account.append(total_asset)
                seg_cash_hist.append(cash)
                seg_shares_hist.append(shares.copy())

            # Collect segment data
            seg_av = np.array(seg_account)
            seg_dr = np.diff(seg_av) / (seg_av[:-1] + 1e-9)
            n_returns = len(seg_dr)

            if cumulative_len > 0:
                segment_boundaries.append(cumulative_len + 1)
            cumulative_len += n_returns

            if seg_dates is not None:
                segment_date_ranges.append((str(seg_dates[0]), str(seg_dates[-1])))
                all_dates.append(seg_dates[1:])

            all_daily_returns.append(seg_dr)
            all_shares.append(np.array(seg_shares_hist[1:]))
            all_cash.append(np.array(seg_cash_hist[1:]))
            all_cash_pct.append(
                np.array(seg_cash_hist[1:]) / (seg_av[1:] + 1e-9)
            )
            all_actions.append(np.array(seg_actions) if seg_actions else np.empty((0, n_stocks)))
            all_action_int.append(np.array(seg_action_int) if seg_action_int else np.empty((0, n_stocks)))
            if seg_regime:
                all_regime.append(np.array(seg_regime))
                all_turb.append(np.array(seg_turb))
                all_weights.append(np.array(seg_weights))
                all_thresh_lo.append(np.array(seg_thresh_lo))
                all_thresh_hi.append(np.array(seg_thresh_hi))
                all_active_mask.append(np.array(seg_active_mask))
            for i in range(n_models):
                if seg_per_model_act[i]:
                    all_per_model_actions[i].append(np.array(seg_per_model_act[i]))

        # ── Chain ensemble returns ───────────────────────────────────────
        daily_returns = np.concatenate(all_daily_returns)
        account_values = self.initial_amount * np.concatenate(
            [[1.0], np.cumprod(1 + daily_returns)]
        )
        metrics = compute_metrics(account_values)
        combined_dates = np.concatenate(all_dates) if all_dates else None

        bt_result = BacktestResult(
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
            shares_history=np.concatenate(all_shares) if all_shares else np.empty((0, self.action_dim)),
            cash_history=np.concatenate(all_cash) if all_cash else np.empty(0),
            cash_pct=np.concatenate(all_cash_pct) if all_cash_pct else None,
            actions_history=np.concatenate(all_actions) if all_actions else np.empty((0, self.action_dim)),
            action_int_history=np.concatenate(all_action_int) if all_action_int else np.empty((0, self.action_dim)),
            segment_boundaries=segment_boundaries,
            segment_date_ranges=segment_date_ranges,
        )

        # ── Per-model solo equity on THEIR OWN OOS indices ───────────────
        single_bt = Backtester(
            initial_amount=self.initial_amount,
            max_stock=self.max_stock,
            cost_pct=self.cost_pct,
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            net_dims=self.net_dims,
            deadzone=self.deadzone,
            device=self.device,
        )
        per_model_equity = []
        per_model_dates_list: list[np.ndarray | None] = []
        for i, ckpt in enumerate(checkpoint_paths):
            solo = single_bt.run_segments(
                checkpoint_path=ckpt,
                close_ary=close_ary,
                tech_ary=tech_ary,
                test_indices=per_model_test_indices[i],
                vec_normalize_path=vec_normalize_paths[i],
                dates=dates,
            )
            per_model_equity.append(solo.account_values)
            per_model_dates_list.append(solo.dates)
            log.info(
                "Solo %s: return=%.2f%% sharpe=%.3f maxDD=%.2f%% (%d OOS days)",
                labels[i], solo.final_return * 100, solo.sharpe,
                solo.max_drawdown * 100, len(per_model_test_indices[i]),
            )

        # ── Active-model diagnostics ─────────────────────────────────────
        if all_active_mask:
            full_mask = np.concatenate(all_active_mask)
            for i in range(n_models):
                active_days = int(full_mask[:, i].sum())
                total_days = len(full_mask)
                log.info(
                    "Model %s: active (OOS) on %d/%d ensemble days (%.1f%%)",
                    labels[i], active_days, total_days,
                    100 * active_days / total_days if total_days > 0 else 0,
                )

        return EnsembleResult(
            result=bt_result,
            per_model_actions=[
                np.concatenate(a) if a else np.empty((0, self.action_dim))
                for a in all_per_model_actions
            ],
            per_model_equity=per_model_equity,
            per_model_labels=labels,
            per_model_dates=per_model_dates_list,
            regime_history=np.concatenate(all_regime) if all_regime else None,
            turbulence_history=np.concatenate(all_turb) if all_turb else None,
            weights_used=np.concatenate(all_weights) if all_weights else None,
            threshold_low_history=np.concatenate(all_thresh_lo) if all_thresh_lo else None,
            threshold_high_history=np.concatenate(all_thresh_hi) if all_thresh_hi else None,
            regime_mode=self.regime_mode,
        )
