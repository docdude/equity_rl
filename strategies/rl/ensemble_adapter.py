"""Live ensemble adapter — turbulence-based regime blending of N ElegantRL actors.

Loads multiple ElegantRL actors, runs all per inference call, classifies the
market regime from turbulence, and blends actions with regime-dependent weights.
Returns a standard PredictionResult so RLTradeLoop works unchanged.

Architecture mirrors rl_models/elegantRL/ensemble_backtester.py but adapted for
live trading (single-timestep inference, no backtest loop).

Usage:
    adapter = EnsembleAdapter(regime_mode="adaptive")
    adapter.load_models(
        checkpoint_paths=["split4.pt", "split6.pt", "split7.pt"],
        vec_normalize_paths=["split4_vn.pt", "split6_vn.pt", "split7_vn.pt"],
        model_labels=["split4", "split6", "split7"],
    )
    result = adapter.predict(cash, shares, prices, tech, tickers, turbulence)
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import torch

from .base_adapter import BaseRLAdapter, PredictionResult, TradeSignal
from .elegantrl_adapter import _ActorPPO, _load_vec_normalize, _normalize_obs

log = logging.getLogger(__name__)

# ── Regime constants (must match ensemble_backtester.py) ─────────────────
REGIME_LOW = 0
REGIME_MED = 1
REGIME_HIGH = 2
REGIME_NAMES = {REGIME_LOW: "low", REGIME_MED: "medium", REGIME_HIGH: "high"}

# Turbulence column index in tech_ary: 8 indicators × 28 stocks + vix + turb
TURBULENCE_COL = 225

# Default thresholds from training data (P50, P90)
DEFAULT_TURB_THRESHOLDS = (16.40, 58.11)

# Default weights for 3-model ensemble (split ordering matches model list)
DEFAULT_WEIGHTS_3MODEL = {
    REGIME_LOW:  [0.10, 0.50, 0.40],
    REGIME_MED:  [0.20, 0.30, 0.50],
    REGIME_HIGH: [0.50, 0.10, 0.40],
}


# ── Adaptive classifier (live version — no reset between calls) ─────────

class LiveAdaptiveTurbulenceClassifier:
    """Rolling quantile-based regime classifier for live trading.

    Pre-seeded with in-sample turbulence stats from training data.
    Maintains a rolling buffer of recent turbulence observations to
    dynamically adjust thresholds.
    """

    def __init__(
        self,
        insample_p50: float = DEFAULT_TURB_THRESHOLDS[0],
        insample_p90: float = DEFAULT_TURB_THRESHOLDS[1],
        insample_p99: float = 200.0,
        buffer_size: int = 252,
        ema_span: int = 21,
    ):
        self.insample_p50 = insample_p50
        self.insample_p90 = insample_p90
        self.insample_p99 = insample_p99
        self.buffer_size = buffer_size
        self.ema_span = ema_span
        self._buffer: list[float] = []
        self._ema: float | None = None
        self._alpha = 2.0 / (ema_span + 1)

    def classify(self, turbulence: float) -> tuple[int, float, float]:
        """Classify regime, return (regime, eff_lo, eff_hi)."""
        # Update EMA
        if self._ema is None:
            self._ema = turbulence
        else:
            self._ema = self._alpha * turbulence + (1 - self._alpha) * self._ema

        # Update rolling buffer
        self._buffer.append(turbulence)
        if len(self._buffer) > self.buffer_size:
            self._buffer.pop(0)

        # Use in-sample quantiles as base, adjust if we have enough data
        lo = self.insample_p50
        hi = self.insample_p90

        if len(self._buffer) >= 20:
            buf = np.array(self._buffer)
            rolling_p50 = float(np.percentile(buf, 50))
            rolling_p90 = float(np.percentile(buf, 90))
            # Blend in-sample and rolling (favor in-sample for stability)
            lo = 0.7 * self.insample_p50 + 0.3 * rolling_p50
            hi = 0.7 * self.insample_p90 + 0.3 * rolling_p90

        # Dynamic tightening when EMA above P90
        if self._ema is not None and self._ema > self.insample_p90:
            tighten = min((self._ema - self.insample_p90) / (self.insample_p99 - self.insample_p90 + 1e-9), 0.5)
            lo *= (1 - 0.3 * tighten)
            hi *= (1 - 0.3 * tighten)

        # Classify
        if turbulence >= hi:
            regime = REGIME_HIGH
        elif turbulence >= lo:
            regime = REGIME_MED
        else:
            regime = REGIME_LOW

        return regime, lo, hi


# ── Ensemble Adapter ─────────────────────────────────────────────────────

class EnsembleAdapter(BaseRLAdapter):
    """Live ensemble trading adapter — blends N ElegantRL actors per inference.

    Parameters
    ----------
    state_dim, action_dim, net_dims : model architecture (all models must match).
    max_stock : action scaling factor (blended_action * max_stock → shares).
    min_action : minimum |shares| to emit a trade signal.
    deadzone : raw action deadzone (actions within ±deadzone → 0).
    regime_weights : {REGIME_LOW: [...], REGIME_MED: [...], REGIME_HIGH: [...]}
    regime_mode : 'adaptive' or 'fixed'.
    turb_lo, turb_hi : fixed threshold overrides (used when regime_mode='fixed').
    turbulence_sell_all_thresh : if any model's action suggests sell-all or
        turbulence >= this value, trigger sell-all.
    device : 'cpu' or 'cuda:N'.
    """

    def __init__(
        self,
        state_dim: int = 283,
        action_dim: int = 28,
        net_dims: list[int] | None = None,
        max_stock: int = 100,
        min_action: int = 10,
        deadzone: float = 0.1,
        regime_weights: dict[int, list[float]] | None = None,
        regime_mode: str = "adaptive",
        turb_lo: float = DEFAULT_TURB_THRESHOLDS[0],
        turb_hi: float = DEFAULT_TURB_THRESHOLDS[1],
        turbulence_sell_all_thresh: float | None = 300.0,
        device: str = "cpu",
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.net_dims = net_dims or [512, 256]
        self.max_stock = max_stock
        self.min_action = min_action
        self.deadzone = deadzone
        self.regime_weights = regime_weights
        self.regime_mode = regime_mode
        self.turb_lo = turb_lo
        self.turb_hi = turb_hi
        self.turbulence_sell_all_thresh = turbulence_sell_all_thresh
        self.device = device

        # Filled by load_models()
        self._actors: list[_ActorPPO] = []
        self._normalizers: list[dict | None] = []
        self._labels: list[str] = []

        # Regime classifier
        self._adaptive: LiveAdaptiveTurbulenceClassifier | None = None
        if regime_mode == "adaptive":
            self._adaptive = LiveAdaptiveTurbulenceClassifier(
                insample_p50=turb_lo,
                insample_p90=turb_hi,
            )

    @property
    def n_models(self) -> int:
        return len(self._actors)

    @property
    def model_labels(self) -> list[str]:
        return list(self._labels)

    # ── BaseRLAdapter interface ──────────────────────────────────────────

    def load_model(self, checkpoint_path: str, **kwargs) -> None:
        """Load a single model (for BaseRLAdapter compatibility).

        For ensemble usage, prefer load_models() which takes lists.
        This wraps a single checkpoint into a 1-model ensemble.
        """
        self.load_models(
            checkpoint_paths=[checkpoint_path],
            vec_normalize_paths=[kwargs.get("vec_normalize_path")],
            model_labels=[kwargs.get("label", "model_0")],
        )

    def load_models(
        self,
        checkpoint_paths: list[str],
        vec_normalize_paths: list[str | None] | None = None,
        model_labels: list[str] | None = None,
    ) -> None:
        """Load N ElegantRL actor checkpoints for ensemble inference."""
        n = len(checkpoint_paths)
        vnps = vec_normalize_paths or [None] * n
        labels = model_labels or [f"model_{i}" for i in range(n)]

        if len(vnps) != n:
            raise ValueError(f"Got {n} checkpoints but {len(vnps)} vec_normalize paths")

        # Validate weights match model count
        weights = self.regime_weights or DEFAULT_WEIGHTS_3MODEL
        for regime, w in weights.items():
            if len(w) != n:
                raise ValueError(
                    f"Regime {REGIME_NAMES.get(regime, regime)} has {len(w)} "
                    f"weights but {n} models provided"
                )
        self.regime_weights = weights

        self._actors = []
        self._normalizers = []
        self._labels = list(labels)

        for i, ckpt in enumerate(checkpoint_paths):
            actor = _ActorPPO(
                state_dim=self.state_dim,
                net_dims=self.net_dims,
                action_dim=self.action_dim,
            ).to(self.device)

            sd = torch.load(ckpt, map_location=self.device, weights_only=True)
            actor.load_state_dict(sd, strict=True)
            actor.eval()
            self._actors.append(actor)

            norm = _load_vec_normalize(vnps[i], self.device) if vnps[i] else None
            self._normalizers.append(norm)

            n_params = sum(p.numel() for p in actor.parameters())
            log.info("Loaded ensemble model %d/%d: %s (%d params)", i + 1, n, labels[i], n_params)

        log.info(
            "Ensemble ready: %d models, regime_mode=%s, weights=%s",
            n, self.regime_mode,
            {REGIME_NAMES[k]: v for k, v in self.regime_weights.items()},
        )

    def build_observation(
        self,
        cash: float,
        shares: np.ndarray,
        close_prices: np.ndarray,
        tech_features: np.ndarray,
    ) -> np.ndarray:
        """Build observation vector (same encoding as ElegantRLAdapter)."""
        amount_feat = np.tanh(np.float32(cash) * 2**-18).reshape(1)
        shares_feat = np.tanh(shares.astype(np.float32) * 2**-10)
        close_feat = close_prices.astype(np.float32) * 2**-7
        tech_feat = tech_features.astype(np.float32) * 2**-6
        return np.concatenate([amount_feat, shares_feat, close_feat, tech_feat]).astype(np.float32)

    def predict(
        self,
        cash: float,
        shares: np.ndarray,
        close_prices: np.ndarray,
        tech_features: np.ndarray,
        tickers: list[str],
        turbulence: float = 0.0,
    ) -> PredictionResult:
        """Run all models, blend actions by regime weights, return signals."""
        if not self._actors:
            raise RuntimeError("Call load_models() before predict()")

        # Build observation
        obs = self.build_observation(cash, shares, close_prices, tech_features)
        state_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)

        # Classify regime
        regime, eff_lo, eff_hi = self._classify_regime(turbulence)

        # Get each model's raw action
        model_actions = []
        for i in range(self.n_models):
            inp = state_t.clone()
            if self._normalizers[i]:
                inp = _normalize_obs(inp, self._normalizers[i])
            with torch.no_grad():
                act = self._actors[i](inp.unsqueeze(0)).squeeze(0)
            model_actions.append(act.cpu().numpy())

        # Blend actions with regime weights
        w = np.array(self.regime_weights[regime], dtype=np.float32)
        blended = np.zeros(self.action_dim, dtype=np.float32)
        for i in range(self.n_models):
            blended += w[i] * model_actions[i]

        # Apply deadzone
        blended[(blended > -self.deadzone) & (blended < self.deadzone)] = 0.0
        action_int = (blended * self.max_stock).astype(int)

        # Turbulence sell-all check
        turb_sell_all = (
            self.turbulence_sell_all_thresh is not None
            and turbulence >= self.turbulence_sell_all_thresh
        )

        # Build signals
        signals = []
        for i, ticker in enumerate(tickers):
            act = int(action_int[i])
            if turb_sell_all:
                act = -int(shares[i]) if shares[i] > 0 else 0
            elif abs(act) < self.min_action:
                act = 0
            signals.append(TradeSignal(
                ticker=ticker,
                action=act,
                raw_action=float(blended[i]),
                confidence=abs(float(blended[i])),
            ))

        # Per-model metadata for transparency
        per_model_meta = {}
        for i in range(self.n_models):
            label = self._labels[i]
            raw = model_actions[i]
            n_buy = int((raw > self.deadzone).sum())
            n_sell = int((raw < -self.deadzone).sum())
            per_model_meta[label] = {
                "weight": float(w[i]),
                "n_buy": n_buy,
                "n_sell": n_sell,
                "mean_action": float(raw.mean()),
            }

        return PredictionResult(
            signals=signals,
            turbulence=turbulence,
            turbulence_sell_all=turb_sell_all,
            metadata={
                "adapter": "ensemble",
                "n_models": self.n_models,
                "model_labels": self._labels,
                "regime": REGIME_NAMES[regime],
                "regime_int": regime,
                "turb_threshold_lo": eff_lo,
                "turb_threshold_hi": eff_hi,
                "weights": {self._labels[i]: float(w[i]) for i in range(self.n_models)},
                "per_model": per_model_meta,
            },
        )

    # ── Internal helpers ─────────────────────────────────────────────────

    def _classify_regime(self, turbulence: float) -> tuple[int, float, float]:
        """Return (regime, eff_lo, eff_hi)."""
        if self._adaptive:
            return self._adaptive.classify(turbulence)
        # Fixed mode
        if turbulence >= self.turb_hi:
            return REGIME_HIGH, self.turb_lo, self.turb_hi
        elif turbulence >= self.turb_lo:
            return REGIME_MED, self.turb_lo, self.turb_hi
        else:
            return REGIME_LOW, self.turb_lo, self.turb_hi
