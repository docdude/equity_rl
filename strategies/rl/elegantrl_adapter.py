"""ElegantRL PPO inference adapter using state_dict loading.

Reconstructs the ActorPPO architecture locally — no elegantrl package needed.
Only requires torch.

Model spec (DOW-28 ACPCV-trained):
    state_dim  = 283   (1 cash + 28 shares + 28 close + 226 tech)
    action_dim = 28
    net_dims   = [512, 256]
    activation = GELU
    output     = tanh

State encoding (matches StockTradingVecEnv.get_state):
    [tanh(cash * 2^-18), tanh(shares * 2^-10), close * 2^-7, tech * 2^-6]

Observation normalization (two layers):
    1. VecNormalize (external): (obs - mean) / std, clipped — trained stats in .pt file.
    2. state_norm (internal): (state - state_avg) / state_std inside ActorPPO.forward().
       Identity (zeros/ones) when VecNormalize is used; non-trivial otherwise.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .base_adapter import BaseRLAdapter, PredictionResult, TradeSignal

log = logging.getLogger(__name__)


# ── Standalone network (inference-only) ─────────────────────────────────────

class _ActorPPO(nn.Module):
    """Minimal ActorPPO for inference — carries state_norm like the real ActorPPO."""

    def __init__(self, state_dim: int, net_dims: list[int], action_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            *[layer for d_in, d_out in zip(
                [state_dim, *net_dims], [*net_dims, action_dim])
              for layer in (nn.Linear(d_in, d_out), nn.GELU())
            ][:-1]  # drop trailing GELU after output layer
        )
        # state_norm params — identity by default, non-trivial if trained w/o VecNormalize
        self.register_buffer("state_avg", torch.zeros(state_dim))
        self.register_buffer("state_std", torch.ones(state_dim))
        # training-only (PPO exploration); unused at inference but present in state_dict
        self.register_buffer("action_std_log", torch.zeros(1, action_dim))

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        state = (state - self.state_avg) / self.state_std
        return self.net(state).tanh()


# ── VecNormalize helpers ────────────────────────────────────────────────────

def _load_vec_normalize(path: str, device: str = "cpu") -> dict:
    state = torch.load(path, map_location=device, weights_only=False)
    obs_rms = state["obs_rms"]
    mean = obs_rms["mean"].to(device).float()
    var = obs_rms["var"].to(device).float()
    std = torch.sqrt(var + 1e-4)
    clip_obs = state.get("clip_obs", 10.0)
    return {"mean": mean, "std": std, "clip_obs": clip_obs}


def _normalize_obs(state: torch.Tensor, norm: dict) -> torch.Tensor:
    return torch.clamp((state - norm["mean"]) / norm["std"], -norm["clip_obs"], norm["clip_obs"])


# ── Adapter ─────────────────────────────────────────────────────────────────

class ElegantRLAdapter(BaseRLAdapter):
    """Load an ElegantRL ActorPPO from a state_dict checkpoint.

    Parameters
    ----------
    state_dim, action_dim, net_dims : model architecture (must match training).
    max_stock : action scaling factor (action * max_stock → share count).
    min_action : minimum |shares| to emit a trade signal.
    turbulence_thresh : if turbulence >= this, emit sell-all signal.
    device : 'cpu' or 'cuda:N'.
    """

    def __init__(
        self,
        state_dim: int = 283,
        action_dim: int = 28,
        net_dims: list[int] | None = None,
        max_stock: int = 100,
        min_action: int = 10,
        turbulence_thresh: float | None = 99.0,
        device: str = "cpu",
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.net_dims = net_dims or [512, 256]
        self.max_stock = max_stock
        self.min_action = min_action
        self.turbulence_thresh = turbulence_thresh
        self.device = device

        self.actor: _ActorPPO | None = None
        self.normalizer: dict | None = None

    # ── BaseRLAdapter interface ─────────────────────────────────────────

    def load_model(self, checkpoint_path: str, *, vec_normalize_path: str | None = None, **kwargs) -> None:
        self.actor = _ActorPPO(
            state_dim=self.state_dim,
            net_dims=self.net_dims,
            action_dim=self.action_dim,
        ).to(self.device)

        sd = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        self.actor.load_state_dict(sd, strict=True)
        self.actor.eval()
        n_params = sum(p.numel() for p in self.actor.parameters())
        log.info("Loaded ElegantRL actor state_dict from %s (%d params)", checkpoint_path, n_params)

        if vec_normalize_path:
            self.normalizer = _load_vec_normalize(vec_normalize_path, self.device)
            log.info("Loaded VecNormalize from %s", vec_normalize_path)

    def build_observation(
        self,
        cash: float,
        shares: np.ndarray,
        close_prices: np.ndarray,
        tech_features: np.ndarray,
    ) -> np.ndarray:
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
        if self.actor is None:
            raise RuntimeError("Call load_model() before predict()")

        turb_sell_all = (
            self.turbulence_thresh is not None
            and turbulence >= self.turbulence_thresh
        )

        obs = self.build_observation(cash, shares, close_prices, tech_features)
        state_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)

        if self.normalizer:
            state_t = _normalize_obs(state_t, self.normalizer)

        with torch.no_grad():
            action_t = self.actor(state_t.unsqueeze(0)).squeeze(0)
        raw_actions = action_t.cpu().numpy()
        action_int = (raw_actions * self.max_stock).astype(int)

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
                raw_action=float(raw_actions[i]),
                confidence=abs(float(raw_actions[i])),
            ))

        return PredictionResult(
            signals=signals,
            turbulence=turbulence,
            turbulence_sell_all=turb_sell_all,
            metadata={
                "checkpoint": "elegantrl",
                "state_dim": self.state_dim,
                "action_dim": self.action_dim,
            },
        )
