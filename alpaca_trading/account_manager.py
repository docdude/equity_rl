"""Multi-account Alpaca manager for RL model trading.

Each RL model gets its own Alpaca paper/live account.
Credentials are read from env vars with per-account suffixes
(e.g. ALPACA_API_KEY_SPLIT4, ALPACA_API_SECRET_SPLIT4).
"""
from __future__ import annotations

import os
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from .alpaca_broker import AlpacaBroker

log = logging.getLogger(__name__)


@dataclass
class EnsembleModelEntry:
    """One model inside an ensemble account."""
    label: str
    checkpoint: str
    vec_normalize: str = ""


@dataclass
class AccountConfig:
    """Configuration for a single RL trading account."""
    name: str
    env_suffix: str        # e.g. "SPLIT4" → reads ALPACA_API_KEY_SPLIT4
    model_type: str        # "elegantrl" | "finrl" | "ensemble"
    paper: bool = True
    checkpoint: str = ""
    vec_normalize: str = ""
    tickers: str = ""
    data_mode: str = "daily"
    trade_interval: int = 60
    description: str = ""
    # Ensemble-specific fields
    models: list[EnsembleModelEntry] = field(default_factory=list)
    regime_weights: dict = field(default_factory=dict)
    regime_mode: str = "adaptive"


class AlpacaAccountManager:
    """Registry of named Alpaca accounts for multi-model trading."""

    def __init__(self, config_path: str | Path | None = None):
        self._accounts: Dict[str, AccountConfig] = {}
        self._brokers: Dict[str, AlpacaBroker] = {}
        if config_path:
            self.load_config(config_path)

    # ── config loading ──────────────────────────────────────────────────

    def load_config(self, path: str | Path) -> None:
        """Load account definitions from rl_accounts.yaml."""
        path = Path(path)
        if not path.exists():
            log.warning("Config not found: %s", path)
            return
        with open(path) as f:
            cfg = yaml.safe_load(f) or {}
        for name, acct in cfg.get("accounts", {}).items():
            # Parse ensemble model entries if present
            models = []
            for m in acct.get("models", []):
                models.append(EnsembleModelEntry(
                    label=m.get("label", ""),
                    checkpoint=m.get("checkpoint", ""),
                    vec_normalize=m.get("vec_normalize", ""),
                ))
            # Parse regime weights: yaml keys are strings, convert to int
            raw_rw = acct.get("regime_weights", {})
            regime_weights = {}
            _rw_key_map = {"low": 0, "medium": 1, "high": 2}
            for k, v in raw_rw.items():
                regime_weights[_rw_key_map.get(str(k).lower(), k)] = v

            self.register(AccountConfig(
                name=name,
                env_suffix=acct.get("env_suffix", ""),
                model_type=acct.get("model_type", ""),
                paper=acct.get("paper", True),
                checkpoint=acct.get("checkpoint", ""),
                vec_normalize=acct.get("vec_normalize", ""),
                tickers=acct.get("tickers", ""),
                data_mode=acct.get("data_mode", "daily"),
                trade_interval=acct.get("trade_interval", 60),
                description=acct.get("description", ""),
                models=models,
                regime_weights=regime_weights,
                regime_mode=acct.get("regime_mode", "adaptive"),
            ))

    # ── registration ────────────────────────────────────────────────────

    def register(self, config: AccountConfig) -> None:
        self._accounts[config.name] = config
        log.info("Registered account: %s (%s)", config.name, config.model_type)

    # ── broker access ───────────────────────────────────────────────────

    def get_broker(self, name: str) -> AlpacaBroker:
        """Get or create a connected AlpacaBroker for the named account."""
        if name in self._brokers and self._brokers[name].connected:
            return self._brokers[name]

        cfg = self._accounts.get(name)
        if cfg is None:
            raise KeyError(f"Unknown account: {name!r}. "
                           f"Registered: {list(self._accounts)}")

        suffix = f"_{cfg.env_suffix}" if cfg.env_suffix else ""
        api_key = os.environ.get(f"ALPACA_API_KEY{suffix}")
        secret_key = os.environ.get(f"ALPACA_API_SECRET{suffix}")

        if not api_key or not secret_key:
            raise EnvironmentError(
                f"Missing env vars for account {name!r}: "
                f"ALPACA_API_KEY{suffix} / ALPACA_API_SECRET{suffix}"
            )

        broker = AlpacaBroker(
            paper_trading=cfg.paper,
            api_key=api_key,
            secret_key=secret_key,
        )
        if not broker.connect():
            raise ConnectionError(f"Failed to connect account {name!r}")

        self._brokers[name] = broker
        return broker

    # ── queries ─────────────────────────────────────────────────────────

    def list_accounts(self) -> list[str]:
        return list(self._accounts)

    def get_config(self, name: str) -> AccountConfig:
        return self._accounts[name]

    def get_account_info(self, name: str) -> dict:
        """Fetch live account info from Alpaca."""
        broker = self.get_broker(name)
        acct = broker.get_account_info()
        cfg = self._accounts[name]
        return {
            "name": name,
            "equity": float(acct.equity),
            "cash": float(acct.cash),
            "buying_power": float(acct.buying_power),
            "last_equity": float(acct.last_equity),
            "model_type": cfg.model_type,
            "data_mode": cfg.data_mode,
            "description": cfg.description,
            "paper": cfg.paper,
        }

    def get_all_account_info(self) -> list[dict]:
        """Fetch info for all registered accounts (skips failures)."""
        results = []
        for name in self._accounts:
            try:
                results.append(self.get_account_info(name))
            except Exception as e:
                log.warning("Failed to get info for %s: %s", name, e)
                cfg = self._accounts[name]
                results.append({
                    "name": name,
                    "equity": None,
                    "cash": None,
                    "buying_power": None,
                    "last_equity": None,
                    "model_type": cfg.model_type,
                    "data_mode": cfg.data_mode,
                    "description": cfg.description,
                    "paper": cfg.paper,
                    "error": str(e),
                })
        return results

    # ── cleanup ─────────────────────────────────────────────────────────

    def disconnect_all(self) -> None:
        for name, broker in self._brokers.items():
            try:
                broker.disconnect()
            except Exception:
                pass
        self._brokers.clear()
