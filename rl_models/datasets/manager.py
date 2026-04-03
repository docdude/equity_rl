"""Unified dataset manager for RL models.

Provides a single entry point for discovering, loading, and downloading
NPZ datasets across all model types (elegantrl, finrl, future models).
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

log = logging.getLogger(__name__)

# ── Root paths ──────────────────────────────────────────────────────────────
DATASETS_ROOT = Path(__file__).resolve().parent   # rl_models/datasets/
RL_MODELS_ROOT = DATASETS_ROOT.parent             # rl_models/

# ── Model type registry ─────────────────────────────────────────────────────
# Each model type defines: tickers, tech indicators, data frequency,
# NPZ key mapping, and a download function (if available).

ELEGANTRL_TICKERS = [
    "AAPL", "AMGN", "AXP", "BA", "CAT", "CRM", "CSCO", "CVX", "DIS",
    "GS", "HD", "HON", "IBM", "INTC", "JNJ", "JPM", "KO", "MCD", "MMM",
    "MRK", "MSFT", "NKE", "PG", "TRV", "UNH", "V", "VZ", "WMT",
]  # 28 DJIA stocks

FINRL_TICKERS = [
    "AAPL", "AMGN", "AMZN", "AXP", "BA", "CAT", "CRM", "CSCO", "CVX",
    "DIS", "GS", "HD", "HON", "IBM", "INTC", "JNJ", "JPM",
    "KO", "MCD", "MMM", "MRK", "MSFT", "NKE", "PG", "TRV",
    "UNH", "V", "VZ", "WMT",
]  # 29 = DOW-30 minus WBA

ELEGANTRL_INDICATORS = [
    "macd", "boll_ub", "boll_lb", "rsi_30", "cci_30", "dx_30",
    "close_30_sma", "close_60_sma",
]

FINRL_INDICATORS = [
    "macd", "boll_ub", "boll_lb", "rsi_30", "cci_30", "dx_30",
    "close_30_sma", "close_60_sma",
]


@dataclass
class ModelDatasetConfig:
    """Configuration for a model type's dataset format."""
    model_type: str
    tickers: list[str]
    indicators: list[str]
    frequency: str                  # "daily" or "1min"
    npz_keys: dict[str, str]       # logical name → NPZ array key
    train_npz: str | None = None   # filename of training dataset (if exists)
    checkpoint_dir: str = ""       # relative to RL_MODELS_ROOT
    # extra info
    state_dim: int | None = None
    action_dim: int | None = None

    @property
    def data_dir(self) -> Path:
        return DATASETS_ROOT / self.model_type

    @property
    def oos_dir(self) -> Path:
        return self.data_dir / "oos"


# ── Known model configs ─────────────────────────────────────────────────────
MODEL_CONFIGS: dict[str, ModelDatasetConfig] = {
    "elegantrl": ModelDatasetConfig(
        model_type="elegantrl",
        tickers=ELEGANTRL_TICKERS,
        indicators=ELEGANTRL_INDICATORS,
        frequency="daily",
        npz_keys={
            "close":   "close_ary",
            "tech":    "tech_ary",
            "dates":   "dates_ary",
            "tickers": "tickers_ary",
        },
        train_npz="dow28_daily_2021_2023.npz",
        checkpoint_dir="elegantRL",
    ),
    "finrl": ModelDatasetConfig(
        model_type="finrl",
        tickers=FINRL_TICKERS,
        indicators=FINRL_INDICATORS,
        frequency="1min",
        npz_keys={
            "close":      "price_array",
            "tech":       "tech_array",
            "turbulence": "turbulence_array",
            "dates":      "dates_array",
            "tickers":    "tickers_array",
        },
        train_npz=None,  # FinRL fetches live; no stored training npz yet
        checkpoint_dir="finRL",
        state_dim=322,
        action_dim=29,
    ),
}


# ── Dataset descriptor ──────────────────────────────────────────────────────

@dataclass
class DatasetInfo:
    """Metadata about a single NPZ dataset."""
    name: str
    path: Path
    model_type: str
    category: str        # "train" | "oos"
    n_days: int | None = None
    n_stocks: int | None = None
    date_range: str = ""
    size_kb: float = 0.0


# ── DatasetManager ──────────────────────────────────────────────────────────

class DatasetManager:
    """Discover and manage datasets across all RL model types."""

    def __init__(self):
        self._configs = dict(MODEL_CONFIGS)

    # ── Registration (for future models) ────────────────────────────────

    def register_model(self, cfg: ModelDatasetConfig) -> None:
        """Register a new model type's dataset config."""
        self._configs[cfg.model_type] = cfg
        cfg.data_dir.mkdir(parents=True, exist_ok=True)
        cfg.oos_dir.mkdir(parents=True, exist_ok=True)

    # ── Queries ─────────────────────────────────────────────────────────

    @property
    def model_types(self) -> list[str]:
        return list(self._configs.keys())

    def get_config(self, model_type: str) -> ModelDatasetConfig:
        return self._configs[model_type]

    def list_datasets(self, model_type: str | None = None) -> list[DatasetInfo]:
        """List all available datasets, optionally filtered by model type."""
        types = [model_type] if model_type else list(self._configs)
        results: list[DatasetInfo] = []
        for mt in types:
            cfg = self._configs.get(mt)
            if cfg is None:
                continue
            # Training dataset
            if cfg.train_npz:
                train_path = cfg.data_dir / cfg.train_npz
                if train_path.exists():
                    info = self._probe_npz(train_path, mt, "train")
                    results.append(info)
            # OOS datasets
            if cfg.oos_dir.exists():
                for p in sorted(cfg.oos_dir.glob("*.npz")):
                    info = self._probe_npz(p, mt, "oos")
                    results.append(info)
        return results

    def list_oos_datasets(self, model_type: str) -> dict[str, Path]:
        """Return {display_name: Path} for OOS npz files of a model type."""
        cfg = self._configs.get(model_type)
        if cfg is None or not cfg.oos_dir.exists():
            return {}
        return {
            p.stem: p
            for p in sorted(cfg.oos_dir.glob("*.npz"))
        }

    def get_train_path(self, model_type: str) -> Path | None:
        """Return the training dataset path (or None)."""
        cfg = self._configs.get(model_type)
        if cfg is None or cfg.train_npz is None:
            return None
        p = cfg.data_dir / cfg.train_npz
        return p if p.exists() else None

    # ── Loading ─────────────────────────────────────────────────────────

    def load_npz(
        self, path: Path | str, model_type: str
    ) -> dict[str, np.ndarray | None]:
        """Load an NPZ file and return arrays keyed by *logical* names.

        Returns dict with keys: "close", "tech", "dates", "tickers", etc.
        Missing keys → None.
        """
        cfg = self._configs[model_type]
        ary = np.load(str(path), allow_pickle=True)
        result: dict[str, np.ndarray | None] = {}
        for logical_key, npz_key in cfg.npz_keys.items():
            result[logical_key] = ary[npz_key] if npz_key in ary else None
        return result

    # ── OOS download ────────────────────────────────────────────────────

    def download_oos(
        self,
        model_type: str,
        start_date: str,
        end_date: str,
        api_key: str,
        api_secret: str,
        progress_callback: Callable[[str], None] | None = None,
    ) -> Path:
        """Download out-of-sample data for a model.

        Dispatches to model-specific download logic.
        """
        cfg = self._configs[model_type]
        cfg.oos_dir.mkdir(parents=True, exist_ok=True)

        npz_name = f"oos_{start_date}_{end_date}.npz"
        npz_path = cfg.oos_dir / npz_name

        if model_type == "elegantrl":
            return self._download_elegantrl_oos(
                cfg, npz_path, start_date, end_date,
                api_key, api_secret, progress_callback,
            )
        elif model_type == "finrl":
            return self._download_finrl_oos(
                cfg, npz_path, start_date, end_date,
                api_key, api_secret, progress_callback,
            )
        else:
            raise ValueError(f"No download handler for model_type={model_type!r}")

    # ── ElegantRL download ──────────────────────────────────────────────

    def _download_elegantrl_oos(
        self,
        cfg: ModelDatasetConfig,
        npz_path: Path,
        start_date: str,
        end_date: str,
        api_key: str,
        api_secret: str,
        progress_callback: Callable[[str], None] | None = None,
    ) -> Path:
        """Download daily data for 28 DJIA stocks, build ElegantRL-format NPZ."""
        from alpaca_trading.processor_alpaca import AlpacaProcessor

        def _log(msg: str):
            log.info(msg)
            if progress_callback:
                progress_callback(msg)

        _log(f"Fetching daily data for {len(cfg.tickers)} stocks: {start_date} → {end_date}")
        proc = AlpacaProcessor(API_KEY=api_key, API_SECRET=api_secret)
        df = proc.download_data(
            ticker_list=cfg.tickers,
            start_date=start_date,
            end_date=end_date,
            time_interval="1Day",
        )
        _log(f"Downloaded {len(df)} rows, cleaning…")
        df = proc.clean_data(df)
        df = proc.add_technical_indicator(df, cfg.indicators)
        df = proc.add_vix(df)

        _log("Building arrays…")
        dates = sorted(df["date"].unique())
        tickers = cfg.tickers
        n_days, n_stocks = len(dates), len(tickers)

        close_ary = np.zeros((n_days, n_stocks), dtype=np.float32)
        n_tech = len(cfg.indicators) + 2   # +2 for vix, turbulence
        tech_ary = np.zeros((n_days, n_stocks * n_tech), dtype=np.float32)

        for i, date in enumerate(dates):
            day_df = df[df["date"] == date].set_index("tic")
            for j, tic in enumerate(tickers):
                if tic in day_df.index:
                    row = day_df.loc[tic]
                    close_ary[i, j] = row["close"]
                    for k, ind in enumerate(cfg.indicators):
                        tech_ary[i, j * n_tech + k] = row.get(ind, 0.0)
                    tech_ary[i, j * n_tech + len(cfg.indicators)] = row.get("vix", 0.0)
                    tech_ary[i, j * n_tech + len(cfg.indicators) + 1] = row.get("turbulence", 0.0)

        close_ary = np.nan_to_num(close_ary, nan=0.0)
        tech_ary = np.nan_to_num(tech_ary, nan=0.0)
        dates_ary = np.array([str(d)[:10] for d in dates])
        tickers_ary = np.array(tickers)

        np.savez_compressed(
            str(npz_path),
            close_ary=close_ary,
            tech_ary=tech_ary,
            dates_ary=dates_ary,
            tickers_ary=tickers_ary,
        )
        _log(f"Saved: {n_days} days × {n_stocks} stocks → {npz_path.name}")
        return npz_path

    # ── FinRL download ──────────────────────────────────────────────────

    def _download_finrl_oos(
        self,
        cfg: ModelDatasetConfig,
        npz_path: Path,
        start_date: str,
        end_date: str,
        api_key: str,
        api_secret: str,
        progress_callback: Callable[[str], None] | None = None,
    ) -> Path:
        """Download 1-min intraday data for 29 DOW stocks, build FinRL-format NPZ."""
        from alpaca_trading.processor_alpaca import AlpacaProcessor

        def _log(msg: str):
            log.info(msg)
            if progress_callback:
                progress_callback(msg)

        _log(f"Fetching 1-min data for {len(cfg.tickers)} stocks: {start_date} → {end_date}")
        proc = AlpacaProcessor(API_KEY=api_key, API_SECRET=api_secret)
        df = proc.download_data(
            ticker_list=cfg.tickers,
            start_date=start_date,
            end_date=end_date,
            time_interval="1Min",
        )
        _log(f"Downloaded {len(df)} rows, cleaning…")
        df = proc.clean_data(df)
        df = proc.add_technical_indicator(df, cfg.indicators)
        df = proc.add_vix(df)

        _log("Building FinRL arrays…")
        price_array, tech_array, turbulence_array = _df_to_finrl_arrays(df, cfg.tickers, if_vix=True)

        # Also store date/ticker for display
        dates = sorted(df["date"].unique())
        dates_array = np.array([str(d)[:19] for d in dates])
        tickers_array = np.array(cfg.tickers)

        np.savez_compressed(
            str(npz_path),
            price_array=price_array,
            tech_array=tech_array,
            turbulence_array=turbulence_array,
            dates_array=dates_array,
            tickers_array=tickers_array,
        )
        n_periods = price_array.shape[0]
        _log(f"Saved: {n_periods} periods × {len(cfg.tickers)} stocks → {npz_path.name}")
        return npz_path

    # ── Internal helpers ────────────────────────────────────────────────

    @staticmethod
    def _probe_npz(path: Path, model_type: str, category: str) -> DatasetInfo:
        """Quick probe of an NPZ file for metadata."""
        info = DatasetInfo(
            name=path.stem,
            path=path,
            model_type=model_type,
            category=category,
            size_kb=path.stat().st_size / 1024,
        )
        try:
            ary = np.load(str(path), allow_pickle=True)
            cfg = MODEL_CONFIGS[model_type]
            close_key = cfg.npz_keys.get("close")
            if close_key and close_key in ary:
                arr = ary[close_key]
                info.n_days = arr.shape[0]
                info.n_stocks = arr.shape[1] if arr.ndim > 1 else None

            dates_key = cfg.npz_keys.get("dates")
            if dates_key and dates_key in ary:
                d = ary[dates_key]
                if len(d) > 0:
                    info.date_range = f"{d[0]} → {d[-1]}"
        except Exception:
            pass
        return info


# ── FinRL df → arrays helper ────────────────────────────────────────────────

def _df_to_finrl_arrays(
    df, tickers: list[str], if_vix: bool = True
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert a cleaned DataFrame to FinRL's (price_array, tech_array, turbulence_array).

    Mirrors finrl.meta.data_processor.DataProcessor.df_to_array().
    """
    unique_ticker = df.tic.unique()
    if_first_time = True
    for tic in tickers:
        if tic not in unique_ticker:
            continue
        tic_df = df[df.tic == tic]
        if if_first_time:
            price_array = tic_df[["close"]].values
            tech_cols = [c for c in tic_df.columns
                         if c not in ("tic", "date", "close", "open", "high",
                                      "low", "volume", "vix", "VIXY",
                                      "turbulence", "timestamp")]
            tech_array = tic_df[tech_cols].values
            if_first_time = False
        else:
            price_array = np.hstack([price_array, tic_df[["close"]].values])
            tech_array = np.hstack([tech_array, tic_df[tech_cols].values])

    # turbulence / vix
    assert not if_first_time, "No tickers found in DataFrame"
    sample_tic = tickers[0]
    turb_col = "VIXY" if if_vix else "turbulence"
    turbulence_array = df[df.tic == sample_tic][[turb_col]].values.flatten()

    return price_array, tech_array, turbulence_array


# ── Singleton ───────────────────────────────────────────────────────────────
_manager: DatasetManager | None = None

def get_dataset_manager() -> DatasetManager:
    global _manager
    if _manager is None:
        _manager = DatasetManager()
    return _manager
