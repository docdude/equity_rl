"""Disk-backed backtest cache — persist results across page reloads.

Each saved backtest is a pickle file in data/backtest_cache/ containing:
  - result: BacktestResult or FinRLBacktestResult
  - tickers: list[str]
  - close_ary: np.ndarray
  - test_indices: np.ndarray
  - model_type: "elegantrl" | "finrl"
  - label: human-readable label
  - account_key: matching rl_accounts.yaml key (e.g. "elegantrl_split4")
  - timestamp: ISO datetime string
"""
from __future__ import annotations

import pickle
from datetime import datetime
from pathlib import Path

import numpy as np

CACHE_DIR = Path("data/backtest_cache")


def _ensure_dir():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _safe_name(label: str) -> str:
    return label.replace(" ", "_").replace("/", "-").lower()


def save_backtest(
    *,
    result,
    tickers: list[str],
    close_ary: np.ndarray,
    test_indices: np.ndarray,
    model_type: str,
    label: str,
    account_key: str | None = None,
) -> Path:
    """Save a backtest result to disk. Returns the saved file path."""
    _ensure_dir()

    payload = {
        "result": result,
        "tickers": tickers,
        "close_ary": close_ary,
        "test_indices": test_indices,
        "model_type": model_type,
        "label": label,
        "account_key": account_key,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }

    # Overwrite per-label file (one file per split/dataset combo)
    fname = f"{_safe_name(label)}.pkl"
    path = CACHE_DIR / fname
    with open(path, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    return path


def list_saved() -> list[dict]:
    """Return metadata for all saved backtests (sorted newest first).

    Each dict has: path, label, model_type, account_key, timestamp.
    """
    _ensure_dir()
    items = []
    for p in sorted(CACHE_DIR.glob("*.pkl"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            with open(p, "rb") as f:
                data = pickle.load(f)
            items.append({
                "path": p,
                "label": data.get("label", p.stem),
                "model_type": data.get("model_type", "unknown"),
                "account_key": data.get("account_key"),
                "timestamp": data.get("timestamp", ""),
            })
        except Exception:
            continue
    return items


def load_backtest(path: Path) -> dict | None:
    """Load a saved backtest from disk. Returns the full payload dict."""
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None


def find_by_account(account_key: str) -> dict | None:
    """Find the saved backtest matching an account key."""
    for item in list_saved():
        if item.get("account_key") == account_key:
            return load_backtest(item["path"])
    return None


def find_latest(model_type: str | None = None) -> dict | None:
    """Load the most recent saved backtest, optionally filtered by model type."""
    items = list_saved()
    if model_type:
        items = [i for i in items if i["model_type"] == model_type]
    if not items:
        return None
    return load_backtest(items[0]["path"])
