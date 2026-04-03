"""Trade journal — persist signal metadata alongside order IDs."""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

log = logging.getLogger(__name__)

_JOURNAL_DIR = Path(__file__).resolve().parent.parent / "data" / "trade_journal"


@dataclass
class TradeEntry:
    """One executed signal → order mapping."""

    order_id: Optional[str]
    ticker: str
    side: str
    shares: int
    signal_price: Optional[float]       # price at inference time
    raw_action: float                    # model continuous output
    confidence: float                    # |raw_action|
    model_shares: Optional[int] = None  # before Kelly adjustment
    kelly_shares: Optional[int] = None  # after Kelly adjustment
    kelly_method: Optional[str] = None
    kelly_fraction: Optional[float] = None
    turbulence: Optional[float] = None
    regime: Optional[str] = None
    account: Optional[str] = None
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    # Populated later when fill data is available
    fill_price: Optional[float] = None
    fill_qty: Optional[int] = None
    filled_at: Optional[str] = None
    slippage_bps: Optional[float] = None


@dataclass
class JournalBatch:
    """A batch of trades from one inference cycle."""

    batch_id: str
    account: str
    timestamp: str
    turbulence: float
    turbulence_sell_all: bool
    entries: list[TradeEntry]


def _ensure_dir() -> Path:
    _JOURNAL_DIR.mkdir(parents=True, exist_ok=True)
    return _JOURNAL_DIR


def save_batch(batch: JournalBatch) -> Path:
    """Write a journal batch to disk as JSON."""
    d = _ensure_dir()
    fname = f"{batch.timestamp[:10]}_{batch.batch_id}.json"
    path = d / fname
    data = {
        "batch_id": batch.batch_id,
        "account": batch.account,
        "timestamp": batch.timestamp,
        "turbulence": batch.turbulence,
        "turbulence_sell_all": batch.turbulence_sell_all,
        "entries": [asdict(e) for e in batch.entries],
    }
    path.write_text(json.dumps(data, indent=2))
    log.info("Trade journal batch saved: %s", path)
    return path


def load_all_entries() -> list[dict]:
    """Load every journal entry across all batch files."""
    d = _ensure_dir()
    entries: list[dict] = []
    for f in sorted(d.glob("*.json")):
        try:
            data = json.loads(f.read_text())
            for e in data.get("entries", []):
                e["batch_id"] = data.get("batch_id")
                e["batch_turbulence"] = data.get("turbulence")
                e["batch_account"] = data.get("account")
                entries.append(e)
        except Exception:
            log.warning("Skipping corrupt journal file: %s", f)
    return entries


def update_fills(broker) -> int:
    """Back-fill journal entries with actual fill data from broker."""
    d = _ensure_dir()
    updated = 0
    for f in sorted(d.glob("*.json")):
        try:
            data = json.loads(f.read_text())
        except Exception:
            continue
        changed = False
        for entry in data.get("entries", []):
            if entry.get("fill_price") is not None:
                continue  # already filled
            oid = entry.get("order_id")
            if not oid:
                continue
            order = broker.get_order_status(oid)
            if order and order.avg_fill_price:
                entry["fill_price"] = float(order.avg_fill_price)
                entry["fill_qty"] = (
                    int(float(order.filled_qty))
                    if order.filled_qty else None
                )
                entry["filled_at"] = (
                    order.filled_at.isoformat()
                    if order.filled_at else None
                )
                sig_price = entry.get("signal_price")
                if sig_price and sig_price > 0:
                    slip = (
                        (float(order.avg_fill_price) - sig_price)
                        / sig_price * 10_000
                    )
                    if entry.get("side", "").upper() == "SELL":
                        slip = -slip
                    entry["slippage_bps"] = round(slip, 2)
                changed = True
                updated += 1
        if changed:
            f.write_text(json.dumps(data, indent=2))
    return updated
