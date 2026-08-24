"""Strict daily market-bar interchange parsing."""

from __future__ import annotations

import csv
from datetime import date
from pathlib import Path

from earnings_call_analyzer.domain import MarketBar, parse_timestamp

MARKET_FIELDS = {
    "symbol",
    "session_date",
    "open_at",
    "close_at",
    "adjusted_open",
    "adjusted_close",
}


def load_market_bars(path: Path) -> tuple[MarketBar, ...]:
    """Load strict daily market bars and reject duplicate symbol/session keys."""

    bars: list[MarketBar] = []
    seen: set[tuple[str, date]] = set()
    with path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        actual_fields = set(reader.fieldnames or [])
        if actual_fields != MARKET_FIELDS:
            missing = MARKET_FIELDS - actual_fields
            unknown = actual_fields - MARKET_FIELDS
            raise ValueError(
                f"{path}: invalid market-bar columns; missing={sorted(missing)}, "
                f"unknown={sorted(unknown)}"
            )
        for row_number, row in enumerate(reader, start=2):
            try:
                bar = MarketBar(
                    symbol=row["symbol"],
                    session_date=date.fromisoformat(row["session_date"]),
                    open_at=parse_timestamp(row["open_at"], field="open_at"),
                    close_at=parse_timestamp(row["close_at"], field="close_at"),
                    adjusted_open=float(row["adjusted_open"]),
                    adjusted_close=float(row["adjusted_close"]),
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{row_number}: {exc}") from exc
            key = (bar.symbol, bar.session_date)
            if key in seen:
                raise ValueError(f"{path}:{row_number}: duplicate market bar {key!r}")
            seen.add(key)
            bars.append(bar)
    if not bars:
        raise ValueError(f"{path}: no market bars found")
    return tuple(bars)
