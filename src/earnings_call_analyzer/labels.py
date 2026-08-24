"""Reference point-in-time event label construction."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from datetime import date
from typing import Any

from earnings_call_analyzer.calendar import ExchangeSessionCalendar
from earnings_call_analyzer.domain import LabeledEvent, MarketBar, TranscriptEvent, format_timestamp
from earnings_call_analyzer.transcripts import canonical_json, transcript_to_dict


class LabelUnavailable(ValueError):
    """An event cannot be labeled without violating the data contract."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


class MarketBarIndex:
    """Immutable lookup structure for deterministic session selection."""

    def __init__(self, bars: Iterable[MarketBar]) -> None:
        by_key: dict[tuple[str, date], MarketBar] = {}
        for bar in bars:
            key = (bar.symbol, bar.session_date)
            if key in by_key:
                raise ValueError(f"duplicate market bar {key!r}")
            by_key[key] = bar
        self._by_key = by_key

    def get(self, symbol: str, session_date: date) -> MarketBar | None:
        return self._by_key.get((symbol, session_date))


def transcript_sha256(event: TranscriptEvent) -> str:
    payload = canonical_json(transcript_to_dict(event)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def labeled_event_to_dict(event: LabeledEvent) -> dict[str, Any]:
    """Return a stable interchange representation without transcript text."""

    return {
        "abnormal_return": event.abnormal_return,
        "benchmark_return": event.benchmark_return,
        "benchmark_symbol": event.benchmark_symbol,
        "company_id": event.company_id,
        "direction": event.direction,
        "event_id": event.event_id,
        "feature_available_at": format_timestamp(event.feature_available_at),
        "label_ended_at": format_timestamp(event.label_ended_at),
        "label_started_at": format_timestamp(event.label_started_at),
        "session_date": event.session_date.isoformat(),
        "stock_return": event.stock_return,
        "ticker": event.ticker,
        "transcript_sha256": event.transcript_sha256,
    }


def label_event(
    event: TranscriptEvent,
    bars: MarketBarIndex,
    *,
    benchmark_symbol: str = "SPY",
    calendar: ExchangeSessionCalendar | None = None,
) -> LabeledEvent:
    """Label one event using the first session open not earlier than text availability."""

    calendar = calendar or ExchangeSessionCalendar()
    target_session = calendar.first_open_at_or_after(event.available_at)
    stock_bar = bars.get(event.ticker, target_session.session_date)
    if stock_bar is None:
        raise LabelUnavailable(
            "missing_eligible_stock_bar",
            f"no {event.ticker} bar for first eligible session "
            f"{target_session.session_date.isoformat()}",
        )
    calendar.validate_bar(stock_bar)
    benchmark_bar = bars.get(benchmark_symbol, stock_bar.session_date)
    if benchmark_bar is None:
        raise LabelUnavailable(
            "missing_benchmark_bar",
            f"no {benchmark_symbol} bar for session {stock_bar.session_date.isoformat()}",
        )
    calendar.validate_bar(benchmark_bar)

    stock_return = stock_bar.adjusted_close / stock_bar.adjusted_open - 1.0
    benchmark_return = benchmark_bar.adjusted_close / benchmark_bar.adjusted_open - 1.0
    abnormal_return = stock_return - benchmark_return
    return LabeledEvent(
        event_id=event.event_id,
        company_id=event.company_id,
        ticker=event.ticker,
        feature_available_at=event.available_at,
        session_date=stock_bar.session_date,
        label_started_at=stock_bar.open_at,
        label_ended_at=stock_bar.close_at,
        transcript_sha256=transcript_sha256(event),
        stock_return=stock_return,
        benchmark_symbol=benchmark_symbol,
        benchmark_return=benchmark_return,
        abnormal_return=abnormal_return,
        direction=int(abnormal_return > 0.0),
    )
