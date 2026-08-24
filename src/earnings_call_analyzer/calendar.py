"""Exchange-session authority used by point-in-time label construction."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime

import exchange_calendars as xcals

from earnings_call_analyzer.domain import MarketBar


@dataclass(frozen=True, slots=True)
class ExchangeSession:
    session_date: date
    open_at: datetime
    close_at: datetime


class ExchangeSessionCalendar:
    """Small adapter around an authoritative exchange calendar."""

    def __init__(self, name: str = "XNYS") -> None:
        self.name = name
        try:
            self._calendar = xcals.get_calendar(name)
        except (ValueError, KeyError) as exc:
            raise ValueError(f"unsupported exchange calendar {name!r}") from exc

    @staticmethod
    def _as_datetime(timestamp: object) -> datetime:
        value = timestamp.to_pydatetime()  # type: ignore[attr-defined]
        if value.tzinfo is None:
            raise ValueError("exchange calendar returned a timezone-naive timestamp")
        return value.astimezone(UTC)

    def session(self, session_date: date) -> ExchangeSession:
        label = session_date.isoformat()
        if not self._calendar.is_session(label):
            raise ValueError(f"{session_date.isoformat()} is not a {self.name} session")
        return ExchangeSession(
            session_date=session_date,
            open_at=self._as_datetime(self._calendar.session_open(label)),
            close_at=self._as_datetime(self._calendar.session_close(label)),
        )

    def first_open_at_or_after(self, cutoff: datetime) -> ExchangeSession:
        """Return the first regular session whose open is not earlier than `cutoff`."""

        if cutoff.tzinfo is None or cutoff.utcoffset() is None:
            raise ValueError("cutoff must be timezone-aware")
        cutoff = cutoff.astimezone(UTC)
        candidate_date = cutoff.date()
        label = candidate_date.isoformat()
        if self._calendar.is_session(label):
            candidate = self.session(candidate_date)
            if cutoff <= candidate.open_at:
                return candidate
            next_label = self._calendar.next_session(label)
        else:
            next_label = self._calendar.date_to_session(label, direction="next")
        return self.session(next_label.date())

    def validate_bar(self, bar: MarketBar) -> None:
        expected = self.session(bar.session_date)
        if bar.open_at != expected.open_at or bar.close_at != expected.close_at:
            raise ValueError(
                f"{bar.symbol} bar for {bar.session_date.isoformat()} has "
                f"open/close {bar.open_at.isoformat()}–{bar.close_at.isoformat()}, expected "
                f"{expected.open_at.isoformat()}–{expected.close_at.isoformat()} for {self.name}"
            )
