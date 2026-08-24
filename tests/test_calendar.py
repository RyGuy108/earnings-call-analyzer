from __future__ import annotations

from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from earnings_call_analyzer.calendar import ExchangeSessionCalendar
from earnings_call_analyzer.domain import MarketBar, parse_timestamp
from earnings_call_analyzer.market_data import load_market_bars

FIXTURES = Path(__file__).parent / "fixtures"


def test_holiday_and_post_open_cutoffs_choose_next_eligible_session() -> None:
    calendar = ExchangeSessionCalendar("XNYS")

    holiday = calendar.first_open_at_or_after(parse_timestamp("2025-01-01T18:00:00Z", field="x"))
    post_open = calendar.first_open_at_or_after(
        parse_timestamp("2025-01-03T15:00:00Z", field="x")
    )

    assert holiday.session_date == date(2025, 1, 2)
    assert post_open.session_date == date(2025, 1, 6)


def test_calendar_validates_early_close_instead_of_assuming_normal_hours() -> None:
    calendar = ExchangeSessionCalendar("XNYS")
    session = calendar.session(date(2025, 11, 28))
    valid = MarketBar(
        symbol="SPY",
        session_date=session.session_date,
        open_at=session.open_at,
        close_at=session.close_at,
        adjusted_open=100.0,
        adjusted_close=101.0,
    )
    calendar.validate_bar(valid)

    with pytest.raises(ValueError, match="expected"):
        calendar.validate_bar(
            replace(
                valid,
                close_at=parse_timestamp("2025-11-28T21:00:00Z", field="close_at"),
            )
        )


def test_fixture_bars_follow_xnys_calendar() -> None:
    calendar = ExchangeSessionCalendar("XNYS")
    for bar in load_market_bars(FIXTURES / "market_bars.csv"):
        calendar.validate_bar(bar)
