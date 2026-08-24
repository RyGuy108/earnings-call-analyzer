from __future__ import annotations

from pathlib import Path

import pytest

from earnings_call_analyzer.labels import LabelUnavailable, MarketBarIndex, label_event
from earnings_call_analyzer.market_data import load_market_bars
from earnings_call_analyzer.transcripts import load_transcripts

FIXTURES = Path(__file__).parent / "fixtures"


def test_labels_use_first_open_at_or_after_availability() -> None:
    events = load_transcripts(FIXTURES / "transcripts.jsonl")
    bars = MarketBarIndex(load_market_bars(FIXTURES / "market_bars.csv"))

    acme = label_event(events[0], bars)
    beta = label_event(events[1], bars)

    assert acme.session_date.isoformat() == "2025-01-03"
    assert acme.label_started_at.isoformat() == "2025-01-03T14:30:00+00:00"
    assert acme.stock_return == pytest.approx(0.03)
    assert acme.benchmark_return == pytest.approx(0.004)
    assert acme.abnormal_return == pytest.approx(0.026)
    assert acme.direction == 1

    # BETA's text became available after the January 3 open, so January 6 is required.
    assert beta.session_date.isoformat() == "2025-01-06"
    assert beta.stock_return == pytest.approx(-0.04)
    assert beta.benchmark_return == pytest.approx(1 / 501)
    assert beta.direction == 0


def test_missing_stock_bar_has_machine_readable_reason() -> None:
    event = load_transcripts(FIXTURES / "transcripts.jsonl")[0]
    bars = MarketBarIndex([])

    with pytest.raises(LabelUnavailable) as error:
        label_event(event, bars)

    assert error.value.reason == "missing_eligible_stock_bar"
