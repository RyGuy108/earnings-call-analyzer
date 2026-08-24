from __future__ import annotations

from pathlib import Path

import pytest

from earnings_call_analyzer.market_data import load_market_bars
from earnings_call_analyzer.transcripts import load_transcripts

FIXTURES = Path(__file__).parent / "fixtures"


def test_loads_synthetic_contract_fixtures() -> None:
    events = load_transcripts(FIXTURES / "transcripts.jsonl")
    bars = load_market_bars(FIXTURES / "market_bars.csv")

    assert [event.ticker for event in events] == ["ACME", "BETA"]
    assert len(events[0].segments) == 3
    assert len(bars) == 5


def test_duplicate_event_ids_are_rejected(tmp_path: Path) -> None:
    first_line = (FIXTURES / "transcripts.jsonl").read_text(encoding="utf-8").splitlines()[0]
    duplicate_path = tmp_path / "duplicates.jsonl"
    duplicate_path.write_text(f"{first_line}\n{first_line}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate event_id"):
        load_transcripts(duplicate_path)


def test_duplicate_market_bars_are_rejected(tmp_path: Path) -> None:
    lines = (FIXTURES / "market_bars.csv").read_text(encoding="utf-8").splitlines()
    duplicate_path = tmp_path / "duplicate_bars.csv"
    duplicate_path.write_text("\n".join([*lines, lines[1], ""]), encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate market bar"):
        load_market_bars(duplicate_path)
