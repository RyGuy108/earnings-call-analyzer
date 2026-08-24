from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from earnings_call_analyzer.domain import parse_timestamp
from earnings_call_analyzer.transcripts import load_transcripts

FIXTURES = Path(__file__).parent / "fixtures"


def test_timestamp_requires_timezone() -> None:
    with pytest.raises(ValueError, match="timezone"):
        parse_timestamp("2025-01-03T14:30:00", field="available_at")


def test_transcript_timing_order_is_enforced() -> None:
    event = load_transcripts(FIXTURES / "transcripts.jsonl")[0]
    with pytest.raises(ValueError, match="timestamps must satisfy"):
        replace(event, available_at=event.call_started_at)


def test_source_uri_rejects_secret_query_parameters() -> None:
    event = load_transcripts(FIXTURES / "transcripts.jsonl")[0]
    with pytest.raises(ValueError, match="must not contain credentials"):
        replace(event, source_uri="https://example.test/call?api_key=do-not-store")
