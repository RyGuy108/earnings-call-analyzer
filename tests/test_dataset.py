from __future__ import annotations

from pathlib import Path

import pytest

from earnings_call_analyzer.dataset import audit_research_examples, join_research_examples
from earnings_call_analyzer.labels import MarketBarIndex, label_event, labeled_event_to_dict
from earnings_call_analyzer.market_data import load_market_bars
from earnings_call_analyzer.transcripts import load_transcripts

FIXTURES = Path(__file__).parent / "fixtures"


def test_checked_join_and_audit_preserve_point_in_time_fields() -> None:
    transcripts = load_transcripts(FIXTURES / "transcripts.jsonl")
    bars = MarketBarIndex(load_market_bars(FIXTURES / "market_bars.csv"))
    labels = [labeled_event_to_dict(label_event(event, bars)) for event in transcripts]

    examples = join_research_examples(transcripts, labels)
    audit = audit_research_examples(examples)

    assert [example.ticker for example in examples] == ["ACME", "BETA"]
    assert examples[0].label_started_at.isoformat() == "2025-01-03T14:30:00+00:00"
    assert examples[0].label_ended_at.isoformat() == "2025-01-03T21:00:00+00:00"
    assert audit["event_count"] == 2
    assert audit["direction_counts"] == {"0": 1, "1": 1}
    assert audit["survivorship_status"] == "not_available"


def test_join_rejects_transcript_hash_mismatch() -> None:
    transcripts = load_transcripts(FIXTURES / "transcripts.jsonl")
    bars = MarketBarIndex(load_market_bars(FIXTURES / "market_bars.csv"))
    record = labeled_event_to_dict(label_event(transcripts[0], bars))
    record["transcript_sha256"] = "0" * 64

    with pytest.raises(ValueError, match="hash mismatch"):
        join_research_examples(transcripts, [record])


def test_join_requires_explicit_label_start_timestamp() -> None:
    transcripts = load_transcripts(FIXTURES / "transcripts.jsonl")
    bars = MarketBarIndex(load_market_bars(FIXTURES / "market_bars.csv"))
    record = labeled_event_to_dict(label_event(transcripts[0], bars))
    del record["label_started_at"]

    with pytest.raises(ValueError, match="rebuild the dataset"):
        join_research_examples(transcripts, [record])
