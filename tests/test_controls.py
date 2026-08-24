from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from earnings_call_analyzer.controls import load_earnings_surprises


def _record() -> dict[str, object]:
    return {
        "actual_eps": 1.2,
        "available_at": "2025-01-02T22:30:00Z",
        "company_id": "company-1",
        "consensus_eps": 1.0,
        "definition": "vendor_sue_v1",
        "estimate_count": 12,
        "event_id": "event-1",
        "revision": "1",
        "schema_version": "1",
        "source": "synthetic-controls",
        "standardized_surprise": 0.75,
    }


def test_earnings_surprise_loader_is_strict_and_timezone_aware(tmp_path) -> None:
    path = tmp_path / "surprises.jsonl"
    path.write_text(json.dumps(_record()) + "\n", encoding="utf-8")

    controls = load_earnings_surprises(path)

    assert len(controls) == 1
    assert controls[0].available_at == datetime(2025, 1, 2, 22, 30, tzinfo=UTC)
    assert controls[0].standardized_surprise == 0.75


def test_earnings_surprise_loader_rejects_unknown_fields_and_duplicates(tmp_path) -> None:
    unknown = {**_record(), "future_field": "not-accepted"}
    path = tmp_path / "unknown.jsonl"
    path.write_text(json.dumps(unknown) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid earnings-surprise fields"):
        load_earnings_surprises(path)

    duplicate = tmp_path / "duplicate.jsonl"
    line = json.dumps(_record()) + "\n"
    duplicate.write_text(line + line, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate event_id"):
        load_earnings_surprises(duplicate)
