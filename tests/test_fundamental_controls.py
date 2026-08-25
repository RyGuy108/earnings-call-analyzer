from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta

import pytest

from earnings_call_analyzer.dataset import ResearchExample
from earnings_call_analyzer.fundamental_controls import (
    FilingFundamentalControl,
    align_filing_fundamental_controls,
    load_filing_fundamental_controls,
)


def _record() -> dict[str, object]:
    return {
        "accepted_at": "2025-01-02T21:00:00Z",
        "amends_accession": None,
        "availability_basis": "acceptance_plus_buffer",
        "available_at": "2025-01-02T21:05:00Z",
        "company_id": "0000000001",
        "comparison_period_end": "2023-12-31",
        "comparison_value": 1.0,
        "current_period_end": "2024-12-31",
        "current_value": 1.2,
        "definition": "yoy_diluted_eps_change_v1",
        "event_id": "event-1",
        "filing_accession": "0000000001-25-000001",
        "form_type": "8-K",
        "metric": "EarningsPerShareDiluted",
        "schema_version": "1",
        "source": "SEC EDGAR",
        "source_uri": (
            "https://www.sec.gov/Archives/edgar/data/1/000000000125000001/example.htm"
        ),
        "change_value": 0.2,
        "taxonomy": "us-gaap",
        "unit": "USD/shares",
    }


def _example(*, available_at: datetime) -> ResearchExample:
    return ResearchExample(
        event_id="event-1",
        company_id="0000000001",
        ticker="TEST",
        fiscal_year=2024,
        fiscal_quarter=4,
        feature_available_at=available_at,
        label_started_at=available_at + timedelta(hours=12),
        label_ended_at=available_at + timedelta(hours=18),
        text="synthetic transcript",
        direction=1,
        abnormal_return=0.01,
        availability_lag_seconds=60.0,
    )


def test_loader_preserves_filing_and_conservative_availability(tmp_path) -> None:
    path = tmp_path / "filing-controls.jsonl"
    path.write_text(json.dumps(_record()) + "\n", encoding="utf-8")

    controls = load_filing_fundamental_controls(path)

    assert len(controls) == 1
    assert controls[0].accepted_at == datetime(2025, 1, 2, 21, 0, tzinfo=UTC)
    assert controls[0].available_at == datetime(2025, 1, 2, 21, 5, tzinfo=UTC)
    assert controls[0].current_period_end == date(2024, 12, 31)


def test_loader_rejects_unknown_fields_and_duplicate_accessions(tmp_path) -> None:
    unknown = {**_record(), "consensus_eps": 1.1}
    path = tmp_path / "unknown.jsonl"
    path.write_text(json.dumps(unknown) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid filing-control fields"):
        load_filing_fundamental_controls(path)

    duplicate = tmp_path / "duplicate.jsonl"
    second = {**_record(), "event_id": "event-2"}
    duplicate.write_text(
        json.dumps(_record()) + "\n" + json.dumps(second) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="duplicate filing accessions"):
        load_filing_fundamental_controls(duplicate)


def test_amendments_require_distinct_original_accession() -> None:
    record = _record()
    with pytest.raises(ValueError, match="require amends_accession"):
        FilingFundamentalControl(
            event_id="event-1",
            company_id="0000000001",
            filing_accession="0000000001-25-000002",
            form_type="8-K/A",
            accepted_at=datetime(2025, 1, 2, 21, 0, tzinfo=UTC),
            available_at=datetime(2025, 1, 2, 21, 5, tzinfo=UTC),
            availability_basis="acceptance_plus_buffer",
            current_period_end=date(2024, 12, 31),
            comparison_period_end=date(2023, 12, 31),
            taxonomy="us-gaap",
            metric="EarningsPerShareDiluted",
            unit="USD/shares",
            current_value=1.2,
            comparison_value=1.0,
            change_value=0.2,
            definition="yoy_diluted_eps_change_v1",
            source="SEC EDGAR",
            source_uri=str(record["source_uri"]),
        )


def test_alignment_rejects_late_filing_control() -> None:
    cutoff = datetime(2025, 1, 2, 21, 4, tzinfo=UTC)
    record = _record()
    control = FilingFundamentalControl(
        event_id=str(record["event_id"]),
        company_id=str(record["company_id"]),
        filing_accession=str(record["filing_accession"]),
        form_type=str(record["form_type"]),
        accepted_at=datetime(2025, 1, 2, 21, 0, tzinfo=UTC),
        available_at=datetime(2025, 1, 2, 21, 5, tzinfo=UTC),
        availability_basis=str(record["availability_basis"]),
        current_period_end=date(2024, 12, 31),
        comparison_period_end=date(2023, 12, 31),
        taxonomy=str(record["taxonomy"]),
        metric=str(record["metric"]),
        unit=str(record["unit"]),
        current_value=1.2,
        comparison_value=1.0,
        change_value=0.2,
        definition=str(record["definition"]),
        source=str(record["source"]),
        source_uri=str(record["source_uri"]),
    )

    with pytest.raises(ValueError, match="filing control is late"):
        align_filing_fundamental_controls((_example(available_at=cutoff),), (control,))


def test_alignment_accepts_complete_common_sample() -> None:
    cutoff = datetime(2025, 1, 2, 21, 6, tzinfo=UTC)
    path_control = _record()
    control = FilingFundamentalControl(
        event_id=str(path_control["event_id"]),
        company_id=str(path_control["company_id"]),
        filing_accession=str(path_control["filing_accession"]),
        form_type=str(path_control["form_type"]),
        accepted_at=datetime(2025, 1, 2, 21, 0, tzinfo=UTC),
        available_at=datetime(2025, 1, 2, 21, 5, tzinfo=UTC),
        availability_basis=str(path_control["availability_basis"]),
        current_period_end=date(2024, 12, 31),
        comparison_period_end=date(2023, 12, 31),
        taxonomy=str(path_control["taxonomy"]),
        metric=str(path_control["metric"]),
        unit=str(path_control["unit"]),
        current_value=1.2,
        comparison_value=1.0,
        change_value=0.2,
        definition=str(path_control["definition"]),
        source=str(path_control["source"]),
        source_uri=str(path_control["source_uri"]),
    )

    aligned = align_filing_fundamental_controls((_example(available_at=cutoff),), (control,))

    assert aligned == {"event-1": control}
