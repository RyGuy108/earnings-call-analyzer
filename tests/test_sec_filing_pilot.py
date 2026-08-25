from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from earnings_call_analyzer.sec_filing_pilot import (
    SecCompanyCandidate,
    audit_sec_filing_pilot,
    load_sec_filing_pilot_spec,
    parse_sec_company_ticker_exchange,
    select_sec_filing_candidates,
)
from earnings_call_analyzer.sec_filings import FilingTextEvent

ROOT = Path(__file__).parents[1]
SPEC_PATH = ROOT / "configs" / "sec_filing_pilot.json"


def _ticker_payload(count: int = 60) -> bytes:
    return json.dumps(
        {
            "fields": ["cik", "name", "ticker", "exchange"],
            "data": [
                [index + 1, f"Company {index}", f"T{index:03d}", "Nasdaq"]
                for index in range(count)
            ],
        }
    ).encode()


def _event(index: int, candidate: SecCompanyCandidate) -> FilingTextEvent:
    quarter = index % 8
    year = 2024 + quarter // 4
    month = (quarter % 4) * 3 + 2
    accepted = datetime(year, month, 15, 20, tzinfo=UTC)
    fiscal_quarter = quarter % 4 + 1
    return FilingTextEvent(
        event_id=f"sec:{candidate.company_id}:0000000001-24-{index:06d}",
        company_id=candidate.company_id,
        ticker=candidate.ticker,
        fiscal_year=year,
        fiscal_quarter=fiscal_quarter,
        form_type="10-K" if fiscal_quarter == 4 else "10-Q",
        period_end=date(year, month, 1),
        accepted_at=accepted,
        available_at=accepted + timedelta(minutes=5),
        retrieved_at=datetime(2026, 1, 1, tzinfo=UTC),
        source="SEC EDGAR",
        source_uri=(
            "https://www.sec.gov/Archives/edgar/data/1/000000000124000001/example.htm"
        ),
        license="SEC public filing content",
        revision=f"{index:064x}",
        text="filing narrative " * 400,
    )


def test_config_and_universe_selection_are_deterministic() -> None:
    spec = load_sec_filing_pilot_spec(SPEC_PATH)
    candidates = parse_sec_company_ticker_exchange(_ticker_payload())

    first = select_sec_filing_candidates(candidates, spec)
    second = select_sec_filing_candidates(reversed(candidates), spec)

    assert first == second
    assert len(first) == spec.candidate_company_count
    assert len({item.company_id for item in first}) == spec.candidate_company_count


def test_universe_excludes_multi_listing_companies_before_ranking() -> None:
    record = json.loads(_ticker_payload())
    record["data"].append([1, "Company 0 Class B", "T000B", "NYSE"])

    candidates = parse_sec_company_ticker_exchange(json.dumps(record).encode())

    assert "0000000001" not in {item.company_id for item in candidates}


def test_coverage_audit_passes_coverage_only_sample() -> None:
    spec = load_sec_filing_pilot_spec(SPEC_PATH)
    candidates = select_sec_filing_candidates(
        parse_sec_company_ticker_exchange(_ticker_payload()), spec
    )
    events = [
        _event(company_index * 8 + quarter, candidate)
        for company_index, candidate in enumerate(candidates[:25])
        for quarter in range(8)
    ]

    report = audit_sec_filing_pilot(spec, candidates, events, ())

    assert report["acceptance"]["audit_passed"] is True
    assert report["acceptance"]["required_metadata_coverage_passed"] is True
    assert report["event_count"] == 200
    assert report["required_metadata_coverage"]["revision_sha256_count"] == 200
    assert report["unique_company_count"] == 25
    assert report["unique_calendar_quarter_count"] == 8
    serialized = json.dumps(report)
    for prohibited in ("accuracy", "profit", "return", "prediction"):
        assert prohibited not in serialized


def test_coverage_audit_rejects_events_outside_fixed_universe() -> None:
    spec = load_sec_filing_pilot_spec(SPEC_PATH)
    candidates = select_sec_filing_candidates(
        parse_sec_company_ticker_exchange(_ticker_payload()), spec
    )
    outsider = SecCompanyCandidate("0000009999", "Outsider", "OUT", "NYSE")

    with pytest.raises(ValueError, match="outside the fixed candidate sample"):
        audit_sec_filing_pilot(spec, candidates, (_event(1, outsider),), ())
