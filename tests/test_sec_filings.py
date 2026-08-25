from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta

import pytest

from earnings_call_analyzer.affordable_providers import SecFilingMetadata
from earnings_call_analyzer.sec_filings import (
    build_filing_text_event,
    filing_text_event_to_dict,
    load_filing_text_events,
    parse_sec_filing_html,
)


def _html(*, document_type: str = "10-Q", period: str = "Q2") -> bytes:
    narrative = "Management discusses operating results, demand, costs, and risks. " * 120
    return f"""
    <html><head><style>.hidden {{ display: none; }}</style></head><body>
      <ix:header><ix:hidden>
        <ix:nonNumeric name="dei:DocumentType">{document_type}</ix:nonNumeric>
        <ix:nonNumeric name="dei:DocumentFiscalYearFocus">2024</ix:nonNumeric>
        <ix:nonNumeric name="dei:DocumentFiscalPeriodFocus">{period}</ix:nonNumeric>
      </ix:hidden></ix:header>
      <h1>Quarterly Report</h1><p>{narrative}</p>
      <script>secret machine content must not appear</script>
    </body></html>
    """.encode()


def _metadata(*, form_type: str = "10-Q") -> SecFilingMetadata:
    return SecFilingMetadata(
        company_id="0000000001",
        accession="0000000001-24-000001",
        filing_date=date(2024, 8, 1),
        report_date=date(2024, 6, 30),
        accepted_at=datetime(2024, 8, 1, 20, 0, tzinfo=UTC),
        form_type=form_type,
        primary_document="example.htm",
        is_xbrl=True,
        is_inline_xbrl=True,
    )


def test_parser_extracts_visible_text_and_hidden_dei_metadata() -> None:
    parsed = parse_sec_filing_html(_html())

    assert parsed.document_type == "10-Q"
    assert parsed.fiscal_year == 2024
    assert parsed.fiscal_quarter == 2
    assert "Management discusses" in parsed.text
    assert "secret machine content" not in parsed.text


def test_parser_rejects_form_period_mismatch_and_short_documents() -> None:
    with pytest.raises(ValueError, match="10-K filing must use fiscal period FY"):
        parse_sec_filing_html(_html(document_type="10-K", period="Q2"))

    with pytest.raises(ValueError, match="minimum is"):
        parse_sec_filing_html(
            b"""
            <ix:nonNumeric name="dei:DocumentType">10-Q</ix:nonNumeric>
            <ix:nonNumeric name="dei:DocumentFiscalYearFocus">2024</ix:nonNumeric>
            <ix:nonNumeric name="dei:DocumentFiscalPeriodFocus">Q2</ix:nonNumeric>
            <p>short</p>
            """,
        )


def test_build_event_applies_conservative_availability_and_content_revision() -> None:
    event = build_filing_text_event(
        _metadata(),
        ticker="TEST",
        payload=_html(),
        retrieved_at=datetime(2026, 8, 1, tzinfo=UTC),
        availability_buffer=timedelta(minutes=5),
    )

    assert event.available_at == event.accepted_at + timedelta(minutes=5)
    assert event.fiscal_quarter == 2
    assert len(event.revision) == 64
    assert event.source_uri.endswith("/1/000000000124000001/example.htm")


def test_build_event_rejects_document_metadata_disagreement() -> None:
    with pytest.raises(ValueError, match="disagrees"):
        build_filing_text_event(
            _metadata(form_type="10-K"),
            ticker="TEST",
            payload=_html(document_type="10-Q", period="Q2"),
            retrieved_at=datetime(2026, 8, 1, tzinfo=UTC),
        )


def test_jsonl_loader_is_strict_and_rejects_duplicate_periods(tmp_path) -> None:
    event = build_filing_text_event(
        _metadata(),
        ticker="TEST",
        payload=_html(),
        retrieved_at=datetime(2026, 8, 1, tzinfo=UTC),
    )
    record = filing_text_event_to_dict(event)
    path = tmp_path / "filings.jsonl"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    assert load_filing_text_events(path) == (event,)

    second = {**record, "event_id": "sec:0000000001:0000000001-24-000002"}
    path.write_text(json.dumps(record) + "\n" + json.dumps(second) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate company fiscal period"):
        load_filing_text_events(path)

    unknown = {**record, "speaker": "not applicable"}
    path.write_text(json.dumps(unknown) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="fields do not match"):
        load_filing_text_events(path)
