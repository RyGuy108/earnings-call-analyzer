from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from earnings_call_analyzer.sec_filing_pilot import SecFilingPilotSpec
from earnings_call_analyzer.sec_ingestion import (
    SEC_COMPANY_TICKERS_URL,
    SecArtifactCache,
    SecFetchResult,
    build_sec_filing_pilot,
)


class FakeFetcher:
    def __init__(self, payloads: dict[str, bytes]) -> None:
        self.payloads = payloads
        self.calls: list[str] = []

    def fetch(self, url: str) -> SecFetchResult:
        self.calls.append(url)
        return SecFetchResult(
            payload=self.payloads[url],
            retrieved_at=datetime(2026, 1, 2, tzinfo=UTC),
        )


def _html(form: str, fiscal_year: int, fiscal_period: str) -> bytes:
    narrative = "Operating results, demand, costs, liquidity, and risk discussion. " * 30
    return f"""
    <html><body><ix:header><ix:hidden>
      <ix:nonNumeric name="dei:DocumentType">{form}</ix:nonNumeric>
      <ix:nonNumeric name="dei:DocumentFiscalYearFocus">{fiscal_year}</ix:nonNumeric>
      <ix:nonNumeric name="dei:DocumentFiscalPeriodFocus">{fiscal_period}</ix:nonNumeric>
    </ix:hidden></ix:header><p>{narrative}</p></body></html>
    """.encode()


def _spec() -> SecFilingPilotSpec:
    return SecFilingPilotSpec(
        pilot_id="synthetic-sec-ingestion",
        start_date=datetime(2024, 1, 1).date(),
        end_date=datetime(2025, 12, 31).date(),
        candidate_company_count=20,
        minimum_company_count=20,
        target_event_minimum=100,
        target_event_maximum=300,
        minimum_calendar_quarters=8,
        sampling_seed=7,
        availability_buffer_seconds=300,
        minimum_text_characters=1_000,
        forms=frozenset({"10-K", "10-Q"}),
    )


def _payloads() -> dict[str, bytes]:
    universe_rows = [
        [index, f"Company {index}", f"T{index:03d}", "Nasdaq"]
        for index in range(1, 31)
    ]
    payloads = {
        SEC_COMPANY_TICKERS_URL: json.dumps(
            {
                "fields": ["cik", "name", "ticker", "exchange"],
                "data": universe_rows,
            }
        ).encode()
    }
    for cik, _, ticker, exchange in universe_rows:
        company_id = str(cik).zfill(10)
        accessions: list[str] = []
        accepted: list[str] = []
        filing_dates: list[str] = []
        forms: list[str] = []
        inline: list[int] = []
        xbrl: list[int] = []
        documents: list[str] = []
        report_dates: list[str] = []
        for index in range(8):
            year = 2024 + index // 4
            quarter = index % 4 + 1
            month = (quarter - 1) * 3 + 2
            form = "10-K" if quarter == 4 else "10-Q"
            period = "FY" if quarter == 4 else f"Q{quarter}"
            accession = f"{company_id}-{year % 100:02d}-{index + 1:06d}"
            document = f"filing-{year}-{quarter}.htm"
            url = (
                f"https://www.sec.gov/Archives/edgar/data/{cik}/"
                f"{accession.replace('-', '')}/{document}"
            )
            payloads[url] = _html(form, year, period)
            accessions.append(accession)
            accepted.append(f"{year}-{month:02d}-15T20:00:00Z")
            filing_dates.append(f"{year}-{month:02d}-15")
            forms.append(form)
            inline.append(1)
            xbrl.append(1)
            documents.append(document)
            report_dates.append(f"{year}-{month - 1:02d}-28")
        payloads[f"https://data.sec.gov/submissions/CIK{company_id}.json"] = json.dumps(
            {
                "cik": company_id,
                "exchanges": [exchange],
                "filings": {
                    "recent": {
                        "acceptanceDateTime": accepted,
                        "accessionNumber": accessions,
                        "filingDate": filing_dates,
                        "form": forms,
                        "isInlineXBRL": inline,
                        "isXBRL": xbrl,
                        "primaryDocument": documents,
                        "reportDate": report_dates,
                    }
                },
                "name": f"Company {cik}",
                "tickers": [ticker],
            }
        ).encode()
    return payloads


def test_build_is_resumable_and_writes_coverage_only_outputs(tmp_path: Path) -> None:
    payloads = _payloads()
    first_fetcher = FakeFetcher(payloads)

    first = build_sec_filing_pilot(_spec(), output_dir=tmp_path, fetcher=first_fetcher)

    assert first.event_count == 160
    coverage = json.loads(first.coverage_path.read_text(encoding="utf-8"))
    assert coverage["acceptance"]["audit_passed"] is True
    assert coverage["unique_company_count"] == 20
    assert coverage["unique_calendar_quarter_count"] == 8
    assert coverage["acceptance"]["calendar_quarter_count_passed"] is True
    assert coverage["acceptance"]["required_metadata_coverage_passed"] is True
    assert coverage["modeling_allowed"] is False

    cached_fetcher = FakeFetcher({})
    second = build_sec_filing_pilot(_spec(), output_dir=tmp_path, fetcher=cached_fetcher)

    assert second.event_count == first.event_count
    assert cached_fetcher.calls == []
    assert second.manifest_path.read_bytes() == first.manifest_path.read_bytes()


def test_cache_rejects_corrupt_archived_bytes(tmp_path: Path) -> None:
    fetcher = FakeFetcher({SEC_COMPANY_TICKERS_URL: b"{}"})
    cache = SecArtifactCache(tmp_path)
    cached = cache.load_or_fetch(
        fetcher,
        url=SEC_COMPANY_TICKERS_URL,
        kind="universe",
        suffix=".json",
    )
    cached.archive_path.write_bytes(b"corrupt")

    try:
        cache.load_or_fetch(
            fetcher,
            url=SEC_COMPANY_TICKERS_URL,
            kind="universe",
            suffix=".json",
        )
    except OSError as exc:
        assert "corrupt" in str(exc)
    else:
        raise AssertionError("corrupt SEC cache was accepted")
