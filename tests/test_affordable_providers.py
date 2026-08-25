from __future__ import annotations

import json

import pytest

from earnings_call_analyzer.affordable_providers import (
    fetch_alpaca_adjusted_daily_bars,
    join_sec_facts_to_filings,
    parse_alpaca_asset,
    parse_sec_submissions_recent,
    parse_sec_xbrl_duration_facts,
)
from earnings_call_analyzer.commercial_providers import (
    HttpRequest,
    HttpResponse,
    JsonHttpClient,
    PaginationError,
    RetryPolicy,
    VendorContractError,
)


class QueueTransport:
    def __init__(self, payloads: list[dict[str, object]]) -> None:
        self.payloads = list(payloads)
        self.requests: list[HttpRequest] = []

    def get(self, request: HttpRequest) -> HttpResponse:
        self.requests.append(request)
        if not self.payloads:
            raise AssertionError("unexpected request")
        return HttpResponse(200, json.dumps(self.payloads.pop(0)).encode("utf-8"), {})


def _client(transport: QueueTransport) -> JsonHttpClient:
    return JsonHttpClient(
        transport,
        retry_policy=RetryPolicy(max_attempts=1),
        sleeper=lambda _: None,
    )


def _request(**overrides: str) -> HttpRequest:
    params = {
        "adjustment": "all",
        "asof": "2025-12-31",
        "currency": "USD",
        "end": "2025-12-31",
        "feed": "sip",
        "sort": "asc",
        "start": "2024-01-01",
        "symbols": "AAA,SPY",
        "timeframe": "1Day",
        **overrides,
    }
    return HttpRequest(
        "https://data.alpaca.markets/v2/stocks/bars",
        params=tuple(params.items()),
    )


def _bar(timestamp: str, *, close: float = 101.0) -> dict[str, object]:
    return {
        "c": close,
        "h": 102.0,
        "l": 99.0,
        "n": 10_000,
        "o": 100.0,
        "t": timestamp,
        "v": 1_000_000.0,
        "vw": 100.5,
    }


def _bar_page(
    bars: dict[str, list[dict[str, object]]], token: str | None
) -> dict[str, object]:
    return {"bars": bars, "currency": "USD", "next_page_token": token}


def test_alpaca_fetch_requires_adjusted_sip_daily_request_and_follows_pages() -> None:
    transport = QueueTransport(
        [
            _bar_page({"AAA": [_bar("2025-01-02T05:00:00Z")]}, "next"),
            _bar_page({"SPY": [_bar("2025-01-02T05:00:00Z")]}, None),
        ]
    )

    result = fetch_alpaca_adjusted_daily_bars(_client(transport), _request())

    assert [(bar.symbol, bar.adjusted_close) for bar in result.bars] == [
        ("AAA", 101.0),
        ("SPY", 101.0),
    ]
    assert result.page_count == 2
    assert len(result.source_pages) == 2
    assert "page_token" not in dict(transport.requests[0].params)
    assert dict(transport.requests[1].params)["page_token"] == "next"


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"adjustment": "raw"}, "adjustment=all"),
        ({"feed": "iex"}, "feed=sip"),
        ({"timeframe": "1Hour"}, "timeframe=1Day"),
    ],
)
def test_alpaca_fetch_rejects_wrong_label_semantics(
    override: dict[str, str], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        fetch_alpaca_adjusted_daily_bars(
            _client(QueueTransport([])), _request(**override)
        )


def test_alpaca_fetch_rejects_duplicate_bars_and_unrequested_symbols() -> None:
    duplicate = QueueTransport(
        [
            _bar_page({"AAA": [_bar("2025-01-02T05:00:00Z")]}, "next"),
            _bar_page({"AAA": [_bar("2025-01-02T05:00:00Z")]}, None),
        ]
    )
    with pytest.raises(PaginationError, match="duplicate Alpaca bar"):
        fetch_alpaca_adjusted_daily_bars(_client(duplicate), _request())

    unrequested = QueueTransport(
        [_bar_page({"ZZZ": [_bar("2025-01-02T05:00:00Z")]}, None)]
    )
    with pytest.raises(VendorContractError, match="unrequested symbol"):
        fetch_alpaca_adjusted_daily_bars(_client(unrequested), _request())


def test_alpaca_asset_parser_requires_stable_uuid_and_us_equity() -> None:
    asset = parse_alpaca_asset(
        {
            "class": "us_equity",
            "exchange": "NASDAQ",
            "id": "4ce9353c-66d1-46c2-898f-fce867ab0247",
            "name": "Example Corp",
            "status": "active",
            "symbol": "AAA",
        }
    )

    assert asset.asset_id == "4ce9353c-66d1-46c2-898f-fce867ab0247"
    assert asset.symbol == "AAA"


def _submissions() -> dict[str, object]:
    return {
        "cik": "1",
        "exchanges": ["Nasdaq"],
        "filings": {
            "recent": {
                "acceptanceDateTime": ["2025-01-02T21:00:00Z"],
                "accessionNumber": ["0000000001-25-000001"],
                "filingDate": ["2025-01-02"],
                "form": ["8-K"],
                "isInlineXBRL": [1],
                "isXBRL": [1],
                "primaryDocument": ["example.htm"],
                "reportDate": ["2024-12-31"],
            }
        },
        "name": "Example Corp",
        "tickers": ["AAA"],
    }


def _companyfacts() -> dict[str, object]:
    return {
        "cik": 1,
        "entityName": "Example Corp",
        "facts": {
            "us-gaap": {
                "EarningsPerShareDiluted": {
                    "label": "Diluted EPS",
                    "units": {
                        "USD/shares": [
                            {
                                "accn": "0000000001-25-000001",
                                "end": "2024-12-31",
                                "filed": "2025-01-02",
                                "form": "8-K",
                                "fp": "FY",
                                "frame": "CY2024",
                                "fy": 2024,
                                "start": "2024-01-01",
                                "val": 1.2,
                            }
                        ]
                    },
                }
            }
        },
    }


def test_sec_submissions_and_xbrl_join_preserve_accession_availability() -> None:
    submissions = parse_sec_submissions_recent(_submissions())
    facts = parse_sec_xbrl_duration_facts(
        _companyfacts(),
        taxonomy="us-gaap",
        metric="EarningsPerShareDiluted",
        unit="USD/shares",
    )

    joined = join_sec_facts_to_filings(submissions, facts)

    assert submissions.company_id == "0000000001"
    assert submissions.filings[0].archive_url.endswith(
        "/1/000000000125000001/example.htm"
    )
    assert joined[0].fact.value == pytest.approx(1.2)
    assert joined[0].filing.accepted_at.isoformat() == "2025-01-02T21:00:00+00:00"


def test_sec_parser_rejects_parallel_array_mismatch_and_unsafe_document() -> None:
    mismatch = _submissions()
    mismatch["filings"]["recent"]["form"] = []
    with pytest.raises(VendorContractError, match="equal lengths"):
        parse_sec_submissions_recent(mismatch)

    unsafe = _submissions()
    unsafe["filings"]["recent"]["primaryDocument"] = ["../secret.htm"]
    with pytest.raises(VendorContractError, match="safe file name"):
        parse_sec_submissions_recent(unsafe)

    filtered = parse_sec_submissions_recent(
        unsafe,
        accepted_forms=frozenset({"10-K", "10-Q"}),
    )
    assert filtered.filings == ()


def test_sec_join_rejects_unknown_accession_and_metadata_disagreement() -> None:
    submissions = parse_sec_submissions_recent(_submissions())
    unknown = _companyfacts()
    fact = unknown["facts"]["us-gaap"]["EarningsPerShareDiluted"]["units"]["USD/shares"][0]
    fact["accn"] = "0000000001-25-000999"
    facts = parse_sec_xbrl_duration_facts(
        unknown,
        taxonomy="us-gaap",
        metric="EarningsPerShareDiluted",
        unit="USD/shares",
    )
    with pytest.raises(VendorContractError, match="no filing metadata"):
        join_sec_facts_to_filings(submissions, facts)

    mismatch = _companyfacts()
    mismatch_fact = (
        mismatch["facts"]["us-gaap"]["EarningsPerShareDiluted"]["units"]["USD/shares"][0]
    )
    mismatch_fact["form"] = "10-Q"
    facts = parse_sec_xbrl_duration_facts(
        mismatch,
        taxonomy="us-gaap",
        metric="EarningsPerShareDiluted",
        unit="USD/shares",
    )
    with pytest.raises(VendorContractError, match="metadata disagrees"):
        join_sec_facts_to_filings(submissions, facts)
