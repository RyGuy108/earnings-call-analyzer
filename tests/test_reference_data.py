from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, date, datetime
from types import SimpleNamespace

import pytest

from earnings_call_analyzer.reference_data import (
    CorporateAction,
    CorporateActionType,
    ReferenceDataUnavailable,
    SecurityMasterIndex,
    SecurityMasterRecord,
    SecurityType,
    audit_reference_data,
    load_corporate_actions,
    load_security_master,
)


def _record(
    *,
    ticker: str = "OLD",
    effective_from: date = date(2024, 1, 1),
    effective_to: date | None = date(2025, 2, 1),
    available_at: datetime = datetime(2024, 1, 1, tzinfo=UTC),
) -> SecurityMasterRecord:
    return SecurityMasterRecord(
        security_id="security-1",
        company_id="company-1",
        ticker=ticker,
        exchange_calendar="XNYS",
        security_type=SecurityType.COMMON_STOCK,
        effective_from=effective_from,
        effective_to=effective_to,
        available_at=available_at,
        source="test-reference-data",
        revision="1",
    )


def test_security_master_resolves_effective_and_known_ticker() -> None:
    index = SecurityMasterIndex(
        (
            _record(),
            _record(
                ticker="NEW",
                effective_from=date(2025, 2, 1),
                effective_to=None,
                available_at=datetime(2025, 1, 20, tzinfo=UTC),
            ),
        )
    )

    old = index.resolve(
        company_id="company-1",
        ticker="OLD",
        effective_at=datetime(2025, 1, 15, tzinfo=UTC),
        known_at=datetime(2025, 1, 15, tzinfo=UTC),
    )
    new = index.resolve(
        company_id="company-1",
        ticker="NEW",
        effective_at=datetime(2025, 2, 3, tzinfo=UTC),
        known_at=datetime(2025, 2, 3, tzinfo=UTC),
    )

    assert old.ticker == "OLD"
    assert new.ticker == "NEW"


def test_security_master_rejects_late_reference_data_and_ticker_mismatch() -> None:
    late = _record(available_at=datetime(2025, 2, 1, tzinfo=UTC))
    index = SecurityMasterIndex((late,))

    with pytest.raises(ReferenceDataUnavailable, match="no security-master") as missing:
        index.resolve(
            company_id="company-1",
            ticker="OLD",
            effective_at=datetime(2025, 1, 15, tzinfo=UTC),
            known_at=datetime(2025, 1, 15, tzinfo=UTC),
        )
    assert missing.value.reason == "missing_point_in_time_security_record"

    index = SecurityMasterIndex((_record(),))
    with pytest.raises(ReferenceDataUnavailable, match="does not match") as mismatch:
        index.resolve(
            company_id="company-1",
            ticker="WRONG",
            effective_at=datetime(2025, 1, 15, tzinfo=UTC),
            known_at=datetime(2025, 1, 15, tzinfo=UTC),
        )
    assert mismatch.value.reason == "ticker_mismatch"


def test_reference_audit_records_coverage_and_validates_action_identity() -> None:
    record = replace(_record(), effective_to=None)
    action = CorporateAction(
        action_id="split-1",
        security_id=record.security_id,
        action_type=CorporateActionType.SPLIT,
        effective_date=date(2025, 1, 10),
        available_at=datetime(2025, 1, 1, tzinfo=UTC),
        source="test-reference-data",
        revision="1",
        factor=2.0,
    )
    event = SimpleNamespace(
        event_id="event-1",
        company_id="company-1",
        ticker="OLD",
        available_at=datetime(2025, 1, 15, tzinfo=UTC),
    )

    report = audit_reference_data((event,), (record,), (action,))

    assert report["event_coverage"]["resolved_event_count"] == 1
    assert report["corporate_actions"]["action_counts"] == {"split": 1}
    with pytest.raises(ValueError, match="unknown security"):
        audit_reference_data(
            (event,),
            (record,),
            (replace(action, security_id="missing-security"),),
        )


def test_reference_data_loaders_accept_explicit_empty_action_set(tmp_path) -> None:
    security_path = tmp_path / "security.jsonl"
    security_path.write_text(
        json.dumps(
            {
                "available_at": "2024-01-01T00:00:00Z",
                "company_id": "company-1",
                "effective_from": "2024-01-01",
                "effective_to": None,
                "exchange_calendar": "XNYS",
                "revision": "1",
                "schema_version": "1",
                "security_id": "security-1",
                "security_type": "common_stock",
                "source": "test-reference-data",
                "ticker": "OLD",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    action_path = tmp_path / "actions.jsonl"
    action_path.write_text("", encoding="utf-8")

    assert load_security_master(security_path) == (replace(_record(), effective_to=None),)
    assert load_corporate_actions(action_path) == ()
