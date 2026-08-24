from __future__ import annotations

import json
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path

import pytest

from earnings_call_analyzer.cli import main
from earnings_call_analyzer.pilot import (
    PilotEventMetadata,
    audit_pilot_coverage,
    load_pilot_spec,
    pilot_event_metadata_to_dict,
    pilot_spec_from_dict,
)

ROOT = Path(__file__).parents[1]
EXAMPLE_SPEC = ROOT / "configs" / "real_data_pilot.example.json"


def _approved_spec():
    record = json.loads(EXAMPLE_SPEC.read_text(encoding="utf-8"))
    record["license_gate"].update(
        {
            "license_reference": "test-approved-order-form",
            "local_raw_cache_allowed": True,
            "local_research_allowed": True,
            "status": "approved",
        }
    )
    return pilot_spec_from_dict(record)


def _event(index: int) -> PilotEventMetadata:
    quarter_index = index % 8
    year = 2024 + quarter_index // 4
    month = (quarter_index % 4) * 3 + 1
    ended = datetime(year, month, 15, 20, tzinfo=UTC)
    available = datetime(year, month, 15, 21, tzinfo=UTC)
    updated = datetime(year, month, 15, 22, tzinfo=UTC)
    return PilotEventMetadata(
        event_id=f"event-{index:03d}",
        company_id=f"company-{index % 25:02d}",
        call_ended_at=ended,
        transcript_available_at=available,
        transcript_updated_at=updated,
        revision_id=f"revision-{index:03d}",
        stable_identifier_verified=True,
        adjusted_prices_present=True,
        point_in_time_surprise_present=True,
        surprise_available_at=ended,
    )


def test_example_spec_is_a_structurally_valid_but_closed_license_gate() -> None:
    spec = load_pilot_spec(EXAMPLE_SPEC)

    assert spec.scope.minimum_calendar_quarters == 8
    assert spec.scope.target_event_minimum == 100
    assert spec.scope.target_event_maximum == 300
    assert spec.governance_report()["local_audit_allowed"] is False
    assert spec.governance_report()["assistant_assisted_audit_allowed"] is False
    assert spec.modeling_allowed is False
    assert spec.predictive_performance_claims_allowed is False


def test_coverage_audit_reports_only_governance_and_completeness() -> None:
    report = audit_pilot_coverage(_approved_spec(), (_event(index) for index in range(200)))

    assert report["acceptance"]["audit_passed"] is True
    assert report["pilot_event_count"] == 200
    assert report["unique_company_count"] == 25
    assert report["unique_calendar_quarter_count"] == 8
    assert report["observed_revised_event_count"] == 200
    serialized = json.dumps(report)
    for prohibited in ("accuracy", "prediction", "profit", "return", "label"):
        assert prohibited not in serialized


def test_coverage_audit_refuses_pending_entitlements() -> None:
    spec = load_pilot_spec(EXAMPLE_SPEC)

    with pytest.raises(PermissionError, match="license gate"):
        audit_pilot_coverage(spec, [_event(0)])


def test_pilot_spec_cannot_enable_modeling() -> None:
    record = deepcopy(json.loads(EXAMPLE_SPEC.read_text(encoding="utf-8")))
    record["modeling_allowed"] = True

    with pytest.raises(ValueError, match="cannot enable modeling"):
        pilot_spec_from_dict(record)


def test_verify_pilot_cli_reports_the_closed_gate(capsys) -> None:
    status = main(["verify-real-data-pilot", "--spec", str(EXAMPLE_SPEC)])

    assert status == 0
    output = capsys.readouterr().out
    assert "license_status=pending_written_approval" in output
    assert "local_audit_allowed=false" in output
    assert "modeling_allowed=false" in output


def test_audit_pilot_cli_hashes_inputs_and_writes_only_coverage(tmp_path: Path) -> None:
    spec_record = json.loads(EXAMPLE_SPEC.read_text(encoding="utf-8"))
    spec_record["license_gate"].update(
        {
            "license_reference": "synthetic-cli-test-license",
            "local_raw_cache_allowed": True,
            "local_research_allowed": True,
            "status": "approved",
        }
    )
    spec_path = tmp_path / "approved-pilot.json"
    spec_path.write_text(json.dumps(spec_record), encoding="utf-8")
    metadata_path = tmp_path / "metadata.jsonl"
    metadata_path.write_text(
        "".join(
            json.dumps(pilot_event_metadata_to_dict(_event(index)), sort_keys=True) + "\n"
            for index in range(100)
        ),
        encoding="utf-8",
    )
    output_path = tmp_path / "coverage.json"

    status = main(
        [
            "audit-real-data-pilot",
            "--spec",
            str(spec_path),
            "--metadata",
            str(metadata_path),
            "--output",
            str(output_path),
        ]
    )

    assert status == 0
    report = json.loads(output_path.read_text(encoding="utf-8"))
    assert report["acceptance"]["audit_passed"] is True
    assert len(report["inputs"]["metadata_sha256"]) == 64
    serialized = json.dumps(report)
    for prohibited in ("accuracy", "prediction", "profit", "return", "label"):
        assert prohibited not in serialized
