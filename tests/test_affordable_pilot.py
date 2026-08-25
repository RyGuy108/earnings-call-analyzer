from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from earnings_call_analyzer.affordable_pilot import (
    affordable_pilot_spec_from_dict,
    load_affordable_pilot_spec,
)
from earnings_call_analyzer.cli import main

ROOT = Path(__file__).parents[1]
EXAMPLE_SPEC = ROOT / "configs" / "affordable_data_fallback.example.json"


def _record() -> dict[str, object]:
    return json.loads(EXAMPLE_SPEC.read_text(encoding="utf-8"))


def test_example_records_the_closed_fallback_boundary() -> None:
    spec = load_affordable_pilot_spec(EXAMPLE_SPEC)
    report = spec.governance_report()

    assert report["live_commercial_ingestion_allowed"] is False
    assert report["analyst_surprise_comparison_allowed"] is False
    assert report["modeling_allowed"] is False
    assert report["components"]["analyst_surprises"]["status"] == (
        "unavailable_affordability"
    )
    assert report["components"]["filing_fundamentals"]["data_semantics"] == (
        "reported_fundamental_change"
    )
    assert report["components"]["language_documents"]["status"] == (
        "approved_public_source"
    )
    assert "public_sec_ingestion" in report["current_allowed_operations"]


def test_filing_fundamentals_cannot_be_labeled_analyst_surprise() -> None:
    record = deepcopy(_record())
    filing = next(
        item for item in record["components"] if item["role"] == "filing_fundamentals"
    )
    filing["data_semantics"] = "analyst_consensus_surprise"

    with pytest.raises(ValueError, match="requires data_semantics"):
        affordable_pilot_spec_from_dict(record)


@pytest.mark.parametrize(
    "field",
    [
        "analyst_surprise_comparison_allowed",
        "live_commercial_ingestion_allowed",
        "modeling_allowed",
        "predictive_performance_claims_allowed",
        "public_commercial_artifacts_allowed",
    ],
)
def test_fallback_cannot_enable_gated_operations(field: str) -> None:
    record = deepcopy(_record())
    record[field] = True

    with pytest.raises(ValueError):
        affordable_pilot_spec_from_dict(record)


def test_verify_affordable_pilot_cli_reports_gates(capsys) -> None:
    status = main(["verify-affordable-pilot", "--spec", str(EXAMPLE_SPEC)])

    assert status == 0
    output = capsys.readouterr().out
    assert "live_commercial_ingestion_allowed=false" in output
    assert "analyst_surprise_comparison_allowed=false" in output
    assert "modeling_allowed=false" in output
