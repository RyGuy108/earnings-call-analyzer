from __future__ import annotations

import json
from pathlib import Path

from earnings_call_analyzer.cli import main
from earnings_call_analyzer.pipeline import build_dataset

FIXTURES = Path(__file__).parent / "fixtures"


def test_label_events_command_builds_reference_output(tmp_path: Path) -> None:
    output = tmp_path / "labeled_events.jsonl"

    status = main(
        [
            "label-events",
            "--transcripts",
            str(FIXTURES / "transcripts.jsonl"),
            "--market-bars",
            str(FIXTURES / "market_bars.csv"),
            "--output",
            str(output),
        ]
    )

    assert status == 0
    records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert [(record["ticker"], record["direction"]) for record in records] == [
        ("ACME", 1),
        ("BETA", 0),
    ]


def test_create_splits_command_writes_explicit_manifest(tmp_path: Path) -> None:
    build = build_dataset(
        transcript_path=FIXTURES / "transcripts.jsonl",
        market_bar_path=FIXTURES / "market_bars.csv",
        output_dir=tmp_path / "dataset",
    )
    output_dir = tmp_path / "splits"

    status = main(
        [
            "create-splits",
            "--build-dir",
            str(build.build_dir),
            "--validation-start",
            "2025-01-03T14:30:00Z",
            "--test-start",
            "2025-01-07T00:00:00Z",
            "--output-dir",
            str(output_dir),
        ]
    )

    assert status == 0
    manifest = json.loads((output_dir / "split_manifest.json").read_text(encoding="utf-8"))
    assert manifest["counts"] == {"purged": 1, "validation": 1}
    assert manifest["grouping_unit"] == "event_id"
    assert len(manifest["split_assignments_sha256"]) == 64


def test_reference_data_audit_command_writes_hashed_coverage_report(tmp_path: Path) -> None:
    build = build_dataset(
        transcript_path=FIXTURES / "transcripts.jsonl",
        market_bar_path=FIXTURES / "market_bars.csv",
        output_dir=tmp_path / "dataset",
    )
    security_master = tmp_path / "security_master.jsonl"
    records = [
        {
            "available_at": "2024-01-01T00:00:00Z",
            "company_id": company_id,
            "effective_from": "2024-01-01",
            "effective_to": None,
            "exchange_calendar": "XNYS",
            "revision": "1",
            "schema_version": "1",
            "security_id": f"security-{ticker.lower()}",
            "security_type": "common_stock",
            "source": "synthetic-reference-data",
            "ticker": ticker,
        }
        for company_id, ticker in (("0000000001", "ACME"), ("0000000002", "BETA"))
    ]
    security_master.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )
    corporate_actions = tmp_path / "corporate_actions.jsonl"
    corporate_actions.write_text("", encoding="utf-8")
    output = tmp_path / "reference_audit.json"

    status = main(
        [
            "audit-reference-data",
            "--build-dir",
            str(build.build_dir),
            "--security-master",
            str(security_master),
            "--corporate-actions",
            str(corporate_actions),
            "--output",
            str(output),
        ]
    )

    assert status == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["event_coverage"]["resolved_event_count"] == 2
    assert len(report["inputs"]["security_master_sha256"]) == 64


def test_simulation_command_writes_explicit_proxy_report(tmp_path: Path) -> None:
    build = build_dataset(
        transcript_path=FIXTURES / "transcripts.jsonl",
        market_bar_path=FIXTURES / "market_bars.csv",
        output_dir=tmp_path / "dataset",
    )
    labels = [
        json.loads(line)
        for line in (build.build_dir / "labeled_events.jsonl").read_text().splitlines()
    ]
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text(
        "".join(
            json.dumps(
                {
                    "actual_direction": record["direction"],
                    "event_id": record["event_id"],
                    "feature_view": "full",
                    "model": "synthetic-test-model",
                    "probability_up": 0.9 if record["direction"] else 0.1,
                    "split": "test",
                },
                sort_keys=True,
            )
            + "\n"
            for record in labels
        ),
        encoding="utf-8",
    )
    output_dir = tmp_path / "simulation"

    status = main(
        [
            "run-simulation",
            "--build-dir",
            str(build.build_dir),
            "--predictions",
            str(predictions),
            "--feature-view",
            "full",
            "--acknowledge-proxy-execution",
            "--output-dir",
            str(output_dir),
        ]
    )

    assert status == 0
    report = json.loads((output_dir / "simulation_report.json").read_text())
    assert report["economic_claim_allowed"] is False
    assert report["execution_evidence"] == "explicit_bps_proxies_without_quote_or_fill_data"
    manifest = output_dir / "simulation_manifest.json"
    assert main(["verify-artifacts", "--manifest", str(manifest)]) == 0
