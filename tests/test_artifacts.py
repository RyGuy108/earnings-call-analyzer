from __future__ import annotations

import json
from pathlib import Path

import pytest

from earnings_call_analyzer.artifacts import (
    verify_experiment_manifest,
    write_experiment_manifest,
)
from earnings_call_analyzer.storage import atomic_write_bytes, sha256_file, sha256_json


def test_experiment_manifest_verifies_completed_output_set(tmp_path: Path) -> None:
    report = tmp_path / "report.json"
    predictions = tmp_path / "predictions.jsonl"
    atomic_write_bytes(report, b"{}\n")
    atomic_write_bytes(predictions, b'{"event_id":"event-1"}\n')

    manifest_path = write_experiment_manifest(
        tmp_path,
        workflow="baseline_experiment",
        artifacts={"predictions": predictions, "report": report},
        inputs={"dataset_sha256": "a" * 64},
        manifest_name="experiment_manifest.json",
    )

    manifest = verify_experiment_manifest(manifest_path)
    assert list(manifest["artifacts"]) == ["predictions", "report"]
    assert manifest["artifacts"]["report"]["sha256"] == sha256_file(report)
    assert manifest["completion_marker"] == "written_after_all_listed_artifacts"


def test_experiment_manifest_detects_artifact_corruption(tmp_path: Path) -> None:
    report = tmp_path / "report.json"
    atomic_write_bytes(report, b"{}\n")
    manifest_path = write_experiment_manifest(
        tmp_path,
        workflow="simulation",
        artifacts={"report": report},
        inputs={},
        manifest_name="simulation_manifest.json",
    )
    atomic_write_bytes(report, b'{"changed":true}\n')

    with pytest.raises(ValueError, match="artifact hash mismatch"):
        verify_experiment_manifest(manifest_path)


def test_experiment_manifest_rejects_path_traversal(tmp_path: Path) -> None:
    body = {
        "artifacts": {"report": {"path": "../report.json", "sha256": "a" * 64}},
        "completion_marker": "written_after_all_listed_artifacts",
        "inputs": {},
        "schema_version": "1",
        "workflow": "baseline_experiment",
    }
    body["manifest_body_sha256"] = sha256_json(body)
    manifest_path = tmp_path / "experiment_manifest.json"
    manifest_path.write_text(json.dumps(body), encoding="utf-8")

    with pytest.raises(ValueError, match="safe and relative"):
        verify_experiment_manifest(manifest_path)
