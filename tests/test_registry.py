from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from earnings_call_analyzer.artifacts import write_experiment_manifest
from earnings_call_analyzer.cli import main
from earnings_call_analyzer.registry import (
    audit_experiment_registry,
    list_experiments,
    register_experiment,
)
from earnings_call_analyzer.storage import atomic_write_bytes


def _manifest(tmp_path: Path) -> tuple[Path, Path]:
    output_dir = tmp_path / "experiment"
    report = output_dir / "report.json"
    atomic_write_bytes(report, b"{}\n")
    manifest = write_experiment_manifest(
        output_dir,
        workflow="baseline_experiment",
        artifacts={"report": report},
        inputs={"dataset_sha256": "a" * 64},
        manifest_name="baseline_manifest.json",
    )
    return manifest, report


def test_registry_registration_is_verified_append_only_and_idempotent(
    tmp_path: Path,
) -> None:
    manifest, _ = _manifest(tmp_path)
    database = tmp_path / "experiments.sqlite3"

    first = register_experiment(database, manifest)
    second = register_experiment(database, manifest)

    assert first.inserted is True
    assert second == type(first)(
        experiment_id=first.experiment_id,
        inserted=False,
        workflow="baseline_experiment",
    )
    assert list_experiments(database) == (
        {
            "artifact_count": 1,
            "experiment_id": first.experiment_id,
            "input_count": 1,
            "manifest_path": str(manifest.resolve()),
            "workflow": "baseline_experiment",
        },
    )
    assert audit_experiment_registry(database) == {
        "experiment_count": 1,
        "status": "verified",
        "workflow_counts": {"baseline_experiment": 1},
    }
    with sqlite3.connect(database) as connection:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            connection.execute("UPDATE experiments SET workflow = 'changed'")
    with sqlite3.connect(database) as connection:
        connection.execute(
            "INSERT INTO inputs(experiment_id, name, sha256) VALUES (?, ?, ?)",
            (first.experiment_id, "injected", "b" * 64),
        )
    with pytest.raises(ValueError, match="different normalized rows"):
        register_experiment(database, manifest)


def test_registry_verifies_artifacts_before_creating_database(tmp_path: Path) -> None:
    manifest, report = _manifest(tmp_path)
    database = tmp_path / "experiments.sqlite3"
    atomic_write_bytes(report, b'{"changed":true}\n')

    with pytest.raises(ValueError, match="artifact hash mismatch"):
        register_experiment(database, manifest)

    assert not database.exists()


def test_registry_audit_detects_changed_artifact(tmp_path: Path) -> None:
    manifest, report = _manifest(tmp_path)
    database = tmp_path / "experiments.sqlite3"
    register_experiment(database, manifest)
    atomic_write_bytes(report, b'{"changed":true}\n')

    with pytest.raises(ValueError, match="artifact hash mismatch"):
        audit_experiment_registry(database)


def test_registry_cli_registers_lists_and_audits(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest, _ = _manifest(tmp_path)
    database = tmp_path / "experiments.sqlite3"

    assert main(
        [
            "register-experiment",
            "--database",
            str(database),
            "--manifest",
            str(manifest),
        ]
    ) == 0
    assert main(
        [
            "list-experiments",
            "--database",
            str(database),
            "--workflow",
            "baseline_experiment",
        ]
    ) == 0
    assert main(["audit-experiment-registry", "--database", str(database)]) == 0

    output = capsys.readouterr().out
    assert "inserted=true" in output
    assert '"workflow":"baseline_experiment"' in output
    assert "status=verified experiment_count=1" in output
