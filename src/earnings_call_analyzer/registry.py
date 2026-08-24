"""Append-only SQLite catalog for verified experiment manifests."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from earnings_call_analyzer.artifacts import verify_experiment_manifest
from earnings_call_analyzer.storage import sha256_file

REGISTRY_SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class RegistrationResult:
    experiment_id: str
    inserted: bool
    workflow: str


def _connect(database_path: Path) -> sqlite3.Connection:
    try:
        connection = sqlite3.connect(database_path, timeout=30.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection
    except sqlite3.DatabaseError as exc:
        raise ValueError(f"unable to open experiment registry at {database_path}: {exc}") from exc


def _initialize_schema(connection: sqlite3.Connection) -> None:
    version = int(connection.execute("PRAGMA user_version").fetchone()[0])
    if version not in {0, REGISTRY_SCHEMA_VERSION}:
        raise ValueError(
            f"unsupported experiment registry schema version {version}; "
            f"expected {REGISTRY_SCHEMA_VERSION}"
        )
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS experiments (
            experiment_id TEXT PRIMARY KEY CHECK(length(experiment_id) = 64),
            manifest_file_sha256 TEXT NOT NULL CHECK(length(manifest_file_sha256) = 64),
            manifest_path TEXT NOT NULL,
            workflow TEXT NOT NULL CHECK(length(workflow) > 0),
            artifact_count INTEGER NOT NULL CHECK(artifact_count > 0),
            input_count INTEGER NOT NULL CHECK(input_count >= 0)
        ) STRICT;

        CREATE TABLE IF NOT EXISTS artifacts (
            experiment_id TEXT NOT NULL REFERENCES experiments(experiment_id),
            name TEXT NOT NULL CHECK(length(name) > 0),
            relative_path TEXT NOT NULL CHECK(length(relative_path) > 0),
            sha256 TEXT NOT NULL CHECK(length(sha256) = 64),
            PRIMARY KEY (experiment_id, name),
            UNIQUE (experiment_id, relative_path)
        ) STRICT;

        CREATE TABLE IF NOT EXISTS inputs (
            experiment_id TEXT NOT NULL REFERENCES experiments(experiment_id),
            name TEXT NOT NULL CHECK(length(name) > 0),
            sha256 TEXT NOT NULL CHECK(length(sha256) = 64),
            PRIMARY KEY (experiment_id, name)
        ) STRICT;

        CREATE INDEX IF NOT EXISTS experiments_by_workflow
        ON experiments(workflow, experiment_id);

        CREATE TRIGGER IF NOT EXISTS experiments_no_update
        BEFORE UPDATE ON experiments BEGIN
            SELECT RAISE(ABORT, 'experiment registry is append-only');
        END;
        CREATE TRIGGER IF NOT EXISTS experiments_no_delete
        BEFORE DELETE ON experiments BEGIN
            SELECT RAISE(ABORT, 'experiment registry is append-only');
        END;
        CREATE TRIGGER IF NOT EXISTS artifacts_no_update
        BEFORE UPDATE ON artifacts BEGIN
            SELECT RAISE(ABORT, 'experiment registry is append-only');
        END;
        CREATE TRIGGER IF NOT EXISTS artifacts_no_delete
        BEFORE DELETE ON artifacts BEGIN
            SELECT RAISE(ABORT, 'experiment registry is append-only');
        END;
        CREATE TRIGGER IF NOT EXISTS inputs_no_update
        BEFORE UPDATE ON inputs BEGIN
            SELECT RAISE(ABORT, 'experiment registry is append-only');
        END;
        CREATE TRIGGER IF NOT EXISTS inputs_no_delete
        BEFORE DELETE ON inputs BEGIN
            SELECT RAISE(ABORT, 'experiment registry is append-only');
        END;
        """
    )
    connection.execute(f"PRAGMA user_version = {REGISTRY_SCHEMA_VERSION}")


def _manifest_artifacts(manifest: dict[str, Any]) -> tuple[tuple[str, str, str], ...]:
    return tuple(
        (name, record["path"], record["sha256"])
        for name, record in sorted(manifest["artifacts"].items())
    )


def _manifest_inputs(manifest: dict[str, Any]) -> tuple[tuple[str, str], ...]:
    return tuple(sorted(manifest["inputs"].items()))


def register_experiment(database_path: Path, manifest_path: Path) -> RegistrationResult:
    """Verify a completed run, then atomically append it to the local registry."""

    manifest = verify_experiment_manifest(manifest_path)
    experiment_id = manifest["manifest_body_sha256"]
    resolved_manifest = str(manifest_path.resolve())
    manifest_file_sha256 = sha256_file(manifest_path)
    artifact_rows = _manifest_artifacts(manifest)
    input_rows = _manifest_inputs(manifest)
    database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = _connect(database_path)
    try:
        _initialize_schema(connection)
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                """
                SELECT manifest_file_sha256, manifest_path, workflow, artifact_count, input_count
                FROM experiments WHERE experiment_id = ?
                """,
                (experiment_id,),
            ).fetchone()
            if existing is not None:
                expected = (
                    manifest_file_sha256,
                    resolved_manifest,
                    manifest["workflow"],
                    len(artifact_rows),
                    len(input_rows),
                )
                actual = tuple(existing)
                if actual != expected:
                    raise ValueError(
                        "experiment is already registered with different provenance metadata"
                    )
                registered_artifacts = tuple(
                    tuple(row)
                    for row in connection.execute(
                        """
                        SELECT name, relative_path, sha256 FROM artifacts
                        WHERE experiment_id = ? ORDER BY name
                        """,
                        (experiment_id,),
                    ).fetchall()
                )
                registered_inputs = tuple(
                    tuple(row)
                    for row in connection.execute(
                        """
                        SELECT name, sha256 FROM inputs
                        WHERE experiment_id = ? ORDER BY name
                        """,
                        (experiment_id,),
                    ).fetchall()
                )
                if registered_artifacts != artifact_rows or registered_inputs != input_rows:
                    raise ValueError(
                        "experiment is already registered with different normalized rows"
                    )
                return RegistrationResult(
                    experiment_id=experiment_id,
                    inserted=False,
                    workflow=manifest["workflow"],
                )
            connection.execute(
                """
                INSERT INTO experiments(
                    experiment_id, manifest_file_sha256, manifest_path, workflow,
                    artifact_count, input_count
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    experiment_id,
                    manifest_file_sha256,
                    resolved_manifest,
                    manifest["workflow"],
                    len(artifact_rows),
                    len(input_rows),
                ),
            )
            connection.executemany(
                """
                INSERT INTO artifacts(experiment_id, name, relative_path, sha256)
                VALUES (?, ?, ?, ?)
                """,
                (
                    (experiment_id, name, relative_path, digest)
                    for name, relative_path, digest in artifact_rows
                ),
            )
            connection.executemany(
                "INSERT INTO inputs(experiment_id, name, sha256) VALUES (?, ?, ?)",
                ((experiment_id, name, digest) for name, digest in input_rows),
            )
    except sqlite3.DatabaseError as exc:
        raise ValueError(f"unable to register experiment: {exc}") from exc
    finally:
        connection.close()
    return RegistrationResult(
        experiment_id=experiment_id,
        inserted=True,
        workflow=manifest["workflow"],
    )


def list_experiments(
    database_path: Path, *, workflow: str | None = None
) -> tuple[dict[str, Any], ...]:
    """Return stable registry summaries using bound SQL parameters."""

    if not database_path.is_file():
        raise ValueError(f"experiment registry does not exist: {database_path}")
    connection = _connect(database_path)
    try:
        _initialize_schema(connection)
        connection.execute("PRAGMA query_only = ON")
        if workflow is None:
            rows = connection.execute(
                """
                SELECT experiment_id, workflow, manifest_path, artifact_count, input_count
                FROM experiments ORDER BY workflow, experiment_id
                """
            ).fetchall()
        else:
            rows = connection.execute(
                """
                SELECT experiment_id, workflow, manifest_path, artifact_count, input_count
                FROM experiments WHERE workflow = ? ORDER BY experiment_id
                """,
                (workflow,),
            ).fetchall()
        return tuple(dict(row) for row in rows)
    except sqlite3.DatabaseError as exc:
        raise ValueError(f"unable to query experiment registry: {exc}") from exc
    finally:
        connection.close()


def audit_experiment_registry(database_path: Path) -> dict[str, Any]:
    """Re-verify registered manifests, artifacts, and normalized SQL child rows."""

    summaries = list_experiments(database_path)
    connection = _connect(database_path)
    try:
        connection.execute("PRAGMA query_only = ON")
        workflows: dict[str, int] = {}
        for summary in summaries:
            experiment_id = summary["experiment_id"]
            manifest_path = Path(summary["manifest_path"])
            manifest = verify_experiment_manifest(manifest_path)
            if manifest["manifest_body_sha256"] != experiment_id:
                raise ValueError(f"registry experiment ID mismatch: {experiment_id}")
            registered_file_hash = connection.execute(
                "SELECT manifest_file_sha256 FROM experiments WHERE experiment_id = ?",
                (experiment_id,),
            ).fetchone()[0]
            if sha256_file(manifest_path) != registered_file_hash:
                raise ValueError(f"registered manifest file hash mismatch: {experiment_id}")
            artifact_rows = tuple(
                tuple(row)
                for row in connection.execute(
                    """
                    SELECT name, relative_path, sha256 FROM artifacts
                    WHERE experiment_id = ? ORDER BY name
                    """,
                    (experiment_id,),
                ).fetchall()
            )
            input_rows = tuple(
                tuple(row)
                for row in connection.execute(
                    """
                    SELECT name, sha256 FROM inputs
                    WHERE experiment_id = ? ORDER BY name
                    """,
                    (experiment_id,),
                ).fetchall()
            )
            if artifact_rows != _manifest_artifacts(manifest):
                raise ValueError(f"registered artifact rows do not match: {experiment_id}")
            if input_rows != _manifest_inputs(manifest):
                raise ValueError(f"registered input rows do not match: {experiment_id}")
            workflows[summary["workflow"]] = workflows.get(summary["workflow"], 0) + 1
        return {
            "experiment_count": len(summaries),
            "status": "verified",
            "workflow_counts": dict(sorted(workflows.items())),
        }
    except (OSError, sqlite3.DatabaseError) as exc:
        raise ValueError(f"unable to audit experiment registry: {exc}") from exc
    finally:
        connection.close()
