"""Hash manifests for completed experiment output sets."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any

from earnings_call_analyzer.storage import atomic_write_json, sha256_file, sha256_json

EXPERIMENT_MANIFEST_SCHEMA_VERSION = "1"
_DIGEST_PATTERN = re.compile(r"[0-9a-f]{64}")


def _validate_digest(value: object, *, field: str) -> str:
    if not isinstance(value, str) or _DIGEST_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")
    return value


def _artifact_relative_path(output_dir: Path, artifact_path: Path) -> str:
    root = output_dir.resolve()
    resolved = artifact_path.resolve()
    try:
        relative = resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"artifact must be inside output_dir: {artifact_path}") from exc
    if not resolved.is_file():
        raise ValueError(f"artifact must be an existing regular file: {artifact_path}")
    return relative.as_posix()


def write_experiment_manifest(
    output_dir: Path,
    *,
    workflow: str,
    artifacts: Mapping[str, Path],
    inputs: Mapping[str, str],
    manifest_name: str,
) -> Path:
    """Write the manifest last so it is the commit marker for a complete output set."""

    if not isinstance(workflow, str) or not workflow.strip():
        raise ValueError("workflow must be non-empty")
    if not artifacts:
        raise ValueError("an experiment manifest requires at least one artifact")
    if Path(manifest_name).name != manifest_name or not manifest_name.endswith(".json"):
        raise ValueError("manifest_name must be a simple JSON filename")
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / manifest_name
    artifact_records: dict[str, dict[str, str]] = {}
    seen_paths: set[str] = set()
    for name, artifact_path in sorted(artifacts.items()):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("artifact names must be non-empty")
        relative_path = _artifact_relative_path(output_dir, artifact_path)
        if relative_path == manifest_name:
            raise ValueError("an experiment manifest cannot include itself as an artifact")
        if relative_path in seen_paths:
            raise ValueError(f"duplicate artifact path: {relative_path}")
        seen_paths.add(relative_path)
        artifact_records[name] = {
            "path": relative_path,
            "sha256": sha256_file(artifact_path),
        }
    validated_inputs: dict[str, str] = {}
    for name, digest in sorted(inputs.items()):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("input names must be non-empty")
        validated_inputs[name] = _validate_digest(digest, field=f"inputs.{name}")
    manifest: dict[str, Any] = {
        "artifacts": artifact_records,
        "completion_marker": "written_after_all_listed_artifacts",
        "inputs": validated_inputs,
        "schema_version": EXPERIMENT_MANIFEST_SCHEMA_VERSION,
        "workflow": workflow,
    }
    manifest["manifest_body_sha256"] = sha256_json(manifest)
    atomic_write_json(manifest_path, manifest)
    return manifest_path


def verify_experiment_manifest(manifest_path: Path) -> dict[str, Any]:
    """Validate the manifest body and every listed artifact against current bytes."""

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"unable to read experiment manifest at {manifest_path}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError("experiment manifest must be a JSON object")
    if manifest.get("schema_version") != EXPERIMENT_MANIFEST_SCHEMA_VERSION:
        raise ValueError("unsupported experiment manifest schema version")
    if (
        not isinstance(manifest.get("workflow"), str)
        or not manifest["workflow"].strip()
        or manifest.get("completion_marker") != "written_after_all_listed_artifacts"
    ):
        raise ValueError("experiment manifest has invalid workflow or completion metadata")
    expected_body_digest = _validate_digest(
        manifest.get("manifest_body_sha256"), field="manifest_body_sha256"
    )
    body = {key: value for key, value in manifest.items() if key != "manifest_body_sha256"}
    if sha256_json(body) != expected_body_digest:
        raise ValueError("experiment manifest body hash mismatch")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict) or not artifacts:
        raise ValueError("experiment manifest must list at least one artifact")
    root = manifest_path.parent.resolve()
    seen_paths: set[str] = set()
    for name, record in sorted(artifacts.items()):
        if not isinstance(name, str) or not name or not isinstance(record, dict):
            raise ValueError("experiment manifest contains an invalid artifact record")
        relative_value = record.get("path")
        if not isinstance(relative_value, str) or not relative_value:
            raise ValueError(f"artifact {name!r} has an invalid relative path")
        relative = PurePosixPath(relative_value)
        if (
            relative.is_absolute()
            or "\\" in relative_value
            or any(part in {"", ".", ".."} for part in relative.parts)
        ):
            raise ValueError(f"artifact {name!r} path must be safe and relative")
        resolved = (root / Path(*relative.parts)).resolve()
        try:
            resolved.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"artifact {name!r} resolves outside the manifest directory") from exc
        if relative_value in seen_paths:
            raise ValueError(f"duplicate artifact path: {relative_value}")
        seen_paths.add(relative_value)
        expected = _validate_digest(record.get("sha256"), field=f"artifacts.{name}.sha256")
        if not resolved.is_file() or sha256_file(resolved) != expected:
            raise ValueError(f"experiment artifact hash mismatch: {name}")
    inputs = manifest.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("experiment manifest inputs must be a JSON object")
    for name, digest in inputs.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("experiment manifest input names must be non-empty")
        _validate_digest(digest, field=f"inputs.{name}")
    return manifest
