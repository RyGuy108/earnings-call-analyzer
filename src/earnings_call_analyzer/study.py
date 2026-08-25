"""Deterministic study locks for frozen, auditable evaluation choices."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import asdict
from enum import StrEnum
from pathlib import Path
from typing import Any

from earnings_call_analyzer.baselines import BaselineConfig
from earnings_call_analyzer.controls import EarningsSurprise, align_earnings_surprises
from earnings_call_analyzer.dataset import ResearchExample
from earnings_call_analyzer.pipeline import LABEL_DEFINITION
from earnings_call_analyzer.splits import SplitAssignment, SplitName
from earnings_call_analyzer.storage import sha256_file, sha256_json
from earnings_call_analyzer.text_events import normalized_text_artifact

STUDY_LOCK_SCHEMA_VERSION = "2"
_DIGEST_PATTERN = re.compile(r"[0-9a-f]{64}")
_PRIMARY_MODELS = (
    "earnings_surprise_logistic",
    "tfidf_plus_earnings_surprise_logistic",
)


class EvidenceTier(StrEnum):
    SYNTHETIC = "synthetic"
    LICENSED_UNVERIFIED = "licensed_unverified"
    LICENSED_AUDITED = "licensed_audited"


class PrimaryMetric(StrEnum):
    LOG_LOSS = "log_loss"
    BRIER_SCORE = "brier_score"


def validate_study_alignment(
    examples: Iterable[ResearchExample],
    assignments: Iterable[SplitAssignment],
    surprises: Iterable[EarningsSurprise],
) -> dict[str, int]:
    examples = tuple(examples)
    example_by_id = {item.event_id: item for item in examples}
    if not examples or len(example_by_id) != len(examples):
        raise ValueError("study examples must be non-empty with unique event IDs")
    assignment_list = tuple(assignments)
    assignment_by_id = {item.event_id: item for item in assignment_list}
    if len(assignment_by_id) != len(assignment_list) or set(assignment_by_id) != set(
        example_by_id
    ):
        raise ValueError("study assignments must cover every event exactly once")
    for event_id, example in example_by_id.items():
        assignment = assignment_by_id[event_id]
        if assignment.group_id != event_id:
            raise ValueError(f"study split group mismatch for event_id {event_id!r}")
        if (
            assignment.feature_available_at != example.feature_available_at
            or assignment.label_ended_at != example.label_ended_at
        ):
            raise ValueError(f"study split timestamps are stale for event_id {event_id!r}")
    align_earnings_surprises(examples, surprises)
    counts = Counter(item.split.value for item in assignment_list)
    for required in (SplitName.TRAIN, SplitName.VALIDATION, SplitName.TEST):
        if counts[required.value] < 1:
            raise ValueError(f"study lock requires a non-empty {required.value} split")
    return dict(sorted(counts.items()))


def study_input_hashes(
    *,
    build_dir: Path,
    assignments_path: Path,
    earnings_surprises_path: Path,
) -> tuple[str, dict[str, str]]:
    manifest_path = build_dir / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"unable to read dataset manifest at {manifest_path}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError("dataset manifest must be a JSON object")
    build_id = manifest.get("build_id")
    if not isinstance(build_id, str) or not _DIGEST_PATTERN.fullmatch(build_id):
        raise ValueError("dataset manifest has an invalid build_id")
    if build_dir.name != build_id:
        raise ValueError("dataset directory name does not match its build_id")
    labeled_hash = sha256_file(build_dir / "labeled_events.jsonl")
    _, normalized_text_path = normalized_text_artifact(build_dir)
    text_hash = sha256_file(normalized_text_path)
    outputs = manifest.get("outputs", {})
    if (
        outputs.get("labeled_events", {}).get("sha256") != labeled_hash
        or outputs.get("normalized_text_events", {}).get("sha256") != text_hash
    ):
        raise ValueError("dataset artifacts do not match the dataset manifest")
    return build_id, {
        "dataset_manifest_sha256": sha256_file(manifest_path),
        "earnings_surprises_sha256": sha256_file(earnings_surprises_path),
        "labeled_events_sha256": labeled_hash,
        "normalized_text_events_sha256": text_hash,
        "split_assignments_sha256": sha256_file(assignments_path),
    }


def create_study_lock(
    *,
    study_id: str,
    evidence_tier: EvidenceTier,
    primary_metric: PrimaryMetric,
    dataset_build_id: str,
    input_hashes: Mapping[str, str],
    split_counts: Mapping[str, int],
    surprise_definition: str,
    baseline_config: BaselineConfig,
) -> dict[str, Any]:
    if not isinstance(study_id, str) or not study_id.strip():
        raise ValueError("study_id must be non-empty")
    if not _DIGEST_PATTERN.fullmatch(dataset_build_id):
        raise ValueError("dataset_build_id must be a SHA-256 digest")
    expected_hashes = {
        "dataset_manifest_sha256",
        "earnings_surprises_sha256",
        "labeled_events_sha256",
        "normalized_text_events_sha256",
        "split_assignments_sha256",
    }
    if set(input_hashes) != expected_hashes or any(
        not isinstance(value, str) or not _DIGEST_PATTERN.fullmatch(value)
        for value in input_hashes.values()
    ):
        raise ValueError("study input hashes are incomplete or invalid")
    if not surprise_definition.strip():
        raise ValueError("surprise_definition must be non-empty")
    required_counts = {
        name.value for name in (SplitName.TRAIN, SplitName.VALIDATION, SplitName.TEST)
    }
    if not required_counts.issubset(split_counts) or any(
        not isinstance(value, int) or value < 0 for value in split_counts.values()
    ):
        raise ValueError("study split counts are invalid")
    body: dict[str, Any] = {
        "baseline_configuration": asdict(baseline_config),
        "dataset_build_id": dataset_build_id,
        "evidence_tier": EvidenceTier(evidence_tier).value,
        "governance": {
            "automated_research_claim_allowed": False,
            "evidence_tier_is_declarative_not_verified": True,
            "lock_is_not_external_preregistration_proof": True,
            "test_policy": "single_frozen_evaluation",
        },
        "input_hashes": dict(sorted(input_hashes.items())),
        "label_definition": LABEL_DEFINITION,
        "primary_comparison": {
            "candidate_model": _PRIMARY_MODELS[1],
            "difference_definition": (
                "candidate_minus_reference_negative_favors_candidate"
            ),
            "primary_metric": PrimaryMetric(primary_metric).value,
            "reference_model": _PRIMARY_MODELS[0],
        },
        "schema_version": STUDY_LOCK_SCHEMA_VERSION,
        "split_counts": dict(sorted(split_counts.items())),
        "study_id": study_id,
        "surprise_definition": surprise_definition,
    }
    return {**body, "study_lock_sha256": sha256_json(body)}


def load_study_lock(path: Path) -> dict[str, Any]:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"unable to read study lock at {path}: {exc}") from exc
    if not isinstance(record, dict) or record.get("schema_version") != STUDY_LOCK_SCHEMA_VERSION:
        raise ValueError("study lock must be a supported JSON object")
    digest = record.get("study_lock_sha256")
    body = {key: value for key, value in record.items() if key != "study_lock_sha256"}
    if not isinstance(digest, str) or sha256_json(body) != digest:
        raise ValueError("study lock content does not match its digest")
    try:
        BaselineConfig(**record["baseline_configuration"])
        EvidenceTier(record["evidence_tier"])
        PrimaryMetric(record["primary_comparison"]["primary_metric"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"study lock contains invalid frozen choices: {exc}") from exc
    expected_hashes = {
        "dataset_manifest_sha256",
        "earnings_surprises_sha256",
        "labeled_events_sha256",
        "normalized_text_events_sha256",
        "split_assignments_sha256",
    }
    input_hashes = record.get("input_hashes")
    if (
        not isinstance(input_hashes, dict)
        or set(input_hashes) != expected_hashes
        or any(
            not isinstance(value, str) or _DIGEST_PATTERN.fullmatch(value) is None
            for value in input_hashes.values()
        )
    ):
        raise ValueError("study lock contains invalid input hashes")
    comparison = record["primary_comparison"]
    if (
        comparison.get("candidate_model") != _PRIMARY_MODELS[1]
        or comparison.get("reference_model") != _PRIMARY_MODELS[0]
        or comparison.get("difference_definition")
        != "candidate_minus_reference_negative_favors_candidate"
    ):
        raise ValueError("study lock contains an unsupported primary comparison")
    governance = record.get("governance")
    if (
        not isinstance(governance, dict)
        or governance.get("automated_research_claim_allowed") is not False
        or governance.get("lock_is_not_external_preregistration_proof") is not True
        or governance.get("test_policy") != "single_frozen_evaluation"
    ):
        raise ValueError("study lock contains invalid governance controls")
    if record.get("label_definition") != LABEL_DEFINITION:
        raise ValueError("study lock label definition is not supported by this release")
    return record


def verify_study_context(
    lock: Mapping[str, Any],
    *,
    dataset_build_id: str,
    input_hashes: Mapping[str, str],
    baseline_config: BaselineConfig | None = None,
) -> None:
    if lock.get("dataset_build_id") != dataset_build_id:
        raise ValueError("study lock dataset_build_id does not match current data")
    if lock.get("input_hashes") != dict(sorted(input_hashes.items())):
        raise ValueError("study lock input hashes do not match current artifacts")
    if baseline_config is not None and lock.get("baseline_configuration") != asdict(
        baseline_config
    ):
        raise ValueError("baseline configuration does not match the study lock")
