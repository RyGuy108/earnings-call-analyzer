"""Governance and coverage checks for the licensed real-data pilot.

This module intentionally consumes metadata rather than transcript text, prices, EPS values,
labels, or predictions.  Its reports can establish ingestion coverage; they cannot establish
predictive performance.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from earnings_call_analyzer.domain import format_timestamp, parse_timestamp

PILOT_SCHEMA_VERSION = "1"
_ALLOWED_OPERATIONS = frozenset({"coverage_audit", "ingestion_audit"})
_PROVIDER_ROLES = frozenset({"earnings_surprises", "market_prices", "transcripts"})


class EntitlementStatus(StrEnum):
    PENDING_WRITTEN_APPROVAL = "pending_written_approval"
    APPROVED = "approved"
    REJECTED = "rejected"


def _required_string(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def _strict_bool(value: object, field: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{field} must be a boolean")
    return value


def _strict_int(value: object, field: str) -> int:
    if type(value) is not int:
        raise ValueError(f"{field} must be an integer")
    return value


def _strict_fields(record: Mapping[str, object], expected: set[str], context: str) -> None:
    if set(record) != expected:
        missing = sorted(expected - set(record))
        extra = sorted(set(record) - expected)
        raise ValueError(f"{context} fields do not match schema: missing={missing} extra={extra}")


def calendar_quarter_count(start: date, end: date) -> int:
    """Return the number of inclusive calendar quarters touched by a date interval."""

    if start > end:
        raise ValueError("pilot start_date must not follow end_date")
    start_index = start.year * 4 + (start.month - 1) // 3
    end_index = end.year * 4 + (end.month - 1) // 3
    return end_index - start_index + 1


@dataclass(frozen=True, slots=True)
class PilotScope:
    start_date: date
    end_date: date
    target_event_minimum: int
    target_event_maximum: int
    target_company_count: int
    minimum_company_count: int
    minimum_calendar_quarters: int
    sampling_seed: int
    universe_rule: str
    selection_bias_note: str

    def __post_init__(self) -> None:
        if self.start_date > self.end_date:
            raise ValueError("pilot start_date must not follow end_date")
        if not 100 <= self.target_event_minimum <= self.target_event_maximum <= 300:
            raise ValueError("pilot event target must stay within the inclusive range 100 to 300")
        if self.target_company_count < self.minimum_company_count or self.minimum_company_count < 2:
            raise ValueError("pilot company targets are inconsistent")
        if self.minimum_calendar_quarters < 8:
            raise ValueError("pilot must require at least eight calendar quarters")
        if calendar_quarter_count(self.start_date, self.end_date) < self.minimum_calendar_quarters:
            raise ValueError("pilot date interval does not span the required calendar quarters")
        _required_string(self.universe_rule, "scope.universe_rule")
        _required_string(self.selection_bias_note, "scope.selection_bias_note")


@dataclass(frozen=True, slots=True)
class ProviderSelection:
    role: str
    name: str
    documentation_url: str
    terms_url: str

    def __post_init__(self) -> None:
        if self.role not in _PROVIDER_ROLES:
            raise ValueError(f"unsupported provider role {self.role!r}")
        _required_string(self.name, f"providers.{self.role}.name")
        for field in ("documentation_url", "terms_url"):
            value = _required_string(getattr(self, field), f"providers.{self.role}.{field}")
            if not value.startswith("https://"):
                raise ValueError(f"providers.{self.role}.{field} must use HTTPS")


@dataclass(frozen=True, slots=True)
class LicenseGate:
    status: EntitlementStatus
    license_reference: str
    local_research_allowed: bool
    local_raw_cache_allowed: bool
    derived_audit_publication_allowed: bool
    external_ai_processing_allowed: bool

    @property
    def local_audit_allowed(self) -> bool:
        return (
            self.status is EntitlementStatus.APPROVED
            and self.local_research_allowed
            and self.local_raw_cache_allowed
        )

    @property
    def assistant_assisted_audit_allowed(self) -> bool:
        return self.local_audit_allowed and self.external_ai_processing_allowed


@dataclass(frozen=True, slots=True)
class PilotSpec:
    pilot_id: str
    scope: PilotScope
    providers: tuple[ProviderSelection, ...]
    license_gate: LicenseGate
    allowed_operations: frozenset[str]
    modeling_allowed: bool
    predictive_performance_claims_allowed: bool
    public_artifacts_allowed: bool
    schema_version: str = PILOT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _required_string(self.pilot_id, "pilot_id")
        if self.schema_version != PILOT_SCHEMA_VERSION:
            raise ValueError("unsupported pilot schema_version")
        roles = [provider.role for provider in self.providers]
        if set(roles) != _PROVIDER_ROLES or len(roles) != len(_PROVIDER_ROLES):
            raise ValueError("pilot requires exactly one provider for each required role")
        if self.allowed_operations != _ALLOWED_OPERATIONS:
            raise ValueError("real-data pilot permits only ingestion_audit and coverage_audit")
        if self.modeling_allowed or self.predictive_performance_claims_allowed:
            raise ValueError("real-data pilot cannot enable modeling or performance claims")
        if (
            self.public_artifacts_allowed
            and not self.license_gate.derived_audit_publication_allowed
        ):
            raise ValueError("public artifacts require explicit derived-audit publication rights")

    def governance_report(self) -> dict[str, Any]:
        return {
            "allowed_operations": sorted(self.allowed_operations),
            "assistant_assisted_audit_allowed": self.license_gate.assistant_assisted_audit_allowed,
            "derived_audit_publication_allowed": (
                self.license_gate.derived_audit_publication_allowed
            ),
            "license_reference": self.license_gate.license_reference,
            "license_status": self.license_gate.status.value,
            "local_audit_allowed": self.license_gate.local_audit_allowed,
            "modeling_allowed": False,
            "pilot_id": self.pilot_id,
            "predictive_performance_claims_allowed": False,
            "public_artifacts_allowed": self.public_artifacts_allowed,
            "schema_version": self.schema_version,
        }


_SPEC_FIELDS = {
    "allowed_operations",
    "license_gate",
    "modeling_allowed",
    "pilot_id",
    "predictive_performance_claims_allowed",
    "providers",
    "public_artifacts_allowed",
    "schema_version",
    "scope",
}
_SCOPE_FIELDS = {
    "end_date",
    "minimum_calendar_quarters",
    "minimum_company_count",
    "sampling_seed",
    "selection_bias_note",
    "start_date",
    "target_company_count",
    "target_event_maximum",
    "target_event_minimum",
    "universe_rule",
}
_PROVIDER_FIELDS = {"documentation_url", "name", "role", "terms_url"}
_LICENSE_FIELDS = {
    "derived_audit_publication_allowed",
    "external_ai_processing_allowed",
    "license_reference",
    "local_raw_cache_allowed",
    "local_research_allowed",
    "status",
}


def pilot_spec_from_dict(record: Mapping[str, object]) -> PilotSpec:
    _strict_fields(record, _SPEC_FIELDS, "pilot spec")
    scope_raw = record["scope"]
    if not isinstance(scope_raw, Mapping):
        raise ValueError("scope must be an object")
    _strict_fields(scope_raw, _SCOPE_FIELDS, "pilot scope")
    scope = PilotScope(
        start_date=date.fromisoformat(_required_string(scope_raw["start_date"], "start_date")),
        end_date=date.fromisoformat(_required_string(scope_raw["end_date"], "end_date")),
        target_event_minimum=_strict_int(
            scope_raw["target_event_minimum"], "target_event_minimum"
        ),
        target_event_maximum=_strict_int(
            scope_raw["target_event_maximum"], "target_event_maximum"
        ),
        target_company_count=_strict_int(
            scope_raw["target_company_count"], "target_company_count"
        ),
        minimum_company_count=_strict_int(
            scope_raw["minimum_company_count"], "minimum_company_count"
        ),
        minimum_calendar_quarters=_strict_int(
            scope_raw["minimum_calendar_quarters"], "minimum_calendar_quarters"
        ),
        sampling_seed=_strict_int(scope_raw["sampling_seed"], "sampling_seed"),
        universe_rule=_required_string(scope_raw["universe_rule"], "universe_rule"),
        selection_bias_note=_required_string(
            scope_raw["selection_bias_note"], "selection_bias_note"
        ),
    )

    providers_raw = record["providers"]
    if not isinstance(providers_raw, list):
        raise ValueError("providers must be an array")
    providers: list[ProviderSelection] = []
    for index, item in enumerate(providers_raw):
        if not isinstance(item, Mapping):
            raise ValueError(f"providers[{index}] must be an object")
        _strict_fields(item, _PROVIDER_FIELDS, f"providers[{index}]")
        providers.append(
            ProviderSelection(
                role=_required_string(item["role"], f"providers[{index}].role"),
                name=_required_string(item["name"], f"providers[{index}].name"),
                documentation_url=_required_string(
                    item["documentation_url"], f"providers[{index}].documentation_url"
                ),
                terms_url=_required_string(
                    item["terms_url"], f"providers[{index}].terms_url"
                ),
            )
        )

    license_raw = record["license_gate"]
    if not isinstance(license_raw, Mapping):
        raise ValueError("license_gate must be an object")
    _strict_fields(license_raw, _LICENSE_FIELDS, "license_gate")
    gate = LicenseGate(
        status=EntitlementStatus(
            _required_string(license_raw["status"], "license_gate.status")
        ),
        license_reference=_required_string(
            license_raw["license_reference"], "license_gate.license_reference"
        ),
        local_research_allowed=_strict_bool(
            license_raw["local_research_allowed"], "license_gate.local_research_allowed"
        ),
        local_raw_cache_allowed=_strict_bool(
            license_raw["local_raw_cache_allowed"], "license_gate.local_raw_cache_allowed"
        ),
        derived_audit_publication_allowed=_strict_bool(
            license_raw["derived_audit_publication_allowed"],
            "license_gate.derived_audit_publication_allowed",
        ),
        external_ai_processing_allowed=_strict_bool(
            license_raw["external_ai_processing_allowed"],
            "license_gate.external_ai_processing_allowed",
        ),
    )
    operations_raw = record["allowed_operations"]
    if not isinstance(operations_raw, list) or not all(
        isinstance(item, str) for item in operations_raw
    ):
        raise ValueError("allowed_operations must be an array of strings")
    return PilotSpec(
        pilot_id=_required_string(record["pilot_id"], "pilot_id"),
        scope=scope,
        providers=tuple(providers),
        license_gate=gate,
        allowed_operations=frozenset(operations_raw),
        modeling_allowed=_strict_bool(record["modeling_allowed"], "modeling_allowed"),
        predictive_performance_claims_allowed=_strict_bool(
            record["predictive_performance_claims_allowed"],
            "predictive_performance_claims_allowed",
        ),
        public_artifacts_allowed=_strict_bool(
            record["public_artifacts_allowed"], "public_artifacts_allowed"
        ),
        schema_version=_required_string(record["schema_version"], "schema_version"),
    )


def load_pilot_spec(path: Path) -> PilotSpec:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("pilot spec must be a JSON object")
    return pilot_spec_from_dict(payload)


_METADATA_FIELDS = {
    "adjusted_prices_present",
    "call_ended_at",
    "company_id",
    "event_id",
    "point_in_time_surprise_present",
    "revision_id",
    "stable_identifier_verified",
    "surprise_available_at",
    "transcript_available_at",
    "transcript_updated_at",
}


@dataclass(frozen=True, slots=True)
class PilotEventMetadata:
    event_id: str
    company_id: str
    call_ended_at: datetime
    transcript_available_at: datetime | None
    transcript_updated_at: datetime | None
    revision_id: str | None
    stable_identifier_verified: bool
    adjusted_prices_present: bool
    point_in_time_surprise_present: bool
    surprise_available_at: datetime | None

    def __post_init__(self) -> None:
        _required_string(self.event_id, "event_id")
        _required_string(self.company_id, "company_id")
        if self.call_ended_at.tzinfo is None or self.call_ended_at.utcoffset() is None:
            raise ValueError("call_ended_at must be timezone-aware")
        for name in (
            "transcript_available_at",
            "transcript_updated_at",
            "surprise_available_at",
        ):
            value = getattr(self, name)
            if value is not None and (value.tzinfo is None or value.utcoffset() is None):
                raise ValueError(f"{name} must be timezone-aware")
        if self.transcript_available_at is None:
            if self.transcript_updated_at is not None or self.revision_id is not None:
                raise ValueError("missing transcripts cannot define revision metadata")
        else:
            if self.transcript_available_at < self.call_ended_at:
                raise ValueError("transcript_available_at cannot precede call_ended_at")
            if (
                self.transcript_updated_at is not None
                and self.transcript_updated_at < self.transcript_available_at
            ):
                raise ValueError("transcript_updated_at cannot precede transcript_available_at")
        if self.revision_id is not None:
            _required_string(self.revision_id, "revision_id")
        if self.point_in_time_surprise_present:
            if self.surprise_available_at is None or self.transcript_available_at is None:
                raise ValueError("point-in-time surprise coverage requires both availability times")
            if self.surprise_available_at > self.transcript_available_at:
                raise ValueError("earnings surprise was not available by the transcript cutoff")
        elif self.surprise_available_at is not None:
            raise ValueError("surprise_available_at requires point_in_time_surprise_present=true")

    @property
    def calendar_quarter(self) -> str:
        quarter = (self.call_ended_at.month - 1) // 3 + 1
        return f"{self.call_ended_at.year}-Q{quarter}"

    @property
    def has_revision_metadata(self) -> bool:
        return self.transcript_updated_at is not None and self.revision_id is not None

    @property
    def was_revised(self) -> bool:
        return (
            self.transcript_available_at is not None
            and self.transcript_updated_at is not None
            and self.transcript_updated_at > self.transcript_available_at
        )


def _optional_timestamp(record: Mapping[str, object], field: str) -> datetime | None:
    value = record[field]
    if value is None:
        return None
    return parse_timestamp(_required_string(value, field), field=field)


def _event_metadata_from_dict(record: Mapping[str, object]) -> PilotEventMetadata:
    _strict_fields(record, _METADATA_FIELDS, "pilot event metadata")
    revision_raw = record["revision_id"]
    if revision_raw is not None and not isinstance(revision_raw, str):
        raise ValueError("revision_id must be a string or null")
    return PilotEventMetadata(
        event_id=_required_string(record["event_id"], "event_id"),
        company_id=_required_string(record["company_id"], "company_id"),
        call_ended_at=parse_timestamp(
            _required_string(record["call_ended_at"], "call_ended_at"),
            field="call_ended_at",
        ),
        transcript_available_at=_optional_timestamp(record, "transcript_available_at"),
        transcript_updated_at=_optional_timestamp(record, "transcript_updated_at"),
        revision_id=revision_raw.strip() if revision_raw is not None else None,
        stable_identifier_verified=_strict_bool(
            record["stable_identifier_verified"], "stable_identifier_verified"
        ),
        adjusted_prices_present=_strict_bool(
            record["adjusted_prices_present"], "adjusted_prices_present"
        ),
        point_in_time_surprise_present=_strict_bool(
            record["point_in_time_surprise_present"], "point_in_time_surprise_present"
        ),
        surprise_available_at=_optional_timestamp(record, "surprise_available_at"),
    )


def load_pilot_event_metadata(path: Path) -> tuple[PilotEventMetadata, ...]:
    records: list[PilotEventMetadata] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            raw = json.loads(line)
            if not isinstance(raw, Mapping):
                raise ValueError(f"pilot metadata line {line_number} must be an object")
            item = _event_metadata_from_dict(raw)
            if item.event_id in seen:
                raise ValueError(f"duplicate pilot event_id {item.event_id!r}")
            seen.add(item.event_id)
            records.append(item)
    if not records:
        raise ValueError("pilot metadata contains no events")
    return tuple(records)


def audit_pilot_coverage(
    spec: PilotSpec, events: Iterable[PilotEventMetadata]
) -> dict[str, Any]:
    """Build an audit-only coverage report after enforcing the license gate."""

    if not spec.license_gate.local_audit_allowed:
        raise PermissionError("pilot license gate is not approved for local research and caching")
    ordered = tuple(sorted(events, key=lambda item: (item.call_ended_at, item.event_id)))
    in_scope = tuple(
        item
        for item in ordered
        if spec.scope.start_date <= item.call_ended_at.date() <= spec.scope.end_date
    )
    if not in_scope:
        raise ValueError("pilot contains no events inside its declared date scope")
    companies = {item.company_id for item in in_scope}
    quarters = Counter(item.calendar_quarter for item in in_scope)
    event_count = len(in_scope)
    coverage_counts = {
        "adjusted_prices": sum(item.adjusted_prices_present for item in in_scope),
        "point_in_time_earnings_surprises": sum(
            item.point_in_time_surprise_present for item in in_scope
        ),
        "revision_metadata": sum(item.has_revision_metadata for item in in_scope),
        "stable_company_identifiers": sum(
            item.stable_identifier_verified for item in in_scope
        ),
        "transcript_availability_times": sum(
            item.transcript_available_at is not None for item in in_scope
        ),
    }
    requirements = {
        "adjusted_price_coverage_complete": coverage_counts["adjusted_prices"] == event_count,
        "calendar_quarter_minimum_met": len(quarters)
        >= spec.scope.minimum_calendar_quarters,
        "company_minimum_met": len(companies) >= spec.scope.minimum_company_count,
        "event_count_within_target": (
            spec.scope.target_event_minimum <= event_count <= spec.scope.target_event_maximum
        ),
        "point_in_time_surprise_coverage_complete": (
            coverage_counts["point_in_time_earnings_surprises"] == event_count
        ),
        "revision_metadata_coverage_complete": (
            coverage_counts["revision_metadata"] == event_count
        ),
        "stable_identifier_coverage_complete": (
            coverage_counts["stable_company_identifiers"] == event_count
        ),
        "transcript_availability_coverage_complete": (
            coverage_counts["transcript_availability_times"] == event_count
        ),
    }
    return {
        "acceptance": {
            "audit_passed": all(requirements.values()),
            "requirements": requirements,
        },
        "coverage": {
            name: {
                "covered_event_count": count,
                "missing_event_count": event_count - count,
                "rate": count / event_count,
            }
            for name, count in sorted(coverage_counts.items())
        },
        "events_by_calendar_quarter": dict(sorted(quarters.items())),
        "governance": spec.governance_report(),
        "observed_revised_event_count": sum(item.was_revised for item in in_scope),
        "out_of_scope_event_count": len(ordered) - event_count,
        "pilot_event_count": event_count,
        "report_kind": "ingestion_and_coverage_audit_only",
        "scope": {
            "end_date": spec.scope.end_date.isoformat(),
            "minimum_calendar_quarters": spec.scope.minimum_calendar_quarters,
            "start_date": spec.scope.start_date.isoformat(),
            "target_event_maximum": spec.scope.target_event_maximum,
            "target_event_minimum": spec.scope.target_event_minimum,
        },
        "unique_calendar_quarter_count": len(quarters),
        "unique_company_count": len(companies),
    }


def pilot_event_metadata_to_dict(item: PilotEventMetadata) -> dict[str, object]:
    """Expose the exact metadata interchange shape for adapters and tests."""

    return {
        "adjusted_prices_present": item.adjusted_prices_present,
        "call_ended_at": format_timestamp(item.call_ended_at),
        "company_id": item.company_id,
        "event_id": item.event_id,
        "point_in_time_surprise_present": item.point_in_time_surprise_present,
        "revision_id": item.revision_id,
        "stable_identifier_verified": item.stable_identifier_verified,
        "surprise_available_at": (
            format_timestamp(item.surprise_available_at)
            if item.surprise_available_at is not None
            else None
        ),
        "transcript_available_at": (
            format_timestamp(item.transcript_available_at)
            if item.transcript_available_at is not None
            else None
        ),
        "transcript_updated_at": (
            format_timestamp(item.transcript_updated_at)
            if item.transcript_updated_at is not None
            else None
        ),
    }
