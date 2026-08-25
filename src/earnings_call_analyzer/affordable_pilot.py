"""Machine-checkable governance for the no-enterprise-data pilot fallback."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

AFFORDABLE_PILOT_SCHEMA_VERSION = "2"
_ROLES = frozenset(
    {"analyst_surprises", "filing_fundamentals", "language_documents", "market_prices"}
)
_SEMANTICS_BY_ROLE = {
    "analyst_surprises": "analyst_consensus_surprise",
    "filing_fundamentals": "reported_fundamental_change",
    "language_documents": "sec_periodic_filing_text",
    "market_prices": "adjusted_daily_bars",
}
_CURRENT_OPERATIONS = frozenset(
    {
        "documentation_audit",
        "public_sec_ingestion",
        "schema_validation",
        "synthetic_adapter_testing",
    }
)


class ComponentStatus(StrEnum):
    APPROVED_PUBLIC_SOURCE = "approved_public_source"
    PENDING_WRITTEN_CONFIRMATION = "pending_written_confirmation"
    UNAVAILABLE_AFFORDABILITY = "unavailable_affordability"


def _required_string(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def _strict_bool(value: object, field: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{field} must be a boolean")
    return value


def _strict_fields(record: Mapping[str, object], expected: set[str], context: str) -> None:
    if set(record) != expected:
        missing = sorted(expected - set(record))
        extra = sorted(set(record) - expected)
        raise ValueError(f"{context} fields do not match schema: missing={missing} extra={extra}")


@dataclass(frozen=True, slots=True)
class FallbackComponent:
    role: str
    data_semantics: str
    name: str
    status: ComponentStatus
    documentation_url: str
    terms_url: str
    rights_reference: str

    def __post_init__(self) -> None:
        if self.role not in _ROLES:
            raise ValueError(f"unsupported affordable-pilot role {self.role!r}")
        expected_semantics = _SEMANTICS_BY_ROLE[self.role]
        if self.data_semantics != expected_semantics:
            raise ValueError(
                f"role {self.role!r} requires data_semantics {expected_semantics!r}"
            )
        for field in ("name", "rights_reference"):
            _required_string(getattr(self, field), f"components.{self.role}.{field}")
        for field in ("documentation_url", "terms_url"):
            value = _required_string(getattr(self, field), f"components.{self.role}.{field}")
            if not value.startswith("https://"):
                raise ValueError(f"components.{self.role}.{field} must use HTTPS")


@dataclass(frozen=True, slots=True)
class AffordablePilotSpec:
    pilot_id: str
    components: tuple[FallbackComponent, ...]
    current_allowed_operations: frozenset[str]
    live_commercial_ingestion_allowed: bool
    analyst_surprise_comparison_allowed: bool
    modeling_allowed: bool
    predictive_performance_claims_allowed: bool
    public_commercial_artifacts_allowed: bool
    schema_version: str = AFFORDABLE_PILOT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _required_string(self.pilot_id, "pilot_id")
        if self.schema_version != AFFORDABLE_PILOT_SCHEMA_VERSION:
            raise ValueError("unsupported affordable-pilot schema_version")
        roles = [component.role for component in self.components]
        if len(roles) != len(_ROLES) or set(roles) != _ROLES:
            raise ValueError("affordable pilot requires exactly one component for each role")
        if self.current_allowed_operations != _CURRENT_OPERATIONS:
            raise ValueError(
                "affordable pilot operations do not match the approved public-data boundary"
            )
        if self.live_commercial_ingestion_allowed:
            raise ValueError("affordable pilot cannot enable live commercial ingestion yet")
        if self.analyst_surprise_comparison_allowed:
            raise ValueError("affordable pilot has no approved analyst-surprise source")
        if self.modeling_allowed or self.predictive_performance_claims_allowed:
            raise ValueError("affordable pilot cannot enable modeling or performance claims")
        if self.public_commercial_artifacts_allowed:
            raise ValueError("affordable pilot cannot publish commercial-source artifacts")
        by_role = {component.role: component for component in self.components}
        if (
            by_role["analyst_surprises"].status
            is not ComponentStatus.UNAVAILABLE_AFFORDABILITY
        ):
            raise ValueError("analyst-surprise source must remain unavailable in this fallback")
        if (
            by_role["filing_fundamentals"].status
            is not ComponentStatus.APPROVED_PUBLIC_SOURCE
        ):
            raise ValueError("SEC filing fundamentals must be recorded as a public source")
        if (
            by_role["language_documents"].status
            is not ComponentStatus.APPROVED_PUBLIC_SOURCE
        ):
            raise ValueError("SEC filing text must be recorded as a public source")
        if (
            by_role["market_prices"].status
            is not ComponentStatus.PENDING_WRITTEN_CONFIRMATION
        ):
            raise ValueError("market_prices must remain pending written confirmation")

    def governance_report(self) -> dict[str, Any]:
        return {
            "analyst_surprise_comparison_allowed": False,
            "components": {
                component.role: {
                    "data_semantics": component.data_semantics,
                    "name": component.name,
                    "status": component.status.value,
                }
                for component in sorted(self.components, key=lambda item: item.role)
            },
            "current_allowed_operations": sorted(self.current_allowed_operations),
            "live_commercial_ingestion_allowed": False,
            "modeling_allowed": False,
            "pilot_id": self.pilot_id,
            "predictive_performance_claims_allowed": False,
            "public_commercial_artifacts_allowed": False,
            "schema_version": self.schema_version,
        }


_SPEC_FIELDS = {
    "analyst_surprise_comparison_allowed",
    "components",
    "current_allowed_operations",
    "live_commercial_ingestion_allowed",
    "modeling_allowed",
    "pilot_id",
    "predictive_performance_claims_allowed",
    "public_commercial_artifacts_allowed",
    "schema_version",
}
_COMPONENT_FIELDS = {
    "data_semantics",
    "documentation_url",
    "name",
    "rights_reference",
    "role",
    "status",
    "terms_url",
}


def affordable_pilot_spec_from_dict(record: Mapping[str, object]) -> AffordablePilotSpec:
    _strict_fields(record, _SPEC_FIELDS, "affordable pilot spec")
    components_raw = record["components"]
    if not isinstance(components_raw, list):
        raise ValueError("components must be an array")
    components: list[FallbackComponent] = []
    for index, value in enumerate(components_raw):
        if not isinstance(value, Mapping):
            raise ValueError(f"components[{index}] must be an object")
        _strict_fields(value, _COMPONENT_FIELDS, f"components[{index}]")
        components.append(
            FallbackComponent(
                role=_required_string(value["role"], f"components[{index}].role"),
                data_semantics=_required_string(
                    value["data_semantics"], f"components[{index}].data_semantics"
                ),
                name=_required_string(value["name"], f"components[{index}].name"),
                status=ComponentStatus(
                    _required_string(value["status"], f"components[{index}].status")
                ),
                documentation_url=_required_string(
                    value["documentation_url"], f"components[{index}].documentation_url"
                ),
                terms_url=_required_string(
                    value["terms_url"], f"components[{index}].terms_url"
                ),
                rights_reference=_required_string(
                    value["rights_reference"], f"components[{index}].rights_reference"
                ),
            )
        )
    operations = record["current_allowed_operations"]
    if not isinstance(operations, list) or any(not isinstance(item, str) for item in operations):
        raise ValueError("current_allowed_operations must be an array of strings")
    return AffordablePilotSpec(
        pilot_id=_required_string(record["pilot_id"], "pilot_id"),
        components=tuple(components),
        current_allowed_operations=frozenset(operations),
        live_commercial_ingestion_allowed=_strict_bool(
            record["live_commercial_ingestion_allowed"],
            "live_commercial_ingestion_allowed",
        ),
        analyst_surprise_comparison_allowed=_strict_bool(
            record["analyst_surprise_comparison_allowed"],
            "analyst_surprise_comparison_allowed",
        ),
        modeling_allowed=_strict_bool(record["modeling_allowed"], "modeling_allowed"),
        predictive_performance_claims_allowed=_strict_bool(
            record["predictive_performance_claims_allowed"],
            "predictive_performance_claims_allowed",
        ),
        public_commercial_artifacts_allowed=_strict_bool(
            record["public_commercial_artifacts_allowed"],
            "public_commercial_artifacts_allowed",
        ),
        schema_version=_required_string(record["schema_version"], "schema_version"),
    )


def load_affordable_pilot_spec(path: Path) -> AffordablePilotSpec:
    with path.open("r", encoding="utf-8") as source:
        record = json.load(source)
    if not isinstance(record, Mapping):
        raise ValueError("affordable pilot spec must be a JSON object")
    return affordable_pilot_spec_from_dict(record)
