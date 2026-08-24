"""Explicit expanding-window evaluation and feature ablations."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from earnings_call_analyzer.dataset import ResearchExample
from earnings_call_analyzer.domain import format_timestamp, parse_timestamp
from earnings_call_analyzer.evaluation import metrics_with_uncertainty
from earnings_call_analyzer.ml.experiment import (
    EventModelExperimentConfig,
    run_event_model_experiment,
)
from earnings_call_analyzer.ml.feature_store import FeatureView, FrozenFeatureSet
from earnings_call_analyzer.splits import SplitAssignment, TemporalSplitPolicy

WALK_FORWARD_SCHEMA_VERSION = "1"


def _as_utc(value: datetime, field: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")
    return value.astimezone(UTC)


@dataclass(frozen=True, slots=True)
class WalkForwardFold:
    fold_id: str
    validation_start: datetime
    test_start: datetime
    test_end: datetime

    def __post_init__(self) -> None:
        if not isinstance(self.fold_id, str) or not self.fold_id.strip():
            raise ValueError("fold_id must be a non-empty string")
        validation_start = _as_utc(self.validation_start, "validation_start")
        test_start = _as_utc(self.test_start, "test_start")
        test_end = _as_utc(self.test_end, "test_end")
        if not validation_start < test_start < test_end:
            raise ValueError(
                "fold boundaries must satisfy validation_start < test_start < test_end"
            )
        object.__setattr__(self, "validation_start", validation_start)
        object.__setattr__(self, "test_start", test_start)
        object.__setattr__(self, "test_end", test_end)

    def to_dict(self) -> dict[str, str]:
        return {
            "fold_id": self.fold_id,
            "test_end": format_timestamp(self.test_end),
            "test_start": format_timestamp(self.test_start),
            "validation_start": format_timestamp(self.validation_start),
        }


@dataclass(frozen=True, slots=True)
class WalkForwardPlan:
    folds: tuple[WalkForwardFold, ...]
    embargo: timedelta = timedelta(0)

    def __post_init__(self) -> None:
        if len(self.folds) < 2:
            raise ValueError("walk-forward evaluation requires at least two folds")
        if self.embargo < timedelta(0):
            raise ValueError("embargo must be non-negative")
        if len({fold.fold_id for fold in self.folds}) != len(self.folds):
            raise ValueError("walk-forward fold_id values must be unique")
        for previous, current in zip(self.folds, self.folds[1:], strict=False):
            if previous.validation_start >= current.validation_start:
                raise ValueError("walk-forward validation boundaries must increase")
            if previous.test_start >= current.test_start:
                raise ValueError("walk-forward test boundaries must increase")
            if previous.test_end > current.test_start:
                raise ValueError("walk-forward test intervals must not overlap")

    def assignments(
        self, fold: WalkForwardFold, examples: Iterable[ResearchExample]
    ) -> tuple[SplitAssignment, ...]:
        if fold not in self.folds:
            raise ValueError(f"fold {fold.fold_id!r} does not belong to this plan")
        return TemporalSplitPolicy(
            validation_start=fold.validation_start,
            test_start=fold.test_start,
            test_end=fold.test_end,
            embargo=self.embargo,
        ).assign(examples)

    def to_dict(self) -> dict[str, Any]:
        return {
            "embargo_seconds": self.embargo.total_seconds(),
            "folds": [fold.to_dict() for fold in self.folds],
            "policy": "expanding_window_explicit_purged",
            "schema_version": WALK_FORWARD_SCHEMA_VERSION,
        }


def load_walk_forward_plan(path: Path) -> WalkForwardPlan:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"unable to read walk-forward plan at {path}: {exc}") from exc
    if not isinstance(record, dict) or record.get("schema_version") != WALK_FORWARD_SCHEMA_VERSION:
        raise ValueError("walk-forward plan must be a supported JSON object")
    raw_folds = record.get("folds")
    if not isinstance(raw_folds, list):
        raise ValueError("walk-forward plan folds must be a list")
    try:
        folds = tuple(
            WalkForwardFold(
                fold_id=item["fold_id"],
                validation_start=parse_timestamp(
                    item["validation_start"], field="validation_start"
                ),
                test_start=parse_timestamp(item["test_start"], field="test_start"),
                test_end=parse_timestamp(item["test_end"], field="test_end"),
            )
            for item in raw_folds
        )
        embargo_seconds = float(record.get("embargo_seconds", 0.0))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid walk-forward plan: {exc}") from exc
    return WalkForwardPlan(folds=folds, embargo=timedelta(seconds=embargo_seconds))


@dataclass(frozen=True, slots=True)
class WalkForwardExperimentConfig:
    event_model: EventModelExperimentConfig = EventModelExperimentConfig()
    feature_views: tuple[FeatureView, ...] = (
        FeatureView.FULL,
        FeatureView.EMBEDDING_ONLY,
        FeatureView.SENTIMENT_ONLY,
        FeatureView.EMBEDDING_SENTIMENT,
        FeatureView.LENGTH_ONLY,
    )

    def __post_init__(self) -> None:
        views = tuple(FeatureView(view) for view in self.feature_views)
        if len(views) < 2 or FeatureView.FULL not in views:
            raise ValueError("ablations require full plus at least one reduced feature view")
        if len(set(views)) != len(views):
            raise ValueError("feature_views must be unique")
        object.__setattr__(self, "feature_views", views)


@dataclass(frozen=True, slots=True)
class WalkForwardExperimentResult:
    report: dict[str, Any]
    predictions: tuple[dict[str, Any], ...]


def run_walk_forward_experiment(
    examples: Iterable[ResearchExample],
    features: FrozenFeatureSet,
    plan: WalkForwardPlan,
    *,
    config: WalkForwardExperimentConfig | None = None,
) -> WalkForwardExperimentResult:
    config = config or WalkForwardExperimentConfig()
    examples = tuple(examples)
    example_by_id = {item.event_id: item for item in examples}
    if len(example_by_id) != len(examples) or set(example_by_id) != set(features.event_ids):
        raise ValueError("walk-forward examples and features must cover identical unique events")

    fold_reports: dict[str, Any] = {}
    predictions: list[dict[str, Any]] = []
    for fold_offset, fold in enumerate(plan.folds):
        assignments = plan.assignments(fold, examples)
        view_reports: dict[str, Any] = {}
        for view in config.feature_views:
            training = replace(
                config.event_model.training,
                random_seed=config.event_model.training.random_seed + fold_offset,
            )
            event_config = replace(
                config.event_model,
                training=training,
                feature_view=view,
            )
            result = run_event_model_experiment(
                examples,
                assignments,
                features,
                config=event_config,
            )
            view_reports[view.value] = result.report
            for prediction in result.predictions:
                predictions.append({**prediction, "fold_id": fold.fold_id})
        fold_reports[fold.fold_id] = {
            "boundaries": fold.to_dict(),
            "views": view_reports,
        }

    aggregate: dict[str, Any] = {}
    for view_offset, view in enumerate(config.feature_views):
        selected = [item for item in predictions if item["feature_view"] == view.value]
        event_ids = [item["event_id"] for item in selected]
        if len(set(event_ids)) != len(event_ids):
            raise ValueError(f"walk-forward test events overlap for feature view {view.value!r}")
        aggregate[view.value] = metrics_with_uncertainty(
            [item["actual_direction"] for item in selected],
            [item["probability_up"] for item in selected],
            [example_by_id[event_id].company_id for event_id in event_ids],
            bootstrap_resamples=config.event_model.bootstrap_resamples,
            seed=config.event_model.training.random_seed + view_offset * 100,
        )

    full_metrics = aggregate[FeatureView.FULL.value]["metrics"]
    deltas = {
        view.value: {
            "brier_score_minus_full": (
                aggregate[view.value]["metrics"]["brier_score"] - full_metrics["brier_score"]
            ),
            "log_loss_minus_full": (
                aggregate[view.value]["metrics"]["log_loss"] - full_metrics["log_loss"]
            ),
        }
        for view in config.feature_views
        if view != FeatureView.FULL
    }
    predictions.sort(key=lambda item: (item["feature_view"], item["fold_id"], item["event_id"]))
    report = {
        "ablation_deltas": deltas,
        "aggregate_out_of_fold": aggregate,
        "feature_cache_key": features.cache_key,
        "feature_views": [view.value for view in config.feature_views],
        "folds": fold_reports,
        "plan": plan.to_dict(),
        "test_intervals_overlap": False,
        "test_set_used_for_fitting": False,
    }
    return WalkForwardExperimentResult(report=report, predictions=tuple(predictions))
