"""Deterministic, text-free diagnostics for frozen out-of-fold predictions."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from earnings_call_analyzer.dataset import ResearchExample
from earnings_call_analyzer.ml.feature_store import FrozenFeatureSet


@dataclass(frozen=True, slots=True)
class ErrorAnalysisConfig:
    minimum_slice_size: int = 5
    high_confidence_threshold: float = 0.8
    maximum_error_records: int = 25

    def __post_init__(self) -> None:
        if self.minimum_slice_size < 1 or self.maximum_error_records < 1:
            raise ValueError("slice size and maximum error records must be positive")
        if not 0.5 < self.high_confidence_threshold <= 1.0:
            raise ValueError("high_confidence_threshold must lie in (0.5, 1]")


def _summary(records: Sequence[Mapping[str, Any]]) -> dict[str, float | int]:
    if not records:
        raise ValueError("error-analysis summaries require at least one record")
    labels = np.asarray([item["actual_direction"] for item in records], dtype=np.float64)
    probabilities = np.asarray([item["probability_up"] for item in records], dtype=np.float64)
    predictions = probabilities >= 0.5
    return {
        "brier_score": float(np.mean((labels - probabilities) ** 2)),
        "error_count": int(np.sum(predictions != labels)),
        "error_rate": float(np.mean(predictions != labels)),
        "event_count": len(records),
        "mean_absolute_probability_error": float(np.mean(np.abs(labels - probabilities))),
        "mean_confidence": float(np.mean(np.maximum(probabilities, 1.0 - probabilities))),
        "mean_probability_up": float(np.mean(probabilities)),
        "observed_positive_rate": float(np.mean(labels)),
    }


def _quantile_buckets(values: Mapping[str, float]) -> tuple[dict[str, str], list[float]]:
    ordered_values = np.asarray([values[event_id] for event_id in sorted(values)], dtype=np.float64)
    thresholds = [float(value) for value in np.quantile(ordered_values, [0.25, 0.5, 0.75])]
    buckets: dict[str, str] = {}
    for event_id, value in values.items():
        if value <= thresholds[0]:
            bucket = "q1"
        elif value <= thresholds[1]:
            bucket = "q2"
        elif value <= thresholds[2]:
            bucket = "q3"
        else:
            bucket = "q4"
        buckets[event_id] = bucket
    return buckets, thresholds


def _slice_report(
    records: Sequence[Mapping[str, Any]],
    assignments: Mapping[str, str],
    minimum_size: int,
) -> dict[str, dict[str, float | int]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[assignments[str(record["event_id"])]].append(record)
    return {
        name: _summary(items)
        for name, items in sorted(grouped.items())
        if len(items) >= minimum_size
    }


def build_error_analysis(
    examples: Iterable[ResearchExample],
    features: FrozenFeatureSet,
    predictions: Iterable[Mapping[str, Any]],
    *,
    config: ErrorAnalysisConfig | None = None,
) -> dict[str, Any]:
    config = config or ErrorAnalysisConfig()
    examples = tuple(examples)
    example_by_id = {item.event_id: item for item in examples}
    if len(example_by_id) != len(examples) or set(example_by_id) != set(features.event_ids):
        raise ValueError("error analysis requires aligned unique examples and features")
    feature_row = {event_id: index for index, event_id in enumerate(features.event_ids)}

    records_by_view: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen: set[tuple[str, str]] = set()
    for raw_record in predictions:
        try:
            event_id = str(raw_record["event_id"])
            view = str(raw_record["feature_view"])
            actual = int(raw_record["actual_direction"])
            probability = float(raw_record["probability_up"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid prediction record: {exc}") from exc
        if event_id not in example_by_id or actual != example_by_id[event_id].direction:
            raise ValueError(f"prediction label mismatch for event_id {event_id!r}")
        if not 0.0 <= probability <= 1.0:
            raise ValueError(f"invalid probability for event_id {event_id!r}")
        key = (view, event_id)
        if key in seen:
            raise ValueError(f"duplicate out-of-fold prediction for {view!r}, {event_id!r}")
        seen.add(key)
        records_by_view[view].append(
            {
                **raw_record,
                "actual_direction": actual,
                "event_id": event_id,
                "probability_up": probability,
            }
        )
    if not records_by_view:
        raise ValueError("error analysis requires predictions")

    predicted_event_ids = sorted(
        {record["event_id"] for records in records_by_view.values() for record in records}
    )
    lag_values = {
        event_id: example_by_id[event_id].availability_lag_seconds
        for event_id in predicted_event_ids
    }
    token_values = {
        event_id: float(features.token_counts[feature_row[event_id]])
        for event_id in predicted_event_ids
    }
    lag_buckets, lag_thresholds = _quantile_buckets(lag_values)
    token_buckets, token_thresholds = _quantile_buckets(token_values)
    fiscal_quarters = {
        event_id: f"Q{example_by_id[event_id].fiscal_quarter}"
        for event_id in predicted_event_ids
    }
    years = {
        event_id: str(example_by_id[event_id].feature_available_at.year)
        for event_id in predicted_event_ids
    }
    chunk_counts = {
        event_id: str(int(features.chunk_counts[feature_row[event_id]]))
        for event_id in predicted_event_ids
    }

    view_reports: dict[str, Any] = {}
    for view, records in sorted(records_by_view.items()):
        records.sort(key=lambda item: (str(item.get("fold_id", "")), item["event_id"]))
        errors = [
            record
            for record in records
            if int(record["probability_up"] >= 0.5) != record["actual_direction"]
        ]
        errors.sort(
            key=lambda item: (
                -max(item["probability_up"], 1.0 - item["probability_up"]),
                item["event_id"],
            )
        )
        top_errors = []
        for record in errors[: config.maximum_error_records]:
            example = example_by_id[record["event_id"]]
            confidence = max(record["probability_up"], 1.0 - record["probability_up"])
            top_errors.append(
                {
                    "abnormal_return": example.abnormal_return,
                    "actual_direction": record["actual_direction"],
                    "confidence": confidence,
                    "event_id": record["event_id"],
                    "fiscal_quarter": example.fiscal_quarter,
                    "fiscal_year": example.fiscal_year,
                    "fold_id": record.get("fold_id"),
                    "predicted_direction": int(record["probability_up"] >= 0.5),
                    "probability_up": record["probability_up"],
                    "token_count": int(features.token_counts[feature_row[record["event_id"]]]),
                }
            )
        high_confidence_errors = sum(
            max(item["probability_up"], 1.0 - item["probability_up"])
            >= config.high_confidence_threshold
            for item in errors
        )
        view_reports[view] = {
            "high_confidence_error_count": high_confidence_errors,
            "overall": _summary(records),
            "slices": {
                "availability_lag_quartile": _slice_report(
                    records, lag_buckets, config.minimum_slice_size
                ),
                "available_year": _slice_report(records, years, config.minimum_slice_size),
                "chunk_count": _slice_report(records, chunk_counts, config.minimum_slice_size),
                "fiscal_quarter": _slice_report(
                    records, fiscal_quarters, config.minimum_slice_size
                ),
                "token_count_quartile": _slice_report(
                    records, token_buckets, config.minimum_slice_size
                ),
            },
            "top_confident_errors": top_errors,
        }
    return {
        "configuration": {
            "high_confidence_threshold": config.high_confidence_threshold,
            "maximum_error_records": config.maximum_error_records,
            "minimum_slice_size": config.minimum_slice_size,
        },
        "feature_cache_key": features.cache_key,
        "quantile_thresholds": {
            "availability_lag_seconds": lag_thresholds,
            "token_count": token_thresholds,
        },
        "transcript_text_included": False,
        "views": view_reports,
    }
