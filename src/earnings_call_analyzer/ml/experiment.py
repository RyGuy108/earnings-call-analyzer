"""Leakage-aware experiment orchestration for the frozen-feature event model."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from earnings_call_analyzer.baselines import TemporalSigmoidCalibrator
from earnings_call_analyzer.dataset import ResearchExample
from earnings_call_analyzer.evaluation import metrics_with_uncertainty
from earnings_call_analyzer.ml.feature_store import FeatureView, FrozenFeatureSet
from earnings_call_analyzer.ml.model import (
    FitResult,
    TrainingConfig,
    fit_event_classifier,
    predict_probabilities,
)
from earnings_call_analyzer.splits import SplitAssignment, SplitName


@dataclass(frozen=True, slots=True)
class EventModelExperimentConfig:
    training: TrainingConfig = TrainingConfig()
    bootstrap_resamples: int = 500
    feature_view: FeatureView = FeatureView.FULL

    def __post_init__(self) -> None:
        if self.bootstrap_resamples < 1:
            raise ValueError("bootstrap_resamples must be positive")
        object.__setattr__(self, "feature_view", FeatureView(self.feature_view))


@dataclass(frozen=True, slots=True)
class EventModelExperimentResult:
    fit: FitResult
    calibration_parameters: dict[str, float]
    report: dict[str, Any]
    predictions: tuple[dict[str, Any], ...]


def _checked_inputs(
    examples: Iterable[ResearchExample],
    assignments: Iterable[SplitAssignment],
    features: FrozenFeatureSet,
) -> tuple[dict[str, ResearchExample], dict[str, SplitAssignment]]:
    example_items = tuple(examples)
    assignment_items = tuple(assignments)
    example_by_id = {item.event_id: item for item in example_items}
    assignment_by_id = {item.event_id: item for item in assignment_items}
    if len(example_by_id) != len(example_items):
        raise ValueError("research examples contain duplicate event_id values")
    if len(assignment_by_id) != len(assignment_items):
        raise ValueError("split assignments contain duplicate event_id values")
    expected_ids = set(features.event_ids)
    if set(example_by_id) != expected_ids or set(assignment_by_id) != expected_ids:
        raise ValueError("features, examples, and split assignments must cover identical events")
    for event_id, example in example_by_id.items():
        assignment = assignment_by_id[event_id]
        if assignment.group_id != event_id:
            raise ValueError(f"split group mismatch for event_id {event_id!r}")
        if (
            assignment.feature_available_at != example.feature_available_at
            or assignment.label_ended_at != example.label_ended_at
        ):
            raise ValueError(f"stale split timestamps for event_id {event_id!r}")
    return example_by_id, assignment_by_id


def run_event_model_experiment(
    examples: Iterable[ResearchExample],
    assignments: Iterable[SplitAssignment],
    features: FrozenFeatureSet,
    *,
    config: EventModelExperimentConfig | None = None,
) -> EventModelExperimentResult:
    config = config or EventModelExperimentConfig()
    example_by_id, assignment_by_id = _checked_inputs(examples, assignments, features)
    indices: dict[SplitName, list[int]] = {
        SplitName.TRAIN: [],
        SplitName.VALIDATION: [],
        SplitName.TEST: [],
    }
    for index, event_id in enumerate(features.event_ids):
        split = assignment_by_id[event_id].split
        if split in indices:
            indices[split].append(index)
    if any(not indices[split] for split in indices):
        raise ValueError("train, validation, and test splits must all be non-empty")

    matrix = features.matrix(config.feature_view)
    labels = np.asarray([example_by_id[event_id].direction for event_id in features.event_ids])
    train_indices = np.asarray(indices[SplitName.TRAIN], dtype=np.int64)
    validation_indices = np.asarray(indices[SplitName.VALIDATION], dtype=np.int64)
    test_indices = np.asarray(indices[SplitName.TEST], dtype=np.int64)
    for name, selected in (("training", train_indices), ("validation", validation_indices)):
        if len(np.unique(labels[selected])) != 2:
            raise ValueError(f"{name} labels must contain both classes")

    fit = fit_event_classifier(
        matrix[train_indices],
        labels[train_indices],
        matrix[validation_indices],
        labels[validation_indices],
        config=config.training,
    )
    validation_probability = predict_probabilities(fit, matrix[validation_indices])
    raw_test_probability = predict_probabilities(fit, matrix[test_indices])
    calibrator = TemporalSigmoidCalibrator(random_seed=config.training.random_seed).fit(
        validation_probability, labels[validation_indices]
    )
    test_probability = calibrator.predict(raw_test_probability)
    test_event_ids = [features.event_ids[index] for index in test_indices]
    test_labels = labels[test_indices]
    groups = [example_by_id[event_id].company_id for event_id in test_event_ids]
    metrics = metrics_with_uncertainty(
        test_labels,
        test_probability,
        groups,
        bootstrap_resamples=config.bootstrap_resamples,
        seed=config.training.random_seed,
    )
    predictions = tuple(
        {
            "actual_direction": int(label),
            "event_id": event_id,
            "feature_view": config.feature_view.value,
            "model": "frozen_finbert_event_mlp",
            "predicted_direction": int(probability >= 0.5),
            "probability_up": float(probability),
            "split": "test",
        }
        for event_id, label, probability in zip(
            test_event_ids, test_labels, test_probability, strict=True
        )
    )
    report = {
        "calibration_parameters": calibrator.parameters(),
        "calibration_policy": "sigmoid_fit_on_validation_only",
        "feature_cache_key": features.cache_key,
        "feature_view": config.feature_view.value,
        "model": "frozen_finbert_event_mlp",
        "model_selection": "minimum_validation_bce_with_early_stopping",
        "preprocessing_fit": "training_split_only",
        "split_counts": {name.value: len(indices[name]) for name in indices},
        "test": metrics,
        "test_set_used_for_fitting": False,
        "training": {
            "best_epoch": fit.best_epoch,
            "best_validation_loss": fit.best_validation_loss,
            "configuration": asdict(config.training),
            "epochs_completed": len(fit.history),
            "history": list(fit.history),
        },
    }
    return EventModelExperimentResult(
        fit=fit,
        calibration_parameters=calibrator.parameters(),
        report=report,
        predictions=predictions,
    )
