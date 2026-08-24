from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("safetensors")

from earnings_call_analyzer.dataset import ResearchExample
from earnings_call_analyzer.error_analysis import ErrorAnalysisConfig, build_error_analysis
from earnings_call_analyzer.ml.experiment import EventModelExperimentConfig
from earnings_call_analyzer.ml.feature_store import FeatureView, FrozenFeatureSet
from earnings_call_analyzer.ml.model import TrainingConfig
from earnings_call_analyzer.ml.walk_forward import (
    WalkForwardExperimentConfig,
    WalkForwardFold,
    WalkForwardPlan,
    load_walk_forward_plan,
    run_walk_forward_experiment,
)
from earnings_call_analyzer.storage import atomic_write_json


def _inputs(tmp_path: Path) -> tuple[tuple[ResearchExample, ...], FrozenFeatureSet]:
    examples: list[ResearchExample] = []
    event_ids: list[str] = []
    embeddings: list[list[float]] = []
    sentiments: list[list[float]] = []
    periods = (
        (datetime(2025, 1, 1, tzinfo=UTC), 12),
        (datetime(2025, 2, 1, tzinfo=UTC), 6),
        (datetime(2025, 3, 1, tzinfo=UTC), 6),
        (datetime(2025, 4, 1, tzinfo=UTC), 6),
    )
    index = 0
    for start, count in periods:
        for offset in range(count):
            direction = offset % 2
            available = start + timedelta(days=offset)
            event_id = f"event-{index:02d}"
            examples.append(
                ResearchExample(
                    event_id=event_id,
                    company_id=f"company-{offset % 3}",
                    ticker="TEST",
                    fiscal_year=2025,
                    fiscal_quarter=(index % 4) + 1,
                    feature_available_at=available,
                    label_started_at=available + timedelta(hours=1),
                    label_ended_at=available + timedelta(hours=6),
                    text="synthetic positive" if direction else "synthetic negative",
                    direction=direction,
                    abnormal_return=0.01 if direction else -0.01,
                    availability_lag_seconds=float(30 + index),
                )
            )
            event_ids.append(event_id)
            sign = 1.0 if direction else -1.0
            embeddings.append([2.0 * sign, sign, float(offset % 3)])
            sentiments.append([0.8, 0.1, 0.1] if not direction else [0.1, 0.1, 0.8])
            index += 1
    features = FrozenFeatureSet(
        directory=tmp_path,
        event_ids=tuple(event_ids),
        embeddings=np.asarray(embeddings, dtype=np.float32),
        sentiment_probabilities=np.asarray(sentiments, dtype=np.float32),
        token_counts=np.arange(100, 100 + len(event_ids), dtype=np.int64),
        chunk_counts=np.where(np.arange(len(event_ids)) % 2, 2, 1).astype(np.int64),
        manifest={"cache_key": "walk-forward-test-cache"},
    )
    return tuple(examples), features


def _plan() -> WalkForwardPlan:
    return WalkForwardPlan(
        folds=(
            WalkForwardFold(
                "fold-1",
                validation_start=datetime(2025, 2, 1, tzinfo=UTC),
                test_start=datetime(2025, 3, 1, tzinfo=UTC),
                test_end=datetime(2025, 4, 1, tzinfo=UTC),
            ),
            WalkForwardFold(
                "fold-2",
                validation_start=datetime(2025, 3, 1, tzinfo=UTC),
                test_start=datetime(2025, 4, 1, tzinfo=UTC),
                test_end=datetime(2025, 5, 1, tzinfo=UTC),
            ),
        )
    )


def test_walk_forward_ablations_produce_unique_out_of_fold_predictions(tmp_path: Path) -> None:
    examples, features = _inputs(tmp_path)
    config = WalkForwardExperimentConfig(
        event_model=EventModelExperimentConfig(
            training=TrainingConfig(
                hidden_dimension=6,
                dropout=0.0,
                learning_rate=0.02,
                batch_size=4,
                maximum_epochs=8,
                patience=3,
                random_seed=13,
            ),
            bootstrap_resamples=2,
        ),
        feature_views=(FeatureView.FULL, FeatureView.SENTIMENT_ONLY),
    )

    result = run_walk_forward_experiment(examples, features, _plan(), config=config)

    assert len(result.predictions) == 24
    assert result.report["test_intervals_overlap"] is False
    assert set(result.report["aggregate_out_of_fold"]) == {"full", "sentiment_only"}
    assert "sentiment_only" in result.report["ablation_deltas"]
    for view in ("full", "sentiment_only"):
        event_ids = [
            item["event_id"] for item in result.predictions if item["feature_view"] == view
        ]
        assert len(event_ids) == len(set(event_ids)) == 12

    analysis = build_error_analysis(
        examples,
        features,
        result.predictions,
        config=ErrorAnalysisConfig(minimum_slice_size=1, maximum_error_records=5),
    )
    assert analysis["transcript_text_included"] is False
    assert set(analysis["views"]) == {"full", "sentiment_only"}
    assert "token_count_quartile" in analysis["views"]["full"]["slices"]


def test_walk_forward_plan_rejects_overlapping_test_intervals() -> None:
    with pytest.raises(ValueError, match="must not overlap"):
        WalkForwardPlan(
            folds=(
                WalkForwardFold(
                    "one",
                    validation_start=datetime(2025, 1, 1, tzinfo=UTC),
                    test_start=datetime(2025, 2, 1, tzinfo=UTC),
                    test_end=datetime(2025, 4, 1, tzinfo=UTC),
                ),
                WalkForwardFold(
                    "two",
                    validation_start=datetime(2025, 2, 1, tzinfo=UTC),
                    test_start=datetime(2025, 3, 1, tzinfo=UTC),
                    test_end=datetime(2025, 5, 1, tzinfo=UTC),
                ),
            )
        )


def test_walk_forward_plan_round_trip_is_deterministic(tmp_path: Path) -> None:
    path = tmp_path / "plan.json"
    atomic_write_json(path, _plan().to_dict())

    loaded = load_walk_forward_plan(path)

    assert loaded == _plan()
