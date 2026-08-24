from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("safetensors")

from earnings_call_analyzer.dataset import ResearchExample
from earnings_call_analyzer.ml.experiment import (
    EventModelExperimentConfig,
    run_event_model_experiment,
)
from earnings_call_analyzer.ml.feature_store import FrozenFeatureSet
from earnings_call_analyzer.ml.model import (
    TrainingConfig,
    load_event_model,
    predict_probabilities,
    save_event_model,
)
from earnings_call_analyzer.splits import TemporalSplitPolicy


def _experiment_inputs(tmp_path: Path) -> tuple[
    tuple[ResearchExample, ...], object, FrozenFeatureSet
]:
    examples: list[ResearchExample] = []
    event_ids: list[str] = []
    embeddings: list[list[float]] = []
    sentiments: list[list[float]] = []
    periods = (
        (datetime(2025, 1, 1, tzinfo=UTC), 12),
        (datetime(2025, 2, 1, tzinfo=UTC), 6),
        (datetime(2025, 3, 1, tzinfo=UTC), 6),
    )
    index = 0
    for start, count in periods:
        for offset in range(count):
            direction = offset % 2
            event_id = f"event-{index:02d}"
            available = start + timedelta(days=offset)
            examples.append(
                ResearchExample(
                    event_id=event_id,
                    company_id=f"company-{offset % 3}",
                    ticker="TEST",
                    fiscal_year=2025,
                    fiscal_quarter=1,
                    feature_available_at=available,
                    label_started_at=available + timedelta(hours=1),
                    label_ended_at=available + timedelta(hours=6),
                    text="positive language" if direction else "negative language",
                    direction=direction,
                    abnormal_return=0.01 if direction else -0.01,
                    availability_lag_seconds=60.0,
                )
            )
            event_ids.append(event_id)
            sign = 1.0 if direction else -1.0
            embeddings.append([3.0 * sign, 2.0 * sign, float(offset % 3), 0.25])
            sentiments.append([0.8, 0.1, 0.1] if not direction else [0.1, 0.1, 0.8])
            index += 1
    assignments = TemporalSplitPolicy(
        validation_start=datetime(2025, 2, 1, tzinfo=UTC),
        test_start=datetime(2025, 3, 1, tzinfo=UTC),
    ).assign(examples)
    features = FrozenFeatureSet(
        directory=tmp_path,
        event_ids=tuple(event_ids),
        embeddings=np.asarray(embeddings, dtype=np.float32),
        sentiment_probabilities=np.asarray(sentiments, dtype=np.float32),
        token_counts=np.full(len(event_ids), 100, dtype=np.int64),
        chunk_counts=np.ones(len(event_ids), dtype=np.int64),
        manifest={"cache_key": "test-cache-key"},
    )
    return tuple(examples), assignments, features


def test_event_model_uses_train_only_preprocessing_and_validation_selection(
    tmp_path: Path,
) -> None:
    examples, assignments, features = _experiment_inputs(tmp_path)
    config = EventModelExperimentConfig(
        training=TrainingConfig(
            hidden_dimension=8,
            dropout=0.0,
            learning_rate=0.02,
            batch_size=4,
            maximum_epochs=30,
            patience=5,
            random_seed=7,
        ),
        bootstrap_resamples=5,
    )

    result = run_event_model_experiment(examples, assignments, features, config=config)

    training_matrix = features.model_matrix[:12]
    assert np.allclose(result.fit.standardizer.mean, training_matrix.mean(axis=0))
    assert result.report["preprocessing_fit"] == "training_split_only"
    assert result.report["test_set_used_for_fitting"] is False
    assert result.report["split_counts"] == {"train": 12, "validation": 6, "test": 6}
    assert len(result.predictions) == 6
    assert 1 <= result.fit.best_epoch <= len(result.fit.history)


def test_safe_checkpoint_round_trip_preserves_raw_probabilities(tmp_path: Path) -> None:
    examples, assignments, features = _experiment_inputs(tmp_path)
    training = TrainingConfig(
        hidden_dimension=6,
        dropout=0.0,
        learning_rate=0.02,
        batch_size=6,
        maximum_epochs=10,
        patience=3,
        random_seed=3,
    )
    result = run_event_model_experiment(
        examples,
        assignments,
        features,
        config=EventModelExperimentConfig(training=training, bootstrap_resamples=2),
    )
    output_dir = tmp_path / "model"

    manifest = save_event_model(
        result.fit,
        output_dir=output_dir,
        training_config=training,
        calibration_parameters=result.calibration_parameters,
        provenance={"feature_cache_key": features.cache_key},
    )
    loaded = load_event_model(output_dir)

    before = predict_probabilities(result.fit, features.model_matrix)
    after = predict_probabilities(loaded.fit, features.model_matrix)
    assert manifest == output_dir / "model_manifest.json"
    assert np.array_equal(before, after)
    assert loaded.predict_probabilities(features.model_matrix).shape == (24,)
    assert (output_dir / "event_model.safetensors").is_file()
