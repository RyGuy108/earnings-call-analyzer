from __future__ import annotations

import pytest

from earnings_call_analyzer.evaluation import (
    classification_metrics,
    cluster_bootstrap_interval,
)


def test_classification_metrics_reward_correct_probabilities() -> None:
    metrics = classification_metrics([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8])

    assert metrics["balanced_accuracy"] == 1.0
    assert metrics["matthews_correlation"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["brier_score"] == pytest.approx(0.025)


def test_cluster_bootstrap_is_seeded_and_group_aware() -> None:
    arguments = {
        "y_true": [0, 1, 0, 1, 0, 1],
        "probabilities": [0.2, 0.8, 0.3, 0.7, 0.4, 0.6],
        "groups": ["A", "A", "B", "B", "C", "C"],
        "metric": lambda y, probability: float(((y - probability) ** 2).mean()),
        "resamples": 30,
        "seed": 7,
    }

    first = cluster_bootstrap_interval(**arguments)
    second = cluster_bootstrap_interval(**arguments)

    assert first == second
    assert first["cluster_count"] == 3
    assert first["valid_resamples"] == 30
