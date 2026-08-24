from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from earnings_call_analyzer.dataset import ResearchExample
from earnings_call_analyzer.simulation import SimulationConfig, simulate_predictions


def _example(event_id: str, offset: int, abnormal_return: float) -> ResearchExample:
    available = datetime(2025, 1, 1, tzinfo=UTC) + timedelta(minutes=offset)
    return ResearchExample(
        event_id=event_id,
        company_id=f"company-{event_id}",
        ticker="TEST",
        fiscal_year=2025,
        fiscal_quarter=1,
        feature_available_at=available,
        label_started_at=datetime(2025, 1, 2, 14, 30, tzinfo=UTC),
        label_ended_at=datetime(2025, 1, 2, 21, 0, tzinfo=UTC),
        text="synthetic transcript",
        direction=int(abnormal_return > 0.0),
        abnormal_return=abnormal_return,
        availability_lag_seconds=60.0,
    )


def _prediction(example: ResearchExample, probability: float) -> dict[str, object]:
    return {
        "actual_direction": example.direction,
        "event_id": example.event_id,
        "feature_view": "full",
        "model": "test-model",
        "probability_up": probability,
        "split": "test",
    }


def test_proxy_simulation_models_costs_overlap_and_risk_limits() -> None:
    examples = (
        _example("event-a", 0, 0.02),
        _example("event-b", 1, -0.02),
        _example("event-c", 2, 0.03),
        _example("event-d", 3, 0.01),
    )
    predictions = (
        _prediction(examples[0], 0.9),
        _prediction(examples[1], 0.1),
        _prediction(examples[2], 0.9),
        _prediction(examples[3], 0.51),
    )
    config = SimulationConfig(
        initial_capital=100_000.0,
        position_fraction=0.25,
        maximum_concurrent_positions=2,
        minimum_confidence=0.6,
        round_trip_spread_bps=40.0,
        round_trip_slippage_bps=30.0,
        round_trip_fees_bps=10.0,
        latency_penalty_bps=20.0,
        proxy_execution_acknowledged=True,
    )

    report, trades = simulate_predictions(examples, predictions, config=config)

    assert report["trade_count"] == 2
    assert report["skipped_risk_limit"] == 1
    assert report["skipped_low_confidence"] == 1
    assert report["maximum_concurrent_positions_observed"] == 2
    assert report["gross_pnl"] == pytest.approx(1_000.0)
    assert report["total_cost"] == pytest.approx(500.0)
    assert report["ending_capital"] == pytest.approx(100_500.0)
    assert report["economic_claim_allowed"] is False
    assert len(trades) == 2


def test_proxy_simulation_requires_explicit_acknowledgement() -> None:
    with pytest.raises(ValueError, match="explicitly acknowledged"):
        SimulationConfig()
