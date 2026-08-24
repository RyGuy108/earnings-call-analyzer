"""Gated proxy-cost simulation over frozen out-of-fold predictions."""

from __future__ import annotations

import heapq
import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from earnings_call_analyzer.dataset import ResearchExample
from earnings_call_analyzer.domain import format_timestamp


@dataclass(frozen=True, slots=True)
class SimulationConfig:
    initial_capital: float = 1_000_000.0
    position_fraction: float = 0.05
    maximum_concurrent_positions: int = 10
    minimum_confidence: float = 0.55
    round_trip_spread_bps: float = 8.0
    round_trip_slippage_bps: float = 4.0
    round_trip_fees_bps: float = 1.0
    latency_penalty_bps: float = 2.0
    proxy_execution_acknowledged: bool = False

    def __post_init__(self) -> None:
        if not np.isfinite(self.initial_capital) or self.initial_capital <= 0.0:
            raise ValueError("initial_capital must be finite and positive")
        if not 0.0 < self.position_fraction <= 1.0:
            raise ValueError("position_fraction must lie in (0, 1]")
        if self.maximum_concurrent_positions < 1:
            raise ValueError("maximum_concurrent_positions must be positive")
        if self.position_fraction * self.maximum_concurrent_positions > 1.0 + 1e-12:
            raise ValueError("position sizing and concurrency may not allocate more than capital")
        if not 0.5 < self.minimum_confidence <= 1.0:
            raise ValueError("minimum_confidence must lie in (0.5, 1]")
        costs = (
            self.round_trip_spread_bps,
            self.round_trip_slippage_bps,
            self.round_trip_fees_bps,
            self.latency_penalty_bps,
        )
        if any(not np.isfinite(cost) or cost < 0.0 for cost in costs):
            raise ValueError("all cost assumptions must be finite and non-negative")
        if not self.proxy_execution_acknowledged:
            raise ValueError(
                "proxy execution must be explicitly acknowledged; daily bars do not prove fills"
            )

    @property
    def total_cost_bps(self) -> float:
        return (
            self.round_trip_spread_bps
            + self.round_trip_slippage_bps
            + self.round_trip_fees_bps
            + self.latency_penalty_bps
        )


def load_prediction_records(
    path: Path, *, feature_view: str | None = None
) -> tuple[dict[str, Any], ...]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid prediction JSON") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: prediction must be a JSON object")
            if feature_view is None or record.get("feature_view") == feature_view:
                records.append(record)
    if not records:
        raise ValueError("no prediction records matched the requested feature view")
    return tuple(records)


def _maximum_drawdown(equity_values: list[float]) -> float:
    peak = equity_values[0]
    maximum = 0.0
    for equity in equity_values:
        peak = max(peak, equity)
        maximum = max(maximum, (peak - equity) / peak)
    return maximum


def simulate_predictions(
    examples: Iterable[ResearchExample],
    predictions: Iterable[Mapping[str, Any]],
    *,
    config: SimulationConfig,
) -> tuple[dict[str, Any], tuple[dict[str, Any], ...]]:
    """Apply fixed proxy costs without importing feature extraction or training code."""

    examples = tuple(examples)
    example_by_id = {item.event_id: item for item in examples}
    if len(example_by_id) != len(examples):
        raise ValueError("simulation examples contain duplicate event_id values")

    prepared: list[tuple[ResearchExample, dict[str, Any]]] = []
    seen: set[str] = set()
    model_names: set[str] = set()
    feature_views: set[str] = set()
    for raw in predictions:
        try:
            event_id = str(raw["event_id"])
            probability = float(raw["probability_up"])
            actual = int(raw["actual_direction"])
            split = str(raw["split"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid simulation prediction: {exc}") from exc
        if event_id in seen:
            raise ValueError(f"duplicate simulation prediction for event_id {event_id!r}")
        seen.add(event_id)
        if event_id not in example_by_id:
            raise ValueError(f"prediction references unknown event_id {event_id!r}")
        example = example_by_id[event_id]
        if actual != example.direction:
            raise ValueError(f"prediction label mismatch for event_id {event_id!r}")
        if split != "test":
            raise ValueError("simulation accepts out-of-fold test predictions only")
        if not 0.0 <= probability <= 1.0:
            raise ValueError(f"probability must lie in [0, 1] for event_id {event_id!r}")
        model_names.add(str(raw.get("model", "unknown")))
        feature_views.add(str(raw.get("feature_view", "unknown")))
        prepared.append((example, {**raw, "probability_up": probability}))
    if not prepared:
        raise ValueError("simulation requires predictions")
    if len(model_names) != 1 or len(feature_views) != 1:
        raise ValueError("simulation predictions must use exactly one model and feature view")
    prepared.sort(key=lambda item: (item[0].label_started_at, item[0].event_id))

    equity = config.initial_capital
    equity_curve = [equity]
    active: list[tuple[datetime, int, dict[str, Any]]] = []
    trades: list[dict[str, Any]] = []
    skipped_low_confidence = 0
    skipped_risk_limit = 0
    maximum_concurrent = 0
    sequence = 0

    def close_through(timestamp: datetime | None) -> None:
        nonlocal equity
        while active and (timestamp is None or active[0][0] <= timestamp):
            _, _, trade = heapq.heappop(active)
            equity += trade["net_pnl"]
            trade["equity_after_exit"] = equity
            equity_curve.append(equity)

    total_cost_return = config.total_cost_bps / 10_000.0
    for example, prediction in prepared:
        close_through(example.label_started_at)
        probability = prediction["probability_up"]
        confidence = max(probability, 1.0 - probability)
        if confidence < config.minimum_confidence:
            skipped_low_confidence += 1
            continue
        if equity <= 0.0 or len(active) >= config.maximum_concurrent_positions:
            skipped_risk_limit += 1
            continue
        side = 1 if probability >= 0.5 else -1
        notional = equity * config.position_fraction
        gross_return = side * example.abnormal_return
        gross_pnl = notional * gross_return
        cost = notional * total_cost_return
        trade = {
            "confidence": confidence,
            "cost": cost,
            "entry_at": format_timestamp(example.label_started_at),
            "event_id": example.event_id,
            "exit_at": format_timestamp(example.label_ended_at),
            "feature_view": next(iter(feature_views)),
            "gross_pnl": gross_pnl,
            "gross_return": gross_return,
            "model": next(iter(model_names)),
            "net_pnl": gross_pnl - cost,
            "net_return": gross_return - total_cost_return,
            "notional": notional,
            "probability_up": probability,
            "side": "long_stock_short_benchmark" if side == 1 else "short_stock_long_benchmark",
        }
        trades.append(trade)
        heapq.heappush(active, (example.label_ended_at, sequence, trade))
        sequence += 1
        maximum_concurrent = max(maximum_concurrent, len(active))
    close_through(None)

    gross_pnl = float(sum(trade["gross_pnl"] for trade in trades))
    total_cost = float(sum(trade["cost"] for trade in trades))
    net_pnl = float(sum(trade["net_pnl"] for trade in trades))
    report = {
        "configuration": asdict(config),
        "cost_assumptions": {
            "latency_penalty_bps": config.latency_penalty_bps,
            "round_trip_fees_bps": config.round_trip_fees_bps,
            "round_trip_slippage_bps": config.round_trip_slippage_bps,
            "round_trip_spread_bps": config.round_trip_spread_bps,
            "total_cost_bps_per_traded_event": config.total_cost_bps,
        },
        "drawdown_basis": "realized_exit_equity_only",
        "economic_claim_allowed": False,
        "ending_capital": equity,
        "execution_evidence": "explicit_bps_proxies_without_quote_or_fill_data",
        "feature_view": next(iter(feature_views)),
        "gross_pnl": gross_pnl,
        "maximum_concurrent_positions_observed": maximum_concurrent,
        "maximum_drawdown": _maximum_drawdown(equity_curve),
        "model": next(iter(model_names)),
        "net_pnl": net_pnl,
        "net_return_on_initial_capital": net_pnl / config.initial_capital,
        "prediction_count": len(prepared),
        "risk_limit": "fixed_fraction_with_concurrent_position_cap",
        "skipped_low_confidence": skipped_low_confidence,
        "skipped_risk_limit": skipped_risk_limit,
        "total_cost": total_cost,
        "trade_count": len(trades),
        "win_rate_after_costs": (
            float(np.mean([trade["net_pnl"] > 0.0 for trade in trades])) if trades else None
        ),
    }
    trades.sort(key=lambda item: (item["entry_at"], item["event_id"]))
    return report, tuple(trades)
