"""Classical, leakage-aware baseline experiment orchestration."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from earnings_call_analyzer.controls import EarningsSurprise, align_earnings_surprises
from earnings_call_analyzer.dataset import ResearchExample
from earnings_call_analyzer.evaluation import (
    calendar_cluster_uncertainty,
    company_generalization_report,
    metrics_with_uncertainty,
    paired_calendar_cluster_loss_comparison,
    paired_loss_comparison,
    utc_calendar_quarter,
)
from earnings_call_analyzer.features import FinancialLexiconTransformer
from earnings_call_analyzer.shift import temporal_shift_report
from earnings_call_analyzer.splits import SplitAssignment, SplitName


@dataclass(frozen=True, slots=True)
class BaselineConfig:
    min_document_frequency: int = 2
    maximum_tfidf_features: int = 20_000
    bootstrap_resamples: int = 500
    random_seed: int = 0

    def __post_init__(self) -> None:
        if self.min_document_frequency < 1:
            raise ValueError("min_document_frequency must be positive")
        if self.maximum_tfidf_features < 1:
            raise ValueError("maximum_tfidf_features must be positive")
        if self.bootstrap_resamples < 1:
            raise ValueError("bootstrap_resamples must be positive")


class HistoricalPrior:
    """Laplace-smoothed probability based only on training-set prevalence."""

    def __init__(self) -> None:
        self.probability_: float | None = None

    def fit(self, labels: Sequence[int]) -> HistoricalPrior:
        if not labels:
            raise ValueError("historical prior requires at least one training label")
        if any(label not in {0, 1} for label in labels):
            raise ValueError("historical prior labels must be binary")
        self.probability_ = (sum(labels) + 1.0) / (len(labels) + 2.0)
        return self

    def predict_proba(self, count: int) -> np.ndarray:
        if self.probability_ is None:
            raise ValueError("historical prior must be fit before prediction")
        if count < 0:
            raise ValueError("count must be non-negative")
        return np.full(count, self.probability_, dtype=np.float64)


class TemporalSigmoidCalibrator:
    """Fit a probability map on a later validation interval only."""

    def __init__(self, *, random_seed: int = 0) -> None:
        self._model = LogisticRegression(
            C=1.0,
            solver="lbfgs",
            max_iter=1_000,
            random_state=random_seed,
        )

    @staticmethod
    def _logits(probabilities: Sequence[float]) -> np.ndarray:
        probability = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-8, 1.0 - 1e-8)
        return np.log(probability / (1.0 - probability)).reshape(-1, 1)

    def fit(
        self, probabilities: Sequence[float], labels: Sequence[int]
    ) -> TemporalSigmoidCalibrator:
        if len(set(labels)) != 2:
            raise ValueError("validation labels must contain both classes for sigmoid calibration")
        self._model.fit(self._logits(probabilities), labels)
        return self

    def predict(self, probabilities: Sequence[float]) -> np.ndarray:
        return self._model.predict_proba(self._logits(probabilities))[:, 1]

    def parameters(self) -> dict[str, float]:
        if not hasattr(self._model, "coef_"):
            raise ValueError("sigmoid calibrator must be fit before parameters are available")
        return {
            "coefficient": float(self._model.coef_[0, 0]),
            "intercept": float(self._model.intercept_[0]),
        }


def build_lexicon_model(*, random_seed: int = 0) -> Pipeline:
    return Pipeline(
        [
            ("features", FinancialLexiconTransformer()),
            (
                "classifier",
                LogisticRegression(
                    C=1.0,
                    solver="liblinear",
                    max_iter=1_000,
                    random_state=random_seed,
                ),
            ),
        ]
    )


def build_tfidf_model(config: BaselineConfig) -> Pipeline:
    return Pipeline(
        [
            (
                "features",
                TfidfVectorizer(
                    lowercase=True,
                    max_features=config.maximum_tfidf_features,
                    min_df=config.min_document_frequency,
                    ngram_range=(1, 2),
                    strip_accents="unicode",
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    C=1.0,
                    solver="liblinear",
                    max_iter=1_000,
                    random_state=config.random_seed,
                ),
            ),
        ]
    )


def build_surprise_model(*, random_seed: int = 0) -> Pipeline:
    """A deliberately small non-text control fit only within the training interval."""

    return Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=1.0,
                    solver="liblinear",
                    max_iter=1_000,
                    random_state=random_seed,
                ),
            ),
        ]
    )


def build_tfidf_surprise_model(config: BaselineConfig) -> Pipeline:
    """Combine training-fitted text features with the aligned surprise control."""

    features = ColumnTransformer(
        [
            (
                "text",
                TfidfVectorizer(
                    lowercase=True,
                    max_features=config.maximum_tfidf_features,
                    min_df=config.min_document_frequency,
                    ngram_range=(1, 2),
                    strip_accents="unicode",
                    sublinear_tf=True,
                ),
                0,
            ),
            ("surprise", StandardScaler(), [1]),
        ]
    )
    return Pipeline(
        [
            ("features", features),
            (
                "classifier",
                LogisticRegression(
                    C=1.0,
                    solver="liblinear",
                    max_iter=1_000,
                    random_state=config.random_seed,
                ),
            ),
        ]
    )


def _text_control_matrix(
    examples: Sequence[ResearchExample],
    surprises: dict[str, EarningsSurprise],
) -> np.ndarray:
    matrix = np.empty((len(examples), 2), dtype=object)
    matrix[:, 0] = [item.text for item in examples]
    matrix[:, 1] = [surprises[item.event_id].standardized_surprise for item in examples]
    return matrix


def _require_two_classes(labels: Sequence[int], split: str) -> None:
    if len(set(labels)) != 2:
        raise ValueError(f"{split} labels must contain both classes")


def run_baseline_experiment(
    examples: Iterable[ResearchExample],
    assignments: Iterable[SplitAssignment],
    earnings_surprises: Iterable[EarningsSurprise] | None = None,
    *,
    config: BaselineConfig | None = None,
) -> tuple[dict[str, Any], tuple[dict[str, Any], ...]]:
    config = config or BaselineConfig()
    examples = tuple(examples)
    example_by_id = {example.event_id: example for example in examples}
    if len(example_by_id) != len(examples):
        raise ValueError("research examples contain duplicate event_id values")
    if len(example_by_id) == 0:
        raise ValueError("baseline experiment requires research examples")
    surprise_by_id = (
        align_earnings_surprises(examples, earnings_surprises)
        if earnings_surprises is not None
        else None
    )
    assignments = tuple(assignments)
    assignment_by_id = {assignment.event_id: assignment for assignment in assignments}
    if len(assignment_by_id) != len(assignments):
        raise ValueError("split assignments contain duplicate event_id values")
    if set(example_by_id) != set(assignment_by_id):
        raise ValueError("split assignments must cover every research example exactly once")
    for event_id, example in example_by_id.items():
        assignment = assignment_by_id[event_id]
        if assignment.group_id != event_id:
            raise ValueError(f"split group mismatch for event_id {event_id!r}")
        if (
            assignment.feature_available_at != example.feature_available_at
            or assignment.label_ended_at != example.label_ended_at
        ):
            raise ValueError(f"stale split timestamps for event_id {event_id!r}")

    split_examples: dict[SplitName, list[ResearchExample]] = {
        SplitName.TRAIN: [],
        SplitName.VALIDATION: [],
        SplitName.TEST: [],
    }
    for event_id, example in example_by_id.items():
        split = assignment_by_id[event_id].split
        if split in split_examples:
            split_examples[split].append(example)
    for values in split_examples.values():
        values.sort(key=lambda item: (item.feature_available_at, item.event_id))

    train = split_examples[SplitName.TRAIN]
    validation = split_examples[SplitName.VALIDATION]
    test = split_examples[SplitName.TEST]
    if not train or not validation or not test:
        raise ValueError("train, validation, and test splits must all be non-empty")
    y_train = [item.direction for item in train]
    y_validation = [item.direction for item in validation]
    y_test = [item.direction for item in test]
    _require_two_classes(y_train, "training")
    _require_two_classes(y_validation, "validation")
    _require_two_classes(y_test, "test")

    train_text = [item.text for item in train]
    validation_text = [item.text for item in validation]
    test_text = [item.text for item in test]
    groups = [item.company_id for item in test]
    calendar_groups = [utc_calendar_quarter(item.label_started_at) for item in test]

    probabilities: dict[str, np.ndarray] = {}
    prior = HistoricalPrior().fit(y_train)
    probabilities["historical_prior"] = prior.predict_proba(len(test))

    models = {
        "financial_lexicon_logistic": build_lexicon_model(random_seed=config.random_seed),
        "tfidf_logistic": build_tfidf_model(config),
    }
    for model_name, model in models.items():
        model.fit(train_text, y_train)
        validation_probability = model.predict_proba(validation_text)[:, 1]
        raw_test_probability = model.predict_proba(test_text)[:, 1]
        calibrator = TemporalSigmoidCalibrator(random_seed=config.random_seed).fit(
            validation_probability, y_validation
        )
        probabilities[model_name] = calibrator.predict(raw_test_probability)

    if surprise_by_id is not None:
        control_model = build_surprise_model(random_seed=config.random_seed)
        train_control = np.asarray(
            [[surprise_by_id[item.event_id].standardized_surprise] for item in train],
            dtype=np.float64,
        )
        validation_control = np.asarray(
            [[surprise_by_id[item.event_id].standardized_surprise] for item in validation],
            dtype=np.float64,
        )
        test_control = np.asarray(
            [[surprise_by_id[item.event_id].standardized_surprise] for item in test],
            dtype=np.float64,
        )
        control_model.fit(train_control, y_train)
        validation_probability = control_model.predict_proba(validation_control)[:, 1]
        raw_test_probability = control_model.predict_proba(test_control)[:, 1]
        calibrator = TemporalSigmoidCalibrator(random_seed=config.random_seed).fit(
            validation_probability, y_validation
        )
        probabilities["earnings_surprise_logistic"] = calibrator.predict(
            raw_test_probability
        )
        combined_model = build_tfidf_surprise_model(config)
        combined_model.fit(_text_control_matrix(train, surprise_by_id), y_train)
        validation_probability = combined_model.predict_proba(
            _text_control_matrix(validation, surprise_by_id)
        )[:, 1]
        raw_test_probability = combined_model.predict_proba(
            _text_control_matrix(test, surprise_by_id)
        )[:, 1]
        calibrator = TemporalSigmoidCalibrator(random_seed=config.random_seed).fit(
            validation_probability, y_validation
        )
        probabilities["tfidf_plus_earnings_surprise_logistic"] = calibrator.predict(
            raw_test_probability
        )

    report_models: dict[str, Any] = {}
    prediction_records: list[dict[str, Any]] = []
    for offset, (model_name, model_probability) in enumerate(sorted(probabilities.items())):
        report_models[model_name] = metrics_with_uncertainty(
            y_test,
            model_probability,
            groups,
            bootstrap_resamples=config.bootstrap_resamples,
            seed=config.random_seed + offset * 10,
        )
        report_models[model_name]["calendar_time_cluster_sensitivity"] = (
            calendar_cluster_uncertainty(
                y_test,
                model_probability,
                calendar_groups,
                bootstrap_resamples=config.bootstrap_resamples,
                seed=config.random_seed + 30_000 + offset * 10,
            )
        )
        for example, probability in zip(test, model_probability, strict=True):
            prediction_records.append(
                {
                    "actual_direction": example.direction,
                    "event_id": example.event_id,
                    "model": model_name,
                    "predicted_direction": int(probability >= 0.5),
                    "probability_up": float(probability),
                    "split": "test",
                }
            )

    report: dict[str, Any] = {
        "calibration_policy": "sigmoid_fit_on_validation_only",
        "configuration": {
            "bootstrap_resamples": config.bootstrap_resamples,
            "maximum_tfidf_features": config.maximum_tfidf_features,
            "min_document_frequency": config.min_document_frequency,
            "random_seed": config.random_seed,
        },
        "company_generalization": company_generalization_report(
            y_test,
            probabilities,
            groups,
            [item.company_id for item in train],
            bootstrap_resamples=config.bootstrap_resamples,
            seed=config.random_seed + 20_000,
        ),
        "models": report_models,
        "incremental_text_over_surprise": (
            {
                "candidate_model": "tfidf_plus_earnings_surprise_logistic",
                "evidence_status": "requires_frozen_licensed_data_for_research_claim",
                "paired_company_cluster_bootstrap_95": paired_loss_comparison(
                    y_test,
                    probabilities["earnings_surprise_logistic"],
                    probabilities["tfidf_plus_earnings_surprise_logistic"],
                    groups,
                    bootstrap_resamples=config.bootstrap_resamples,
                    seed=config.random_seed + 10_000,
                ),
                "paired_calendar_quarter_cluster_bootstrap_95": (
                    paired_calendar_cluster_loss_comparison(
                        y_test,
                        probabilities["earnings_surprise_logistic"],
                        probabilities["tfidf_plus_earnings_surprise_logistic"],
                        calendar_groups,
                        bootstrap_resamples=config.bootstrap_resamples,
                        seed=config.random_seed + 40_000,
                    )
                ),
                "reference_model": "earnings_surprise_logistic",
            }
            if surprise_by_id is not None
            else {"enabled": False}
        ),
        "non_text_control": (
            {
                "availability_policy": "available_at_not_after_transcript_feature_cutoff",
                "complete_case_policy": "required_for_every_event_no_imputation",
                "enabled": True,
                "standardization_definition": next(
                    iter({item.definition for item in surprise_by_id.values()})
                ),
            }
            if surprise_by_id is not None
            else {"enabled": False}
        ),
        "scikit_learn_version": sklearn.__version__,
        "split_counts": {
            "test": len(test),
            "train": len(train),
            "validation": len(validation),
        },
        "test_set_used_for_fitting": False,
        "temporal_distribution_shift": temporal_shift_report(train, validation, test),
    }
    prediction_records.sort(key=lambda item: (item["model"], item["event_id"]))
    return report, tuple(prediction_records)
