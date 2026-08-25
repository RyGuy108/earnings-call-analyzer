"""Command-line entry point for reproducible local research workflows."""

from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import timedelta
from pathlib import Path

from earnings_call_analyzer.affordable_pilot import load_affordable_pilot_spec
from earnings_call_analyzer.artifacts import (
    verify_experiment_manifest,
    write_experiment_manifest,
)
from earnings_call_analyzer.baselines import BaselineConfig, run_baseline_experiment
from earnings_call_analyzer.calendar import ExchangeSessionCalendar
from earnings_call_analyzer.controls import load_earnings_surprises
from earnings_call_analyzer.dataset import audit_research_examples, load_research_examples
from earnings_call_analyzer.domain import parse_timestamp
from earnings_call_analyzer.labels import MarketBarIndex, label_event, labeled_event_to_dict
from earnings_call_analyzer.market_data import load_market_bars
from earnings_call_analyzer.pilot import (
    audit_pilot_coverage,
    load_pilot_event_metadata,
    load_pilot_spec,
)
from earnings_call_analyzer.pipeline import build_dataset, build_filing_dataset
from earnings_call_analyzer.reference_data import (
    audit_reference_data,
    load_corporate_actions,
    load_security_master,
)
from earnings_call_analyzer.registry import (
    audit_experiment_registry,
    list_experiments,
    register_experiment,
)
from earnings_call_analyzer.sec_filing_pilot import load_sec_filing_pilot_spec
from earnings_call_analyzer.sec_ingestion import SecFairAccessFetcher, build_sec_filing_pilot
from earnings_call_analyzer.splits import TemporalSplitPolicy, load_split_assignments
from earnings_call_analyzer.storage import (
    atomic_write_json,
    atomic_write_jsonl,
    sha256_file,
)
from earnings_call_analyzer.study import (
    EvidenceTier,
    PrimaryMetric,
    create_study_lock,
    load_study_lock,
    study_input_hashes,
    validate_study_alignment,
    verify_study_context,
)
from earnings_call_analyzer.text_events import (
    load_build_text_events,
    normalized_text_artifact,
)
from earnings_call_analyzer.transcripts import canonical_json, load_transcripts

LOGGER = logging.getLogger("earnings_call_analyzer")


def _normalized_text_input(build_dir: Path) -> dict[str, str]:
    _, path = normalized_text_artifact(build_dir)
    return {"normalized_text_events_sha256": sha256_file(path)}


def _label_events(args: argparse.Namespace) -> int:
    transcripts = load_transcripts(args.transcripts)
    market_index = MarketBarIndex(load_market_bars(args.market_bars))
    calendar = ExchangeSessionCalendar(args.calendar)
    labeled = [
        label_event(
            event,
            market_index,
            benchmark_symbol=args.benchmark,
            calendar=calendar,
        )
        for event in transcripts
    ]
    records = sorted(
        (labeled_event_to_dict(event) for event in labeled),
        key=lambda row: row["event_id"],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(f"{canonical_json(record)}\n" for record in records)
    args.output.write_text(payload, encoding="utf-8")
    LOGGER.info("wrote %d labeled events to %s", len(records), args.output)
    return 0


def _build_dataset(args: argparse.Namespace) -> int:
    result = build_dataset(
        transcript_path=args.transcripts,
        market_bar_path=args.market_bars,
        output_dir=args.output_dir,
        benchmark_symbol=args.benchmark,
        calendar_name=args.calendar,
    )
    print(f"build_id={result.build_id}")
    print(f"manifest={result.manifest_path}")
    print(
        f"text_events={result.text_event_count} labeled={result.labeled_count} "
        f"rejected={result.rejected_count}"
    )
    return 0


def _build_filing_dataset(args: argparse.Namespace) -> int:
    result = build_filing_dataset(
        filing_path=args.filings,
        market_bar_path=args.market_bars,
        output_dir=args.output_dir,
        benchmark_symbol=args.benchmark,
        calendar_name=args.calendar,
    )
    print(f"build_id={result.build_id}")
    print(f"manifest={result.manifest_path}")
    print(
        f"text_events={result.text_event_count} labeled={result.labeled_count} "
        f"rejected={result.rejected_count}"
    )
    return 0


def _create_splits(args: argparse.Namespace) -> int:
    examples = load_research_examples(args.build_dir)
    policy = TemporalSplitPolicy(
        validation_start=parse_timestamp(args.validation_start, field="validation_start"),
        test_start=parse_timestamp(args.test_start, field="test_start"),
        test_end=parse_timestamp(args.test_end, field="test_end") if args.test_end else None,
        embargo=timedelta(hours=args.embargo_hours),
    )
    assignments = policy.assign(examples)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    assignment_path = args.output_dir / "split_assignments.jsonl"
    atomic_write_jsonl(assignment_path, (assignment.to_dict() for assignment in assignments))
    manifest = policy.manifest(assignments)
    manifest["dataset_audit"] = audit_research_examples(examples)
    manifest["inputs"] = {
        "labeled_events_sha256": sha256_file(args.build_dir / "labeled_events.jsonl"),
        **_normalized_text_input(args.build_dir),
    }
    manifest["split_assignments_sha256"] = sha256_file(assignment_path)
    manifest_path = args.output_dir / "split_manifest.json"
    atomic_write_json(manifest_path, manifest)
    print(f"assignments={assignment_path}")
    print(f"manifest={manifest_path}")
    print(" ".join(f"{name}={count}" for name, count in manifest["counts"].items()))
    return 0


def _audit_reference_data(args: argparse.Namespace) -> int:
    text_events = load_build_text_events(args.build_dir)
    report = audit_reference_data(
        text_events,
        load_security_master(args.security_master),
        load_corporate_actions(args.corporate_actions),
    )
    report["inputs"] = {
        "corporate_actions_sha256": sha256_file(args.corporate_actions),
        **_normalized_text_input(args.build_dir),
        "security_master_sha256": sha256_file(args.security_master),
    }
    atomic_write_json(args.output, report)
    coverage = report["event_coverage"]
    print(f"report={args.output}")
    print(
        f"events={coverage['event_count']} resolved={coverage['resolved_event_count']} "
        f"rejected={len(coverage['rejections'])}"
    )
    return 0


def _verify_real_data_pilot(args: argparse.Namespace) -> int:
    spec = load_pilot_spec(args.spec)
    report = spec.governance_report()
    print(f"pilot_id={spec.pilot_id}")
    print(f"license_status={report['license_status']}")
    print(f"local_audit_allowed={str(report['local_audit_allowed']).lower()}")
    print(
        "assistant_assisted_audit_allowed="
        f"{str(report['assistant_assisted_audit_allowed']).lower()}"
    )
    print("modeling_allowed=false predictive_performance_claims_allowed=false")
    return 0


def _verify_affordable_pilot(args: argparse.Namespace) -> int:
    spec = load_affordable_pilot_spec(args.spec)
    report = spec.governance_report()
    print(f"pilot_id={spec.pilot_id}")
    print(
        "live_commercial_ingestion_allowed="
        f"{str(report['live_commercial_ingestion_allowed']).lower()}"
    )
    print(
        "analyst_surprise_comparison_allowed="
        f"{str(report['analyst_surprise_comparison_allowed']).lower()}"
    )
    print("modeling_allowed=false predictive_performance_claims_allowed=false")
    return 0


def _build_sec_filing_pilot(args: argparse.Namespace) -> int:
    user_agent = os.environ.get("SEC_USER_AGENT")
    if user_agent is None:
        raise ValueError(
            "SEC_USER_AGENT is required and must identify the project plus a contact email"
        )
    spec = load_sec_filing_pilot_spec(args.spec)
    result = build_sec_filing_pilot(
        spec,
        output_dir=args.output_dir,
        fetcher=SecFairAccessFetcher(user_agent),
    )
    coverage = json.loads(result.coverage_path.read_text(encoding="utf-8"))
    print(f"manifest={result.manifest_path}")
    print(
        f"candidates={result.candidate_count} events={result.event_count} "
        f"rejections={result.rejection_count}"
    )
    print(
        f"audit_passed={str(coverage['acceptance']['audit_passed']).lower()} "
        "modeling_allowed=false predictive_performance_claims_allowed=false"
    )
    return 0


def _audit_real_data_pilot(args: argparse.Namespace) -> int:
    spec = load_pilot_spec(args.spec)
    events = load_pilot_event_metadata(args.metadata)
    report = audit_pilot_coverage(spec, events)
    report["inputs"] = {
        "metadata_sha256": sha256_file(args.metadata),
        "spec_sha256": sha256_file(args.spec),
    }
    atomic_write_json(args.output, report)
    print(f"report={args.output}")
    print(
        f"events={report['pilot_event_count']} companies={report['unique_company_count']} "
        f"calendar_quarters={report['unique_calendar_quarter_count']}"
    )
    print(
        f"audit_passed={str(report['acceptance']['audit_passed']).lower()} "
        "predictive_performance_claims_allowed=false"
    )
    return 0


def _baseline_config(args: argparse.Namespace) -> BaselineConfig:
    return BaselineConfig(
        min_document_frequency=args.min_document_frequency,
        maximum_tfidf_features=args.maximum_tfidf_features,
        bootstrap_resamples=args.bootstrap_resamples,
        random_seed=args.random_seed,
    )


def _freeze_study(args: argparse.Namespace) -> int:
    examples = load_research_examples(args.build_dir)
    assignments = load_split_assignments(args.assignments)
    surprises = load_earnings_surprises(args.earnings_surprises)
    split_counts = validate_study_alignment(examples, assignments, surprises)
    definitions = {item.definition for item in surprises}
    dataset_build_id, input_hashes = study_input_hashes(
        build_dir=args.build_dir,
        assignments_path=args.assignments,
        earnings_surprises_path=args.earnings_surprises,
    )
    lock = create_study_lock(
        study_id=args.study_id,
        evidence_tier=EvidenceTier(args.evidence_tier),
        primary_metric=PrimaryMetric(args.primary_metric),
        dataset_build_id=dataset_build_id,
        input_hashes=input_hashes,
        split_counts=split_counts,
        surprise_definition=next(iter(definitions)),
        baseline_config=_baseline_config(args),
    )
    atomic_write_json(args.output, lock)
    print(f"study_lock={args.output}")
    print(f"study_lock_sha256={lock['study_lock_sha256']}")
    print("automated_research_claim_allowed=false")
    return 0


def _verify_study(args: argparse.Namespace) -> int:
    lock = load_study_lock(args.study_lock)
    examples = load_research_examples(args.build_dir)
    assignments = load_split_assignments(args.assignments)
    surprises = load_earnings_surprises(args.earnings_surprises)
    validate_study_alignment(examples, assignments, surprises)
    dataset_build_id, input_hashes = study_input_hashes(
        build_dir=args.build_dir,
        assignments_path=args.assignments,
        earnings_surprises_path=args.earnings_surprises,
    )
    verify_study_context(
        lock,
        dataset_build_id=dataset_build_id,
        input_hashes=input_hashes,
    )
    print(f"study_lock={args.study_lock}")
    print(f"study_id={lock['study_id']} verified=true")
    print("automated_research_claim_allowed=false")
    return 0


def _verify_artifacts(args: argparse.Namespace) -> int:
    manifest = verify_experiment_manifest(args.manifest)
    print(f"manifest={args.manifest}")
    print(f"workflow={manifest['workflow']} verified_artifacts={len(manifest['artifacts'])}")
    return 0


def _register_experiment(args: argparse.Namespace) -> int:
    result = register_experiment(args.database, args.manifest)
    print(f"experiment_id={result.experiment_id}")
    print(f"workflow={result.workflow} inserted={str(result.inserted).lower()}")
    return 0


def _list_experiments(args: argparse.Namespace) -> int:
    records = list_experiments(args.database, workflow=args.workflow)
    for record in records:
        print(canonical_json(record))
    print(f"experiment_count={len(records)}")
    return 0


def _audit_registry(args: argparse.Namespace) -> int:
    report = audit_experiment_registry(args.database)
    print(f"registry={args.database}")
    print(f"status={report['status']} experiment_count={report['experiment_count']}")
    return 0


def _run_baselines(args: argparse.Namespace) -> int:
    examples = load_research_examples(args.build_dir)
    assignments = load_split_assignments(args.assignments)
    config = _baseline_config(args)
    surprises = (
        load_earnings_surprises(args.earnings_surprises)
        if args.earnings_surprises is not None
        else None
    )
    study_lock = None
    if args.study_lock is not None:
        if args.earnings_surprises is None:
            raise ValueError("a study lock requires earnings_surprises")
        study_lock = load_study_lock(args.study_lock)
        dataset_build_id, input_hashes = study_input_hashes(
            build_dir=args.build_dir,
            assignments_path=args.assignments,
            earnings_surprises_path=args.earnings_surprises,
        )
        verify_study_context(
            study_lock,
            dataset_build_id=dataset_build_id,
            input_hashes=input_hashes,
            baseline_config=config,
        )
    report, predictions = run_baseline_experiment(
        examples,
        assignments,
        surprises,
        config=config,
    )
    report["inputs"] = {
        "labeled_events_sha256": sha256_file(args.build_dir / "labeled_events.jsonl"),
        **_normalized_text_input(args.build_dir),
        "split_assignments_sha256": sha256_file(args.assignments),
    }
    if args.earnings_surprises is not None:
        report["inputs"]["earnings_surprises_sha256"] = sha256_file(
            args.earnings_surprises
        )
    if args.study_lock is not None:
        report["inputs"]["study_lock_file_sha256"] = sha256_file(args.study_lock)
    report["study_governance"] = (
        {
            "automated_research_claim_allowed": False,
            "evidence_tier": study_lock["evidence_tier"],
            "lock_verified_before_model_fit": True,
            "reason": "study_lock_is_not_external_preregistration_proof",
            "study_id": study_lock["study_id"],
            "study_lock_sha256": study_lock["study_lock_sha256"],
        }
        if study_lock is not None
        else {
            "automated_research_claim_allowed": False,
            "lock_verified_before_model_fit": False,
            "reason": "no_study_lock_supplied",
        }
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "baseline_report.json"
    prediction_path = args.output_dir / "test_predictions.jsonl"
    atomic_write_json(report_path, report)
    atomic_write_jsonl(prediction_path, predictions)
    manifest_path = write_experiment_manifest(
        args.output_dir,
        workflow="baseline_experiment",
        artifacts={"predictions": prediction_path, "report": report_path},
        inputs=report["inputs"],
        manifest_name="baseline_manifest.json",
    )
    print(f"report={report_path}")
    print(f"predictions={prediction_path}")
    print(f"manifest={manifest_path}")
    return 0


def _extract_finbert_features(args: argparse.Namespace) -> int:
    from earnings_call_analyzer.ml.feature_store import (
        FeatureDocument,
        build_frozen_feature_set,
    )
    from earnings_call_analyzer.ml.finbert import FinBertConfig, FrozenFinBertEncoder

    examples = load_research_examples(args.build_dir)
    documents = (FeatureDocument(item.event_id, item.text) for item in examples)
    encoder = FrozenFinBertEncoder(
        FinBertConfig(
            model_id=args.model_id,
            revision=args.model_revision,
            maximum_length=args.maximum_length,
            stride=args.stride,
            batch_size=args.batch_size,
            device=args.device,
            local_files_only=args.local_files_only,
        )
    )
    features = build_frozen_feature_set(
        documents,
        encoder,
        output_root=args.output_root,
        provenance={
            "labeled_events_sha256": sha256_file(args.build_dir / "labeled_events.jsonl"),
            **_normalized_text_input(args.build_dir),
        },
    )
    print(f"feature_dir={features.directory}")
    print(f"cache_key={features.cache_key}")
    print(f"events={len(features.event_ids)} embedding_dimension={features.embeddings.shape[1]}")
    return 0


def _run_event_model(args: argparse.Namespace) -> int:
    from earnings_call_analyzer.ml.experiment import (
        EventModelExperimentConfig,
        run_event_model_experiment,
    )
    from earnings_call_analyzer.ml.feature_store import load_frozen_feature_set
    from earnings_call_analyzer.ml.model import TrainingConfig, save_event_model

    examples = load_research_examples(args.build_dir)
    assignments = load_split_assignments(args.assignments)
    features = load_frozen_feature_set(args.feature_dir)
    training = TrainingConfig(
        hidden_dimension=args.hidden_dimension,
        dropout=args.dropout,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        maximum_epochs=args.maximum_epochs,
        patience=args.patience,
        minimum_improvement=args.minimum_improvement,
        random_seed=args.random_seed,
        device=args.device,
    )
    result = run_event_model_experiment(
        examples,
        assignments,
        features,
        config=EventModelExperimentConfig(
            training=training,
            bootstrap_resamples=args.bootstrap_resamples,
        ),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "event_model_report.json"
    predictions_path = args.output_dir / "test_predictions.jsonl"
    result.report["inputs"] = {
        "feature_manifest_sha256": sha256_file(args.feature_dir / "feature_manifest.json"),
        "labeled_events_sha256": sha256_file(args.build_dir / "labeled_events.jsonl"),
        "split_assignments_sha256": sha256_file(args.assignments),
    }
    atomic_write_json(report_path, result.report)
    atomic_write_jsonl(predictions_path, result.predictions)
    model_manifest = save_event_model(
        result.fit,
        output_dir=args.output_dir,
        training_config=training,
        calibration_parameters=result.calibration_parameters,
        provenance={
            "event_model_report_sha256": sha256_file(report_path),
            "feature_manifest_sha256": sha256_file(args.feature_dir / "feature_manifest.json"),
            "split_assignments_sha256": sha256_file(args.assignments),
        },
    )
    experiment_manifest = write_experiment_manifest(
        args.output_dir,
        workflow="event_model_experiment",
        artifacts={
            "feature_mean": args.output_dir / "feature_mean.npy",
            "feature_scale": args.output_dir / "feature_scale.npy",
            "model_checkpoint": args.output_dir / "event_model.safetensors",
            "model_manifest": model_manifest,
            "predictions": predictions_path,
            "report": report_path,
        },
        inputs=result.report["inputs"],
        manifest_name="event_model_experiment_manifest.json",
    )
    print(f"report={report_path}")
    print(f"predictions={predictions_path}")
    print(f"model_manifest={model_manifest}")
    print(f"experiment_manifest={experiment_manifest}")
    return 0


def _run_walk_forward(args: argparse.Namespace) -> int:
    from earnings_call_analyzer.error_analysis import (
        ErrorAnalysisConfig,
        build_error_analysis,
    )
    from earnings_call_analyzer.ml.experiment import EventModelExperimentConfig
    from earnings_call_analyzer.ml.feature_store import FeatureView, load_frozen_feature_set
    from earnings_call_analyzer.ml.model import TrainingConfig
    from earnings_call_analyzer.ml.walk_forward import (
        WalkForwardExperimentConfig,
        load_walk_forward_plan,
        run_walk_forward_experiment,
    )

    examples = load_research_examples(args.build_dir)
    features = load_frozen_feature_set(args.feature_dir)
    plan = load_walk_forward_plan(args.plan)
    training = TrainingConfig(
        hidden_dimension=args.hidden_dimension,
        dropout=args.dropout,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        maximum_epochs=args.maximum_epochs,
        patience=args.patience,
        minimum_improvement=args.minimum_improvement,
        random_seed=args.random_seed,
        device=args.device,
    )
    result = run_walk_forward_experiment(
        examples,
        features,
        plan,
        config=WalkForwardExperimentConfig(
            event_model=EventModelExperimentConfig(
                training=training,
                bootstrap_resamples=args.bootstrap_resamples,
            ),
            feature_views=tuple(FeatureView(view) for view in args.feature_views),
        ),
    )
    analysis = build_error_analysis(
        examples,
        features,
        result.predictions,
        config=ErrorAnalysisConfig(
            minimum_slice_size=args.minimum_slice_size,
            high_confidence_threshold=args.high_confidence_threshold,
            maximum_error_records=args.maximum_error_records,
        ),
    )
    inputs = {
        "feature_manifest_sha256": sha256_file(args.feature_dir / "feature_manifest.json"),
        "labeled_events_sha256": sha256_file(args.build_dir / "labeled_events.jsonl"),
        "walk_forward_plan_sha256": sha256_file(args.plan),
    }
    result.report["inputs"] = inputs
    analysis["inputs"] = inputs
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "walk_forward_report.json"
    prediction_path = args.output_dir / "out_of_fold_predictions.jsonl"
    analysis_path = args.output_dir / "error_analysis.json"
    atomic_write_json(report_path, result.report)
    atomic_write_jsonl(prediction_path, result.predictions)
    atomic_write_json(analysis_path, analysis)
    manifest_path = write_experiment_manifest(
        args.output_dir,
        workflow="walk_forward_experiment",
        artifacts={
            "error_analysis": analysis_path,
            "predictions": prediction_path,
            "report": report_path,
        },
        inputs=inputs,
        manifest_name="walk_forward_manifest.json",
    )
    print(f"report={report_path}")
    print(f"predictions={prediction_path}")
    print(f"error_analysis={analysis_path}")
    print(f"manifest={manifest_path}")
    return 0


def _run_simulation(args: argparse.Namespace) -> int:
    from earnings_call_analyzer.simulation import (
        SimulationConfig,
        load_prediction_records,
        simulate_predictions,
    )

    examples = load_research_examples(args.build_dir)
    predictions = load_prediction_records(args.predictions, feature_view=args.feature_view)
    report, trades = simulate_predictions(
        examples,
        predictions,
        config=SimulationConfig(
            initial_capital=args.initial_capital,
            position_fraction=args.position_fraction,
            maximum_concurrent_positions=args.maximum_concurrent_positions,
            minimum_confidence=args.minimum_confidence,
            round_trip_spread_bps=args.round_trip_spread_bps,
            round_trip_slippage_bps=args.round_trip_slippage_bps,
            round_trip_fees_bps=args.round_trip_fees_bps,
            latency_penalty_bps=args.latency_penalty_bps,
            proxy_execution_acknowledged=args.acknowledge_proxy_execution,
        ),
    )
    report["inputs"] = {
        "labeled_events_sha256": sha256_file(args.build_dir / "labeled_events.jsonl"),
        "predictions_sha256": sha256_file(args.predictions),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "simulation_report.json"
    trades_path = args.output_dir / "simulated_trades.jsonl"
    atomic_write_json(report_path, report)
    atomic_write_jsonl(trades_path, trades)
    manifest_path = write_experiment_manifest(
        args.output_dir,
        workflow="proxy_cost_simulation",
        artifacts={"report": report_path, "trades": trades_path},
        inputs=report["inputs"],
        manifest_name="simulation_manifest.json",
    )
    print(f"report={report_path}")
    print(f"trades={trades_path}")
    print(f"manifest={manifest_path}")
    print("economic_claim_allowed=false execution_evidence=proxy_bps")
    return 0


def _benchmark_inference(args: argparse.Namespace) -> int:
    from earnings_call_analyzer.benchmarking import (
        BenchmarkConfig,
        benchmark_event_model_batching,
        benchmark_finbert_document_batching,
    )
    from earnings_call_analyzer.ml.finbert import FinBertConfig, FrozenFinBertEncoder

    if args.maximum_documents < 1 or args.synthetic_text_repetitions < 1:
        raise ValueError("maximum_documents and synthetic_text_repetitions must be positive")
    examples = load_research_examples(args.build_dir)
    selected = examples[: args.maximum_documents]
    if not selected:
        raise ValueError("benchmark dataset contains no research examples")
    config = BenchmarkConfig(
        warmup_runs=args.warmup_runs,
        measured_runs=args.measured_runs,
    )
    encoder = FrozenFinBertEncoder(
        FinBertConfig(
            model_id=args.model_id,
            revision=args.model_revision,
            maximum_length=args.maximum_length,
            stride=args.stride,
            batch_size=args.batch_size,
            device=args.device,
            local_files_only=args.local_files_only,
        )
    )
    texts = tuple(
        " ".join([item.text] * args.synthetic_text_repetitions) for item in selected
    )
    finbert_report = benchmark_finbert_document_batching(
        encoder,
        texts,
        config=config,
    )
    finbert_report["workload"] = {
        "source_document_count": len(selected),
        "synthetic_text_expansion": args.synthetic_text_repetitions > 1,
        "text_repetitions": args.synthetic_text_repetitions,
    }
    report = {
        "finbert": finbert_report,
        "inputs": {
            "labeled_events_sha256": sha256_file(args.build_dir / "labeled_events.jsonl"),
            **_normalized_text_input(args.build_dir),
        },
    }
    if (args.model_dir is None) != (args.feature_dir is None):
        raise ValueError("model_dir and feature_dir must be supplied together")
    if args.model_dir is not None and args.feature_dir is not None:
        from earnings_call_analyzer.ml.feature_store import load_frozen_feature_set
        from earnings_call_analyzer.ml.model import load_event_model

        bundle = load_event_model(args.model_dir)
        features = load_frozen_feature_set(args.feature_dir)
        matrix = features.model_matrix[: args.maximum_documents]
        report["event_model"] = benchmark_event_model_batching(
            bundle,
            matrix,
            optimized_batch_size=args.event_batch_size,
            config=config,
        )
        report["inputs"].update(
            {
                "feature_manifest_sha256": sha256_file(
                    args.feature_dir / "feature_manifest.json"
                ),
                "model_manifest_sha256": sha256_file(args.model_dir / "model_manifest.json"),
            }
        )
    atomic_write_json(args.output, report)
    speedup = report["finbert"]["comparison"]["median_speedup"]
    print(f"report={args.output}")
    print(f"finbert_median_speedup={speedup:.3f}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="earnings-call-analyzer",
        description="Point-in-time financial-language research tools",
    )
    parser.add_argument("--verbose", action="store_true", help="enable informational logs")
    subparsers = parser.add_subparsers(dest="command", required=True)

    labels = subparsers.add_parser("label-events", help="run the small reference label path")
    labels.add_argument("--transcripts", type=Path, required=True)
    labels.add_argument("--market-bars", type=Path, required=True)
    labels.add_argument("--benchmark", default="SPY")
    labels.add_argument("--calendar", default="XNYS")
    labels.add_argument("--output", type=Path, required=True)
    labels.set_defaults(handler=_label_events)

    dataset = subparsers.add_parser(
        "build-dataset", help="archive, normalize, label, audit, and manifest local inputs"
    )
    dataset.add_argument("--transcripts", type=Path, required=True)
    dataset.add_argument("--market-bars", type=Path, required=True)
    dataset.add_argument("--benchmark", default="SPY")
    dataset.add_argument("--calendar", default="XNYS")
    dataset.add_argument("--output-dir", type=Path, required=True)
    dataset.set_defaults(handler=_build_dataset)

    filing_dataset = subparsers.add_parser(
        "build-filing-dataset",
        help="archive, normalize, label, audit, and manifest SEC filing text",
    )
    filing_dataset.add_argument("--filings", type=Path, required=True)
    filing_dataset.add_argument("--market-bars", type=Path, required=True)
    filing_dataset.add_argument("--benchmark", default="SPY")
    filing_dataset.add_argument("--calendar", default="XNYS")
    filing_dataset.add_argument("--output-dir", type=Path, required=True)
    filing_dataset.set_defaults(handler=_build_filing_dataset)

    splits = subparsers.add_parser(
        "create-splits", help="create explicit chronological and purged event assignments"
    )
    splits.add_argument("--build-dir", type=Path, required=True)
    splits.add_argument("--validation-start", required=True, help="timezone-aware ISO-8601 time")
    splits.add_argument("--test-start", required=True, help="timezone-aware ISO-8601 time")
    splits.add_argument("--test-end", help="optional timezone-aware ISO-8601 time")
    splits.add_argument("--embargo-hours", type=float, default=0.0)
    splits.add_argument("--output-dir", type=Path, required=True)
    splits.set_defaults(handler=_create_splits)

    reference_data = subparsers.add_parser(
        "audit-reference-data",
        help="audit point-in-time security identity and corporate-action coverage",
    )
    reference_data.add_argument("--build-dir", type=Path, required=True)
    reference_data.add_argument("--security-master", type=Path, required=True)
    reference_data.add_argument("--corporate-actions", type=Path, required=True)
    reference_data.add_argument("--output", type=Path, required=True)
    reference_data.set_defaults(handler=_audit_reference_data)

    verify_pilot = subparsers.add_parser(
        "verify-real-data-pilot",
        help="validate the audit-only pilot scope and report its license gate",
    )
    verify_pilot.add_argument("--spec", type=Path, required=True)
    verify_pilot.set_defaults(handler=_verify_real_data_pilot)

    verify_affordable = subparsers.add_parser(
        "verify-affordable-pilot",
        help="validate the offline-only affordable data fallback boundary",
    )
    verify_affordable.add_argument("--spec", type=Path, required=True)
    verify_affordable.set_defaults(handler=_verify_affordable_pilot)

    sec_pilot = subparsers.add_parser(
        "build-sec-filing-pilot",
        help="download, normalize, and audit the fixed public SEC filing sample",
    )
    sec_pilot.add_argument("--spec", type=Path, required=True)
    sec_pilot.add_argument("--output-dir", type=Path, required=True)
    sec_pilot.set_defaults(handler=_build_sec_filing_pilot)

    pilot_audit = subparsers.add_parser(
        "audit-real-data-pilot",
        help="audit licensed pilot metadata without labels, models, or performance metrics",
    )
    pilot_audit.add_argument("--spec", type=Path, required=True)
    pilot_audit.add_argument("--metadata", type=Path, required=True)
    pilot_audit.add_argument("--output", type=Path, required=True)
    pilot_audit.set_defaults(handler=_audit_real_data_pilot)

    freeze_study = subparsers.add_parser(
        "freeze-study",
        help="freeze study inputs, baseline choices, and the primary comparison",
    )
    freeze_study.add_argument("--study-id", required=True)
    freeze_study.add_argument("--build-dir", type=Path, required=True)
    freeze_study.add_argument("--assignments", type=Path, required=True)
    freeze_study.add_argument("--earnings-surprises", type=Path, required=True)
    freeze_study.add_argument("--output", type=Path, required=True)
    freeze_study.add_argument(
        "--evidence-tier",
        choices=tuple(item.value for item in EvidenceTier),
        default=EvidenceTier.SYNTHETIC.value,
    )
    freeze_study.add_argument(
        "--primary-metric",
        choices=tuple(item.value for item in PrimaryMetric),
        default=PrimaryMetric.LOG_LOSS.value,
    )
    freeze_study.add_argument("--min-document-frequency", type=int, default=2)
    freeze_study.add_argument("--maximum-tfidf-features", type=int, default=20_000)
    freeze_study.add_argument("--bootstrap-resamples", type=int, default=500)
    freeze_study.add_argument("--random-seed", type=int, default=0)
    freeze_study.set_defaults(handler=_freeze_study)

    verify_study = subparsers.add_parser(
        "verify-study",
        help="verify a study lock against current immutable inputs",
    )
    verify_study.add_argument("--study-lock", type=Path, required=True)
    verify_study.add_argument("--build-dir", type=Path, required=True)
    verify_study.add_argument("--assignments", type=Path, required=True)
    verify_study.add_argument("--earnings-surprises", type=Path, required=True)
    verify_study.set_defaults(handler=_verify_study)

    verify_artifacts = subparsers.add_parser(
        "verify-artifacts",
        help="verify every output hash in a completed experiment manifest",
    )
    verify_artifacts.add_argument("--manifest", type=Path, required=True)
    verify_artifacts.set_defaults(handler=_verify_artifacts)

    register = subparsers.add_parser(
        "register-experiment",
        help="verify and append a completed experiment to a SQLite registry",
    )
    register.add_argument("--database", type=Path, required=True)
    register.add_argument("--manifest", type=Path, required=True)
    register.set_defaults(handler=_register_experiment)

    list_registered = subparsers.add_parser(
        "list-experiments",
        help="list registered experiments with an optional exact workflow filter",
    )
    list_registered.add_argument("--database", type=Path, required=True)
    list_registered.add_argument("--workflow")
    list_registered.set_defaults(handler=_list_experiments)

    audit_registry = subparsers.add_parser(
        "audit-experiment-registry",
        help="re-verify registered manifests, artifacts, and SQL rows",
    )
    audit_registry.add_argument("--database", type=Path, required=True)
    audit_registry.set_defaults(handler=_audit_registry)

    baselines = subparsers.add_parser(
        "run-baselines", help="evaluate prior, surprise, lexicon, and TF-IDF baselines"
    )
    baselines.add_argument("--build-dir", type=Path, required=True)
    baselines.add_argument("--assignments", type=Path, required=True)
    baselines.add_argument("--output-dir", type=Path, required=True)
    baselines.add_argument("--earnings-surprises", type=Path)
    baselines.add_argument("--study-lock", type=Path)
    baselines.add_argument("--min-document-frequency", type=int, default=2)
    baselines.add_argument("--maximum-tfidf-features", type=int, default=20_000)
    baselines.add_argument("--bootstrap-resamples", type=int, default=500)
    baselines.add_argument("--random-seed", type=int, default=0)
    baselines.set_defaults(handler=_run_baselines)

    finbert = subparsers.add_parser(
        "extract-finbert-features",
        help="extract content-addressed event features with a pinned frozen FinBERT model",
    )
    finbert.add_argument("--build-dir", type=Path, required=True)
    finbert.add_argument("--output-root", type=Path, required=True)
    finbert.add_argument("--model-id", default="ProsusAI/finbert")
    finbert.add_argument(
        "--model-revision", default="f210365adea9d5d19ff6a99f8658d1d94f58f584"
    )
    finbert.add_argument("--maximum-length", type=int, default=512)
    finbert.add_argument("--stride", type=int, default=64)
    finbert.add_argument("--batch-size", type=int, default=8)
    finbert.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    finbert.add_argument("--local-files-only", action="store_true")
    finbert.set_defaults(handler=_extract_finbert_features)

    event_model = subparsers.add_parser(
        "run-event-model",
        help="train and evaluate a small event classifier on frozen text features",
    )
    event_model.add_argument("--build-dir", type=Path, required=True)
    event_model.add_argument("--assignments", type=Path, required=True)
    event_model.add_argument("--feature-dir", type=Path, required=True)
    event_model.add_argument("--output-dir", type=Path, required=True)
    event_model.add_argument("--hidden-dimension", type=int, default=128)
    event_model.add_argument("--dropout", type=float, default=0.1)
    event_model.add_argument("--learning-rate", type=float, default=1e-3)
    event_model.add_argument("--weight-decay", type=float, default=1e-4)
    event_model.add_argument("--batch-size", type=int, default=64)
    event_model.add_argument("--maximum-epochs", type=int, default=50)
    event_model.add_argument("--patience", type=int, default=7)
    event_model.add_argument("--minimum-improvement", type=float, default=1e-5)
    event_model.add_argument("--bootstrap-resamples", type=int, default=500)
    event_model.add_argument("--random-seed", type=int, default=0)
    event_model.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    event_model.set_defaults(handler=_run_event_model)

    walk_forward = subparsers.add_parser(
        "run-walk-forward",
        help="run explicit expanding-window feature ablations and error analysis",
    )
    walk_forward.add_argument("--build-dir", type=Path, required=True)
    walk_forward.add_argument("--feature-dir", type=Path, required=True)
    walk_forward.add_argument("--plan", type=Path, required=True)
    walk_forward.add_argument("--output-dir", type=Path, required=True)
    walk_forward.add_argument(
        "--feature-views",
        nargs="+",
        choices=(
            "full",
            "embedding_only",
            "sentiment_only",
            "embedding_sentiment",
            "length_only",
        ),
        default=(
            "full",
            "embedding_only",
            "sentiment_only",
            "embedding_sentiment",
            "length_only",
        ),
    )
    walk_forward.add_argument("--hidden-dimension", type=int, default=128)
    walk_forward.add_argument("--dropout", type=float, default=0.1)
    walk_forward.add_argument("--learning-rate", type=float, default=1e-3)
    walk_forward.add_argument("--weight-decay", type=float, default=1e-4)
    walk_forward.add_argument("--batch-size", type=int, default=64)
    walk_forward.add_argument("--maximum-epochs", type=int, default=50)
    walk_forward.add_argument("--patience", type=int, default=7)
    walk_forward.add_argument("--minimum-improvement", type=float, default=1e-5)
    walk_forward.add_argument("--bootstrap-resamples", type=int, default=500)
    walk_forward.add_argument("--random-seed", type=int, default=0)
    walk_forward.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    walk_forward.add_argument("--minimum-slice-size", type=int, default=5)
    walk_forward.add_argument("--high-confidence-threshold", type=float, default=0.8)
    walk_forward.add_argument("--maximum-error-records", type=int, default=25)
    walk_forward.set_defaults(handler=_run_walk_forward)

    simulation = subparsers.add_parser(
        "run-simulation",
        help="run a gated proxy-cost simulation over frozen out-of-fold predictions",
    )
    simulation.add_argument("--build-dir", type=Path, required=True)
    simulation.add_argument("--predictions", type=Path, required=True)
    simulation.add_argument("--feature-view", default="full")
    simulation.add_argument("--output-dir", type=Path, required=True)
    simulation.add_argument("--initial-capital", type=float, default=1_000_000.0)
    simulation.add_argument("--position-fraction", type=float, default=0.05)
    simulation.add_argument("--maximum-concurrent-positions", type=int, default=10)
    simulation.add_argument("--minimum-confidence", type=float, default=0.55)
    simulation.add_argument("--round-trip-spread-bps", type=float, default=8.0)
    simulation.add_argument("--round-trip-slippage-bps", type=float, default=4.0)
    simulation.add_argument("--round-trip-fees-bps", type=float, default=1.0)
    simulation.add_argument("--latency-penalty-bps", type=float, default=2.0)
    simulation.add_argument("--acknowledge-proxy-execution", action="store_true")
    simulation.set_defaults(handler=_run_simulation)

    benchmark = subparsers.add_parser(
        "benchmark-inference",
        help="benchmark reference and batched inference with numerical parity checks",
    )
    benchmark.add_argument("--build-dir", type=Path, required=True)
    benchmark.add_argument("--output", type=Path, required=True)
    benchmark.add_argument("--maximum-documents", type=int, default=32)
    benchmark.add_argument("--synthetic-text-repetitions", type=int, default=1)
    benchmark.add_argument("--warmup-runs", type=int, default=2)
    benchmark.add_argument("--measured-runs", type=int, default=7)
    benchmark.add_argument("--model-id", default="ProsusAI/finbert")
    benchmark.add_argument(
        "--model-revision", default="f210365adea9d5d19ff6a99f8658d1d94f58f584"
    )
    benchmark.add_argument("--maximum-length", type=int, default=512)
    benchmark.add_argument("--stride", type=int, default=64)
    benchmark.add_argument("--batch-size", type=int, default=8)
    benchmark.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    benchmark.add_argument("--local-files-only", action="store_true")
    benchmark.add_argument("--model-dir", type=Path)
    benchmark.add_argument("--feature-dir", type=Path)
    benchmark.add_argument("--event-batch-size", type=int, default=256)
    benchmark.set_defaults(handler=_benchmark_inference)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        return args.handler(args)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        LOGGER.error("%s", exc)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
