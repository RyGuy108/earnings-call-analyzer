# Architecture

## Design principles

1. Timing correctness is part of the domain model, not a notebook convention.
2. Raw provider bytes are immutable and content-addressed.
3. Normalization and labeling are deterministic functions of versioned inputs.
4. Transcript text, labels, modeling, and economic simulation remain separate.
5. Provider-specific code stops at an adapter boundary.
6. Optimization begins only after profiling a correct reference pipeline.

## Current pipeline

```text
provider client ── request fingerprint ── immutable raw artifact + provenance sidecar
                                              │
                                    strict contract parsers
                                              │
             ┌────────────────────────────────┼───────────────────────────┐
             ▼                                ▼                           ▼
 transcript JSONL                       market-bar CSV         security master + actions
             │                                │                           │
             └──── normalized text ── eligible-session labels      coverage audit
                                      │                                  │
                                      └──────── real-data evidence gate ─┘
                                                       │
                                               grouped + purged splits
                                                       │
               ┌───────────────────────┬───────────────┼──────────────────┐
               ▼                       ▼               ▼                  ▼
       historical prior         lexicon logit    TF-IDF logit    frozen FinBERT
               ▲                                      │              │
 timely earnings surprise ── surprise logit ── TF-IDF + surprise    event-level features
                                                                     │
                                                             small PyTorch MLP
               └──────────────────────────────┬──────────────────────┘
                                              ▼
                                validation-only calibration
                                              │
                               predictions + uncertainty intervals
                                              │
                         train-referenced shift diagnostics
                                              │
                              ┌───────────────┴────────────────┐
                              ▼                                ▼
                       slice/error analysis          gated proxy-cost simulation
                              └───────────────┬────────────────┘
                                              ▼
                                  verified output manifests
                                              │
                                              ▼
                                 append-only SQLite registry
```

Synthetic fixtures exercise the same contracts expected of future provider adapters. Their outputs
verify software behavior only and are not reported as empirical evidence.

## Module responsibilities

| Module | Responsibility |
| --- | --- |
| `domain.py` | Immutable domain records and invariants |
| `calendar.py` | Authoritative exchange sessions, holidays, and early closes |
| `transcripts.py` | JSONL parsing and transcript normalization |
| `market_data.py` | CSV parsing and unique market-bar index |
| `providers.py` | Vendor-neutral requests and immutable raw-response staging |
| `commercial_providers.py` | Injected HTTP boundary and strict Quartr/Intrinio page contracts |
| `affordable_providers.py` | Strict Alpaca bars and accession-linked SEC filing/fact contracts |
| `affordable_pilot.py` | Offline-only fallback governance and source-semantics gates |
| `reference_data.py` | Effective/known-time security resolution and action coverage audits |
| `controls.py` | Strict, event-aligned, availability-checked non-text controls |
| `fundamental_controls.py` | Amendment-aware SEC controls kept distinct from analyst surprise |
| `labels.py` | Point-in-time session selection and reference label calculation |
| `dataset.py` | Checked transcript/label joins and research coverage audits |
| `splits.py` | Explicit chronological boundaries, grouping, embargoes, and purging |
| `features.py` | Interpretable reference financial-language features |
| `baselines.py` | Prior, surprise, lexicon-logistic, and TF-IDF-logistic experiments |
| `evaluation.py` | Metrics, paired cluster comparisons, and entity-generalization slices |
| `shift.py` | Train-referenced numeric, categorical, and company-novelty drift diagnostics |
| `study.py` | Self-hashed study locks and pre-fit input/configuration verification |
| `artifacts.py` | Experiment completion manifests and artifact-integrity verification |
| `registry.py` | Normalized append-only SQLite catalog and full lineage re-auditing |
| `ml/chunking.py` | Deterministic overlapping token windows and aggregation weights |
| `ml/finbert.py` | Pinned, inference-only FinBERT adapter |
| `ml/feature_store.py` | Content-addressed frozen arrays and integrity checks |
| `ml/model.py` | Train-only standardization, small PyTorch MLP, and safe checkpoints |
| `ml/experiment.py` | Temporal model fitting, validation calibration, and test reporting |
| `ml/walk_forward.py` | Explicit expanding folds, ablations, and out-of-fold aggregation |
| `error_analysis.py` | Text-free confidence errors and deterministic slice summaries |
| `simulation.py` | Frozen-prediction proxy costs, overlapping positions, and risk limits |
| `benchmarking.py` | Alternating before/after latency measurement and numerical parity gates |
| `storage.py` | Hashing, atomic deterministic writes, and raw artifact archival |
| `pipeline.py` | Orchestration, rejection audit, and manifest creation |
| `cli.py` | Reproducible command-line entry point and logging boundary |

## Boundary rules

A model does not choose price bars or split dates. Vectorizers and neural preprocessing fit on
training data only; model selection and probability calibration use validation data only; and the
test set is used only for final metrics. FinBERT is frozen during feature extraction, and all chunks
from an event remain in one event-level row. A future simulator must consume frozen predictions
rather than import training code. The current simulator uses disclosed basis-point proxies and is
structurally unable to authorize an economic claim.

Provider adapters return raw bytes rather than domain objects. Security identity is resolved by both
effective time and known time. Optional earnings surprises must cover every event and precede its
feature cutoff; their scaler and classifier are fit on training data only.

SEC filing controls are a separate type with no analyst-estimate field. They retain accepted and
conservative available timestamps, reject late filings, and require one common metric definition for
the complete comparison sample. They are never silently routed into the earnings-surprise baseline.

The commercial boundary has no implicit network transport. It accepts an injected transport, applies
bounded retry and pagination rules, and retains the exact successful page bytes with credential-free
request provenance. Those bytes must be staged immutably before normalized records are accepted.
Required vendor fields are type-checked while unknown additive fields are tolerated. Intrinio's
reported earnings date, time, and release code are not treated as proof of when a surprise record was
available; that cutoff still requires a separately documented point-in-time policy.

Incremental text evaluation compares a combined text-plus-surprise model against surprise-only using
the same company resamples for both losses. Generalization diagnostics separate test events from
companies observed during training and genuinely unseen companies; an empty unseen slice is reported
as unassessable.

A study lock freezes exact inputs and baseline choices before a locked fit, but explicitly does not
claim to prove when or by whom it was created. Shift bins come only from training; validation/test
shift measurements are descriptive and cannot be used for model selection, calibration, or threshold
tuning. Each experiment writes its output manifest last, making the manifest a completion marker whose
listed hashes can be checked independently. Only verified manifests enter the SQLite registry. Registry
tables normalize experiment, artifact, and input hashes; triggers block updates and deletes through the
application database, and a later audit rechecks both SQL rows and current files.

Fixed probability bins are declared in code before evaluation outcomes are summarized. Reliability
tables are descriptive and never refit a calibrator on the same evaluation set. Company clustering
remains the primary uncertainty design; UTC calendar-quarter clustering is an alternative sensitivity
to common-time shocks and is withheld when fewer than two time clusters are present.

## Failure model

- Schema violations fail fast with the record and field identified.
- Duplicate event IDs and duplicate market keys fail the build.
- Missing eligible prices reject an individual event and appear in the audit.
- Files are written to a temporary sibling and atomically replaced after success.
- Existing content-addressed raw artifacts are verified before reuse.
- Retryable provider failures are bounded; cursor loops, duplicate records, and cross-page identity
  changes fail ingestion.
- Study execution fails before fitting if a locked input or baseline setting differs.
- Experiment verification fails on manifest tampering, missing outputs, path traversal, or changed
  artifact bytes.
- Registry registration fails before database creation if artifact verification fails; later mutation
  attempts fail through append-only triggers.
- Secrets are accepted only through future environment/configuration boundaries and never written to
  manifests or source URIs.

## Reproducibility

Canonical JSON uses sorted keys, stable separators, UTF-8, and one trailing newline per record.
Inputs and outputs are SHA-256 hashed. Deterministic manifests exclude the wall clock. Given the same
pipeline version, configuration, and source bytes, the build products are byte-for-byte identical.
Benchmark reports additionally record the runtime environment and latency distribution; these are
expected to vary by machine.
