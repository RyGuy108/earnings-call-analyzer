# Milestones

## Phase 0 — charter and feasibility

- [x] Freeze the primary research question and label.
- [x] Define the transcript, market-bar, label, and manifest contracts.
- [x] Document leakage controls and explicit non-goals.
- [x] Identify transcript and price-source audit requirements.
- [ ] Select a licensed real transcript source after a pilot.
- [ ] Select a market-data source after an adjustment and coverage audit.

## Phase 1 — small correct vertical slice

- [x] Create an isolated Python project.
- [x] Add synthetic, redistributable fixtures.
- [x] Parse and validate transcript and price inputs.
- [x] Align an event to the first legally eligible session open.
- [x] Build deterministic labeled-event output through a CLI.
- [x] Unit-test domain validation, timing boundaries, and label calculations.

## Phase 2 — production-shaped ingestion

- [x] Archive exact source bytes under content hashes.
- [x] Normalize transcript records deterministically.
- [x] Detect duplicate events and market bars.
- [x] Emit hashes, counts, and rejection reasons in a build manifest.
- [x] Use atomic writes and verify existing content-addressed artifacts.
- [x] Test build idempotency and failure behavior.
- [x] Define request fingerprints and immutable raw-artifact staging for provider clients.
- [ ] Implement a real provider adapter after source selection.

## Phase 3 — full point-in-time dataset engine

- [x] Integrate an exchange calendar rather than relying on supplied session timestamps.
- [x] Audit stable company identifiers, ticker changes, and ticker/company collisions.
- [x] Implement effective-time and known-time security-master resolution.
- [x] Validate corporate-action identity and adjustment responsibility without changing prices.
- [ ] Add a point-in-time corporate-action/security-master adapter for the selected provider.
- [x] Add chronological, grouped, embargoed, and purged split policies.
- [x] Produce coverage, latency, transcript-length, and identity audits.
- [x] Require explicit split boundaries and record them in a deterministic manifest.
- [ ] Run the audit on licensed real data and freeze the final calendar intervals.

## Phase 4 — classical baselines

- [x] Historical market-prior baseline.
- [x] Earnings-surprise/non-text control model.
- [x] Transparent reference financial-lexicon features and logistic regression.
- [x] TF-IDF plus regularized logistic regression.
- [x] Validation-only sigmoid calibration and company-clustered uncertainty estimates.
- [ ] Replace or benchmark the reference lexicon with a licensed, versioned research dictionary.

## Phase 5 — frozen transformer features and event model

- [x] Pin the FinBERT repository to an immutable model commit.
- [x] Chunk long transcripts deterministically without splitting events across folds.
- [x] Aggregate chunk embeddings and sentiment probabilities into event-level features.
- [x] Store features under a content-derived key with artifact integrity checks.
- [x] Train a small PyTorch MLP with train-only preprocessing and validation early stopping.
- [x] Calibrate on validation only and persist a non-pickle model checkpoint.
- [ ] Run the frozen pipeline on licensed audited data and freeze hyperparameters before test use.

## Phase 6 — ablations, walk-forward evaluation, and error analysis

- [x] Define explicit, non-overlapping expanding-window fold plans.
- [x] Refit preprocessing, model selection, and calibration inside every fold.
- [x] Compare full, embedding, sentiment, embedding-plus-sentiment, and length views.
- [x] Aggregate unique out-of-fold predictions with clustered uncertainty.
- [x] Produce deterministic slice diagnostics without copying transcript text.
- [ ] Freeze the fold plan and ablation set on licensed audited data before final evaluation.

## Phase 7 — gated economic simulation

- [x] Record the exact eligible open as `label_started_at`.
- [x] Consume frozen out-of-fold predictions without importing training code.
- [x] Model confidence filtering, overlapping events, capital allocation, and position caps.
- [x] Attribute explicit spread, slippage, fee, and latency proxy costs.
- [x] Mark proxy-bar results as ineligible for an economic claim.
- [ ] Replace cost proxies with defensible quote/fill evidence before economic evaluation.

## Phase 8 — profiling and benchmarked inference optimization

- [x] Profile the correct frozen-feature reference path before changing it.
- [x] Batch FinBERT chunks across documents without changing event aggregation.
- [x] Gate optimized output with embedding, sentiment, token, and chunk parity checks.
- [x] Alternate measured strategies and record latency distributions and runtime metadata.
- [x] Benchmark both short-document and expanded long-text synthetic workloads.
- [ ] Re-run on a representative licensed transcript corpus and production target hardware.

## Phase 9 — portfolio documentation and interview presentation

- [x] Keep the README concise and separate detailed engineering documentation.
- [x] Document architecture, benchmark methodology, limitations, and reproduction steps.
- [x] Add an interview narrative with design tradeoffs and likely questions.
- [x] Write résumé bullets limited to measured engineering outcomes.
- [ ] Publish only after confirming repository ownership, license, and real-data exclusions.

## Phase 10 — provider onboarding boundary

- [x] Define immutable provider requests with an explicit historical `as_of` cutoff.
- [x] Verify returned request fingerprints before accepting bytes.
- [x] Content-address raw responses and persist credential-free provenance.
- [x] Test idempotency, mismatch rejection, and secret rejection.
- [ ] Select, license, and implement a concrete transcript and market-data provider.

## Phase 11 — point-in-time reference data

- [x] Define versioned security-master and corporate-action schemas.
- [x] Resolve securities using both effective time and record availability time.
- [x] Reject ticker mismatches, ambiguous intervals, and out-of-scope securities.
- [x] Add a hashed CLI coverage report and explicit no-double-adjustment policy.
- [ ] Validate provider delisting, ticker-history, and adjustment completeness on real data.

## Phase 12 — non-text event control

- [x] Define a strict, availability-timestamped earnings-surprise schema.
- [x] Require complete event coverage and one documented surprise definition.
- [x] Fit scaling/classification on train and probability calibration on validation.
- [x] Report the control independently from text models.
- [ ] Evaluate incremental text value on the frozen licensed dataset.

## Phase 13 — incremental text-value comparison

- [x] Add a nested TF-IDF-plus-surprise model with training-only feature fitting.
- [x] Calibrate surprise-only and combined probabilities on validation only.
- [x] Compare aligned test losses with paired company-cluster resampling.
- [x] Define the loss direction explicitly and gate interpretation on licensed frozen data.
- [ ] Execute the frozen comparison on the selected real dataset exactly once.

## Phase 14 — entity-generalization diagnostics

- [x] Define company familiarity using stable IDs observed in training.
- [x] Report every model separately for seen-company and unseen-company test events.
- [x] Record company/event coverage for both slices.
- [x] Mark an empty unseen-company slice as unassessable.
- [ ] Design a sufficiently powered cold-start company interval on real data.

## Phase 15 — continuous integration and release checks

- [x] Add read-only GitHub Actions permissions and concurrency cancellation.
- [x] Test core compatibility on Python 3.11, 3.12, 3.13, and 3.14.
- [x] Run the complete optional PyTorch/Transformers test stack separately.
- [x] Gate wheel and source-distribution builds on successful tests.
- [ ] Push the workflow and verify the first remote run succeeds.

## Phase 16 — deterministic study governance

- [x] Freeze the dataset build, split assignments, control definition, model configuration, and
  primary comparison in a self-hashed study lock.
- [x] Verify exact input bytes and configuration before fitting a locked baseline study.
- [x] Record that an internal lock is not external preregistration proof.
- [ ] Create the real-data lock before inspecting the licensed test interval.

## Phase 17 — experiment artifact integrity

- [x] Write a completion manifest only after each experiment output set is complete.
- [x] Hash reports, predictions, analyses, checkpoints, and simulation trades where applicable.
- [x] Reject manifest tampering, artifact corruption, missing files, and unsafe relative paths.
- [ ] Archive the final licensed-data manifest outside the working output directory.

## Phase 18 — temporal distribution-shift diagnostics

- [x] Measure transcript-length and availability-lag PSI using training-defined quantile bins.
- [x] Compare fiscal-quarter and label distributions with categorical total variation.
- [x] Report unseen-company exposure relative to training.
- [x] Mark all validation/test shift outputs as diagnostics that cannot drive model selection.
- [ ] Define any alert thresholds from domain evidence before the final licensed-data run.

## Phase 19 — append-only experiment registry

- [x] Verify a completed output manifest before creating or changing the registry.
- [x] Normalize experiment, artifact, and input lineage into strict SQLite tables.
- [x] Make registration idempotent and block row updates/deletes through database triggers.
- [x] Re-audit manifests, current artifact bytes, and registered SQL child rows.
- [ ] Back up the licensed-study registry and manifests to controlled immutable storage.

## Phase 20 — probability-calibration diagnostics

- [x] Validate binary outcomes and finite probability bounds centrally.
- [x] Emit complete fixed-width reliability tables for every evaluated model and slice.
- [x] Report expected/maximum calibration error and aggregate calibration bias.
- [x] Mark test-set calibration output as descriptive and ineligible for same-set recalibration.
- [ ] Predefine corpus-appropriate calibration bins before licensed evaluation.

## Phase 21 — calendar-time dependence sensitivity

- [x] Derive stable UTC calendar-quarter cluster keys from each label start.
- [x] Report calendar-clustered Brier and log-loss intervals for every baseline model.
- [x] Recompute the paired text-value loss difference under calendar-quarter resampling.
- [x] Keep company clustering primary and mark time clustering as secondary sensitivity analysis.
- [x] Report insufficient calendar coverage instead of returning a degenerate interval.
- [ ] Ensure the licensed test interval contains enough time clusters for a meaningful sensitivity.

## Remaining evidence gates

- Select and audit licensed point-in-time transcript and market-data providers.
- Implement the selected providers behind the checked interfaces.
- Freeze a real-data evaluation plan before final test use.
- Preserve the study lock and verified final output manifest outside the experiment directory.
- Preserve the append-only registry with the final manifests and predeclare calibration/time-cluster
  reporting choices.
- Replace execution proxies with quote/fill evidence before any economic claim.
