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

## Remaining evidence gates

- Select and audit licensed point-in-time transcript and market-data providers.
- Implement the selected providers behind the checked interfaces.
- Freeze a real-data evaluation plan before final test use.
- Replace execution proxies with quote/fill evidence before any economic claim.
