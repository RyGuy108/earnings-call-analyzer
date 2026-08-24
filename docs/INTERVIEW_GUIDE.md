# Interview guide

## One-minute overview

This project tests whether earnings-call language adds out-of-sample information about the next
eligible session's market-adjusted direction. Its main contribution is research infrastructure:
point-in-time availability rules, deterministic data lineage, purged walk-forward evaluation,
frozen transformer features, validation-only calibration, study/output integrity locks, temporal-
shift and calibration diagnostics, an append-only experiment registry, and a simulator that cannot
authorize an economic claim while execution inputs are only proxies.

## Design decisions to explain

- **Availability before labels:** the domain layer selects the first tradable open only after the
  transcript became available, and records the label interval explicitly.
- **Event-level rows:** transcript chunks never become independent samples; they are aggregated back
  to one event to prevent split leakage and overweighting long calls.
- **Frozen representation first:** a pinned FinBERT checkpoint makes features cacheable and lets the
  event classifier remain small, inspectable, and cheap to retrain within every fold.
- **Strict experiment boundaries:** preprocessing fits on train, early stopping and calibration use
  validation, and test labels are used only for final fold metrics.
- **Claims are gated:** daily-bar costs are disclosed proxies, so the simulator always marks economic
  claims ineligible until quote/fill evidence exists.
- **Profile-driven optimization:** profiling identified transformer forwards as the bottleneck;
  cross-document chunk batching reduced calls while parity tests protected semantics.
- **Provider isolation:** network clients produce immutable raw artifacts with request fingerprints;
  provider code never constructs labels or silently normalizes research data.
- **Point-in-time controls:** security identity and earnings surprise each carry their own availability
  time, preventing retrospective reference data from entering an earlier event.
- **Incremental-value comparison:** text-plus-surprise and surprise-only predictions are compared on
  identical test events using paired company resamples, so the uncertainty applies to the difference.
- **Generalization honesty:** seen- and unseen-company test slices are distinct, and missing cold-start
  coverage is reported as unassessable rather than hidden inside an aggregate metric.
- **Reproducible study boundary:** a self-hashed study record verifies exact data and configuration
  before fitting, while clearly stating it is not external preregistration proof.
- **Operational drift visibility:** numeric bins come from training only; quarter, label, and company
  shifts remain diagnostics and are structurally excluded from tuning.
- **Verifiable handoff:** experiment manifests are written last and let another engineer detect any
  missing or changed report, prediction, analysis, checkpoint, or trade file.
- **SQL lineage instead of a service dependency:** verified manifests are normalized into strict
  SQLite tables with bound queries, transactional registration, append-only triggers, and re-audits.
- **Dependence sensitivity:** company clustering is primary; calendar-quarter clustering separately
  checks common-time shocks and fails honestly when the test span is too short.
- **Calibration is not accuracy:** fixed reliability bins expose whether predicted probabilities
  match outcome frequencies without refitting on final evaluation outcomes.

## Questions to expect

**Why market-adjusted open-to-close labels?** They remove part of the broad market move while keeping
a timestamped, reproducible target. They do not remove sector exposure or intraday confounders.

**What can still leak?** Vendor revisions, incorrect availability timestamps, point-in-time identity
errors, corporate actions, and tuning after viewing test results. The manifests and split policy
make these auditable; licensed real-data audits are still required.

**Why not fine-tune the transformer?** Frozen features establish a lower-complexity baseline first.
Fine-tuning adds leakage surfaces, compute cost, and variance that are not justified before a larger
audited corpus demonstrates signal.

**Why use two cluster definitions?** Repeated issuer events create company dependence, while market
regimes create calendar-time dependence. The project reports company clustering as primary and time
clustering as a separate sensitivity; it does not mislabel the two reports as a multiway estimator.

**What would you build next?** Licensed point-in-time provider adapters, a frozen externally archived
study plan, a powered cold-start interval, and quote-based execution evidence.

## Honest résumé bullets

Use these only with the workload qualifiers intact:

- Built a deterministic earnings-call NLP research pipeline with exchange-calendar alignment,
  content-addressed artifacts, a verified SQLite experiment registry, purged walk-forward evaluation,
  frozen FinBERT features, and 78 tests.
- Profiled and redesigned CPU FinBERT extraction to batch chunks across documents, reducing model
  calls from 30 to 4 and median latency from 833.6 ms to 136.4 ms (6.11×) on a 30-document synthetic
  short-text benchmark while preserving embeddings and sentiment within numerical tolerances.
- Implemented expanding-window ablations, company-clustered uncertainty, text-free error slices,
  and an execution simulator that explicitly blocks profitability claims when costs are proxy-based.

Do not claim predictive alpha or profitability: the checked-in evidence is synthetic.
