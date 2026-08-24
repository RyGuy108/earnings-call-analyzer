# Interview guide

## One-minute overview

This project tests whether earnings-call language adds out-of-sample information about the next
eligible session's market-adjusted direction. Its main contribution is research infrastructure:
point-in-time availability rules, deterministic data lineage, purged walk-forward evaluation,
frozen transformer features, validation-only calibration, slice diagnostics, and a simulator that
cannot authorize an economic claim while execution inputs are only proxies.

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

## Questions to expect

**Why market-adjusted open-to-close labels?** They remove part of the broad market move while keeping
a timestamped, reproducible target. They do not remove sector exposure or intraday confounders.

**What can still leak?** Vendor revisions, incorrect availability timestamps, point-in-time identity
errors, corporate actions, and tuning after viewing test results. The manifests and split policy
make these auditable; licensed real-data audits are still required.

**Why not fine-tune the transformer?** Frozen features establish a lower-complexity baseline first.
Fine-tuning adds leakage surfaces, compute cost, and variance that are not justified before a larger
audited corpus demonstrates signal.

**What would you build next?** A licensed point-in-time transcript adapter, security-master and
corporate-action integration, an earnings-surprise control, and quote-based execution evidence.

## Honest résumé bullets

Use these only with the workload qualifiers intact:

- Built a deterministic earnings-call NLP research pipeline with exchange-calendar alignment,
  content-addressed artifacts, purged walk-forward evaluation, frozen FinBERT features, and 59 tests.
- Profiled and redesigned CPU FinBERT extraction to batch chunks across documents, reducing model
  calls from 30 to 4 and median latency from 833.6 ms to 136.4 ms (6.11×) on a 30-document synthetic
  short-text benchmark while preserving embeddings and sentiment within numerical tolerances.
- Implemented expanding-window ablations, company-clustered uncertainty, text-free error slices,
  and an execution simulator that explicitly blocks profitability claims when costs are proxy-based.

Do not claim predictive alpha or profitability: the checked-in evidence is synthetic.
