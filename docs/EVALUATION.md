# Evaluation and simulation

## Classical controls

The historical prior, earnings-surprise control, lexicon logistic model, TF-IDF logistic model, and
combined TF-IDF-plus-surprise model share the same chronological assignments. The surprise control
is optional but, when enabled, requires one timely record per event and a single documented
standardization definition. All vocabularies, scalers, and classifiers fit on train; sigmoid
calibration fits on validation. Test data is never used to choose or calibrate these models.

The primary incremental-text diagnostic compares the combined model against surprise-only. It
reports candidate-minus-reference changes in log loss and Brier score, with both models evaluated on
the same company-cluster bootstrap draw. Negative values favor the combined model. The interval is a
paired uncertainty diagnostic, not an automatic research claim; the dataset, comparison, and test
policy must be frozen before real-data interpretation.

Every baseline also reports seen-company and unseen-company test slices. A company is seen only if
its stable company ID appeared in training. If no unseen company reaches the test set, the report
marks entity generalization as `not_assessable_no_unseen_test_companies` rather than reusing the full
test result.

## Study lock and temporal shift

`freeze-study` records exact dataset, control, split, model-configuration, comparison, and primary-
metric hashes. `run-baselines --study-lock ...` verifies those bytes and settings before model fitting.
The lock is internal governance, not proof of external preregistration, and never enables an automated
research claim.

Baseline output also compares validation and test with training. Numeric PSI bins for transcript
length and availability lag are learned only from training. Fiscal-quarter mix, direction balance,
and unseen-company exposure are reported separately. These values describe deployment risk and data
coverage; the report forbids using them for model selection, calibration, or threshold tuning.

Every model result includes a complete ten-bin fixed-width reliability table, expected calibration
error, maximum calibration error, and the difference between mean predicted probability and the
observed positive rate. Empty bins remain explicit. These are final-set diagnostics; fitting another
calibrator to the same outcomes is prohibited.

Company-clustered intervals remain primary because repeat calls from one issuer are not independent.
As a secondary sensitivity, the report resamples UTC calendar quarters to expose dependence on common
market regimes. The same alternative clustering is applied to the paired combined-versus-surprise
loss difference. If the interval contains fewer than two calendar quarters, the report marks the
analysis unassessable rather than presenting a meaningless confidence interval. This is not a
two-way clustered estimator; it is a separate robustness view.

Baseline, event-model, walk-forward, and simulation commands write a hash manifest after all their
listed outputs. `verify-artifacts` checks the manifest body, safe relative paths, and current artifact
bytes. A valid manifest proves internal consistency, not empirical validity.

`register-experiment` accepts only a currently valid manifest and stores normalized experiment,
artifact, and input rows in SQLite. Identical registration is a no-op; conflicting provenance fails.
Application-level triggers reject updates/deletes. `audit-experiment-registry` later re-verifies each
manifest, artifact, and normalized row. The registry improves traceability but does not prove that a
researcher registered every attempted experiment.

## Walk-forward contract

A plan is a versioned JSON file containing at least two explicit validation/test intervals. Test
intervals must be ordered and non-overlapping. Training expands over all earlier eligible events;
labels touching the validation/test embargo are purged. The example in
`configs/walk_forward.example.json` is illustrative and must be replaced before real evaluation.

For every fold and feature view, the command creates a new training-only standardizer, model,
validation early-stopping decision, and validation sigmoid calibrator. Test predictions from
different folds are then combined once per event. Company-clustered intervals are computed over
these out-of-fold records.

The supported views are:

| View | Inputs |
| --- | --- |
| `full` | Frozen embedding, sentiment probabilities, and length controls |
| `embedding_only` | Frozen embedding |
| `sentiment_only` | Negative, neutral, and positive probabilities |
| `embedding_sentiment` | Frozen embedding and sentiment probabilities |
| `length_only` | Log token and chunk counts |

Ablation deltas are reported as reduced-view log loss/Brier score minus the full model. These are
diagnostics, not proof that a component is useful; real conclusions require a frozen audited
dataset and appropriate uncertainty analysis.

The error report contains confidence-ranked mistakes and slices by availability year, fiscal
quarter, availability lag, token length, and chunk count. It deliberately excludes transcript text.

## Proxy simulation contract

The simulator consumes a saved out-of-fold prediction file and the labeled dataset. It cannot
import training or feature-extraction code. A long signal represents long stock/short benchmark; a
short signal reverses the pair. For event `e`:

```text
gross_return(e) = signal_side(e) * abnormal_return(e)
net_return(e)   = gross_return(e) - disclosed_round_trip_cost_bps / 10,000
```

Positions begin at the recorded `label_started_at` and end at `label_ended_at`. Fixed-fraction
position sizing uses realized equity and rejects entries above the concurrent-position cap. The
report separately attributes spread, slippage, fees, and a latency penalty.

This remains a proxy because daily bars contain no quotes, queue position, or fills. The command
requires `--acknowledge-proxy-execution`, reports drawdown from realized exit equity only, and always
sets `economic_claim_allowed` to false. It is software validation until quote/fill assumptions can
be defended.

## Commands

```bash
earnings-call-analyzer audit-reference-data \
  --build-dir <dataset-build> \
  --security-master <security-master.jsonl> \
  --corporate-actions <corporate-actions.jsonl> \
  --output outputs/reference-audit.json

earnings-call-analyzer run-baselines \
  --build-dir <dataset-build> \
  --assignments <split-assignments.jsonl> \
  --earnings-surprises <earnings-surprises.jsonl> \
  --study-lock <study-lock.json> \
  --output-dir outputs/baselines

earnings-call-analyzer verify-artifacts \
  --manifest outputs/baselines/baseline_manifest.json

earnings-call-analyzer register-experiment \
  --database outputs/experiments.sqlite3 \
  --manifest outputs/baselines/baseline_manifest.json

earnings-call-analyzer audit-experiment-registry \
  --database outputs/experiments.sqlite3

earnings-call-analyzer run-walk-forward \
  --build-dir <dataset-build> \
  --feature-dir <frozen-feature-directory> \
  --plan configs/walk_forward.example.json \
  --output-dir outputs/walk-forward

earnings-call-analyzer run-simulation \
  --build-dir <dataset-build> \
  --predictions outputs/walk-forward/out_of_fold_predictions.jsonl \
  --feature-view full \
  --acknowledge-proxy-execution \
  --output-dir outputs/simulation
```
