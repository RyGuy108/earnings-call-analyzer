# Evaluation and simulation

## Classical controls

The historical prior, earnings-surprise control, lexicon logistic model, and TF-IDF logistic model
share the same chronological assignments. The surprise control is optional but, when enabled,
requires one timely record per event and a single documented standardization definition. Its scaler
and classifier fit on train; sigmoid calibration fits on validation. It is reported separately from
text models so a text result can be compared with information already present in the earnings
announcement. Test data is never used to choose or calibrate these models.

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
  --output-dir outputs/baselines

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
