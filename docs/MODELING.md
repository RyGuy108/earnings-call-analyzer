# Modeling contract

## Frozen text representation

The default encoder is `ProsusAI/finbert` at the immutable commit recorded by the CLI. It runs in
evaluation/inference mode and every parameter has gradients disabled. PyTorch and Transformers are
optional dependencies so the data pipeline and classical baselines do not inherit the model stack.

Each filing or transcript is tokenized once without special tokens. Content is placed into overlapping
windows after reserving room for model-specific special tokens. The default maximum length is 512
tokens with a 64-token overlap. Chunk embeddings use the first token of the final hidden layer;
sentiment outputs are reordered to `negative, neutral, positive`. Both are averaged with weights
that count each content token once, so overlap is not double-counted. The result is one row per
event, never one training example per chunk.

Feature extraction batches chunks across document boundaries, then scatters outputs back to their
own event accumulators. This preserves the reference aggregation while reducing model-forward
overhead for collections of short documents. A parity-gated benchmark covers the reference and
batched paths; measured performance and workload limitations are documented in `BENCHMARKS.md`.

## Feature artifacts

The feature key hashes:

- event IDs and UTF-8 text hashes;
- model repository and immutable revision;
- chunking, pooling, aggregation, device, and library versions;
- source dataset hashes.

Embeddings, sentiment probabilities, token counts, and chunk counts are stored as non-pickle NumPy
arrays. Every file is hashed and verified on load. A matching key reuses the existing artifact
without running inference again.

## Event model

The downstream model concatenates the frozen embedding, three sentiment probabilities, and
log-transformed token/chunk counts. A standardizer is fit on the training interval only. A small
GELU MLP is optimized with `BCEWithLogitsLoss`; early stopping selects the lowest validation loss.
The validation interval also fits the sigmoid calibrator. Test labels are accessed only for final
metrics and clustered uncertainty estimates.

Weights are saved with SafeTensors rather than pickle. The model manifest hashes the checkpoint and
preprocessing arrays and records the training configuration, validation-fitted calibration, and
input provenance.

## Current evidence and limits

Unit tests cover window boundaries, cache reuse, corruption detection, train-only preprocessing,
temporal model selection, and checkpoint round trips. The real SEC pilot establishes document
coverage only. It does not establish predictive value, economic value, or improvement over the
classical baselines because authorized real price labels have not been supplied.
