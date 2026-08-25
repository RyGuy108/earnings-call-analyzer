# Data Contract

The pipeline treats timestamps and provenance as correctness-critical data. A record that cannot
satisfy this contract is rejected or quarantined; it is never silently repaired.

## SEC filing event schema

The selected public source uses UTF-8 JSON Lines with one complete primary document per row.

| Field | Type | Required | Meaning |
| --- | --- | --- | --- |
| `schema_version` | string | yes | Exact filing-text schema version |
| `event_id` | string | yes | `sec:{CIK}:{accession}` |
| `company_id` | string | yes | Zero-padded ten-digit CIK |
| `ticker` | string | yes | Uppercase current sampled-market symbol |
| `fiscal_year` | integer | yes | Inline-XBRL `DocumentFiscalYearFocus` |
| `fiscal_quarter` | integer | yes | Q1–Q3 or annual report mapped to Q4 |
| `form_type` | string | yes | Exact `10-Q` or `10-K` in the pilot |
| `period_end` | date | yes | SEC submissions report date |
| `accepted_at` | timestamp | yes | EDGAR acceptance timestamp |
| `available_at` | timestamp | yes | Acceptance plus the declared 300-second buffer |
| `retrieved_at` | timestamp | yes | Time these exact bytes were retrieved |
| `source_uri` | string | yes | HTTPS SEC Archives primary-document URL |
| `revision` | string | yes | SHA-256 of exact primary-document bytes |
| `text` | string | yes | Normalized visible text, at least 5,000 characters |

Filing invariants require submissions and Inline-XBRL form metadata to agree, timestamps to satisfy
`accepted_at < available_at <= retrieved_at`, source URLs to remain on SEC Archives, and event IDs
plus company/fiscal periods to be unique. Scripts, styles, headers, and hidden facts are excluded from
visible text. Hidden DEI facts are extracted separately for validation. Rejections are recorded; no
form, year, or period is guessed.

## Transcript event schema (supported alternative)

The original interchange format remains available for legally licensed call data, but it is not the
selected public pilot source.

| Field | Type | Required | Meaning |
| --- | --- | --- | --- |
| `schema_version` | string | yes | Exact schema version, initially `1` |
| `event_id` | string | yes | Stable identifier for one company, fiscal period, and call revision |
| `company_id` | string | yes | Stable identifier independent of ticker changes; CIK is preferred for U.S. issuers |
| `ticker` | string | yes | Uppercase primary-market ticker as of the event |
| `fiscal_year` | integer | yes | Fiscal year discussed on the call |
| `fiscal_quarter` | integer | yes | Integer 1 through 4 |
| `call_started_at` | timestamp | yes | Timezone-aware call start |
| `call_ended_at` | timestamp | yes | Timezone-aware call end |
| `available_at` | timestamp | yes | Earliest defensible time the complete represented text was usable |
| `retrieved_at` | timestamp | yes | Time this exact revision was retrieved |
| `source` | string | yes | Vendor or publisher name |
| `source_uri` | string | yes | Source locator; secrets and API keys are forbidden |
| `license` | string | yes | License or internal usage-rights identifier |
| `revision` | string | yes | Vendor revision identifier or content hash |
| `segments` | array | yes | Ordered, non-empty speaker segments |

Every segment has:

| Field | Allowed values / rule |
| --- | --- |
| `speaker` | Non-empty display name or stable placeholder |
| `role` | `management`, `analyst`, `operator`, or `unknown` |
| `section` | `prepared_remarks`, `qa`, or `unknown` |
| `text` | Non-empty transcript text |

### Transcript invariants

- All timestamps are timezone-aware and normalized to UTC internally.
- `call_started_at <= call_ended_at <= available_at <= retrieved_at`.
- `event_id` is unique within a build.
- Tickers are uppercase; company identity must not rely on ticker alone.
- Segment order is semantically meaningful and must be preserved.
- The raw source byte stream is archived by SHA-256 before normalization.
- A revised transcript is a distinct source artifact and may not overwrite prior raw bytes.
- Full transcript text and credentials are not committed to Git unless redistribution is permitted.

## Market-bar schema

The first interchange format is UTF-8 CSV.

| Field | Type | Meaning |
| --- | --- | --- |
| `symbol` | string | Uppercase security or benchmark symbol |
| `session_date` | ISO date | Exchange session represented by the row |
| `open_at` | timestamp | Timezone-aware regular-session open |
| `close_at` | timestamp | Timezone-aware regular-session close |
| `adjusted_open` | positive float | Open adjusted on the same basis as `adjusted_close` |
| `adjusted_close` | positive float | Close adjusted on the same basis as `adjusted_open` |

### Market invariants

- `(symbol, session_date)` is unique.
- `open_at < close_at` and both timestamps agree with `session_date` in exchange-local time.
- Prices are finite and strictly positive.
- Open and close must use a consistent split/dividend adjustment convention.
- Missing bars are explicit. The pipeline does not forward-fill event prices.
- The stock and benchmark label bars must refer to the same session.

## Point-in-time label contract

The eligible session is the earliest stock session for which `open_at >= available_at`. This rule
means text available after a session opens cannot be traded at that session's open.

The benchmark must have a bar for the same session. If no eligible stock bar or matching benchmark
bar exists, the event is rejected from the labeled dataset with a machine-readable reason.

An authoritative exchange calendar determines the target session and validates regular-session open
and close timestamps, including holidays and early closes. The label record stores
`label_started_at` for the exact eligible open and `label_ended_at` for the close, so overlapping
positions can be detected and split logic can purge outcomes that cross later research intervals.

The labeled-event output contains identifiers, timestamps, `text_sha256`, returns, and the label.
Source text remains in exactly one normalized filing or transcript artifact and is joined by
`event_id`, so labels can be reviewed without copying text.

## Split contract

- The unit of splitting is `event_id`, never a segment or token chunk.
- Folds are ordered by `available_at`.
- Validation and test boundaries are explicit timezone-aware timestamps recorded in a manifest.
- Events whose labels overlap a later fold or its embargo are assigned `purged`.
- Training features, vocabularies, scalers, and calibrators are fit within the training fold.
- Label horizons overlapping a later fold are purged.
- A company's earlier events may appear in training for a later event, matching the real information
  set, but company/ticker memorization must be tested through ablation.
- The final test interval and primary metric are frozen before test evaluation.

## Artifact manifest

Every deterministic dataset build records:

- Pipeline and schema versions.
- SHA-256 of each input byte stream.
- SHA-256 of each normalized output.
- Input, valid, labeled, and rejected event counts.
- Benchmark symbol and label definition.
- Per-reason rejection counts.

Wall-clock build time and current timestamps are intentionally excluded from deterministic manifests.

## Study-lock contract

A baseline study lock freezes the dataset build identifier; SHA-256 hashes of the dataset manifest,
normalized text events, labels, split assignments, and earnings surprises; split counts; surprise
definition; baseline configuration; reference/candidate pair; and primary metric. The lock contains a
hash of its canonical body. Execution verifies exact byte and configuration agreement before fitting.

The evidence tier is a declared property, not independently verified by the software. A lock cannot
prove it predates test inspection and never authorizes an automated research claim.

## Experiment-output manifest

Experiment manifests use safe paths relative to their own directory and record SHA-256 for every
listed output plus all source-input digests. They are written only after all listed artifacts and act
as completion markers. Verification checks the canonical manifest-body hash, rejects path traversal,
and re-hashes every current output. A valid output manifest says the files are complete and unchanged;
it says nothing about whether the data or research conclusion is valid.

## Experiment-registry contract

The SQLite registry uses the manifest-body SHA-256 as its experiment identifier. Strict normalized
tables store one experiment row plus its artifact and input rows. Registration occurs only after
manifest and artifact verification, uses a transaction, is idempotent for identical provenance, and
rejects conflicting reuse of an experiment identifier. SQL parameters are bound rather than formatted
from caller input.

Update and delete triggers make the supported registry interface append-only. A registry audit checks
the stored manifest-file hash, re-runs artifact verification, and compares normalized SQL rows with the
manifest. This is an operational integrity control, not cryptographic protection against a user with
permission to replace the entire database or proof that all experiments were registered.

## Provider artifact contract

Network clients stop at a vendor-neutral adapter boundary. A request declares the data kind, date
interval, sorted symbol set, and timezone-aware `as_of` cutoff; its canonical form is hashed. The
returned artifact must repeat that request fingerprint and provide exact raw bytes, retrieval time,
license identifier, media type, and a credential-free source URI. Staging verifies the fingerprint,
archives bytes by SHA-256, and writes a deterministic provenance sidecar.

Provider adapters do not construct labels or research examples. Their staged files must still pass
the normal text-event, market, reference-data, or control parser.

## Security-master contract

Security-master JSON Lines records contain `security_id`, `company_id`, `ticker`,
`exchange_calendar`, `security_type`, half-open `effective_from`/`effective_to` dates,
`available_at`, `source`, and `revision`. Resolution requires:

- the record was effective on the event date;
- the record itself was known by the text-event cutoff;
- the stable company ID and event ticker agree; and
- the security type is `common_stock` for the primary universe.

Revisions may share an effective interval, but distinct intervals for one security may not overlap.
The latest revision known at the event cutoff is selected. The audit never silently replaces an
event ticker.

Corporate-action JSON Lines records identify splits, cash dividends, symbol changes, or delistings
by stable `security_id`. Type-specific fields are strict: splits require a positive factor, cash
dividends require a positive amount, and symbol changes require distinct old/new tickers. These
records audit coverage only; prices must already use the adjustment convention in the market-bar
contract, preventing accidental double adjustment.

## Earnings-surprise control contract

Each JSON Lines row contains one `event_id`, matching `company_id`, timezone-aware `available_at`,
finite `standardized_surprise`, a precise `definition`, source/revision provenance, and optional
actual EPS, consensus EPS, and estimate count. All modeling events must have exactly one record using
the same definition, and every record must be available no later than the text feature cutoff.
The control experiment performs no imputation.

## SEC filing-fundamental control contract

This control is deliberately separate from analyst surprise. Each strict JSON Lines row identifies
one event, company CIK, exact filing accession and SEC Archives URL, form type, acceptance time,
conservative availability time and basis, current/comparison period ends, standard taxonomy metric,
unit, finite reported-change value, and definition. It contains no consensus estimate and no scaler
fit on evaluation data.

`available_at` must follow `accepted_at`. Historical records use `acceptance_plus_buffer`; a live
collector may use its observed time. Amendments have their own accession and must identify the
original accession rather than overwrite it. A modeling sample must have exactly one timely control
per event and one common `(taxonomy, metric, unit, definition)` signature. Missing or late controls
are not imputed.
