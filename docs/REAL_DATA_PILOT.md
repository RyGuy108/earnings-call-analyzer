# Real-Data Pilot Decision

## Outcome

The best documented commercial candidate is **Quartr API for transcripts plus Intrinio for
adjusted prices and Zacks EPS surprises**. It is technically suitable for a 100–300-call ingestion
pilot, but it is **not yet legally cleared**: both providers require the applicable subscription or
order-form rights. No data will be downloaded until those rights are in writing.

The pilot is fixed at 2024-01-01 through 2025-12-31: eight complete calendar quarters. It
deterministically hash-ranks eligible U.S. companies by CIK, selects 30 before measuring coverage,
and targets roughly 240 quarterly calls. Passing requires 100–300 calls, at least 20 companies, all
eight quarters, and complete metadata coverage. This is a convenience coverage sample, not an
investable universe.

## Verification

| Requirement | Evidence | Decision |
| --- | --- | --- |
| Transcript availability time | Quartr defines `createdAt` as when a record first entered its system, distinguishes it from the event date, and documents transcript availability SLAs. | Pass for ingestion-time auditing; it is not assumed to be the issuer's original publication time. |
| Revisions | Transcript records expose `updatedAt` and update filters. A transcript-update webhook includes the changed fields and previous attributes. | Pass for detecting and archiving revisions from the first pilot retrieval onward. Historical prior payloads are not documented, so retrospective version reconstruction is out of scope. |
| Stable company identifiers | Quartr exposes a stable `companyId`, CIK, ISIN, and ticker/exchange pairs. Intrinio resolves ISIN/FIGI/its own security ID and returns a stable company ID. | Pass, subject to a one-to-one mapping audit. |
| Licensing | Quartr publishes separate API terms for internal and redistribution use and sells API access by contract. Intrinio's terms make the order form controlling and restrict public display, redistribution, and third-party AI processing absent additional rights. | Blocked until executed rights cover local research, caching, revision retention, and the intended treatment of aggregate audit outputs. |
| Adjusted prices | Intrinio's daily-price endpoint provides split-and-dividend-adjusted OHLCV plus the adjustment factor, split ratio, and dividend. | Pass at the field-contract level; the pilot must still check completeness and adjustment consistency. |
| Point-in-time surprise | Intrinio describes `eps_mean_estimate` as the pre-earnings-release mean, alongside the actual report date/time code, actual EPS, estimate count, dispersion, and stable security metadata. | Pass at the field-contract level; a conservative availability timestamp must precede the transcript cutoff. |

Primary documentation:

- [Quartr transcripts](https://quartr.com/docs/api-reference/transcripts/list-transcripts),
  [timestamp/update semantics](https://quartr.com/docs/rest-api/fetching-data),
  [data availability](https://quartr.com/docs/data-overview), and
  [transcript-update webhook](https://quartr.com/docs/webhook-reference/transcript/transcript-updated)
- [Quartr company identifiers](https://quartr.com/docs/datasets/companies) and
  [API terms](https://quartr.com/terms-of-service)
- [Intrinio adjusted stock prices](https://docs.intrinio.com/documentation/web_api/GetSecurityStockPrices_v2),
  [Zacks EPS surprises](https://docs.intrinio.com/documentation/web_api/get_security_zacks_eps_surprises_v2),
  and [terms](https://intrinio.com/terms)

## License gate

Written approval must answer all of the following before credentials are used:

1. May raw transcript, price, and surprise records be cached locally for a non-commercial portfolio
   research project, and may successive transcript revisions be retained?
2. May non-reconstructive aggregate ingestion/coverage statistics be published in a public GitHub
   repository? Raw text, vendor rows, credentials, and provider payloads will never be committed.
3. Does the entitlement cover Quartr backlog transcripts, Intrinio historical adjusted EOD prices,
   and Intrinio/Zacks EPS surprises for 2024–2025?
4. Is processing by a third-party coding or model provider allowed? Until explicitly approved,
   vendor data must remain outside this assistant and any hosted model API.
5. What must be deleted when an evaluation or subscription ends, and which derived artifacts may be
   retained?

The checked-in pilot configuration therefore remains `pending_written_approval`. Changing it to
`approved` must cite the executed agreement or institutional entitlement and set only the rights
actually granted.

## Commercial evaluation requests

The self-service products do not satisfy this pilot. Quartr's free university offer covers Quartr
Pro rather than Quartr API. Intrinio's individual plan includes historical stock prices, but Zacks
EPS Surprises is a custom enterprise feed. Its 14-day individual trial also requires payment details
and would automatically become a paid subscription, so it must not be started for this project.

Request a bounded evaluation from each vendor instead. The requested scope is deliberately small:
30 U.S. companies, regular quarterly earnings calls from 2024-01-01 through 2025-12-31, an expected
100–300 matched events, local metadata and raw-artifact caching, and ingestion/coverage auditing only.

### Quartr request

> I am building a non-commercial engineering portfolio project that audits a reproducible
> earnings-call ingestion pipeline. I am requesting time-limited Quartr API evaluation access for
> backlog transcripts and company/event metadata covering 30 U.S. companies from 2024-01-01 through
> 2025-12-31 (approximately 100–300 regular quarterly calls). I need transcript and event IDs,
> `createdAt`/`updatedAt`, CIK/ISIN mappings, transcript files, and any documented revision/update
> mechanism. The evaluation will be used only for local ingestion and coverage auditing—no model
> fitting, predictive-performance claim, redistribution, or raw-data publication. Please confirm
> whether local caching of exact responses and successive revisions is allowed, what must be deleted
> when the evaluation ends, whether aggregate non-reconstructive coverage statistics may be published
> in a public GitHub repository, and whether any processing through a third-party coding assistant is
> permitted.

### Intrinio request

> I am building a non-commercial engineering portfolio project that audits a reproducible
> earnings-call data pipeline. I am requesting time-limited evaluation access to EOD Historical Stock
> Prices and Zacks EPS Surprises for the same 30 U.S. companies from 2024-01-01 through 2025-12-31.
> Required fields include adjusted OHLCV and adjustment factors; stable security/company identifiers;
> and actual report date/time code, actual EPS, pre-release mean EPS estimate, estimate count,
> dispersion, and surprise values. The evaluation will be used only for local ingestion and coverage
> auditing—no model fitting, predictive-performance claim, redistribution, or raw-data publication.
> Please confirm local caching/retention rights, deletion obligations, whether aggregate
> non-reconstructive coverage statistics may be published in a public GitHub repository, and whether
> processing through a third-party coding assistant is permitted.

Do not accept a click-through agreement or add payment details merely to obtain trial credentials.
Responses and executed terms must be saved outside Git; the pilot configuration records only a
credential-free agreement reference and the specific rights granted.

## Audit-only workflow

`commercial_providers.py` implements the selected vendors' documented metadata, adjusted-price, and
EPS-surprise response contracts behind an injected transport. Synthetic tests cover pagination,
bounded retry, rate limits, revisions, duplicate records, malformed fields, and cross-page identity
changes. There is intentionally no default live transport while the license gate is pending.

Validate the governance file without accessing data:

```bash
earnings-call-analyzer verify-real-data-pilot \
  --spec configs/real_data_pilot.example.json
```

After written approval and adapter ingestion, build a metadata-only JSON Lines file and run:

```bash
earnings-call-analyzer audit-real-data-pilot \
  --spec path/to/approved-pilot.json \
  --metadata data/processed/pilot_event_metadata.jsonl \
  --output outputs/real-data-pilot/coverage.json
```

The audit consumes only event IDs, company IDs, availability/revision timestamps, and coverage
booleans. It has no transcript text, price values, EPS values, labels, predictions, model fit, return,
accuracy, or profitability calculation. The output stays under the ignored `outputs/` directory
unless the agreements expressly allow publication.

## Institutional alternative

If the user's institution licenses the needed WRDS products, Capital IQ Transcripts can be linked by
`companyid` through CIK/ISIN/GVKEY tables to CRSP prices and I/B/E/S estimates. WRDS confirms the
transcript product and identifier-linking path. However, its authenticated data dictionary is needed
to verify availability/revision fields, and its terms restrict academic subscribers to academic,
non-commercial research under the institution's subscription agreement. This remains an alternative,
not an approved source.

- [WRDS Capital IQ Transcripts](https://wrds-www.wharton.upenn.edu/pages/about/data-vendors/sp-global-market-intelligence/)
- [WRDS Capital IQ linking guide](https://wrds-www.wharton.upenn.edu/pages/wrds-research/database-linking-matrix/linking-capital-iq-with-compustat/)
- [WRDS terms](https://wrds-www.wharton.upenn.edu/users/tou/)
