# Real-Data Pilot Decision

## Outcome

The Quartr-plus-Intrinio combination is technically suitable, but the Intrinio package is not
commercially viable for this student project. No subscription or trial should be started. The
vendor correspondence and pricing remain outside Git; this repository records only the decision.

The affordable fallback is now:

- Quartr remains the transcript candidate, pending an evaluation response and written rights.
- Alpaca is the preferred adjusted-price candidate, pending account and publication-right checks.
- SEC EDGAR is the proposed public source for an optional filing-derived fundamental control.
- No affordable source of point-in-time analyst consensus has been approved.

This means the original six-requirement pilot is still blocked. SEC reported fundamentals are not
analyst surprises, so the incremental text-versus-surprise experiment stays disabled. The fallback
may audit schemas, identity, availability, revisions, and coverage; it may not support a predictive
performance claim.

The scope remains 2024-01-01 through 2025-12-31: eight complete calendar quarters. It
deterministically hash-ranks eligible U.S. companies by CIK, selects 30 before measuring coverage,
and targets roughly 240 quarterly calls. Passing requires 100–300 calls, at least 20 companies, all
eight quarters, and complete required metadata coverage. This is a convenience coverage sample,
not an investable universe.

## Decision table

| Component | Decision | Reason |
| --- | --- | --- |
| Transcripts | Quartr, pending | It documents record creation/update times, stable company IDs, CIK/ISIN, and transcript updates. Evaluation and reuse rights are not yet approved. |
| Adjusted prices | Alpaca, pending | Its historical-bars endpoint supports daily SIP bars, split/dividend/spin-off adjustment, pagination, and as-of symbol mapping; the Basic plan documents history since 2016. Account requirements and public aggregate-audit rights still need confirmation. |
| Price alternative | Tiingo, not selected | Its free tier documents long-history adjusted EOD fields, but standard EOD identity is ticker-centered and its terms prohibit redistribution without permission. |
| Analyst surprise | Unavailable | Intrinio/Zacks passed the field check but was rejected on affordability. No free scraped or reconstructed consensus will replace it. |
| Fundamental control | SEC EDGAR, proposed | Public filings provide CIK, unique accessions, acceptance timestamps, and standardized XBRL facts. This is reported-fundamental change, not analyst surprise, and coverage before a call may be low. |

Primary documentation:

- [Quartr transcripts](https://quartr.com/docs/api-reference/transcripts/list-transcripts),
  [timestamp/update semantics](https://quartr.com/docs/rest-api/fetching-data),
  [company identifiers](https://quartr.com/docs/datasets/companies), and
  [API terms](https://quartr.com/terms-of-service)
- [Alpaca market-data plans](https://docs.alpaca.markets/us/docs/about-market-data-api),
  [historical bars](https://docs.alpaca.markets/us/v1.4.2/reference/stockbars), and
  [asset identity](https://docs.alpaca.markets/us/reference/get-v2-assets-symbol_or_asset_id)
- [Tiingo EOD documentation](https://www.tiingo.com/documentation/end-of-day),
  [pricing](https://www.tiingo.com/about/pricing), and
  [terms](https://api.tiingo.com/tos/)
- [SEC EDGAR APIs](https://www.sec.gov/search-filings/edgar-application-programming-interfaces),
  [access guidance](https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data),
  and [timestamp/reuse FAQ](https://www.sec.gov/about/webmaster-frequently-asked-questions)

The detailed fallback boundary is in
[AFFORDABLE_DATA_FALLBACK.md](AFFORDABLE_DATA_FALLBACK.md).

## License gate

No commercial credentials may be used until written rights answer:

1. May source records be cached locally for non-commercial research, and may revisions be retained?
2. May non-reconstructive aggregate ingestion/coverage statistics be published in public GitHub?
3. Does the entitlement cover the exact 2024–2025 history and required fields?
4. Is processing by a hosted coding or model provider allowed?
5. What must be deleted when evaluation access ends, and what derived artifacts may remain?

The checked-in commercial configuration is `rejected`. It preserves the technically complete
candidate decision and must not be changed to `approved` merely because an account or trial is
available.

## Provider status

The Intrinio inquiry is closed for this project unless a genuinely affordable educational grant is
offered with the required history. Its self-service trial is not useful because the historical
surprise data needed by the pilot is excluded. Do not enter payment details.

The Quartr request remains bounded to 30 U.S. companies, 2024–2025, and approximately 100–300 calls.
It asks for stable IDs, `createdAt`/`updatedAt`, revision behavior, local caching and deletion terms,
aggregate public-audit rights, and hosted-assistant processing rights. Any response or agreement must
be saved outside Git.

Before creating an Alpaca account or using API keys, confirm that a no-cost account can access 2024–
2025 daily SIP bars with `adjustment=all`, that local research caching is permitted, and whether
non-reconstructive aggregate coverage statistics may be published. Credentials and raw market rows
must never be committed.

## Audit-only workflow

`commercial_providers.py` implements the original vendors' documented response contracts behind an
injected transport. Synthetic tests cover pagination, retry, rate limits, revisions, duplicates,
malformed fields, and identity changes. There is intentionally no default live transport while the
license gate is pending.

Validate the commercial governance file without accessing data:

```bash
earnings-call-analyzer verify-real-data-pilot \
  --spec configs/real_data_pilot.example.json
```

Validate the current offline-only affordable fallback:

```bash
earnings-call-analyzer verify-affordable-pilot \
  --spec configs/affordable_data_fallback.example.json
```

After written approval and adapter ingestion, the metadata-only pilot audit may consume event IDs,
company IDs, timestamps, and coverage booleans. It must contain no transcript text, prices, EPS
values, labels, predictions, returns, accuracy, or profitability calculations. Outputs stay under
the ignored `outputs/` directory unless publication rights are explicit.

## Institutional alternative

If a future institution provides WRDS access, Capital IQ Transcripts may be linked through CIK/ISIN/
GVKEY tables to CRSP prices and I/B/E/S estimates. This is not currently available and remains
subject to the institution's agreement.

- [WRDS Capital IQ Transcripts](https://wrds-www.wharton.upenn.edu/pages/about/data-vendors/sp-global-market-intelligence/)
- [WRDS Capital IQ linking guide](https://wrds-www.wharton.upenn.edu/pages/wrds-research/database-linking-matrix/linking-capital-iq-with-compustat/)
- [WRDS terms](https://wrds-www.wharton.upenn.edu/users/tou/)
