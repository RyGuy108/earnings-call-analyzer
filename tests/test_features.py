from __future__ import annotations

import numpy as np

from earnings_call_analyzer.features import FinancialLexiconTransformer, tokenize


def test_financial_lexicon_features_are_interpretable() -> None:
    transformer = FinancialLexiconTransformer()
    rows = transformer.fit_transform(
        [
            "Strong growth improved confidence.",
            "Weak demand, delay risk, and uncertainty?",
        ]
    )

    assert rows.shape == (2, 5)
    assert rows[0, 0] > rows[1, 0]
    assert rows[1, 1] > rows[0, 1]
    assert rows[1, 2] > rows[0, 2]
    assert np.all(np.isfinite(rows))


def test_tokenizer_is_deterministic_and_case_insensitive() -> None:
    assert tokenize("Growth, GROWTH; can't") == ("growth", "growth", "can't")
