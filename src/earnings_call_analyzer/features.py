"""Interpretable text features for classical earnings-call baselines."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

_TOKEN_PATTERN = re.compile(r"[A-Za-z][A-Za-z'-]*")

# Small, transparent reference lexicons. They are intentionally not presented as a replacement for
# a licensed, versioned financial dictionary in a real experiment.
POSITIVE_WORDS = frozenset(
    {
        "benefit",
        "confident",
        "efficient",
        "gain",
        "growth",
        "improve",
        "improved",
        "opportunity",
        "strong",
    }
)
NEGATIVE_WORDS = frozenset(
    {
        "decline",
        "declined",
        "delay",
        "deteriorate",
        "loss",
        "pressure",
        "risk",
        "weak",
        "weaker",
    }
)
UNCERTAINTY_WORDS = frozenset(
    {
        "approximately",
        "cautious",
        "could",
        "may",
        "might",
        "possible",
        "uncertain",
        "uncertainty",
    }
)


def tokenize(text: str) -> tuple[str, ...]:
    return tuple(token.lower() for token in _TOKEN_PATTERN.findall(text))


class FinancialLexiconTransformer(TransformerMixin, BaseEstimator):
    """Extract normalized, interpretable counts from complete transcript text."""

    def fit(
        self,
        texts: Sequence[str],
        y: Sequence[int] | None = None,
    ) -> FinancialLexiconTransformer:
        del texts, y
        return self

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        rows: list[list[float]] = []
        for text in texts:
            tokens = tokenize(text)
            denominator = max(len(tokens), 1)
            rows.append(
                [
                    sum(token in POSITIVE_WORDS for token in tokens) / denominator,
                    sum(token in NEGATIVE_WORDS for token in tokens) / denominator,
                    sum(token in UNCERTAINTY_WORDS for token in tokens) / denominator,
                    text.count("?") / denominator,
                    math.log1p(len(tokens)),
                ]
            )
        return np.asarray(rows, dtype=np.float64)

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        del input_features
        return np.asarray(
            [
                "positive_rate",
                "negative_rate",
                "uncertainty_rate",
                "question_rate",
                "log_token_count",
            ],
            dtype=object,
        )
