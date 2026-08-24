"""Deterministic token windows for long earnings-call transcripts."""

from __future__ import annotations

from collections.abc import Sequence


def chunk_token_ids(
    token_ids: Sequence[int], *, content_capacity: int, stride: int
) -> tuple[tuple[int, ...], ...]:
    """Split content tokens into overlapping windows without adding model special tokens.

    ``stride`` is the number of content tokens shared by adjacent windows. The caller is
    responsible for reserving space for model-specific special tokens.
    """

    if content_capacity < 1:
        raise ValueError("content_capacity must be positive")
    if stride < 0 or stride >= content_capacity:
        raise ValueError("stride must satisfy 0 <= stride < content_capacity")
    if not token_ids:
        raise ValueError("tokenizer produced no content tokens")
    if any(not isinstance(token_id, int) or isinstance(token_id, bool) for token_id in token_ids):
        raise ValueError("token_ids must contain integers")

    step = content_capacity - stride
    windows: list[tuple[int, ...]] = []
    start = 0
    while start < len(token_ids):
        window = tuple(token_ids[start : start + content_capacity])
        windows.append(window)
        if start + content_capacity >= len(token_ids):
            break
        start += step
    return tuple(windows)


def unique_token_weights(windows: Sequence[Sequence[int]], *, stride: int) -> tuple[int, ...]:
    """Return aggregation weights that count each content token exactly once."""

    if not windows:
        raise ValueError("windows must be non-empty")
    if stride < 0:
        raise ValueError("stride must be non-negative")
    weights: list[int] = []
    for index, window in enumerate(windows):
        length = len(window)
        weight = length if index == 0 else length - stride
        if weight <= 0:
            raise ValueError("each window after the first must contain a non-overlap token")
        weights.append(weight)
    return tuple(weights)
