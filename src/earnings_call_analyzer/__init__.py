"""Point-in-time financial-language research infrastructure."""

from earnings_call_analyzer.domain import (
    LabeledEvent,
    MarketBar,
    TranscriptEvent,
    TranscriptSegment,
)

__all__ = ["LabeledEvent", "MarketBar", "TranscriptEvent", "TranscriptSegment"]

__version__ = "1.0.0"
