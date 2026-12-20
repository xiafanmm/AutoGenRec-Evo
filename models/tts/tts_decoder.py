"""Compatibility alias re-exporting TTSBestOfNDecoder & search helpers from models.tts.search."""

from models.tts.search import (
    TTSBestOfNDecoder,
    has_consecutive_ads,
    is_slate_structurally_valid,
    sample_tts_candidates_batch,
    score_and_select_best_slate,
)

__all__ = [
    "TTSBestOfNDecoder",
    "has_consecutive_ads",
    "is_slate_structurally_valid",
    "sample_tts_candidates_batch",
    "score_and_select_best_slate",
]
