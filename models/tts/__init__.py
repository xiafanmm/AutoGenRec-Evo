"""Rec-Test-Time Scaling (Pillar B1): Slate Process Verifier & Vectorized Best-of-N Search."""

from models.tts.search import (
    TTSBestOfNDecoder,
    has_consecutive_ads,
    is_slate_structurally_valid,
    sample_tts_candidates_batch,
    score_and_select_best_slate,
)
from models.tts.verifier import (
    FORBIDDEN_VERIFIER_FILES,
    IndependentPointwiseTeacher,
    SlateProcessVerifier,
    VerifierTrainer,
    build_slate_features,
    compute_verifier_loss,
    load_verifier,
    select_best_candidate_index,
)

__all__ = [
    "FORBIDDEN_VERIFIER_FILES",
    "IndependentPointwiseTeacher",
    "SlateProcessVerifier",
    "TTSBestOfNDecoder",
    "VerifierTrainer",
    "build_slate_features",
    "compute_verifier_loss",
    "has_consecutive_ads",
    "is_slate_structurally_valid",
    "load_verifier",
    "sample_tts_candidates_batch",
    "score_and_select_best_slate",
    "select_best_candidate_index",
]
