"""Compatibility alias re-exporting SlateProcessVerifier & VerifierTrainer from models.tts.verifier."""

from models.tts.verifier import (
    FORBIDDEN_VERIFIER_FILES,
    IndependentPointwiseTeacher,
    SlateProcessVerifier,
    VerifierTrainer,
    build_slate_features,
    compute_verifier_loss,
    load_verifier,
)

__all__ = [
    "FORBIDDEN_VERIFIER_FILES",
    "IndependentPointwiseTeacher",
    "SlateProcessVerifier",
    "VerifierTrainer",
    "build_slate_features",
    "compute_verifier_loss",
    "load_verifier",
]
