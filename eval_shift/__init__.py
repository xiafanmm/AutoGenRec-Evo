"""Independent distribution-shift evaluation & long-tail stress-test package (read-only over eval_locked)."""

from eval_shift.shifted_simulator import (
    SHIFT_SCENARIOS,
    ShiftedRewardScorer,
    compute_item_exposure_tiers,
    compute_tiered_metrics,
    run_shifted_ab,
)

__all__ = [
    "SHIFT_SCENARIOS",
    "ShiftedRewardScorer",
    "compute_item_exposure_tiers",
    "compute_tiered_metrics",
    "run_shifted_ab",
]
