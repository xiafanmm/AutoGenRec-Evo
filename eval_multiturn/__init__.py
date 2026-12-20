"""Pillar C: Multi-Turn 5-Turn Session MDP & Horizon-Aware GRPO (isolated from eval_locked)."""

from eval_multiturn.horizon_grpo import (
    QUOTA_ACTIONS,
    HorizonAwareGRPOTrainer,
    HorizonSessionAdapter,
    compute_survival_return_to_go,
    decode_horizon_turn,
    feasible_quota_mask,
)
from eval_multiturn.session_mdp import MultiTurnSessionEnv, SessionSpec, SessionState

__all__ = [
    "QUOTA_ACTIONS",
    "HorizonAwareGRPOTrainer",
    "HorizonSessionAdapter",
    "MultiTurnSessionEnv",
    "SessionSpec",
    "SessionState",
    "compute_survival_return_to_go",
    "decode_horizon_turn",
    "feasible_quota_mask",
]
