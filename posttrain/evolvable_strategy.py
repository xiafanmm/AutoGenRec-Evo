"""Controlled evolvable GRPO strategy module for Code-Level Auto Research.

This file is the ONLY Python source file in the CodingAgent code-edit whitelist.
CodingAgent validates all edits to this module via static AST security scanning,
py_compile, and a live interface smoke check before evaluation.
"""

from __future__ import annotations

import math

import torch


def transform_advantages(advantages: torch.Tensor, rewards: torch.Tensor) -> torch.Tensor:
    """Transform group-relative normalized advantages before PPO-clip policy gradient.

    Args:
        advantages: Standardized group advantages of shape (G,).
        rewards: Raw rollout rewards of shape (G,).

    Returns:
        Transformed advantage tensor with the same shape as `advantages`.
    """
    _ = rewards
    return advantages


def schedule_kl_beta(base_beta: float, step: int, total_steps: int) -> float:
    """Schedule the KL regularization coefficient over GRPO optimization steps.

    Args:
        base_beta: Configured base KL beta coefficient (>= 0).
        step: Current 0-indexed optimization step.
        total_steps: Total number of optimization steps (>= 1).

    Returns:
        Non-negative effective KL beta for the current step.
    """
    _ = (step, total_steps, math.pi)
    return max(0.0, float(base_beta))
