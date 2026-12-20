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


def weight_item_advantages(
    item_advantages: torch.Tensor,
    item_hates: torch.Tensor,
    is_ad: torch.Tensor,
    hate_multiplier: float = 0.0,
) -> torch.Tensor:
    """Re-weight per-slot advantages (G, K) using per-item hate risk and ad indicators."""
    _ = is_ad
    lam = max(0.0, float(hate_multiplier))
    if lam == 0.0:
        return item_advantages
    centered_hate = item_hates - item_hates.mean(dim=0, keepdim=True)
    return item_advantages - lam * centered_hate


def update_hate_multiplier(
    lam: float,
    batch_hate: float,
    target_hate: float,
    lr: float = 5.0,
    max_lam: float = 20.0,
) -> float:
    """Projected Primal-Dual ascent update for the online hate-rate Lagrange multiplier."""
    step = float(lr) * (float(batch_hate) - float(target_hate))
    updated = float(lam) + step
    return max(0.0, min(float(max_lam), updated))


def compute_tail_diversity_bonus(
    item_tiers: torch.Tensor,
    batch_exposure_counts: torch.Tensor,
    tail_lambda: float = 0.0,
) -> torch.Tensor:
    """Compute per-slot inverse-exposure diversity bonus for Tail (tier==2) items."""
    lam = max(0.0, float(tail_lambda))
    if lam == 0.0:
        return torch.zeros_like(item_tiers, dtype=torch.float32)
    is_tail = (item_tiers == 2).to(dtype=torch.float32)
    inv_pop = torch.rsqrt(batch_exposure_counts.to(dtype=torch.float32).clamp_min(1.0))
    return lam * is_tail * inv_pop
