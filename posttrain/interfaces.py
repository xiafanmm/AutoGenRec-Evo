"""P1 placeholder interfaces for DPO / GRPO multi-objective post-training."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence


@dataclass
class PostTrainConfig:
    """Configuration stub for P1 preference / RL alignment."""

    algorithm: str = "grpo"  # "dpo" | "grpo"
    kl_beta: float = 0.05
    group_size: int = 8  # GRPO group size G
    clip_eps: float = 0.2
    lr: float = 1e-4
    epochs: int = 3
    credit_mode: str = "slate_level"  # "slate_level" | "item_level"
    lcb_beta: float = 0.0  # Pessimistic ensemble LCB penalty (0.0 = risk-neutral)


class RewardScorer(ABC):
    """Interface for scoring generated Top-K mix-ranked slates."""

    @abstractmethod
    def score_slates(
        self, user_ids: Sequence[int], slates: Sequence[Sequence[int]]
    ) -> List[float]:
        """Return scalar composite reward for each (user, slate) pair."""


class PostTrainerInterface(ABC):
    """Base interface for P1 DPO and GRPO trainers."""

    @abstractmethod
    def train(self, config: PostTrainConfig, **kwargs: Any) -> Dict[str, Any]:
        """Run post-training alignment and return summary metrics."""


class DPOTrainerStub(PostTrainerInterface):
    """P1 DPO trainer placeholder (chosen/rejected mix-ranked slate pairs)."""

    def train(self, config: PostTrainConfig, **kwargs: Any) -> Dict[str, Any]:
        raise NotImplementedError("DPO post-training is scheduled for P1.")


class GRPOTrainerStub(PostTrainerInterface):
    """P1 GRPO trainer placeholder (group-relative advantage over G sampled slates)."""

    def train(self, config: PostTrainConfig, **kwargs: Any) -> Dict[str, Any]:
        raise NotImplementedError("GRPO post-training is scheduled for P1.")
