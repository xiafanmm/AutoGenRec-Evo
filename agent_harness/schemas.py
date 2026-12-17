"""Structured data schemas for P1 Multi-Agent Auto Research & Harness Evolution."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class HypothesisCard:
    hypothesis_id: str
    category: str  # "posttrain" | "hyperparam" | "decoding" | "architecture"
    title: str
    motivation: str
    target_file: str
    config_overrides: Dict[str, Any] = field(default_factory=dict)
    code_edits: List[Dict[str, str]] = field(default_factory=list)
    expected_effect: str = ""
    risk: str = ""
    skill_used: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HypothesisCard":
        return cls(**data)


@dataclass
class PatchPlan:
    hypothesis_id: str
    target_file: str
    config_overrides: Dict[str, Any] = field(default_factory=dict)
    code_edits: List[Dict[str, str]] = field(default_factory=list)
    validated: bool = False
    validation_errors: List[str] = field(default_factory=list)
    code_patch_applied: bool = False
    code_diff_summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EvalReport:
    run_id: str
    status: str  # "COMPLETED" | "TIMEOUT" | "RUNTIME_ERROR" | "TAMPER_DETECTED_PRE" | "TAMPER_DETECTED_POST"
    elapsed_sec: float
    offline: Dict[str, float] = field(default_factory=dict)
    simulated_ab: Dict[str, Any] = field(default_factory=dict)
    guardrails: Dict[str, Any] = field(default_factory=dict)
    metrics_path: Optional[str] = None
    anchor_verified: bool = False
    local_verified: bool = False
    error_message: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ReflectionRecord:
    run_id: str
    hypothesis_id: str
    category: str
    decision: str  # "KEEP" | "DISCARD"
    reason: str
    utility_delta: float
    failure_mode: Optional[str] = None
    lesson: str = ""
    git_action: str = ""
    config_keys: List[str] = field(default_factory=list)
    timestamp: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ReflectionRecord":
        return cls(**data)


@dataclass
class SkillCard:
    skill_id: str
    name: str
    category: str
    description: str
    config_pattern: Dict[str, Any] = field(default_factory=dict)
    success_count: int = 1
    avg_utility_gain: float = 0.0
    last_used_run: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SkillCard":
        return cls(**data)
