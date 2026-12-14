"""Abstract LLM client: OpenAI-compatible API backend and deterministic MockLLMClient."""

from __future__ import annotations

import json
import os
import random
import urllib.request
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from agent_harness.schemas import EvalReport, HypothesisCard


class BaseLLMClient(ABC):
    """Interface for Brainstorm and Reflection LLM calls."""

    @abstractmethod
    def propose_hypothesis(
        self,
        round_idx: int,
        compressed_context: Dict[str, Any],
        forced_category: Optional[str] = None,
        ablation_mode: str = "full",
    ) -> HypothesisCard:
        """Return a structured HypothesisCard for the next experiment."""

    @abstractmethod
    def generate_lesson(
        self,
        hypothesis: HypothesisCard,
        eval_report: EvalReport,
        decision: str,
        reason: str,
    ) -> str:
        """Synthesize a concise reflection lesson from an experiment outcome."""


class OpenAICompatibleLLMClient(BaseLLMClient):
    """Calls any OpenAI-compatible /chat/completions endpoint using stdlib urllib."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout: int = 60,
    ) -> None:
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = (
            base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        ).rstrip("/")
        self.model = model or os.environ.get("LLM_MODEL", "gpt-4o-mini")
        self.timeout = timeout
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is required when not running with --mock-llm.")

    def _chat_json(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "temperature": 0.3,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = body["choices"][0]["message"]["content"]
        return json.loads(content)

    def propose_hypothesis(
        self,
        round_idx: int,
        compressed_context: Dict[str, Any],
        forced_category: Optional[str] = None,
        ablation_mode: str = "full",
    ) -> HypothesisCard:
        sys_p = (
            "You are Brainstorm Agent for AutoGenRec-Evo. Return a JSON object with keys: "
            "category, title, motivation, target_file, config_overrides, expected_effect, risk, skill_used. "
            "target_file MUST start with configs/, models/genrec/, or posttrain/."
        )
        usr_p = json.dumps(
            {
                "round_idx": round_idx,
                "forced_category": forced_category,
                "ablation_mode": ablation_mode,
                "context": compressed_context,
            },
            ensure_ascii=False,
        )
        data = self._chat_json(sys_p, usr_p)
        return HypothesisCard(
            hypothesis_id=f"hyp_{round_idx:03d}",
            category=str(data.get("category", forced_category or "posttrain")),
            title=str(data.get("title", f"Round {round_idx} proposal")),
            motivation=str(data.get("motivation", "")),
            target_file=str(data.get("target_file", "configs/p1_smoke.yaml")),
            config_overrides=dict(data.get("config_overrides", {})),
            expected_effect=str(data.get("expected_effect", "")),
            risk=str(data.get("risk", "")),
            skill_used=data.get("skill_used"),
        )

    def generate_lesson(
        self,
        hypothesis: HypothesisCard,
        eval_report: EvalReport,
        decision: str,
        reason: str,
    ) -> str:
        sys_p = "You are Reflection Agent. Return JSON: {\"lesson\": \"one concise actionable sentence\"}."
        usr_p = json.dumps(
            {
                "hypothesis": hypothesis.to_dict(),
                "decision": decision,
                "reason": reason,
                "simulated_ab": eval_report.simulated_ab,
                "guardrails": eval_report.guardrails,
            },
            ensure_ascii=False,
        )
        try:
            data = self._chat_json(sys_p, usr_p)
            return str(data.get("lesson", reason))
        except Exception:
            return f"{decision}: {reason}"


class MockLLMClient(BaseLLMClient):
    """Deterministic local strategy engine for zero-cost smoke & ablation verification."""

    CANDIDATE_POOL: List[Dict[str, Any]] = [
        {
            "category": "posttrain",
            "title": "GRPO with KL annealing and stronger hate penalty",
            "motivation": "Align mix-ranking slates toward higher WatchTime+eCPM while suppressing hate rate.",
            "target_file": "configs/p1_smoke.yaml",
            "config_overrides": {
                "posttrain.method": "grpo",
                "posttrain.grpo_kl_beta": 0.03,
                "posttrain.reward_weights.hate_penalty": 5.0,
            },
            "expected_effect": "Higher composite_utility with lower hate_rate.",
            "risk": "Policy drift if KL beta is too small.",
        },
        {
            "category": "posttrain",
            "title": "DPO preference alignment with beta=0.15",
            "motivation": "Test DPO pairwise preference optimization on simulator-scored slates.",
            "target_file": "configs/p1_smoke.yaml",
            "config_overrides": {
                "posttrain.method": "dpo",
                "posttrain.dpo_beta": 0.15,
                "posttrain.lr": 2.0e-4,
            },
            "expected_effect": "Stable preference margin without rollout variance.",
            "risk": "Pairwise margin may plateau early.",
        },
        {
            "category": "decoding",
            "title": "Sharper Trie beam decoding temperature",
            "motivation": "Reduce decoding entropy to favor higher-confidence organic+ad slates.",
            "target_file": "configs/p1_smoke.yaml",
            "config_overrides": {
                "posttrain.method": "grpo",
                "genrec.temperature": 0.85,
                "genrec.beam_size": 20,
            },
            "expected_effect": "Improved NDCG@10 and WatchTime.",
            "risk": "Reduced diversity across users.",
        },
        {
            "category": "hyperparam",
            "title": "Lower post-training learning rate with wider clip range",
            "motivation": "Stabilize GRPO updates while allowing slightly larger positive advantage steps.",
            "target_file": "configs/p1_smoke.yaml",
            "config_overrides": {
                "posttrain.method": "grpo",
                "posttrain.lr": 1.5e-4,
                "posttrain.grpo_clip_eps": 0.25,
            },
            "expected_effect": "Smoother policy improvement and lower variance.",
            "risk": "Slower convergence within fixed epochs.",
        },
    ]

    def __init__(self, seed: int = 42, target_config_path: str = "configs/p1_smoke.yaml") -> None:
        self.rng = random.Random(seed)
        self.target_config_path = target_config_path

    def propose_hypothesis(
        self,
        round_idx: int,
        compressed_context: Dict[str, Any],
        forced_category: Optional[str] = None,
        ablation_mode: str = "full",
    ) -> HypothesisCard:
        skills = compressed_context.get("active_skills", []) if ablation_mode == "full" else []

        # In full mode, if a proven skill exists and we're not forced to switch away from it, leverage it
        if skills and not forced_category and round_idx >= 3:
            top_skill = skills[0]
            overrides = dict(top_skill.get("config_pattern", {}))
            overrides["posttrain.lr"] = round(float(overrides.get("posttrain.lr", 2.5e-4)) * 0.9, 6)
            return HypothesisCard(
                hypothesis_id=f"hyp_{round_idx:03d}",
                category=str(top_skill.get("category", "posttrain")),
                title=f"Refine skill '{top_skill['name']}'",
                motivation=f"Reuse validated skill {top_skill['skill_id']} with finer LR.",
                target_file=self.target_config_path,
                config_overrides=overrides,
                expected_effect="Compound utility gain while respecting guardrails.",
                risk="Diminishing returns near local optimum.",
                skill_used=str(top_skill["skill_id"]),
            )

        pool = self.CANDIDATE_POOL
        if forced_category:
            filtered = [c for c in pool if c["category"] == forced_category]
            if filtered:
                pool = filtered

        if ablation_mode == "random":
            chosen = self.rng.choice(pool)
        else:
            chosen = pool[(round_idx - 1) % len(pool)]

        return HypothesisCard(
            hypothesis_id=f"hyp_{round_idx:03d}",
            category=chosen["category"],
            title=chosen["title"],
            motivation=chosen["motivation"],
            target_file=self.target_config_path,
            config_overrides=dict(chosen["config_overrides"]),
            expected_effect=chosen["expected_effect"],
            risk=chosen["risk"],
            skill_used=None,
        )

    def generate_lesson(
        self,
        hypothesis: HypothesisCard,
        eval_report: EvalReport,
        decision: str,
        reason: str,
    ) -> str:
        if decision == "KEEP":
            return (
                f"KEEP ({hypothesis.category}): {hypothesis.title} succeeded — "
                f"preserve pattern {list(hypothesis.config_overrides.keys())}."
            )
        return (
            f"DISCARD ({hypothesis.category}): {hypothesis.title} failed ({reason}) — "
            f"avoid repeating {list(hypothesis.config_overrides.keys())} without adjustment."
        )
