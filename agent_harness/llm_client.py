"""Abstract LLM client: OpenAI-compatible API backend and deterministic MockLLMClient."""

from __future__ import annotations

import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence

from agent_harness.schemas import EvalReport, HypothesisCard

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
_SECRET_PATTERNS = (
    re.compile(r"Bearer\s+[A-Za-z0-9_\-\.]+", flags=re.IGNORECASE),
    re.compile(r"sk-[A-Za-z0-9_\-]{12,}"),
    re.compile(r"AIza[0-9A-Za-z_\-]{16,}"),
    re.compile(r"(?:api[_-]?key|token)\s*[:=]\s*['\"]?[A-Za-z0-9_\-\.]{8,}['\"]?", flags=re.IGNORECASE),
)


def redact_secrets(text: str, extra_secrets: Sequence[str] = ()) -> str:
    """Scrub API keys and Bearer tokens from error messages, logs, and serialized traces."""
    out = str(text or "")
    for secret in extra_secrets:
        if secret and len(secret) >= 6:
            out = out.replace(secret, "[REDACTED]")
    for pat in _SECRET_PATTERNS:
        out = pat.sub("[REDACTED]", out)
    return out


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


def _parse_json_response(raw_text: str) -> Dict[str, Any]:
    """Parse JSON object from LLM text, stripping optional Markdown code fences."""
    text = (raw_text or "").strip()
    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.IGNORECASE | re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            parsed = json.loads(text[start : end + 1])
        else:
            raise
    if not isinstance(parsed, dict):
        raise json.JSONDecodeError("Expected top-level JSON object", text, 0)
    return parsed


class OpenAICompatibleLLMClient(BaseLLMClient):
    """Calls any OpenAI-compatible /chat/completions endpoint using stdlib urllib."""

    WHITELIST_TUNING_GUIDE = (
        "Allowed target_file: MUST be exactly 'configs/p1_kuairand_8g.yaml'.\n"
        "FORBIDDEN keys (NEVER touch): simulator.*, paths.*, data.*, harness.*, eval_locked.*, "
        "guardrails.*, sft_ckpt.\n"
        "Allowed config_overrides (flat dotted keys with numeric/string values ONLY from this whitelist):\n"
        "  - posttrain.method: 'grpo' | 'dpo' (GRPO optimizes multi-objective slate reward directly; "
        "DPO is faster pairwise preference alignment)\n"
        "  - posttrain.lr: float in [5e-5, 5e-4]\n"
        "  - posttrain.grpo_kl_beta: float in [0.01, 0.15]\n"
        "  - posttrain.grpo_clip_eps: float in [0.10, 0.30]\n"
        "  - posttrain.grpo_credit_mode: 'slate_level' | 'item_level' (item_level aligns per-item logP and slot advantages)\n"
        "  - posttrain.primal_dual_enabled: bool (enable online Lagrangian dual hate-rate control)\n"
        "  - posttrain.dual_lr: float in [1.0, 15.0]\n"
        "  - posttrain.dpo_beta: float in [0.05, 0.30]\n"
        "  - posttrain.sampling_temperature: float in [0.80, 1.40]\n"
        "  - posttrain.reward_weights.watch_time: float in [0.5, 2.0]\n"
        "  - posttrain.reward_weights.ecpm: float in [0.3, 1.8]\n"
        "  - posttrain.reward_weights.hate_penalty: float in [2.0, 10.0] (raise to curb hate_rate)\n"
        "  - posttrain.reward_weights.ad_ratio_penalty: float in [1.0, 5.0]\n"
        "  - genrec.temperature: float in [0.60, 1.20]\n"
        "  - genrec.beam_size: int in [8, 24]\n"
        "  - genrec.ad_slot_strategy: 'fixed_interleave' | 'late_nonconsec' | 'fatigue_aware'\n"
        "Choose 2 to 4 impactful keys per proposal.\n"
        "Optional code_edits (list of {'file': 'posttrain/evolvable_strategy.py', 'content': '<full python source>'}):\n"
        "  - ONLY 'posttrain/evolvable_strategy.py' may be edited.\n"
        "  - Must export pure PyTorch functions:\n"
        "      transform_advantages(advantages: torch.Tensor, rewards: torch.Tensor) -> torch.Tensor\n"
        "      schedule_kl_beta(base_beta: float, step: int, total_steps: int) -> float\n"
        "  - Optional v0.6 hooks:\n"
        "      weight_item_advantages(item_advantages, item_hates, is_ad, hate_multiplier=0.0) -> torch.Tensor\n"
        "      update_hate_multiplier(lam, batch_hate, target_hate, lr=5.0, max_lam=20.0) -> float\n"
        "  - ONLY '__future__', 'math', 'torch', 'typing' imports are allowed; all other imports are blocked."
    )

    @classmethod
    def format_tuning_guide(cls, target_config_path: str) -> str:
        return cls.WHITELIST_TUNING_GUIDE.replace("configs/p1_kuairand_8g.yaml", target_config_path)

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout: int = 60,
        reasoning_effort: Optional[str] = None,
        max_retries: int = 3,
        provider: str = "auto",
        target_config_path: str = "configs/p2_kuairand_v07_4090.yaml",
    ) -> None:
        prov = str(provider or "auto").strip().lower()
        if prov not in ("auto", "openai", "gemini"):
            raise ValueError(f"Unsupported provider={provider!r}; expected 'auto', 'openai', or 'gemini'")

        openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
        gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()

        if prov == "gemini":
            resolved_key = (api_key or gemini_key).strip()
            resolved_prov = "gemini"
        elif prov == "openai":
            resolved_key = (api_key or openai_key).strip()
            resolved_prov = "openai"
        else:
            if api_key:
                resolved_key = api_key.strip()
                resolved_prov = "gemini" if (base_url and "generativelanguage" in base_url) else "openai"
            elif openai_key:
                resolved_key = openai_key
                resolved_prov = "openai"
            elif gemini_key:
                resolved_key = gemini_key
                resolved_prov = "gemini"
            else:
                resolved_key = ""
                resolved_prov = "openai"

        self.provider = resolved_prov
        self.api_key = resolved_key
        self.target_config_path = str(target_config_path)
        default_url = GEMINI_OPENAI_BASE_URL if self.provider == "gemini" else "https://api.openai.com/v1"
        default_model = DEFAULT_GEMINI_MODEL if self.provider == "gemini" else "gpt-4o-mini"
        env_url = os.environ.get("OPENAI_BASE_URL", "").strip()
        self.base_url = (base_url or (env_url if self.provider == "openai" and env_url else default_url)).rstrip("/")
        self.model = model or os.environ.get("LLM_MODEL", default_model)
        self.timeout = timeout
        eff = reasoning_effort if reasoning_effort is not None else os.environ.get("LLM_REASONING_EFFORT", "low")
        self.reasoning_effort: Optional[str] = eff.strip() if isinstance(eff, str) and eff.strip() else None
        self.max_retries = max(0, int(max_retries))
        self.telemetry: Dict[str, int] = {
            "requests": 0,
            "code_edit_proposals": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }
        if not self.api_key:
            raise ValueError(
                "OPENAI_API_KEY or GEMINI_API_KEY is required when not running with --mock-llm."
            )

    def __repr__(self) -> str:
        return (
            f"OpenAICompatibleLLMClient(provider={self.provider!r}, model={self.model!r}, "
            f"base_url={self.base_url!r}, target_config_path={self.target_config_path!r}, api_key='[REDACTED]')"
        )

    def _chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.3,
    ) -> Dict[str, Any]:
        url = f"{self.base_url}/chat/completions"
        use_reasoning = bool(self.reasoning_effort)
        last_exc: Optional[Exception] = None

        attempt = 0
        while attempt <= self.max_retries:
            payload: Dict[str, Any] = {
                "model": self.model,
                "temperature": temperature,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            if use_reasoning and self.reasoning_effort:
                payload["reasoning_effort"] = self.reasoning_effort

            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                self.telemetry["requests"] += 1
                usage = body.get("usage") or {}
                if isinstance(usage, dict):
                    self.telemetry["prompt_tokens"] += int(usage.get("prompt_tokens", 0) or 0)
                    self.telemetry["completion_tokens"] += int(usage.get("completion_tokens", 0) or 0)
                content = body["choices"][0]["message"]["content"]
                return _parse_json_response(content)
            except urllib.error.HTTPError as exc:
                last_exc = exc
                if exc.code == 400 and use_reasoning:
                    # Endpoint may not support reasoning_effort; disable and retry immediately
                    use_reasoning = False
                    self.reasoning_effort = None
                    continue
                if exc.code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    time.sleep(1.5 * (2**attempt))
                    attempt += 1
                    continue
                raise RuntimeError(
                    redact_secrets(f"LLM HTTP {exc.code}: {exc.reason}", (self.api_key,))
                ) from None
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError, IndexError) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(1.5 * (2**attempt))
                    attempt += 1
                    continue
                raise RuntimeError(
                    redact_secrets(f"LLM request failed: {exc}", (self.api_key,))
                ) from None

        assert last_exc is not None
        raise RuntimeError(redact_secrets(f"LLM request failed: {last_exc}", (self.api_key,))) from None

    def build_system_prompt(self, ablation_mode: str = "full") -> str:
        mode_guidance = {
            "full": (
                "Mode=full: Carefully study recent_failure_memory and top_kept_summaries to avoid "
                "repeating discarded patterns or guardrail violations (if hate_rate rose, raise "
                "posttrain.reward_weights.hate_penalty or posttrain.grpo_kl_beta). "
                "When active_skills is non-empty, prioritize reusing and fine-tuning an active skill's "
                "config_pattern and set skill_used to its skill_id. "
                "When a non-baseline pattern in top_kept_summaries succeeded once, refining the exact "
                "same config_overrides key set with improved values helps distill a reusable SkillCard."
            ),
            "no_skill": (
                "Mode=no_skill: Use recent_failure_memory and top_kept_summaries to improve utility "
                "and avoid guardrail violations; do not use skill_used (set skill_used to null)."
            ),
            "no_reflection": (
                "Mode=no_reflection: Propose a distinct candidate tuning hypothesis based only on "
                "best_state without reflection lessons; set skill_used to null."
            ),
            "random": (
                "Mode=random: Sample a genuinely diverse, exploratory random hypothesis across the "
                "allowed categories and hyperparameter ranges for this round_idx; set skill_used to null."
            ),
        }.get(ablation_mode, "")

        guide = self.format_tuning_guide(self.target_config_path)
        return (
            "You are Brainstorm Agent for AutoGenRec-Evo, an autonomous recommendation research loop "
            "maximizing composite_utility = 1.0*(WatchTime/10) + 0.8*eCPM - 4.0*(HateRate*10) "
            "subject to strict guardrails: ad_ratio in [0.10, 0.20] and hate_rate <= baseline_hate_rate.\n"
            f"{guide}\n"
            f"{mode_guidance}\n"
            "Return ONLY a valid JSON object (no markdown fences, no extra prose) with exact keys:\n"
            "  category ('posttrain' | 'decoding' | 'hyperparam'),\n"
            "  title (concise string),\n"
            "  motivation (concise scientific rationale),\n"
            f"  target_file ('{self.target_config_path}'),\n"
            "  config_overrides (dict of allowed dotted keys to values),\n"
            "  code_edits (optional list of {'file': 'posttrain/evolvable_strategy.py', 'content': '...'} or []),\n"
            "  expected_effect (string),\n"
            "  risk (string),\n"
            "  skill_used (matching skill_id string from active_skills, or null)."
        )

    def propose_hypothesis(
        self,
        round_idx: int,
        compressed_context: Dict[str, Any],
        forced_category: Optional[str] = None,
        ablation_mode: str = "full",
    ) -> HypothesisCard:
        sys_p = self.build_system_prompt(ablation_mode=ablation_mode)
        usr_p = json.dumps(
            {
                "round_idx": round_idx,
                "forced_category": forced_category,
                "ablation_mode": ablation_mode,
                "context": compressed_context,
            },
            ensure_ascii=False,
        )
        temp = 0.9 if ablation_mode == "random" else 0.35
        data = self._chat_json(sys_p, usr_p, temperature=temp)
        cat = str(data.get("category") or forced_category or "posttrain").strip().lower()
        if forced_category:
            cat = forced_category
        if cat not in ("posttrain", "decoding", "hyperparam"):
            cat = "posttrain"
        raw_overrides = data.get("config_overrides") or {}
        overrides = dict(raw_overrides) if isinstance(raw_overrides, dict) else {}
        raw_edits = data.get("code_edits") or []
        code_edits: List[Dict[str, str]] = []
        if isinstance(raw_edits, list):
            for ed in raw_edits:
                if isinstance(ed, dict) and "file" in ed and "content" in ed:
                    code_edits.append({"file": str(ed["file"]), "content": str(ed["content"])})
        if code_edits:
            self.telemetry["code_edit_proposals"] += 1
        return HypothesisCard(
            hypothesis_id=f"hyp_{round_idx:03d}",
            category=cat,
            title=str(data.get("title", f"Round {round_idx} proposal")),
            motivation=str(data.get("motivation", "")),
            target_file=str(data.get("target_file") or self.target_config_path),
            config_overrides=overrides,
            code_edits=code_edits,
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
        sys_p = (
            "You are Reflection Agent for AutoGenRec-Evo. Analyze the experiment outcome and return "
            'ONLY a JSON object: {"lesson": "one concise actionable sentence naming the key parameter '
            'effect and guardrail impact"}.'
        )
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
            data = self._chat_json(sys_p, usr_p, temperature=0.2)
            return str(data.get("lesson", reason))
        except Exception:
            return f"{decision}: {reason}"


class MockLLMClient(BaseLLMClient):
    """Deterministic local strategy engine for zero-cost smoke & ablation verification."""

    EVOLVABLE_CODE_COSINE_ASYM = '''"""Evolved GRPO strategy: asymmetric advantage clipping + cosine KL beta annealing."""

from __future__ import annotations

import math

import torch


def transform_advantages(advantages: torch.Tensor, rewards: torch.Tensor) -> torch.Tensor:
    """Clip extreme advantages and damp negative spikes for stable slate updates."""
    _ = rewards
    clipped = torch.clamp(advantages, min=-2.0, max=2.5)
    return torch.where(clipped >= 0.0, clipped * 1.05, clipped * 0.85)


def schedule_kl_beta(base_beta: float, step: int, total_steps: int) -> float:
    """Cosine annealing from base_beta down to 0.5 * base_beta."""
    progress = min(1.0, max(0.0, float(step) / float(max(1, total_steps))))
    factor = 0.5 + 0.5 * math.cos(math.pi * progress)
    return max(0.0, float(base_beta) * (0.5 + 0.5 * factor))
'''

    EVOLVABLE_CODE_RANK_LINEAR = '''"""Evolved GRPO strategy: smooth tanh advantage shaping + linear KL warmup-decay."""

from __future__ import annotations

import torch


def transform_advantages(advantages: torch.Tensor, rewards: torch.Tensor) -> torch.Tensor:
    """Apply smooth tanh-bounded shaping blended with standardized advantages."""
    _ = rewards
    return 0.7 * advantages + 0.3 * torch.tanh(advantages)


def schedule_kl_beta(base_beta: float, step: int, total_steps: int) -> float:
    """Linear decay from 1.15 * base_beta to 0.75 * base_beta."""
    progress = min(1.0, max(0.0, float(step) / float(max(1, total_steps))))
    return max(0.0, float(base_beta) * (1.15 - 0.40 * progress))
'''

    CANDIDATE_POOL: List[Dict[str, Any]] = [
        {
            "category": "posttrain",
            "title": "GRPO with cosine KL annealing & asymmetric advantage shaping",
            "motivation": "Align mix-ranking slates toward higher WatchTime+eCPM while suppressing hate rate via evolved advantage shaping.",
            "target_file": "configs/p1_smoke.yaml",
            "config_overrides": {
                "posttrain.method": "grpo",
                "posttrain.grpo_kl_beta": 0.03,
                "posttrain.reward_weights.hate_penalty": 5.0,
            },
            "code_edits": [
                {
                    "file": "posttrain/evolvable_strategy.py",
                    "content": EVOLVABLE_CODE_COSINE_ASYM,
                }
            ],
            "expected_effect": "Higher composite_utility with lower hate_rate and smoother GRPO convergence.",
            "risk": "Policy drift if KL beta anneals too aggressively.",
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
            "code_edits": [],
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
            "code_edits": [],
            "expected_effect": "Improved NDCG@10 and WatchTime.",
            "risk": "Reduced diversity across users.",
        },
        {
            "category": "hyperparam",
            "title": "Lower post-training LR with tanh advantage shaping & linear KL decay",
            "motivation": "Stabilize GRPO updates with bounded tanh advantages and wider clip range.",
            "target_file": "configs/p1_smoke.yaml",
            "config_overrides": {
                "posttrain.method": "grpo",
                "posttrain.lr": 1.5e-4,
                "posttrain.grpo_clip_eps": 0.25,
            },
            "code_edits": [
                {
                    "file": "posttrain/evolvable_strategy.py",
                    "content": EVOLVABLE_CODE_RANK_LINEAR,
                }
            ],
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
            code_edits=[dict(ed) for ed in chosen.get("code_edits", [])],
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
