"""v0.7 Track 2 & Track 3 unit tests: shift scenarios, Head/Mid/Tail metrics, recovery loop, Gemini 4-hook LLM."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
import urllib.error
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch

from agent_harness.llm_client import (
    GEMINI_OPENAI_BASE_URL,
    OpenAICompatibleLLMClient,
    redact_secrets,
)
from eval_locked.user_simulator import MultiTaskPLEUserSimulator
from eval_shift.shifted_simulator import compute_item_exposure_tiers, run_shifted_ab
from models.utils import load_config
from scripts.run_shift_recovery import _build_smoke_cfg, run_shift_recovery_benchmark


def _make_dummy_sim_and_data() -> Dict[str, Any]:
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    n_users, n_items = 12, 40
    u_feat = rng.normal(size=(n_users, 8)).astype(np.float32)
    i_feat = rng.normal(size=(n_items, 8)).astype(np.float32)
    item_is_ad = np.array([1 if i % 5 == 0 else 0 for i in range(n_items)], dtype=np.int64)
    sim = MultiTaskPLEUserSimulator(user_dim=8, item_dim=8, hidden_dim=16, num_experts=2, dropout=0.0).eval()
    sim_cfg = {
        "fatigue_alpha": 0.15,
        "consecutive_ad_penalty": 0.20,
        "utility_weights": {"watch_time": 1.0, "ecpm": 0.8, "hate_penalty": 4.0},
        "guardrails": {"ad_ratio_min": 0.10, "ad_ratio_max": 0.20, "max_hate_rate_delta": 0.0},
    }
    # Construct skewed exposure counts: items 0..7 are Head, 8..23 Mid, 24..39 Tail
    rows = []
    for iid in range(n_items):
        cnt = 50 - iid
        for _ in range(max(1, cnt)):
            rows.append({"item_id": iid})
    train_df = pd.DataFrame(rows)
    tiers, tier_summary = compute_item_exposure_tiers(train_df, n_items)
    return {
        "sim": sim,
        "u_feat": u_feat,
        "i_feat": i_feat,
        "item_is_ad": item_is_ad,
        "sim_cfg": sim_cfg,
        "tiers": tiers,
        "tier_summary": tier_summary,
    }


def test_shift_scenarios_math_and_head_mid_tail_tiers() -> None:
    d = _make_dummy_sim_and_data()
    tiers, summary = d["tiers"], d["tier_summary"]
    assert summary["head_count"] + summary["mid_count"] + summary["tail_count"] == 40
    assert summary["head_count"] == 8 and summary["tail_count"] == 16

    # Mix slate containing ads + head/mid/tail items
    recs = {uid: [0, 1, 5, 10, 15, 20, 25, 30, 31, 35] for uid in range(8)}
    dev = torch.device("cpu")

    nom = run_shifted_ab(
        d["sim"], recs, d["u_feat"], d["i_feat"], d["item_is_ad"], d["sim_cfg"], dev, scenario="none", item_tiers=tiers
    )
    fat = run_shifted_ab(
        d["sim"], recs, d["u_feat"], d["i_feat"], d["item_is_ad"], d["sim_cfg"], dev, scenario="fatigue_2x", item_tiers=tiers
    )
    hate_res = run_shifted_ab(
        d["sim"],
        recs,
        d["u_feat"],
        d["i_feat"],
        d["item_is_ad"],
        d["sim_cfg"],
        dev,
        scenario="hate_spike_1.5x",
        item_tiers=tiers,
        baseline_hate_rate=nom["simulated_ab"]["hate_rate"],
    )

    assert fat["simulated_ab"]["sim_watch_time"] < nom["simulated_ab"]["sim_watch_time"]
    assert hate_res["simulated_ab"]["hate_rate"] > nom["simulated_ab"]["hate_rate"]
    assert hate_res["guardrails"]["hate_rate_ok"] is False
    assert hate_res["guardrails"]["all_passed"] is False

    # Exposure shares across Head/Mid/Tail sum to 1.0
    tm = nom["tiered_metrics"]
    share_sum = tm["head"]["exposure_share"] + tm["mid"]["exposure_share"] + tm["tail"]["exposure_share"]
    assert abs(share_sum - 1.0) < 1e-5
    assert tm["tail_coverage_at_k"] == tm["tail"]["catalog_coverage"]

    # longtail_boost rewards tail-heavy slate more than head-heavy slate relative to nominal
    head_recs = {uid: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] for uid in range(6)}
    tail_recs = {uid: [25, 26, 27, 28, 29, 30, 31, 32, 33, 34] for uid in range(6)}
    h_nom = run_shifted_ab(d["sim"], head_recs, d["u_feat"], d["i_feat"], d["item_is_ad"], d["sim_cfg"], dev, "none", tiers)
    h_lt = run_shifted_ab(d["sim"], head_recs, d["u_feat"], d["i_feat"], d["item_is_ad"], d["sim_cfg"], dev, "longtail_boost", tiers)
    t_nom = run_shifted_ab(d["sim"], tail_recs, d["u_feat"], d["i_feat"], d["item_is_ad"], d["sim_cfg"], dev, "none", tiers)
    t_lt = run_shifted_ab(d["sim"], tail_recs, d["u_feat"], d["i_feat"], d["item_is_ad"], d["sim_cfg"], dev, "longtail_boost", tiers)
    assert (t_lt["simulated_ab"]["composite_utility"] - t_nom["simulated_ab"]["composite_utility"]) > (
        h_lt["simulated_ab"]["composite_utility"] - h_nom["simulated_ab"]["composite_utility"]
    )


def test_shift_recovery_synthetic_end_to_end_smoke(tmp_path: Path) -> None:
    strat_file = Path("posttrain/evolvable_strategy.py")
    before_src = strat_file.read_text(encoding="utf-8")

    cfg = _build_smoke_cfg(tmp_path)
    report = run_shift_recovery_benchmark(
        cfg=cfg,
        scenarios=("fatigue_2x", "hate_spike_1.5x", "longtail_boost"),
        rounds=2,
        smoke=True,
    )
    # Must leave evolvable_strategy.py restored cleanly
    assert strat_file.read_text(encoding="utf-8") == before_src

    assert set(report["scenarios"].keys()) == {"fatigue_2x", "hate_spike_1.5x", "longtail_boost"}
    for sc, res in report["scenarios"].items():
        assert len(res["round_trace"]) == 2
        assert np.isfinite(res["autogenrec_evo_best"]["simulated_ab"]["composite_utility"])
        assert np.isfinite(res["post_shift_utility_gain"])
        assert "tail_coverage_at_k" in res["autogenrec_evo_best"]["tiered_metrics"]


def test_gemini_llm_client_4hook_prompt_and_secret_redaction(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_gemini_key = "AIzaSyFAKE_TEST_SECRET_KEY_1234567890"
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", fake_gemini_key)
    monkeypatch.setenv("LLM_MODEL", "gemini-3.5-flash-lite")

    client = OpenAICompatibleLLMClient(target_config_path="configs/p2_kuairand_v07_4090.yaml", max_retries=0)
    assert client.provider == "gemini"
    assert client.base_url == GEMINI_OPENAI_BASE_URL
    assert client.model == "gemini-3.5-flash-lite"

    # Secret must never appear in repr or redacted error messages
    assert fake_gemini_key not in repr(client)
    scrubbed = redact_secrets(f"Authorization: Bearer {fake_gemini_key} sk-secretkey12345678", (fake_gemini_key,))
    assert fake_gemini_key not in scrubbed
    assert "sk-secretkey12345678" not in scrubbed

    # System prompt must dynamically bind target_config_path and expose all 4 evolvable_strategy hooks
    prompt = client.build_system_prompt(ablation_mode="full")
    assert "configs/p2_kuairand_v07_4090.yaml" in prompt
    assert "configs/p1_kuairand_8g.yaml" not in prompt
    for hook in (
        "transform_advantages",
        "schedule_kl_beta",
        "weight_item_advantages",
        "update_hate_multiplier",
    ):
        assert hook in prompt

    # Mocked HTTP error containing key must be redacted before propagating
    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise urllib.error.URLError(f"failed with key={fake_gemini_key}")

    with patch("urllib.request.urlopen", side_effect=_boom):
        with pytest.raises(RuntimeError) as exc_info:
            client._chat_json("sys", "usr")
        assert fake_gemini_key not in str(exc_info.value)


def test_p2_kuairand_v07_4090_l4_oom_safe_config() -> None:
    cfg = load_config("configs/p2_kuairand_v07_4090.yaml")
    pcfg = cfg["posttrain"]
    assert int(pcfg["grpo_user_batch_size"]) == 8
    assert int(pcfg["grad_accum_steps"]) == 2
    assert int(pcfg["logprob_batch_size"]) == 128
    assert pcfg["grpo_credit_mode"] == "item_level"
    assert pcfg["primal_dual_enabled"] is True
    assert cfg["genrec"]["ad_slot_strategy"] == "fatigue_aware"


def test_p2_ablations_real_llm_target_config_path_whitelisted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression test: run_p2_ablations per-seed cfg in artifacts/ must not break CodingAgent whitelist."""
    from agent_harness.orchestrator import AutoResearchOrchestrator
    from agent_harness.schemas import HypothesisCard
    from scripts.run_p2_ablations import run_p2_ablations

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-dummy-gemini-key-for-unit-test")

    captured: list[AutoResearchOrchestrator] = []

    def _fake_run(self: AutoResearchOrchestrator, num_rounds: int = 1) -> Dict[str, Any]:
        captured.append(self)
        self.trajectory_path.parent.mkdir(parents=True, exist_ok=True)
        self.trajectory_path.write_text("", encoding="utf-8")
        return {
            "trajectory_path": str(self.trajectory_path),
            "skills_count": 0,
            "gpu_hours_used": 0.0,
        }

    monkeypatch.setattr(AutoResearchOrchestrator, "run", _fake_run)

    run_p2_ablations(
        config_path="configs/p2_kuairand_v07_4090.yaml",
        stages=["a3"],
        seeds=[42],
        ablation_rounds=1,
        mock_llm=False,
        dry_run_git=True,
        output_dir=tmp_path / "artifacts_p2",
    )

    assert len(captured) == 1
    orch = captured[0]
    assert isinstance(orch.llm, OpenAICompatibleLLMClient)
    assert orch.target_config_path == "configs/p2_kuairand_v07_4090.yaml"
    assert orch.llm.target_config_path == "configs/p2_kuairand_v07_4090.yaml"
    assert "configs/p2_kuairand_v07_4090.yaml" in orch.llm.build_system_prompt("full")
    assert "cfg_a3_seed_42.yaml" not in orch.llm.build_system_prompt("full")

    hyp = HypothesisCard(
        hypothesis_id="h_regression",
        title="Whitelisted target_file check",
        category="posttrain",
        motivation="Verify real-LLM proposal passes CodingAgent whitelist",
        target_file=orch.llm.target_config_path,
        config_overrides={"posttrain.grpo_kl_beta": 0.06},
    )
    plan, cand_path = orch.coding.prepare_patch(hyp, orch.cfg, tmp_path / "cand_run")
    assert plan.validated is True, f"Unexpected validation errors: {plan.validation_errors}"
    assert cand_path is not None and cand_path.exists()
