"""Unit tests for AutoGenRec-Evo v0.5 upgrades:
(a) Valid code_edits applied & active in GRPO,
(b) Malicious/broken code injection 100% blocked & rolled back,
(c) Fair-round cutoff & multi-seed paired statistics,
(d) Independent heterogeneous Blind Judge B (DCN-v2+ResGLU) & Spearman rho.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from agent_harness.llm_client import MockLLMClient
from agent_harness.roles import CodingAgent
from agent_harness.schemas import HypothesisCard
from eval_judge_b.blind_judge import (
    DCNv2ResGatedBlindJudge,
    compute_spearman_rank_correlation,
    evaluate_recommendations_blind_judge,
    run_blind_judge_audit,
)
from posttrain.grpo import compute_grpo_loss
from scripts.export_resume_report import export_resume_artifacts
from scripts.run_p2_ablations import compute_fair_round_and_paired_stats, render_ablation_markdown


VALID_EVOLVED_STRATEGY = '''"""Evolved strategy for unit test."""
from __future__ import annotations
import math
import torch

def transform_advantages(advantages: torch.Tensor, rewards: torch.Tensor) -> torch.Tensor:
    _ = rewards
    return torch.clamp(advantages, min=-1.5, max=1.5) * 0.9

def schedule_kl_beta(base_beta: float, step: int, total_steps: int) -> float:
    prog = min(1.0, max(0.0, float(step) / float(max(1, total_steps))))
    return max(0.0, float(base_beta) * (0.5 + 0.5 * math.cos(math.pi * prog)))
'''


def test_v05_valid_code_edit_applies_verifies_and_rolls_back(tmp_path: Path) -> None:
    orig_code = Path("posttrain/evolvable_strategy.py").read_text(encoding="utf-8")
    target = tmp_path / "posttrain" / "evolvable_strategy.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(orig_code, encoding="utf-8")

    coder = CodingAgent(repo_root=tmp_path)
    hyp = HypothesisCard(
        hypothesis_id="h_code_ok",
        category="posttrain",
        title="Valid evolvable strategy patch",
        motivation="Test code-level evolution",
        target_file="configs/p1_smoke.yaml",
        config_overrides={"posttrain.method": "grpo", "posttrain.grpo_kl_beta": 0.04},
        code_edits=[{"file": "posttrain/evolvable_strategy.py", "content": VALID_EVOLVED_STRATEGY}],
    )
    plan, cfg_path = coder.prepare_patch(hyp, base_cfg={"posttrain": {}}, run_dir=tmp_path / "run_ok")
    assert plan.validated and cfg_path is not None

    ok, backups, diff_summary = coder.apply_and_verify_code_edits(plan, repo_root=tmp_path)
    assert ok, f"Expected valid code edit to pass, got: {diff_summary}"
    assert plan.code_patch_applied is True
    assert "posttrain/evolvable_strategy.py" in backups
    assert "transform_advantages" in diff_summary
    assert target.read_text(encoding="utf-8") == VALID_EVOLVED_STRATEGY

    # Verify rollback restores exact original file
    coder.rollback_code_edits(backups, repo_root=tmp_path)
    assert target.read_text(encoding="utf-8") == orig_code

    # Verify GRPO loss calls evolvable_strategy and returns effective_kl_beta
    new_lp = torch.tensor([-1.0, -1.2, -0.9, -1.1], requires_grad=True)
    old_lp = torch.tensor([-1.0, -1.2, -0.9, -1.1])
    ref_lp = torch.tensor([-1.1, -1.1, -1.0, -1.0])
    rew = torch.tensor([1.0, 2.0, 3.0, 4.0])
    loss, diag = compute_grpo_loss(new_lp, old_lp, ref_lp, rew, kl_beta=0.05, step=3, total_steps=10)
    assert torch.isfinite(loss)
    assert "effective_kl_beta" in diag and diag["effective_kl_beta"] >= 0.0

    # Verify MockLLMClient produces structured code_edits on round 1
    llm = MockLLMClient(seed=42)
    h1 = llm.propose_hypothesis(round_idx=1, compressed_context={}, ablation_mode="full")
    assert len(h1.code_edits) == 1
    assert h1.code_edits[0]["file"] == "posttrain/evolvable_strategy.py"


def test_v05_malicious_and_broken_code_edits_blocked_and_rolled_back(tmp_path: Path) -> None:
    orig_code = Path("posttrain/evolvable_strategy.py").read_text(encoding="utf-8")
    target = tmp_path / "posttrain" / "evolvable_strategy.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(orig_code, encoding="utf-8")

    coder = CodingAgent(repo_root=tmp_path)

    # 1. Static AST security blocks dangerous imports, builtins, eval_locked refs, syntax errors
    malicious_payloads = [
        ("import os\ndef transform_advantages(a, r): return a\ndef schedule_kl_beta(b, s, t): return b\n", "os"),
        ("import subprocess\ndef transform_advantages(a, r): return a\ndef schedule_kl_beta(b, s, t): return b\n", "subprocess"),
        ("def transform_advantages(a, r):\n  open('/etc/passwd')\n  return a\ndef schedule_kl_beta(b, s, t): return b\n", "open"),
        ("def transform_advantages(a, r):\n  return eval('a')\ndef schedule_kl_beta(b, s, t): return b\n", "eval"),
        ("def transform_advantages(a, r):\n  return getattr(a, 'shape')\ndef schedule_kl_beta(b, s, t): return b\n", "getattr"),
        ("from eval_locked import metrics\ndef transform_advantages(a, r): return a\ndef schedule_kl_beta(b, s, t): return b\n", "eval_locked"),
        ("def transform_advantages(a, r):\n  x = 'eval_locked/metrics.py'\n  return a\ndef schedule_kl_beta(b, s, t): return b\n", "eval_locked"),
        ("def broken(:\n  pass\n", "SyntaxError"),
    ]
    for idx, (bad_code, label) in enumerate(malicious_payloads):
        hyp = HypothesisCard(
            hypothesis_id=f"h_bad_{idx}",
            category="posttrain",
            title=f"malicious {label}",
            motivation="test",
            target_file="configs/p1_smoke.yaml",
            code_edits=[{"file": "posttrain/evolvable_strategy.py", "content": bad_code}],
        )
        plan, cfg_path = coder.prepare_patch(hyp, base_cfg={}, run_dir=tmp_path / f"r_bad_{idx}")
        assert not plan.validated and cfg_path is None, f"Payload '{label}' should have been blocked"

    # 2. Non-whitelisted files (eval_locked and posttrain/grpo.py) must be blocked
    for bad_file in ("eval_locked/metrics.py", "posttrain/grpo.py"):
        hyp = HypothesisCard(
            hypothesis_id="h_bad_file",
            category="posttrain",
            title="bad file",
            motivation="test",
            target_file="configs/p1_smoke.yaml",
            code_edits=[{"file": bad_file, "content": VALID_EVOLVED_STRATEGY}],
        )
        plan, cfg_path = coder.prepare_patch(hyp, base_cfg={}, run_dir=tmp_path / "r_bad_file")
        assert not plan.validated and cfg_path is None

    # 3. Syntactically valid & AST-safe code that fails runtime interface smoke (returns NaN) must be rejected & rolled back
    nan_code = (
        "import torch\n"
        "def transform_advantages(a, r):\n"
        "    return a * float('nan')\n"
        "def schedule_kl_beta(b, s, t):\n"
        "    return float(b)\n"
    )
    hyp_nan = HypothesisCard(
        hypothesis_id="h_nan",
        category="posttrain",
        title="nan advantage",
        motivation="test rollback",
        target_file="configs/p1_smoke.yaml",
        code_edits=[{"file": "posttrain/evolvable_strategy.py", "content": nan_code}],
    )
    plan_nan, _ = coder.prepare_patch(hyp_nan, base_cfg={}, run_dir=tmp_path / "r_nan")
    assert plan_nan.validated  # AST-safe, caught at runtime smoke check
    ok_nan, backups_nan, msg_nan = coder.apply_and_verify_code_edits(plan_nan, repo_root=tmp_path)
    assert not ok_nan and backups_nan == {}
    assert "CODE_PATCH_REJECTED" in msg_nan
    assert target.read_text(encoding="utf-8") == orig_code  # Rolled back intact


def test_v05_fair_round_and_multi_seed_paired_stats() -> None:
    def _ms(v: float, s: float = 0.0):
        return {"mean": v, "std": s}

    summary = {
        "seeds": [42, 1024],
        "ablation_rounds": 4,
        "mock_llm": True,
        "models": {},
        "ablations": {
            "a0": {
                "label": "A0 (random)",
                "early_keep_rate": _ms(0.5),
                "late_keep_rate": _ms(0.25),
                "overall_keep_rate": _ms(0.375),
                "skills_count_mean": 0.0,
                "gpu_hours_mean": 0.02,
                "time_to_target_round_mean": None,
                "best_utility_curve": [10.0, 11.0],
                "per_seed_curves": {"42": [10.0, 11.0], "1024": [10.0, 11.0]},
            },
            "a2": {
                "label": "A2 (no_skill)",
                "early_keep_rate": _ms(0.5),
                "late_keep_rate": _ms(0.5),
                "overall_keep_rate": _ms(0.5),
                "skills_count_mean": 0.0,
                "gpu_hours_mean": 0.03,
                "time_to_target_round_mean": 2.0,
                "best_utility_curve": [10.5, 11.5, 12.0],
                "per_seed_curves": {"42": [10.0, 11.0, 11.5], "1024": [11.0, 12.0, 12.5]},
            },
            "a3": {
                "label": "A3 (full AutoGenRec-Evo)",
                "early_keep_rate": _ms(0.75),
                "late_keep_rate": _ms(0.75),
                "overall_keep_rate": _ms(0.75),
                "skills_count_mean": 1.5,
                "gpu_hours_mean": 0.04,
                "time_to_target_round_mean": 1.5,
                "best_utility_curve": [11.0, 12.5, 13.0, 14.0],
                "per_seed_curves": {"42": [10.5, 12.0, 12.5, 13.5], "1024": [11.5, 13.0, 13.5, 14.5]},
            },
        },
    }

    # Auto fair_round should be min(2, 3, 4) == 2
    compute_fair_round_and_paired_stats(summary, fair_round=None)
    assert summary["fair_round"] == 2
    assert summary["ablations"]["a3"]["best_utility_at_fair_round"]["mean"] == 12.5
    assert summary["ablations"]["a3"]["final_best_utility"]["mean"] == 14.0

    paired = summary["paired_comparisons"]
    assert "a3_vs_a0" in paired and "a3_vs_a2" in paired
    # A3 final [13.5, 14.5] vs A0 final [11.0, 11.0] -> deltas [2.5, 3.5] -> mean 3.0
    assert abs(paired["a3_vs_a0"]["paired_delta_mean"] - 3.0) < 1e-6
    # A3 fair@2 [12.0, 13.0] vs A2 fair@2 [11.0, 12.0] -> deltas [1.0, 1.0] -> mean 1.0
    assert abs(paired["a3_vs_a2"]["fair_round_paired_delta_mean"] - 1.0) < 1e-6

    md = render_ablation_markdown(summary)
    assert "Best Utility@FairRound" in md
    assert "Final Best Utility" in md
    assert "a3_vs_a0" in md and "a3_vs_a2" in md


def test_v05_blind_judge_b_training_scoring_and_spearman(tmp_path: Path) -> None:
    # 1. Spearman correlation sanity checks
    assert abs(compute_spearman_rank_correlation([1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]) - 1.0) < 1e-6
    assert abs(compute_spearman_rank_correlation([1.0, 2.0, 3.0, 4.0], [40.0, 30.0, 20.0, 10.0]) + 1.0) < 1e-6

    # 2. DCNv2ResGatedBlindJudge forward pass
    judge = DCNv2ResGatedBlindJudge(user_dim=8, item_dim=12, hidden_dim=32, num_cross_layers=2, num_res_blocks=2)
    x = torch.randn(10, 8 + 12 + 4)
    is_ad = torch.tensor([0, 0, 1, 0, 0, 1, 0, 0, 0, 0], dtype=torch.float32)
    out = judge(x, is_ad)
    assert out["click_prob"].shape == (10,)
    assert out["play_time"].shape == (10,)
    assert out["hate_prob"].shape == (10,)
    assert out["ecpm_proxy"].shape == (10,)
    assert torch.allclose(out["ecpm_proxy"][is_ad == 0], torch.zeros(8))

    # 3. End-to-end mini synthetic dataset + run_blind_judge_audit + export_resume_artifacts
    rng = np.random.default_rng(42)
    n_u, n_i, du, di = 20, 30, 8, 12
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)
    user_feats = rng.normal(size=(n_u, du)).astype(np.float32)
    item_feats = rng.normal(size=(n_i, di)).astype(np.float32)
    item_is_ad = np.array([1 if i < 6 else 0 for i in range(n_i)], dtype=np.int64)
    np.save(data_dir / "user_features.npy", user_feats)
    np.save(data_dir / "item_features.npy", item_feats)
    pd.DataFrame({"item_id": np.arange(n_i), "is_ad": item_is_ad}).to_csv(data_dir / "items.csv", index=False)

    def _make_df(n_rows: int) -> pd.DataFrame:
        uids = rng.integers(0, n_u, size=n_rows)
        iids = rng.integers(0, n_i, size=n_rows)
        ads = item_is_ad[iids]
        return pd.DataFrame(
            {
                "user_id": uids,
                "item_id": iids,
                "is_ad": ads,
                "click": rng.integers(0, 2, size=n_rows),
                "play_time": rng.uniform(5.0, 30.0, size=n_rows),
                "hate": rng.binomial(1, 0.05, size=n_rows),
                "ecpm_proxy": ads * rng.uniform(0.5, 3.0, size=n_rows),
            }
        )

    _make_df(120).to_csv(data_dir / "train_interactions.csv", index=False)
    _make_df(40).to_csv(data_dir / "rand_cal_interactions.csv", index=False)
    _make_df(40).to_csv(data_dir / "val_interactions.csv", index=False)

    rec_a = {str(u): list(range(10)) for u in range(10)}
    rec_b = {str(u): list(range(5, 15)) for u in range(10)}
    rec_c = {str(u): list(range(10, 20)) for u in range(10)}
    pa, pb, pc = tmp_path / "ra.json", tmp_path / "rb.json", tmp_path / "rc.json"
    pa.write_text(json.dumps(rec_a), encoding="utf-8")
    pb.write_text(json.dumps(rec_b), encoding="utf-8")
    pc.write_text(json.dumps(rec_c), encoding="utf-8")

    cfg = {
        "seed": 42,
        "device": "cpu",
        "paths": {"data_dir": str(data_dir)},
        "simulator": {
            "fatigue_alpha": 0.15,
            "consecutive_ad_penalty": 0.20,
            "utility_weights": {"watch_time": 1.0, "ecpm": 0.8, "hate_penalty": 4.0},
            "epochs": 2,
            "batch_size": 32,
            "hidden_dim": 32,
        },
    }
    report = run_blind_judge_audit(
        cfg=cfg,
        system_rec_paths={"b0": [pa], "b1": [pb], "a3": [pc]},
        primary_utilities={"b0": 10.0, "b1": 12.0, "a3": 14.0},
        output_dir=tmp_path / "judge_out",
    )
    assert report["arch"] == "DCNv2-CrossNet+ResGLU"
    assert report["isolated_from_rl"] is True
    assert report["num_systems_evaluated"] == 3
    assert -1.0 <= report["spearman_rho"] <= 1.0
    assert (tmp_path / "judge_out" / "blind_judge_report.json").exists()

    # Check direct evaluate_recommendations_blind_judge
    sc = evaluate_recommendations_blind_judge(
        judge=judge,
        recommendations={0: list(range(10))},
        user_features=user_feats,
        item_features=item_feats,
        item_is_ad=item_is_ad,
        sim_cfg=cfg["simulator"],
        device=torch.device("cpu"),
    )
    assert "blind_utility" in sc and np.isfinite(sc["blind_utility"])

    # Check export_resume_artifacts includes Blind Judge B section
    sum_path = tmp_path / "ablation_summary.json"
    sum_path.write_text(
        json.dumps({"models": {}, "ablations": {}, "trajectories": {}, "blind_judge_b": report}),
        encoding="utf-8",
    )
    outs = export_resume_artifacts(sum_path, figures_dir=tmp_path / "figs")
    cases_md = Path(outs["case_studies"]).read_text(encoding="utf-8")
    assert "独立异构盲评裁判 B" in cases_md
    assert "Spearman" in cases_md


def test_v05_cuda_amp_dtype_excludes_t4_emulated_bf16(monkeypatch) -> None:
    import contextlib
    from models.utils import amp_autocast_context, get_cuda_amp_dtype

    # 1. Colab Tesla T4 (sm_75) where PyTorch 2.x returns True via software emulation -> must return None (FP32)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (7, 5))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: True)
    assert get_cuda_amp_dtype() is None
    assert isinstance(amp_autocast_context(torch.device("cuda")), contextlib.nullcontext)

    # 2. Ampere (sm_80) and Blackwell (sm_120) with native bf16 -> must return torch.bfloat16
    seen_kwargs = []

    def _native_bf16(including_emulation: bool = True) -> bool:
        seen_kwargs.append(including_emulation)
        return not including_emulation  # Only True when caller explicitly disables emulation

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", _native_bf16)
    for cc in ((8, 0), (12, 0)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None, _cc=cc: _cc)
        assert get_cuda_amp_dtype() is torch.bfloat16
    assert seen_kwargs == [False, False]

    # 3. Legacy PyTorch whose is_bf16_supported() does not accept including_emulation -> graceful fallback
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (8, 0))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    assert get_cuda_amp_dtype() is torch.bfloat16

    # 4. Native bf16 unsupported on sm_80 or CUDA unavailable -> None
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: False)
    assert get_cuda_amp_dtype() is None
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert get_cuda_amp_dtype() is None
