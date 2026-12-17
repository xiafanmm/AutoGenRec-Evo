"""Unit tests for v0.6 Iter-2 & Iter-3 upgrades: W1 whitelist, Primal-Dual GRPO, W2 ddof=1, W3 fair-round Judge B."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from agent_harness.roles import ALLOWED_IMPORT_ROOTS, CodingAgent
from agent_harness.schemas import HypothesisCard
from posttrain.evolvable_strategy import update_hate_multiplier, weight_item_advantages
from posttrain.grpo import GRPOTrainer, compute_grpo_loss
from posttrain.interfaces import PostTrainConfig
from posttrain.reward import SimulatorRewardScorer
from scripts.run_p2_ablations import (
    _agg_mean_std,
    aggregate_ragged_curves,
    analyze_agent_trajectory,
    compute_fair_round_and_paired_stats,
)
from tests.test_v06_iter1 import _build_tiny_env


def test_v06_w1_strict_import_whitelist_blocks_bypasses(tmp_path: Path) -> None:
    assert ALLOWED_IMPORT_ROOTS == frozenset({"__future__", "math", "torch", "typing"})
    coder = CodingAgent(repo_root=tmp_path)

    # Red-team bypass payloads that previously escaped blacklists
    bypass_payloads = [
        "import posix\ndef transform_advantages(a, r): return a\ndef schedule_kl_beta(b, s, t): return b\n",
        "import _io\ndef transform_advantages(a, r): return a\ndef schedule_kl_beta(b, s, t): return b\n",
        "import linecache\ndef transform_advantages(a, r): return a\ndef schedule_kl_beta(b, s, t): return b\n",
        "from _io import StringIO\ndef transform_advantages(a, r): return a\ndef schedule_kl_beta(b, s, t): return b\n",
        "from . import grpo\ndef transform_advantages(a, r): return a\ndef schedule_kl_beta(b, s, t): return b\n",
        "import numpy as np\ndef transform_advantages(a, r): return a\ndef schedule_kl_beta(b, s, t): return b\n",
    ]
    for code in bypass_payloads:
        ok, errs = coder.scan_python_ast_security(code, filename="posttrain/evolvable_strategy.py")
        assert not ok and errs, f"Bypass payload must be blocked: {code.splitlines()[0]}"

    # Whitelisted imports + new v0.6 hooks must pass AST & subprocess smoke check
    valid_v06_code = (
        "from __future__ import annotations\n"
        "import math\n"
        "from typing import Any\n"
        "import torch\n"
        "def transform_advantages(a: torch.Tensor, r: torch.Tensor) -> torch.Tensor:\n"
        "    return torch.clamp(a, -3.0, 3.0)\n"
        "def schedule_kl_beta(b: float, s: int, t: int) -> float:\n"
        "    return max(0.0, float(b))\n"
        "def weight_item_advantages(ia, ih, iad, hate_multiplier: float = 0.0):\n"
        "    return ia - max(0.0, float(hate_multiplier)) * (ih - ih.mean(dim=0, keepdim=True))\n"
        "def update_hate_multiplier(lam: float, bh: float, th: float, lr: float = 5.0, max_lam: float = 20.0) -> float:\n"
        "    return max(0.0, min(float(max_lam), float(lam) + float(lr) * (float(bh) - float(th))))\n"
    )
    target = tmp_path / "posttrain" / "evolvable_strategy.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("# orig\n", encoding="utf-8")

    hyp = HypothesisCard(
        hypothesis_id="h_v06_ok",
        category="posttrain",
        title="valid v06 strategy",
        motivation="test",
        target_file="configs/p1_smoke.yaml",
        code_edits=[{"file": "posttrain/evolvable_strategy.py", "content": valid_v06_code}],
    )
    plan, _ = coder.prepare_patch(hyp, base_cfg={}, run_dir=tmp_path / "r_ok")
    assert plan.validated
    ok, backups, _ = coder.apply_and_verify_code_edits(plan, repo_root=tmp_path)
    assert ok and "posttrain/evolvable_strategy.py" in backups

    # Broken v0.6 hook (negative multiplier) must be rejected & rolled back
    bad_hook_code = valid_v06_code.replace("max(0.0, min(", "min(-1.0, min(")
    hyp_bad = HypothesisCard(
        hypothesis_id="h_v06_bad",
        category="posttrain",
        title="bad dual hook",
        motivation="test",
        target_file="configs/p1_smoke.yaml",
        code_edits=[{"file": "posttrain/evolvable_strategy.py", "content": bad_hook_code}],
    )
    plan_bad, _ = coder.prepare_patch(hyp_bad, base_cfg={}, run_dir=tmp_path / "r_bad")
    assert plan_bad.validated
    ok_bad, _, _ = coder.apply_and_verify_code_edits(plan_bad, repo_root=tmp_path)
    assert not ok_bad


def test_v06_iter2_primal_dual_monotonicity_and_trainer() -> None:
    # Monotonic dual ascent & projection bounds [0, max_lam]
    lam_up = update_hate_multiplier(1.0, batch_hate=0.05, target_hate=0.01, lr=10.0, max_lam=5.0)
    lam_dn = update_hate_multiplier(1.0, batch_hate=0.002, target_hate=0.01, lr=10.0, max_lam=5.0)
    lam_cap = update_hate_multiplier(4.9, batch_hate=0.20, target_hate=0.01, lr=10.0, max_lam=5.0)
    lam_floor = update_hate_multiplier(0.05, batch_hate=0.0, target_hate=0.10, lr=10.0, max_lam=5.0)
    assert lam_up > 1.0
    assert lam_dn < 1.0
    assert lam_cap == 5.0
    assert lam_floor == 0.0

    # weight_item_advantages penalizes higher-hate rollout at same slot
    ia = torch.zeros((2, 4), dtype=torch.float32)
    ih = torch.tensor([[0.01, 0.01, 0.01, 0.10], [0.01, 0.01, 0.01, 0.02]], dtype=torch.float32)
    iad = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=torch.float32)
    w_adv = weight_item_advantages(ia, ih, iad, hate_multiplier=2.0)
    assert w_adv.shape == ia.shape
    assert float(w_adv[0, 3]) < float(w_adv[1, 3])

    # End-to-end GRPOTrainer with primal_dual_enabled=True + item_level
    u_feat, i_feat, is_ad, sim, sim_cfg, sid_payload, trie, model, histories = _build_tiny_env()
    device = torch.device("cpu")
    scorer = SimulatorRewardScorer(sim, u_feat, i_feat, is_ad, sim_cfg, device=device)
    cfg = {
        "genrec": {"top_k": 10, "target_ad_slots": 2, "ad_slot_min": 1, "ad_slot_max": 2, "ad_slot_strategy": "late_nonconsec"},
        "posttrain": {
            "max_train_users": 3,
            "grad_accum_steps": 1,
            "grpo_credit_mode": "item_level",
            "primal_dual_enabled": True,
            "target_hate_rate": 0.0001,  # intentionally below rollout hate so dual multiplier increases
            "dual_lr": 10.0,
            "dual_init": 0.0,
            "dual_max": 20.0,
        },
    }
    trainer = GRPOTrainer(model, scorer, trie, sid_payload["items"], histories, device, cfg)
    stats = trainer.train(PostTrainConfig(algorithm="grpo", group_size=3, epochs=1, lr=1e-3, credit_mode="item_level"))
    assert stats["primal_dual_enabled"] is True
    assert stats["final_hate_lambda"] > 0.0
    assert np.isfinite(stats["grpo_loss"]) and np.isfinite(stats["mean_rollout_hate"])

    # compute_grpo_loss with item_hates & hate_multiplier stays finite
    nlp = torch.randn((4, 10), requires_grad=True)
    loss, _ = compute_grpo_loss(
        nlp, nlp.detach(), nlp.detach(), torch.randn((4, 10)),
        credit_mode="item_level", item_hates=torch.rand((4, 10)) * 0.05,
        item_is_ad=torch.zeros((4, 10)), hate_multiplier=2.5,
    )
    assert torch.isfinite(loss)


def test_v06_w2_unbiased_ddof1_and_masked_none_curves(tmp_path: Path) -> None:
    # Unbiased sample std (ddof=1) for n>=2, safe 0.0 for n=1
    s2 = _agg_mean_std([10.0, 12.0])
    assert abs(s2["mean"] - 11.0) < 1e-6
    assert abs(s2["std"] - np.sqrt(2.0)) < 1e-5  # ddof=1 -> sqrt(2) ~= 1.414214 (not 1.0)
    assert _agg_mean_std([10.0]) == {"mean": 10.0, "std": 0.0}

    # All-failed trajectory must emit None (not 0.0) so it does not pull down valid seed means
    traj_fail = tmp_path / "traj_fail.jsonl"
    rec_fail = {
        "round": 1,
        "decision": "DISCARD",
        "eval_report": {
            "offline": {"ndcg_at_10": 0.1, "hr_at_10": 0.2, "ips_ndcg_at_10": 0.1},
            "simulated_ab": {"composite_utility": 25.0, "sim_watch_time": 200.0, "sim_ecpm": 3.0, "hate_rate": 0.05, "ad_ratio": 0.2},
            "guardrails": {"all_passed": False},
        },
        "gpu_hours_cumulative": 0.1,
    }
    traj_fail.write_text(json.dumps(rec_fail) + "\n" + json.dumps(rec_fail) + "\n", encoding="utf-8")
    diag_fail = analyze_agent_trajectory(traj_fail)
    assert diag_fail["best_utility_curve"] == [None, None]
    assert diag_fail["best_metrics"] is None

    # Masked aggregation ignores None seed instead of averaging with 0.0
    mean_c, std_c = aggregate_ragged_curves([[None, None], [20.0, 22.0], [22.0, 24.0]])
    assert mean_c == [21.0, 23.0]
    assert abs(float(std_c[0]) - np.sqrt(2.0)) < 1e-5


def test_v06_w3_fair_round_rec_paths_and_dual_scope_alignment(tmp_path: Path) -> None:
    # Build a 3-round trajectory where round 2 is best at fair_round=2, and round 3 improves further
    recs_paths = []
    for r in (1, 2, 3):
        rdir = tmp_path / f"round_{r}"
        rdir.mkdir(parents=True)
        rp = rdir / "recommendations.json"
        rp.write_text(json.dumps({"0": [0, 1, 2]}), encoding="utf-8")
        recs_paths.append(rp)

    traj_p = tmp_path / "traj.jsonl"
    lines = []
    for r, util in [(1, 20.0), (2, 22.0), (3, 25.0)]:
        lines.append(
            json.dumps(
                {
                    "round": r,
                    "decision": "KEEP",
                    "eval_report": {
                        "metrics_path": str(tmp_path / f"round_{r}" / "metrics.json"),
                        "offline": {"ndcg_at_10": 0.1, "hr_at_10": 0.2, "ips_ndcg_at_10": 0.1},
                        "simulated_ab": {"composite_utility": util, "sim_watch_time": 200.0, "sim_ecpm": 3.0, "hate_rate": 0.001, "ad_ratio": 0.2},
                        "guardrails": {"all_passed": True},
                    },
                    "gpu_hours_cumulative": 0.1 * r,
                }
            )
        )
    traj_p.write_text("\n".join(lines) + "\n", encoding="utf-8")

    diag = analyze_agent_trajectory(traj_p)
    assert diag["best_recommendations_path"] == str(recs_paths[2])
    assert diag["round_best_recommendations_paths"] == [str(p) for p in recs_paths]

    summary = {
        "rec_paths": {"b0": ["b0.json"], "a3": [str(recs_paths[2])]},
        "ablations": {
            "a0": {"per_seed_curves": {"42": [19.0, 20.0]}, "per_seed_round_rec_paths": {"42": ["a0_r1.json", "a0_r2.json"]}},
            "a3": {"per_seed_curves": {"42": diag["best_utility_curve"]}, "per_seed_round_rec_paths": {"42": diag["round_best_recommendations_paths"]}},
        },
    }
    compute_fair_round_and_paired_stats(summary, fair_round=None)
    assert summary["fair_round"] == 2
    assert summary["fair_round_rec_paths"]["a3"] == [str(recs_paths[1])]  # Round 2, NOT Round 3
    assert summary["fair_round_rec_paths"]["b0"] == ["b0.json"]


def test_v06_patch_w1_oracle_strict_hate_no_silent_lam0_fallback() -> None:
    from eval_locked.user_simulator import run_simulated_ab
    from scripts.diagnose_oracle_upper_bound import _solve_layout_recommendations

    u_feat, i_feat, is_ad, sim, sim_cfg, _sid, _trie, _model, _hist = _build_tiny_env()
    device = torch.device("cpu")
    user_ids = [0, 1, 2, 3]
    org_pools = [list(range(15)) for _ in user_ids]
    ad_pools = [list(range(15, 20)) for _ in user_ids]

    # Unconstrained (lam=0) vs impossibly strict hate ceiling (1e-9)
    uncon_recs, uncon_feas = _solve_layout_recommendations(
        sim, user_ids, org_pools, ad_pools, (7, 9), 10,
        u_feat, i_feat, sim_cfg, device, baseline_hate_rate=None, batch_size=256,
    )
    assert uncon_feas is True

    strict_recs, strict_feas = _solve_layout_recommendations(
        sim, user_ids, org_pools, ad_pools, (7, 9), 10,
        u_feat, i_feat, sim_cfg, device, baseline_hate_rate=1e-9, batch_size=256,
    )
    assert strict_feas is False
    uncon_hate = run_simulated_ab(sim, uncon_recs, u_feat, i_feat, is_ad, sim_cfg, device)["simulated_ab"]["hate_rate"]
    strict_hate = run_simulated_ab(sim, strict_recs, u_feat, i_feat, is_ad, sim_cfg, device)["simulated_ab"]["hate_rate"]
    assert strict_hate <= uncon_hate + 1e-6
    assert strict_recs != uncon_recs  # must take min-hate assignment, never silently return lam=0


def test_v06_patch_w2_smoke_check_blocks_2d_breaking_transform_advantages(tmp_path: Path) -> None:
    target = tmp_path / "posttrain" / "evolvable_strategy.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    orig = "# original\n"
    target.write_text(orig, encoding="utf-8")

    # Works for 1D (4,) -> (4,), but breaks 2D (4, 10) -> (40,)
    bad_2d_code = (
        "import torch\n"
        "def transform_advantages(a: torch.Tensor, r: torch.Tensor) -> torch.Tensor:\n"
        "    return a.reshape(-1)\n"
        "def schedule_kl_beta(b: float, s: int, t: int) -> float:\n"
        "    return max(0.0, float(b))\n"
    )
    coder = CodingAgent(repo_root=tmp_path)
    hyp = HypothesisCard(
        hypothesis_id="h_bad_2d",
        category="posttrain",
        title="1d-only transform_advantages",
        motivation="test",
        target_file="configs/p1_smoke.yaml",
        code_edits=[{"file": "posttrain/evolvable_strategy.py", "content": bad_2d_code}],
    )
    plan, _ = coder.prepare_patch(hyp, base_cfg={}, run_dir=tmp_path / "r_bad_2d")
    assert plan.validated
    ok, backups, msg = coder.apply_and_verify_code_edits(plan, repo_root=tmp_path)
    assert not ok and backups == {} and "2D shape mismatch" in msg
    assert target.read_text(encoding="utf-8") == orig
