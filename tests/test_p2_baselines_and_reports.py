"""Unit tests for P2 B0 PLE baseline, ablation summary/markdown, and resume figure/case study exporter."""

import json
from pathlib import Path

import torch

from models.baselines.ple_rerank import PLERerankModel, rule_mix_rank_slate
from scripts.export_resume_report import export_resume_artifacts
from scripts.run_p2_ablations import analyze_agent_trajectory, render_ablation_markdown


def test_ple_rerank_model_and_rule_mix_constraints() -> None:
    model = PLERerankModel(user_dim=8, item_dim=12, hidden_dim=32, num_experts=2)
    x = torch.randn(16, 8 + 12 + 1)
    is_ad = torch.tensor([0] * 12 + [1] * 4, dtype=torch.float32)
    out = model(x, is_ad)
    assert out["click_prob"].shape == (16,)
    assert out["play_time"].shape == (16,)
    assert out["hate_prob"].shape == (16,)
    assert out["ecpm_proxy"].shape == (16,)
    # Non-ad items must have zero ecpm_proxy
    assert torch.allclose(out["ecpm_proxy"][:12], torch.zeros(12))

    org_scored = [(i, float(20 - i)) for i in range(15)]
    ad_scored = [(100 + i, float(10 - i)) for i in range(5)]
    slate = rule_mix_rank_slate(
        org_scored, ad_scored, top_k=10, target_ad_slots=2, ad_slot_min=1, ad_slot_max=2
    )
    assert len(slate) == 10
    assert len(set(slate)) == 10
    ad_flags = [1 if iid >= 100 else 0 for iid in slate]
    ad_ratio = sum(ad_flags) / len(ad_flags)
    assert 0.10 <= ad_ratio <= 0.20
    for i in range(len(ad_flags) - 1):
        assert not (ad_flags[i] == 1 and ad_flags[i + 1] == 1)


def test_ablation_trajectory_analysis_and_resume_export(tmp_path: Path) -> None:
    traj_path = tmp_path / "trajectory.jsonl"
    recs = [
        {
            "round_idx": 1,
            "run_id": "r1",
            "decision": "KEEP",
            "gpu_hours_cumulative": 0.01,
            "hypothesis": {"category": "posttrain", "title": "GRPO baseline", "config_overrides": {"posttrain.method": "grpo"}},
            "eval_report": {
                "status": "COMPLETED",
                "anchor_verified": True,
                "local_verified": True,
                "offline": {"ndcg_at_10": 0.08, "hr_at_10": 0.26, "ips_ndcg_at_10": 0.025},
                "simulated_ab": {"composite_utility": 15.0, "sim_watch_time": 140.0, "sim_ecpm": 3.5, "hate_rate": 0.032, "ad_ratio": 0.2},
                "guardrails": {"all_passed": True},
            },
            "reflection": {"reason": "Baseline established", "git_action": "KEEP", "lesson": "GRPO works"},
            "promoted_skill": None,
        },
        {
            "round_idx": 2,
            "run_id": "r2",
            "decision": "DISCARD",
            "gpu_hours_cumulative": 0.02,
            "hypothesis": {"category": "decoding", "title": "High temp", "config_overrides": {"genrec.temperature": 1.8}},
            "eval_report": {
                "status": "COMPLETED",
                "anchor_verified": True,
                "local_verified": True,
                "offline": {"ndcg_at_10": 0.06, "hr_at_10": 0.22, "ips_ndcg_at_10": 0.020},
                "simulated_ab": {"composite_utility": 13.5, "sim_watch_time": 125.0, "sim_ecpm": 3.0, "hate_rate": 0.040, "ad_ratio": 0.2},
                "guardrails": {"all_passed": False},
            },
            "reflection": {"reason": "Guardrail violated: hate_rate", "git_action": "DRY_RUN_REVERT", "lesson": "Avoid high temperature"},
            "promoted_skill": None,
        },
        {
            "round_idx": 3,
            "run_id": "r3",
            "decision": "KEEP",
            "gpu_hours_cumulative": 0.03,
            "hypothesis": {"category": "posttrain", "title": "GRPO KL anneal", "config_overrides": {"posttrain.grpo_kl_beta": 0.03}},
            "eval_report": {
                "status": "COMPLETED",
                "anchor_verified": True,
                "local_verified": True,
                "offline": {"ndcg_at_10": 0.095, "hr_at_10": 0.30, "ips_ndcg_at_10": 0.030},
                "simulated_ab": {"composite_utility": 17.5, "sim_watch_time": 155.0, "sim_ecpm": 4.1, "hate_rate": 0.028, "ad_ratio": 0.2},
                "guardrails": {"all_passed": True},
            },
            "reflection": {"reason": "Utility improved +2.5", "git_action": "KEEP", "lesson": "Lower KL beta helps"},
            "promoted_skill": {"skill_id": "skill_abc", "name": "posttrain_grpo_kl_beta"},
        },
    ]
    with open(traj_path, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")

    diag = analyze_agent_trajectory(traj_path, target_utility=16.0)
    assert diag["rounds"] == 3
    assert diag["time_to_target_round"] == 3
    assert diag["best_utility_curve"] == [15.0, 15.0, 17.5]

    def _ms(v: float):
        return {"mean": v, "std": 0.0}

    def _agg(u: float, wt: float, ec: float, h: float, nd: float):
        return {
            "ndcg_at_10": _ms(nd),
            "hr_at_10": _ms(0.28),
            "ips_ndcg_at_10": _ms(0.025),
            "composite_utility": _ms(u),
            "sim_watch_time": _ms(wt),
            "sim_ecpm": _ms(ec),
            "hate_rate": _ms(h),
            "ad_ratio": _ms(0.2),
            "guardrails_all_passed": True,
            "num_seeds": 1,
        }

    summary = {
        "seeds": [42],
        "ablation_rounds": 3,
        "mock_llm": True,
        "models": {
            "b0": _agg(11.5, 120.0, 1.8, 0.055, 0.06),
            "b1": _agg(12.5, 130.0, 2.0, 0.050, 0.07),
            "b2_dpo": _agg(14.2, 135.0, 3.2, 0.036, 0.078),
            "b2_grpo": _agg(16.8, 150.0, 3.9, 0.029, 0.090),
        },
        "ablations": {
            "a0": {"label": "A0 (random)", "early_keep_rate": _ms(0.5), "late_keep_rate": _ms(0.0), "overall_keep_rate": _ms(0.33), "skills_count_mean": 0.0, "gpu_hours_mean": 0.03, "time_to_target_round_mean": None, "best_utility_curve": [14.0, 14.0, 14.0], "best_metrics_agg": _agg(14.0, 132.0, 3.1, 0.038, 0.075)},
            "a3": {"label": "A3 (full AutoGenRec-Evo)", "early_keep_rate": _ms(0.5), "late_keep_rate": _ms(0.5), "overall_keep_rate": _ms(0.67), "skills_count_mean": 1.0, "gpu_hours_mean": 0.03, "time_to_target_round_mean": 3.0, "best_utility_curve": [15.0, 15.0, 17.5], "best_metrics_agg": _agg(17.5, 155.0, 4.1, 0.028, 0.095)},
        },
        "trajectories": {"a3": [str(traj_path)]},
    }
    sum_path = tmp_path / "ablation_summary.json"
    sum_path.write_text(json.dumps(summary), encoding="utf-8")

    md = render_ablation_markdown(summary)
    assert "B0 (PLE" in md and "Ours (A3 AutoGenRec-Evo)" in md

    fig_dir = tmp_path / "figures"
    outs = export_resume_artifacts(sum_path, figures_dir=fig_dir)
    for k in ("pareto_frontier", "keep_rate_evolution", "ablation_comparison", "case_studies"):
        p = Path(outs[k])
        assert p.exists() and p.stat().st_size > 100
    cases_text = Path(outs["case_studies"]).read_text(encoding="utf-8")
    assert "失败归因与安全回滚" in cases_text and "skill_abc" in cases_text
