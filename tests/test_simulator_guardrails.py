"""Tests for Multi-Task PLE User Simulator fatigue decay and hard guardrails."""

import numpy as np
import torch

from eval_locked.user_simulator import MultiTaskPLEUserSimulator, run_simulated_ab


def _make_fixture():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    sim = MultiTaskPLEUserSimulator(user_dim=8, item_dim=12, hidden_dim=32, num_experts=2)
    user_feat = rng.normal(0, 1, size=(10, 8)).astype(np.float32)
    item_feat = rng.normal(0, 1, size=(30, 12)).astype(np.float32)
    # Items 0..19 organic, 20..29 ad
    item_is_ad = np.array([0] * 20 + [1] * 10, dtype=np.int64)
    sim_cfg = {
        "fatigue_alpha": 0.2,
        "consecutive_ad_penalty": 0.25,
        "utility_weights": {"watch_time": 1.0, "ecpm": 0.8, "hate_penalty": 4.0},
        "guardrails": {"ad_ratio_min": 0.10, "ad_ratio_max": 0.20, "max_hate_rate_delta": 0.0},
        "bootstrap_samples": 100,
    }
    return sim, user_feat, item_feat, item_is_ad, sim_cfg


def test_simulator_ad_fatigue_and_guardrails() -> None:
    sim, u_feat, i_feat, is_ad, cfg = _make_fixture()
    dev = torch.device("cpu")

    # Healthy slate: 2 non-consecutive ads out of 10 (ad_ratio=0.20)
    healthy_recs = {u: [0, 1, 2, 20, 3, 4, 5, 21, 6, 7] for u in range(10)}
    res_ok = run_simulated_ab(sim, healthy_recs, u_feat, i_feat, is_ad, cfg, dev)
    assert res_ok["guardrails"]["ad_ratio_ok"] is True
    assert res_ok["guardrails"]["all_passed"] is True
    assert abs(res_ok["simulated_ab"]["ad_ratio"] - 0.20) < 1e-6
    assert len(res_ok["simulated_ab"]["ci_95"]["composite_utility"]) == 2

    # Overloaded consecutive ads slate: 6 ads out of 10 (ad_ratio=0.60)
    spam_recs = {u: [20, 21, 22, 23, 24, 25, 0, 1, 2, 3] for u in range(10)}
    res_spam = run_simulated_ab(
        sim,
        spam_recs,
        u_feat,
        i_feat,
        is_ad,
        cfg,
        dev,
        baseline_hate_rate=res_ok["simulated_ab"]["hate_rate"],
    )
    assert res_spam["guardrails"]["ad_ratio_ok"] is False
    assert res_spam["guardrails"]["all_passed"] is False
    # Ad fatigue must reduce watch time and increase hate rate
    assert res_spam["simulated_ab"]["sim_watch_time"] < res_ok["simulated_ab"]["sim_watch_time"]
    assert res_spam["simulated_ab"]["hate_rate"] > res_ok["simulated_ab"]["hate_rate"]
    assert res_spam["guardrails"]["hate_rate_ok"] is False


def test_b2_identical_repro_hate_rate_does_not_false_trigger() -> None:
    sim, u_feat, i_feat, is_ad, cfg = _make_fixture()
    dev = torch.device("cpu")
    recs = {u: [0, 1, 2, 20, 3, 4, 5, 21, 6, 7] for u in range(10)}

    run1 = run_simulated_ab(sim, recs, u_feat, i_feat, is_ad, cfg, dev)
    saved_rounded_hate = run1["simulated_ab"]["hate_rate"]

    # Run 2 with exact same slates and 6-decimal rounded baseline_hate_rate from best_state.json
    run2 = run_simulated_ab(
        sim, recs, u_feat, i_feat, is_ad, cfg, dev, baseline_hate_rate=saved_rounded_hate
    )
    assert run2["guardrails"]["hate_rate_ok"] is True
    assert run2["guardrails"]["all_passed"] is True
