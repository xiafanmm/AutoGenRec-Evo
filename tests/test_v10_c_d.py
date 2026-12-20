"""Unit & smoke tests for AutoGenRec-Evo v1.0 Wave 2: Pillar C (Multi-Turn RL) + Pillar D (Scaling Law)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from eval_multiturn.horizon_grpo import (
    HorizonAwareGRPOTrainer,
    HorizonSessionAdapter,
    compute_survival_return_to_go,
    feasible_quota_mask,
)
from eval_multiturn.session_mdp import MultiTurnSessionEnv, SessionSpec, SessionState
from models.genrec.model import GenRecDecoder
from models.genrec.trie import SemanticIDTrie
from models.rqvae.train_rqvae import AD_TOKEN_ID, BOS_TOKEN_ID, ORG_TOKEN_ID
from scripts.run_scaling_law import (
    MODEL_SIZE_SPECS,
    build_leakfree_train_subset,
    fit_power_law_loss,
    fit_power_law_utility,
    probe_zenodo_kuairand_1k,
)


class _ConstantMockSim(nn.Module):
    """Deterministic mock simulator for verifying exact MDP dynamics & monotonicity."""

    def __init__(self, click: float = 0.5, play: float = 10.0, hate: float = 0.02, ecpm: float = 2.0) -> None:
        super().__init__()
        self._dummy = nn.Parameter(torch.zeros(1))
        self.click = float(click)
        self.play = float(play)
        self.hate = float(hate)
        self.ecpm = float(ecpm)

    def forward(self, x: torch.Tensor, is_ad: torch.Tensor) -> Dict[str, torch.Tensor]:
        n = x.shape[0]
        return {
            "click_prob": torch.full((n,), self.click, device=x.device),
            "play_time": torch.full((n,), self.play, device=x.device),
            "hate_prob": torch.full((n,), self.hate, device=x.device),
            "ecpm_proxy": torch.full((n,), self.ecpm, device=x.device) * is_ad.float(),
        }


def test_pillar_c_multiturn_mdp_retention_monotonicity_and_repeat_decay() -> None:
    """High ad load must increase exit prob & lower retention; repeating items must reduce LTV."""
    user_features = np.zeros((4, 8), dtype=np.float32)
    item_features = np.zeros((60, 6), dtype=np.float32)
    item_is_ad = np.zeros(60, dtype=np.int64)
    item_is_ad[50:] = 1  # items 0..49 organic, 50..59 ads

    sim = _ConstantMockSim(click=0.5, play=12.0, hate=0.02, ecpm=2.0)
    sim_cfg = {
        "fatigue_alpha": 0.15,
        "consecutive_ad_penalty": 0.20,
        "utility_weights": {"watch_time": 1.0, "ecpm": 0.8, "hate_penalty": 4.0},
    }
    spec = SessionSpec(num_turns=5, gamma=0.90)
    assert len(spec.sha256_hash()) == 64
    assert spec.sha256_hash() == SessionSpec(num_turns=5, gamma=0.90).sha256_hash()

    env = MultiTurnSessionEnv(sim, user_features, item_features, item_is_ad, sim_cfg, spec=spec)
    users = [0, 1, 2, 3]
    hists = {u: [BOS_TOKEN_ID] for u in users}

    # Low-ad fresh policy (1 ad/turn, fresh organic items each turn)
    def low_ad_fresh(states, turn):
        base = turn * 9
        return [[base + j for j in range(9)] + [50 + turn] for _ in states]

    # High-ad heavy policy (3 consecutive ads/turn, same items repeated)
    def high_ad_repeat(states, _turn):
        return [[0, 1, 2, 3, 4, 5, 6, 50, 51, 52] for _ in states]

    # Low-ad repeating policy (1 ad/turn, same items every turn)
    def low_ad_repeat(states, _turn):
        return [[0, 1, 2, 3, 4, 5, 6, 7, 8, 50] for _ in states]

    res_low_fresh = env.evaluate_policy_fn(users, hists, low_ad_fresh)
    res_low_rep = env.evaluate_policy_fn(users, hists, low_ad_repeat)
    res_high_rep = env.evaluate_policy_fn(users, hists, high_ad_repeat)

    assert res_low_fresh["retention_5turn"] > res_high_rep["retention_5turn"]
    assert res_low_fresh["avg_session_len"] > res_high_rep["avg_session_len"]
    assert res_low_fresh["ltv"] > res_low_rep["ltv"] > res_high_rep["ltv"]
    assert res_low_fresh["ad_ratio_ok"] is True
    assert res_high_rep["ad_ratio_ok"] is False


def test_pillar_c_horizon_grpo_quota_feasibility_and_gradients() -> None:
    """Verify feasible_quota_mask guarantees session ad bounds and HorizonAwareGRPOTrainer updates weights."""
    # At turn 2 with 0 ads so far (T=5, K=10, min=5 ads), action 0 is infeasible (0 + 0 + 4 < 5)
    st = SessionState(user_id=0, turn=2, history_tokens=[BOS_TOKEN_ID], total_ads=0, total_slots=20)
    mask = feasible_quota_mask(st, num_turns=5, top_k=10, ad_ratio_min=0.10, ad_ratio_max=0.20)
    assert mask == [False, True, True]

    # Verify survival-weighted Return-to-Go shape & finiteness
    rtg = compute_survival_return_to_go(
        np.array([[10.0, 10.0, 10.0], [5.0, 5.0, 5.0]]),
        np.array([[1.0, 0.9, 0.8], [1.0, 0.5, 0.2]]),
        gamma=0.90,
        retention_bonus_weight=4.0,
    )
    assert rtg.shape == (2, 3) and rtg[0, 0] > rtg[1, 0]

    # Tiny HorizonAwareGRPOTrainer gradient step check
    sid_items: Dict[str, Dict] = {}
    trie = SemanticIDTrie()
    for i in range(24):
        is_ad = 1 if i >= 18 else 0
        toks = [AD_TOKEN_ID if is_ad else ORG_TOKEN_ID, 5 + (i % 6), 11 + (i // 6)]
        sid_items[str(i)] = {"item_id": i, "token_ids": toks}
        trie.insert(toks, i)

    policy = GenRecDecoder(vocab_size=24, d_model=16, n_heads=2, n_layers=1, d_ff=32, max_seq_len=64)
    adapter = HorizonSessionAdapter(state_dim=4, d_model=16, hidden_dim=16)
    init_p = policy.token_emb.weight.detach().clone()
    init_q = adapter.quota_head[0].weight.detach().clone()

    uf = np.zeros((4, 8), dtype=np.float32)
    itf = np.zeros((24, 6), dtype=np.float32)
    is_ad = np.array([0] * 18 + [1] * 6, dtype=np.int64)
    env = MultiTurnSessionEnv(
        _ConstantMockSim(), uf, itf, is_ad,
        {"fatigue_alpha": 0.15, "consecutive_ad_penalty": 0.20, "utility_weights": {"watch_time": 1.0, "ecpm": 0.8, "hate_penalty": 4.0}},
        sid_items=sid_items, spec=SessionSpec(num_turns=3, gamma=0.90),
    )
    cfg = {"genrec": {"top_k": 5, "beam_size": 10, "temperature": 1.0, "ad_slot_strategy": "fatigue_aware"}}
    trainer = HorizonAwareGRPOTrainer(
        policy=policy, env=env, trie=trie, sid_items=sid_items,
        user_histories={0: [BOS_TOKEN_ID], 1: [BOS_TOKEN_ID]},
        device=torch.device("cpu"), cfg=cfg, adapter=adapter,
    )
    stats = trainer.train(epochs=1, group_size=2, max_train_users=2, lr=1e-2, quota_lr=5e-2)
    assert np.isfinite(stats["loss"]) and stats["grad_norm"] >= 0.0
    assert (not torch.allclose(init_p, policy.token_emb.weight)) or (not torch.allclose(init_q, adapter.quota_head[0].weight))


def test_pillar_d_model_sizes_power_law_fit_and_leakfree_subset() -> None:
    """Verify exact Small/Base/Large parameter tiers, leak-free subset stats, probe fallback & Power-Law R^2."""
    expected_m = {"small": 3.96, "base": 19.41, "large": 44.69}
    param_counts = {}
    for name, spec in MODEL_SIZE_SPECS.items():
        m = GenRecDecoder(vocab_size=1036, max_seq_len=320, user_feat_dim=16, **spec)
        cnt_m = m.count_parameters() / 1e6
        param_counts[name] = cnt_m
        assert abs(cnt_m - expected_m[name]) < 0.05, f"{name}: got {cnt_m:.2f}M, expected {expected_m[name]}M"
    assert param_counts["small"] < param_counts["base"] < param_counts["large"]

    # Zenodo probe skip / offline fallback must never crash
    pr_skip = probe_zenodo_kuairand_1k(skip_network_probe=True)
    assert pr_skip["mode"] == "kuairand_pure_3x3" and pr_skip["reachable"] is False
    pr_bad = probe_zenodo_kuairand_1k(url="http://127.0.0.1:1/nonexistent", timeout=0.5, skip_network_probe=False)
    assert pr_bad["mode"] == "kuairand_pure_3x3" and pr_bad["reachable"] is False

    # Power-law fitting on exact synthetic 3x3 grid must achieve R^2 >= 0.99
    ns, ds, ls, us = [], [], [], []
    for n in (4e6, 19e6, 45e6):
        for d in (1e5, 3.3e5, 1e6):
            ns.append(n)
            ds.append(d)
            ls.append(1.5 + 150.0 * (n ** -0.35) + 40.0 * (d ** -0.30))
            us.append(36.0 - 1200.0 * (n ** -0.35) - 300.0 * (d ** -0.30))
    lf = fit_power_law_loss(ns, ds, ls, steps=600)
    uf = fit_power_law_utility(ns, ds, us, steps=600)
    assert lf["r2"] >= 0.99
    assert uf["r2"] >= 0.99

    # Zero-leakage subset recomputation: 10% subset stats must differ from 100% stats when distribution shifts
    rng = np.random.default_rng(7)
    n_rows = 400
    df = pd.DataFrame(
        {
            "user_id": np.concatenate([np.arange(20).repeat(5), np.arange(20, 80).repeat(5)]),
            "item_id": np.concatenate([np.arange(10).repeat(10), np.arange(10, 60).repeat(6)]),
            "timestamp": np.arange(n_rows),
        }
    )
    uf_raw = rng.normal(size=(80, 8)).astype(np.float32)
    uf_raw[20:] += 5.0  # later users have shifted feature distribution
    itf_raw = rng.normal(size=(60, 6)).astype(np.float32)
    sub10 = build_leakfree_train_subset(df, uf_raw, itf_raw, frac=0.20)
    sub100 = build_leakfree_train_subset(df, uf_raw, itf_raw, frac=1.00)
    assert sub10["num_rows"] < sub100["num_rows"]
    assert sub10["user_feat_mean_l2"] != sub100["user_feat_mean_l2"]


def test_v10_wave2_end_to_end_smoke_clis(tmp_path: Path) -> None:
    """Run Pillar C (--smoke) and Pillar D (--smoke --skip-network-probe) CLIs end-to-end."""
    mt_out = tmp_path / "mt_report"
    proc_mt = subprocess.run(
        [sys.executable, "scripts/run_multiturn_rl.py", "--smoke", "--turns", "5", "--output", str(mt_out)],
        capture_output=True, text=True, timeout=180,
    )
    assert proc_mt.returncode == 0, f"Multi-turn smoke failed: {proc_mt.stderr[-500:]}"
    mt_json = json.loads(Path(f"{mt_out}.json").read_text(encoding="utf-8"))
    assert Path(f"{mt_out}.md").exists()
    assert "B0_PLE_Myopic" in mt_json["systems"]
    assert "Myopic_GRPO" in mt_json["systems"]
    assert "Horizon_Aware_GRPO" in mt_json["systems"]
    hor_ltv = mt_json["systems"]["Horizon_Aware_GRPO"]["primary"]["ltv"]
    myo_ltv = mt_json["systems"]["Myopic_GRPO"]["primary"]["ltv"]
    assert hor_ltv > myo_ltv
    assert mt_json["systems"]["Horizon_Aware_GRPO"]["primary"]["ad_ratio_ok"] is True

    sc_out = tmp_path / "scaling_report"
    proc_sc = subprocess.run(
        [
            sys.executable, "scripts/run_scaling_law.py",
            "--smoke", "--skip-network-probe", "--output", str(sc_out),
        ],
        capture_output=True, text=True, timeout=180,
    )
    assert proc_sc.returncode == 0, f"Scaling law smoke failed: {proc_sc.stderr[-500:]}"
    sc_json = json.loads(Path(f"{sc_out}.json").read_text(encoding="utf-8"))
    assert Path(f"{sc_out}.md").exists()
    assert sc_json["zenodo_probe"]["mode"] == "kuairand_pure_3x3"
    assert len(sc_json["matrix_results"]) == 4
    assert np.isfinite(sc_json["power_law_loss"]["r2"])
    assert len(sc_json["codebook_comparison"]) >= 4
