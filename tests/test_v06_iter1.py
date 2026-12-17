"""Unit tests for AutoGenRec-Evo v0.6 Step 0 (Oracle Upper Bound) and Iter-1 (Item-Level GRPO + Fatigue-Aware Slots)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from eval_locked.user_simulator import MultiTaskPLEUserSimulator
from models.genrec.model import GenRecDecoder
from models.genrec.trie import SemanticIDTrie, _interleave_mix_slate, _select_ad_positions
from models.rqvae.train_rqvae import AD_TOKEN_ID, BOS_TOKEN_ID, ORG_TOKEN_ID, PAD_TOKEN_ID
from models.utils import save_json
from posttrain.grpo import GRPOTrainer, compute_grpo_loss
from posttrain.interfaces import PostTrainConfig
from posttrain.reward import (
    SimulatorRewardScorer,
    compute_item_logprobs_batch,
    slate_to_token_ids,
)
from scripts.diagnose_oracle_upper_bound import (
    decide_recommended_action,
    diagnose_oracle_upper_bound,
    format_markdown_report,
)


def _build_tiny_env():
    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    num_users, num_items, u_dim, i_dim = 6, 20, 8, 8
    user_features = rng.normal(size=(num_users, u_dim)).astype(np.float32)
    item_features = rng.normal(size=(num_items, i_dim)).astype(np.float32)
    item_is_ad = np.array([1 if i >= 15 else 0 for i in range(num_items)], dtype=np.int64)

    sim = MultiTaskPLEUserSimulator(user_dim=u_dim, item_dim=i_dim, hidden_dim=16, num_experts=2)
    sim_cfg = {
        "fatigue_alpha": 0.15,
        "consecutive_ad_penalty": 0.20,
        "utility_weights": {"watch_time": 1.0, "ecpm": 0.8, "hate_penalty": 4.0},
        "guardrails": {"ad_ratio_min": 0.10, "ad_ratio_max": 0.20, "max_hate_rate_delta": 0.0},
        "bootstrap_samples": 20,
    }

    sid_items = {}
    for iid in range(num_items):
        ttype = AD_TOKEN_ID if item_is_ad[iid] == 1 else ORG_TOKEN_ID
        c0 = 4 + (iid % 4)
        c1 = 8 + ((iid // 4) % 4)
        c2 = 12 + (iid % 4)
        c3 = 16 + (iid // 4)
        sid_items[str(iid)] = {"item_id": iid, "token_ids": [ttype, c0, c1, c2, c3]}
    sid_payload = {"vocab_size": 32, "tokens_per_item": 5, "items": sid_items}
    trie = SemanticIDTrie.from_sid_payload(sid_payload)

    model = GenRecDecoder(
        vocab_size=32, d_model=32, n_heads=4, n_layers=1, d_ff=64, max_seq_len=96, dropout=0.0, pad_token_id=PAD_TOKEN_ID
    )
    histories = {u: [BOS_TOKEN_ID] + sid_items[str(u % 10)]["token_ids"] for u in range(num_users)}
    return user_features, item_features, item_is_ad, sim, sim_cfg, sid_payload, trie, model, histories


def test_v06_ad_slot_strategies_and_nonconsec() -> None:
    org_cands = [(i, -0.1 * i) for i in range(10)]
    ad_cands = [(100 + i, -0.2 * i) for i in range(4)]

    p_fixed = _select_ad_positions(10, 2, ad_slot_strategy="fixed_interleave")
    assert p_fixed == {3, 6}

    p_late = _select_ad_positions(10, 2, ad_slot_strategy="late_nonconsec")
    assert p_late == {7, 9}

    p_fat = _select_ad_positions(
        10, 2, ad_slot_strategy="fatigue_aware",
        org_scores=[s for _, s in org_cands[:8]], ad_scores=[s for _, s in ad_cands[:2]],
    )
    assert len(p_fat) == 2
    sorted_p = sorted(p_fat)
    assert sorted_p[1] - sorted_p[0] >= 2
    assert sorted_p[0] >= 5  # fatigue-aware places ads in the second half to protect organic watch time

    for strat in ("fixed_interleave", "late_nonconsec", "fatigue_aware"):
        slate = _interleave_mix_slate(org_cands, ad_cands, top_k=10, target_ad_slots=2, ad_slot_min=1, ad_slot_max=2, ad_slot_strategy=strat)
        assert len(slate) == 10
        ad_idx = [i for i, iid in enumerate(slate) if iid >= 100]
        assert len(ad_idx) == 2 and ad_idx[1] - ad_idx[0] >= 2

    with pytest.raises(ValueError, match="Unsupported ad_slot_strategy"):
        _select_ad_positions(10, 2, ad_slot_strategy="unknown_mode")


def test_v06_score_slates_per_item_additive_decomposition() -> None:
    u_feat, i_feat, is_ad, sim, sim_cfg, _sid, _trie, _model, _hist = _build_tiny_env()
    scorer = SimulatorRewardScorer(sim, u_feat, i_feat, is_ad, sim_cfg, device=torch.device("cpu"))
    slates = [
        [0, 1, 2, 15, 3, 4, 16, 5, 6, 7],
        [0, 1, 2, 3, 4, 5, 6, 15, 7, 16],
        [8, 9, 10, 11, 12, 13, 14, 17, 0, 18],
    ]
    uids = [0, 0, 1]
    scalar_rewards = np.asarray(scorer.score_slates(uids, slates), dtype=np.float32)
    item_utils, item_hates, item_ads = scorer.score_slates_per_item(uids, slates)

    assert item_utils.shape == (3, 10)
    assert item_hates.shape == (3, 10)
    assert item_ads.shape == (3, 10)
    assert np.isfinite(item_utils).all() and np.isfinite(item_hates).all()
    assert np.allclose(item_utils.sum(axis=-1), scalar_rewards, atol=1e-5)
    assert item_ads[0, 3] == 1.0 and item_ads[1, 7] == 1.0 and item_ads[1, 9] == 1.0


def test_v06_compute_item_logprobs_batch_matches_independent_inference() -> None:
    _u, _i, _ad, _sim, _scfg, sid_payload, _trie, model, histories = _build_tiny_env()
    device = torch.device("cpu")
    model.eval()
    ctx = histories[0]
    slates = [
        [0, 1, 2, 15, 3, 4, 16, 5, 6, 7],
        [0, 2, 1, 16, 3, 5, 15, 4, 6, 8],  # deliberate overlapping items across slates
    ]
    slate_toks = [slate_to_token_ids(s, sid_payload["items"]) for s in slates]

    lps = compute_item_logprobs_batch(model, ctx, slate_toks, device, tokens_per_item=5)
    assert lps.shape == (2, 10)
    assert torch.isfinite(lps).all()

    # Verify exact equality against independent single-item forward log P(item | ctx)
    for g, s in enumerate(slates):
        for k, iid in enumerate(s):
            toks = sid_payload["items"][str(iid)]["token_ids"]
            inp = torch.tensor([ctx + toks[:-1]], dtype=torch.long)
            tgt = torch.tensor([toks], dtype=torch.long)
            logits, _ = model(inp)
            lp = torch.nn.functional.log_softmax(logits.float(), dim=-1)
            ref = lp[0, len(ctx) - 1 : len(ctx) - 1 + 5].gather(-1, tgt[0].unsqueeze(-1)).mean()
            assert torch.allclose(lps[g, k], ref, atol=1e-5)

    # Verify gradient flow
    model.train()
    lps_grad = compute_item_logprobs_batch(model, ctx, slate_toks, device, tokens_per_item=5)
    lps_grad.sum().backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_v06_item_level_grpo_loss_and_trainer_step() -> None:
    u_feat, i_feat, is_ad, sim, sim_cfg, sid_payload, trie, model, histories = _build_tiny_env()
    device = torch.device("cpu")

    # Unit check on compute_grpo_loss(credit_mode="item_level") including zero-variance slot
    new_lp = torch.randn((4, 10), requires_grad=True)
    old_lp = new_lp.detach().clone() - 0.05
    ref_lp = new_lp.detach().clone() - 0.02
    rewards = torch.randn((4, 10))
    rewards[:, 0] = 1.5  # zero variance column must not produce NaN
    loss, diag = compute_grpo_loss(new_lp, old_lp, ref_lp, rewards, credit_mode="item_level")
    assert torch.isfinite(loss) and diag["kl"] >= -1e-7
    loss.backward()
    assert new_lp.grad is not None and torch.isfinite(new_lp.grad).all()

    # End-to-end GRPOTrainer step in item_level + late_nonconsec mode
    scorer = SimulatorRewardScorer(sim, u_feat, i_feat, is_ad, sim_cfg, device=device)
    cfg = {
        "genrec": {
            "top_k": 10,
            "target_ad_slots": 2,
            "ad_slot_min": 1,
            "ad_slot_max": 2,
            "ad_slot_strategy": "late_nonconsec",
        },
        "posttrain": {
            "max_train_users": 3,
            "grad_accum_steps": 1,
            "sampling_temperature": 1.1,
            "grpo_credit_mode": "item_level",
        },
    }
    before = model.token_emb.weight.detach().clone()
    trainer = GRPOTrainer(model, scorer, trie, sid_payload["items"], histories, device, cfg)
    stats = trainer.train(PostTrainConfig(algorithm="grpo", group_size=3, epochs=1, lr=1e-3, credit_mode="item_level"))
    after = model.token_emb.weight.detach()
    assert stats["credit_mode"] == "item_level"
    assert stats["ad_slot_strategy"] == "late_nonconsec"
    assert np.isfinite(stats["grpo_loss"]) and np.isfinite(stats["grpo_kl"])
    assert not torch.allclose(before, after)


def test_v06_step0_oracle_ceiling_and_routing_gate(tmp_path: Path) -> None:
    # Verify all 4 routing branches
    assert decide_recommended_action(0.5, 0.2, 0.3, None) == "STOP_LOSS_SATURATED"
    assert decide_recommended_action(3.0, 1.0, 2.0, 0.42) == "STOP_LOSS_GOODHART"
    assert decide_recommended_action(1.5, 1.1, 0.4, 0.80) == "PRIORITIZE_SLOT_AND_JUDGE"
    assert decide_recommended_action(2.5, 0.5, 2.0, 0.85) == "RUN_FULL_V06_PIPELINE"

    # End-to-end Oracle diagnosis on tiny synthetic workspace
    u_feat, i_feat, is_ad, sim, sim_cfg, sid_payload, _trie, model, _hist = _build_tiny_env()
    data_dir, sim_dir, rq_dir, gen_dir = tmp_path / "data", tmp_path / "sim", tmp_path / "rq", tmp_path / "gen"
    for d in (data_dir, sim_dir, rq_dir, gen_dir):
        d.mkdir(parents=True)

    np.save(data_dir / "user_features.npy", u_feat)
    np.save(data_dir / "item_features.npy", i_feat)
    pd.DataFrame({"item_id": np.arange(len(is_ad)), "is_ad": is_ad}).to_csv(data_dir / "items.csv", index=False)
    rows = [{"user_id": u, "item_id": u % 10, "click": 1, "play_time": 10.0, "timestamp": t} for u in range(6) for t in range(3)]
    pd.DataFrame(rows).to_csv(data_dir / "train_interactions.csv", index=False)
    pd.DataFrame(rows).to_csv(data_dir / "test_interactions.csv", index=False)
    pd.DataFrame(rows).to_csv(data_dir / "rand_ope_interactions.csv", index=False)

    torch.save(
        {"state_dict": sim.state_dict(), "user_dim": u_feat.shape[1], "item_dim": i_feat.shape[1], "hidden_dim": 16, "num_experts": 2, "dropout": 0.1},
        sim_dir / "user_simulator.pt",
    )
    save_json(sid_payload, rq_dir / "semantic_ids.json")
    torch.save(model.state_dict(), gen_dir / "genrec_sft.pt")

    cfg = {
        "seed": 42,
        "device": "cpu",
        "paths": {"data_dir": str(data_dir), "simulator_dir": str(sim_dir), "rqvae_dir": str(rq_dir), "genrec_dir": str(gen_dir), "posttrain_dir": str(tmp_path / "pt")},
        "data": {"max_history_len": 8},
        "simulator": sim_cfg,
        "genrec": {"d_model": 32, "n_heads": 4, "n_layers": 1, "d_ff": 64, "max_seq_len": 96, "dropout": 0.0, "top_k": 10, "temperature": 1.0},
    }
    diag = diagnose_oracle_upper_bound(cfg, num_users=4, baseline_utility=0.0, beam_pool_size=12, batch_size=256)
    for key in (
        "baseline_a3_utility", "oracle_1_fixed_slot", "oracle_2_joint_slot", "oracle_3_beam_rerank",
        "best_ad_layout", "headroom_total", "headroom_slot", "headroom_policy",
        "blind_judge_b_spearman_rho", "recommended_action", "stop_loss_triggered",
    ):
        assert key in diag
    assert diag["oracle_2_joint_slot"] >= diag["oracle_1_fixed_slot"] - 1e-6
    assert diag["oracle_3_beam_rerank"] is not None
    md = format_markdown_report(diag)
    assert "Oracle-1" in md and "Oracle-2" in md and "Oracle-3" in md
