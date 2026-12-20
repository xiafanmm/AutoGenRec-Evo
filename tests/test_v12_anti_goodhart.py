"""Unit and integration tests for v1.2 Anti-Goodhart (Unbiased OPE, Ensemble LCB-GRPO, H2)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from data.preprocess import generate_synthetic_smoke
from eval_ope.unbiased_ope import (
    compute_effective_sample_size,
    compute_item_slot_utility,
    compute_real_test_ranking_metrics,
    evaluate_policy_unbiased_ope,
)
from models.genrec.model import GenRecDecoder
from models.genrec.trie import (
    SemanticIDTrie,
    trie_constrained_mix_decode,
    trie_constrained_mix_decode_batch,
)
from models.rqvae.train_rqvae import (
    AD_TOKEN_ID,
    BOS_TOKEN_ID,
    ORG_TOKEN_ID,
    PAD_TOKEN_ID,
    assign_semantic_ids,
    train_rqvae_pipeline,
)
from models.utils import load_config, load_json
from posttrain.ensemble_lcb import (
    EnsembleLCBRewardScorer,
    load_ensemble_simulators,
    train_ensemble_simulators,
)
from posttrain.grpo import GRPOTrainer
from posttrain.interfaces import PostTrainConfig
from posttrain.reward import sample_candidate_slates_batch
from scripts.run_v12_anti_goodhart import _prepare_smoke_cfg, run_v12_suite


def test_ope_ips_snips_dr_mathematical_unbiasedness() -> None:
    """Verify IPS/SNIPS/DR unbiasedness on known ground truth, including both DR double-robustness regimes."""
    rng = np.random.default_rng(12345)
    num_users, num_items, top_k = 30, 20, 4
    true_play = rng.uniform(2.0, 25.0, size=(num_users, num_items))
    true_ecpm = rng.uniform(0.0, 2.0, size=(num_users, num_items))
    true_hate = rng.uniform(0.0, 0.05, size=(num_users, num_items))
    true_slot_u = compute_item_slot_utility(true_play, true_ecpm, true_hate, top_k=top_k)

    # Policy recommends top-K items per user by true_slot_u
    recs = {u: np.argsort(-true_slot_u[u])[:top_k].tolist() for u in range(num_users)}
    true_slate_val = float(np.mean([true_slot_u[u, recs[u]].sum() for u in range(num_users)]))
    true_item_val = true_slate_val / float(top_k)

    # Sample uniform-random exposures with exact logging propensity 1 / num_items
    n_logs = 24000
    u_logs = rng.integers(0, num_users, size=n_logs)
    i_logs = rng.integers(0, num_items, size=n_logs)
    rand_df = pd.DataFrame(
        {
            "user_id": u_logs,
            "item_id": i_logs,
            "click": (rng.random(n_logs) < 0.4).astype(np.int64),
            "play_time": true_play[u_logs, i_logs],
            "hate": true_hate[u_logs, i_logs],
            "ecpm_proxy": true_ecpm[u_logs, i_logs],
            "is_ad": np.zeros(n_logs, dtype=np.int64),
            "is_rand": np.ones(n_logs, dtype=np.int64),
            "propensity": np.full(n_logs, 1.0 / num_items, dtype=np.float64),
        }
    )

    # Regime A: Exact propensity + severely biased DM (+12.5 shift) -> IPS, SNIPS, DR all unbiased!
    def biased_dm(us: np.ndarray, its: np.ndarray) -> dict[str, np.ndarray]:
        return {
            "utility": true_slot_u[us, its] + 12.5,
            "click": np.full(len(us), 0.9),
            "play_time": true_play[us, its] + 20.0,
            "hate": np.zeros(len(us)),
            "ecpm_proxy": true_ecpm[us, its] + 5.0,
        }

    res_a = evaluate_policy_unbiased_ope(
        recommendations=recs, rand_ope_df=rand_df, direct_model=biased_dm,
        top_k=top_k, clip_max=100.0, n_bootstrap=100, seed=42,
    )
    su = res_a["slate_utility"]
    assert abs(su["ips"] - true_slate_val) / true_slate_val < 0.05
    assert abs(su["snips"] - true_slate_val) / true_slate_val < 0.05
    assert abs(su["dr"] - true_slate_val) / true_slate_val < 0.05
    assert abs(res_a["item_utility"]["dr"] - true_item_val) / true_item_val < 0.05

    # Regime B: Misspecified propensity (2.5x wrong) + exact DM -> DR stays exact while IPS is biased!
    bad_prop_df = rand_df.copy()
    bad_prop_df["propensity"] = bad_prop_df["propensity"] * 2.5

    def exact_dm(us: np.ndarray, its: np.ndarray) -> dict[str, np.ndarray]:
        return {
            "utility": true_slot_u[us, its],
            "click": np.full(len(us), 0.4),
            "play_time": true_play[us, its],
            "hate": true_hate[us, its],
            "ecpm_proxy": true_ecpm[us, its],
        }

    res_b = evaluate_policy_unbiased_ope(
        recommendations=recs, rand_ope_df=bad_prop_df, direct_model=exact_dm,
        top_k=top_k, clip_max=100.0, n_bootstrap=60, seed=42,
    )
    emp_slate_val = float(np.mean([true_slot_u[u, recs[u]].sum() for u in u_logs]))
    assert abs(res_b["slate_utility"]["dr"] - emp_slate_val) < 1e-4
    assert abs(res_b["slate_utility"]["dr"] - true_slate_val) / true_slate_val < 0.01
    assert abs(res_b["slate_utility"]["ips"] - true_slate_val) > 0.3 * true_slate_val


def test_ope_bootstrap_ci_ess_and_leakage_guard() -> None:
    """Verify Kish ESS exact values, Bootstrap 95% CI ordering, test NDCG/Recall, and is_rand guard."""
    assert compute_effective_sample_size(np.array([5.0, 5.0, 5.0, 5.0])) == pytest.approx(4.0)
    assert compute_effective_sample_size(np.array([10.0, 1.0, 0.0])) < 2.0
    assert compute_effective_sample_size(np.array([0.0, 0.0])) == 0.0

    # Real test NDCG@10 and Recall@10 exact calculation
    recs = {0: [10, 11, 12, 13], 1: [20, 21, 22, 23]}
    test_df = pd.DataFrame(
        {
            "user_id": [0, 0, 1, 1],
            "item_id": [10, 99, 21, 23],
            "click": [1, 1, 1, 1],
        }
    )
    rt = compute_real_test_ranking_metrics(recs, test_df, k=4, n_bootstrap=60, seed=7)
    assert rt["recall_at_10"] == pytest.approx(0.75, abs=1e-5)  # (0.5 + 1.0) / 2
    assert rt["hr_at_10"] == pytest.approx(1.0, abs=1e-5)
    assert 0.5 < rt["ndcg_at_10"] < 1.0
    assert rt["ci_95"]["ndcg_at_10"][0] <= rt["ndcg_at_10"] <= rt["ci_95"]["ndcg_at_10"][1]

    # Non-random logs must be rejected
    bad_df = pd.DataFrame(
        {
            "user_id": [0], "item_id": [10], "click": [1], "play_time": [5.0],
            "hate": [0], "propensity": [0.1], "is_rand": [0],
        }
    )
    with pytest.raises(ValueError, match="non-random rows"):
        evaluate_policy_unbiased_ope(recs, bad_df, top_k=4)


def test_ensemble_lcb_monotonicity_and_zero_leakage(tmp_path: Path) -> None:
    """Verify K=5 heterogeneous bootstrap ensemble has zero test/rand_ope leakage and monotone LCB."""
    cfg = load_config("configs/p1_smoke.yaml")
    data_dir = tmp_path / "data"
    generate_synthetic_smoke(cfg, data_dir)
    train_df = pd.read_csv(data_dir / "train_interactions.csv")
    rand_ope_df = pd.read_csv(data_dir / "rand_ope_interactions.csv")
    items_df = pd.read_csv(data_dir / "items.csv")
    user_features = np.load(data_dir / "user_features.npy")
    item_features = np.load(data_dir / "item_features.npy")
    item_is_ad = items_df["is_ad"].to_numpy(dtype=np.int64)
    device = torch.device("cpu")

    # Leakage guard: passing rand_ope rows into ensemble training must raise ValueError
    leaked_df = pd.concat([train_df.head(32), rand_ope_df.head(8)], ignore_index=True)
    with pytest.raises(ValueError, match="Leakage guard"):
        train_ensemble_simulators(
            train_df=leaked_df, user_features=user_features, item_features=item_features,
            device=device, num_members=3, epochs=1,
        )

    ens_dir = tmp_path / "ens"
    models, meta = train_ensemble_simulators(
        train_df=train_df, user_features=user_features, item_features=item_features,
        device=device, num_members=5, hidden_dim=32, epochs=2, batch_size=128,
        seed=42, output_dir=ens_dir,
    )
    assert len(models) == 5
    assert meta["trained_splits"] == ["train"]
    assert meta["test_touched"] is False
    assert meta["rand_ope_touched"] is False

    # Checkpoint round-trip
    loaded_models, _ = load_ensemble_simulators(ens_dir / "ensemble_simulators.pt", device=device)
    assert len(loaded_models) == 5

    scorer = EnsembleLCBRewardScorer(
        simulators=loaded_models, user_features=user_features, item_features=item_features,
        item_is_ad=item_is_ad, sim_cfg=cfg["simulator"], lcb_beta=0.0, device=device,
    )
    uids = [0, 1, 2, 3, 4, 5]
    slates = [list(range(u * 10, u * 10 + 10)) for u in uids]

    r0, r_mean, r_std, _ = scorer.score_slates_with_uncertainty(uids, slates, lcb_beta=0.0)
    r05 = np.asarray(scorer.score_slates(uids, slates, lcb_beta=0.5))
    r10 = np.asarray(scorer.score_slates(uids, slates, lcb_beta=1.0))
    r20 = np.asarray(scorer.score_slates(uids, slates, lcb_beta=2.0))

    assert np.allclose(r0, r_mean, atol=1e-5)
    assert float(r_std.mean()) > 0.0  # Diverse bootstrap/heterogeneous ensemble has nonzero uncertainty
    assert np.all(r0 >= r05) and np.all(r05 >= r10) and np.all(r10 >= r20)
    assert float(r20.mean()) < float(r0.mean())

    # Item-level LCB monotonicity
    i0, i_mean, i_std, _, _ = scorer.score_slates_per_item_with_uncertainty(uids, slates, lcb_beta=0.0)
    i1, _, _, _, _ = scorer.score_slates_per_item_with_uncertainty(uids, slates, lcb_beta=1.0)
    assert np.allclose(i0, i_mean, atol=1e-5)
    assert float(i_std.mean()) > 0.0
    assert np.all(i0 >= i1)

    # Verify GRPOTrainer integrates EnsembleLCBRewardScorer cleanly with lcb_beta=1.0
    trie, sid, policy, _ = _build_tiny_trie_and_model(num_items=len(item_is_ad), num_ads=int(item_is_ad.sum()))
    histories = {u: [BOS_TOKEN_ID] + sid["items"][str(u % len(item_is_ad))]["token_ids"] for u in range(8)}
    before_w = policy.token_emb.weight.detach().clone()
    g_cfg = {
        "genrec": {"top_k": 10, "target_ad_slots": 2, "ad_slot_min": 1, "ad_slot_max": 2, "eval_batch_size": 8},
        "posttrain": {"max_train_users": 6, "lcb_beta": 1.0, "grpo_credit_mode": "slate_level"},
    }
    stats = GRPOTrainer(policy, scorer, trie, sid["items"], histories, device, g_cfg).train(
        PostTrainConfig(algorithm="grpo", group_size=3, epochs=1, lr=1e-3, lcb_beta=1.0)
    )
    assert stats["lcb_beta"] == 1.0
    assert stats["ensemble_size"] == 5
    assert stats["mean_epistemic_std"] > 0.0
    assert np.isfinite(stats["grpo_loss"])
    assert not torch.allclose(before_w, policy.token_emb.weight.detach())


def _build_tiny_trie_and_model(num_items: int = 40, num_ads: int = 10) -> tuple[SemanticIDTrie, dict, GenRecDecoder, np.ndarray]:
    rng = np.random.default_rng(7)
    codes = rng.integers(0, 8, size=(num_items, 3), dtype=np.int64)
    vtypes = ["AD" if i < num_ads else "NORMAL" for i in range(num_items)]
    sid_payload, _ = assign_semantic_ids(codes, vtypes, codebook_size=8)
    trie = SemanticIDTrie.from_sid_payload(sid_payload)
    model = GenRecDecoder(
        vocab_size=int(sid_payload["vocab_size"]),
        d_model=32, n_heads=2, n_layers=1, d_ff=64, max_seq_len=96, pad_token_id=PAD_TOKEN_ID,
    )
    is_ad = np.array([1 if v == "AD" else 0 for v in vtypes], dtype=np.int64)
    return trie, sid_payload, model, is_ad


def test_learned_dynamic_slot_hard_guardrails_and_model_responsiveness() -> None:
    """Verify learned_dynamic obeys ad_ratio <= 0.20 & 0 consecutive ads even under adversarial AD bias."""
    trie, sid, model, is_ad = _build_tiny_trie_and_model(num_items=40, num_ads=12)
    tpi = int(sid["tokens_per_item"])
    dev = torch.device("cpu")
    ctxs = {u: [BOS_TOKEN_ID] + sid["items"][str(u + 12)]["token_ids"] for u in range(10)}

    # Adversarial +15.0 AD bias: model strongly wants <AD> at every slot -> hard guardrails MUST hold!
    recs_adv = trie_constrained_mix_decode_batch(
        model=model, user_contexts=ctxs, trie=trie, top_k=10, beam_size=12,
        tokens_per_item=tpi, ad_slot_min=0, ad_slot_max=2, device=dev,
        slot_mode="learned_dynamic", ad_ratio_max=0.20, ad_logit_bias=15.0,
    )
    for uid, sl in recs_adv.items():
        assert len(sl) == 10 and len(set(sl)) == 10
        flags = [int(is_ad[i]) for i in sl]
        assert sum(flags) / 10.0 <= 0.20 + 1e-9
        assert sum(flags) == 2  # Maximizes ads up to hard cap when AD strongly preferred
        for a, b in zip(flags, flags[1:]):
            assert not (a == 1 and b == 1), f"Consecutive ads found for user {uid}: {flags}"

    # Strong negative AD bias with ad_slot_min=0 -> model dynamically chooses 0 ads!
    sl_org = trie_constrained_mix_decode(
        model=model, context_tokens=ctxs[0], trie=trie, top_k=10, beam_size=12,
        tokens_per_item=tpi, ad_slot_min=0, ad_slot_max=2, device=dev,
        slot_mode="learned_dynamic", ad_ratio_max=0.20, ad_logit_bias=-15.0,
    )
    assert len(sl_org) == 10 and sum(int(is_ad[i]) for i in sl_org) == 0

    # Stochastic GRPO rollout under learned_dynamic also guarantees 0 consecutive ads & ad_ratio <= 0.20
    sampled = sample_candidate_slates_batch(
        model=model, user_contexts=ctxs, trie=trie, num_candidates=3, top_k=10,
        tokens_per_item=tpi, temperature=1.1, ad_slot_min=1, ad_slot_max=2,
        device=dev, ad_slot_strategy="learned_dynamic",
    )
    for uid, sl_list in sampled.items():
        assert len(sl_list) == 3
        for sl in sl_list:
            flags = [int(is_ad[i]) for i in sl]
            assert 1 <= sum(flags) <= 2
            assert all(not (a == 1 and b == 1) for a, b in zip(flags, flags[1:]))


def test_random_id_ablation_geometry_and_zero_collision(tmp_path: Path) -> None:
    """Verify --random-id-ablation preserves 4-level vocab geometry, zero collisions, and determinism."""
    cfg = load_config("configs/p1_smoke.yaml")
    cfg["paths"]["data_dir"] = str(tmp_path / "data")
    cfg["rqvae"]["num_layers"] = 4
    cfg["rqvae"]["codebook_size"] = 16
    cfg["rqvae"]["epochs"] = 3
    generate_synthetic_smoke(cfg, tmp_path / "data")

    sem_dir = tmp_path / "sem_rq"
    rnd_dir1 = tmp_path / "rnd_rq1"
    rnd_dir2 = tmp_path / "rnd_rq2"
    sem_stats = train_rqvae_pipeline(cfg, random_id_ablation=False, output_dir=sem_dir)
    r1_stats = train_rqvae_pipeline(cfg, random_id_ablation=True, output_dir=rnd_dir1)
    r2_stats = train_rqvae_pipeline(cfg, random_id_ablation=True, output_dir=rnd_dir2)

    assert sem_stats["id_mode"] == "semantic_rqvae"
    assert r1_stats["id_mode"] == "random_id_ablation"
    assert r1_stats["num_layers"] == sem_stats["num_layers"] == 4
    assert r1_stats["codebook_size"] == sem_stats["codebook_size"] == 16
    assert r1_stats["tokens_per_item"] == sem_stats["tokens_per_item"] == 6
    assert r1_stats["post_dedup_collision_rate"] == 0.0

    sid_sem = load_json(sem_dir / "semantic_ids.json")
    sid_r1 = load_json(rnd_dir1 / "semantic_ids.json")
    sid_r2 = load_json(rnd_dir2 / "semantic_ids.json")
    assert sid_r1["items"] == sid_r2["items"]  # Deterministic for same seed
    # Type prefix (<ORG>/<AD>) preserved per item, codes differ from RQ-VAE semantic codes
    diffs = 0
    for k, rec in sid_sem["items"].items():
        assert sid_r1["items"][k]["token_ids"][0] == rec["token_ids"][0]
        if sid_r1["items"][k]["codes"][:4] != rec["codes"][:4]:
            diffs += 1
    assert diffs > len(sid_sem["items"]) // 2


def test_v12_anti_goodhart_smoke_e2e(tmp_path: Path) -> None:
    """End-to-end smoke test of scripts/run_v12_anti_goodhart.py covering all 8 arms."""
    base_cfg = load_config("configs/p1_smoke.yaml")
    out_dir = tmp_path / "v12_smoke"
    cfg = _prepare_smoke_cfg(base_cfg, out_dir)
    cfg["genrec"]["max_eval_users"] = 24
    cfg["posttrain"]["max_train_users"] = 12
    cfg["posttrain"]["epochs"] = 1
    cfg["baseline_ple"]["max_eval_users"] = 24
    cfg["baseline_ple"]["epochs"] = 2

    summary = run_v12_suite(
        cfg=cfg, out_dir=out_dir, smoke=True,
        lcb_betas=(0.0, 0.5, 1.0, 2.0), ensemble_k=5, n_bootstrap=40,
    )
    expected_arms = {
        "sft", "b0_ple", "grpo_vanilla_beta0.0", "lcb_grpo_beta0.5",
        "lcb_grpo_beta1.0", "lcb_grpo_beta2.0", "learned_dynamic_slot", "random_id_ablation",
    }
    assert expected_arms == set(summary["policies"].keys())
    assert summary["ensemble_k"] == 5
    assert summary["ensemble_provenance"]["test_touched"] is False
    assert summary["ensemble_provenance"]["rand_ope_touched"] is False

    dyn = summary["policies"]["learned_dynamic_slot"]
    assert dyn["consecutive_ad_violations"] == 0
    assert dyn["max_user_ad_ratio"] <= 0.20 + 1e-9

    for arm, res in summary["policies"].items():
        su = res["ope"]["slate_utility"]
        assert np.isfinite(res["proxy_utility"])
        assert np.isfinite(su["snips"]) and np.isfinite(su["dr"])
        assert res["ope"]["ess"] >= 0.0
    assert (out_dir / "v12_anti_goodhart_summary.json").exists()
    assert (out_dir / "v12_anti_goodhart_report.md").exists()
