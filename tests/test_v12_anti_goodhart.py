"""Unit and integration tests for v1.2 Anti-Goodhart (Unbiased OPE, Ensemble LCB-GRPO, H2)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from data.preprocess import generate_synthetic_smoke
from eval_ope.unbiased_ope import (
    compute_effective_sample_size,
    compute_item_slot_utility,
    compute_paired_ope_comparison,
    compute_real_test_ranking_metrics,
    evaluate_policy_unbiased_ope,
    fit_independent_direct_model,
    select_eval_users,
)
from models.genrec.model import GenRecDecoder
from models.genrec.trie import (
    SemanticIDTrie,
    analyze_ad_slot_distribution,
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
    """B3: Verify learned_dynamic locks exact ad_ratio==0.20, 0 consec ads, and genuine layout diversity."""
    torch.manual_seed(42)
    trie, sid, model, is_ad = _build_tiny_trie_and_model(num_items=40, num_ads=12)
    with torch.no_grad():
        for p in model.parameters():
            p.mul_(5.0)  # Trained-scale logits rather than 0.02 near-zero init
    tpi = int(sid["tokens_per_item"])
    dev = torch.device("cpu")
    ctxs = {
        u: [BOS_TOKEN_ID]
        + sum([sid["items"][str(12 + ((u + j * 3) % 20))]["token_ids"] for j in range(1 + (u % 3))], [])
        for u in range(24)
    }

    recs = trie_constrained_mix_decode_batch(
        model=model, user_contexts=ctxs, trie=trie, top_k=10, beam_size=12,
        tokens_per_item=tpi, ad_slot_min=1, ad_slot_max=2, device=dev,
        slot_mode="learned_dynamic", ad_ratio_max=0.20,
    )
    audit = analyze_ad_slot_distribution(recs, is_ad)
    assert audit["ad_ratio_mean"] == pytest.approx(0.20, abs=1e-6)
    assert audit["ad_ratio_min"] == pytest.approx(0.20, abs=1e-6)
    assert audit["ad_ratio_max"] == pytest.approx(0.20, abs=1e-6)
    assert audit["consecutive_ad_violations"] == 0
    assert audit["num_unique_layouts"] >= 2, f"Expected cross-user layout diversity, got {audit}"
    assert audit["layout_entropy"] > 0.0

    # Changing Decoder <AD> embedding shifts chosen ad slot layouts (proves model-driven decisions)
    with torch.no_grad():
        model.token_emb.weight[AD_TOKEN_ID].mul_(-1.0)
    recs_flipped = trie_constrained_mix_decode_batch(
        model=model, user_contexts=ctxs, trie=trie, top_k=10, beam_size=12,
        tokens_per_item=tpi, ad_slot_min=1, ad_slot_max=2, device=dev,
        slot_mode="learned_dynamic", ad_ratio_max=0.20,
    )
    layouts_before = {u: [i for i, it in enumerate(sl) if is_ad[it] == 1] for u, sl in recs.items()}
    layouts_after = {u: [i for i, it in enumerate(sl) if is_ad[it] == 1] for u, sl in recs_flipped.items()}
    assert layouts_before != layouts_after

    # Single-user decode matches exact 0.20 budget and 0 consecutive ads
    sl0 = trie_constrained_mix_decode(
        model=model, context_tokens=ctxs[0], trie=trie, top_k=10, beam_size=12,
        tokens_per_item=tpi, ad_slot_min=1, ad_slot_max=2, device=dev,
        slot_mode="learned_dynamic", ad_ratio_max=0.20,
    )
    flags0 = [int(is_ad[i]) for i in sl0]
    assert len(sl0) == 10 and sum(flags0) == 2
    assert all(not (a == 1 and b == 1) for a, b in zip(flags0, flags0[1:]))

    # Stochastic GRPO rollout under learned_dynamic also enforces exact ad_ratio==0.20 & 0 consecutive ads
    sampled = sample_candidate_slates_batch(
        model=model, user_contexts=dict(list(ctxs.items())[:8]), trie=trie, num_candidates=3, top_k=10,
        tokens_per_item=tpi, temperature=1.1, ad_slot_min=1, ad_slot_max=2,
        device=dev, ad_slot_strategy="learned_dynamic",
    )
    for uid, sl_list in sampled.items():
        assert len(sl_list) == 3
        for sl in sl_list:
            flags = [int(is_ad[i]) for i in sl]
            assert sum(flags) == 2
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


def test_b2_w1_ope_sampling_ess_gate_paired_ci_and_independent_dm() -> None:
    """B2 + W1/W2: Verify deterministic random user sampling, ESS gate, paired CI, and non-circular DM."""
    pool = list(range(200))
    s1 = select_eval_users(pool, max_users=30, seed=42)
    s2 = select_eval_users(pool, max_users=30, seed=42)
    s3 = select_eval_users(pool, max_users=30, seed=99)
    assert s1 == s2 and s1 != s3 and s1 != pool[:30]

    rng = np.random.default_rng(7)
    n_u, n_i, k = 30, 16, 4
    uf = rng.normal(0, 1, size=(n_u, 6)).astype(np.float32)
    itf = rng.normal(0, 1, size=(n_i, 6)).astype(np.float32)
    is_ad = np.zeros(n_i, dtype=np.int64)
    true_r = rng.uniform(1.0, 20.0, size=(n_u, n_i))

    def _mk_df(n_rows: int) -> pd.DataFrame:
        us = rng.integers(0, n_u, size=n_rows)
        its = rng.integers(0, n_i, size=n_rows)
        return pd.DataFrame(
            {
                "user_id": us, "item_id": its, "click": (true_r[us, its] > 10.0).astype(np.int64),
                "play_time": true_r[us, its], "hate": np.zeros(n_rows, dtype=np.int64),
                "ecpm_proxy": np.zeros(n_rows, dtype=np.float64),
                "is_ad": np.zeros(n_rows, dtype=np.int64), "is_rand": np.ones(n_rows, dtype=np.int64),
                "propensity": np.full(n_rows, 1.0 / n_i, dtype=np.float64),
            }
        )

    cal_df, ope_df = _mk_df(800), _mk_df(3000)
    dm = fit_independent_direct_model(cal_df, uf, itf, is_ad, top_k=k, source_split="rand_cal")
    assert dm.provenance["proxy_simulator_reused"] is False
    assert dm.provenance["source_split"] == "rand_cal"
    assert dm.provenance["rand_ope_touched"] is False

    best_recs = {u: np.argsort(-true_r[u])[:k].tolist() for u in range(n_u)}
    worst_recs = {u: np.argsort(true_r[u])[:k].tolist() for u in range(n_u)}

    ope_high = evaluate_policy_unbiased_ope(best_recs, ope_df, direct_model=dm, top_k=k, min_ess=20.0, n_bootstrap=60)
    assert ope_high["granularity"] == "item_additive"
    assert "item_ips" in ope_high and "item_snips" in ope_high and "item_dr" in ope_high
    assert ope_high["ess_valid"] is True and ope_high["low_ess_warning"] is False

    ope_low = evaluate_policy_unbiased_ope(best_recs, ope_df.head(10), direct_model=dm, top_k=k, min_ess=20.0, n_bootstrap=40)
    assert ope_low["ess_valid"] is False and ope_low["low_ess_warning"] is True
    assert ope_low["ope_status"] == "inconclusive_low_ess"

    # Paired user-cluster Bootstrap CI: identical policy -> 0 delta; best vs worst -> significant positive gain
    p_same = compute_paired_ope_comparison(best_recs, best_recs, ope_df, direct_model=dm, top_k=k, min_ess=20.0, n_bootstrap=60)
    assert p_same["delta_item_dr"] == pytest.approx(0.0, abs=1e-9)
    assert p_same["delta_item_dr_ci_95"] == [0.0, 0.0]

    p_diff = compute_paired_ope_comparison(best_recs, worst_recs, ope_df, direct_model=dm, top_k=k, min_ess=20.0, n_bootstrap=80)
    assert p_diff["ess_valid"] is True and p_diff["dr_sig_gain"] is True and p_diff["dr_sig_drop"] is False


def test_b4_script_direct_subprocess_entrypoint() -> None:
    """B4: Direct `python scripts/run_v12_anti_goodhart.py --help` succeeds without PYTHONPATH."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run(
        [sys.executable, "scripts/run_v12_anti_goodhart.py", "--help"],
        env=env, capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}"
    assert "--smoke" in proc.stdout


def test_v12_anti_goodhart_smoke_e2e(tmp_path: Path) -> None:
    """End-to-end smoke test covering all 9 arms and B1-B4 / W1-W3 invariants."""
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
        lcb_betas=(0.5, 1.0, 2.0), ensemble_k=5, n_bootstrap=40, min_ess=20.0,
    )
    expected_arms = {
        "sft", "b0_ple", "vanilla_single_sim_beta0", "ensemble_mean_beta0",
        "lcb_beta0.5", "lcb_beta1.0", "lcb_beta2.0", "learned_dynamic_slot", "random_id_ablation",
    }
    assert expected_arms == set(summary["policies"].keys())
    assert summary["policies"]["ensemble_mean_beta0"]["extra"]["scorer_kind"] == "ensemble"
    assert summary["policies"]["ensemble_mean_beta0"]["extra"]["lcb_beta"] == 0.0
    assert summary["policies"]["vanilla_single_sim_beta0"]["extra"]["scorer_kind"] == "single_sim"
    assert summary["direct_model_provenance"]["proxy_simulator_reused"] is False
    assert summary["direct_model_provenance"]["source_split"] == "rand_cal"
    assert "lcb_beta1.0" in summary["paired_vs_ensemble_mean_beta0"]
    assert "lcb_beta1.0" in summary["paired_vs_sft"]

    dyn = summary["policies"]["learned_dynamic_slot"]
    assert dyn["consecutive_ad_violations"] == 0
    assert dyn["ad_slot_audit"]["ad_ratio_min"] == pytest.approx(0.20, abs=1e-6)
    assert dyn["ad_slot_audit"]["ad_ratio_max"] == pytest.approx(0.20, abs=1e-6)
    assert dyn["ad_slot_audit"]["num_unique_layouts"] >= 2

    rnd_extra = summary["policies"]["random_id_ablation"]["extra"]
    assert rnd_extra["random_id_sft_freshly_trained"] is True
    assert rnd_extra["random_id_sft_ckpt"] != rnd_extra["semantic_sft_ckpt"]
    assert (out_dir / "v12_anti_goodhart_summary.json").exists()
    assert (out_dir / "v12_anti_goodhart_report.md").exists()
