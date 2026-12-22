"""Unit and end-to-end smoke tests for AutoGenRec-Evo v1.3 (Gate 0 + Battle A + Battle B)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from data.preprocess import generate_synthetic_smoke
from eval_ope.gate_audit import (
    audit_rand_support_and_propensity,
    build_global_top10_floor_recommendations,
)
from eval_ope.unbiased_ope import (
    compute_paired_ope_comparison,
    evaluate_policy_unbiased_ope,
    fit_histgbdt_crossfit_direct_model,
    fit_independent_direct_model,
    load_rand_ope_readonly,
)
from models.genrec.model import GenRecDecoder
from models.rqvae.depollute_features import (
    build_depolluted_collab_content_features,
    mask_cold_items_from_interactions,
    select_cold_start_items,
)
from models.rqvae.train_rqvae import BOS_TOKEN_ID, PAD_TOKEN_ID
from models.utils import load_config, load_json
from posttrain.unbiased_direct import (
    CausalCFMarginDPOTrainer,
    UnbiasedKLLCBReranker,
    build_causal_rand_preference_pairs,
    run_bidirectional_kl_lcb_crossfit,
)


def _make_smoke_data(tmp_path: Path) -> Path:
    cfg = load_config("configs/p1_smoke.yaml")
    cfg["data"]["num_users"] = 60
    cfg["data"]["num_items"] = 80
    cfg["data"]["num_interactions"] = 1800
    cfg["data"]["num_rand_interactions"] = 1600
    data_dir = tmp_path / "data"
    generate_synthetic_smoke(cfg, data_dir)
    return data_dir


def test_gate0_support_audit_and_global_floors(tmp_path: Path) -> None:
    data_dir = _make_smoke_data(tmp_path)
    items_df = pd.read_csv(data_dir / "items.csv")
    train_df = pd.read_csv(data_dir / "train_interactions.csv")
    rand_cal_df = pd.read_csv(data_dir / "rand_cal_interactions.csv")
    rand_ope_df = load_rand_ope_readonly(data_dir)
    num_items = len(items_df)
    eval_users = sorted(rand_ope_df["user_id"].unique().tolist())

    # Remove items 0..9 from rand_cal & rand_ope to simulate a support gap (like KuaiRand 7551 vs 7583)
    gap_items = set(range(10))
    cal_gap = rand_cal_df[~rand_cal_df["item_id"].isin(gap_items)].reset_index(drop=True)
    ope_gap = rand_ope_df[~rand_ope_df["item_id"].isin(gap_items)].reset_index(drop=True)

    gap_policy = {u: list(range(10)) for u in eval_users}
    audit = audit_rand_support_and_propensity(
        cal_gap, ope_gap, num_items=num_items,
        recommendations_by_arm={"gap_arm": gap_policy}, top_k=10,
    )
    assert audit["item_support_cal"]["zero_support_items"] >= 10
    arm_a = audit["arm_audits"]["gap_arm"]
    assert arm_a["zero_support_cal_slate_frac"] == pytest.approx(1.0)
    assert arm_a["observed_hits"] == 0
    assert arm_a["support_gap_warning"] is True
    assert audit["user_exposure_ope"]["mean_exposures_per_user"] > 0.0

    # All 4 Global Top-10 static floor modes preserve AdRatio==0.20, 0 consecutive ads, zero rand_ope touch
    for mode in ("rand_cal_eb_utility", "popularity", "watch_time", "duration"):
        recs, meta = build_global_top10_floor_recommendations(
            eval_users, items_df, rand_cal_df=rand_cal_df, train_df=train_df,
            mode=mode, top_k=10, target_ad_slots=2,
        )
        assert meta["rand_ope_touched"] is False
        assert meta["ad_ratio"] == pytest.approx(0.20)
        assert meta["consecutive_ad_violations"] == 0
        assert len(recs) == len(eval_users)
        assert len(recs[eval_users[0]]) == 10


def test_histgbdt_crossfit_dm_zero_leakage_and_backward_compat(tmp_path: Path) -> None:
    data_dir = _make_smoke_data(tmp_path)
    items_df = pd.read_csv(data_dir / "items.csv")
    rand_cal_df = pd.read_csv(data_dir / "rand_cal_interactions.csv")
    rand_ope_df = load_rand_ope_readonly(data_dir)
    test_df = pd.read_csv(data_dir / "test_interactions.csv")
    uf = np.load(data_dir / "user_features.npy")
    itf = np.load(data_dir / "item_features.npy")
    # Append 10 zero-padded columns to verify automatic stripping
    itf_padded = np.concatenate([itf, np.zeros((len(itf), 10), dtype=np.float32)], axis=1)
    is_ad = items_df["is_ad"].to_numpy(dtype=np.int64)

    dm_gbdt = fit_histgbdt_crossfit_direct_model(
        rand_cal_df, uf, itf_padded, is_ad, top_k=10, n_folds=5, max_iter=20, seed=42, source_split="rand_cal"
    )
    dm_ridge = fit_independent_direct_model(
        rand_cal_df, uf, itf_padded, is_ad, top_k=10, source_split="rand_cal"
    )
    assert dm_gbdt.provenance["model_family"] == "histgbdt_crossfit"
    assert dm_gbdt.provenance["rand_ope_touched"] is False
    assert dm_gbdt.provenance["proxy_simulator_reused"] is False
    assert dm_gbdt.provenance["test_touched"] is False
    assert dm_gbdt.oof_diagnostics["active_item_cols"] == itf.shape[1]
    assert dm_ridge.provenance["model_family"] == "ridge_linear_independent"

    eval_users = sorted(rand_ope_df["user_id"].unique().tolist())
    recs_a, _ = build_global_top10_floor_recommendations(eval_users, items_df, rand_cal_df=rand_cal_df, mode="rand_cal_eb_utility")
    recs_b, _ = build_global_top10_floor_recommendations(eval_users, items_df, mode="duration")
    ev = evaluate_policy_unbiased_ope(recs_a, rand_ope_df, test_df=test_df, direct_model=dm_gbdt, n_bootstrap=40, min_ess=1.0)
    paired = compute_paired_ope_comparison(recs_a, recs_b, rand_ope_df, test_df=test_df, direct_model=dm_gbdt, n_bootstrap=40, min_ess=1.0)
    assert ev["dm_provenance"]["model_family"] == "histgbdt_crossfit"
    assert np.isfinite(ev["item_dr"]) and np.isfinite(paired["delta_item_dr"])


def test_kl_lcb_closed_form_and_bidirectional_crossfit_zero_leakage(tmp_path: Path) -> None:
    data_dir = _make_smoke_data(tmp_path)
    items_df = pd.read_csv(data_dir / "items.csv")
    rand_cal_df = pd.read_csv(data_dir / "rand_cal_interactions.csv")
    rand_ope_df = load_rand_ope_readonly(data_dir)
    uf = np.load(data_dir / "user_features.npy")
    itf = np.load(data_dir / "item_features.npy")
    is_ad = items_df["is_ad"].to_numpy(dtype=np.int64)
    org_ids = np.flatnonzero(is_ad == 0).tolist()
    ad_ids = np.flatnonzero(is_ad == 1).tolist()
    eval_users = sorted(rand_ope_df["user_id"].unique().tolist())

    # Synthetic candidate beams with uniform base log_pi0
    beams = {
        u: {
            "org": [(iid, -0.01 * rank) for rank, iid in enumerate(org_ids[:20])],
            "ad": [(iid, -0.01 * rank) for rank, iid in enumerate(ad_ids[:8])],
        }
        for u in eval_users
    }
    rr = UnbiasedKLLCBReranker(uf, itf, is_ad, n_members=3, max_iter=15, seed=42)
    rr.fit(rand_cal_df, source_split="rand_cal")
    recs_inf = rr.rerank_from_beams(beams, beta=float("inf"), alpha=0.5, top_k=10, target_ad_slots=2)
    recs_kl = rr.rerank_from_beams(beams, beta=0.5, alpha=0.5, top_k=10, target_ad_slots=2)
    # beta=inf preserves base ordering; finite beta preserves ad count & 0 consecutive ads
    assert recs_inf[eval_users[0]] != recs_kl[eval_users[0]]
    for sl in recs_kl.values():
        assert len(sl) == 10
        assert sum(int(is_ad[i]) for i in sl) == 2
        assert all(not (is_ad[a] == 1 and is_ad[b] == 1) for a, b in zip(sl, sl[1:]))

    # Bidirectional cross-fitting: Fold 1 must be 100% invariant to perturbing rand_ope rewards!
    dm_c2o = fit_histgbdt_crossfit_direct_model(rand_cal_df, uf, itf, is_ad, n_folds=3, max_iter=15, seed=42)
    dm_o2c = fit_histgbdt_crossfit_direct_model(rand_ope_df, uf, itf, is_ad, n_folds=3, max_iter=15, seed=43)
    res_clean = run_bidirectional_kl_lcb_crossfit(
        rand_cal_df, rand_ope_df, beams, uf, itf, is_ad, dm_c2o, dm_o2c,
        beta_grid=(0.5, 2.0, float("inf")), n_members=3, max_iter=15, n_bootstrap=30, min_ess=1.0, seed=42,
    )
    ope_mut = rand_ope_df.copy()
    ope_mut["play_time"] = ope_mut["play_time"] * 10.0 + 50.0
    res_mut = run_bidirectional_kl_lcb_crossfit(
        rand_cal_df, ope_mut, beams, uf, itf, is_ad, dm_c2o, dm_o2c,
        beta_grid=(0.5, 2.0, float("inf")), n_members=3, max_iter=15, n_bootstrap=30, min_ess=1.0, seed=42,
    )
    assert res_clean["recs_fold1_for_ope"] == res_mut["recs_fold1_for_ope"]
    assert res_clean["fold1_provenance"]["selected_beta"] == res_mut["fold1_provenance"]["selected_beta"]
    # Pooled cross-fit ESS strictly exceeds each individual fold's ESS
    f0_ess = res_clean["pooled_ope"]["per_fold"][0]["ess"]
    f1_ess = res_clean["pooled_ope"]["per_fold"][1]["ess"]
    assert res_clean["pooled_ope"]["ess"] > max(f0_ess, f1_ess)


def test_causal_cf_margin_dpo_pairs_and_gradients(tmp_path: Path) -> None:
    data_dir = _make_smoke_data(tmp_path)
    train_df = pd.read_csv(data_dir / "train_interactions.csv")
    rand_cal_df = pd.read_csv(data_dir / "rand_cal_interactions.csv")
    uf = np.load(data_dir / "user_features.npy")

    # Reject non-random logs strictly
    biased_df = train_df.head(50).copy()
    with pytest.raises(ValueError, match="non-random"):
        build_causal_rand_preference_pairs(biased_df, train_df, {}, max_history_items=8)

    # Synthetic SID map for items 0..79
    num_items = 80
    sid_items = {
        str(i): {"item_id": i, "token_ids": [3, 5 + (i % 16), 21 + (i // 16), 37, 53]}
        for i in range(num_items)
    }
    # Inject a future train interaction after rand_cal max timestamp to verify temporal causality
    future_ts = int(rand_cal_df["timestamp"].max()) + 999999
    u0 = int(rand_cal_df["user_id"].iloc[0])
    future_row = train_df.iloc[[0]].copy()
    future_row["user_id"] = u0
    future_row["item_id"] = 79
    future_row["timestamp"] = future_ts
    future_row["click"] = 1
    train_with_future = pd.concat([train_df, future_row], ignore_index=True)
    # Remove item 79 from earlier timestamps for user u0 so its tokens can ONLY come from future_row
    train_with_future = train_with_future[
        ~((train_with_future["user_id"] == u0) & (train_with_future["item_id"] == 79) & (train_with_future["timestamp"] < future_ts))
    ].reset_index(drop=True)

    pairs = build_causal_rand_preference_pairs(
        rand_cal_df, train_with_future, sid_items, max_history_items=8, min_margin=0.20
    )
    assert len(pairs) > 0
    future_toks = sid_items["79"]["token_ids"]
    for p in pairs:
        assert p["margin"] > 0.20
        assert p["pos_item_id"] != p["neg_item_id"]
        if p["user_id"] == u0:
            # Verify future item's token block never leaked into causal prefix
            ctx = p["ctx"][1:]
            blocks = [ctx[j : j + 5] for j in range(0, len(ctx), 5)]
            assert future_toks not in blocks

    model = GenRecDecoder(
        vocab_size=64, d_model=32, n_heads=2, n_layers=1, d_ff=64,
        max_seq_len=64, pad_token_id=PAD_TOKEN_ID, user_feat_dim=uf.shape[1],
    )
    before = [p.detach().clone() for p in model.parameters()]
    trainer = CausalCFMarginDPOTrainer(model, sid_items, device=torch.device("cpu"), user_features=uf, tokens_per_item=5)
    stats = trainer.train(
        rand_cal_df, train_df, max_history_items=8, beta=0.2, epochs=1, batch_size=16, lr=5e-3, seed=42
    )
    assert stats["proxy_simulator_used"] is False
    assert stats["rand_ope_touched"] is False
    assert stats["train_pair_count"] > 0
    assert np.isfinite(stats["cf_dpo_loss"])
    total_delta = sum(float((p.detach() - b).abs().sum().item()) for p, b in zip(model.parameters(), before))
    assert total_delta > 0.0


def test_cold_start_feature_depollution_and_masking_anti_leakage(tmp_path: Path) -> None:
    data_dir = _make_smoke_data(tmp_path)
    items_df = pd.read_csv(data_dir / "items.csv")
    train_df = pd.read_csv(data_dir / "train_interactions.csv")
    rand_ope_df = load_rand_ope_readonly(data_dir)
    n_items = len(items_df)

    # Construct KuaiRand-like 32-dim polluted item_features: 6 static (3 discrete) + 4 train stats + 21 zero-pad + 1 ad
    rng = np.random.default_rng(7)
    static_cols = ["video_duration", "server_width", "server_height", "music_type", "visible_status", "video_tag_id"]
    polluted = np.zeros((n_items, 32), dtype=np.float32)
    polluted[:, 0:3] = rng.normal(0.0, 1.0, size=(n_items, 3)).astype(np.float32)
    polluted[:, 3] = rng.integers(0, 5, size=n_items).astype(np.float32)
    polluted[:, 4] = rng.integers(0, 3, size=n_items).astype(np.float32)
    polluted[:, 5] = rng.integers(0, 12, size=n_items).astype(np.float32)
    polluted[:, 6:10] = rng.uniform(0.0, 5.0, size=(n_items, 4)).astype(np.float32)  # train stats shortcut
    # cols 10..30 remain literal 0.0 (21 zero-padded columns!)
    polluted[:, 31] = items_df["is_ad"].to_numpy(dtype=np.float32) * 2.0 - 1.0

    cold_ids, warm_ids, split_meta = select_cold_start_items(items_df, rand_ope_df, cold_ratio=0.30, seed=42)
    assert abs(split_meta["num_cold_items"] / max(1, split_meta["pool_size"]) - 0.30) < 0.06
    assert split_meta["cold_ad_items"] >= 1 and split_meta["cold_org_items"] >= 1

    masked_train = mask_cold_items_from_interactions(train_df, cold_ids)
    assert len(set(masked_train["item_id"].unique()).intersection(set(cold_ids.tolist()))) == 0

    feats_clean, diag_clean = build_depolluted_collab_content_features(
        train_df, items_df, polluted, cold_ids, static_video_cols=static_cols, collab_dim=12, max_content_dim=12, seed=42
    )
    assert diag_clean["raw_zero_or_const_cols_removed"] == 21
    assert "video_tag_id" in diag_clean["discrete_cols_non_euclidean"]
    assert diag_clean["cold_interactions_leaked"] == 0
    assert np.all(np.isfinite(feats_clean))
    assert np.allclose(np.linalg.norm(feats_clean, axis=1), 1.0, atol=1e-4)

    # Anti-leakage invariance: heavily mutating/deleting cold items' interactions in train_df MUST change features by 0.0!
    train_mut = train_df.copy()
    cold_mask_rows = train_mut["item_id"].isin(set(cold_ids.tolist()))
    train_mut.loc[cold_mask_rows, "click"] = 1
    train_mut.loc[cold_mask_rows, "play_time"] = 999.0
    feats_mut, _ = build_depolluted_collab_content_features(
        train_mut, items_df, polluted, cold_ids, static_video_cols=static_cols, collab_dim=12, max_content_dim=12, seed=42
    )
    assert np.max(np.abs(feats_clean - feats_mut)) == 0.0


def test_v13_smoke_cli_end_to_end(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parent.parent

    # 1. Gate 0 0-GPU Audit --smoke
    g0_dir = tmp_path / "gate0_smoke"
    p0 = subprocess.run(
        [sys.executable, str(root / "scripts/audit_rand_ope_gates.py"), "--smoke",
         "--output-dir", str(g0_dir), "--n-bootstrap", "30", "--min-ess", "1.0"],
        cwd=str(root), capture_output=True, text=True, check=True,
    )
    assert p0.returncode == 0
    g0_sum = load_json(g0_dir / "v13_gate0_audit.json")
    assert g0_sum["dm_comparison"]["histgbdt_provenance"]["model_family"] == "histgbdt_crossfit"
    assert (g0_dir / "v13_gate0_audit.md").exists()

    # 2. Main Battle A (Direct Unbiased KL-LCB Cross-Fit + CF-Margin-DPO) --smoke
    ba_dir = tmp_path / "battle_a_smoke"
    pa = subprocess.run(
        [sys.executable, str(root / "scripts/run_v13_direct_unbiased.py"), "--smoke",
         "--output-dir", str(ba_dir), "--n-bootstrap", "30", "--min-ess", "1.0"],
        cwd=str(root), capture_output=True, text=True, check=True,
    )
    assert pa.returncode == 0
    ba_sum = load_json(ba_dir / "v13_direct_unbiased_summary.json")
    for arm in ("sft", "random_id_ablation", "global_top10_floor", "kl_lcb_rerank_sft", "cf_margin_dpo_sft"):
        assert arm in ba_sum["policies_rand_ope"]
    assert ba_sum["a2_cf_margin_dpo_stats"]["proxy_simulator_used"] is False
    assert "kl_lcb_rerank_sft" in ba_sum["crossfit_pooled_ope"]
    assert (ba_dir / "v13_direct_unbiased_report.md").exists()

    # 3. Main Battle B (30% Cold-Start Depolluted 4L Sinkhorn SID vs Random-ID) --smoke
    bb_dir = tmp_path / "battle_b_smoke"
    pb = subprocess.run(
        [sys.executable, str(root / "scripts/run_v13_cold_sid_ablation.py"), "--smoke",
         "--output-dir", str(bb_dir), "--n-bootstrap", "30", "--min-ess", "1.0"],
        cwd=str(root), capture_output=True, text=True, check=True,
    )
    assert pb.returncode == 0
    bb_sum = load_json(bb_dir / "v13_cold_sid_summary.json")
    assert bb_sum["depollute_diagnostics"]["cold_interactions_leaked"] == 0
    for sub in ("cold_30", "warm_70", "full_pool"):
        assert "depolluted_4l_sinkhorn_sid" in bb_sum["subsets"][sub]
        assert "random_id_ablation" in bb_sum["subsets"][sub]
        assert sub in bb_sum["paired_sid_minus_random_id"]
    assert (bb_dir / "v13_cold_sid_report.md").exists()


def test_b1_temporal_causality_and_user_disjoint_crossfit(tmp_path: Path) -> None:
    from posttrain.unbiased_direct import check_temporal_causality, run_user_disjoint_causal_crossfit

    data_dir = _make_smoke_data(tmp_path)
    items_df = pd.read_csv(data_dir / "items.csv")
    train_df = pd.read_csv(data_dir / "train_interactions.csv")
    rand_cal_df = pd.read_csv(data_dir / "rand_cal_interactions.csv")
    rand_ope_df = load_rand_ope_readonly(data_dir)
    uf = np.load(data_dir / "user_features.npy")
    itf = np.load(data_dir / "item_features.npy")
    is_ad = items_df["is_ad"].to_numpy(dtype=np.int64)
    org_ids = np.flatnonzero(is_ad == 0).tolist()
    ad_ids = np.flatnonzero(is_ad == 1).tolist()
    eval_users = sorted(rand_ope_df["user_id"].unique().tolist())

    # 1. Clean chronological split passes check_temporal_causality; reversed split fails strict assert
    tc_ok = check_temporal_causality(train_df, rand_cal_df, rand_ope_df)
    assert tc_ok["cal_strictly_before_eval"] is True
    assert tc_ok["temporal_overlap_ratio_cal_eval"] == 0.0
    tc_bad = check_temporal_causality(train_df, rand_ope_df, rand_cal_df)
    assert tc_bad["cal_strictly_before_eval"] is False
    assert tc_bad["temporal_overlap_ratio_cal_eval"] > 0.5

    beams = {
        u: {
            "org": [(iid, -0.01 * r) for r, iid in enumerate(org_ids[:18])],
            "ad": [(iid, -0.01 * r) for r, iid in enumerate(ad_ids[:6])],
        }
        for u in eval_users
    }
    dm_c2o = fit_histgbdt_crossfit_direct_model(rand_cal_df, uf, itf, is_ad, n_folds=3, max_iter=15, seed=42, source_split="rand_cal")
    dm_o2c = fit_histgbdt_crossfit_direct_model(rand_ope_df, uf, itf, is_ad, n_folds=3, max_iter=15, seed=43, source_split="rand_ope")
    # W3: dynamic provenance flags reflect actual source_split
    assert dm_c2o.provenance["rand_ope_touched"] is False
    assert dm_o2c.provenance["rand_ope_touched"] is True

    with pytest.raises(ValueError, match="Temporal causality violated"):
        run_bidirectional_kl_lcb_crossfit(
            rand_ope_df, rand_cal_df, beams, uf, itf, is_ad, dm_o2c, dm_c2o,
            beta_grid=(1.0, float("inf")), n_members=2, max_iter=10, n_bootstrap=20, min_ess=1.0,
            seed=42, train_df=train_df, strict_causal_assert=True,
        )

    bi = run_bidirectional_kl_lcb_crossfit(
        rand_cal_df, rand_ope_df, beams, uf, itf, is_ad, dm_c2o, dm_o2c,
        beta_grid=(1.0, float("inf")), n_members=2, max_iter=10, n_bootstrap=20, min_ess=1.0,
        seed=42, train_df=train_df, strict_causal_assert=True,
    )
    assert bi["primary_causal_result"]["role"] == "primary_causal_result"
    assert bi["non_causal_sensitivity_only"]["role"] == "non_causal_sensitivity_only"
    assert bi["fold1_provenance"]["rand_ope_touched"] is False
    assert bi["fold2_provenance"]["rand_ope_touched"] is True

    # 2. Strictly causal user-disjoint 2-fold cross-fit on post-train rand_ope
    ud_clean = run_user_disjoint_causal_crossfit(
        rand_ope_df, train_df, beams, uf, itf, is_ad,
        beta_grid=(0.5, 2.0, float("inf")), n_members=2, max_iter=12, dm_folds=2,
        n_bootstrap=20, min_ess=1.0, seed=42,
    )
    assert ud_clean["user_overlap_count"] == 0
    assert ud_clean["post_train_filter_applied"] is True
    assert ud_clean["min_eval_ts"] > ud_clean["train_max_ts"]

    # Mutating Fold B users' rewards must NOT alter recs_for_fold_b (zero future/self leakage!)
    fold_b_users = set(ud_clean["recs_for_fold_b"].keys())
    ope_mut = rand_ope_df.copy()
    ope_mut.loc[ope_mut["user_id"].isin(fold_b_users), "play_time"] = 999.0
    ud_mut = run_user_disjoint_causal_crossfit(
        ope_mut, train_df, beams, uf, itf, is_ad,
        beta_grid=(0.5, 2.0, float("inf")), n_members=2, max_iter=12, dm_folds=2,
        n_bootstrap=20, min_ess=1.0, seed=42,
    )
    assert ud_clean["recs_for_fold_b"] == ud_mut["recs_for_fold_b"]


def test_w1_snips_agrees_with_dr_and_gate0_support_checks(tmp_path: Path) -> None:
    from scripts.audit_rand_ope_gates import _discover_default_sft_recs
    from models.utils import save_json

    data_dir = _make_smoke_data(tmp_path)
    items_df = pd.read_csv(data_dir / "items.csv")
    rand_cal_df = pd.read_csv(data_dir / "rand_cal_interactions.csv")
    rand_ope_df = load_rand_ope_readonly(data_dir)
    eval_users = sorted(rand_ope_df["user_id"].unique().tolist())

    # Simulate W1 failure mode (support gap on items 0..4 so biased DM is NOT cancelled by IPS correction):
    # items 0..4 have 0 support in ope_ctrl, items 5..9 have low reward 0.0, items 10..19 have high reward 50.0
    ope_ctrl = rand_ope_df[~rand_ope_df["item_id"].isin({0, 1, 2, 3, 4})].copy().reset_index(drop=True)
    ope_ctrl["hate"] = 0
    ope_ctrl["ecpm_proxy"] = 0.0
    ope_ctrl["play_time"] = np.where(ope_ctrl["item_id"] < 10, 0.0, np.where(ope_ctrl["item_id"] < 20, 50.0, 5.0))
    arm_low = {u: list(range(0, 10)) for u in eval_users}
    arm_high = {u: list(range(10, 20)) for u in eval_users}

    # Biased DM inflates unsupported items 0..4 (+100) -> DR falsely > 0 while DM-free SNIPS/IPS < 0!
    def biased_dm(u_ids: np.ndarray, i_ids: np.ndarray) -> dict:
        util = np.where(i_ids < 5, 100.0, 0.0).astype(np.float64)
        z = np.zeros_like(util)
        return {"click": z, "play_time": util * 10.0, "hate": z, "ecpm_proxy": z, "utility": util}

    disagree = compute_paired_ope_comparison(
        arm_low, arm_high, ope_ctrl, direct_model=biased_dm, top_k=10, n_bootstrap=40, min_ess=1.0, seed=42
    )
    assert disagree["delta_item_dr"] > 0.0
    assert disagree["delta_item_snips"] < 0.0
    assert disagree["delta_item_ips"] < 0.0
    assert disagree["snips_agrees_with_dr"] is False
    assert disagree["strict_dm_free_gain_passed"] is False

    # Concordant case: arm_high vs arm_low with unbiased zero DM -> DR, SNIPS, IPS all positive
    agree = compute_paired_ope_comparison(
        arm_high, arm_low, ope_ctrl, direct_model=None, top_k=10, n_bootstrap=40, min_ess=1.0, seed=42
    )
    assert agree["delta_item_dr"] > 0.0 and agree["delta_item_snips"] > 0.0 and agree["delta_item_ips"] > 0.0
    assert agree["snips_agrees_with_dr"] is True

    # W4: duplicate-item detection, support pool denominator check, and auto-loading saved SFT recs
    dup_recs = {u: [0, 0, 1, 2, 3, 4, 5, 6, 7, 8] for u in eval_users}
    aud = audit_rand_support_and_propensity(
        rand_cal_df, rand_ope_df, num_items=len(items_df) + 5,
        recommendations_by_arm={"dup_arm": dup_recs}, top_k=10,
    )
    assert aud["support_denominator_mismatch"] >= 5
    assert aud["arm_audits"]["dup_arm"]["duplicate_item_slots"] == len(eval_users)
    assert aud["arm_audits"]["dup_arm"]["has_duplicate_items"] is True

    gen_dir = tmp_path / "genrec"
    gen_dir.mkdir(parents=True, exist_ok=True)
    save_json({str(eval_users[0]): list(range(10))}, gen_dir / "recommendations.json")
    loaded = _discover_default_sft_recs({"paths": {"genrec_dir": str(gen_dir)}}, data_dir)
    assert loaded is not None and "sft_saved" in loaded and eval_users[0] in loaded["sft_saved"]
