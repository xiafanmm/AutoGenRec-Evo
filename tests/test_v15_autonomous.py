"""Unit and end-to-end smoke tests for AutoGenRec-Evo v1.5 (Track A++ & Track B++)."""

from __future__ import annotations

import copy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from data.kuairec_loader import (
    compare_kuairec_dense_paired,
    encode_kuairec_chinese_text_embeddings,
    evaluate_kuairec_dense_oracle,
    generate_synthetic_kuairec_smoke,
    load_kuairec_dataset,
    split_kuairec_cold_items_and_mask,
)
from data.preprocess import generate_synthetic_smoke
from eval_ope.unbiased_ope import load_rand_ope_readonly
from models.genrec.model import GenRecDecoder
from models.rqvae.train_rqvae import BOS_TOKEN_ID, PAD_TOKEN_ID, assign_semantic_ids
from models.utils import load_config, load_json
from posttrain.v14_personalized import TrainOnlyInteractionFeaturizer
from posttrain.v15_residual_agen import (
    AGENPlusDistiller,
    ResidualKLLCBReranker,
    run_v15_residual_pareto_sweep,
)


def _make_smoke_kuairand(tmp_path: Path, seed: int = 42) -> Path:
    cfg = load_config("configs/p1_smoke.yaml")
    cfg["seed"] = seed
    cfg["data"]["num_users"] = 60
    cfg["data"]["num_items"] = 80
    cfg["data"]["num_interactions"] = 1800
    cfg["data"]["num_rand_interactions"] = 1600
    data_dir = tmp_path / "kuairand_data"
    generate_synthetic_smoke(cfg, data_dir)
    return data_dir


def test_v15_residual_reranker_oof_zero_leakage_and_dirac_guard(tmp_path: Path) -> None:
    """Two-stage ResidualKLLCBReranker must have 0.0 OOF sensitivity to fold-0 labels & forbid beta_ad<0.10."""
    data_dir = _make_smoke_kuairand(tmp_path, seed=13)
    items_df = pd.read_csv(data_dir / "items.csv")
    train_df = pd.read_csv(data_dir / "train_interactions.csv")
    val_df = pd.read_csv(data_dir / "val_interactions.csv")
    rand_cal_df = pd.read_csv(data_dir / "rand_cal_interactions.csv")
    uf = np.load(data_dir / "user_features.npy")
    itf = np.load(data_dir / "item_features.npy")
    is_ad = items_df["is_ad"].to_numpy(dtype=np.int64)

    inter = TrainOnlyInteractionFeaturizer(len(uf), len(items_df), itf, svd_dim=12, seed=42)
    inter_p = inter.fit(train_df, items_df=items_df)

    rr_clean = ResidualKLLCBReranker(uf, itf, is_ad, inter, n_folds=3, n_boot_per_fold=3, max_iter_stage1=15, max_iter_stage2=12, seed=42)
    prov = rr_clean.fit(rand_cal_df, train_max_ts=inter_p["train_max_ts"], source_split="rand_cal", n_bootstrap=20)
    assert prov["user_eb_excluded"] is True
    assert prov["post_train_filter_applied"] is True
    assert prov["rand_ope_touched"] is False and prov["test_touched"] is False

    fold0_users = sorted(u for u, f in rr_clean.oof_user_fold_map.items() if f == 0)
    assert len(fold0_users) >= 3

    # Counterfactual: heavily corrupt fold-0 users' labels in rand_cal -> OOF Stage 1 & Stage 2 diff == 0.0!
    cal_mut = rand_cal_df.copy()
    mask_f0 = cal_mut["user_id"].isin(set(fold0_users))
    cal_mut.loc[mask_f0, "play_time"] = 9999.0
    cal_mut.loc[mask_f0, "click"] = 1
    cal_mut.loc[mask_f0, "hate"] = 1
    rr_mut = ResidualKLLCBReranker(uf, itf, is_ad, inter, n_folds=3, n_boot_per_fold=3, max_iter_stage1=15, max_iter_stage2=12, seed=42)
    rr_mut.fit(cal_mut, train_max_ts=inter_p["train_max_ts"], source_split="rand_cal", n_bootstrap=20)

    u_q = np.array(fold0_users[:8], dtype=np.int64)
    i_q = np.arange(len(u_q), dtype=np.int64)
    d_c = rr_clean.predict_decomposed(u_q, i_q, oof_mode=True)
    d_m = rr_mut.predict_decomposed(u_q, i_q, oof_mode=True)
    for key in ("s1_mu", "s1_std", "s2_mu", "s2_std", "hate"):
        assert float(np.max(np.abs(d_c[key] - d_m[key]))) == 0.0, f"OOF leak detected in {key}!"

    # gamma=0.0 strictly matches Stage 1 item-only LCB
    lcb_g0 = rr_clean.predict_combined_lcb(u_q, i_q, gamma=0.0, alpha_item=0.5, oof_mode=True)
    assert float(np.max(np.abs(lcb_g0 - (d_c["s1_mu"] - 0.5 * d_c["s1_std"])))) == 0.0

    # Pareto sweep must reject beta_ad < 0.10 Dirac spikes
    org_ids = np.flatnonzero(is_ad == 0).tolist()[:16]
    ad_ids = np.flatnonzero(is_ad == 1).tolist()[:6]
    cands = {u: {"org": [(i, -0.1 * r) for r, i in enumerate(org_ids)], "ad": [(i, -0.1 * r) for r, i in enumerate(ad_ids)]} for u in fold0_users[:6]}
    with pytest.raises(ValueError, match="Dirac"):
        run_v15_residual_pareto_sweep(rr_clean, cands, rand_cal_df, val_df, gamma_grid=(0.0,), beta_org_grid=(0.5,), beta_ad_grid=(0.05,))


def test_v15_agen_plus_8_2_weighting_and_multi_epoch_convergence() -> None:
    """A-GEN+ must enforce 8:2 ORG/AD weights, clamp beta_ad>=0.15, and converge across 4 epochs."""
    torch.manual_seed(42)
    rng = np.random.default_rng(37)
    num_items = 28
    codes = rng.integers(0, 8, size=(num_items, 3))
    vtypes = ["AD" if i < 6 else "NORMAL" for i in range(num_items)]
    sid_payload, _ = assign_semantic_ids(codes, vtypes, codebook_size=8)
    tpi = int(sid_payload["tokens_per_item"])

    pol = GenRecDecoder(
        vocab_size=int(sid_payload["vocab_size"]), d_model=32, n_heads=4, n_layers=1,
        d_ff=64, max_seq_len=64, dropout=0.0, pad_token_id=PAD_TOKEN_ID,
    )
    ref = copy.deepcopy(pol).eval()

    class _MockResidualRR:
        def predict_combined_lcb(self, u_arr, i_arr, gamma=0.5, alpha_item=0.5, alpha_res=0.5, lambda_hate=0.0, oof_mode=False, precomputed=None):
            return (np.where(i_arr >= 18, 4.0, 0.2) + 0.1 * np.sin(u_arr + i_arr)).astype(np.float64)

    cands = {
        u: {"org": [(i, -1.5 - 0.05 * i) for i in range(6, 26)], "ad": [(i, -1.5 - 0.1 * i) for i in range(6)]}
        for u in range(8)
    }
    u_ctx = {u: [BOS_TOKEN_ID] + sid_payload["items"][str(6 + u)]["token_ids"] for u in range(8)}
    distiller = AGENPlusDistiller(pol, ref, sid_payload["items"], torch.device("cpu"), tokens_per_item=tpi)
    stats = distiller.distill(
        _MockResidualRR(), cands, u_ctx, gamma=0.5, beta_org=0.45, beta_ad=0.05,
        w_org=0.80, w_ad=0.20, max_cands_per_branch=12, epochs=4,
        batch_size=8, distill_batch_size=32, lr=5e-3, min_lr=5e-4, seed=42,
    )
    assert stats["distilled"] is True
    assert stats["beta_ad_effective"] >= 0.15
    assert stats["branch_weights"]["norm_org"] / stats["branch_weights"]["norm_ad"] == pytest.approx(4.0, abs=1e-3)
    assert stats["epochs_run"] == 4
    assert stats["early_stopped_token_kl"] is False
    assert stats["kept_from_beyond_prefix_count"] > 0
    assert stats["epoch_logs"][-1]["loss"] < stats["epoch_logs"][0]["loss"]
    assert all(np.isfinite(e["token_forward_kl"]) and e["token_forward_kl"] >= 0.0 for e in stats["epoch_logs"])


def test_v15_kuairec_dense_oracle_and_cold_zero_leakage(tmp_path: Path) -> None:
    """KuaiRec 2.0 loader must guarantee 0 cold leakage, 0 small-matrix overlap, and exact dense oracle."""
    raw_dir = generate_synthetic_kuairec_smoke(tmp_path / "kuairec_raw", num_users=50, num_items=150, seed=42)
    big_df, small_df, cap_df, meta = load_kuairec_dataset(raw_dir)
    assert meta["small_density"] > 0.98

    cold_ids, warm_small_ids, warm_big, split_diag = split_kuairec_cold_items_and_mask(
        big_df, small_df, num_items=meta["num_items"], cold_ratio=0.30, seed=42
    )
    assert split_diag["cold_interactions_leaked"] == 0
    assert split_diag["small_matrix_pair_overlap"] == 0
    assert len(set(cold_ids.tolist()).intersection(set(warm_small_ids.tolist()))) == 0

    warm_mask = np.ones(meta["num_items"], dtype=np.bool_)
    warm_mask[cold_ids] = False
    emb_clean, emb_diag = encode_kuairec_chinese_text_embeddings(
        cap_df, num_items=meta["num_items"], warm_item_mask=warm_mask, encoder_mode="tfidf", dim=32, seed=42
    )
    assert emb_diag["interaction_data_touched"] is False
    assert emb_diag["unique_embedding_ratio"] >= 0.95

    # Counterfactual cold-item mutation: mutating cold captions must leave warm item embeddings identical (0.0 diff)
    cap_mut = cap_df.copy()
    cap_mut.loc[cap_mut["item_id"].isin(set(cold_ids.tolist())), "caption"] = "完全随机噪声字符串XYZ999"
    emb_mut, _ = encode_kuairec_chinese_text_embeddings(
        cap_mut, num_items=meta["num_items"], warm_item_mask=warm_mask, encoder_mode="tfidf", dim=32, seed=42
    )
    assert float(np.max(np.abs(emb_clean[warm_mask] - emb_mut[warm_mask]))) == 0.0

    # Exact dense oracle check on cold_30: Oracle top-10 must achieve NDCG@10 == 1.0 & beat uniform!
    cold_set = set(cold_ids.tolist())
    sub_small = small_df[small_df["item_id"].isin(cold_set)]
    eval_users = sorted(sub_small["user_id"].unique().astype(int).tolist())
    oracle_recs = {}
    rng = np.random.default_rng(7)
    unif_recs = {}
    for u, grp in sub_small.groupby("user_id"):
        top10 = grp.sort_values("watch_ratio", ascending=False)["item_id"].astype(int).tolist()[:10]
        oracle_recs[int(u)] = top10
        unif_recs[int(u)] = [int(x) for x in rng.choice(cold_ids, size=10, replace=False).tolist()]

    ev_oracle = evaluate_kuairec_dense_oracle(oracle_recs, small_df, cold_ids, top_k=10, n_bootstrap=40, seed=42)
    ev_unif = evaluate_kuairec_dense_oracle(unif_recs, small_df, cold_ids, top_k=10, n_bootstrap=40, seed=42)
    paired = compare_kuairec_dense_paired(oracle_recs, unif_recs, small_df, cold_ids, top_k=10, n_bootstrap=40, seed=42)
    assert ev_oracle["ndcg_at_10"] == pytest.approx(1.0, abs=1e-5)
    assert ev_oracle["watch_ratio_at_10"] > ev_unif["watch_ratio_at_10"]
    assert paired["sig_watch_gain"] is True and paired["sig_ndcg_gain"] is True



def test_v15_smoke_cli_end_to_end(tmp_path: Path) -> None:
    """Both v1.5 CLI scripts must pass --smoke end-to-end with strict gates & Stage 7 persistence."""
    out_a = tmp_path / "v15_track_a"
    cmd_a = [
        sys.executable, "scripts/run_v15_residual_agen.py",
        "--smoke", "--enable-distill",
        "--output-dir", str(out_a),
        "--val-ndcg-floor", "0.0", "--target-ndcg", "0.0", "--kill-dr-threshold", "-999.0",
        "--distill-batch-size", "32", "--n-bootstrap", "25", "--min-ess", "1.0",
    ]
    res_a = subprocess.run(cmd_a, capture_output=True, text=True, check=False)
    assert res_a.returncode == 0, f"Track A++ smoke failed:\n{res_a.stdout}\n{res_a.stderr}"
    sum_a = load_json(out_a / "v15_residual_agen_summary.json")
    assert sum_a["stage7_checkpoint_saved"] is True
    assert (out_a / "stage7_candidate_pool_cache.pt").exists()
    assert (out_a / "v15_residual_agen_report.md").exists()
    flags_a = sum_a["audit_flags"]
    assert flags_a["train_strictly_before_eval"] is True
    assert flags_a["post_train_filter_applied"] is True
    assert flags_a["rand_ope_touched"] is False
    assert flags_a["test_touched"] is False
    assert sum_a["distillation"]["distilled"] is True
    assert sum_a["distillation"]["beta_ad_effective"] >= 0.15
    pols_a = sum_a["policies_rand_ope"]
    assert "v15_residual_kl_lcb" in pols_a and "v15_agen_plus_e2e" in pols_a
    for m_name in ("v15_residual_kl_lcb", "v15_agen_plus_e2e"):
        assert pols_a[m_name]["ad_ratio"] == pytest.approx(0.2, abs=1e-6)
        assert pols_a[m_name]["consecutive_ad_violations"] == 0

    out_b = tmp_path / "v15_track_b"
    cmd_b = [
        sys.executable, "scripts/run_v15_kuairec_cold_sid.py",
        "--smoke", "--seeds", "42",
        "--output-dir", str(out_b),
        "--max-collision-rate", "0.05", "--n-bootstrap", "25",
    ]
    res_b = subprocess.run(cmd_b, capture_output=True, text=True, check=False)
    assert res_b.returncode == 0, f"Track B++ smoke failed:\n{res_b.stdout}\n{res_b.stderr}"
    sum_b = load_json(out_b / "v15_kuairec_cold_sid_summary.json")
    assert (out_b / "v15_kuairec_cold_sid_report.md").exists()
    assert len(sum_b["per_seed"]) == 1
    s42 = sum_b["per_seed"][0]
    assert s42["collision_gate"]["passed"] is True
    assert s42["collision_gate"]["raw_collision_rate"] < 0.05
    assert s42["split_diag"]["cold_interactions_leaked"] == 0
    assert s42["split_diag"]["small_matrix_pair_overlap"] == 0
    cold30 = s42["subsets"]["cold_30"]
    assert cold30["text_semantic_4l_sid"]["renormalize_masked_log_softmax"] is True
    assert cold30["random_id_ablation"]["renormalize_masked_log_softmax"] is True
    assert cold30["text_semantic_4l_sid"]["watch_ratio_at_10"] > 0.0
