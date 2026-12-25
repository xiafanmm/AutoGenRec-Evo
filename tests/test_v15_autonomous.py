"""Unit and end-to-end smoke tests for AutoGenRec-Evo v1.5 (Track A++ & Track B++)."""

from __future__ import annotations

import copy
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from data.kuairec_loader import (
    KUAIREC_MIRROR_URLS,
    compare_kuairec_dense_paired,
    discover_kuairec_dir,
    download_kuairec_dataset,
    encode_kuairec_chinese_text_embeddings,
    evaluate_kuairec_dense_oracle,
    generate_synthetic_kuairec_smoke,
    load_kuairec_dataset,
    split_kuairec_cold_items_and_mask,
)
from data.preprocess import generate_synthetic_smoke
from eval_ope.unbiased_ope import load_rand_ope_readonly
from models.genrec.model import GenRecDecoder
from models.rqvae.letter_rqvae import train_letter_rqvae_pipeline
from models.rqvae.train_rqvae import BOS_TOKEN_ID, PAD_TOKEN_ID, assign_semantic_ids
from models.utils import load_config, load_json
from posttrain.v14_personalized import TrainOnlyInteractionFeaturizer
from posttrain.v15_residual_agen import (
    AGENPlusDistiller,
    ResidualKLLCBReranker,
    _compute_anchor_token_forward_kl,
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



def test_v15_b1_pure_item_orthogonality_and_no_in_sample_tr_leak(tmp_path: Path) -> None:
    """B1 regression: pure item-only data must yield Stage-2 delta_r2 <= 0.005 & between-item var share < 5%."""
    cfg = load_config("configs/p1_smoke.yaml")
    cfg["seed"] = 19
    cfg["data"]["num_users"] = 80
    cfg["data"]["num_items"] = 30
    cfg["data"]["num_interactions"] = 2400
    cfg["data"]["num_rand_interactions"] = 4800
    data_dir = tmp_path / "kuairand_pure_item"
    generate_synthetic_smoke(cfg, data_dir)
    items_df = pd.read_csv(data_dir / "items.csv")
    train_df = pd.read_csv(data_dir / "train_interactions.csv")
    rand_cal_df = pd.read_csv(data_dir / "rand_cal_interactions.csv")
    uf = np.load(data_dir / "user_features.npy")
    itf = np.load(data_dir / "item_features.npy")
    is_ad = items_df["is_ad"].to_numpy(dtype=np.int64)

    inter = TrainOnlyInteractionFeaturizer(len(uf), len(items_df), itf, svd_dim=12, seed=42)
    inter_p = inter.fit(train_df, items_df=items_df)

    # Pure item main effect (ZERO u x i personalization)
    rng = np.random.default_rng(77)
    item_true = rng.uniform(5.0, 95.0, size=len(items_df))
    cal_pure = rand_cal_df.copy()
    i_col = cal_pure["item_id"].to_numpy(dtype=np.int64)
    cal_pure["play_time"] = np.clip(item_true[i_col] + rng.normal(0.0, 2.0, size=len(cal_pure)), 0.1, 120.0)
    cal_pure["ecpm_proxy"] = 0.0
    cal_pure["hate"] = 0
    cal_pure["click"] = (item_true[i_col] > 45.0).astype(np.int64)

    rr = ResidualKLLCBReranker(
        uf, itf, is_ad, inter, n_folds=3, n_boot_per_fold=3,
        max_iter_stage1=25, max_iter_stage2=20, seed=42,
    )
    prov = rr.fit(cal_pure, train_max_ts=inter_p["train_max_ts"], source_split="rand_cal", n_bootstrap=30)
    gate = prov["p0_residual_gate"]
    assert gate["delta_r2"] <= 0.005, f"Stage-2 stole item main effect: delta_r2={gate['delta_r2']}"
    assert gate["s2_between_item_var_share"] < 0.05, f"Between-item var share too high: {gate['s2_between_item_var_share']}"

    # Also check full user x item grid orthogonality: between-item variance share of s2_mu < 5%
    eval_u = np.arange(min(30, len(uf)), dtype=np.int64)
    eval_i = np.arange(min(40, len(items_df)), dtype=np.int64)
    uu, ii = np.repeat(eval_u, len(eval_i)), np.tile(eval_i, len(eval_u))
    s2_grid = rr.predict_decomposed(uu, ii, oof_mode=False)["s2_mu"].reshape(len(eval_u), len(eval_i))
    tot_v = float(np.var(s2_grid))
    if tot_v > 1e-12:
        between_share = float(np.var(s2_grid.mean(axis=0)) / tot_v)
        assert between_share < 0.05, f"Grid between-item variance share={between_share:.4f} >= 0.05"


def test_v15_b2_mixed_length_token_forward_kl_order_and_w3_determinism() -> None:
    """B2 + W3 regression: mixed-length token KL matches single-example (<1e-6) & distill is deterministic."""
    torch.manual_seed(11)
    pol = GenRecDecoder(vocab_size=32, d_model=24, n_heads=4, n_layers=1, d_ff=48, max_seq_len=64, dropout=0.0, pad_token_id=PAD_TOKEN_ID)
    ref = copy.deepcopy(pol).eval()
    # Perturb policy weights so KL > 0 and differs across examples
    with torch.no_grad():
        for p in pol.parameters():
            p.add_(0.15 * torch.randn_like(p))
    pol.eval()

    ctxs = [[1, 4, 5, 6, 7, 8], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], [1, 9, 8, 7, 6, 5], [1, 3, 5, 7, 9, 11, 13, 15, 17]]
    anchors = [[12, 13, 14, 15, 16], [16, 17, 18, 19, 20], [20, 21, 22, 23, 24], [10, 11, 12, 13, 14]]
    batched = _compute_anchor_token_forward_kl(pol, ref, ctxs, anchors, torch.device("cpu"), tokens_per_item=5)
    singles = torch.cat([
        _compute_anchor_token_forward_kl(pol, ref, [c], [a], torch.device("cpu"), tokens_per_item=5)
        for c, a in zip(ctxs, anchors)
    ], dim=0)
    assert float(torch.max(torch.abs(batched - singles)).item()) < 1e-6

    # W3: same-process determinism of AGENPlusDistiller.distill even with dropout > 0
    rng = np.random.default_rng(5)
    codes = rng.integers(0, 6, size=(20, 3))
    sid_payload, _ = assign_semantic_ids(codes, ["AD" if i < 4 else "NORMAL" for i in range(20)], codebook_size=6)
    base_p = GenRecDecoder(vocab_size=int(sid_payload["vocab_size"]), d_model=24, n_heads=4, n_layers=1, d_ff=48, max_seq_len=64, dropout=0.2, pad_token_id=PAD_TOKEN_ID)

    class _MockRR:
        def predict_combined_lcb(self, u, i, **_kw):
            return np.sin(u + i).astype(np.float64)

    cands = {u: {"org": [(i, -1.0 - 0.1 * i) for i in range(4, 16)], "ad": [(i, -1.0 - 0.1 * i) for i in range(4)]} for u in range(4)}
    u_ctx = {u: [BOS_TOKEN_ID] + sid_payload["items"][str(4 + u)]["token_ids"] for u in range(4)}
    p1, p2 = copy.deepcopy(base_p), copy.deepcopy(base_p)
    AGENPlusDistiller(p1, copy.deepcopy(base_p), sid_payload["items"], torch.device("cpu"), tokens_per_item=int(sid_payload["tokens_per_item"])).distill(_MockRR(), cands, u_ctx, epochs=2, batch_size=4, distill_batch_size=16, seed=99)
    AGENPlusDistiller(p2, copy.deepcopy(base_p), sid_payload["items"], torch.device("cpu"), tokens_per_item=int(sid_payload["tokens_per_item"])).distill(_MockRR(), cands, u_ctx, epochs=2, batch_size=4, distill_batch_size=16, seed=99)
    max_w_diff = max(float(torch.max(torch.abs(a - b)).item()) for a, b in zip(p1.parameters(), p2.parameters()))
    assert max_w_diff == 0.0


def test_v15_b3_kuairec_missing_captions_reject_and_local_zip_download(tmp_path: Path) -> None:
    """B3 regression: missing/empty KuaiRec captions must fail loudly (no ID-hash fallback) & zip download works."""
    raw_dir = generate_synthetic_kuairec_smoke(tmp_path / "kuairec_src", num_users=24, num_items=60, seed=7)

    # 1. Local file:// zip auto-download & safe extraction must succeed and load cleanly
    zip_path = tmp_path / "KuaiRec2.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for fname in ("small_matrix.csv", "big_matrix.csv", "kuairec_caption_category.csv"):
            zf.write(raw_dir / fname, arcname=f"KuaiRec 2.0/data/{fname}")
    dl_dir = download_kuairec_dataset(tmp_path / "kuairec_dl", url=zip_path.as_uri())
    assert discover_kuairec_dir(dl_dir, require_caption=True) == dl_dir
    _, _, cap_df, meta = load_kuairec_dataset(dl_dir, require_captions=True)
    assert meta["has_caption_file"] is True and len(cap_df) == meta["num_items"]

    # 2. Removing kuairec_caption_category.csv must cause discover=None & FileNotFoundError (NO silent fallback!)
    (dl_dir / "kuairec_caption_category.csv").unlink()
    assert discover_kuairec_dir(dl_dir, require_caption=True) is None
    with pytest.raises(FileNotFoundError, match="caption file missing"):
        load_kuairec_dataset(dl_dir, require_captions=True)

    # 3. Empty/blank caption DataFrame must raise ValueError (NO silent "视频_{idx}" fallback!)
    empty_cap = pd.DataFrame({"video_id": np.arange(20), "caption": [""] * 20})
    with pytest.raises(ValueError, match="coverage too low"):
        encode_kuairec_chinese_text_embeddings(empty_cap, num_items=20, encoder_mode="tfidf", dim=8, seed=42)
    no_cols_cap = pd.DataFrame({"video_id": np.arange(20)})
    with pytest.raises(ValueError, match="none of the required"):
        encode_kuairec_chinese_text_embeddings(no_cols_cap, num_items=20, encoder_mode="tfidf", dim=8, seed=42)


def test_v15_1_duplicate_captions_static_meta_fusion_and_zero_leak(tmp_path: Path) -> None:
    """v1.5.1: Zenodo 18164998 default, duplicate-caption de-collision (<5%), & 0 dynamic/cold leak."""
    assert "18164998" in KUAIREC_MIRROR_URLS[0]

    raw_dir = generate_synthetic_kuairec_smoke(tmp_path / "kuairec_dup", num_users=50, num_items=180, seed=42)
    # Inject 15% exact duplicate captions (mirroring real KuaiRec 2.0's 8.6% duplicate captions)
    cap_csv = pd.read_csv(raw_dir / "kuairec_caption_category.csv")
    dup_template = cap_csv.iloc[0].copy()
    for idx in range(1, 28):
        for col in ("manual_cover_text", "caption", "topic_tag", "first_level_category_name", "second_level_category_name", "third_level_category_name"):
            cap_csv.at[idx, col] = dup_template[col]
    cap_csv.to_csv(raw_dir / "kuairec_caption_category.csv", index=False)

    big_df, small_df, cap_df, meta = load_kuairec_dataset(raw_dir, require_captions=True)
    assert meta["has_item_categories"] is True and meta["has_item_daily_static"] is True
    for forbidden in ("play_cnt", "like_cnt", "show_cnt", "date"):
        assert forbidden not in cap_df.columns

    cold_ids, _, warm_big, split_diag = split_kuairec_cold_items_and_mask(big_df, small_df, meta["num_items"], cold_ratio=0.30, seed=42)
    assert split_diag["cold_interactions_leaked"] == 0
    warm_mask = np.ones(meta["num_items"], dtype=np.bool_)
    warm_mask[cold_ids] = False

    # Pure text vs fused text+static-meta: unique_emb jumps from <=0.88 to >=0.99 & RQ-VAE collision < 5%
    _, diag_text_only = encode_kuairec_chinese_text_embeddings(cap_df, meta["num_items"], warm_mask, encoder_mode="tfidf", dim=32, seed=42, meta_weight=0.0)
    emb_fused, diag_fused = encode_kuairec_chinese_text_embeddings(cap_df, meta["num_items"], warm_mask, encoder_mode="tfidf", dim=32, seed=42, meta_weight=0.20)
    assert diag_text_only["unique_embedding_ratio"] <= 0.88
    assert diag_fused["static_meta_fused"] is True
    assert diag_fused["unique_embedding_ratio"] >= 0.99
    assert diag_fused["text_cosine_share"] > 0.95

    items_meta_dir = tmp_path / "items_meta"
    items_meta_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"item_id": np.arange(meta["num_items"]), "video_type": ["NORMAL"] * meta["num_items"], "is_ad": 0}).to_csv(items_meta_dir / "items.csv", index=False)
    rq_cfg = {
        "seed": 42, "device": "cpu", "paths": {"data_dir": str(items_meta_dir)},
        "rqvae": {"num_layers": 4, "codebook_size": 64, "hidden_dim": 64, "latent_dim": 32, "commitment_cost": 0.25, "sinkhorn_eps": 0.05, "sinkhorn_iters": 3, "batch_size": 32, "epochs": 80, "lr": 3e-3, "kmeans_init": True},
    }
    rq_stats = train_letter_rqvae_pipeline(
        rq_cfg, symmetric_features=emb_fused, warm_collab_targets=np.zeros((meta["num_items"], 16), np.float32),
        active_warm_mask=np.zeros(meta["num_items"], dtype=bool), cold_item_ids=cold_ids,
        output_dir=tmp_path / "rq_out", lambda_cf=0.02, lambda_div=0.002, sinkhorn_last_layer_only=True,
    )
    assert rq_stats["raw_collision_rate"] < 0.05

    # Counterfactual 1: corrupt decoy interaction cols in item_daily_features.csv & cold rows in big_matrix.csv -> diff == 0.0
    daily_mut = pd.read_csv(raw_dir / "item_daily_features.csv")
    daily_mut["play_cnt"] = 999_999_999
    daily_mut["like_cnt"] = 888_888_888
    daily_mut["show_cnt"] = 777_777_777
    daily_mut.to_csv(raw_dir / "item_daily_features.csv", index=False)
    big_mut = pd.read_csv(raw_dir / "big_matrix.csv")
    big_mut.loc[big_mut["video_id"].isin(set(cold_ids.tolist())), "watch_ratio"] = 4.99
    big_mut.to_csv(raw_dir / "big_matrix.csv", index=False)
    _, _, cap_mut_loaded, _ = load_kuairec_dataset(raw_dir, require_captions=True)
    emb_after_inter_mut, _ = encode_kuairec_chinese_text_embeddings(cap_mut_loaded, meta["num_items"], warm_mask, encoder_mode="tfidf", dim=32, seed=42, meta_weight=0.20)
    assert float(np.max(np.abs(emb_fused - emb_after_inter_mut))) == 0.0

    # Counterfactual 2: corrupt cold items' static metadata -> warm items' embeddings diff == 0.0
    cap_cold_mut = cap_df.copy()
    c_mask = cap_cold_mut["item_id"].isin(set(cold_ids.tolist()))
    cap_cold_mut.loc[c_mask, "video_duration"] = 999_999
    cap_cold_mut.loc[c_mask, "author_id"] = 9_999_999
    cap_cold_mut.loc[c_mask, "music_id"] = 8_888_888
    emb_after_cold_mut, _ = encode_kuairec_chinese_text_embeddings(cap_cold_mut, meta["num_items"], warm_mask, encoder_mode="tfidf", dim=32, seed=42, meta_weight=0.20)
    assert float(np.max(np.abs(emb_fused[warm_mask] - emb_after_cold_mut[warm_mask]))) == 0.0
