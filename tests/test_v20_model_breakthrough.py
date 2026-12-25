"""Unit, counterfactual zero-leakage, and end-to-end smoke tests for AutoGenRec-Evo v2.0 (P0+P1+P2)."""

from __future__ import annotations

import copy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from data.preprocess import generate_synthetic_smoke
from models.genrec.trie import analyze_ad_slot_distribution
from models.genrec.v20_unified import (
    BackboneNeuralResidualCritic,
    CausalRollingContextBuilder,
    FB_CLICK,
    FB_HATE,
    FB_LONG_WATCH,
    FB_SKIP,
    FullCatalogSoftAWRAligner,
    V20UnifiedGenRec,
    build_causal_sft_examples,
    classify_4state_feedback,
    collate_causal_contexts,
    decode_hybrid_mix_slate_batch,
    extract_backbone_user_hidden,
    extract_rqvae_codebook_init,
    fit_train_d2q_and_logq_stats,
    resolve_v20_backbone_arch,
    select_soft_awr_hyperparams_on_cal_val,
    train_v20_causal_debiased_sft,
)
from models.rqvae.train_rqvae import assign_semantic_ids
from models.utils import load_config, load_json


def test_v20_p0_causal_rolling_context_future_zero_leak() -> None:
    """P0: Mutating/injecting future rows (`ts >= cutoff`) must yield exact 0.0 diff in context & logits."""
    # Verify 4-state feedback classification covers all 4 states
    fb = classify_4state_feedback(
        click=np.array([0, 1, 1, 1]), play_time=np.array([0.0, 5.0, 45.0, 50.0]),
        hate=np.array([0, 0, 0, 1]), long_watch_thr=20.0,
    )
    assert fb.tolist() == [FB_SKIP, FB_CLICK, FB_LONG_WATCH, FB_HATE]

    base_rows = []
    for u in range(6):
        for k in range(10):
            base_rows.append({
                "user_id": u, "item_id": (u * 5 + k) % 30, "timestamp": 1000 + k * 120,
                "click": 1 if k % 2 == 0 else 0, "play_time": 35.0 if k % 4 == 0 else 6.0,
                "hate": 1 if k == 3 else 0, "ecpm_proxy": 2.0 if k % 3 == 0 else 0.0,
            })
    df_clean = pd.DataFrame(base_rows)
    cutoff_ts = 1600  # strictly keeps k=0..4 (ts=1000..1480 < 1600)

    # Counterfactual: heavily corrupt ALL rows with ts >= cutoff_ts AND append 50 fake future rows!
    df_future_mut = df_clean.copy()
    fmask = df_future_mut["timestamp"] >= cutoff_ts
    df_future_mut.loc[fmask, "item_id"] = 29
    df_future_mut.loc[fmask, "play_time"] = 9999.0
    df_future_mut.loc[fmask, "hate"] = 1
    extra = pd.DataFrame([
        {"user_id": u, "item_id": 28, "timestamp": cutoff_ts + j * 10, "click": 1, "play_time": 500.0, "hate": 0, "ecpm_proxy": 99.0}
        for u in range(6) for j in range(5)
    ])
    df_future_mut = pd.concat([df_future_mut, extra], ignore_index=True)

    train_only = df_clean[df_clean["timestamp"] < cutoff_ts].copy()
    d2q = fit_train_d2q_and_logq_stats(train_only, num_items=30)
    b_c = CausalRollingContextBuilder(d2q, max_history_len=16).ingest_dataframes([df_clean])
    b_m = CausalRollingContextBuilder(d2q, max_history_len=16).ingest_dataframes([df_future_mut])

    ctxs_c, diag_c = b_c.build_eval_contexts(list(range(6)), global_cutoff_ts=cutoff_ts)
    ctxs_m, diag_m = b_m.build_eval_contexts(list(range(6)), global_cutoff_ts=cutoff_ts)
    assert diag_c["strict_lt_violations"] == 0 and diag_m["strict_lt_violations"] == 0
    for u in range(6):
        assert ctxs_c[u]["max_ts"] < cutoff_ts
        for key in ("item", "fb", "dt", "rec", "d2q"):
            assert np.array_equal(ctxs_c[u][key], ctxs_m[u][key]), f"Future leak in {key}!"

    torch.manual_seed(7)
    mdl = V20UnifiedGenRec(num_items=30, d_model=32, n_heads=4, n_layers=1, d_ff=64, max_seq_len=16, dropout=0.0, use_hybrid_sid_head=False).eval()
    with torch.no_grad():
        lc = mdl.score_full_catalog(mdl.encode_user_hidden(*collate_causal_contexts([ctxs_c[u] for u in range(6)], 16, torch.device("cpu"))))
        lm = mdl.score_full_catalog(mdl.encode_user_hidden(*collate_causal_contexts([ctxs_m[u] for u in range(6)], 16, torch.device("cpu"))))
    assert float(torch.max(torch.abs(lc - lm)).item()) == 0.0


def test_v20_p1_hybrid_head_codebook_init_and_ad_guardrails() -> None:
    """P1: Hybrid Dense-SID head matches exact full-catalog scoring & enforces AdRatio==0.200 / 0 consec ads."""
    torch.manual_seed(42)
    rng = np.random.default_rng(13)
    num_items = 50
    codes = rng.integers(0, 16, size=(num_items, 4))
    is_ad = np.array([1 if i < 10 else 0 for i in range(num_items)], dtype=np.int64)
    vtypes = ["AD" if a == 1 else "NORMAL" for a in is_ad.tolist()]
    sid_payload, _ = assign_semantic_ids(codes, vtypes, codebook_size=16)
    item_codes, _ = extract_rqvae_codebook_init(sid_payload, num_items=num_items)
    cb_w = rng.normal(0.0, 1.0, size=(4, 16, 12)).astype(np.float32)
    sem_feats = rng.normal(0.0, 1.0, size=(num_items, 16)).astype(np.float32)

    mdl = V20UnifiedGenRec(
        num_items=num_items, d_model=32, n_heads=4, n_layers=1, d_ff=64, max_seq_len=12, dropout=0.0,
        use_hybrid_sid_head=True, item_codes=item_codes, codebook_size=16,
        rqvae_codebook_weights=cb_w, item_semantic_features=sem_feats, item_is_ad=is_ad,
    ).eval()

    ctxs = {
        u: {"item": np.array([10 + u, 12 + u], dtype=np.int64), "fb": np.array([3, 4], dtype=np.int64),
            "dt": np.array([1, 3], dtype=np.int64), "rec": np.array([4, 2], dtype=np.int64), "d2q": np.array([3, 7], dtype=np.int64)}
        for u in range(12)
    }
    recs = decode_hybrid_mix_slate_batch(mdl, ctxs, is_ad, torch.device("cpu"), top_k=10, target_ad_slots=2)
    slot = analyze_ad_slot_distribution(recs, is_ad)
    assert slot["ad_ratio_mean"] == pytest.approx(0.2, abs=1e-6)
    assert slot["consecutive_ad_violations"] == 0

    # Verify exact single-forward full-catalog top-1 organic item matches brute-force full-catalog logits
    with torch.no_grad():
        all_e = mdl.get_all_item_embeddings()
        h_u = mdl.encode_user_hidden(*collate_causal_contexts([ctxs[0]], 12, torch.device("cpu")), all_item_embs=all_e)
        full_lg = mdl.score_full_catalog(h_u, all_item_embs=all_e)[0].numpy()
    best_org = int(np.flatnonzero(is_ad == 0)[int(np.argmax(full_lg[is_ad == 0]))])
    assert recs[0][0] == best_org


def test_v20_p2_backbone_critic_orthogonality_and_zero_rand_ope_leak(tmp_path: Path) -> None:
    """P2: Neural Residual Critic has exact 0.0 grid between-item variance, 0 OOF leak & 0 rand_ope/test leak."""
    cfg = load_config("configs/p1_smoke.yaml")
    cfg["seed"] = 23
    cfg["data"]["num_users"] = 60
    cfg["data"]["num_items"] = 36
    cfg["data"]["num_interactions"] = 1800
    cfg["data"]["num_rand_interactions"] = 2400
    data_dir = tmp_path / "data"
    generate_synthetic_smoke(cfg, data_dir)

    items_df = pd.read_csv(data_dir / "items.csv")
    train_df = pd.read_csv(data_dir / "train_interactions.csv")
    val_df = pd.read_csv(data_dir / "val_interactions.csv")
    rand_cal_df = pd.read_csv(data_dir / "rand_cal_interactions.csv")
    is_ad = items_df["is_ad"].to_numpy(dtype=np.int64)
    n_items = len(items_df)
    train_max_ts = int(train_df["timestamp"].max())

    d2q = fit_train_d2q_and_logq_stats(train_df, num_items=n_items)
    b_tr = CausalRollingContextBuilder(d2q, max_history_len=12).ingest_dataframes([train_df])
    b_tv = CausalRollingContextBuilder(d2q, max_history_len=12).ingest_dataframes([train_df, val_df])
    ex_sft = build_causal_sft_examples(b_tr, max_examples_per_user=8, seed=42)

    torch.manual_seed(42)
    base_m = V20UnifiedGenRec(num_items=n_items, d_model=32, n_heads=4, n_layers=1, d_ff=64, max_seq_len=12, dropout=0.0, use_hybrid_sid_head=False)
    train_v20_causal_debiased_sft(base_m, ex_sft, d2q["log_q"], torch.device("cpu"), epochs=2, batch_size=64, lr=2e-3, seed=42)

    cal_users = sorted(rand_cal_df["user_id"].unique().astype(int).tolist())
    cal_ctxs, _ = b_tv.build_eval_contexts(cal_users, global_cutoff_ts=int(rand_cal_df["timestamp"].min()))
    h_map, item_embs = extract_backbone_user_hidden(base_m, cal_ctxs, torch.device("cpu"))

    # 1. Pure item-only data -> exact 0.0 population between-item variance share!
    rng = np.random.default_rng(55)
    it_true = rng.uniform(5.0, 90.0, size=n_items)
    cal_pure = rand_cal_df.copy()
    cal_pure["play_time"] = np.clip(it_true[cal_pure["item_id"].to_numpy()] + rng.normal(0.0, 2.0, len(cal_pure)), 0.1, 120.0)
    cal_pure["ecpm_proxy"] = 0.0
    cal_pure["hate"] = 0

    c_clean = BackboneNeuralResidualCritic(n_items, d_model=32, n_folds=3, n_boot_per_fold=2, rank=16, epochs=5, seed=42)
    prov = c_clean.fit(cal_pure, h_map, item_embs, torch.device("cpu"), train_max_ts=train_max_ts, source_split="rand_cal", n_bootstrap=25)
    assert prov["rand_ope_touched"] is False and prov["test_touched"] is False
    assert prov["p0_critic_gate"]["delta_r2"] <= 0.005

    h_pop = np.stack([h_map[u] for u in cal_users], axis=0)
    s2_grid = c_clean.predict_full_catalog_decomposed(h_pop, oof_mode=False)["s2_mu"]
    tot_v = float(np.var(s2_grid))
    if tot_v > 1e-12:
        assert float(np.var(s2_grid.mean(axis=0)) / tot_v) < 1e-5

    # 2. Counterfactual fold-0 corruption in rand_cal -> fold-0 OOF diff == 0.0!
    f0_u = sorted(u for u, f in c_clean.oof_user_fold_map.items() if f == 0)
    cal_mut = cal_pure.copy()
    cal_mut.loc[cal_mut["user_id"].isin(set(f0_u)), "play_time"] = 9999.0
    c_mut = BackboneNeuralResidualCritic(n_items, d_model=32, n_folds=3, n_boot_per_fold=2, rank=16, epochs=5, seed=42)
    c_mut.fit(cal_mut, h_map, item_embs, torch.device("cpu"), train_max_ts=train_max_ts, source_split="rand_cal", n_bootstrap=25)
    h_f0 = np.stack([h_map[u] for u in f0_u[:6]], axis=0)
    d_c = c_clean.predict_full_catalog_decomposed(h_f0, user_ids=f0_u[:6], oof_mode=True)
    d_m = c_mut.predict_full_catalog_decomposed(h_f0, user_ids=f0_u[:6], oof_mode=True)
    for k in ("s1_mu", "s1_std", "s2_mu", "s2_std", "hate"):
        assert float(np.max(np.abs(d_c[k] - d_m[k]))) == 0.0

    # 3. Dirac beta_ad < 0.10 guard & Soft-AWR E2E alignment
    with pytest.raises(ValueError, match="Dirac"):
        select_soft_awr_hyperparams_on_cal_val(
            base_m, c_clean, cal_ctxs, cal_ctxs, cal_pure, val_df, is_ad, torch.device("cpu"),
            gamma_grid=(0.0,), beta_org_grid=(0.5,), beta_ad_grid=(0.05,),
        )
    p2_m = copy.deepcopy(base_m)
    st = FullCatalogSoftAWRAligner(p2_m, base_m, is_ad, torch.device("cpu")).align(
        c_clean, cal_ctxs, cal_pure, ex_sft, gamma=0.5, beta_org=0.55, beta_ad=0.05,
        epochs=2, batch_size=16, lr=1e-3, train_max_ts=train_max_ts, seed=42,
    )
    assert st["aligned"] is True and st["beta_ad_effective"] >= 0.15 and st["zero_online_reranker"] is True


def test_v20_breakthrough_smoke_cli_end_to_end(tmp_path: Path) -> None:
    """End-to-end --smoke test for scripts/run_v20_model_breakthrough.py with rand_ope/test isolation."""
    out_dir = tmp_path / "v20_smoke"
    cmd = [
        sys.executable, "scripts/run_v20_model_breakthrough.py",
        "--smoke", "--output-dir", str(out_dir), "--val-ndcg-floor", "0.0",
        "--n-bootstrap", "25", "--min-ess", "1.0",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"v2.0 smoke failed:\n{res.stdout}\n{res.stderr}"
    summary = load_json(out_dir / "v20_breakthrough_summary.json")
    assert (out_dir / "v20_breakthrough_report.md").exists()
    flags = summary["audit_flags"]
    assert flags["train_strictly_before_eval"] is True
    assert flags["post_train_filter_applied"] is True
    assert flags["causal_rolling_strict_lt_verified"] is True
    assert flags["rqvae_codebook_init_loaded"] is True
    assert summary["rqvae_codebook_init_loaded"] is True
    assert summary["p2_align_stats"]["critic_oof_mode"] is True
    assert flags["rand_ope_touched"] is False
    assert flags["test_touched"] is False
    assert flags["proxy_simulator_used"] is False
    pols = summary["policies_rand_ope"]
    for arm in (
        "sft_v15_baseline", "v20_p0_causal_debiased_sft",
        "v20_p0_p1_hybrid_head", "v20_p0_p1_p2_e2e_soft_awr", "global_top10_floor",
    ):
        assert arm in pols
        assert pols[arm]["ad_ratio"] == pytest.approx(0.2, abs=1e-6)
        assert pols[arm]["consecutive_ad_violations"] == 0


def test_v20_counterfactual_rand_ope_test_disk_corruption_zero_diff(tmp_path: Path) -> None:
    """Corrupting rand_ope & test labels on disk must cause exact 0.0 diff in P0/P1/P2 training & alignment."""
    from scripts.run_v20_model_breakthrough import run_v20_model_breakthrough_suite
    from scripts.run_v14_personalized_kl_lcb import _prepare_smoke_cfg

    base_cfg = load_config("configs/p1_smoke.yaml")
    out_a = tmp_path / "run_clean"
    cfg_a = _prepare_smoke_cfg(base_cfg, out_a)
    cfg_a["data"]["num_users"] = 40
    cfg_a["data"]["num_items"] = 40
    cfg_a["data"]["num_interactions"] = 1000
    cfg_a["data"]["num_rand_interactions"] = 1000
    cfg_a["genrec"]["max_eval_users"] = 25
    generate_synthetic_smoke(cfg_a, Path(cfg_a["paths"]["data_dir"]))
    sum_a = run_v20_model_breakthrough_suite(cfg_a, out_a, smoke=True, val_ndcg_floor=0.0, n_bootstrap=20, min_ess=1.0)

    # Copy exact data dir, then heavily corrupt ALL labels & drop 5 users in rand_ope & test on disk (W1)
    out_b = tmp_path / "run_corrupted"
    cfg_b = _prepare_smoke_cfg(base_cfg, out_b)
    cfg_b["genrec"]["max_eval_users"] = 25
    import shutil
    shutil.copytree(Path(cfg_a["paths"]["data_dir"]), Path(cfg_b["paths"]["data_dir"]))
    for fname in ("rand_ope_interactions.csv", "test_interactions.csv"):
        p = Path(cfg_b["paths"]["data_dir"]) / fname
        df = pd.read_csv(p)
        drop_u = set(sorted(df["user_id"].unique().tolist())[:5])
        df = df[~df["user_id"].isin(drop_u)].copy()
        df["click"] = 0
        df["play_time"] = 0.0
        df["hate"] = 1
        df["ecpm_proxy"] = 0.0
        df.to_csv(p, index=False)
    sum_b = run_v20_model_breakthrough_suite(cfg_b, out_b, smoke=True, val_ndcg_floor=0.0, n_bootstrap=20, min_ess=1.0)

    assert sum_a["p0_train_stats"]["epoch_logs"] == sum_b["p0_train_stats"]["epoch_logs"]
    assert sum_a["p1_train_stats"]["epoch_logs"] == sum_b["p1_train_stats"]["epoch_logs"]
    assert sum_a["p2_critic_gate"]["delta_r2"] == sum_b["p2_critic_gate"]["delta_r2"]
    assert sum_a["p2_pareto_selection"]["selected"] == sum_b["p2_pareto_selection"]["selected"]
    assert sum_a["p2_align_stats"]["epoch_logs"] == sum_b["p2_align_stats"]["epoch_logs"]


def test_v20_b1_millisecond_timestamp_normalization() -> None:
    """B1: Millisecond timestamps (>1e11) must normalize to seconds for dt/rec buckets & recency hours."""
    offsets_sec = [0, 30, 300, 7200, 86400]
    base_s = 1_650_000_000
    rows_s = [
        {"user_id": 0, "item_id": k, "timestamp": base_s + dt, "click": 1, "play_time": 25.0, "hate": 0, "ecpm_proxy": 0.0}
        for k, dt in enumerate(offsets_sec)
    ]
    rows_ms = [{**r, "timestamp": int(r["timestamp"]) * 1000} for r in rows_s]
    df_s, df_ms = pd.DataFrame(rows_s), pd.DataFrame(rows_ms)
    d2q = fit_train_d2q_and_logq_stats(df_s, num_items=10)
    b_s = CausalRollingContextBuilder(d2q, max_history_len=16).ingest_dataframes([df_s])
    b_ms = CausalRollingContextBuilder(d2q, max_history_len=16).ingest_dataframes([df_ms])
    assert b_s.ts_unit_scale == 1.0 and b_ms.ts_unit_scale == 1000.0

    cutoff_s = base_s + offsets_sec[-1] + 86400  # exactly 24h after last event
    ctxs_s, diag_s = b_s.build_eval_contexts([0], global_cutoff_ts=cutoff_s)
    ctxs_ms, diag_ms = b_ms.build_eval_contexts([0], global_cutoff_ts=cutoff_s * 1000)
    assert np.array_equal(ctxs_s[0]["dt"], ctxs_ms[0]["dt"])
    assert np.array_equal(ctxs_s[0]["rec"], ctxs_ms[0]["rec"])
    assert int(ctxs_ms[0]["dt"].min()) < 15 and int(ctxs_ms[0]["rec"].min()) < 15
    assert diag_ms["ts_unit"] == "ms"
    assert diag_ms["median_recency_gap_hours"] == pytest.approx(24.0, abs=1e-3)
    assert diag_s["median_recency_gap_hours"] == pytest.approx(24.0, abs=1e-3)


def test_v20_b2_rqvae_codebook_init_quantizers_and_legacy(tmp_path: Path) -> None:
    """B2: extract_rqvae_codebook_init loads quantizers.{l}.embedding.weight, legacy codebooks, & warns on mismatch."""
    rng = np.random.default_rng(7)
    codes = rng.integers(0, 16, size=(24, 4))
    sid_payload, _ = assign_semantic_ids(codes, ["NORMAL"] * 24, codebook_size=16)
    w_true = rng.normal(0.0, 1.0, size=(4, 16, 12)).astype(np.float32)

    p_real = tmp_path / "rqvae_real.pt"
    torch.save({f"quantizers.{l}.embedding.weight": torch.from_numpy(w_true[l]) for l in range(4)}, p_real)
    _, cb_real = extract_rqvae_codebook_init(sid_payload, num_items=24, rqvae_ckpt_path=p_real, strict=True)
    assert cb_real is not None and cb_real.shape == (4, 16, 12) and np.allclose(cb_real, w_true)

    p_leg = tmp_path / "rqvae_legacy.pt"
    torch.save({f"codebooks.{l}.weight": torch.from_numpy(w_true[l]) for l in range(4)}, p_leg)
    _, cb_leg = extract_rqvae_codebook_init(sid_payload, num_items=24, rqvae_ckpt_path=p_leg, strict=True)
    assert cb_leg is not None and np.allclose(cb_leg, w_true)

    p_bad = tmp_path / "rqvae_bad.pt"
    torch.save({"unrelated.weight": torch.zeros(16, 12)}, p_bad)
    with pytest.warns(RuntimeWarning, match="Failed to extract"):
        _, cb_bad = extract_rqvae_codebook_init(sid_payload, num_items=24, rqvae_ckpt_path=p_bad, strict=False)
    assert cb_bad is None
    with pytest.raises(RuntimeError, match="Failed to extract"):
        extract_rqvae_codebook_init(sid_payload, num_items=24, rqvae_ckpt_path=p_bad, strict=True)


def test_v20_b3_chunked_float32_1d_stage1_parity() -> None:
    """B3: Pooled Stage-1 stays 1D float32 and chunked Stage-2 streaming matches unchunked exactly."""
    rng = np.random.default_rng(19)
    n_u, n_i, d = 18, 30, 16
    rows = [
        {"user_id": int(u), "item_id": int(rng.integers(0, n_i)), "timestamp": 2000 + k,
         "click": 1, "play_time": float(rng.uniform(2.0, 50.0)), "hate": 0, "ecpm_proxy": 0.0, "propensity": 1.0 / n_i}
        for u in range(n_u) for k in range(12)
    ]
    h_map = {u: rng.normal(0.0, 1.0, size=d).astype(np.float32) for u in range(n_u)}
    e_all = rng.normal(0.0, 1.0, size=(n_i, d)).astype(np.float32)
    critic = BackboneNeuralResidualCritic(n_i, d_model=d, n_folds=3, n_boot_per_fold=2, rank=8, epochs=3, seed=42)
    critic.fit(pd.DataFrame(rows), h_map, e_all, torch.device("cpu"), source_split="rand_cal", n_bootstrap=10)

    h_arr = np.stack([h_map[u] for u in range(n_u)], axis=0)
    u_ids = list(range(n_u))
    d_big = critic.predict_full_catalog_decomposed(h_arr, oof_mode=False, chunk_size=64)
    d_chk = critic.predict_full_catalog_decomposed(h_arr, oof_mode=False, chunk_size=5)
    assert d_big["s1_mu"].shape == (n_i,) and d_big["s1_mu"].dtype == np.float32
    assert d_big["s1_std"].shape == (n_i,) and d_big["hate"].shape == (n_i,)
    assert d_big["s2_mu"].shape == (n_u, n_i) and d_big["s2_mu"].dtype == np.float32
    for k in ("s1_mu", "s1_std", "s2_mu", "s2_std", "hate"):
        assert float(np.max(np.abs(d_big[k] - d_chk[k]))) < 1e-6

    lcb_big = critic.predict_full_catalog_lcb(h_arr, user_ids=u_ids, oof_mode=True, chunk_size=64)
    lcb_chk = critic.predict_full_catalog_lcb(h_arr, user_ids=u_ids, oof_mode=True, chunk_size=5)
    assert lcb_chk.dtype == np.float32 and lcb_chk.shape == (n_u, n_i)
    assert float(np.max(np.abs(lcb_big - lcb_chk))) < 1e-6


def test_v21_equal_capacity_19_5m_backbone_resolution() -> None:
    """v2.1: Full-mode arch matches ~19.5M sft_v15 capacity while smoke mode stays lightweight."""
    cfg_full = load_config("configs/p1_kuairand_v11_4090.yaml")
    arch_full = resolve_v20_backbone_arch(cfg_full, smoke=False)
    arch_smoke = resolve_v20_backbone_arch(cfg_full, smoke=True)
    assert arch_smoke["d_model"] == 64 and arch_smoke["n_layers"] == 2
    assert arch_full["d_model"] == 384 and arch_full["n_heads"] == 6 and arch_full["n_layers"] == 7

    codes = np.zeros((7583, 4), dtype=np.int64)
    sem = np.zeros((7583, 80), dtype=np.float32)
    is_ad = np.zeros(7583, dtype=np.int64)
    m_p0 = V20UnifiedGenRec(7583, arch_full["d_model"], arch_full["n_heads"], arch_full["n_layers"], arch_full["d_ff"], 32, 0.1, 16, False)
    m_p1 = V20UnifiedGenRec(7583, arch_full["d_model"], arch_full["n_heads"], arch_full["n_layers"], arch_full["d_ff"], 32, 0.1, 16, True, codes, 256, None, sem, is_ad)
    n_p0 = sum(p.numel() for p in m_p0.parameters())
    n_p1 = sum(p.numel() for p in m_p1.parameters())
    assert 18_500_000 <= n_p0 <= 21_500_000, f"Unexpected P0 params: {n_p0}"
    assert 18_500_000 <= n_p1 <= 21_500_000, f"Unexpected P1 params: {n_p1}"

    arch_ovr = resolve_v20_backbone_arch(cfg_full, smoke=False, d_model=512, n_heads=8, n_layers=6, d_ff=2048)
    assert arch_ovr["d_model"] == 512 and arch_ovr["n_heads"] == 8 and arch_ovr["n_layers"] == 6


def test_v21_hate_guardrail_soft_awr_suppresses_hate_items() -> None:
    """v2.1: Hate-guardrail lambda_hate penalizes high-hate items & enforces rand_cal OOF hate_snips_cap."""
    rng = np.random.default_rng(31)
    n_u, n_i, d = 16, 20, 16
    is_ad = np.array([1 if i < 4 else 0 for i in range(n_i)], dtype=np.int64)
    # Items 4,5 have high play_time AND high hate=1; items 6..19 have moderate play_time and hate=0
    rows = []
    for u in range(n_u):
        for it in range(n_i):
            is_bad = it in (4, 5)
            rows.append({
                "user_id": u, "item_id": it, "timestamp": 5000 + it,
                "click": 1, "play_time": 90.0 if is_bad else 40.0,
                "hate": 1 if is_bad else 0, "ecpm_proxy": 2.0 if is_ad[it] else 0.0,
                "propensity": 1.0 / n_i,
            })
    cal_df = pd.DataFrame(rows)
    val_df = cal_df.copy()
    ctxs = {
        u: {"item": np.array([6, 7], dtype=np.int64), "fb": np.array([3, 4], dtype=np.int64),
            "dt": np.array([1, 2], dtype=np.int64), "rec": np.array([3, 1], dtype=np.int64), "d2q": np.array([4, 6], dtype=np.int64)}
        for u in range(n_u)
    }
    torch.manual_seed(7)
    base_m = V20UnifiedGenRec(n_i, d_model=d, n_heads=4, n_layers=1, d_ff=32, max_seq_len=8, dropout=0.0, use_hybrid_sid_head=False)
    h_map, item_embs = extract_backbone_user_hidden(base_m, ctxs, torch.device("cpu"))
    critic = BackboneNeuralResidualCritic(n_i, d_model=d, n_folds=3, n_boot_per_fold=2, rank=8, epochs=3, seed=42)
    critic.fit(cal_df, h_map, item_embs, torch.device("cpu"), source_split="rand_cal", n_bootstrap=10)

    h_arr = np.stack([h_map[u] for u in range(n_u)], axis=0)
    lcb_0 = critic.predict_full_catalog_lcb(h_arr, gamma=0.0, lambda_hate=0.0, oof_mode=False)
    lcb_h = critic.predict_full_catalog_lcb(h_arr, gamma=0.0, lambda_hate=50.0, oof_mode=False)
    assert float((lcb_0[:, 4] - lcb_h[:, 4]).mean()) > 10.0
    assert float((lcb_0[:, 8] - lcb_h[:, 8]).mean()) < float((lcb_0[:, 4] - lcb_h[:, 4]).mean())

    pareto = select_soft_awr_hyperparams_on_cal_val(
        base_m, critic, ctxs, ctxs, cal_df, val_df, is_ad, torch.device("cpu"),
        gamma_grid=(0.0,), beta_org_grid=(0.40,), beta_ad_grid=(0.25,),
        lambda_hate_grid=(0.0, 50.0), hate_snips_cap=0.05, val_ndcg_floor=0.0, seed=42,
    )
    assert pareto["hate_snips_cap"] == pytest.approx(0.05)
    assert pareto["selected"]["feasible_hate_guardrail"] is True
    assert pareto["selected"]["cal_oof_hate_snips"] <= 0.05

    p2_m = copy.deepcopy(base_m)
    st = FullCatalogSoftAWRAligner(p2_m, base_m, is_ad, torch.device("cpu")).align(
        critic, ctxs, cal_df, [], gamma=0.0, beta_org=0.40, beta_ad=0.25,
        lambda_hate=50.0, epochs=1, batch_size=8, lr=1e-3, allow_fp16=True, seed=42,
    )
    assert st["lambda_hate"] == 50.0 and st["aligned"] is True
    assert all(torch.isfinite(p).all().item() for p in p2_m.parameters())


def test_v21_eval_arm_split_causal_ope_ctx_exact_equivalence() -> None:
    """v2.1: _eval_arm_split_causal with cached OPEEvalContext matches uncached evaluation identically."""
    from eval_ope.unbiased_ope import fit_histgbdt_crossfit_direct_model, prepare_ope_eval_context
    from scripts.run_v20_model_breakthrough import _eval_arm_split_causal

    rng = np.random.default_rng(11)
    n_u, n_i = 20, 24
    is_ad = np.array([1 if i < 4 else 0 for i in range(n_i)], dtype=np.int64)
    items_df = pd.DataFrame({"item_id": np.arange(n_i), "is_ad": is_ad, "duration_ms": np.full(n_i, 15000.0)})
    u_feats = rng.normal(0.0, 1.0, size=(n_u, 8)).astype(np.float32)
    i_feats = rng.normal(0.0, 1.0, size=(n_i, 8)).astype(np.float32)
    rows = [
        {"user_id": int(u), "item_id": int(rng.integers(0, n_i)), "timestamp": 1000 + k,
         "click": int(rng.random() < 0.4), "play_time": float(rng.uniform(1.0, 40.0)),
         "hate": int(rng.random() < 0.05), "ecpm_proxy": float(rng.uniform(0.0, 3.0)), "propensity": 1.0 / n_i}
        for u in range(n_u) for k in range(15)
    ]
    df = pd.DataFrame(rows)
    dm = fit_histgbdt_crossfit_direct_model(df, u_feats, i_feats, is_ad, top_k=10, n_folds=3, max_iter=15, seed=42)
    recs = {u: [4, 5, 0, 6, 7, 8, 9, 1, 10, 11] for u in range(n_u)}
    ctx = prepare_ope_eval_context(df, list(range(n_u)), direct_model=dm, top_k=10)

    res_uncached = _eval_arm_split_causal(recs, recs, df, df, items_df, is_ad, dm, 10, None, 20, 1.0, 42, n_perms=3, ope_ctx=None)
    res_cached = _eval_arm_split_causal(recs, recs, df, df, items_df, is_ad, dm, 10, None, 20, 1.0, 42, n_perms=3, ope_ctx=ctx)
    assert res_cached["ope"]["item_dr"] == pytest.approx(res_uncached["ope"]["item_dr"], abs=1e-9)
    assert res_cached["ope"]["item_snips"] == pytest.approx(res_uncached["ope"]["item_snips"], abs=1e-9)
    assert res_cached["pos_ope"]["pos_dr"] == pytest.approx(res_uncached["pos_ope"]["pos_dr"], abs=1e-9)
    assert res_cached["emp_prop_ope"]["emp_prop_dr"] == pytest.approx(res_uncached["emp_prop_ope"]["emp_prop_dr"], abs=1e-9)
    assert res_cached["permgain"]["permgain_dr"] == pytest.approx(res_uncached["permgain"]["permgain_dr"], abs=1e-9)
    assert res_cached["watch_hate_guardrail"] == res_uncached["watch_hate_guardrail"]
