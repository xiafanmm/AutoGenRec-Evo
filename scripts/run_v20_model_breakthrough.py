"""AutoGenRec-Evo v2.0 Phase 1+2: Progressive First-Principles Model Breakthrough Suite.

Evaluates progressive zero-rerank end-to-end arms on identical eval_users & strict causal splits:
1. `sft_v15_baseline`: Frozen v1.5 4L RQ-VAE Trie SFT anchor (Day-8 train_df context).
2. `v20_p0_causal_debiased_sft`: P0 (strictly causal rolling `< target_ts` context + log2(dt)/recency
   + 4-state feedback + per-item D2Q weighting + Log-Q exposure debiasing + skip-negative contrast).
3. `v20_p0_p1_hybrid_head`: P0 + P1 (4L RQ-VAE codebook-initialized Hybrid Dense-SID Unified Head
   with single-forward full-catalog exact mix-ranking, AdRatio==0.200, 0 consecutive ads).
4. `v20_p0_p1_p2_e2e_soft_awr`: P0 + P1 + P2 (Backbone hidden-state orthogonal Neural Residual Critic
   strictly on post-train rand_cal + Full-Catalog Soft-AWR/DR E2E alignment, zero online reranking).
5. `global_top10_floor`: Non-personalized static EB utility floor.
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch

from data.preprocess import generate_synthetic_smoke
from eval_locked.train_simulator import train_and_freeze_simulator
from eval_ope.gate_audit import build_global_top10_floor_recommendations
from eval_ope.unbiased_ope import (
    OPEEvalContext,
    compute_paired_ope_comparison,
    compute_real_test_ranking_metrics,
    evaluate_policy_unbiased_ope,
    fit_histgbdt_crossfit_direct_model,
    load_rand_ope_readonly,
    prepare_ope_eval_context,
    select_eval_users,
)
from eval_ope.v14_guardrails import (
    compute_empirical_propensity_sensitivity,
    compute_permgain,
    compute_position_weighted_ope,
    compute_watch_ratio_and_hate_guardrail,
)
from models.genrec.train_sft import (
    FEEDBACK_NEUTRAL,
    build_user_feedback_histories,
    resolve_user_feat_dim,
    train_and_evaluate_sft,
)
from models.genrec.trie import SemanticIDTrie, analyze_ad_slot_distribution, trie_constrained_mix_decode_batch
from models.genrec.v20_unified import (
    BackboneNeuralResidualCritic,
    CausalRollingContextBuilder,
    FullCatalogSoftAWRAligner,
    V20UnifiedGenRec,
    build_causal_sft_examples,
    decode_hybrid_mix_slate_batch,
    extract_backbone_user_hidden,
    extract_rqvae_codebook_init,
    fit_train_d2q_and_logq_stats,
    resolve_v20_backbone_arch,
    select_soft_awr_hyperparams_on_cal_val,
    train_v20_causal_debiased_sft,
)
from models.rqvae.train_rqvae import BOS_TOKEN_ID, train_rqvae_pipeline
from models.utils import configure_cuda_perf, load_config, load_json, resolve_device, save_json, set_seed
from posttrain.unbiased_direct import check_temporal_causality
from posttrain.v14_personalized import TrainOnlyInteractionFeaturizer, filter_post_train_cal_df
from scripts.run_v14_personalized_kl_lcb import _load_decoder, _prepare_smoke_cfg


def _eval_arm_split_causal(
    recs_ope: Dict[int, List[int]],
    recs_test: Dict[int, List[int]],
    rand_ope_df: pd.DataFrame,
    test_df: pd.DataFrame,
    items_df: pd.DataFrame,
    item_is_ad: np.ndarray,
    dm: Any,
    top_k: int,
    uw: Optional[Dict[str, float]],
    n_bootstrap: int,
    min_ess: float,
    seed: int,
    n_perms: int = 5,
    ope_ctx: Optional[OPEEvalContext] = None,
) -> Dict[str, Any]:
    """Evaluate strictly causal split-matched slates (`recs_ope` on rand_ope, `recs_test` on test_df)."""
    ope = evaluate_policy_unbiased_ope(
        recs_ope, rand_ope_df, test_df=None, direct_model=dm, top_k=top_k,
        utility_weights=uw, n_bootstrap=n_bootstrap, seed=seed, min_ess=min_ess, ope_ctx=ope_ctx,
    )
    ope["real_test"] = compute_real_test_ranking_metrics(recs_test, test_df, k=top_k, n_bootstrap=n_bootstrap, seed=seed)
    slot_ope = analyze_ad_slot_distribution(recs_ope, item_is_ad)
    slot_test = analyze_ad_slot_distribution(recs_test, item_is_ad)
    pos = compute_position_weighted_ope(recs_ope, rand_ope_df, dm, top_k=top_k, utility_weights=uw, n_bootstrap=n_bootstrap, min_ess=min_ess, seed=seed, ope_ctx=ope_ctx)
    emp = compute_empirical_propensity_sensitivity(recs_ope, rand_ope_df, dm, top_k=top_k, utility_weights=uw, n_bootstrap=max(20, n_bootstrap // 2), min_ess=min_ess, seed=seed, ope_ctx=ope_ctx)
    pg = compute_permgain(recs_ope, rand_ope_df, dm, top_k=top_k, utility_weights=uw, n_perms=n_perms, n_bootstrap=n_bootstrap, seed=seed, ope_ctx=ope_ctx)
    wr = compute_watch_ratio_and_hate_guardrail(recs_ope, rand_ope_df, items_df, top_k=top_k, ope_ctx=ope_ctx)
    return {
        "ad_ratio": round(float(slot_ope["ad_ratio_mean"]), 4),
        "ad_ratio_test": round(float(slot_test["ad_ratio_mean"]), 4),
        "consecutive_ad_violations": int(slot_ope["consecutive_ad_violations"] + slot_test["consecutive_ad_violations"]),
        "ope": ope, "pos_ope": pos, "emp_prop_ope": emp, "permgain": pg, "watch_hate_guardrail": wr,
    }


def _write_v20_summary_and_report(summary: Dict[str, Any], out_dir: Path) -> None:
    save_json(summary, out_dir / "v20_breakthrough_summary.json")
    flags = summary["audit_flags"]
    p2_gate = summary["p2_critic_gate"]
    policies = summary["policies_rand_ope"]
    paired = summary["paired_vs_sft_v15"]
    lines = [
        "# AutoGenRec-Evo v2.0 Phase 1+2 (P0 + P1 + P2) Progressive Breakthrough Report",
        "",
        f"- Mode: `{summary['mode']}` | Eval Users: `{summary['num_eval_users']}` | Status: **`{summary['overall_signal']}`**",
        f"- Audit Flags: `train_strictly_before_eval={flags['train_strictly_before_eval']}`, "
        f"`post_train_filter_applied={flags['post_train_filter_applied']}`, "
        f"`causal_rolling_strict_lt_verified={flags['causal_rolling_strict_lt_verified']}`, "
        f"`rand_ope_touched={flags['rand_ope_touched']}`, `test_touched={flags['test_touched']}`",
        f"- P0/P1 Val Gate: `val_ndcg sft_v15={summary['val_ndcg_gate']['sft_v15_val_ndcg']:.4f}`, "
        f"`p0={summary['val_ndcg_gate']['v20_p0_val_ndcg']:.4f}`, `p0_p1={summary['val_ndcg_gate']['v20_p0_p1_val_ndcg']:.4f}`, "
        f"`p0_p1_val_warning={summary['val_ndcg_gate']['p0_p1_val_warning']}`",
        f"- P2 Neural Residual Critic (rand_cal OOF): `R2_s1={p2_gate['oof_r2_stage1_item_only']:.4f}` -> "
        f"`R2_s1+res={p2_gate['oof_r2_stage1_plus_neural_res']:.4f}` (`delta_R2={p2_gate['delta_r2']:+.4f}`, "
        f"`between_item_var_share={p2_gate['s2_between_item_var_share']:.4f}`)",
        "",
        "| Policy | ESS | item_dr | item_snips | pos_dr | PermGain | Real NDCG@10 | HR@10 | AdRatio | DM-Free Gain? |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for arm, res in policies.items():
        p = paired.get(arm)
        dm_s = ("Y" if p["strict_dm_free_gain_passed"] else "N") if p else "anchor"
        rt = res["ope"]["real_test"]
        lines.append(
            f"| {arm} | {res['ope']['ess']:.1f} | {res['ope']['item_dr']:.4f} | {res['ope']['item_snips']:.4f} | "
            f"{res['pos_ope']['pos_dr']:.4f} | {res['permgain']['permgain_dr']:+.4f} | "
            f"{rt['ndcg_at_10']:.4f} | {rt['hr_at_10']:.4f} | {res['ad_ratio']:.3f} | {dm_s} |"
        )
    (out_dir / "v20_breakthrough_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _offload_model_to_cpu(model: torch.nn.Module, device: torch.device) -> None:
    model.to("cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()


def run_v20_model_breakthrough_suite(
    cfg: Dict[str, Any],
    out_dir: Path,
    smoke: bool = False,
    val_ndcg_floor: float = 0.0315,
    n_bootstrap: int = 200,
    min_ess: float = 20.0,
    max_eval_users: Optional[int] = None,
    d_model: Optional[int] = None,
    n_heads: Optional[int] = None,
    n_layers: Optional[int] = None,
    d_ff: Optional[int] = None,
    sft_epochs: Optional[int] = None,
    sft_lr: Optional[float] = None,
) -> Dict[str, Any]:
    """Run v2.0 Phase 1+2 progressive ablation: sft_v15 -> P0 -> P0+P1 -> P0+P1+P2 vs global floor."""
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    device = resolve_device(cfg.get("device", "auto"))
    configure_cuda_perf(device)

    data_dir, rq_dir = Path(cfg["paths"]["data_dir"]), Path(cfg["paths"]["rqvae_dir"])
    sim_dir, gen_dir = Path(cfg["paths"]["simulator_dir"]), Path(cfg["paths"]["genrec_dir"])
    if smoke and not (data_dir / "train_interactions.csv").exists():
        generate_synthetic_smoke(cfg, data_dir)
    if not (rq_dir / "semantic_ids.json").exists():
        train_rqvae_pipeline(cfg)
    if not (sim_dir / "user_simulator.pt").exists():
        train_and_freeze_simulator(cfg)
    if not (gen_dir / "genrec_sft.pt").exists():
        train_and_evaluate_sft(cfg)

    train_df = pd.read_csv(data_dir / "train_interactions.csv")
    val_df = pd.read_csv(data_dir / "val_interactions.csv")
    test_df = pd.read_csv(data_dir / "test_interactions.csv")
    rand_cal_df = pd.read_csv(data_dir / "rand_cal_interactions.csv")
    rand_ope_df = load_rand_ope_readonly(data_dir)
    items_df = pd.read_csv(data_dir / "items.csv")
    user_features = np.load(data_dir / "user_features.npy").astype(np.float32)
    item_features = np.load(data_dir / "item_features.npy").astype(np.float32)
    item_is_ad = items_df["is_ad"].to_numpy(dtype=np.int64)
    num_items = len(items_df)

    gcfg = cfg["genrec"]
    top_k = int(gcfg.get("top_k", 10))
    target_ads = int(gcfg.get("target_ad_slots", 2))
    ad_strat = str(gcfg.get("ad_slot_strategy", "fixed_interleave"))
    uw = cfg.get("simulator", {}).get("utility_weights")
    max_hist = int(cfg["data"].get("max_history_len", 16))
    uf_dim = resolve_user_feat_dim(gcfg, user_features)
    uf_slice = user_features[:, :uf_dim] if uf_dim > 0 else None

    # 1. Causality verification & post-train filter on rand_cal
    temporal = check_temporal_causality(train_df, rand_cal_df, rand_ope_df)
    assert temporal["train_strictly_before_eval"] or not temporal["has_timestamps"], f"Causality violated: {temporal}"
    train_max_ts = temporal.get("train_max_ts")
    cal_df_post, post_filter_applied = filter_post_train_cal_df(rand_cal_df, train_max_ts)

    user_pool = sorted(set(test_df["user_id"].unique().tolist()).union(set(rand_ope_df["user_id"].unique().tolist())))
    eff_max_eval = int(max_eval_users) if max_eval_users is not None else int(gcfg.get("max_eval_users", 64))
    eval_users = select_eval_users(user_pool, max_users=eff_max_eval, seed=seed)
    val_users = sorted(val_df["user_id"].unique().astype(int).tolist())
    cal_users = sorted(cal_df_post["user_id"].unique().astype(int).tolist())

    # 2. Baseline Anchor: v1.5 frozen 4L RQ-VAE Trie SFT (Day-8 train_df context)
    sid_payload = load_json(rq_dir / "semantic_ids.json")
    sft_trie = SemanticIDTrie.from_sid_payload(sid_payload)
    tpi = int(sid_payload["tokens_per_item"])
    histories, fb_histories, _, _ = build_user_feedback_histories(
        train_df, sid_payload["items"], max_history_items=max_hist,
        sampling_mode=str(gcfg.get("sft_sampling_mode", "click_only")),
        use_dual_feedback_tokens=bool(gcfg.get("use_dual_feedback_tokens", False)),
    )
    sft_ckpt = Path(cfg["posttrain"].get("sft_ckpt", gen_dir / "genrec_sft.pt"))
    sft_model = _load_decoder(cfg, int(sid_payload["vocab_size"]), user_features, sft_ckpt, device)
    sft_v15_num_params = int(sum(p.numel() for p in sft_model.parameters()))
    u_ctx_v15 = {u: histories.get(u, [BOS_TOKEN_ID]) for u in eval_users}
    fb_ctx_v15 = {u: fb_histories.get(u, [FEEDBACK_NEUTRAL]) for u in eval_users} if fb_histories is not None else None
    sft_v15_recs = trie_constrained_mix_decode_batch(
        sft_model, u_ctx_v15, sft_trie, top_k=top_k, beam_size=int(gcfg.get("beam_size", 16)),
        tokens_per_item=tpi, temperature=float(gcfg.get("temperature", 1.0)), target_ad_slots=target_ads,
        ad_slot_min=int(gcfg.get("ad_slot_min", 1)), ad_slot_max=int(gcfg.get("ad_slot_max", 2)),
        device=device, prefill_batch_size=int(gcfg.get("eval_batch_size", 64)),
        ad_slot_strategy=ad_strat, user_features=uf_slice, user_feedback_contexts=fb_ctx_v15,
    )
    sft_v15_val_ndcg = float(compute_real_test_ranking_metrics(sft_v15_recs, val_df, k=top_k, n_bootstrap=20, seed=seed)["ndcg_at_10"])
    _offload_model_to_cpu(sft_model, device)

    # 3. Strictly causal rolling contexts per split (NEVER touch test_df or rand_ope_df!)
    d2q_stats = fit_train_d2q_and_logq_stats(train_df, num_items=num_items, item_features=item_features)
    roll_len = 16 if smoke else 32
    val_min_ts = int(val_df["timestamp"].min()) if ("timestamp" in val_df.columns and len(val_df) > 0) else None
    test_min_ts = int(test_df["timestamp"].min()) if ("timestamp" in test_df.columns and len(test_df) > 0) else None
    cal_min_ts = int(cal_df_post["timestamp"].min()) if ("timestamp" in cal_df_post.columns and len(cal_df_post) > 0) else None
    ope_min_ts = int(rand_ope_df["timestamp"].min()) if ("timestamp" in rand_ope_df.columns and len(rand_ope_df) > 0) else None

    b_train = CausalRollingContextBuilder(d2q_stats, max_history_len=roll_len).ingest_dataframes([train_df])
    b_train_val = CausalRollingContextBuilder(d2q_stats, max_history_len=roll_len).ingest_dataframes([train_df, val_df])
    b_train_val_cal = CausalRollingContextBuilder(d2q_stats, max_history_len=roll_len).ingest_dataframes([train_df, val_df, cal_df_post])

    val_ctxs, val_ctx_diag = b_train.build_eval_contexts(val_users, global_cutoff_ts=val_min_ts)
    test_ctxs, test_ctx_diag = b_train_val.build_eval_contexts(eval_users, global_cutoff_ts=test_min_ts)
    cal_ctxs, cal_ctx_diag = b_train_val.build_eval_contexts(cal_users, global_cutoff_ts=cal_min_ts)
    ope_ctxs, ope_ctx_diag = b_train_val_cal.build_eval_contexts(eval_users, global_cutoff_ts=ope_min_ts)
    strict_lt_ok = (
        val_ctx_diag["strict_lt_violations"] == 0 and test_ctx_diag["strict_lt_violations"] == 0
        and cal_ctx_diag["strict_lt_violations"] == 0 and ope_ctx_diag["strict_lt_violations"] == 0
    )

    sft_examples = build_causal_sft_examples(b_train, max_examples_per_user=12 if smoke else 24, seed=seed)
    arch = resolve_v20_backbone_arch(
        cfg, smoke=smoke, d_model=d_model, n_heads=n_heads, n_layers=n_layers,
        d_ff=d_ff, epochs=sft_epochs, lr=sft_lr,
    )
    dm_v20, nh_v20, nl_v20, ff_v20 = arch["d_model"], arch["n_heads"], arch["n_layers"], arch["d_ff"]
    sft_ep, sft_bs, eff_lr = arch["epochs"], arch["batch_size"], arch["lr"]

    # 4. Arm P0: Causal Rolling Context + dt/4-state Feedback + D2Q/Log-Q Debiased SFT (plain item emb)
    set_seed(seed)
    p0_model = V20UnifiedGenRec(
        num_items=num_items, d_model=dm_v20, n_heads=nh_v20, n_layers=nl_v20, d_ff=ff_v20,
        max_seq_len=roll_len, dropout=0.1, user_feat_dim=uf_dim, use_hybrid_sid_head=False,
    )
    p0_num_params = int(sum(p.numel() for p in p0_model.parameters()))
    p0_train_stats = train_v20_causal_debiased_sft(
        p0_model, sft_examples, d2q_stats["log_q"], device=device, user_features=uf_slice,
        epochs=sft_ep, batch_size=sft_bs, lr=eff_lr, allow_fp16=True, seed=seed,
    )
    p0_val_recs = decode_hybrid_mix_slate_batch(p0_model, val_ctxs, item_is_ad, device, uf_slice, top_k=top_k, target_ad_slots=target_ads, ad_slot_strategy=ad_strat)
    p0_val_ndcg = float(compute_real_test_ranking_metrics(p0_val_recs, val_df, k=top_k, n_bootstrap=20, seed=seed)["ndcg_at_10"])
    p0_recs_test = decode_hybrid_mix_slate_batch(p0_model, test_ctxs, item_is_ad, device, uf_slice, top_k=top_k, target_ad_slots=target_ads, ad_slot_strategy=ad_strat)
    p0_recs_ope = decode_hybrid_mix_slate_batch(p0_model, ope_ctxs, item_is_ad, device, uf_slice, top_k=top_k, target_ad_slots=target_ads, ad_slot_strategy=ad_strat)
    _offload_model_to_cpu(p0_model, device)

    # 5. Arm P0+P1: RQ-VAE 4L Sinkhorn Codebook-Initialized Hybrid Dense-SID Unified Head
    rqvae_ckpt = rq_dir / "rqvae.pt"
    item_codes, cb_weights = extract_rqvae_codebook_init(
        sid_payload, num_items=num_items, rqvae_ckpt_path=rqvae_ckpt, strict=rqvae_ckpt.exists(),
    )
    rqvae_cb_loaded = bool(cb_weights is not None)
    inter = TrainOnlyInteractionFeaturizer(len(user_features), num_items, item_features, svd_dim=16 if smoke else 48, seed=seed)
    inter.fit(train_df, items_df=items_df)
    sem_item_feats = np.concatenate([inter.item_norm, inter.item_svd], axis=1).astype(np.float32)

    set_seed(seed)
    p1_model = V20UnifiedGenRec(
        num_items=num_items, d_model=dm_v20, n_heads=nh_v20, n_layers=nl_v20, d_ff=ff_v20,
        max_seq_len=roll_len, dropout=0.1, user_feat_dim=uf_dim, use_hybrid_sid_head=True,
        item_codes=item_codes, codebook_size=int(sid_payload["codebook_size"]),
        rqvae_codebook_weights=cb_weights, item_semantic_features=sem_item_feats, item_is_ad=item_is_ad,
    )
    p1_num_params = int(sum(p.numel() for p in p1_model.parameters()))
    p1_train_stats = train_v20_causal_debiased_sft(
        p1_model, sft_examples, d2q_stats["log_q"], device=device, user_features=uf_slice,
        epochs=sft_ep, batch_size=sft_bs, lr=eff_lr, allow_fp16=True, seed=seed,
    )
    p1_val_recs = decode_hybrid_mix_slate_batch(p1_model, val_ctxs, item_is_ad, device, uf_slice, top_k=top_k, target_ad_slots=target_ads, ad_slot_strategy=ad_strat)
    p1_val_ndcg = float(compute_real_test_ranking_metrics(p1_val_recs, val_df, k=top_k, n_bootstrap=20, seed=seed)["ndcg_at_10"])
    p1_recs_test = decode_hybrid_mix_slate_batch(p1_model, test_ctxs, item_is_ad, device, uf_slice, top_k=top_k, target_ad_slots=target_ads, ad_slot_strategy=ad_strat)
    p1_recs_ope = decode_hybrid_mix_slate_batch(p1_model, ope_ctxs, item_is_ad, device, uf_slice, top_k=top_k, target_ad_slots=target_ads, ad_slot_strategy=ad_strat)
    p0_p1_val_warning = bool(max(p0_val_ndcg, p1_val_ndcg) <= sft_v15_val_ndcg)

    # 6. Arm P0+P1+P2: Backbone Hidden-State Neural Residual Critic + Hate-Guardrail Full-Catalog Soft-AWR/DR E2E
    cal_h_map, p1_item_embs = extract_backbone_user_hidden(p1_model, cal_ctxs, device, user_features=uf_slice)
    critic = BackboneNeuralResidualCritic(
        num_items=num_items, d_model=dm_v20, top_k=top_k, utility_weights=uw,
        n_folds=3 if smoke else 5, n_boot_per_fold=3, rank=16 if smoke else 32,
        epochs=6 if smoke else 12, batch_size=128 if smoke else 512, lr=2e-3, seed=seed,
    )
    critic_prov = critic.fit(
        cal_df_post, cal_h_map, p1_item_embs, device=device, train_max_ts=train_max_ts,
        source_split="rand_cal", n_bootstrap=30 if smoke else 100,
    )
    p1_cal_recs = decode_hybrid_mix_slate_batch(p1_model, cal_ctxs, item_is_ad, device, uf_slice, top_k=top_k, target_ad_slots=target_ads, ad_slot_strategy=ad_strat)
    ref_cal_hate_snips = float(compute_watch_ratio_and_hate_guardrail(p1_cal_recs, cal_df_post, items_df, top_k=top_k)["hate_snips"])
    hate_snips_cap = float(1.25 * ref_cal_hate_snips) if ref_cal_hate_snips > 0.0 else 0.0022
    pareto_p2 = select_soft_awr_hyperparams_on_cal_val(
        p1_model, critic, cal_ctxs, val_ctxs, cal_df_post, val_df, item_is_ad, device,
        user_features=uf_slice,
        gamma_grid=(0.0, 0.5, 1.0) if smoke else (0.0, 0.25, 0.5, 0.75, 1.0),
        beta_org_grid=(0.45, 0.80) if smoke else (0.35, 0.55, 0.80, 1.20),
        beta_ad_grid=(0.20, 0.35),
        lambda_hate_grid=(0.0, 20.0, 60.0) if smoke else (0.0, 20.0, 50.0, 100.0),
        hate_snips_cap=hate_snips_cap,
        val_ndcg_floor=float(val_ndcg_floor),
        top_k=top_k, target_ad_slots=target_ads, ad_slot_strategy=ad_strat,
        utility_weights=uw, train_max_ts=train_max_ts, seed=seed,
    )
    sel_p2 = pareto_p2["selected"]
    p2_model = copy.deepcopy(p1_model).to(device)
    aligner = FullCatalogSoftAWRAligner(p2_model, p1_model, item_is_ad, device=device, user_features=uf_slice)
    p2_align_stats = aligner.align(
        critic, cal_ctxs, cal_df_post, sft_examples,
        gamma=sel_p2["gamma"], beta_org=sel_p2["beta_org"], beta_ad=sel_p2["beta_ad"],
        lambda_hate=sel_p2.get("lambda_hate", 0.0),
        w_org=0.80, w_ad=0.20, epochs=2 if smoke else 4,
        batch_size=32 if smoke else 128, lr=5e-4, train_max_ts=train_max_ts,
        utility_weights=uw, top_k=top_k, allow_fp16=True, seed=seed,
    )
    p2_recs_test = decode_hybrid_mix_slate_batch(p2_model, test_ctxs, item_is_ad, device, uf_slice, top_k=top_k, target_ad_slots=target_ads, ad_slot_strategy=ad_strat)
    p2_recs_ope = decode_hybrid_mix_slate_batch(p2_model, ope_ctxs, item_is_ad, device, uf_slice, top_k=top_k, target_ad_slots=target_ads, ad_slot_strategy=ad_strat)
    _offload_model_to_cpu(p1_model, device)
    _offload_model_to_cpu(p2_model, device)

    # 7. Final single-pass readonly evaluation on rand_ope & test_df across all 5 progressive arms
    floor_recs, _ = build_global_top10_floor_recommendations(
        eval_users, items_df, rand_cal_df=cal_df_post, mode="rand_cal_eb_utility",
        top_k=top_k, target_ad_slots=target_ads, utility_weights=uw,
    )
    dm_cal = fit_histgbdt_crossfit_direct_model(
        cal_df_post, user_features, item_features, item_is_ad, top_k=top_k, utility_weights=uw,
        n_folds=3 if smoke else 5, max_iter=25 if smoke else 80, seed=seed, source_split="rand_cal",
    )
    ope_ctx = prepare_ope_eval_context(
        rand_ope_df, eval_users, direct_model=dm_cal, top_k=top_k, utility_weights=uw
    )
    arm_pairs = {
        "sft_v15_baseline": (sft_v15_recs, sft_v15_recs),
        "v20_p0_causal_debiased_sft": (p0_recs_ope, p0_recs_test),
        "v20_p0_p1_hybrid_head": (p1_recs_ope, p1_recs_test),
        "v20_p0_p1_p2_e2e_soft_awr": (p2_recs_ope, p2_recs_test),
        "global_top10_floor": (floor_recs, floor_recs),
    }
    n_perms = 4 if smoke else 10
    policies = {
        name: _eval_arm_split_causal(
            r_ope, r_test, rand_ope_df, test_df, items_df, item_is_ad, dm_cal,
            top_k, uw, n_bootstrap, min_ess, seed, n_perms, ope_ctx=ope_ctx,
        )
        for name, (r_ope, r_test) in arm_pairs.items()
    }
    paired = {
        name: compute_paired_ope_comparison(
            r_ope, sft_v15_recs, rand_ope_df, test_df=None, direct_model=dm_cal,
            top_k=top_k, utility_weights=uw, n_bootstrap=n_bootstrap, min_ess=min_ess, seed=seed, ope_ctx=ope_ctx,
        )
        for name, (r_ope, _) in arm_pairs.items() if name != "sft_v15_baseline"
    }

    p2_dm_ok = bool(paired["v20_p0_p1_p2_e2e_soft_awr"]["strict_dm_free_gain_passed"])
    if p0_p1_val_warning:
        overall_sig = "WARNING_P0_P1_VAL_BELOW_BASELINE"
    elif p2_dm_ok:
        overall_sig = "PASSED_V20_E2E_BREAKTHROUGH"
    else:
        overall_sig = "COMPLETED_NEEDS_FULL_SCALE"

    summary: Dict[str, Any] = {
        "version": "v2.1-equal-capacity-hate-guardrail-fast-ope",
        "mode": "smoke" if smoke else "kuairand",
        "seed": seed, "device": str(device), "num_eval_users": int(len(eval_users)),
        "overall_signal": overall_sig,
        "v20_arch": arch,
        "model_param_counts": {
            "sft_v15_baseline": sft_v15_num_params,
            "v20_p0": p0_num_params,
            "v20_p0_p1": p1_num_params,
        },
        "rqvae_codebook_init_loaded": rqvae_cb_loaded,
        "hate_guardrail_cal_ref": {"ref_cal_hate_snips": round(ref_cal_hate_snips, 6), "hate_snips_cap": round(hate_snips_cap, 6)},
        "audit_flags": {
            "train_strictly_before_eval": bool(temporal["train_strictly_before_eval"]),
            "post_train_filter_applied": bool(post_filter_applied),
            "causal_rolling_strict_lt_verified": bool(strict_lt_ok),
            "rqvae_codebook_init_loaded": rqvae_cb_loaded,
            "rand_ope_touched": bool(critic_prov["rand_ope_touched"] or pareto_p2["rand_ope_touched"] or p2_align_stats["rand_ope_touched"]),
            "test_touched": bool(critic_prov["test_touched"] or pareto_p2["test_touched"]),
            "proxy_simulator_used": False,
        },
        "temporal_causality": temporal,
        "rolling_context_diag": {"val": val_ctx_diag, "test": test_ctx_diag, "cal": cal_ctx_diag, "ope": ope_ctx_diag},
        "val_ndcg_gate": {
            "sft_v15_val_ndcg": round(sft_v15_val_ndcg, 6),
            "v20_p0_val_ndcg": round(p0_val_ndcg, 6),
            "v20_p0_p1_val_ndcg": round(p1_val_ndcg, 6),
            "p0_p1_val_warning": p0_p1_val_warning,
        },
        "p0_train_stats": p0_train_stats, "p1_train_stats": p1_train_stats,
        "p2_critic_provenance": critic_prov, "p2_critic_gate": critic_prov["p0_critic_gate"],
        "p2_pareto_selection": pareto_p2, "p2_align_stats": p2_align_stats,
        "policies_rand_ope": policies, "paired_vs_sft_v15": paired,
    }
    _write_v20_summary_and_report(summary, out_dir)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AutoGenRec-Evo v2.0 Phase 1+2 (P0+P1+P2) breakthrough suite.")
    parser.add_argument("--config", type=str, default="configs/p1_smoke.yaml")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--val-ndcg-floor", type=float, default=0.0315)
    parser.add_argument("--n-bootstrap", type=int, default=200)
    parser.add_argument("--min-ess", type=float, default=20.0)
    parser.add_argument("--max-eval-users", type=int, default=None, help="Override genrec.max_eval_users (<=0 uses all users)")
    parser.add_argument("--d-model", type=int, default=None, help="Override V20UnifiedGenRec d_model")
    parser.add_argument("--n-heads", type=int, default=None, help="Override V20UnifiedGenRec n_heads")
    parser.add_argument("--n-layers", type=int, default=None, help="Override V20UnifiedGenRec n_layers")
    parser.add_argument("--d-ff", type=int, default=None, help="Override V20UnifiedGenRec d_ff")
    parser.add_argument("--sft-epochs", type=int, default=None, help="Override V20 SFT epochs")
    parser.add_argument("--sft-lr", type=float, default=None, help="Override V20 SFT learning rate")
    args = parser.parse_args()

    out_dir = Path(args.output_dir or ("artifacts/v20_breakthrough_smoke" if args.smoke else "artifacts/v20_breakthrough"))
    base_cfg = load_config(args.config)
    cfg = _prepare_smoke_cfg(base_cfg, out_dir) if args.smoke else base_cfg
    run_v20_model_breakthrough_suite(
        cfg=cfg, out_dir=out_dir, smoke=bool(args.smoke),
        val_ndcg_floor=float(args.val_ndcg_floor), n_bootstrap=int(args.n_bootstrap), min_ess=float(args.min_ess),
        max_eval_users=args.max_eval_users,
        d_model=args.d_model, n_heads=args.n_heads, n_layers=args.n_layers,
        d_ff=args.d_ff, sft_epochs=args.sft_epochs, sft_lr=args.sft_lr,
    )
    print((out_dir / "v20_breakthrough_report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
