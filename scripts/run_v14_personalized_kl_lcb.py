"""v1.4 Track A+: Full-Support Personalized Contextual KL-LCB, Constrained Pareto & A-GEN Distillation.

Enforces dual-council guardrails (Opus 5.5 + Gemini Carbon):
- Strict temporal causality (`train_strictly_before_eval=True`, `post_train_filter_applied=True`,
  `rand_ope_touched=False`, `test_touched=False`, `proxy_simulator_used=False`).
- Built-in P0/P1 user-disjoint OOF signal gate (`EARLY_STOPPED_P1` skips distillation).
- Constrained Pareto sweep strictly on `(rand_cal OOF, val_df)` with `AdRatio==0.200` & `0` consec ads.
- Kill-rule gate (`NDCG@10 >= 0.033` & `item_dr > 2.30` & `strict_dm_free_gain_passed=True`); triggers
  `EARLY_STOP_KILL_RULE_TRIGGERED` and skips A-GEN distillation when unmet.
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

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
    compute_paired_ope_comparison,
    evaluate_policy_unbiased_ope,
    fit_histgbdt_crossfit_direct_model,
    load_rand_ope_readonly,
    select_eval_users,
)
from eval_ope.v14_guardrails import (
    compute_empirical_propensity_sensitivity,
    compute_permgain,
    compute_position_weighted_ope,
    compute_watch_ratio_and_hate_guardrail,
)
from models.genrec.model import GenRecDecoder
from models.genrec.train_sft import (
    FEEDBACK_NEUTRAL,
    build_user_feedback_histories,
    resolve_user_feat_dim,
    train_and_evaluate_sft,
)
from models.genrec.trie import SemanticIDTrie, analyze_ad_slot_distribution, trie_constrained_mix_decode_batch
from models.rqvae.train_rqvae import BOS_TOKEN_ID, PAD_TOKEN_ID, train_rqvae_pipeline
from models.utils import configure_cuda_perf, load_config, load_json, resolve_device, save_json, set_seed
from posttrain.unbiased_direct import (
    UnbiasedKLLCBReranker,
    check_temporal_causality,
    extract_policy_candidate_beams,
)
from posttrain.v14_personalized import (
    OnSupportListwiseDistiller,
    PersonalizedKLLCBReranker,
    TrainOnlyInteractionFeaturizer,
    expand_candidate_pool_with_logprobs,
    filter_post_train_cal_df,
    run_constrained_pareto_sweep,
)


def _load_decoder(
    cfg: Dict[str, Any], vocab_size: int, user_features: np.ndarray, ckpt: Path, device: torch.device
) -> GenRecDecoder:
    gcfg = cfg["genrec"]
    uf_dim = resolve_user_feat_dim(gcfg, user_features)
    model = GenRecDecoder(
        vocab_size=vocab_size, d_model=int(gcfg.get("d_model", 64)),
        n_heads=int(gcfg.get("n_heads", 4)), n_layers=int(gcfg.get("n_layers", 2)),
        d_ff=int(gcfg.get("d_ff", 128)), max_seq_len=int(gcfg.get("max_seq_len", 128)),
        dropout=float(gcfg.get("dropout", 0.1)), pad_token_id=PAD_TOKEN_ID,
        user_feat_dim=uf_dim, use_pepnet_gate=bool(gcfg.get("use_pepnet_gate", False)),
        use_dual_feedback_tokens=bool(gcfg.get("use_dual_feedback_tokens", False)),
    ).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    return model


def _prepare_smoke_cfg(base_cfg: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    cfg = copy.deepcopy(base_cfg)
    for k, sub in (("data_dir", "data"), ("rqvae_dir", "rqvae"), ("simulator_dir", "simulator"), ("genrec_dir", "genrec")):
        cfg["paths"][k] = str(out_dir / sub)
    cfg["posttrain"]["sft_ckpt"] = str(out_dir / "genrec" / "genrec_sft.pt")
    cfg["rqvae"]["epochs"] = min(int(cfg["rqvae"].get("epochs", 25)), 6)
    cfg["simulator"]["epochs"] = min(int(cfg["simulator"].get("epochs", 8)), 3)
    cfg["genrec"]["epochs"] = min(int(cfg["genrec"].get("epochs", 5)), 2)
    cfg["genrec"]["max_eval_users"] = min(int(cfg["genrec"].get("max_eval_users", 64)), 48)
    return cfg


def _eval_arm_full(
    recs: Dict[int, List[int]],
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
    ope_ctx: Optional[Any] = None,
) -> Dict[str, Any]:
    ope = evaluate_policy_unbiased_ope(
        recs, rand_ope_df, test_df=test_df, direct_model=dm, top_k=top_k,
        utility_weights=uw, n_bootstrap=n_bootstrap, seed=seed, min_ess=min_ess, ope_ctx=ope_ctx,
    )
    slot = analyze_ad_slot_distribution(recs, item_is_ad)
    pos = compute_position_weighted_ope(recs, rand_ope_df, dm, top_k=top_k, utility_weights=uw, n_bootstrap=n_bootstrap, min_ess=min_ess, seed=seed, ope_ctx=ope_ctx)
    emp = compute_empirical_propensity_sensitivity(recs, rand_ope_df, dm, top_k=top_k, utility_weights=uw, n_bootstrap=max(20, n_bootstrap // 2), min_ess=min_ess, seed=seed, ope_ctx=ope_ctx)
    pg = compute_permgain(recs, rand_ope_df, dm, top_k=top_k, utility_weights=uw, n_perms=n_perms, n_bootstrap=n_bootstrap, seed=seed, ope_ctx=ope_ctx)
    wr = compute_watch_ratio_and_hate_guardrail(recs, rand_ope_df, items_df, top_k=top_k, ope_ctx=ope_ctx)
    return {
        "ad_ratio": round(float(slot["ad_ratio_mean"]), 4),
        "consecutive_ad_violations": int(slot["consecutive_ad_violations"]),
        "ope": ope, "pos_ope": pos, "emp_prop_ope": emp, "permgain": pg, "watch_hate_guardrail": wr,
    }


def _write_v14_summary_and_report(summary: Dict[str, Any], out_dir: Path) -> None:
    """Persist v1.4 Track A+ summary JSON and markdown report atomically."""
    save_json(summary, out_dir / "v14_personalized_kl_lcb_summary.json")
    p1_gate = summary["p0_p1_gate"]
    pool_diag = summary["candidate_pool_diag"]
    sel = summary["pareto_sweep"]["selected"]
    policies = summary["policies_rand_ope"]
    paired_vs_sft = summary["paired_vs_sft"]
    lines = [
        "# v1.4 Track A+: Full-Support Personalized Contextual KL-LCB Report",
        "",
        f"- Mode: `{summary['mode']}` | Eval Users: `{summary['num_eval_users']}` | Signal: **`{summary['early_stop_signal']}`**",
        f"- Causality & Leakage: `train_strictly_before_eval={summary['audit_flags']['train_strictly_before_eval']}`, "
        f"`post_train_filter_applied={summary['audit_flags']['post_train_filter_applied']}`, "
        f"`rand_ope_touched={summary['audit_flags']['rand_ope_touched']}`, `test_touched={summary['audit_flags']['test_touched']}`",
        f"- P0/P1 OOF Gate: `R2_pers={p1_gate['oof_r2_personalized']:.4f}` vs `R2_v13={p1_gate['oof_r2_item_only_v13']:.4f}` "
        f"(`delta_R2={p1_gate['delta_r2']:+.4f}`, `AUC={p1_gate['oof_click_auc']:.4f}`, `passed={p1_gate['p1_gate_passed']}`)",
        f"- Candidate Pool: `base={pool_diag['mean_base_pool_size']}` -> `expanded={pool_diag['mean_expanded_pool_size']}` | "
        f"Selected: `beta_org={sel['beta_org']}, beta_ad={sel['beta_ad']}, lam_rel={sel['lambda_rel']}, alpha={sel['alpha']}`",
        "",
        "| Policy | ESS | item_dr | item_snips | pos_dr | PermGain | Real NDCG@10 | AdRatio | DM-Free Gain? |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for arm, res in policies.items():
        p = paired_vs_sft.get(arm)
        dm_ok_s = ("Y" if p["strict_dm_free_gain_passed"] else "N") if p else "anchor"
        lines.append(
            f"| {arm} | {res['ope']['ess']:.1f} | {res['ope']['item_dr']:.4f} | {res['ope']['item_snips']:.4f} | "
            f"{res['pos_ope']['pos_dr']:.4f} | {res['permgain']['permgain_dr']:+.4f} | "
            f"{res['ope']['real_test']['ndcg_at_10']:.4f} | {res['ad_ratio']:.3f} | {dm_ok_s} |"
        )
    (out_dir / "v14_personalized_kl_lcb_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_v14_personalized_suite(
    cfg: Dict[str, Any],
    out_dir: Path,
    smoke: bool = False,
    beam_candidates: int = 128,
    min_delta_r2: float = 0.002,
    min_oof_r2: float = -1.0,
    target_ndcg: float = 0.033,
    kill_dr_threshold: float = 2.30,
    enable_distill: bool = False,
    distill_batch_size: int = 32,
    n_bootstrap: int = 200,
    min_ess: float = 20.0,
) -> Dict[str, Any]:
    """Run v1.4 Track A+ end-to-end with P0/P1 gate, Constrained Pareto, Kill-Rule & A-GEN."""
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
    user_features = np.load(data_dir / "user_features.npy")
    item_features = np.load(data_dir / "item_features.npy")
    item_is_ad = items_df["is_ad"].to_numpy(dtype=np.int64)

    gcfg = cfg["genrec"]
    top_k = int(gcfg.get("top_k", 10))
    target_ads = int(gcfg.get("target_ad_slots", 2))
    ad_strat = str(gcfg.get("ad_slot_strategy", "fixed_interleave"))
    uw = cfg.get("simulator", {}).get("utility_weights")
    max_hist = int(cfg["data"].get("max_history_len", 16))
    uf_dim = resolve_user_feat_dim(gcfg, user_features)

    # 1. Explicit causality & zero-leakage check + consistent post-train filter (W3)
    temporal = check_temporal_causality(train_df, rand_cal_df, rand_ope_df)
    assert temporal["train_strictly_before_eval"] or not temporal["has_timestamps"], (
        f"Temporal causality violation: {temporal}"
    )
    train_max_ts = temporal.get("train_max_ts")
    cal_df_post, post_filter_applied = filter_post_train_cal_df(rand_cal_df, train_max_ts)

    video_basic_df: Optional[pd.DataFrame] = None
    raw_dir_str = cfg.get("paths", {}).get("raw_data_dir")
    if raw_dir_str and Path(raw_dir_str).exists():
        vfiles = sorted(Path(raw_dir_str).glob("video_features_basic*.csv"))
        if vfiles:
            video_basic_df = pd.read_csv(vfiles[0])

    # 2. Strictly train-only u x i interaction features (zero rand_ope/test/val touch)
    inter = TrainOnlyInteractionFeaturizer(
        num_users=len(user_features), num_items=len(items_df),
        item_features=item_features, svd_dim=16 if smoke else 48, seed=seed,
    )
    inter_prov = inter.fit(train_df, items_df=items_df, video_basic_df=video_basic_df)

    # 3. Fit Personalized Contextual A_LCB(u,i) strictly on post-train rand_cal + P0/P1 OOF gate
    reranker = PersonalizedKLLCBReranker(
        user_features=user_features, item_features=item_features, item_is_ad=item_is_ad,
        interaction_featurizer=inter, top_k=top_k, utility_weights=uw,
        n_folds=3 if smoke else 5, n_boot_per_fold=3, max_iter=25 if smoke else 60, seed=seed,
    )
    rr_prov = reranker.fit(
        cal_df_post, train_max_ts=train_max_ts, source_split="rand_cal",
        min_delta_r2=float(min_delta_r2), min_oof_r2=float(min_oof_r2), n_bootstrap=30 if smoke else 100,
    )
    p1_gate = rr_prov["p0_p1_gate"]

    # B3 fix: if P0/P1 fails, STOP IMMEDIATELY without touching rand_ope or test_df!
    if not p1_gate["p1_gate_passed"]:
        summary = {
            "version": "v1.4-track-a-plus", "mode": "smoke" if smoke else "kuairand",
            "seed": seed, "device": str(device), "num_eval_users": 0,
            "audit_flags": {
                "train_strictly_before_eval": bool(temporal["train_strictly_before_eval"]),
                "post_train_filter_applied": bool(post_filter_applied),
                "rand_ope_touched": False, "test_touched": False,
                "proxy_simulator_used": False, "rand_ope_touch_count": 0,
            },
            "temporal_causality": temporal, "interaction_provenance": inter_prov,
            "reranker_provenance": rr_prov, "p0_p1_gate": p1_gate,
            "pre_distill_gate": {"passed": False, "reason": "EARLY_STOPPED_P1", "rand_ope_touched": False, "test_touched": False},
            "kill_rule_check": {"pareto_kill_rule_triggered": False, "strict_dm_free_gain_passed": False},
            "early_stop_signal": "EARLY_STOPPED_P1",
            "distillation": {"distilled": False, "skipped_reason": "EARLY_STOPPED_P1"},
            "policies_rand_ope": {}, "paired_vs_sft": {},
        }
        save_json(summary, out_dir / "v14_personalized_kl_lcb_summary.json")
        (out_dir / "v14_personalized_kl_lcb_report.md").write_text(
            f"# v1.4 Track A+ Report\n\n- Signal: **`EARLY_STOPPED_P1`** (rand_ope_touch_count=0; skipped Pareto & A-GEN).\n",
            encoding="utf-8",
        )
        return summary

    # 4. Load base SFT policy, extract beams, and expand full-support pool C_u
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

    user_pool = sorted(set(test_df["user_id"].unique().tolist()).union(set(rand_ope_df["user_id"].unique().tolist())))
    eval_users = select_eval_users(user_pool, max_users=int(gcfg.get("max_eval_users", 64)), seed=seed)
    u_ctx = {u: histories.get(u, [BOS_TOKEN_ID]) for u in eval_users}
    fb_ctx = {u: fb_histories.get(u, [FEEDBACK_NEUTRAL]) for u in eval_users} if fb_histories is not None else None
    uf_slice = user_features[:, :uf_dim] if uf_dim > 0 else None

    sft_recs = trie_constrained_mix_decode_batch(
        sft_model, u_ctx, sft_trie, top_k=top_k, beam_size=int(gcfg.get("beam_size", 16)),
        tokens_per_item=tpi, temperature=float(gcfg.get("temperature", 1.0)),
        target_ad_slots=target_ads, ad_slot_min=int(gcfg.get("ad_slot_min", 1)),
        ad_slot_max=int(gcfg.get("ad_slot_max", 2)), device=device,
        prefill_batch_size=int(gcfg.get("eval_batch_size", 64)), ad_slot_strategy=ad_strat,
        user_features=uf_slice, user_feedback_contexts=fb_ctx,
    )
    decode_temp = float(gcfg.get("temperature", 1.0))
    eff_beam = min(int(beam_candidates), 24) if smoke else int(beam_candidates)
    base_beams = extract_policy_candidate_beams(
        sft_model, u_ctx, sft_trie, beam_size=eff_beam, tokens_per_item=tpi, temperature=decode_temp,
        device=device, prefill_batch_size=int(gcfg.get("eval_batch_size", 64)),
        user_features=uf_slice, user_feedback_contexts=fb_ctx,
    )
    lp_score_cache: Dict[int, Dict[int, float]] = {}
    oof_expanded_pool, _ = expand_candidate_pool_with_logprobs(
        sft_model, base_beams, u_ctx, sid_payload["items"], cal_df_post, inter, item_is_ad,
        eb_top_org=16 if smoke else 100, eb_top_ad=6 if smoke else 24,
        svd_top_org=12 if smoke else 64, svd_top_ad=4 if smoke else 16,
        tokens_per_item=tpi, temperature=decode_temp, device=device, user_features=uf_slice,
        user_feedback_contexts=fb_ctx, top_k=top_k, utility_weights=uw,
        train_max_ts=train_max_ts, oof_user_fold_map=reranker.oof_user_fold_map,
        score_cache=lp_score_cache, use_kv_cache=True,
    )
    expanded_pool, pool_diag = expand_candidate_pool_with_logprobs(
        sft_model, base_beams, u_ctx, sid_payload["items"], cal_df_post, inter, item_is_ad,
        eb_top_org=16 if smoke else 100, eb_top_ad=6 if smoke else 24,
        svd_top_org=12 if smoke else 64, svd_top_ad=4 if smoke else 16,
        tokens_per_item=tpi, temperature=decode_temp, device=device, user_features=uf_slice,
        user_feedback_contexts=fb_ctx, top_k=top_k, utility_weights=uw, train_max_ts=train_max_ts,
        score_cache=lp_score_cache, use_kv_cache=True,
    )

    # 5. Constrained Pareto sweep strictly on (rand_cal OOF, val_df) — ZERO rand_ope/test peek
    b_org_grid = (0.25, 0.5, 1.0) if smoke else (0.10, 0.25, 0.50, 1.0, 2.0)
    b_ad_grid = (0.15, 0.5) if smoke else (0.05, 0.15, 0.35, 0.75)
    lam_grid = (0.0, 0.5) if smoke else (0.0, 0.5, 1.5)
    alp_grid = (0.5,) if smoke else (0.25, 0.50)
    pareto = run_constrained_pareto_sweep(
        reranker, oof_expanded_pool, cal_df_post, val_df,
        beta_org_grid=b_org_grid, beta_ad_grid=b_ad_grid, lambda_rel_grid=lam_grid,
        alpha_grid=alp_grid, val_ndcg_floor=float(target_ndcg), top_k=top_k,
        target_ad_slots=target_ads, ad_slot_strategy=ad_strat, utility_weights=uw,
        seed=seed, train_max_ts=train_max_ts,
    )
    sel = pareto["selected"]
    pers_recs = reranker.rerank_candidates(
        expanded_pool, beta_org=sel["beta_org"], beta_ad=sel["beta_ad"],
        alpha=sel["alpha"], lambda_rel=sel["lambda_rel"], top_k=top_k,
        target_ad_slots=target_ads, ad_slot_strategy=ad_strat, oof_mode=False,
    )

    # 6. Pre-Distillation Gate strictly on (rand_cal OOF, val_df) — ZERO rand_ope/test access!
    pre_val_ok = bool(pareto["any_feasible_val_ndcg"] and sel["val_ndcg_at_10"] >= float(target_ndcg))
    pre_cal_ok = bool(sel["cal_oof_snips"] > float(kill_dr_threshold))
    pre_distill_passed = bool(pre_val_ok and pre_cal_ok)
    pre_distill_gate = {
        "val_ndcg_at_10": float(sel["val_ndcg_at_10"]),
        "target_ndcg": float(target_ndcg),
        "cal_oof_snips": float(sel["cal_oof_snips"]),
        "kill_dr_threshold": float(kill_dr_threshold),
        "any_feasible_val_ndcg": bool(pareto["any_feasible_val_ndcg"]),
        "passed": pre_distill_passed,
        "rand_ope_touched": False,
        "test_touched": False,
    }

    # Lock Stage 8 execution decision STRICTLY on (rand_cal OOF, val_df) BEFORE any rand_ope/test read!
    should_run_distill = bool(enable_distill and pre_distill_passed)

    # v1.3 item-only baseline & static floor (also strictly on post-train cal_df_post)
    v13_rr = UnbiasedKLLCBReranker(
        user_features, item_features, item_is_ad, top_k=top_k, utility_weights=uw,
        n_members=3 if smoke else 5, max_iter=20 if smoke else 60, seed=seed,
    )
    v13_rr.fit(cal_df_post, source_split="rand_cal")
    v13_recs = v13_rr.rerank_from_beams(
        base_beams, beta=0.5, alpha=0.5, top_k=top_k, target_ad_slots=target_ads, ad_slot_strategy=ad_strat,
    )
    floor_recs, _ = build_global_top10_floor_recommendations(
        eval_users, items_df, rand_cal_df=cal_df_post, mode="rand_cal_eb_utility",
        top_k=top_k, target_ad_slots=target_ads, utility_weights=uw,
    )

    # 7. Evaluate Stage 1~7 arms on held-out rand_ope & test_df and CHECKPOINT BEFORE Stage 8!
    dm_cal = fit_histgbdt_crossfit_direct_model(
        cal_df_post, user_features, item_features, item_is_ad, top_k=top_k, utility_weights=uw,
        n_folds=3 if smoke else 5, max_iter=25 if smoke else 80, seed=seed, source_split="rand_cal",
    )
    arms_recs: Dict[str, Dict[int, List[int]]] = {
        "sft": sft_recs,
        "v13_item_only_kl_lcb": v13_recs,
        "v14_personalized_kl_lcb": pers_recs,
        "global_top10_floor": floor_recs,
    }
    n_perms = 4 if smoke else 10
    policies: Dict[str, Any] = {
        name: _eval_arm_full(recs, rand_ope_df, test_df, items_df, item_is_ad, dm_cal, top_k, uw, n_bootstrap, min_ess, seed, n_perms)
        for name, recs in arms_recs.items()
    }
    paired_vs_sft = {
        name: compute_paired_ope_comparison(
            recs, sft_recs, rand_ope_df, test_df=test_df, direct_model=dm_cal,
            top_k=top_k, utility_weights=uw, n_bootstrap=n_bootstrap, min_ess=min_ess, seed=seed,
        )
        for name, recs in arms_recs.items() if name != "sft"
    }

    best_dr = float(policies["v14_personalized_kl_lcb"]["ope"]["item_dr"])
    best_ndcg = float(policies["v14_personalized_kl_lcb"]["ope"]["real_test"]["ndcg_at_10"])
    dm_free_ok = bool(paired_vs_sft["v14_personalized_kl_lcb"]["strict_dm_free_gain_passed"])
    pareto_kill_triggered = bool(
        (not pre_distill_passed)
        or (best_ndcg < float(target_ndcg))
        or (best_dr <= float(kill_dr_threshold))
        or (not dm_free_ok)
    )
    early_stop_signal = "EARLY_STOP_KILL_RULE_TRIGGERED" if pareto_kill_triggered else "PASSED"

    distill_stats: Dict[str, Any] = {
        "distilled": False,
        "skipped_reason": "pending_stage8" if should_run_distill else ("EARLY_STOP_KILL_RULE_TRIGGERED" if not pre_distill_passed else "distill_flag_disabled"),
        "rand_ope_touched": False,
    }
    summary: Dict[str, Any] = {
        "version": "v1.4.1-track-a-plus",
        "mode": "smoke" if smoke else "kuairand",
        "seed": seed, "device": str(device), "num_eval_users": int(len(eval_users)),
        "stage7_checkpoint_saved": True,
        "audit_flags": {
            "train_strictly_before_eval": bool(temporal["train_strictly_before_eval"]),
            "post_train_filter_applied": bool(post_filter_applied),
            "rand_ope_touched": bool(rr_prov["rand_ope_touched"] or inter_prov["rand_ope_touched"] or pareto["rand_ope_touched"] or pre_distill_gate["rand_ope_touched"]),
            "test_touched": bool(rr_prov["test_touched"] or inter_prov["test_touched"] or pareto["test_touched"] or pre_distill_gate["test_touched"]),
            "proxy_simulator_used": False,
            "rand_ope_touch_count": int(len(policies)),
        },
        "temporal_causality": temporal,
        "interaction_provenance": inter_prov,
        "reranker_provenance": rr_prov,
        "p0_p1_gate": p1_gate,
        "candidate_pool_diag": pool_diag,
        "pareto_sweep": pareto,
        "pre_distill_gate": pre_distill_gate,
        "kill_rule_check": {
            "target_ndcg": float(target_ndcg), "kill_dr_threshold": float(kill_dr_threshold),
            "best_arm_ndcg": round(best_ndcg, 6), "best_arm_dr": round(best_dr, 6),
            "strict_dm_free_gain_passed": dm_free_ok,
            "pareto_kill_rule_triggered": pareto_kill_triggered,
        },
        "early_stop_signal": early_stop_signal,
        "distillation": distill_stats,
        "policies_rand_ope": policies,
        "paired_vs_sft": paired_vs_sft,
    }
    # Mandatory Stage 1~7 persistence BEFORE Stage 8 (protects unbiased rand_ope results from any Stage 8 error)
    torch.save(
        {"expanded_pool": expanded_pool, "selected_pareto": sel, "pre_distill_gate": pre_distill_gate, "eval_users": eval_users, "seed": seed},
        out_dir / "stage7_candidate_pool_cache.pt",
    )
    _write_v14_summary_and_report(summary, out_dir)

    # 8. Conditional A-GEN On-Support Listwise Distillation (strictly gated by Stage 6 `should_run_distill`)
    if should_run_distill:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        dist_model = _load_decoder(cfg, int(sid_payload["vocab_size"]), user_features, sft_ckpt, device)
        distiller = OnSupportListwiseDistiller(dist_model, sid_payload["items"], device=device, user_features=uf_slice, tokens_per_item=tpi)
        distill_stats = distiller.distill(
            reranker, expanded_pool, u_ctx, user_feedback_contexts=fb_ctx,
            beta_org=sel["beta_org"], beta_ad=sel["beta_ad"], alpha=sel["alpha"], lambda_rel=sel["lambda_rel"],
            max_cands_per_branch=12 if smoke else 24, epochs=1 if smoke else 2,
            batch_size=8 if smoke else 16, distill_batch_size=int(distill_batch_size), lr=5e-5, seed=seed,
        )
        dist_recs = trie_constrained_mix_decode_batch(
            dist_model, u_ctx, sft_trie, top_k=top_k, beam_size=int(gcfg.get("beam_size", 16)),
            tokens_per_item=tpi, temperature=decode_temp,
            target_ad_slots=target_ads, ad_slot_min=int(gcfg.get("ad_slot_min", 1)),
            ad_slot_max=int(gcfg.get("ad_slot_max", 2)), device=device,
            prefill_batch_size=int(gcfg.get("eval_batch_size", 64)), ad_slot_strategy=ad_strat,
            user_features=uf_slice, user_feedback_contexts=fb_ctx,
        )
        policies["v14_agen_distilled"] = _eval_arm_full(dist_recs, rand_ope_df, test_df, items_df, item_is_ad, dm_cal, top_k, uw, n_bootstrap, min_ess, seed, n_perms)
        paired_vs_sft["v14_agen_distilled"] = compute_paired_ope_comparison(
            dist_recs, sft_recs, rand_ope_df, test_df=test_df, direct_model=dm_cal,
            top_k=top_k, utility_weights=uw, n_bootstrap=n_bootstrap, min_ess=min_ess, seed=seed,
        )
        summary["distillation"] = distill_stats
        summary["audit_flags"]["rand_ope_touch_count"] = int(len(policies))
        summary["audit_flags"]["rand_ope_touched"] = bool(summary["audit_flags"]["rand_ope_touched"] or distill_stats.get("rand_ope_touched", False))
        _write_v14_summary_and_report(summary, out_dir)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v1.4 Track A+ Personalized Contextual KL-LCB.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--beam-candidates", type=int, default=128)
    parser.add_argument("--min-delta-r2", type=float, default=0.002)
    parser.add_argument("--min-oof-r2", type=float, default=-1.0)
    parser.add_argument("--target-ndcg", type=float, default=0.033)
    parser.add_argument("--kill-dr-threshold", type=float, default=2.30)
    parser.add_argument("--enable-distill", action="store_true")
    parser.add_argument("--distill-batch-size", type=int, default=32)
    parser.add_argument("--n-bootstrap", type=int, default=200)
    parser.add_argument("--min-ess", type=float, default=20.0)
    args = parser.parse_args()

    cfg_path = args.config or ("configs/p1_smoke.yaml" if args.smoke else "configs/p1_kuairand_v11_4090.yaml")
    out_dir = Path(args.output_dir or ("artifacts/v14_personalized_smoke" if args.smoke else "artifacts/v14_personalized"))
    cfg = load_config(cfg_path)
    if args.smoke:
        cfg = _prepare_smoke_cfg(cfg, out_dir)
    run_v14_personalized_suite(
        cfg=cfg, out_dir=out_dir, smoke=bool(args.smoke), beam_candidates=int(args.beam_candidates),
        min_delta_r2=float(args.min_delta_r2), min_oof_r2=float(args.min_oof_r2),
        target_ndcg=float(args.target_ndcg),
        kill_dr_threshold=float(args.kill_dr_threshold), enable_distill=bool(args.enable_distill),
        distill_batch_size=int(args.distill_batch_size),
        n_bootstrap=int(args.n_bootstrap), min_ess=float(args.min_ess),
    )
    print((out_dir / "v14_personalized_kl_lcb_report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
