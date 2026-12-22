"""v1.3 Main Battle A: Simulator-Free Direct Training on Unbiased `rand_cal`.

Compares on identical `eval_users` with 5-Fold Cross-Fit HistGBDT DR & Paired Cluster-Bootstrap 95% CI:
  - `sft` (Semantic-ID SFT)
  - `random_id_ablation` (fresh Random-ID SFT)
  - `global_top10_floor` (0-GPU EB-utility non-personalized static floor)
  - `kl_lcb_rerank_sft` (A1: Claude Opus 5.5 closed-form KL-LCB rerank + bidirectional cross-fit)
  - `kl_lcb_rerank_random_id` (A1: KL-LCB rerank on Random-ID + bidirectional cross-fit)
  - `cf_margin_dpo_sft` (A2: Gemini Carbon causal `CF-Margin-DPO` directly on `rand_cal`, 0 simulator)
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
from eval_ope.gate_audit import (
    build_global_top10_floor_recommendations,
    compute_paired_crossfit_ope_comparison,
    evaluate_crossfit_pooled_ope,
)
from eval_ope.unbiased_ope import (
    compute_paired_ope_comparison,
    evaluate_policy_unbiased_ope,
    fit_histgbdt_crossfit_direct_model,
    load_rand_ope_readonly,
    select_eval_users,
)
from models.genrec.model import GenRecDecoder
from models.genrec.train_sft import (
    FEEDBACK_NEUTRAL,
    build_user_feedback_histories,
    resolve_user_feat_dim,
    train_and_evaluate_sft,
)
from models.genrec.trie import (
    SemanticIDTrie,
    analyze_ad_slot_distribution,
    trie_constrained_mix_decode_batch,
)
from models.rqvae.train_rqvae import BOS_TOKEN_ID, PAD_TOKEN_ID, train_rqvae_pipeline
from models.utils import configure_cuda_perf, load_config, load_json, resolve_device, save_json, set_seed
from posttrain.unbiased_direct import (
    CausalCFMarginDPOTrainer,
    check_temporal_causality,
    extract_policy_candidate_beams,
    run_bidirectional_kl_lcb_crossfit,
    run_user_disjoint_causal_crossfit,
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


def _decode_standard(
    model: GenRecDecoder, cfg: Dict[str, Any], trie: SemanticIDTrie, tokens_per_item: int,
    eval_users: Sequence[int], histories: Dict[int, List[int]],
    fb_histories: Optional[Dict[int, List[int]]], user_features: np.ndarray, device: torch.device,
) -> Dict[int, List[int]]:
    gcfg = cfg["genrec"]
    uf_dim = resolve_user_feat_dim(gcfg, user_features)
    u_ctx = {u: histories.get(u, [BOS_TOKEN_ID]) for u in eval_users}
    fb_ctx = {u: fb_histories.get(u, [FEEDBACK_NEUTRAL]) for u in eval_users} if fb_histories is not None else None
    return trie_constrained_mix_decode_batch(
        model=model, user_contexts=u_ctx, trie=trie, top_k=int(gcfg.get("top_k", 10)),
        beam_size=int(gcfg.get("beam_size", 16)), tokens_per_item=tokens_per_item,
        temperature=float(gcfg.get("temperature", 1.0)),
        target_ad_slots=int(gcfg.get("target_ad_slots", 2)),
        ad_slot_min=int(gcfg.get("ad_slot_min", 1)), ad_slot_max=int(gcfg.get("ad_slot_max", 2)),
        device=device, prefill_batch_size=int(gcfg.get("eval_batch_size", 64)),
        ad_slot_strategy=str(gcfg.get("ad_slot_strategy", "fixed_interleave")),
        user_features=user_features[:, :uf_dim] if uf_dim > 0 else None,
        user_feedback_contexts=fb_ctx,
    )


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


def run_v13_direct_suite(
    cfg: Dict[str, Any],
    out_dir: Path,
    smoke: bool = False,
    beam_candidates: int = 64,
    lcb_alpha: float = 0.5,
    cf_dpo_beta: float = 0.1,
    cf_dpo_tau: float = 1.0,
    n_bootstrap: int = 200,
    min_ess: float = 20.0,
) -> Dict[str, Any]:
    """Run v1.3 Main Battle A (A1 KL-LCB Cross-Fit + A2 CF-Margin-DPO vs SFT/Random-ID/Top-10)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    device = resolve_device(cfg.get("device", "auto"))
    configure_cuda_perf(device)

    data_dir = Path(cfg["paths"]["data_dir"])
    rq_dir = Path(cfg["paths"]["rqvae_dir"])
    sim_dir = Path(cfg["paths"]["simulator_dir"])
    gen_dir = Path(cfg["paths"]["genrec_dir"])

    if smoke and not (data_dir / "train_interactions.csv").exists():
        generate_synthetic_smoke(cfg, data_dir)
    if not (rq_dir / "semantic_ids.json").exists():
        train_rqvae_pipeline(cfg)
    if not (sim_dir / "user_simulator.pt").exists():
        train_and_freeze_simulator(cfg)
    if not (gen_dir / "genrec_sft.pt").exists():
        train_and_evaluate_sft(cfg)

    train_df = pd.read_csv(data_dir / "train_interactions.csv")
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

    user_pool = sorted(set(test_df["user_id"].unique().tolist()).union(set(rand_ope_df["user_id"].unique().tolist())))
    eval_users = select_eval_users(user_pool, max_users=int(gcfg.get("max_eval_users", 64)), seed=seed)

    # Fit 5-Fold Cross-Fit HistGBDT DR Direct Models strictly on each fold (zero cross-fold leakage)
    dm_folds, dm_iter = (3, 25) if smoke else (5, 80)
    dm_cal_to_ope = fit_histgbdt_crossfit_direct_model(
        rand_cal_df, user_features, item_features, item_is_ad, top_k=top_k, utility_weights=uw,
        n_folds=dm_folds, max_iter=dm_iter, seed=seed, source_split="rand_cal",
    )
    dm_ope_to_cal = fit_histgbdt_crossfit_direct_model(
        rand_ope_df, user_features, item_features, item_is_ad, top_k=top_k, utility_weights=uw,
        n_folds=dm_folds, max_iter=dm_iter, seed=seed + 100, source_split="rand_ope",
    )

    # Arm 1: Semantic-ID SFT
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
    sft_recs = _decode_standard(sft_model, cfg, sft_trie, tpi, eval_users, histories, fb_histories, user_features, device)

    # Arm 2: Fresh Random-ID SFT baseline
    rand_cfg = copy.deepcopy(cfg)
    rand_rq_dir, rand_gen_dir = out_dir / "random_id_rqvae", out_dir / "random_id_genrec"
    rand_sft_ckpt = rand_gen_dir / "genrec_sft.pt"
    if not rand_sft_ckpt.exists():
        rand_cfg["paths"]["rqvae_dir"], rand_cfg["paths"]["genrec_dir"] = str(rand_rq_dir), str(rand_gen_dir)
        train_rqvae_pipeline(rand_cfg, random_id_ablation=True, output_dir=rand_rq_dir)
        train_and_evaluate_sft(rand_cfg)
    rand_sid = load_json(rand_rq_dir / "semantic_ids.json")
    rand_trie = SemanticIDTrie.from_sid_payload(rand_sid)
    rand_hist, rand_fb, _, _ = build_user_feedback_histories(
        train_df, rand_sid["items"], max_history_items=max_hist,
        sampling_mode=str(gcfg.get("sft_sampling_mode", "click_only")),
        use_dual_feedback_tokens=bool(gcfg.get("use_dual_feedback_tokens", False)),
    )
    rand_model = _load_decoder(rand_cfg, int(rand_sid["vocab_size"]), user_features, rand_sft_ckpt, device)
    rand_recs = _decode_standard(
        rand_model, rand_cfg, rand_trie, int(rand_sid["tokens_per_item"]),
        eval_users, rand_hist, rand_fb, user_features, device,
    )

    # Arm 3: Global Top-10 static floor (fold-clean for bidirectional cross-fit)
    floor_cal_recs, floor_cal_meta = build_global_top10_floor_recommendations(
        eval_users, items_df, rand_cal_df=rand_cal_df, mode="rand_cal_eb_utility",
        top_k=top_k, target_ad_slots=target_ads, utility_weights=uw,
    )
    floor_ope_recs, _ = build_global_top10_floor_recommendations(
        eval_users, items_df, rand_cal_df=rand_ope_df, mode="rand_cal_eb_utility",
        top_k=top_k, target_ad_slots=target_ads, utility_weights=uw,
    )

    # A1: Extract beams & run Bidirectional Cross-Fit KL-LCB Reranking (rand_cal <-> rand_ope)
    eff_beam = min(int(beam_candidates), 24) if smoke else int(beam_candidates)
    sft_u_ctx = {u: histories.get(u, [BOS_TOKEN_ID]) for u in eval_users}
    sft_fb_ctx = {u: fb_histories.get(u, [FEEDBACK_NEUTRAL]) for u in eval_users} if fb_histories is not None else None
    sft_beams = extract_policy_candidate_beams(
        sft_model, sft_u_ctx, sft_trie, beam_size=eff_beam, tokens_per_item=tpi,
        device=device, prefill_batch_size=int(gcfg.get("eval_batch_size", 64)),
        user_features=user_features[:, :uf_dim] if uf_dim > 0 else None, user_feedback_contexts=sft_fb_ctx,
    )
    rand_u_ctx = {u: rand_hist.get(u, [BOS_TOKEN_ID]) for u in eval_users}
    rand_fb_ctx = {u: rand_fb.get(u, [FEEDBACK_NEUTRAL]) for u in eval_users} if rand_fb is not None else None
    rand_beams = extract_policy_candidate_beams(
        rand_model, rand_u_ctx, rand_trie, beam_size=eff_beam, tokens_per_item=int(rand_sid["tokens_per_item"]),
        device=device, prefill_batch_size=int(gcfg.get("eval_batch_size", 64)),
        user_features=user_features[:, :uf_dim] if uf_dim > 0 else None, user_feedback_contexts=rand_fb_ctx,
    )

    n_mem, rr_iter = (3, 25) if smoke else (5, 60)
    temporal_causality = check_temporal_causality(train_df, rand_cal_df, rand_ope_df)
    a1_sft = run_bidirectional_kl_lcb_crossfit(
        rand_cal_df, rand_ope_df, sft_beams, user_features, item_features, item_is_ad,
        dm_cal_to_ope, dm_ope_to_cal, alpha=lcb_alpha, top_k=top_k, target_ad_slots=target_ads,
        ad_slot_strategy=ad_strat, utility_weights=uw, n_members=n_mem, max_iter=rr_iter,
        n_bootstrap=n_bootstrap, min_ess=min_ess, seed=seed, train_df=train_df,
    )
    a1_rid = run_bidirectional_kl_lcb_crossfit(
        rand_cal_df, rand_ope_df, rand_beams, user_features, item_features, item_is_ad,
        dm_cal_to_ope, dm_ope_to_cal, alpha=lcb_alpha, top_k=top_k, target_ad_slots=target_ads,
        ad_slot_strategy=ad_strat, utility_weights=uw, n_members=n_mem, max_iter=rr_iter,
        n_bootstrap=n_bootstrap, min_ess=min_ess, seed=seed + 7, train_df=train_df,
    )
    # B1 strict causal alternative: user-disjoint 2-fold cross-fit on post-train (ts > train_max_ts) rand_ope
    a1_sft_user_disjoint = run_user_disjoint_causal_crossfit(
        rand_ope_df, train_df, sft_beams, user_features, item_features, item_is_ad,
        alpha=lcb_alpha, top_k=top_k, target_ad_slots=target_ads, ad_slot_strategy=ad_strat,
        utility_weights=uw, n_members=n_mem, max_iter=rr_iter, dm_folds=dm_folds,
        n_bootstrap=n_bootstrap, min_ess=min_ess, seed=seed,
    )

    # A2: Simulator-free Causal CF-Margin-DPO strictly on rand_cal (zero neural simulator rollouts!)
    set_seed(seed)
    cf_model = _load_decoder(cfg, int(sid_payload["vocab_size"]), user_features, sft_ckpt, device)
    cf_trainer = CausalCFMarginDPOTrainer(
        cf_model, sid_payload["items"], device=device,
        user_features=user_features[:, :uf_dim] if uf_dim > 0 else None, tokens_per_item=tpi,
    )
    cf_stats = cf_trainer.train(
        rand_cal_df=rand_cal_df, train_df=train_df, max_history_items=max_hist,
        beta=cf_dpo_beta, margin_tau=cf_dpo_tau, epochs=2 if smoke else 3,
        batch_size=16 if smoke else 64, lr=1e-4, top_k=top_k, utility_weights=uw, seed=seed,
    )
    cf_recs = _decode_standard(cf_model, cfg, sft_trie, tpi, eval_users, histories, fb_histories, user_features, device)

    # Standard single-fold evaluation on rand_ope with HistGBDT Cross-Fit DM
    recs_for_ope: Dict[str, Dict[int, List[int]]] = {
        "sft": sft_recs,
        "random_id_ablation": rand_recs,
        "global_top10_floor": floor_cal_recs,
        "kl_lcb_rerank_sft": a1_sft["recs_fold1_for_ope"],
        "kl_lcb_rerank_random_id": a1_rid["recs_fold1_for_ope"],
        "cf_margin_dpo_sft": cf_recs,
    }
    policies: Dict[str, Any] = {}
    for arm, recs in recs_for_ope.items():
        ope_res = evaluate_policy_unbiased_ope(
            recs, rand_ope_df, test_df=test_df, direct_model=dm_cal_to_ope,
            top_k=top_k, utility_weights=uw, n_bootstrap=n_bootstrap, seed=seed, min_ess=min_ess,
        )
        slot_audit = analyze_ad_slot_distribution(recs, item_is_ad)
        policies[arm] = {
            "policy": arm,
            "ad_ratio": round(float(slot_audit["ad_ratio_mean"]), 4),
            "consecutive_ad_violations": int(slot_audit["consecutive_ad_violations"]),
            "ope": ope_res,
        }

    # Paired Cluster-Bootstrap 95% CIs on rand_ope against sft, random_id_ablation, and global_top10_floor
    paired_ope: Dict[str, Dict[str, Any]] = {}
    for anchor in ("sft", "random_id_ablation", "global_top10_floor"):
        paired_ope[anchor] = {}
        for arm, recs in recs_for_ope.items():
            if arm == anchor:
                continue
            paired_ope[anchor][arm] = compute_paired_ope_comparison(
                recs, recs_for_ope[anchor], rand_ope_df, test_df=test_df, direct_model=dm_cal_to_ope,
                top_k=top_k, utility_weights=uw, n_bootstrap=n_bootstrap, min_ess=min_ess, seed=seed,
            )

    # W1: Primary causal success gate requires BOTH DR 95% CI > 0 AND DM-free SNIPS/IPS positive agreement
    primary_causal_gate: Dict[str, Dict[str, Any]] = {}
    for anchor in ("sft", "random_id_ablation", "global_top10_floor"):
        primary_causal_gate[anchor] = {
            arm: {
                "delta_item_dr": p["delta_item_dr"],
                "delta_item_dr_ci_95": p["delta_item_dr_ci_95"],
                "delta_item_snips": p["delta_item_snips"],
                "delta_item_ips": p["delta_item_ips"],
                "dr_sig_gain": p["dr_sig_gain"],
                "snips_agrees_with_dr": p["snips_agrees_with_dr"],
                "strict_dm_free_gain_passed": p["strict_dm_free_gain_passed"],
            }
            for arm, p in paired_ope[anchor].items()
        }

    # Downgraded non_causal_sensitivity_only pooled check (Fold 2 has temporal look-ahead rand_ope -> rand_cal)
    cf_specs = {
        "sft": [(sft_recs, rand_ope_df, dm_cal_to_ope), (sft_recs, rand_cal_df, dm_ope_to_cal)],
        "random_id_ablation": [(rand_recs, rand_ope_df, dm_cal_to_ope), (rand_recs, rand_cal_df, dm_ope_to_cal)],
        "global_top10_floor": [(floor_cal_recs, rand_ope_df, dm_cal_to_ope), (floor_ope_recs, rand_cal_df, dm_ope_to_cal)],
        "kl_lcb_rerank_sft": a1_sft["fold_specs"],
        "kl_lcb_rerank_random_id": a1_rid["fold_specs"],
    }
    crossfit_pooled = {
        arm: evaluate_crossfit_pooled_ope(specs, top_k=top_k, utility_weights=uw, n_bootstrap=n_bootstrap, seed=seed, min_ess=min_ess)
        for arm, specs in cf_specs.items()
    }
    crossfit_paired: Dict[str, Dict[str, Any]] = {}
    for anchor in ("sft", "random_id_ablation", "global_top10_floor"):
        crossfit_paired[anchor] = {
            arm: compute_paired_crossfit_ope_comparison(
                cf_specs[arm], cf_specs[anchor], top_k=top_k, utility_weights=uw,
                n_bootstrap=n_bootstrap, min_ess=min_ess, seed=seed,
            )
            for arm in ("kl_lcb_rerank_sft", "kl_lcb_rerank_random_id")
        }

    summary = {
        "mode": "smoke" if smoke else "kuairand",
        "seed": seed,
        "device": str(device),
        "num_eval_users": int(len(eval_users)),
        "temporal_causality": temporal_causality,
        "dm_cal_to_ope_provenance": dm_cal_to_ope.provenance,
        "dm_ope_to_cal_provenance": dm_ope_to_cal.provenance,
        "global_top10_meta": floor_cal_meta,
        "a1_sft_provenance": {"fold1": a1_sft["fold1_provenance"], "fold2": a1_sft["fold2_provenance"]},
        "a1_random_id_provenance": {"fold1": a1_rid["fold1_provenance"], "fold2": a1_rid["fold2_provenance"]},
        "a2_cf_margin_dpo_stats": cf_stats,
        "primary_causal_result": {
            "role": "primary_causal_result",
            "split": "rand_cal -> rand_ope",
            "policies": policies,
            "paired_vs_anchors": paired_ope,
            "dm_free_gate": primary_causal_gate,
        },
        "user_disjoint_causal_crossfit": {
            "kl_lcb_rerank_sft": {k: v for k, v in a1_sft_user_disjoint.items() if k not in ("recs_for_fold_a", "recs_for_fold_b", "fold_specs")},
        },
        "non_causal_sensitivity_only": {
            "role": "non_causal_sensitivity_only",
            "warning": "Fold 2 trains on later rand_ope and evaluates on earlier rand_cal; sensitivity check only.",
            "crossfit_pooled_ope": crossfit_pooled,
            "crossfit_paired_ope": crossfit_paired,
        },
        "policies_rand_ope": policies,
        "paired_rand_ope": paired_ope,
        "crossfit_pooled_ope": crossfit_pooled,
        "crossfit_paired_ope": crossfit_paired,
    }
    save_json(summary, out_dir / "v13_direct_unbiased_summary.json")

    lines = [
        "# v1.3 Main Battle A: Simulator-Free Unbiased Direct Post-Training Report",
        "",
        f"- Mode: `{summary['mode']}` | Eval Users: `{len(eval_users)}` | DM: `histgbdt_crossfit` (OOF R2=`{dm_cal_to_ope.oof_diagnostics['oof_utility_r2']:.4f}`)",
        f"- Temporal Causality: `cal_strictly_before_eval={temporal_causality['cal_strictly_before_eval']}`, "
        f"`train_strictly_before_eval={temporal_causality['train_strictly_before_eval']}`, "
        f"`overlap_cal_eval={temporal_causality['temporal_overlap_ratio_cal_eval']:.4f}`",
        f"- A2 CF-Margin-DPO pairs: train=`{cf_stats['train_pair_count']}`, val=`{cf_stats['val_pair_count']}`, acc=`{cf_stats['cf_dpo_acc']:.3f}`, proxy_sim=`{cf_stats['proxy_simulator_used']}`",
        "",
        "## Primary Causal Result: Single-Fold `rand_cal -> rand_ope` (DR + DM-Free SNIPS/IPS Gate)",
        "| Policy | ESS | item_snips (95% CI) | item_dr (95% CI) | ΔDR vs SFT (95% CI) | SNIPS==DR? | Real NDCG@10 | AdRatio |",
        "| --- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |",
    ]
    for arm, res in policies.items():
        iu = res["ope"]["item_utility"]
        sn_ci, dr_ci = iu["ci_95"]["snips"], iu["ci_95"]["dr"]
        ps = paired_ope["sft"].get(arm)
        ps_s = f"{ps['delta_item_dr']:+.4f} [{ps['delta_item_dr_ci_95'][0]:+.3f}, {ps['delta_item_dr_ci_95'][1]:+.3f}]" if ps else "anchor"
        ag_s = ("Y" if ps["snips_agrees_with_dr"] else "N") if ps else "-"
        lines.append(
            f"| {arm} | {res['ope']['ess']:.1f} | {iu['snips']:.4f} [{sn_ci[0]:.3f}, {sn_ci[1]:.3f}] | "
            f"{iu['dr']:.4f} [{dr_ci[0]:.3f}, {dr_ci[1]:.3f}] | {ps_s} | {ag_s} | {res['ope']['real_test']['ndcg_at_10']:.4f} | "
            f"{res['ad_ratio']:.3f} |"
        )
    ud = a1_sft_user_disjoint["pooled_ope"]
    lines.extend([
        "",
        "## Strict Causal User-Disjoint 2-Fold Cross-Fit (`rand_ope`, `ts > train_max_ts`, 0 User Overlap)",
        f"- `kl_lcb_rerank_sft`: ESS=`{ud['ess']:.1f}`, item_snips=`{ud['item_snips']:.4f}`, item_dr=`{ud['item_dr']:.4f}` "
        f"(fold_a_users=`{a1_sft_user_disjoint['num_fold_a_users']}`, fold_b_users=`{a1_sft_user_disjoint['num_fold_b_users']}`, overlap=`{a1_sft_user_disjoint['user_overlap_count']}`)",
        "",
        "## Non-Causal Sensitivity Only (`rand_cal <-> rand_ope` Pooled — Look-Ahead Warning)",
        "| Policy | Pooled ESS | Pooled item_snips (95% CI) | Pooled item_dr (95% CI) |",
        "| --- | ---: | ---: | ---: |",
    ])
    for arm, p in crossfit_pooled.items():
        s_ci, d_ci = p["ci_95"]["snips"], p["ci_95"]["dr"]
        lines.append(
            f"| {arm} | {p['ess']:.1f} | {p['item_snips']:.4f} [{s_ci[0]:.3f}, {s_ci[1]:.3f}] | "
            f"{p['item_dr']:.4f} [{d_ci[0]:.3f}, {d_ci[1]:.3f}] |"
        )
    (out_dir / "v13_direct_unbiased_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v1.3 Main Battle A (Simulator-Free Direct Unbiased).")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--beam-candidates", type=int, default=64)
    parser.add_argument("--lcb-alpha", type=float, default=0.5)
    parser.add_argument("--cf-dpo-beta", type=float, default=0.1)
    parser.add_argument("--n-bootstrap", type=int, default=200)
    parser.add_argument("--min-ess", type=float, default=20.0)
    args = parser.parse_args()

    cfg_path = args.config or ("configs/p1_smoke.yaml" if args.smoke else "configs/p1_kuairand_v11_4090.yaml")
    out_dir = Path(args.output_dir or ("artifacts/v13_direct_smoke" if args.smoke else "artifacts/v13_direct"))
    cfg = load_config(cfg_path)
    if args.smoke:
        cfg = _prepare_smoke_cfg(cfg, out_dir)
    run_v13_direct_suite(
        cfg=cfg, out_dir=out_dir, smoke=bool(args.smoke),
        beam_candidates=int(args.beam_candidates), lcb_alpha=float(args.lcb_alpha),
        cf_dpo_beta=float(args.cf_dpo_beta), n_bootstrap=int(args.n_bootstrap), min_ess=float(args.min_ess),
    )
    print((out_dir / "v13_direct_unbiased_report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
