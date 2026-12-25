"""v1.4 Track B+: Cold-Start 30% Root-Cause Fix & Fast-Gate Entrypoint.

Fixes all 3 v1.3 Cold-30% root causes with zero cold-interaction leakage:
1. Recovers `tag`, `author_id`, `music_id`, `upload_type` pure content/creator metadata with
   warm-train-only EB priors (`cold_interactions_leaked == 0`, symmetric warm/cold manifold).
2. Trains LETTER-style symmetric contrastive 4L Sinkhorn RQ-VAE with hyperspherical diversity
   regularization and randomized residual-norm dedup.
3. Fixes `models/genrec/trie.py` masked `log_softmax` renormalization (`renormalize_masked_log_softmax=True`)
   and ablates `renorm=True` vs `renorm=False`.
4. Built-in fast-gate early stopping (`--fast-gate-only`):
   - Gate 1 (Pre-SFT): `raw_collision_rate < 5%` (else `EARLY_STOPPED_COLLISION_GATE`).
   - Gate 2 (Single-Seed): `cold_30 ΔDR(SID - RID) > 0` (else `EARLY_STOPPED_COLD_SEED_NEGATIVE`).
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
from eval_ope.gate_audit import _build_nonconsec_global_slate
from eval_ope.unbiased_ope import (
    compute_item_slot_utility,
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
from models.genrec.trie import SemanticIDTrie, trie_constrained_mix_decode_batch
from models.rqvae.depollute_features import mask_cold_items_from_interactions, select_cold_start_items
from models.rqvae.letter_rqvae import train_letter_rqvae_pipeline
from models.rqvae.train_rqvae import BOS_TOKEN_ID, PAD_TOKEN_ID, train_rqvae_pipeline
from models.rqvae.v14_cold_features import build_v14_symmetric_cold_features
from models.utils import configure_cuda_perf, load_config, load_json, resolve_device, save_json, set_seed


def _build_subset_trie(sid_payload: Mapping[str, Any], allowed_ids: Sequence[int] | np.ndarray) -> SemanticIDTrie:
    allowed = {int(x) for x in np.asarray(allowed_ids, dtype=np.int64).tolist()}
    trie = SemanticIDTrie()
    for rec in sid_payload["items"].values():
        iid = int(rec["item_id"])
        if iid in allowed:
            trie.insert(rec["token_ids"], iid)
    return trie


def _subset_ope_cond_prop(rand_ope_df: pd.DataFrame, sub_ids: np.ndarray) -> pd.DataFrame:
    sub_set = {int(x) for x in sub_ids.tolist()}
    sub = rand_ope_df[rand_ope_df["item_id"].isin(sub_set)].copy().reset_index(drop=True)
    if len(sub) > 0 and len(sub_set) > 0:
        sub["propensity"] = np.full(len(sub), 1.0 / float(len(sub_set)), dtype=np.float64)
    return sub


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


def _decode_trie(
    model: GenRecDecoder, cfg: Dict[str, Any], trie: SemanticIDTrie, tpi: int,
    eval_users: Sequence[int], histories: Dict[int, List[int]],
    fb_histories: Optional[Dict[int, List[int]]], user_features: np.ndarray, device: torch.device,
    renormalize_masked_log_softmax: bool = True, renorm_start_step: int = 1, fine_temperature: float = 1.0,
) -> Dict[int, List[int]]:
    gcfg = cfg["genrec"]
    uf_dim = resolve_user_feat_dim(gcfg, user_features)
    u_ctx = {u: histories.get(u, [BOS_TOKEN_ID]) for u in eval_users}
    fb_ctx = {u: fb_histories.get(u, [FEEDBACK_NEUTRAL]) for u in eval_users} if fb_histories is not None else None
    return trie_constrained_mix_decode_batch(
        model=model, user_contexts=u_ctx, trie=trie, top_k=int(gcfg.get("top_k", 10)),
        beam_size=int(gcfg.get("beam_size", 16)), tokens_per_item=tpi,
        temperature=float(gcfg.get("temperature", 1.0)),
        target_ad_slots=int(gcfg.get("target_ad_slots", 2)),
        ad_slot_min=int(gcfg.get("ad_slot_min", 1)), ad_slot_max=int(gcfg.get("ad_slot_max", 2)),
        device=device, prefill_batch_size=int(gcfg.get("eval_batch_size", 64)),
        ad_slot_strategy=str(gcfg.get("ad_slot_strategy", "fixed_interleave")),
        user_features=user_features[:, :uf_dim] if uf_dim > 0 else None,
        user_feedback_contexts=fb_ctx,
        renormalize_masked_log_softmax=renormalize_masked_log_softmax,
        renorm_start_step=renorm_start_step,
        fine_temperature=fine_temperature,
    )


def _run_p0_cold_bisection_baselines(
    sym_feats: np.ndarray,
    items_df: pd.DataFrame,
    rand_cal_df: pd.DataFrame,
    cold_ope_df: pd.DataFrame,
    cold_ids: np.ndarray,
    warm_ids: np.ndarray,
    eval_users: Sequence[int],
    dm: Any,
    top_k: int,
    target_ads: int,
    uw: Optional[Dict[str, float]],
    n_bootstrap: int,
    min_ess: float,
    seed: int,
) -> Dict[str, Any]:
    """Opus P0 0-GPU cold-pool bisection: uniform_random_cold & warm-fitted content_gbdt_cold."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    unif_mean = 0.0
    unif_ad_aligned = 0.0
    if len(cold_ope_df) > 0:
        u_vals = compute_item_slot_utility(
            cold_ope_df["play_time"].to_numpy(dtype=np.float64),
            cold_ope_df["ecpm_proxy"].to_numpy(dtype=np.float64),
            cold_ope_df["hate"].to_numpy(dtype=np.float64),
            top_k=top_k, utility_weights=uw,
        )
        unif_mean = float(np.mean(u_vals))
        ad_col = cold_ope_df["is_ad"].to_numpy(dtype=np.int64) if "is_ad" in cold_ope_df.columns else items_df["is_ad"].to_numpy(dtype=np.int64)[cold_ope_df["item_id"].to_numpy(dtype=np.int64)]
        org_m = float(np.mean(u_vals[ad_col == 0])) if np.any(ad_col == 0) else unif_mean
        ad_m = float(np.mean(u_vals[ad_col == 1])) if np.any(ad_col == 1) else unif_mean
        ad_w = float(target_ads) / float(max(1, top_k))
        unif_ad_aligned = (1.0 - ad_w) * org_m + ad_w * ad_m

    # Fit content_gbdt strictly on WARM items' rand_cal utility (zero cold interaction touch!)
    warm_set = set(int(x) for x in warm_ids.tolist())
    cal_warm = rand_cal_df[rand_cal_df["item_id"].isin(warm_set)].reset_index(drop=True)
    cold_scores = np.full(len(items_df), -1e9, dtype=np.float64)
    if len(cal_warm) >= 10:
        w_util = compute_item_slot_utility(
            cal_warm["play_time"].to_numpy(dtype=np.float64),
            cal_warm["ecpm_proxy"].to_numpy(dtype=np.float64),
            cal_warm["hate"].to_numpy(dtype=np.float64),
            top_k=top_k, utility_weights=uw,
        )
        reg = HistGradientBoostingRegressor(max_iter=30, max_depth=4, min_samples_leaf=5, random_state=seed)
        reg.fit(sym_feats[cal_warm["item_id"].to_numpy(dtype=np.int64)], w_util)
        cold_scores[cold_ids] = reg.predict(sym_feats[cold_ids])
    else:
        cold_scores[cold_ids] = 0.0

    is_ad = items_df["is_ad"].to_numpy(dtype=np.int64)
    cold_slate = _build_nonconsec_global_slate(cold_scores, is_ad, top_k=top_k, target_ad_slots=target_ads)
    content_recs = {int(u): list(cold_slate) for u in eval_users}
    content_ev = evaluate_policy_unbiased_ope(
        content_recs, cold_ope_df, direct_model=dm, top_k=top_k,
        utility_weights=uw, n_bootstrap=n_bootstrap, seed=seed, min_ess=min_ess,
    )
    return {
        "uniform_random_cold_utility": round(unif_mean, 6),
        "uniform_random_cold_ad_aligned_utility": round(unif_ad_aligned, 6),
        "content_gbdt_cold_dr": float(content_ev["item_dr"]),
        "content_gbdt_cold_snips": float(content_ev["item_snips"]),
        "content_gbdt_cold_ess": float(content_ev["ess"]),
    }


def _prepare_smoke_cfg(base_cfg: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    cfg = copy.deepcopy(base_cfg)
    cfg["paths"]["data_dir"] = str(out_dir / "orig_data")
    cfg["paths"]["simulator_dir"] = str(out_dir / "simulator")
    cfg["rqvae"]["epochs"] = min(int(cfg["rqvae"].get("epochs", 25)), 8)
    cfg["simulator"]["epochs"] = min(int(cfg["simulator"].get("epochs", 8)), 3)
    cfg["genrec"]["epochs"] = min(int(cfg["genrec"].get("epochs", 5)), 2)
    cfg["genrec"]["max_eval_users"] = min(int(cfg["genrec"].get("max_eval_users", 64)), 48)
    return cfg


def run_v14_cold_sid_suite(
    cfg: Dict[str, Any],
    out_dir: Path,
    smoke: bool = False,
    fast_gate_only: bool = False,
    skip_collision_gate: bool = False,
    cold_ratio: float = 0.30,
    max_collision_rate: float = 0.05,
    renormalize_masked_log_softmax: bool = True,
    renorm_start_step: int = 1,
    fine_temperature: float = 1.0,
    lambda_cf: float = 0.02,
    lambda_div: float = 0.002,
    cf_warmup_frac: float = 0.35,
    sinkhorn_last_layer_only: bool = True,
    n_bootstrap: int = 200,
    min_ess: float = 20.0,
) -> Dict[str, Any]:
    """Run v1.4 Track B+ Cold-30% Root-Cause Fix with collision & single-seed fast gates."""
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    device = resolve_device(cfg.get("device", "auto"))
    configure_cuda_perf(device)

    orig_data_dir = Path(cfg["paths"]["data_dir"])
    if smoke and not (orig_data_dir / "train_interactions.csv").exists():
        generate_synthetic_smoke(cfg, orig_data_dir)

    items_df = pd.read_csv(orig_data_dir / "items.csv")
    train_df = pd.read_csv(orig_data_dir / "train_interactions.csv")
    val_df = pd.read_csv(orig_data_dir / "val_interactions.csv")
    test_df = pd.read_csv(orig_data_dir / "test_interactions.csv")
    rand_cal_df = pd.read_csv(orig_data_dir / "rand_cal_interactions.csv")
    rand_ope_df = load_rand_ope_readonly(orig_data_dir)
    user_features = np.load(orig_data_dir / "user_features.npy")
    raw_item_features = np.load(orig_data_dir / "item_features.npy")
    meta_path = orig_data_dir / "metadata.json"
    static_video_cols = (load_json(meta_path).get("static_video_cols") or None) if meta_path.exists() else None

    video_basic_df: Optional[pd.DataFrame] = None
    raw_dir_str = cfg.get("paths", {}).get("raw_data_dir")
    if raw_dir_str and Path(raw_dir_str).exists():
        vfiles = sorted(Path(raw_dir_str).glob("video_features_basic*.csv"))
        if vfiles:
            video_basic_df = pd.read_csv(vfiles[0])

    # 1. Stratified 30% cold split + strict cold masking
    cold_ids, warm_ids, split_meta = select_cold_start_items(items_df, rand_ope_df, cold_ratio=cold_ratio, seed=seed)
    warm_train_df = mask_cold_items_from_interactions(train_df, cold_ids)
    warm_val_df = mask_cold_items_from_interactions(val_df, cold_ids)

    # 2. Symmetric shared-manifold features with tag/author_id/music_id recovery (0 cold leakage)
    sym_feats, warm_svd_norm, active_warm, feat_diag = build_v14_symmetric_cold_features(
        train_df=train_df, items_df=items_df, raw_item_features=raw_item_features,
        cold_item_ids=cold_ids, video_basic_df=video_basic_df, static_video_cols=static_video_cols,
        collab_dim=16 if smoke else 24, tag_dim=12 if smoke else 16,
        max_content_dim=24 if smoke else 40, seed=seed,
    )
    assert feat_diag["cold_interactions_leaked"] == 0

    masked_dir = out_dir / "masked_data"
    masked_dir.mkdir(parents=True, exist_ok=True)
    items_df.to_csv(masked_dir / "items.csv", index=False)
    np.save(masked_dir / "item_features.npy", sym_feats.astype(np.float32))
    np.save(masked_dir / "user_features.npy", user_features.astype(np.float32))
    warm_train_df.to_csv(masked_dir / "train_interactions.csv", index=False)
    warm_val_df.to_csv(masked_dir / "val_interactions.csv", index=False)
    test_df.to_csv(masked_dir / "test_interactions.csv", index=False)
    rand_cal_df.to_csv(masked_dir / "rand_cal_interactions.csv", index=False)
    rand_ope_df.to_csv(masked_dir / "rand_ope_interactions.csv", index=False)

    top_k = int(cfg["genrec"].get("top_k", 10))
    target_ads = int(cfg["genrec"].get("target_ad_slots", 2))
    uw = cfg.get("simulator", {}).get("utility_weights")
    item_is_ad = items_df["is_ad"].to_numpy(dtype=np.int64)
    user_pool = sorted(set(test_df["user_id"].unique().tolist()).union(set(rand_ope_df["user_id"].unique().tolist())))
    eval_users = select_eval_users(user_pool, max_users=int(cfg["genrec"].get("max_eval_users", 64)), seed=seed)

    dm_gbdt = fit_histgbdt_crossfit_direct_model(
        rand_cal_df, user_features, sym_feats, item_is_ad, top_k=top_k, utility_weights=uw,
        n_folds=3 if smoke else 5, max_iter=25 if smoke else 80, seed=seed, source_split="rand_cal",
    )
    cold_ope_df = _subset_ope_cond_prop(rand_ope_df, cold_ids)
    p0_bisect = _run_p0_cold_bisection_baselines(
        sym_feats, items_df, rand_cal_df, cold_ope_df, cold_ids, warm_ids, eval_users,
        dm_gbdt, top_k, target_ads, uw, n_bootstrap, min_ess, seed,
    )

    # 3. Train LETTER symmetric contrastive 4L Sinkhorn RQ-VAE & check Fast-Gate #1 (raw_collision_rate < 5%)
    base_cfg = copy.deepcopy(cfg)
    base_cfg["paths"]["data_dir"] = str(masked_dir)
    base_cfg["paths"]["simulator_dir"] = str(out_dir / "masked_simulator")
    base_cfg["rqvae"]["input_dim"] = int(sym_feats.shape[1])
    base_cfg["rqvae"]["num_layers"] = 4

    sid_rq_dir = out_dir / "v14_letter_sid" / "rqvae"
    rq_stats = train_letter_rqvae_pipeline(
        base_cfg, symmetric_features=sym_feats, warm_collab_targets=warm_svd_norm,
        active_warm_mask=active_warm, cold_item_ids=cold_ids, output_dir=sid_rq_dir,
        lambda_cf=float(lambda_cf), lambda_div=float(lambda_div), cf_tau=0.20,
        sinkhorn_last_layer_only=bool(sinkhorn_last_layer_only), cf_warmup_frac=float(cf_warmup_frac),
    )
    raw_coll = float(rq_stats["raw_collision_rate"])
    coll_gate_passed = bool(raw_coll < float(max_collision_rate))

    # W2 fix: enforce pre-SFT collision gate in BOTH default & fast_gate_only modes unless skipped
    if (not coll_gate_passed) and (not skip_collision_gate):
        summary = {
            "version": "v1.4-track-b-plus", "mode": "smoke" if smoke else "kuairand",
            "seed": seed, "device": str(device), "fast_gate_only": bool(fast_gate_only),
            "early_stop_signal": "EARLY_STOPPED_COLLISION_GATE",
            "collision_gate": {
                "raw_collision_rate": raw_coll, "max_collision_rate": float(max_collision_rate),
                "v13_baseline_collision_rate": 0.2772, "passed": False,
            },
            "cold_split_meta": split_meta, "feature_diagnostics": feat_diag,
            "p0_bisection_baselines": p0_bisect, "rqvae_stats": rq_stats,
            "subsets": {}, "paired_sid_minus_random_id": {},
        }
        save_json(summary, out_dir / "v14_cold_sid_rootcause_summary.json")
        (out_dir / "v14_cold_sid_rootcause_report.md").write_text(
            f"# v1.4 Track B+ Cold-30% Report\n\n- Signal: **`EARLY_STOPPED_COLLISION_GATE`** "
            f"(raw_collision_rate=`{raw_coll:.4f}` >= `{max_collision_rate:.4f}`; skipped SFT).\n", encoding="utf-8",
        )
        return summary

    # 4. Train masked warm SFT for v14_letter_sid and random_id_ablation
    if not (Path(base_cfg["paths"]["simulator_dir"]) / "user_simulator.pt").exists():
        train_and_freeze_simulator(base_cfg)

    arm_models: Dict[str, Any] = {}
    for arm_name, is_rid in (("v14_letter_sid", False), ("random_id_ablation", True)):
        acfg = copy.deepcopy(base_cfg)
        rq_d = sid_rq_dir if not is_rid else (out_dir / arm_name / "rqvae")
        gen_d = out_dir / arm_name / "genrec"
        acfg["paths"]["rqvae_dir"], acfg["paths"]["genrec_dir"] = str(rq_d), str(gen_d)
        r_st = rq_stats if not is_rid else train_rqvae_pipeline(acfg, random_id_ablation=True, output_dir=rq_d)
        train_and_evaluate_sft(acfg)
        sid_p = load_json(rq_d / "semantic_ids.json")
        hist, fb_h, _, _ = build_user_feedback_histories(
            warm_train_df, sid_p["items"], max_history_items=int(cfg["data"].get("max_history_len", 16)),
            sampling_mode=str(cfg["genrec"].get("sft_sampling_mode", "click_only")),
            use_dual_feedback_tokens=bool(cfg["genrec"].get("use_dual_feedback_tokens", False)),
        )
        mdl = _load_decoder(acfg, int(sid_p["vocab_size"]), user_features, gen_d / "genrec_sft.pt", device)
        arm_models[arm_name] = {"cfg": acfg, "sid": sid_p, "model": mdl, "hist": hist, "fb": fb_h, "rq": r_st}

    # 5. Evaluate cold_30, warm_70, full_pool (with Trie renorm=True vs renorm=False ablation on cold_30)
    support_pool = np.sort(rand_ope_df["item_id"].unique().astype(np.int64))
    support_set, cold_set = set(support_pool.tolist()), set(cold_ids.tolist())
    warm_in_supp = np.array([iid for iid in warm_ids.tolist() if iid in support_set], dtype=np.int64)
    subset_defs = [
        ("cold_30", cold_ids, cold_ope_df, test_df[test_df["item_id"].isin(cold_set)].reset_index(drop=True)),
        ("warm_70", warm_in_supp, _subset_ope_cond_prop(rand_ope_df, warm_in_supp),
         test_df[test_df["item_id"].isin(set(warm_in_supp.tolist()))].reset_index(drop=True)),
        ("full_pool", support_pool, _subset_ope_cond_prop(rand_ope_df, support_pool),
         test_df[test_df["item_id"].isin(support_set)].reset_index(drop=True)),
    ]

    results_by_subset: Dict[str, Any] = {}
    paired_sid_vs_rid: Dict[str, Any] = {}
    trie_renorm_ablation: Dict[str, Any] = {"by_arm": {}}

    for sub_name, sub_items, sub_ope, sub_test in subset_defs:
        recs_sub: Dict[str, Dict[int, List[int]]] = {}
        eval_sub: Dict[str, Any] = {}
        for arm_name, pack in arm_models.items():
            trie = _build_subset_trie(pack["sid"], sub_items)
            # B4 fix: BOTH v14_letter_sid and random_id_ablation MUST use identical Trie renorm setting!
            use_renorm = bool(renormalize_masked_log_softmax)
            recs = _decode_trie(
                pack["model"], pack["cfg"], trie, int(pack["sid"]["tokens_per_item"]),
                eval_users, pack["hist"], pack["fb"], user_features, device,
                renormalize_masked_log_softmax=use_renorm,
                renorm_start_step=renorm_start_step, fine_temperature=fine_temperature,
            )
            recs_sub[arm_name] = recs
            ev = evaluate_policy_unbiased_ope(
                recs, sub_ope, test_df=sub_test, direct_model=dm_gbdt,
                top_k=top_k, utility_weights=uw, n_bootstrap=n_bootstrap, seed=seed, min_ess=min_ess,
            )
            eval_sub[arm_name] = {
                "ope": ev, "renormalize_masked_log_softmax": use_renorm,
                "rqvae_raw_collision_rate": float(pack["rq"].get("raw_collision_rate", 0.0)),
            }
            if sub_name == "cold_30":
                recs_alt = _decode_trie(
                    pack["model"], pack["cfg"], trie, int(pack["sid"]["tokens_per_item"]),
                    eval_users, pack["hist"], pack["fb"], user_features, device,
                    renormalize_masked_log_softmax=not use_renorm,
                    renorm_start_step=renorm_start_step, fine_temperature=fine_temperature,
                )
                recs_true, recs_false = (recs, recs_alt) if use_renorm else (recs_alt, recs)
                ev_t = ev if use_renorm else evaluate_policy_unbiased_ope(
                    recs_true, sub_ope, test_df=sub_test, direct_model=dm_gbdt,
                    top_k=top_k, utility_weights=uw, n_bootstrap=n_bootstrap, seed=seed, min_ess=min_ess,
                )
                ev_f = evaluate_policy_unbiased_ope(
                    recs_false, sub_ope, test_df=sub_test, direct_model=dm_gbdt,
                    top_k=top_k, utility_weights=uw, n_bootstrap=n_bootstrap, seed=seed, min_ess=min_ess,
                ) if use_renorm else ev
                p_ren = compute_paired_ope_comparison(
                    recs_true, recs_false, sub_ope, test_df=sub_test, direct_model=dm_gbdt,
                    top_k=top_k, utility_weights=uw, n_bootstrap=n_bootstrap, min_ess=min_ess, seed=seed,
                )
                ab_entry = {
                    "renorm_true_dr": float(ev_t["item_dr"]),
                    "renorm_false_dr": float(ev_f["item_dr"]),
                    "delta_dr_renorm_minus_unrenorm": float(p_ren["delta_item_dr"]),
                    "delta_dr_ci_95": p_ren["delta_item_dr_ci_95"],
                }
                trie_renorm_ablation["by_arm"][arm_name] = ab_entry
                if arm_name == "v14_letter_sid":
                    trie_renorm_ablation.update(ab_entry)

        paired_sid_vs_rid[sub_name] = compute_paired_ope_comparison(
            recs_sub["v14_letter_sid"], recs_sub["random_id_ablation"],
            sub_ope, test_df=sub_test, direct_model=dm_gbdt,
            top_k=top_k, utility_weights=uw, n_bootstrap=n_bootstrap, min_ess=min_ess, seed=seed,
        )
        results_by_subset[sub_name] = eval_sub

    cold_delta_dr = float(paired_sid_vs_rid["cold_30"]["delta_item_dr"])
    cold_seed_flipped_positive = bool(cold_delta_dr > 0.0)
    if not coll_gate_passed:
        early_stop_signal = "EARLY_STOPPED_COLLISION_GATE"
    elif not cold_seed_flipped_positive:
        early_stop_signal = "EARLY_STOPPED_COLD_SEED_NEGATIVE"
    else:
        early_stop_signal = "PASSED_COLD_FAST_GATE"

    summary = {
        "version": "v1.4-track-b-plus", "mode": "smoke" if smoke else "kuairand",
        "seed": seed, "device": str(device), "num_eval_users": int(len(eval_users)),
        "fast_gate_only": bool(fast_gate_only),
        "early_stop_signal": early_stop_signal,
        "collision_gate": {
            "raw_collision_rate": raw_coll, "max_collision_rate": float(max_collision_rate),
            "v13_baseline_collision_rate": 0.2772, "passed": coll_gate_passed,
        },
        "cold_seed_gate": {
            "cold_30_delta_dr": cold_delta_dr,
            "cold_30_delta_dr_ci_95": paired_sid_vs_rid["cold_30"]["delta_item_dr_ci_95"],
            "strict_dm_free_gain_passed": paired_sid_vs_rid["cold_30"]["strict_dm_free_gain_passed"],
            "flipped_positive": cold_seed_flipped_positive,
        },
        "cold_split_meta": split_meta,
        "feature_diagnostics": feat_diag,
        "p0_bisection_baselines": p0_bisect,
        "rqvae_stats": rq_stats,
        "trie_renorm_ablation": trie_renorm_ablation,
        "dm_provenance": dm_gbdt.provenance,
        "subsets": results_by_subset,
        "paired_sid_minus_random_id": paired_sid_vs_rid,
    }
    save_json(summary, out_dir / "v14_cold_sid_rootcause_summary.json")

    lines = [
        "# v1.4 Track B+: Cold-30% Root-Cause Fix & Fast-Gate Report",
        "",
        f"- Mode: `{summary['mode']}` | Seed: `{seed}` | Signal: **`{early_stop_signal}`**",
        f"- Collision Gate: `raw_collision_rate={raw_coll:.4f}` (target `< {max_collision_rate:.4f}`, v1.3 was `0.2772`, passed=`{coll_gate_passed}`)",
        f"- Features: `symmetric_input_dim={feat_diag['symmetric_input_dim']}`, `recovered={feat_diag['recovered_meta_cols']}`, `cold_interactions_leaked={feat_diag['cold_interactions_leaked']}`",
        f"- P0 Bisection: `uniform_random_cold={p0_bisect['uniform_random_cold_utility']:.4f}`, `content_gbdt_cold_dr={p0_bisect['content_gbdt_cold_dr']:.4f}`",
        f"- Trie Renorm Ablation (cold_30): `renorm_true_dr={trie_renorm_ablation.get('renorm_true_dr', 0.0):.4f}` vs `renorm_false_dr={trie_renorm_ablation.get('renorm_false_dr', 0.0):.4f}` (`Δ={trie_renorm_ablation.get('delta_dr_renorm_minus_unrenorm', 0.0):+.4f}`)",
        "",
        "| Subset | Arm | ESS | item_dr | item_snips | Real NDCG@10 | ΔDR (SID−RID) | DM-Free? |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for sub_name in ("cold_30", "warm_70", "full_pool"):
        p = paired_sid_vs_rid[sub_name]
        for arm_name in ("v14_letter_sid", "random_id_ablation"):
            ev = results_by_subset[sub_name][arm_name]["ope"]
            d_s = f"{p['delta_item_dr']:+.4f}" if arm_name == "v14_letter_sid" else "anchor"
            ok_s = ("Y" if p["strict_dm_free_gain_passed"] else "N") if arm_name == "v14_letter_sid" else "-"
            lines.append(
                f"| {sub_name} | {arm_name} | {ev['ess']:.1f} | {ev['item_dr']:.4f} | {ev['item_snips']:.4f} | "
                f"{ev['real_test']['ndcg_at_10']:.4f} | {d_s} | {ok_s} |"
            )
    (out_dir / "v14_cold_sid_rootcause_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v1.4 Track B+ Cold-30% Root-Cause Fix & Fast-Gate.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--fast-gate-only", action="store_true")
    parser.add_argument("--skip-collision-gate", action="store_true")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--cold-ratio", type=float, default=0.30)
    parser.add_argument("--max-collision-rate", type=float, default=0.05)
    parser.add_argument("--renorm-start-step", type=int, default=1)
    parser.add_argument("--fine-temperature", type=float, default=1.0)
    parser.add_argument("--lambda-cf", type=float, default=0.02)
    parser.add_argument("--lambda-div", type=float, default=0.002)
    parser.add_argument("--cf-warmup-frac", type=float, default=0.35)
    parser.add_argument("--n-bootstrap", type=int, default=200)
    parser.add_argument("--min-ess", type=float, default=20.0)
    args = parser.parse_args()

    cfg_path = args.config or ("configs/p1_smoke.yaml" if args.smoke else "configs/p1_kuairand_v11_4090.yaml")
    out_dir = Path(args.output_dir or ("artifacts/v14_cold_sid_smoke" if args.smoke else "artifacts/v14_cold_sid"))
    cfg = load_config(cfg_path)
    if args.seed is not None:
        cfg["seed"] = int(args.seed)
    if args.smoke:
        cfg = _prepare_smoke_cfg(cfg, out_dir)
    run_v14_cold_sid_suite(
        cfg=cfg, out_dir=out_dir, smoke=bool(args.smoke), fast_gate_only=bool(args.fast_gate_only),
        skip_collision_gate=bool(args.skip_collision_gate),
        cold_ratio=float(args.cold_ratio), max_collision_rate=float(args.max_collision_rate),
        renorm_start_step=int(args.renorm_start_step), fine_temperature=float(args.fine_temperature),
        lambda_cf=float(args.lambda_cf), lambda_div=float(args.lambda_div),
        cf_warmup_frac=float(args.cf_warmup_frac),
        n_bootstrap=int(args.n_bootstrap), min_ess=float(args.min_ess),
    )
    print((out_dir / "v14_cold_sid_rootcause_report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
