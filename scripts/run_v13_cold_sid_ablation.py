"""v1.3 Main Battle B: Feature Depollution + 30% Controlled Cold-Start Item Masking Phase-Transition.

Compares on identical masked `train_df_warm` (0 interactions for 30% cold items) and untouched `rand_ope`:
  1. `depolluted_4l_sinkhorn_sid`: Depolluted features (0 zero-pad cols, non-Euclidean discrete IDs,
     warm-only TruncatedSVD collab spectrum + Ridge-aligned cold projection) + 4L Sinkhorn RQ-VAE + SFT.
  2. `random_id_ablation`: Identical 4L codebook geometry random hash IDs + SFT.

Evaluates BOTH on Cold 30% subset (conditional propensity 1/|C|), Warm 70% subset (1/|W|), and Full Pool
with 5-Fold Cross-Fit HistGBDT DR, SNIPS, Real test NDCG@10/Recall@10, and Paired Cluster-Bootstrap 95% CI.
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
from models.genrec.trie import SemanticIDTrie, trie_constrained_mix_decode_batch
from models.rqvae.depollute_features import (
    build_depolluted_collab_content_features,
    mask_cold_items_from_interactions,
    select_cold_start_items,
)
from models.rqvae.train_rqvae import BOS_TOKEN_ID, PAD_TOKEN_ID, train_rqvae_pipeline
from models.utils import configure_cuda_perf, load_config, load_json, resolve_device, save_json, set_seed


def _build_subset_trie(sid_payload: Mapping[str, Any], allowed_item_ids: Sequence[int] | np.ndarray) -> SemanticIDTrie:
    allowed = {int(x) for x in np.asarray(allowed_item_ids, dtype=np.int64).tolist()}
    trie = SemanticIDTrie()
    for rec in sid_payload["items"].values():
        iid = int(rec["item_id"])
        if iid in allowed:
            trie.insert(rec["token_ids"], iid)
    return trie


def _subset_rand_ope_with_conditional_propensity(
    rand_ope_df: pd.DataFrame, subset_item_ids: np.ndarray
) -> pd.DataFrame:
    """Filter `rand_ope` to subset S and set exact conditional random propensity p(i | i in S) = 1 / |S|."""
    sub_set = {int(x) for x in subset_item_ids.tolist()}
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


def _decode_with_trie(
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
    cfg["paths"]["data_dir"] = str(out_dir / "orig_data")
    cfg["paths"]["simulator_dir"] = str(out_dir / "simulator")
    cfg["rqvae"]["epochs"] = min(int(cfg["rqvae"].get("epochs", 25)), 6)
    cfg["simulator"]["epochs"] = min(int(cfg["simulator"].get("epochs", 8)), 3)
    cfg["genrec"]["epochs"] = min(int(cfg["genrec"].get("epochs", 5)), 2)
    cfg["genrec"]["max_eval_users"] = min(int(cfg["genrec"].get("max_eval_users", 64)), 48)
    return cfg


def run_v13_cold_sid_suite(
    cfg: Dict[str, Any],
    out_dir: Path,
    smoke: bool = False,
    cold_ratio: float = 0.30,
    n_bootstrap: int = 200,
    min_ess: float = 20.0,
) -> Dict[str, Any]:
    """Run v1.3 Main Battle B: Depolluted 4L Sinkhorn SID vs Random-ID under 30% Cold-Start Masking."""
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
    meta_orig = load_json(meta_path) if meta_path.exists() else {}
    static_video_cols = meta_orig.get("static_video_cols") or None

    video_basic_df: Optional[pd.DataFrame] = None
    raw_dir_str = cfg.get("paths", {}).get("raw_data_dir")
    if raw_dir_str and Path(raw_dir_str).exists():
        vfiles = sorted(Path(raw_dir_str).glob("video_features_basic*.csv"))
        if vfiles:
            video_basic_df = pd.read_csv(vfiles[0])

    # 1. Stratified 30% cold-start item split inside the random exposure pool
    cold_ids, warm_ids, split_meta = select_cold_start_items(
        items_df, rand_ope_df, cold_ratio=cold_ratio, seed=seed
    )
    warm_train_df = mask_cold_items_from_interactions(train_df, cold_ids)
    warm_val_df = mask_cold_items_from_interactions(val_df, cold_ids)

    # 2. Build zero-leakage depolluted collaborative + content features
    depolluted_feats, depollute_diag = build_depolluted_collab_content_features(
        train_df=train_df, items_df=items_df, raw_item_features=raw_item_features,
        cold_item_ids=cold_ids, video_basic_df=video_basic_df, static_video_cols=static_video_cols,
        collab_dim=16 if smoke else 24, max_content_dim=12 if smoke else 16, seed=seed,
    )

    # 3. Materialize isolated masked workspace so SFT & RQ-VAE strictly see masked train_df & depolluted feats
    masked_data_dir = out_dir / "masked_data"
    masked_data_dir.mkdir(parents=True, exist_ok=True)
    items_df.to_csv(masked_data_dir / "items.csv", index=False)
    np.save(masked_data_dir / "item_features.npy", depolluted_feats.astype(np.float32))
    np.save(masked_data_dir / "user_features.npy", user_features.astype(np.float32))
    warm_train_df.to_csv(masked_data_dir / "train_interactions.csv", index=False)
    warm_val_df.to_csv(masked_data_dir / "val_interactions.csv", index=False)
    test_df.to_csv(masked_data_dir / "test_interactions.csv", index=False)
    rand_cal_df.to_csv(masked_data_dir / "rand_cal_interactions.csv", index=False)
    rand_ope_df.to_csv(masked_data_dir / "rand_ope_interactions.csv", index=False)

    # Ensure frozen simulator matches depolluted feature dim (only needed by train_and_evaluate_sft hook)
    sim_dir = out_dir / "masked_simulator"
    base_masked_cfg = copy.deepcopy(cfg)
    base_masked_cfg["paths"]["data_dir"] = str(masked_data_dir)
    base_masked_cfg["paths"]["simulator_dir"] = str(sim_dir)
    base_masked_cfg["rqvae"]["input_dim"] = int(depolluted_feats.shape[1])
    base_masked_cfg["rqvae"]["num_layers"] = 4
    base_masked_cfg["rqvae"]["use_sinkhorn"] = True
    base_masked_cfg["rqvae"]["sinkhorn_last_layer_only"] = False
    if not (sim_dir / "user_simulator.pt").exists():
        train_and_freeze_simulator(base_masked_cfg)

    # 4. Train Arm 1 (Depolluted 4L Sinkhorn SID) & Arm 2 (4L Random-ID) on exact same masked warm train_df
    arm_specs = [
        ("depolluted_4l_sinkhorn_sid", False),
        ("random_id_ablation", True),
    ]
    arm_models: Dict[str, Any] = {}
    for arm_name, is_rand_id in arm_specs:
        arm_cfg = copy.deepcopy(base_masked_cfg)
        rq_dir, gen_dir = out_dir / arm_name / "rqvae", out_dir / arm_name / "genrec"
        arm_cfg["paths"]["rqvae_dir"], arm_cfg["paths"]["genrec_dir"] = str(rq_dir), str(gen_dir)
        rq_stats = train_rqvae_pipeline(arm_cfg, random_id_ablation=is_rand_id, output_dir=rq_dir)
        train_and_evaluate_sft(arm_cfg)
        sid_p = load_json(rq_dir / "semantic_ids.json")
        hist, fb_hist, _, _ = build_user_feedback_histories(
            warm_train_df, sid_p["items"], max_history_items=int(cfg["data"].get("max_history_len", 16)),
            sampling_mode=str(cfg["genrec"].get("sft_sampling_mode", "click_only")),
            use_dual_feedback_tokens=bool(cfg["genrec"].get("use_dual_feedback_tokens", False)),
        )
        mdl = _load_decoder(arm_cfg, int(sid_p["vocab_size"]), user_features, gen_dir / "genrec_sft.pt", device)
        arm_models[arm_name] = {
            "cfg": arm_cfg, "sid": sid_p, "model": mdl, "hist": hist, "fb": fb_hist, "rq_stats": rq_stats
        }

    # 5. Evaluate BOTH arms on Cold 30%, Warm 70%, and Full Pool using Cross-Fit HistGBDT DR (strictly rand_cal)
    top_k = int(cfg["genrec"].get("top_k", 10))
    uw = cfg.get("simulator", {}).get("utility_weights")
    item_is_ad = items_df["is_ad"].to_numpy(dtype=np.int64)
    user_pool = sorted(set(test_df["user_id"].unique().tolist()).union(set(rand_ope_df["user_id"].unique().tolist())))
    eval_users = select_eval_users(user_pool, max_users=int(cfg["genrec"].get("max_eval_users", 64)), seed=seed)

    dm_histgbdt = fit_histgbdt_crossfit_direct_model(
        rand_cal_df, user_features, depolluted_feats, item_is_ad, top_k=top_k, utility_weights=uw,
        n_folds=3 if smoke else 5, max_iter=25 if smoke else 80, seed=seed, source_split="rand_cal",
    )

    # W5: Restrict warm_70 & full_pool denominators and Tries to the positive rand_ope support pool P (1/|W∩P|, 1/|P|)
    support_pool = np.sort(rand_ope_df["item_id"].unique().astype(np.int64))
    support_set = set(support_pool.tolist())
    cold_set = set(cold_ids.tolist())
    warm_in_support = np.array([iid for iid in warm_ids.tolist() if iid in support_set], dtype=np.int64)
    warm_support_set = set(warm_in_support.tolist())
    subset_defs = [
        ("cold_30", cold_ids, _subset_rand_ope_with_conditional_propensity(rand_ope_df, cold_ids),
         test_df[test_df["item_id"].isin(cold_set)].reset_index(drop=True)),
        ("warm_70", warm_in_support, _subset_rand_ope_with_conditional_propensity(rand_ope_df, warm_in_support),
         test_df[test_df["item_id"].isin(warm_support_set)].reset_index(drop=True)),
        ("full_pool", support_pool, _subset_rand_ope_with_conditional_propensity(rand_ope_df, support_pool),
         test_df[test_df["item_id"].isin(support_set)].reset_index(drop=True)),
    ]

    results_by_subset: Dict[str, Any] = {}
    paired_sid_vs_rid: Dict[str, Any] = {}
    for sub_name, sub_items, sub_ope_df, sub_test_df in subset_defs:
        recs_sub: Dict[str, Dict[int, List[int]]] = {}
        eval_sub: Dict[str, Any] = {}
        for arm_name, pack in arm_models.items():
            trie = _build_subset_trie(pack["sid"], sub_items)
            recs = _decode_with_trie(
                pack["model"], pack["cfg"], trie, int(pack["sid"]["tokens_per_item"]),
                eval_users, pack["hist"], pack["fb"], user_features, device,
            )
            recs_sub[arm_name] = recs
            ope_ev = evaluate_policy_unbiased_ope(
                recs, sub_ope_df, test_df=sub_test_df, direct_model=dm_histgbdt,
                top_k=top_k, utility_weights=uw, n_bootstrap=n_bootstrap, seed=seed, min_ess=min_ess,
            )
            cold_hits_in_recs = float(np.mean([1.0 if iid in cold_set else 0.0 for sl in recs.values() for iid in sl]))
            eval_sub[arm_name] = {
                "ope": ope_ev,
                "cold_item_share_in_slates": round(cold_hits_in_recs, 6),
                "rqvae_raw_collision_rate": float(pack["rq_stats"].get("raw_collision_rate", 0.0)),
            }
        paired_sid_vs_rid[sub_name] = compute_paired_ope_comparison(
            recs_sub["depolluted_4l_sinkhorn_sid"], recs_sub["random_id_ablation"],
            sub_ope_df, test_df=sub_test_df, direct_model=dm_histgbdt,
            top_k=top_k, utility_weights=uw, n_bootstrap=n_bootstrap, min_ess=min_ess, seed=seed,
        )
        results_by_subset[sub_name] = eval_sub

    summary = {
        "mode": "smoke" if smoke else "kuairand",
        "seed": seed,
        "device": str(device),
        "num_eval_users": int(len(eval_users)),
        "cold_split_meta": split_meta,
        "depollute_diagnostics": depollute_diag,
        "dm_provenance": dm_histgbdt.provenance,
        "subsets": results_by_subset,
        "paired_sid_minus_random_id": paired_sid_vs_rid,
    }
    save_json(summary, out_dir / "v13_cold_sid_summary.json")

    lines = [
        "# v1.3 Main Battle B: Depolluted 4L Sinkhorn SID vs Random-ID (30% Cold-Start Masking)",
        "",
        f"- Mode: `{summary['mode']}` | Cold Items: `{split_meta['num_cold_items']}/{split_meta['pool_size']}` "
        f"(cold AD=`{split_meta['cold_ad_items']}`, cold ORG=`{split_meta['cold_org_items']}`)",
        f"- Feature Depollution: raw_dim=`{depollute_diag['raw_input_dim']}` (removed `{depollute_diag['raw_zero_or_const_cols_removed']}` zero/const cols) "
        f"-> fused_dim=`{depollute_diag['fused_depolluted_dim']}` (cold_leaked=`{depollute_diag['cold_interactions_leaked']}`)",
        "",
        "| Subset | Arm | ESS | item_snips (95% CI) | item_dr (95% CI) | Real NDCG@10 | ΔDR (SID−RID, 95% CI) | ΔNDCG (SID−RID) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for sub_name in ("cold_30", "warm_70", "full_pool"):
        p = paired_sid_vs_rid[sub_name]
        for arm_name in ("depolluted_4l_sinkhorn_sid", "random_id_ablation"):
            ev = results_by_subset[sub_name][arm_name]["ope"]
            sn_ci, dr_ci = ev["item_utility"]["ci_95"]["snips"], ev["item_utility"]["ci_95"]["dr"]
            delta_s = (
                f"{p['delta_item_dr']:+.4f} [{p['delta_item_dr_ci_95'][0]:+.3f}, {p['delta_item_dr_ci_95'][1]:+.3f}]"
                if arm_name == "depolluted_4l_sinkhorn_sid" else "anchor"
            )
            dn_s = f"{p['delta_ndcg_at_10']:+.4f}" if arm_name == "depolluted_4l_sinkhorn_sid" else "anchor"
            lines.append(
                f"| {sub_name} | {arm_name} | {ev['ess']:.1f} | {ev['item_snips']:.4f} [{sn_ci[0]:.3f}, {sn_ci[1]:.3f}] | "
                f"{ev['item_dr']:.4f} [{dr_ci[0]:.3f}, {dr_ci[1]:.3f}] | {ev['real_test']['ndcg_at_10']:.4f} | {delta_s} | {dn_s} |"
            )
    (out_dir / "v13_cold_sid_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v1.3 Main Battle B (30% Cold-Start Depolluted SID Ablation).")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--cold-ratio", type=float, default=0.30)
    parser.add_argument("--n-bootstrap", type=int, default=200)
    parser.add_argument("--min-ess", type=float, default=20.0)
    args = parser.parse_args()

    cfg_path = args.config or ("configs/p1_smoke.yaml" if args.smoke else "configs/p1_kuairand_v11_4090.yaml")
    out_dir = Path(args.output_dir or ("artifacts/v13_cold_sid_smoke" if args.smoke else "artifacts/v13_cold_sid"))
    cfg = load_config(cfg_path)
    if args.smoke:
        cfg = _prepare_smoke_cfg(cfg, out_dir)
    run_v13_cold_sid_suite(
        cfg=cfg, out_dir=out_dir, smoke=bool(args.smoke),
        cold_ratio=float(args.cold_ratio), n_bootstrap=int(args.n_bootstrap), min_ess=float(args.min_ess),
    )
    print((out_dir / "v13_cold_sid_report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
