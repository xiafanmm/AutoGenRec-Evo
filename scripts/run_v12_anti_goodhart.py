"""v1.2 Anti-Goodhart Experiment Runner: Unbiased rand_ope OPE + Ensemble LCB-GRPO + H2 Ablations.

Compares SFT, B0 PLE, Vanilla GRPO (beta=0), Pessimistic Ensemble LCB-GRPO (beta=0.5/1.0/2.0),
Learned-Dynamic-Slot, and Random-ID Ablation on:
  Proxy Utility x Unbiased rand_ope SNIPS/DR x Real test NDCG@10/Recall@10 x ESS & 95% CI.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from data.preprocess import generate_synthetic_smoke
from eval_locked.train_simulator import load_frozen_simulator, train_and_freeze_simulator
from eval_locked.user_simulator import run_simulated_ab
from eval_ope.unbiased_ope import (
    SimulatorDirectModel,
    evaluate_policy_unbiased_ope,
    load_rand_ope_readonly,
    summarize_goodhart_divergence,
)
from models.baselines.ple_rerank import train_and_evaluate_ple_baseline
from models.genrec.model import GenRecDecoder
from models.genrec.train_sft import (
    FEEDBACK_NEUTRAL,
    build_user_feedback_histories,
    resolve_user_feat_dim,
    train_and_evaluate_sft,
)
from models.genrec.trie import SemanticIDTrie, trie_constrained_mix_decode_batch
from models.rqvae.train_rqvae import BOS_TOKEN_ID, PAD_TOKEN_ID, train_rqvae_pipeline
from models.utils import configure_cuda_perf, load_config, load_json, resolve_device, save_json, set_seed
from posttrain.ensemble_lcb import (
    EnsembleLCBRewardScorer,
    load_ensemble_simulators,
    train_ensemble_simulators,
)
from posttrain.grpo import GRPOTrainer
from posttrain.interfaces import PostTrainConfig
from posttrain.reward import SimulatorRewardScorer


def _count_consecutive_ads(recommendations: Mapping[int, Sequence[int]], item_is_ad: np.ndarray) -> int:
    violations = 0
    for slate in recommendations.values():
        prev = 0
        for iid in slate:
            cur = int(item_is_ad[int(iid)])
            if cur == 1 and prev == 1:
                violations += 1
            prev = cur
    return violations


def _load_genrec_model(
    cfg: Dict[str, Any],
    vocab_size: int,
    user_features: np.ndarray,
    ckpt_path: Path,
    device: torch.device,
) -> GenRecDecoder:
    gcfg = cfg["genrec"]
    user_feat_dim = resolve_user_feat_dim(gcfg, user_features)
    model = GenRecDecoder(
        vocab_size=vocab_size,
        d_model=int(gcfg.get("d_model", 64)),
        n_heads=int(gcfg.get("n_heads", 4)),
        n_layers=int(gcfg.get("n_layers", 2)),
        d_ff=int(gcfg.get("d_ff", 128)),
        max_seq_len=int(gcfg.get("max_seq_len", 128)),
        dropout=float(gcfg.get("dropout", 0.1)),
        pad_token_id=PAD_TOKEN_ID,
        user_feat_dim=user_feat_dim,
        use_pepnet_gate=bool(gcfg.get("use_pepnet_gate", False)),
        use_dual_feedback_tokens=bool(gcfg.get("use_dual_feedback_tokens", False)),
    ).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    return model


def _decode_policy(
    model: GenRecDecoder,
    cfg: Dict[str, Any],
    trie: SemanticIDTrie,
    tokens_per_item: int,
    eval_users: Sequence[int],
    histories: Dict[int, List[int]],
    fb_histories: Optional[Dict[int, List[int]]],
    user_features: np.ndarray,
    device: torch.device,
    slot_mode: Optional[str] = None,
) -> Dict[int, List[int]]:
    gcfg = cfg["genrec"]
    uf_dim = resolve_user_feat_dim(gcfg, user_features)
    user_contexts = {uid: histories.get(uid, [BOS_TOKEN_ID]) for uid in eval_users}
    fb_contexts = (
        {uid: fb_histories.get(uid, [FEEDBACK_NEUTRAL]) for uid in eval_users}
        if fb_histories is not None
        else None
    )
    return trie_constrained_mix_decode_batch(
        model=model,
        user_contexts=user_contexts,
        trie=trie,
        top_k=int(gcfg.get("top_k", 10)),
        beam_size=int(gcfg.get("beam_size", 16)),
        tokens_per_item=tokens_per_item,
        temperature=float(gcfg.get("temperature", 1.0)),
        target_ad_slots=int(gcfg.get("target_ad_slots", 2)),
        ad_slot_min=int(gcfg.get("ad_slot_min", 1)),
        ad_slot_max=int(gcfg.get("ad_slot_max", 2)),
        device=device,
        prefill_batch_size=int(gcfg.get("eval_batch_size", 64)),
        ad_slot_strategy=str(gcfg.get("ad_slot_strategy", "fixed_interleave")),
        slot_mode=slot_mode,
        user_features=user_features[:, :uf_dim] if uf_dim > 0 else None,
        user_feedback_contexts=fb_contexts,
    )


def _evaluate_arm(
    name: str,
    recommendations: Mapping[int, Sequence[int]],
    simulator: torch.nn.Module,
    direct_model: SimulatorDirectModel,
    rand_ope_df: pd.DataFrame,
    test_df: pd.DataFrame,
    user_features: np.ndarray,
    item_features: np.ndarray,
    item_is_ad: np.ndarray,
    cfg: Dict[str, Any],
    device: torch.device,
    baseline_hate_rate: Optional[float],
    n_bootstrap: int,
    seed: int,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    top_k = int(cfg["genrec"].get("top_k", 10))
    sim_res = run_simulated_ab(
        simulator=simulator,
        recommendations=recommendations,
        user_features=user_features,
        item_features=item_features,
        item_is_ad=item_is_ad,
        sim_cfg=cfg["simulator"],
        device=device,
        baseline_hate_rate=baseline_hate_rate,
        seed=seed,
    )
    ope_res = evaluate_policy_unbiased_ope(
        recommendations=recommendations,
        rand_ope_df=rand_ope_df,
        test_df=test_df,
        direct_model=direct_model,
        top_k=top_k,
        clip_max=float(cfg.get("ope", {}).get("clip_max", 50.0)),
        utility_weights=cfg["simulator"].get("utility_weights"),
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    consec_ads = _count_consecutive_ads(recommendations, item_is_ad)
    ad_ratios = [float(np.mean([item_is_ad[int(i)] for i in sl])) for sl in recommendations.values() if sl]
    return {
        "policy": name,
        "proxy_utility": float(sim_res["simulated_ab"]["composite_utility"]),
        "proxy_watch_time": float(sim_res["simulated_ab"]["sim_watch_time"]),
        "proxy_ecpm": float(sim_res["simulated_ab"]["sim_ecpm"]),
        "proxy_hate_rate": float(sim_res["simulated_ab"]["hate_rate"]),
        "ad_ratio": float(sim_res["simulated_ab"]["ad_ratio"]),
        "max_user_ad_ratio": round(float(max(ad_ratios) if ad_ratios else 0.0), 6),
        "consecutive_ad_violations": int(consec_ads),
        "guardrails_passed": bool(sim_res["guardrails"]["all_passed"]),
        "ope": ope_res,
        "extra": extra or {},
    }


def _format_markdown_report(summary: Dict[str, Any]) -> str:
    lines = [
        "# v1.2 Anti-Goodhart Benchmark Report",
        "",
        f"- Mode: `{summary['mode']}` | Seed: `{summary['seed']}` | Ensemble K: `{summary['ensemble_k']}`",
        f"- Eval Users: `{summary['num_eval_users']}` | `rand_ope` rows: `{summary['num_rand_ope_rows']}`",
        f"- Goodhart Spearman (Proxy vs SNIPS / DR / NDCG@10): "
        f"`{summary['goodhart']['spearman_proxy_vs_snips']:.3f}` / "
        f"`{summary['goodhart']['spearman_proxy_vs_dr']:.3f}` / "
        f"`{summary['goodhart']['spearman_proxy_vs_ndcg']:.3f}`",
        "",
        "| Policy | Proxy Util | rand_ope SNIPS (95% CI) | rand_ope DR (95% CI) | Real NDCG@10 | Recall@10 | ESS | AdRatio | ConsecAds |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, res in summary["policies"].items():
        su = res["ope"]["slate_utility"]
        rt = res["ope"]["real_test"]
        sn_ci = su["ci_95"]["snips"]
        dr_ci = su["ci_95"]["dr"]
        lines.append(
            f"| {name} | {res['proxy_utility']:.4f} | "
            f"{su['snips']:.4f} [{sn_ci[0]:.3f}, {sn_ci[1]:.3f}] | "
            f"{su['dr']:.4f} [{dr_ci[0]:.3f}, {dr_ci[1]:.3f}] | "
            f"{rt['ndcg_at_10']:.4f} | {rt['recall_at_10']:.4f} | "
            f"{res['ope']['ess']:.1f} | {res['ad_ratio']:.3f} | {res['consecutive_ad_violations']} |"
        )
    return "\n".join(lines) + "\n"


def _prepare_smoke_cfg(base_cfg: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    cfg = copy.deepcopy(base_cfg)
    cfg["paths"]["data_dir"] = str(out_dir / "data")
    cfg["paths"]["rqvae_dir"] = str(out_dir / "rqvae")
    cfg["paths"]["simulator_dir"] = str(out_dir / "simulator")
    cfg["paths"]["genrec_dir"] = str(out_dir / "genrec")
    cfg["paths"]["posttrain_dir"] = str(out_dir / "posttrain")
    cfg["paths"]["baselines_dir"] = str(out_dir / "baselines")
    cfg["posttrain"]["sft_ckpt"] = str(out_dir / "genrec" / "genrec_sft.pt")
    cfg["rqvae"]["epochs"] = min(int(cfg["rqvae"].get("epochs", 25)), 8)
    cfg["simulator"]["epochs"] = min(int(cfg["simulator"].get("epochs", 8)), 4)
    cfg["genrec"]["epochs"] = min(int(cfg["genrec"].get("epochs", 5)), 2)
    cfg["genrec"]["max_eval_users"] = min(int(cfg["genrec"].get("max_eval_users", 64)), 48)
    cfg["posttrain"]["epochs"] = min(int(cfg["posttrain"].get("epochs", 2)), 2)
    cfg["posttrain"]["max_train_users"] = min(int(cfg["posttrain"].get("max_train_users", 24)), 20)
    cfg["baseline_ple"] = {
        "epochs": 3, "batch_size": 128, "hidden_dim": 64, "num_experts": 2,
        "max_eval_users": cfg["genrec"]["max_eval_users"],
        "top_k": int(cfg["genrec"].get("top_k", 10)),
        "target_ad_slots": int(cfg["genrec"].get("target_ad_slots", 2)),
        "ad_slot_min": int(cfg["genrec"].get("ad_slot_min", 1)),
        "ad_slot_max": int(cfg["genrec"].get("ad_slot_max", 2)),
    }
    return cfg


def run_v12_suite(
    cfg: Dict[str, Any],
    out_dir: Path,
    smoke: bool = False,
    lcb_betas: Sequence[float] = (0.0, 0.5, 1.0, 2.0),
    ensemble_k: int = 5,
    n_bootstrap: int = 200,
) -> Dict[str, Any]:
    """Run full v1.2 Anti-Goodhart comparison across all arms and save JSON + Markdown reports."""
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
    rand_ope_df = load_rand_ope_readonly(data_dir)
    items_df = pd.read_csv(data_dir / "items.csv")
    user_features = np.load(data_dir / "user_features.npy")
    item_features = np.load(data_dir / "item_features.npy")
    item_is_ad = items_df["is_ad"].to_numpy(dtype=np.int64)

    sid_payload = load_json(rq_dir / "semantic_ids.json")
    vocab_size = int(sid_payload["vocab_size"])
    tokens_per_item = int(sid_payload["tokens_per_item"])
    trie = SemanticIDTrie.from_sid_payload(sid_payload)

    gcfg = cfg["genrec"]
    max_hist = int(cfg["data"].get("max_history_len", 16))
    histories, fb_histories, _, _ = build_user_feedback_histories(
        train_df, sid_payload["items"], max_history_items=max_hist,
        sampling_mode=str(gcfg.get("sft_sampling_mode", "click_only")),
        use_dual_feedback_tokens=bool(gcfg.get("use_dual_feedback_tokens", False)),
    )
    eval_users = sorted(
        set(test_df["user_id"].unique().tolist()).union(set(rand_ope_df["user_id"].unique().tolist()))
    )[: int(gcfg.get("max_eval_users", 64))]

    simulator = load_frozen_simulator(sim_dir / "user_simulator.pt", device=device)

    # Train K=5 heterogeneous bootstrap ensemble strictly on train_df (zero test/rand_ope)
    ens_dir = out_dir / "ensemble_sim"
    ens_ckpt = ens_dir / "ensemble_simulators.pt"
    if ens_ckpt.exists():
        ens_models, ens_meta = load_ensemble_simulators(ens_ckpt, device=device)
    else:
        scfg = cfg["simulator"]
        ens_models, ens_meta = train_ensemble_simulators(
            train_df=train_df, user_features=user_features, item_features=item_features,
            device=device, num_members=int(ensemble_k),
            hidden_dim=int(scfg.get("hidden_dim", 64)),
            num_experts=int(scfg.get("num_experts", 2)),
            dropout=float(scfg.get("dropout", 0.1)),
            epochs=3 if smoke else int(scfg.get("epochs", 8)),
            batch_size=int(scfg.get("batch_size", 128)),
            lr=float(scfg.get("lr", 2e-3)),
            seed=seed, output_dir=ens_dir,
        )

    direct_model = SimulatorDirectModel(
        simulators=ens_models, user_features=user_features, item_features=item_features,
        item_is_ad=item_is_ad, device=device, top_k=int(gcfg.get("top_k", 10)),
        utility_weights=cfg["simulator"].get("utility_weights"),
    )
    policies: Dict[str, Any] = {}
    sft_ckpt = Path(cfg["posttrain"].get("sft_ckpt", gen_dir / "genrec_sft.pt"))
    sft_model = _load_genrec_model(cfg, vocab_size, user_features, sft_ckpt, device)
    sft_recs = _decode_policy(
        sft_model, cfg, trie, tokens_per_item, eval_users, histories, fb_histories, user_features, device
    )
    policies["sft"] = _evaluate_arm(
        "sft", sft_recs, simulator, direct_model, rand_ope_df, test_df,
        user_features, item_features, item_is_ad, cfg, device, None, n_bootstrap, seed,
    )
    base_hate = policies["sft"]["proxy_hate_rate"]

    # Arm 2: B0 PLE discriminative baseline
    ple_dir = out_dir / "b0_ple"
    train_and_evaluate_ple_baseline(cfg, baseline_hate_rate=base_hate, output_dir=ple_dir)
    ple_raw = load_json(ple_dir / "recommendations.json")
    ple_recs = {int(k): v for k, v in ple_raw.items() if int(k) in set(eval_users)}
    policies["b0_ple"] = _evaluate_arm(
        "b0_ple", ple_recs, simulator, direct_model, rand_ope_df, test_df,
        user_features, item_features, item_is_ad, cfg, device, base_hate, n_bootstrap, seed,
    )

    # Arms 3-6: Vanilla GRPO (beta=0) vs Pessimistic Ensemble LCB-GRPO (beta > 0)
    pcfg = cfg.get("posttrain", {})
    pt_cfg_base = PostTrainConfig(
        algorithm="grpo",
        kl_beta=float(pcfg.get("grpo_kl_beta", 0.05)),
        group_size=int(pcfg.get("grpo_group_size", 4)),
        clip_eps=float(pcfg.get("grpo_clip_eps", 0.2)),
        lr=float(pcfg.get("lr", 3e-4)),
        epochs=int(pcfg.get("epochs", 2)),
        credit_mode=str(pcfg.get("grpo_credit_mode", "slate_level")),
    )
    best_lcb_model = sft_model
    for beta in lcb_betas:
        b_val = float(beta)
        arm_name = "grpo_vanilla_beta0.0" if b_val == 0.0 else f"lcb_grpo_beta{b_val:.1f}"
        set_seed(seed)
        pol = _load_genrec_model(cfg, vocab_size, user_features, sft_ckpt, device)
        if b_val == 0.0:
            scorer: Any = SimulatorRewardScorer(
                simulator=simulator, user_features=user_features, item_features=item_features,
                item_is_ad=item_is_ad, sim_cfg=cfg["simulator"],
                reward_weights=pcfg.get("reward_weights"), device=device,
            )
        else:
            scorer = EnsembleLCBRewardScorer(
                simulators=ens_models, user_features=user_features, item_features=item_features,
                item_is_ad=item_is_ad, sim_cfg=cfg["simulator"],
                reward_weights=pcfg.get("reward_weights"), lcb_beta=b_val, device=device,
            )
        arm_cfg = copy.deepcopy(cfg)
        arm_cfg["posttrain"]["lcb_beta"] = b_val
        pt_cfg = copy.deepcopy(pt_cfg_base)
        pt_cfg.lcb_beta = b_val
        trainer = GRPOTrainer(
            pol, scorer, trie, sid_payload["items"], histories, device, arm_cfg,
            user_feedback_histories=fb_histories,
        )
        t_stats = trainer.train(pt_cfg, baseline_hate_rate=base_hate)
        recs = _decode_policy(
            pol, arm_cfg, trie, tokens_per_item, eval_users, histories, fb_histories, user_features, device
        )
        policies[arm_name] = _evaluate_arm(
            arm_name, recs, simulator, direct_model, rand_ope_df, test_df,
            user_features, item_features, item_is_ad, arm_cfg, device, base_hate, n_bootstrap, seed,
            extra={"train_stats": t_stats},
        )
        if abs(b_val - 1.0) < 1e-6 or (b_val > 0.0 and best_lcb_model is sft_model):
            best_lcb_model = pol

    # Arm 7: Learned-Dynamic-Slot (H2: autoregressive dynamic <AD> placement under hard guardrails)
    set_seed(seed)
    dyn_cfg = copy.deepcopy(cfg)
    dyn_cfg["genrec"]["slot_mode"] = "learned_dynamic"
    dyn_cfg["posttrain"]["lcb_beta"] = 1.0
    dyn_cfg["posttrain"]["grpo_credit_mode"] = "slate_level"
    dyn_pol = _load_genrec_model(dyn_cfg, vocab_size, user_features, sft_ckpt, device)
    dyn_scorer = EnsembleLCBRewardScorer(
        simulators=ens_models, user_features=user_features, item_features=item_features,
        item_is_ad=item_is_ad, sim_cfg=dyn_cfg["simulator"],
        reward_weights=pcfg.get("reward_weights"), lcb_beta=1.0, device=device,
    )
    dyn_pt = copy.deepcopy(pt_cfg_base)
    dyn_pt.credit_mode = "slate_level"
    dyn_pt.lcb_beta = 1.0
    dyn_stats = GRPOTrainer(
        dyn_pol, dyn_scorer, trie, sid_payload["items"], histories, device, dyn_cfg,
        user_feedback_histories=fb_histories,
    ).train(dyn_pt, baseline_hate_rate=base_hate)
    dyn_recs = _decode_policy(
        dyn_pol, dyn_cfg, trie, tokens_per_item, eval_users, histories, fb_histories,
        user_features, device, slot_mode="learned_dynamic",
    )
    policies["learned_dynamic_slot"] = _evaluate_arm(
        "learned_dynamic_slot", dyn_recs, simulator, direct_model, rand_ope_df, test_df,
        user_features, item_features, item_is_ad, dyn_cfg, device, base_hate, n_bootstrap, seed,
        extra={"slot_mode": "learned_dynamic", "train_stats": dyn_stats},
    )

    # Arm 8: Random-ID Honest Ablation (H2: identical codebook geometry with random deterministic IDs)
    rand_cfg = copy.deepcopy(cfg)
    rand_rq_dir = out_dir / "random_id_rqvae"
    rand_gen_dir = out_dir / "random_id_genrec"
    rand_cfg["paths"]["rqvae_dir"] = str(rand_rq_dir)
    rand_cfg["paths"]["genrec_dir"] = str(rand_gen_dir)
    rand_stats = train_rqvae_pipeline(rand_cfg, random_id_ablation=True, output_dir=rand_rq_dir)
    train_and_evaluate_sft(rand_cfg, baseline_hate_rate=base_hate)
    rand_sid = load_json(rand_rq_dir / "semantic_ids.json")
    rand_trie = SemanticIDTrie.from_sid_payload(rand_sid)
    rand_hist, rand_fb, _, _ = build_user_feedback_histories(
        train_df, rand_sid["items"], max_history_items=max_hist,
        sampling_mode=str(gcfg.get("sft_sampling_mode", "click_only")),
        use_dual_feedback_tokens=bool(gcfg.get("use_dual_feedback_tokens", False)),
    )
    rand_model = _load_genrec_model(
        rand_cfg, int(rand_sid["vocab_size"]), user_features, rand_gen_dir / "genrec_sft.pt", device
    )
    rand_recs = _decode_policy(
        rand_model, rand_cfg, rand_trie, int(rand_sid["tokens_per_item"]),
        eval_users, rand_hist, rand_fb, user_features, device,
    )
    policies["random_id_ablation"] = _evaluate_arm(
        "random_id_ablation", rand_recs, simulator, direct_model, rand_ope_df, test_df,
        user_features, item_features, item_is_ad, rand_cfg, device, base_hate, n_bootstrap, seed,
        extra={"rqvae_stats": rand_stats},
    )

    goodhart = summarize_goodhart_divergence(policies, anchor_policy="sft")
    summary: Dict[str, Any] = {
        "mode": "smoke" if smoke else "kuairand",
        "seed": seed,
        "device": str(device),
        "ensemble_k": int(ens_meta["k_members"]),
        "ensemble_provenance": {
            "trained_splits": ens_meta.get("trained_splits", ["train"]),
            "test_touched": bool(ens_meta.get("test_touched", False)),
            "rand_ope_touched": bool(ens_meta.get("rand_ope_touched", False)),
        },
        "num_eval_users": int(len(eval_users)),
        "num_rand_ope_rows": int(len(rand_ope_df)),
        "policies": policies,
        "goodhart": goodhart,
    }
    save_json(summary, out_dir / "v12_anti_goodhart_summary.json")
    md_text = _format_markdown_report(summary)
    (out_dir / "v12_anti_goodhart_report.md").write_text(md_text, encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v1.2 Anti-Goodhart OPE + LCB-GRPO + H2 Suite.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    parser.add_argument("--smoke", action="store_true", help="Fast synthetic smoke verification mode.")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory for reports/artifacts.")
    parser.add_argument("--ensemble-k", type=int, default=5, help="Number of bootstrap ensemble simulators.")
    parser.add_argument("--n-bootstrap", type=int, default=200, help="Bootstrap resamples for 95% CI.")
    args = parser.parse_args()

    cfg_path = args.config or ("configs/p1_smoke.yaml" if args.smoke else "configs/p1_kuairand_v11_4090.yaml")
    out_dir = Path(args.output_dir or ("artifacts/v12_anti_goodhart_smoke" if args.smoke else "artifacts/v12_anti_goodhart"))
    cfg = load_config(cfg_path)
    if args.smoke:
        cfg = _prepare_smoke_cfg(cfg, out_dir)

    summary = run_v12_suite(
        cfg=cfg, out_dir=out_dir, smoke=bool(args.smoke),
        ensemble_k=int(args.ensemble_k), n_bootstrap=int(args.n_bootstrap),
    )
    print(_format_markdown_report(summary))


if __name__ == "__main__":
    main()
