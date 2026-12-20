"""Unified P1 Post-Training CLI entrypoint supporting --method dpo|grpo + locked evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import torch

from eval_locked.metrics import build_metrics_report, compute_offline_metrics
from eval_locked.train_simulator import load_frozen_simulator
from eval_locked.user_simulator import run_simulated_ab
from models.genrec.model import GenRecDecoder
from models.genrec.train_sft import (
    FEEDBACK_NEUTRAL,
    build_user_feedback_histories,
    resolve_user_feat_dim,
    train_and_evaluate_sft,
)
from models.genrec.trie import SemanticIDTrie, trie_constrained_mix_decode_batch
from models.rqvae.train_rqvae import BOS_TOKEN_ID, PAD_TOKEN_ID
from models.utils import configure_cuda_perf, load_config, load_json, resolve_device, save_json, set_seed
from posttrain.dpo import DPOTrainer
from posttrain.ensemble_lcb import (
    EnsembleLCBRewardScorer,
    load_ensemble_simulators,
    train_ensemble_simulators,
)
from posttrain.grpo import GRPOTrainer
from posttrain.interfaces import PostTrainConfig
from posttrain.reward import SimulatorRewardScorer


def run_posttrain(
    cfg: Dict[str, Any],
    method: str | None = None,
    baseline_hate_rate: float | None = None,
    output_dir: Path | None = None,
) -> Dict[str, Any]:
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    device = resolve_device(cfg.get("device", "auto"))
    configure_cuda_perf(device)

    pcfg = cfg.get("posttrain", {})
    algo = (method or pcfg.get("method", "grpo")).lower()
    if algo not in ("dpo", "grpo"):
        raise ValueError(f"Unsupported post-training method: {algo} (expected 'dpo' or 'grpo')")

    data_dir = Path(cfg["paths"]["data_dir"])
    rq_dir = Path(cfg["paths"]["rqvae_dir"])
    sim_dir = Path(cfg["paths"]["simulator_dir"])
    out_dir = Path(output_dir or (Path(cfg["paths"].get("posttrain_dir", "artifacts/posttrain")) / algo))
    out_dir.mkdir(parents=True, exist_ok=True)

    # Ensure SFT checkpoint exists
    sft_ckpt = Path(pcfg.get("sft_ckpt", Path(cfg["paths"]["genrec_dir"]) / "genrec_sft.pt"))
    if not sft_ckpt.exists():
        train_and_evaluate_sft(cfg=cfg, baseline_hate_rate=baseline_hate_rate)

    sid_payload = load_json(rq_dir / "semantic_ids.json")
    vocab_size = int(sid_payload["vocab_size"])
    tokens_per_item = int(sid_payload["tokens_per_item"])
    trie = SemanticIDTrie.from_sid_payload(sid_payload)

    train_df = pd.read_csv(data_dir / "train_interactions.csv")
    test_df = pd.read_csv(data_dir / "test_interactions.csv")
    rand_ope_path = data_dir / "rand_ope_interactions.csv"
    rand_df = (
        pd.read_csv(rand_ope_path)
        if rand_ope_path.exists()
        else pd.read_csv(data_dir / "rand_eval_interactions.csv")
    )
    items_df = pd.read_csv(data_dir / "items.csv")
    user_features = np.load(data_dir / "user_features.npy")
    item_features = np.load(data_dir / "item_features.npy")
    item_is_ad = items_df["is_ad"].to_numpy(dtype=np.int64)

    gcfg = cfg["genrec"]
    max_hist_items = int(cfg["data"].get("max_history_len", 16))
    sampling_mode = str(gcfg.get("sft_sampling_mode", "click_only"))
    use_dual_fb = bool(gcfg.get("use_dual_feedback_tokens", False))
    histories, fb_histories, _, _ = build_user_feedback_histories(
        train_df,
        sid_payload["items"],
        max_history_items=max_hist_items,
        sampling_mode=sampling_mode,
        use_dual_feedback_tokens=use_dual_fb,
        use_d2q_deconfound=False,
    )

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
    model.load_state_dict(torch.load(sft_ckpt, map_location=device, weights_only=True))

    simulator = load_frozen_simulator(sim_dir / "user_simulator.pt", device=device)
    lcb_beta = float(pcfg.get("lcb_beta", 0.0))
    use_ensemble_lcb = bool(pcfg.get("use_ensemble_lcb", False)) or lcb_beta > 0.0
    if use_ensemble_lcb:
        ens_dir = Path(pcfg.get("ensemble_dir", Path(cfg["paths"].get("posttrain_dir", "artifacts/posttrain")) / "ensemble_sim"))
        ens_ckpt = ens_dir / "ensemble_simulators.pt"
        if ens_ckpt.exists():
            ens_models, _ = load_ensemble_simulators(ens_ckpt, device=device)
        else:
            scfg = cfg["simulator"]
            ens_models, _ = train_ensemble_simulators(
                train_df=train_df,
                user_features=user_features,
                item_features=item_features,
                device=device,
                num_members=int(pcfg.get("ensemble_k", 5)),
                hidden_dim=int(scfg.get("hidden_dim", 64)),
                num_experts=int(scfg.get("num_experts", 2)),
                dropout=float(scfg.get("dropout", 0.1)),
                epochs=int(pcfg.get("ensemble_epochs", scfg.get("epochs", 6))),
                batch_size=int(scfg.get("batch_size", 128)),
                lr=float(scfg.get("lr", 2e-3)),
                seed=seed,
                output_dir=ens_dir,
            )
        scorer = EnsembleLCBRewardScorer(
            simulators=ens_models,
            user_features=user_features,
            item_features=item_features,
            item_is_ad=item_is_ad,
            sim_cfg=cfg["simulator"],
            reward_weights=pcfg.get("reward_weights"),
            lcb_beta=lcb_beta,
            device=device,
        )
    else:
        scorer = SimulatorRewardScorer(
            simulator=simulator,
            user_features=user_features,
            item_features=item_features,
            item_is_ad=item_is_ad,
            sim_cfg=cfg["simulator"],
            reward_weights=pcfg.get("reward_weights"),
            device=device,
        )

    pt_cfg = PostTrainConfig(
        algorithm=algo,
        kl_beta=float(pcfg.get("dpo_beta", 0.1) if algo == "dpo" else pcfg.get("grpo_kl_beta", 0.05)),
        group_size=int(pcfg.get("grpo_group_size", 4)),
        clip_eps=float(pcfg.get("grpo_clip_eps", 0.2)),
        lr=float(pcfg.get("lr", 3e-4)),
        epochs=int(pcfg.get("epochs", 2)),
        credit_mode=str(pcfg.get("grpo_credit_mode", "slate_level")),
        lcb_beta=lcb_beta,
    )

    if algo == "dpo":
        trainer = DPOTrainer(
            model, scorer, trie, sid_payload["items"], histories, device, cfg,
            user_feedback_histories=fb_histories,
        )
    else:
        trainer = GRPOTrainer(
            model, scorer, trie, sid_payload["items"], histories, device, cfg,
            user_feedback_histories=fb_histories,
        )

    tail_lambda = float(pcfg.get("tail_lambda", 0.0))
    tail_boost = float(gcfg.get("tail_boost", 0.0))
    item_tiers = None
    if tail_lambda > 0.0 or tail_boost > 0.0:
        from eval_shift.shifted_simulator import compute_item_exposure_tiers

        item_tiers, _ = compute_item_exposure_tiers(train_df, len(item_is_ad))

    train_stats = trainer.train(pt_cfg, baseline_hate_rate=baseline_hate_rate, item_tiers=item_tiers)
    ckpt_path = out_dir / f"genrec_{algo}.pt"
    torch.save(model.state_dict(), ckpt_path)

    # Evaluate post-trained policy on locked eval harness
    eval_users = sorted(
        set(test_df["user_id"].unique().tolist()).union(set(rand_df["user_id"].unique().tolist()))
    )[: int(gcfg.get("max_eval_users", 64))]

    top_k = int(gcfg.get("top_k", 10))
    user_contexts = {uid: histories.get(uid, [BOS_TOKEN_ID]) for uid in eval_users}
    fb_contexts = (
        {uid: fb_histories.get(uid, [FEEDBACK_NEUTRAL]) for uid in eval_users}
        if fb_histories is not None
        else None
    )
    recommendations = trie_constrained_mix_decode_batch(
        model=model,
        user_contexts=user_contexts,
        trie=trie,
        top_k=top_k,
        beam_size=int(gcfg.get("beam_size", 16)),
        tokens_per_item=tokens_per_item,
        temperature=float(gcfg.get("temperature", 1.0)),
        target_ad_slots=int(gcfg.get("target_ad_slots", 2)),
        ad_slot_min=int(gcfg.get("ad_slot_min", 1)),
        ad_slot_max=int(gcfg.get("ad_slot_max", 2)),
        device=device,
        prefill_batch_size=int(gcfg.get("eval_batch_size", 64)),
        ad_slot_strategy=str(gcfg.get("ad_slot_strategy", "fixed_interleave")),
        slot_mode=gcfg.get("slot_mode"),
        user_features=user_features[:, :user_feat_dim] if user_feat_dim > 0 else None,
        tail_item_mask=(item_tiers == 2) if item_tiers is not None else None,
        tail_boost=tail_boost,
        user_feedback_contexts=fb_contexts,
    )
    save_json({str(k): v for k, v in recommendations.items()}, out_dir / "recommendations.json")

    offline_metrics = compute_offline_metrics(
        recommendations=recommendations, test_df=test_df, rand_df=rand_df, k=top_k
    )
    sim_ab_result = run_simulated_ab(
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

    report = build_metrics_report(
        offline_metrics=offline_metrics,
        sim_ab_result=sim_ab_result,
        num_eval_users=len(recommendations),
        top_k=top_k,
        extra_meta={
            "stage": f"posttrain_{algo}",
            "model_params": int(model.count_parameters()),
            "device": str(device),
            "posttrain_stats": train_stats,
        },
    )
    save_json(report, out_dir / "metrics.json")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run P1 DPO/GRPO post-training and locked eval.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--method", type=str, choices=["dpo", "grpo"], default=None)
    parser.add_argument("--baseline-hate-rate", type=float, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    report = run_posttrain(
        cfg=cfg,
        method=args.method,
        baseline_hate_rate=args.baseline_hate_rate,
        output_dir=Path(args.output_dir) if args.output_dir else None,
    )
    sab = report["simulated_ab"]
    off = report["offline"]
    stage = report["meta"]["stage"]
    print(
        f"[{stage}] Done: NDCG@10={off['ndcg_at_10']:.4f}, HR@10={off['hr_at_10']:.4f}, "
        f"IPS-NDCG@10={off['ips_ndcg_at_10']:.4f} | "
        f"Utility={sab['composite_utility']:.4f}, WatchTime={sab['sim_watch_time']:.2f}, "
        f"eCPM={sab['sim_ecpm']:.3f}, Hate={sab['hate_rate']:.4f}, AdRatio={sab['ad_ratio']:.3f}, "
        f"Guardrails={report['guardrails']['all_passed']}"
    )


if __name__ == "__main__":
    main()
