"""Pillar B1 CLI: Rec-Test-Time Scaling (Best-of-N Slate Process Verifier) Benchmark."""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pandas as pd
import torch

from data.preprocess import generate_synthetic_smoke
from eval_judge_b.blind_judge import (
    compute_spearman_rank_correlation,
    evaluate_recommendations_blind_judge,
    load_blind_judge,
    train_blind_judge,
)
from eval_locked.metrics import compute_offline_metrics
from eval_locked.train_simulator import load_frozen_simulator, train_and_freeze_simulator
from eval_locked.user_simulator import run_simulated_ab
from eval_shift.shifted_simulator import compute_item_exposure_tiers, run_shifted_ab
from models.genrec.model import GenRecDecoder
from models.genrec.train_sft import (
    FEEDBACK_NEUTRAL,
    build_user_feedback_histories,
    resolve_user_feat_dim,
    train_and_evaluate_sft,
)
from models.genrec.trie import SemanticIDTrie
from models.rqvae.train_rqvae import BOS_TOKEN_ID, PAD_TOKEN_ID, train_rqvae_pipeline
from models.tts.search import TTSBestOfNDecoder, sample_tts_candidates_batch
from models.tts.verifier import GroupPCOCCalibrator, VerifierTrainer, compute_user_activity_buckets
from models.utils import configure_cuda_perf, load_config, load_json, resolve_device, save_json, set_seed


def _evaluate_fast_win_arm(
    name: str,
    recs: Dict[int, List[int]],
    decode_stats: Dict[str, Any],
    avg_n: float,
    max_n: int,
    simulator: torch.nn.Module,
    blind_judge: torch.nn.Module,
    test_df: pd.DataFrame,
    rand_df: pd.DataFrame,
    user_features: np.ndarray,
    item_features: np.ndarray,
    item_is_ad: np.ndarray,
    item_tiers: np.ndarray,
    sim_cfg: Dict[str, Any],
    device: torch.device,
    top_k: int,
    ref_hate: Optional[float],
    seed: int,
) -> Dict[str, Any]:
    off = compute_offline_metrics(recommendations=recs, test_df=test_df, rand_df=rand_df, k=top_k)
    sim_ab = run_simulated_ab(
        simulator=simulator, recommendations=recs, user_features=user_features,
        item_features=item_features, item_is_ad=item_is_ad, sim_cfg=sim_cfg,
        device=device, baseline_hate_rate=ref_hate, seed=seed,
    )
    shifted = run_shifted_ab(
        simulator=simulator, recommendations=recs, user_features=user_features,
        item_features=item_features, item_is_ad=item_is_ad, sim_cfg=sim_cfg,
        device=device, scenario="none", item_tiers=item_tiers, baseline_hate_rate=ref_hate,
    )
    blind = evaluate_recommendations_blind_judge(
        judge=blind_judge, recommendations=recs, user_features=user_features,
        item_features=item_features, item_is_ad=item_is_ad, sim_cfg=sim_cfg, device=device,
    )
    tail_cov = float(shifted["tiered_metrics"]["tail_coverage_at_k"])
    return {
        "arm": name,
        "avg_n": round(float(avg_n), 4),
        "compute_savings_pct": round((1.0 - float(avg_n) / float(max(1, max_n))) * 100.0, 3),
        "tail_cov_at_10": round(tail_cov, 6),
        "offline": {k: round(float(v), 6) for k, v in off.items()},
        "simulated_ab": sim_ab["simulated_ab"],
        "guardrails": sim_ab["guardrails"],
        "blind_judge_b": blind,
        "decode_stats": decode_stats,
    }


def _build_default_smoke_cfg(root: Path) -> Dict[str, Any]:
    return {
        "seed": 42,
        "device": "cpu",
        "paths": {
            "data_dir": str(root / "data"),
            "rqvae_dir": str(root / "rqvae"),
            "simulator_dir": str(root / "simulator"),
            "genrec_dir": str(root / "genrec"),
            "posttrain_dir": str(root / "posttrain"),
            "tts_dir": str(root / "tts"),
            "blind_judge_dir": str(root / "blind_judge_b"),
        },
        "data": {
            "synthetic_smoke": True,
            "num_users": 80,
            "num_items": 120,
            "ad_ratio": 0.20,
            "num_interactions": 3200,
            "num_rand_interactions": 800,
            "item_feature_dim": 24,
            "max_history_len": 16,
        },
        "rqvae": {
            "input_dim": 24,
            "hidden_dim": 32,
            "latent_dim": 16,
            "num_layers": 3,
            "codebook_size": 8,
            "commitment_cost": 0.25,
            "batch_size": 32,
            "epochs": 6,
            "lr": 2e-3,
            "kmeans_init": True,
        },
        "simulator": {
            "hidden_dim": 48,
            "num_experts": 2,
            "dropout": 0.1,
            "batch_size": 64,
            "epochs": 8,
            "lr": 3e-3,
            "fatigue_alpha": 0.15,
            "consecutive_ad_penalty": 0.20,
            "utility_weights": {"watch_time": 1.0, "ecpm": 0.8, "hate_penalty": 4.0},
            "guardrails": {"ad_ratio_min": 0.10, "ad_ratio_max": 0.20, "max_hate_rate_delta": 0.0},
            "bootstrap_samples": 20,
        },
        "blind_judge": {"hidden_dim": 48, "num_cross_layers": 2, "num_res_blocks": 1, "epochs": 8, "batch_size": 64, "lr": 3e-3},
        "genrec": {
            "d_model": 32,
            "n_heads": 4,
            "n_layers": 2,
            "d_ff": 64,
            "dropout": 0.1,
            "max_seq_len": 128,
            "batch_size": 16,
            "epochs": 2,
            "lr": 1e-3,
            "weight_decay": 0.01,
            "top_k": 10,
            "beam_size": 12,
            "temperature": 1.0,
            "window_stride_items": 4,
            "eval_batch_size": 16,
            "target_ad_slots": 2,
            "ad_slot_min": 1,
            "ad_slot_max": 2,
            "ad_slot_strategy": "fatigue_aware",
            "max_eval_users": 24,
        },
        "tts_verifier": {
            "d_model": 64,
            "n_heads": 4,
            "d_ff": 128,
            "n_layers": 2,
            "teacher_epochs": 14,
            "teacher_batch_size": 64,
            "teacher_lr": 3e-3,
            "lr": 2e-3,
            "batch_size": 32,
        },
    }


def _resolve_policy_ckpt(cfg: Dict[str, Any], ckpt: Optional[str]) -> Path:
    if ckpt:
        return Path(ckpt)
    grpo_ckpt = Path(cfg["paths"].get("posttrain_dir", "artifacts/posttrain")) / "grpo" / "genrec_grpo.pt"
    if grpo_ckpt.exists():
        return grpo_ckpt
    return Path(cfg["paths"]["genrec_dir"]) / "genrec_sft.pt"


def _ensure_smoke_artifacts(cfg: Dict[str, Any]) -> None:
    data_dir = Path(cfg["paths"]["data_dir"])
    sim_dir = Path(cfg["paths"]["simulator_dir"])
    rq_dir = Path(cfg["paths"]["rqvae_dir"])
    genrec_dir = Path(cfg["paths"]["genrec_dir"])
    if not (data_dir / "train_interactions.csv").exists():
        generate_synthetic_smoke(cfg, data_dir)
    if not (sim_dir / "user_simulator.pt").exists():
        train_and_freeze_simulator(cfg)
    if not (rq_dir / "semantic_ids.json").exists():
        train_rqvae_pipeline(cfg)
    if not (genrec_dir / "genrec_sft.pt").exists():
        train_and_evaluate_sft(cfg)


def run_tts_scaling_benchmark(
    cfg: Dict[str, Any],
    n_list: Sequence[int] = (1, 4, 8, 16, 32),
    ckpt_path: Optional[str] = None,
    verifier_epochs: int = 12,
    temperature: float = 1.05,
    top_p: float = 0.92,
    baseline_hate_rate: Optional[float] = None,
    smoke: bool = False,
    industrial_fast_win: bool = False,
    mmr_lambda: float = 0.20,
    tail_bonus: float = 0.50,
    min_tail_quota: int = 1,
    value_rank_alpha: float = 0.20,
    early_stop_margin: float = 0.15,
    early_stop_hate_ratio: float = 0.98,
    dynamic_stages: Sequence[int] = (4, 8, 16, 32),
) -> Dict[str, Any]:
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    device = resolve_device(cfg.get("device", "auto"))
    configure_cuda_perf(device)

    if smoke:
        _ensure_smoke_artifacts(cfg)

    data_dir = Path(cfg["paths"]["data_dir"])
    rq_dir = Path(cfg["paths"]["rqvae_dir"])
    sim_dir = Path(cfg["paths"]["simulator_dir"])
    tts_dir = Path(cfg["paths"].get("tts_dir", Path(cfg["paths"].get("genrec_dir", "artifacts/genrec")).parent / "tts"))
    tts_dir.mkdir(parents=True, exist_ok=True)

    sid_payload = load_json(rq_dir / "semantic_ids.json")
    vocab_size = int(sid_payload["vocab_size"])
    tokens_per_item = int(sid_payload["tokens_per_item"])
    trie = SemanticIDTrie.from_sid_payload(sid_payload)

    train_df = pd.read_csv(data_dir / "train_interactions.csv")
    val_df = pd.read_csv(data_dir / "val_interactions.csv")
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
    max_hist = int(cfg["data"].get("max_history_len", 16))
    use_dual_fb = bool(gcfg.get("use_dual_feedback_tokens", False))
    histories, fb_histories, _, _ = build_user_feedback_histories(
        train_df,
        sid_payload["items"],
        max_history_items=max_hist,
        sampling_mode=str(gcfg.get("sft_sampling_mode", "click_only")),
        use_dual_feedback_tokens=use_dual_fb,
        use_d2q_deconfound=False,
    )
    user_feat_dim = resolve_user_feat_dim(gcfg, user_features)
    policy = GenRecDecoder(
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
    resolved_ckpt = _resolve_policy_ckpt(cfg, ckpt_path)
    policy.load_state_dict(torch.load(resolved_ckpt, map_location=device, weights_only=True))
    policy.eval()

    top_k = int(gcfg.get("top_k", 10))
    ad_strat = str(gcfg.get("ad_slot_strategy", "fatigue_aware"))
    tr_users = sorted(int(u) for u in train_df["user_id"].unique().tolist())[: (32 if smoke else 200)]
    va_users = sorted(int(u) for u in val_df["user_id"].unique().tolist())[: (16 if smoke else 80)]
    model_uf = user_features[:, :user_feat_dim] if user_feat_dim > 0 else None

    tr_fb = (
        {u: fb_histories.get(u, [FEEDBACK_NEUTRAL]) for u in tr_users}
        if fb_histories is not None
        else None
    )
    va_fb = (
        {u: fb_histories.get(u, [FEEDBACK_NEUTRAL]) for u in va_users}
        if fb_histories is not None
        else None
    )
    policy_tr_slates = sample_tts_candidates_batch(
        policy, {u: histories.get(u, [BOS_TOKEN_ID]) for u in tr_users}, trie, item_is_ad,
        num_candidates=4, top_k=top_k, beam_size=int(gcfg.get("beam_size", 16)),
        tokens_per_item=tokens_per_item, temperature=temperature, top_p=top_p,
        target_ad_slots=int(gcfg.get("target_ad_slots", 2)), ad_slot_min=int(gcfg.get("ad_slot_min", 1)),
        ad_slot_max=int(gcfg.get("ad_slot_max", 2)), ad_slot_strategy=ad_strat,
        device=device, prefill_batch_size=int(gcfg.get("eval_batch_size", 32)), user_features=model_uf,
        user_feedback_contexts=tr_fb,
    )
    policy_va_slates = sample_tts_candidates_batch(
        policy, {u: histories.get(u, [BOS_TOKEN_ID]) for u in va_users}, trie, item_is_ad,
        num_candidates=4, top_k=top_k, beam_size=int(gcfg.get("beam_size", 16)),
        tokens_per_item=tokens_per_item, temperature=temperature, top_p=top_p,
        target_ad_slots=int(gcfg.get("target_ad_slots", 2)), ad_slot_min=int(gcfg.get("ad_slot_min", 1)),
        ad_slot_max=int(gcfg.get("ad_slot_max", 2)), ad_slot_strategy=ad_strat,
        device=device, prefill_batch_size=int(gcfg.get("eval_batch_size", 32)), user_features=model_uf,
        user_feedback_contexts=va_fb,
    )

    v_trainer = VerifierTrainer(cfg=cfg, device=device)
    verifier, verifier_meta = v_trainer.train(
        output_dir=tts_dir,
        epochs=int(verifier_epochs),
        teacher_epochs=14 if smoke else 10,
        slates_per_user=12 if smoke else 10,
        max_train_users=64 if smoke else 400,
        max_val_users=32 if smoke else 150,
        policy_train_slates=policy_tr_slates,
        policy_val_slates=policy_va_slates,
    )

    eval_users = sorted(
        set(test_df["user_id"].unique().tolist()).union(set(rand_df["user_id"].unique().tolist()))
    )[: int(gcfg.get("max_eval_users", 64))]
    eval_contexts = {uid: histories.get(uid, [BOS_TOKEN_ID]) for uid in eval_users}
    eval_fb_contexts = (
        {uid: fb_histories.get(uid, [FEEDBACK_NEUTRAL]) for uid in eval_users}
        if fb_histories is not None
        else None
    )

    g_cfg = cfg["simulator"].get("guardrails", {})
    decoder = TTSBestOfNDecoder(
        model=policy,
        trie=trie,
        verifier=verifier,
        user_features=user_features,
        item_features=item_features,
        item_is_ad=item_is_ad,
        tokens_per_item=tokens_per_item,
        top_k=top_k,
        beam_size=int(gcfg.get("beam_size", 16)),
        temperature=temperature,
        top_p=top_p,
        target_ad_slots=int(gcfg.get("target_ad_slots", 2)),
        ad_slot_min=int(gcfg.get("ad_slot_min", 1)),
        ad_slot_max=int(gcfg.get("ad_slot_max", 2)),
        ad_slot_strategy=ad_strat,
        lambda_tts=float(verifier_meta["lambda_tts"]),
        tau_hate=float(verifier_meta["tau_hate"]),
        tau_ratio=float(verifier_meta.get("tau_ratio", 1.0)),
        ad_ratio_bounds=(float(g_cfg.get("ad_ratio_min", 0.10)), float(g_cfg.get("ad_ratio_max", 0.20))),
        device=device,
        include_greedy_anchor=True,
        user_feedback_contexts=eval_fb_contexts,
    )

    simulator = load_frozen_simulator(sim_dir / "user_simulator.pt", device=device)
    bj_dir = Path(cfg["paths"].get("blind_judge_dir", tts_dir / "blind_judge_b"))
    bj_ckpt = bj_dir / "blind_judge_b.pt"
    if bj_ckpt.exists():
        blind_judge = load_blind_judge(bj_ckpt, device=device)
        bj_meta = load_json(bj_dir / "blind_judge_meta.json") if (bj_dir / "blind_judge_meta.json").exists() else {}
    else:
        blind_judge, bj_meta = train_blind_judge(cfg, output_dir=bj_dir)

    sorted_ns = sorted({max(1, int(n)) for n in n_list})
    nested_decoded = decoder.decode_nested_scaling_curve(
        user_contexts=eval_contexts,
        n_list=sorted_ns,
        prefill_batch_size=int(gcfg.get("eval_batch_size", 64)),
        seed=seed,
    )
    curve: List[Dict[str, Any]] = []
    ref_hate = baseline_hate_rate

    for n_val in sorted_ns:
        recs, decode_stats = nested_decoded[n_val]
        save_json({str(k): v for k, v in recs.items()}, tts_dir / f"recs_N{n_val}.json")
        off = compute_offline_metrics(recommendations=recs, test_df=test_df, rand_df=rand_df, k=top_k)
        sim_ab = run_simulated_ab(
            simulator=simulator,
            recommendations=recs,
            user_features=user_features,
            item_features=item_features,
            item_is_ad=item_is_ad,
            sim_cfg=cfg["simulator"],
            device=device,
            baseline_hate_rate=ref_hate,
            seed=seed,
        )
        if ref_hate is None:
            ref_hate = float(sim_ab["simulated_ab"]["hate_rate"])
        blind = evaluate_recommendations_blind_judge(
            judge=blind_judge,
            recommendations=recs,
            user_features=user_features,
            item_features=item_features,
            item_is_ad=item_is_ad,
            sim_cfg=cfg["simulator"],
            device=device,
        )
        curve.append(
            {
                "N": int(n_val),
                "offline": {k: round(float(v), 6) for k, v in off.items()},
                "simulated_ab": sim_ab["simulated_ab"],
                "guardrails": sim_ab["guardrails"],
                "blind_judge_b": blind,
                "decode_stats": decode_stats,
            }
        )

    prim_u = [float(row["simulated_ab"]["composite_utility"]) for row in curve]
    blind_u = [float(row["blind_judge_b"]["blind_utility"]) for row in curve]
    rho = compute_spearman_rank_correlation(prim_u, blind_u) if len(curve) >= 2 else None
    u_n1 = prim_u[0] if prim_u else 0.0
    best_row = max(curve, key=lambda r: r["simulated_ab"]["composite_utility"]) if curve else {}
    fast_win_block: Optional[Dict[str, Any]] = None
    if industrial_fast_win:
        max_n = sorted_ns[-1]
        item_tiers, tier_summary = compute_item_exposure_tiers(train_df, int(len(item_is_ad)))
        tail_mask = item_tiers == 2
        user_buckets, bucket_meta = compute_user_activity_buckets(train_df, int(user_features.shape[0]))
        pcoc_cal = (
            GroupPCOCCalibrator.from_dict(verifier_meta["pcoc_calibrator"])
            if isinstance(verifier_meta.get("pcoc_calibrator"), dict)
            else None
        )
        pack1_decoder = TTSBestOfNDecoder(
            model=policy, trie=trie, verifier=verifier, user_features=user_features,
            item_features=item_features, item_is_ad=item_is_ad, tokens_per_item=tokens_per_item,
            top_k=top_k, beam_size=int(gcfg.get("beam_size", 16)), temperature=temperature,
            top_p=top_p, target_ad_slots=int(gcfg.get("target_ad_slots", 2)),
            ad_slot_min=int(gcfg.get("ad_slot_min", 1)), ad_slot_max=int(gcfg.get("ad_slot_max", 2)),
            ad_slot_strategy=ad_strat, lambda_tts=float(verifier_meta["lambda_tts"]),
            tau_hate=float(verifier_meta["tau_hate"]), tau_ratio=float(verifier_meta.get("tau_ratio", 1.0)),
            ad_ratio_bounds=(float(g_cfg.get("ad_ratio_min", 0.10)), float(g_cfg.get("ad_ratio_max", 0.20))),
            device=device, include_greedy_anchor=True, mmr_lambda=float(mmr_lambda),
            tail_item_mask=tail_mask, tail_bonus=float(tail_bonus), min_tail_quota=int(min_tail_quota),
            pcoc_calibrator=pcoc_cal, user_activity_buckets=user_buckets,
            value_rank_alpha=float(value_rank_alpha), dynamic_n_stages=dynamic_stages,
            early_stop_margin=float(early_stop_margin), early_stop_hate_ratio=float(early_stop_hate_ratio),
            user_feedback_contexts=eval_fb_contexts,
        )
        eval_bs = int(gcfg.get("eval_batch_size", 64))
        recs_n1, st_n1 = decoder.decode_batch(eval_contexts, num_candidates=1, prefill_batch_size=eval_bs, seed=seed)
        recs_full, st_full = decoder.decode_batch(eval_contexts, num_candidates=max_n, prefill_batch_size=eval_bs, seed=seed)
        recs_p1_full, st_p1_full = pack1_decoder.decode_batch(eval_contexts, num_candidates=max_n, prefill_batch_size=eval_bs, seed=seed)
        recs_p1_dyn, st_p1_dyn = pack1_decoder.decode_dynamic_n(eval_contexts, max_candidates=max_n, prefill_batch_size=eval_bs, seed=seed)

        arm_specs = [
            ("baseline_n1", recs_n1, st_n1, 1.0),
            (f"baseline_full_n{max_n}", recs_full, st_full, float(max_n)),
            (f"pack1_mmr_pcoc_n{max_n}", recs_p1_full, st_p1_full, float(max_n)),
            (f"pack1_dynamic_n{max_n}", recs_p1_dyn, st_p1_dyn, float(st_p1_dyn["avg_n"])),
        ]
        arms = [
            _evaluate_fast_win_arm(
                name=aname, recs=arecs, decode_stats=astats, avg_n=an_avg, max_n=max_n,
                simulator=simulator, blind_judge=blind_judge, test_df=test_df, rand_df=rand_df,
                user_features=user_features, item_features=item_features, item_is_ad=item_is_ad,
                item_tiers=item_tiers, sim_cfg=cfg["simulator"], device=device, top_k=top_k,
                ref_hate=ref_hate, seed=seed,
            )
            for aname, arecs, astats, an_avg in arm_specs
        ]
        full_lat = max(1e-6, float(arms[1]["decode_stats"]["mean_latency_ms_per_user"]))
        for arm in arms:
            arm_lat = float(arm["decode_stats"]["mean_latency_ms_per_user"])
            arm["latency_savings_pct_vs_full_n"] = round((1.0 - arm_lat / full_lat) * 100.0, 3)
        fast_win_block = {
            "max_n": int(max_n),
            "config": {
                "mmr_lambda": float(mmr_lambda), "tail_bonus": float(tail_bonus),
                "min_tail_quota": int(min_tail_quota), "value_rank_alpha": float(value_rank_alpha),
                "early_stop_margin": float(early_stop_margin), "early_stop_hate_ratio": float(early_stop_hate_ratio),
                "dynamic_stages": [int(s) for s in dynamic_stages],
            },
            "item_tier_summary": tier_summary,
            "user_activity_buckets": bucket_meta,
            "pcoc_calibration": verifier_meta.get("pcoc_calibration", {}),
            "arms": arms,
        }

    report_out: Dict[str, Any] = {
        "pillar": "B1_Rec_Test_Time_Scaling",
        "smoke": bool(smoke),
        "policy_checkpoint": str(resolved_ckpt),
        "num_eval_users": len(eval_users),
        "n_list": sorted_ns,
        "verifier": verifier_meta,
        "blind_judge_b_meta": bj_meta,
        "spearman_rho_primary_vs_blind": rho,
        "baseline_utility_n1": round(u_n1, 6),
        "best_n": best_row.get("N"),
        "best_utility": best_row.get("simulated_ab", {}).get("composite_utility"),
        "utility_gain_vs_n1": round(
            float(best_row.get("simulated_ab", {}).get("composite_utility", u_n1)) - u_n1, 6
        ),
        "scaling_curve": curve,
    }
    if fast_win_block is not None:
        report_out["industrial_fast_win"] = fast_win_block
    return report_out


def format_tts_markdown(report: Dict[str, Any]) -> str:
    v = report["verifier"]
    rho = report.get("spearman_rho_primary_vs_blind")
    rho_str = f"{rho:.4f}" if rho is not None else "N/A"
    lines = [
        "# Pillar B1 — Rec-Test-Time Scaling (Best-of-N) Report",
        "",
        f"- **Policy Checkpoint**: `{report['policy_checkpoint']}`",
        f"- **Eval Users**: `{report['num_eval_users']}` | **Verifier**: `{v['arch']}` (`{v['num_params']:,}` params)",
        f"- **Zero Test Leakage**: `{v['zero_test_leakage']}` (files read: `{', '.join(v['files_read'])}`)",
        f"- **Val-Calibrated Guardrails**: `lambda_tts={v['lambda_tts']}`, `tau_hate={v['tau_hate']}`, `tau_ratio={v.get('tau_ratio', 1.0)}`",
        f"- **Best Utility**: `{report['best_utility']}` at `N={report['best_n']}` (`{report['utility_gain_vs_n1']:+.4f}` vs `N=1`)",
        f"- **Blind Judge B Rank Correlation**: `Spearman rho = {rho_str}`",
        "",
        "| N | Utility | WatchTime | eCPM | HateRate | AdRatio | Guardrails | Blind Utility | Mean ms/u | P95 ms/u |",
        "|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|",
    ]
    for row in report["scaling_curve"]:
        sab = row["simulated_ab"]
        gr = row["guardrails"]
        bj = row["blind_judge_b"]
        ds = row["decode_stats"]
        g_flag = "PASS" if gr["all_passed"] else "FAIL"
        lines.append(
            f"| {row['N']} | {sab['composite_utility']:.4f} | {sab['sim_watch_time']:.2f} | "
            f"{sab['sim_ecpm']:.4f} | {sab['hate_rate']:.5f} | {sab['ad_ratio']:.3f} | {g_flag} | "
            f"{bj['blind_utility']:.4f} | {ds['mean_latency_ms_per_user']:.3f} | {ds['p95_latency_ms_per_user']:.3f} |"
        )
    lines.append("")
    fw = report.get("industrial_fast_win")
    if isinstance(fw, dict) and fw.get("arms"):
        lines.extend([
            "## v1.1 Pack 1 — Industrial Fast-Win A/B Comparison (#1 Prefix-MMR + #2 PCOC/Value-Rank + #7 Dynamic-N)",
            "",
            "| Arm | Utility | TailCov@10 | HateRate | AdRatio | Guardrails | Blind Utility | avg_N | Mean ms/u | Latency Save% |",
            "|:---|---:|---:|---:|---:|:---:|---:|---:|---:|---:|",
        ])
        for arm in fw["arms"]:
            sab = arm["simulated_ab"]
            gr = arm["guardrails"]
            bj = arm["blind_judge_b"]
            ds = arm["decode_stats"]
            g_flag = "PASS" if gr["all_passed"] else "FAIL"
            lines.append(
                f"| {arm['arm']} | {sab['composite_utility']:.4f} | {arm['tail_cov_at_10']:.4f} | "
                f"{sab['hate_rate']:.5f} | {sab['ad_ratio']:.3f} | {g_flag} | {bj['blind_utility']:.4f} | "
                f"{arm['avg_n']:.2f} | {ds['mean_latency_ms_per_user']:.3f} | {arm['latency_savings_pct_vs_full_n']:+.1f}% |"
            )
        lines.append("")
    return "\n".join(lines)


def _resolve_output_paths(output_arg: str) -> tuple[Path, Path]:
    p = Path(output_arg)
    if p.suffix == ".json":
        return p, p.with_suffix(".md")
    if p.suffix == ".md":
        return p.with_suffix(".json"), p
    return Path(f"{output_arg}.json"), Path(f"{output_arg}.md")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Pillar B1 Rec-Test-Time Scaling (Best-of-N).")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("--n-list", type=str, default="1,4,8,16,32")
    parser.add_argument("--verifier-epochs", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=1.05)
    parser.add_argument("--top-p", type=float, default=0.92)
    parser.add_argument("--baseline-hate-rate", type=float, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--industrial-fast-win", action="store_true")
    parser.add_argument("--mmr-lambda", type=float, default=0.20)
    parser.add_argument("--tail-bonus", type=float, default=0.50)
    parser.add_argument("--min-tail-quota", type=int, default=1)
    parser.add_argument("--value-rank-alpha", type=float, default=0.20)
    parser.add_argument("--early-stop-margin", type=float, default=0.15)
    parser.add_argument("--early-stop-hate-ratio", type=float, default=0.98)
    parser.add_argument("--dynamic-stages", type=str, default="4,8,16,32")
    parser.add_argument("--output", type=str, default="reports/v10_tts_scaling")
    args = parser.parse_args()

    n_list = [int(x.strip()) for x in args.n_list.split(",") if x.strip()]
    dyn_stages = [int(x.strip()) for x in args.dynamic_stages.split(",") if x.strip()]
    v_epochs = int(args.verifier_epochs) if args.verifier_epochs is not None else (10 if args.smoke else 12)
    fw_kwargs = dict(
        industrial_fast_win=bool(args.industrial_fast_win),
        mmr_lambda=float(args.mmr_lambda),
        tail_bonus=float(args.tail_bonus),
        min_tail_quota=int(args.min_tail_quota),
        value_rank_alpha=float(args.value_rank_alpha),
        early_stop_margin=float(args.early_stop_margin),
        early_stop_hate_ratio=float(args.early_stop_hate_ratio),
        dynamic_stages=dyn_stages,
    )

    if args.smoke and args.config is None:
        with tempfile.TemporaryDirectory(prefix="v10_tts_smoke_") as tmp:
            cfg = _build_default_smoke_cfg(Path(tmp))
            report = run_tts_scaling_benchmark(
                cfg=cfg, n_list=n_list, ckpt_path=args.ckpt, verifier_epochs=v_epochs,
                temperature=args.temperature, top_p=args.top_p,
                baseline_hate_rate=args.baseline_hate_rate, smoke=True, **fw_kwargs,
            )
    else:
        cfg_path = args.config or "configs/p1_smoke.yaml"
        cfg = load_config(cfg_path)
        report = run_tts_scaling_benchmark(
            cfg=cfg, n_list=n_list, ckpt_path=args.ckpt, verifier_epochs=v_epochs,
            temperature=args.temperature, top_p=args.top_p,
            baseline_hate_rate=args.baseline_hate_rate, smoke=args.smoke, **fw_kwargs,
        )

    json_path, md_path = _resolve_output_paths(args.output)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    save_json(report, json_path)
    md_path.write_text(format_tts_markdown(report), encoding="utf-8")
    rho_s = (
        f"{report['spearman_rho_primary_vs_blind']:.4f}"
        if report["spearman_rho_primary_vs_blind"] is not None
        else "N/A"
    )
    print(
        f"[v10_tts_scaling] N={report['n_list']} | N=1 Utility={report['baseline_utility_n1']:.4f} "
        f"-> Best(N={report['best_n']})={report['best_utility']:.4f} ({report['utility_gain_vs_n1']:+.4f}) "
        f"| Blind rho={rho_s} -> {json_path}"
    )
    fw = report.get("industrial_fast_win")
    if isinstance(fw, dict) and len(fw.get("arms", [])) >= 4:
        b_full, p1_dyn = fw["arms"][1], fw["arms"][3]
        print(
            f"[v11_pack1_fast_win] Full-N({fw['max_n']}): Util={b_full['simulated_ab']['composite_utility']:.4f}, "
            f"TailCov={b_full['tail_cov_at_10']:.4f}, Hate={b_full['simulated_ab']['hate_rate']:.5f}, "
            f"ms/u={b_full['decode_stats']['mean_latency_ms_per_user']:.3f} | "
            f"Pack1-DynN: Util={p1_dyn['simulated_ab']['composite_utility']:.4f}, "
            f"TailCov={p1_dyn['tail_cov_at_10']:.4f}, Hate={p1_dyn['simulated_ab']['hate_rate']:.5f}, "
            f"avg_N={p1_dyn['avg_n']:.2f}, LatSave={p1_dyn['latency_savings_pct_vs_full_n']:+.1f}%"
        )


if __name__ == "__main__":
    main()
