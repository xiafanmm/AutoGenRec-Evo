"""Pillar C CLI: 5-Turn Session LTV Benchmark (Myopic Baselines vs Horizon-Aware GRPO)."""

from __future__ import annotations

import argparse
import copy
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pandas as pd
import torch

from data.preprocess import generate_synthetic_smoke
from eval_judge_b.blind_judge import (
    compute_spearman_rank_correlation,
    load_blind_judge,
    train_blind_judge,
)
from eval_locked.train_simulator import load_frozen_simulator, train_and_freeze_simulator
from eval_multiturn.horizon_grpo import HorizonAwareGRPOTrainer, decode_horizon_turn
from eval_multiturn.session_mdp import MultiTurnSessionEnv, SessionSpec, SessionState
from models.baselines.ple_rerank import PLERerankModel, rule_mix_rank_slate, train_and_evaluate_ple_baseline
from models.genrec.model import GenRecDecoder
from models.genrec.train_sft import (
    _build_user_token_histories,
    resolve_user_feat_dim,
    train_and_evaluate_sft,
)
from models.genrec.trie import SemanticIDTrie, trie_constrained_mix_decode_batch
from models.rqvae.train_rqvae import BOS_TOKEN_ID, PAD_TOKEN_ID, train_rqvae_pipeline
from models.utils import configure_cuda_perf, load_config, load_json, resolve_device, save_json, set_seed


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
            "baselines_dir": str(root / "baselines"),
            "multiturn_dir": str(root / "multiturn"),
            "blind_judge_dir": str(root / "blind_judge_b"),
        },
        "data": {
            "synthetic_smoke": True, "num_users": 64, "num_items": 100, "ad_ratio": 0.20,
            "num_interactions": 2000, "num_rand_interactions": 500, "item_feature_dim": 24, "max_history_len": 16,
        },
        "rqvae": {
            "input_dim": 24, "hidden_dim": 32, "latent_dim": 16, "num_layers": 3, "codebook_size": 8,
            "commitment_cost": 0.25, "batch_size": 32, "epochs": 6, "lr": 2e-3, "kmeans_init": True,
        },
        "simulator": {
            "hidden_dim": 32, "num_experts": 2, "dropout": 0.1, "batch_size": 64, "epochs": 4, "lr": 2e-3,
            "fatigue_alpha": 0.15, "consecutive_ad_penalty": 0.20,
            "utility_weights": {"watch_time": 1.0, "ecpm": 0.8, "hate_penalty": 4.0},
            "guardrails": {"ad_ratio_min": 0.10, "ad_ratio_max": 0.20, "max_hate_rate_delta": 0.0},
            "bootstrap_samples": 20,
        },
        "baseline_ple": {
            "hidden_dim": 32, "num_experts": 2, "dropout": 0.1, "batch_size": 64, "epochs": 3, "lr": 2e-3,
            "weight_decay": 1e-4, "top_k": 10, "target_ad_slots": 2, "ad_slot_min": 1, "ad_slot_max": 2,
            "max_eval_users": 24, "candidate_pool_size": 100,
            "score_weights": {"click": 1.0, "play_time": 0.15, "ecpm": 0.6, "hate_penalty": 3.0},
        },
        "blind_judge": {"hidden_dim": 32, "num_cross_layers": 2, "num_res_blocks": 1, "epochs": 4, "batch_size": 64},
        "genrec": {
            "d_model": 32, "n_heads": 4, "n_layers": 2, "d_ff": 64, "dropout": 0.1, "max_seq_len": 128,
            "batch_size": 16, "epochs": 2, "lr": 1e-3, "weight_decay": 0.01, "top_k": 10, "beam_size": 18,
            "temperature": 1.0, "window_stride_items": 4, "eval_batch_size": 16, "target_ad_slots": 2,
            "ad_slot_min": 1, "ad_slot_max": 2, "ad_slot_strategy": "fatigue_aware", "max_eval_users": 24,
        },
    }


def _ensure_smoke_artifacts(cfg: Dict[str, Any]) -> None:
    data_dir = Path(cfg["paths"]["data_dir"])
    sim_dir = Path(cfg["paths"]["simulator_dir"])
    rq_dir = Path(cfg["paths"]["rqvae_dir"])
    genrec_dir = Path(cfg["paths"]["genrec_dir"])
    base_dir = Path(cfg["paths"].get("baselines_dir", genrec_dir.parent / "baselines"))
    if not (data_dir / "train_interactions.csv").exists():
        generate_synthetic_smoke(cfg, data_dir)
    if not (sim_dir / "user_simulator.pt").exists():
        train_and_freeze_simulator(cfg)
    if not (rq_dir / "semantic_ids.json").exists():
        train_rqvae_pipeline(cfg)
    if not (genrec_dir / "genrec_sft.pt").exists():
        train_and_evaluate_sft(cfg)
    if not (base_dir / "b0_ple" / "ple_b0.pt").exists():
        train_and_evaluate_ple_baseline(cfg)


def _make_ple_myopic_policy_fn(
    ple_model: PLERerankModel,
    user_features: np.ndarray,
    item_features: np.ndarray,
    item_is_ad: np.ndarray,
    bcfg: Dict[str, Any],
    top_k: int,
    device: torch.device,
) -> Any:
    ple_model.eval()
    num_items = len(item_is_ad)
    pool_size = min(num_items, int(bcfg.get("candidate_pool_size", 240)))
    cand_items = np.arange(pool_size, dtype=np.int64)
    cand_is_ad = item_is_ad[cand_items].astype(np.float32)
    sw = bcfg.get("score_weights", {})
    wc, wp, we, wh = (
        float(sw.get("click", 1.0)),
        float(sw.get("play_time", 0.15)),
        float(sw.get("ecpm", 0.6)),
        float(sw.get("hate_penalty", 3.0)),
    )
    target_ads = int(bcfg.get("target_ad_slots", 2))
    ad_min = int(bcfg.get("ad_slot_min", 1))
    ad_max = int(bcfg.get("ad_slot_max", 2))
    cached_slates: Dict[int, List[int]] = {}

    @torch.no_grad()
    def _fn(states: List[SessionState], _turn: int) -> List[List[int]]:
        out: List[List[int]] = []
        for st in states:
            uid = st.user_id
            if uid not in cached_slates:
                uf = np.broadcast_to(user_features[uid][None, :], (pool_size, user_features.shape[1]))
                x = np.concatenate([uf, item_features[cand_items], cand_is_ad[:, None]], axis=1).astype(np.float32)
                preds = ple_model(torch.from_numpy(x).to(device), torch.from_numpy(cand_is_ad).to(device))
                sc = (
                    wc * preds["click_prob"]
                    + wp * preds["play_time"]
                    + we * preds["ecpm_proxy"]
                    - wh * preds["hate_prob"]
                ).float().cpu().numpy()
                org_s = [(int(cand_items[i]), float(sc[i])) for i in range(pool_size) if cand_is_ad[i] < 0.5]
                ad_s = [(int(cand_items[i]), float(sc[i])) for i in range(pool_size) if cand_is_ad[i] >= 0.5]
                cached_slates[uid] = rule_mix_rank_slate(org_s, ad_s, top_k, target_ads, ad_min, ad_max)
            out.append(cached_slates[uid])
        return out

    return _fn


def _make_genrec_schedule_policy_fn(
    model: GenRecDecoder,
    trie: SemanticIDTrie,
    tokens_per_item: int,
    gcfg: Dict[str, Any],
    device: torch.device,
    user_features: Optional[np.ndarray],
    ad_schedule: Sequence[int],
) -> Any:
    uf_dim = int(getattr(model, "user_feat_dim", 0))
    model_uf = user_features[:, :uf_dim] if (user_features is not None and uf_dim > 0) else None
    top_k = int(gcfg.get("top_k", 10))
    beam_size = int(gcfg.get("beam_size", 16))
    temp = float(gcfg.get("temperature", 1.0))
    strat = str(gcfg.get("ad_slot_strategy", "fatigue_aware"))
    eval_bs = int(gcfg.get("eval_batch_size", 64))

    def _fn(states: List[SessionState], turn: int) -> List[List[int]]:
        n_ads = int(ad_schedule[min(turn, len(ad_schedule) - 1)])
        ctxs = {st.user_id: st.history_tokens for st in states}
        recs = trie_constrained_mix_decode_batch(
            model=model, user_contexts=ctxs, trie=trie, top_k=top_k, beam_size=beam_size,
            tokens_per_item=tokens_per_item, temperature=temp, target_ad_slots=n_ads,
            ad_slot_min=n_ads, ad_slot_max=n_ads, device=device, prefill_batch_size=eval_bs,
            ad_slot_strategy=strat, user_features=model_uf,
        )
        return [recs[st.user_id] for st in states]

    return _fn


def _resolve_base_ckpt(cfg: Dict[str, Any], ckpt: Optional[str]) -> Path:
    if ckpt:
        return Path(ckpt)
    grpo_p = Path(cfg["paths"].get("posttrain_dir", "artifacts/posttrain")) / "grpo" / "genrec_grpo.pt"
    if grpo_p.exists():
        return grpo_p
    return Path(cfg["paths"]["genrec_dir"]) / "genrec_sft.pt"


def run_multiturn_benchmark(
    cfg: Dict[str, Any],
    turns: int = 5,
    gamma: float = 0.90,
    seeds: Sequence[int] = (42,),
    ckpt_path: Optional[str] = None,
    smoke: bool = False,
) -> Dict[str, Any]:
    base_seed = int(seeds[0]) if seeds else int(cfg.get("seed", 42))
    set_seed(base_seed)
    device = resolve_device(cfg.get("device", "auto"))
    configure_cuda_perf(device)

    if smoke:
        _ensure_smoke_artifacts(cfg)

    data_dir = Path(cfg["paths"]["data_dir"])
    rq_dir = Path(cfg["paths"]["rqvae_dir"])
    sim_dir = Path(cfg["paths"]["simulator_dir"])
    mt_dir = Path(cfg["paths"].get("multiturn_dir", Path(cfg["paths"]["genrec_dir"]).parent / "multiturn"))
    mt_dir.mkdir(parents=True, exist_ok=True)

    sid_payload = load_json(rq_dir / "semantic_ids.json")
    vocab_size = int(sid_payload["vocab_size"])
    tokens_per_item = int(sid_payload["tokens_per_item"])
    trie = SemanticIDTrie.from_sid_payload(sid_payload)

    train_df = pd.read_csv(data_dir / "train_interactions.csv")
    test_df = pd.read_csv(data_dir / "test_interactions.csv")
    rand_ope = data_dir / "rand_ope_interactions.csv"
    rand_df = pd.read_csv(rand_ope) if rand_ope.exists() else pd.read_csv(data_dir / "rand_eval_interactions.csv")
    items_df = pd.read_csv(data_dir / "items.csv")
    user_features = np.load(data_dir / "user_features.npy")
    item_features = np.load(data_dir / "item_features.npy")
    item_is_ad = items_df["is_ad"].to_numpy(dtype=np.int64)

    gcfg = cfg["genrec"]
    histories = _build_user_token_histories(
        train_df, sid_payload["items"],
        max_history_items=int(cfg["data"].get("max_history_len", 16)),
        positive_only=True,
        sampling_mode=str(gcfg.get("sft_sampling_mode", "click_only")),
    )
    user_feat_dim = resolve_user_feat_dim(gcfg, user_features)
    eval_users = sorted(
        set(test_df["user_id"].unique().tolist()).union(set(rand_df["user_id"].unique().tolist()))
    )[: int(gcfg.get("max_eval_users", 64))]

    spec = SessionSpec(num_turns=int(turns), gamma=float(gamma))
    simulator = load_frozen_simulator(sim_dir / "user_simulator.pt", device=device)
    prim_env = MultiTurnSessionEnv(
        simulator=simulator, user_features=user_features, item_features=item_features,
        item_is_ad=item_is_ad, sim_cfg=cfg["simulator"], sid_items=sid_payload["items"],
        spec=spec, device=device, max_history_tokens=int(gcfg.get("max_seq_len", 128)),
    )

    bj_dir = Path(cfg["paths"].get("blind_judge_dir", mt_dir / "blind_judge_b"))
    bj_ckpt = bj_dir / "blind_judge_b.pt"
    blind_judge = load_blind_judge(bj_ckpt, device=device) if bj_ckpt.exists() else train_blind_judge(cfg, bj_dir)[0]
    blind_env = MultiTurnSessionEnv(
        simulator=blind_judge, user_features=user_features, item_features=item_features,
        item_is_ad=item_is_ad, sim_cfg=cfg["simulator"], sid_items=sid_payload["items"],
        spec=spec, device=device, max_history_tokens=int(gcfg.get("max_seq_len", 128)),
    )

    resolved_ckpt = _resolve_base_ckpt(cfg, ckpt_path)
    base_state = torch.load(resolved_ckpt, map_location=device, weights_only=True)

    def _build_genrec() -> GenRecDecoder:
        m = GenRecDecoder(
            vocab_size=vocab_size, d_model=int(gcfg.get("d_model", 64)),
            n_heads=int(gcfg.get("n_heads", 4)), n_layers=int(gcfg.get("n_layers", 2)),
            d_ff=int(gcfg.get("d_ff", 128)), max_seq_len=int(gcfg.get("max_seq_len", 128)),
            dropout=float(gcfg.get("dropout", 0.1)), pad_token_id=PAD_TOKEN_ID, user_feat_dim=user_feat_dim,
        ).to(device)
        m.load_state_dict(base_state)
        return m

    # Evaluate static baselines once (deterministic)
    systems_fns: Dict[str, Any] = {}
    base_dir = Path(cfg["paths"].get("baselines_dir", Path(cfg["paths"]["genrec_dir"]).parent / "baselines"))
    ple_ckpt = base_dir / "b0_ple" / "ple_b0.pt"
    if not ple_ckpt.exists():
        ple_ckpt = base_dir / "ple_b0.pt"
    if ple_ckpt.exists():
        bcfg = cfg.get("baseline_ple", {})
        ple = PLERerankModel(
            user_dim=int(user_features.shape[1]), item_dim=int(item_features.shape[1]),
            hidden_dim=int(bcfg.get("hidden_dim", 64)), num_experts=int(bcfg.get("num_experts", 2)),
            dropout=float(bcfg.get("dropout", 0.1)),
        ).to(device)
        ple.load_state_dict(torch.load(ple_ckpt, map_location=device, weights_only=True))
        systems_fns["B0_PLE_Myopic"] = _make_ple_myopic_policy_fn(
            ple, user_features, item_features, item_is_ad, bcfg, int(gcfg.get("top_k", 10)), device
        )

    myopic_model = _build_genrec().eval()
    systems_fns["Myopic_GRPO"] = _make_genrec_schedule_policy_fn(
        myopic_model, trie, tokens_per_item, gcfg, device, user_features, ad_schedule=[2] * turns
    )
    # Front-low / back-high heuristic schedule averaging 1.2 ads/turn (ad_ratio=0.12 in [0.10, 0.20])
    heur_sched = [0, 1, 1, 2, 2][:turns] if turns >= 5 else [1] * turns
    systems_fns["Heuristic_Ad_Decay"] = _make_genrec_schedule_policy_fn(
        myopic_model, trie, tokens_per_item, gcfg, device, user_features, ad_schedule=heur_sched
    )

    results_by_sys: Dict[str, Dict[str, Any]] = {}
    for name, fn in systems_fns.items():
        results_by_sys[name] = {
            "primary": prim_env.evaluate_policy_fn(eval_users, histories, fn, bos_token_id=BOS_TOKEN_ID),
            "blind": blind_env.evaluate_policy_fn(eval_users, histories, fn, bos_token_id=BOS_TOKEN_ID),
        }

    # Train Horizon-Aware GRPO across seeds and aggregate
    horizon_seed_res: List[Dict[str, Any]] = []
    for s in seeds:
        set_seed(int(s))
        h_model = _build_genrec()
        trainer = HorizonAwareGRPOTrainer(
            policy=h_model, env=prim_env, trie=trie, sid_items=sid_payload["items"],
            user_histories=histories, device=device, cfg=cfg,
        )
        tr_stats = trainer.train(
            epochs=3 if smoke else 6,
            group_size=3 if smoke else 4,
            max_train_users=16 if smoke else 64,
            lr=3e-4,
            quota_lr=8e-3,
            retention_bonus_weight=6.0,
        )
        h_fn = trainer.make_eval_policy_fn()
        horizon_seed_res.append(
            {
                "seed": int(s),
                "train_stats": tr_stats,
                "primary": prim_env.evaluate_policy_fn(eval_users, histories, h_fn, bos_token_id=BOS_TOKEN_ID),
                "blind": blind_env.evaluate_policy_fn(eval_users, histories, h_fn, bos_token_id=BOS_TOKEN_ID),
            }
        )
    results_by_sys["Horizon_Aware_GRPO"] = horizon_seed_res[-1]

    sys_order = [k for k in ("B0_PLE_Myopic", "Myopic_GRPO", "Heuristic_Ad_Decay", "Horizon_Aware_GRPO") if k in results_by_sys]
    prim_ltvs = [float(results_by_sys[k]["primary"]["ltv"]) for k in sys_order]
    blind_ltvs = [float(results_by_sys[k]["blind"]["ltv"]) for k in sys_order]
    rho = compute_spearman_rank_correlation(prim_ltvs, blind_ltvs) if len(sys_order) >= 2 else None

    myopic_p = results_by_sys["Myopic_GRPO"]["primary"]
    hor_p = results_by_sys["Horizon_Aware_GRPO"]["primary"]
    ltv_gain_pct = round(((hor_p["ltv"] - myopic_p["ltv"]) / max(abs(myopic_p["ltv"]), 1e-6)) * 100.0, 2)
    ret_gain_pp = round((hor_p["retention_5turn"] - myopic_p["retention_5turn"]) * 100.0, 2)
    len_gain = round(hor_p["avg_session_len"] - myopic_p["avg_session_len"], 4)

    return {
        "pillar": "C_MultiTurn_Session_RL",
        "smoke": bool(smoke),
        "spec": spec.to_dict(),
        "spec_sha256": spec.sha256_hash(),
        "policy_checkpoint": str(resolved_ckpt),
        "num_eval_users": len(eval_users),
        "seeds": [int(s) for s in seeds],
        "spearman_rho_primary_vs_blind": rho,
        "horizon_vs_myopic": {
            "ltv_gain_abs": round(hor_p["ltv"] - myopic_p["ltv"], 6),
            "ltv_gain_pct": ltv_gain_pct,
            "retention_5turn_gain_pp": ret_gain_pp,
            "avg_session_len_gain": len_gain,
        },
        "systems": results_by_sys,
        "horizon_seed_runs": horizon_seed_res,
    }


def format_multiturn_markdown(report: Dict[str, Any]) -> str:
    hv = report["horizon_vs_myopic"]
    rho = report.get("spearman_rho_primary_vs_blind")
    rho_str = f"{rho:.4f}" if rho is not None else "N/A"
    lines = [
        "# Pillar C — 5-Turn Session MDP & Horizon-Aware GRPO Report",
        "",
        f"- **Spec SHA256**: `{report['spec_sha256'][:16]}...` (`T={report['spec']['num_turns']}, gamma={report['spec']['gamma']}`)",
        f"- **Eval Users**: `{report['num_eval_users']}` | **Blind Judge B LTV Spearman rho**: `{rho_str}`",
        f"- **Horizon-Aware GRPO vs Myopic GRPO**: LTV `{hv['ltv_gain_pct']:+.2f}%` (`{hv['ltv_gain_abs']:+.4f}`), "
        f"Ret_5 `{hv['retention_5turn_gain_pp']:+.2f} pp`, AvgLen `{hv['avg_session_len_gain']:+.4f}`",
        "",
        "| System | LTV | Ret_5 | AvgLen | Session AdRatio | Mean Hate | Ad OK | Blind LTV | Blind Ret_5 |",
        "|:---|---:|---:|---:|---:|---:|:---:|---:|---:|",
    ]
    for name, res in report["systems"].items():
        p = res["primary"]
        b = res["blind"]
        lines.append(
            f"| `{name}` | {p['ltv']:.4f} | {p['retention_5turn']:.4f} | {p['avg_session_len']:.4f} | "
            f"{p['session_ad_ratio']:.3f} | {p['mean_hate_rate']:.5f} | {'PASS' if p['ad_ratio_ok'] else 'FAIL'} | "
            f"{b['ltv']:.4f} | {b['retention_5turn']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def _resolve_output_paths(output_arg: str) -> Tuple[Path, Path]:
    p = Path(output_arg)
    if p.suffix == ".json":
        return p, p.with_suffix(".md")
    if p.suffix == ".md":
        return p.with_suffix(".json"), p
    return Path(f"{output_arg}.json"), Path(f"{output_arg}.md")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Pillar C 5-Turn Session MDP & Horizon-Aware GRPO.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("--turns", type=int, default=5)
    parser.add_argument("--gamma", type=float, default=0.90)
    parser.add_argument("--seeds", type=str, default="42")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=str, default="reports/v10_multiturn_ltv")
    args = parser.parse_args()

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    if args.smoke and args.config is None:
        with tempfile.TemporaryDirectory(prefix="v10_mt_smoke_") as tmp:
            cfg = _build_default_smoke_cfg(Path(tmp))
            report = run_multiturn_benchmark(
                cfg=cfg, turns=args.turns, gamma=args.gamma, seeds=seeds, ckpt_path=args.ckpt, smoke=True
            )
    else:
        cfg = load_config(args.config or "configs/p1_smoke.yaml")
        report = run_multiturn_benchmark(
            cfg=cfg, turns=args.turns, gamma=args.gamma, seeds=seeds, ckpt_path=args.ckpt, smoke=args.smoke
        )

    json_path, md_path = _resolve_output_paths(args.output)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    save_json(report, json_path)
    md_path.write_text(format_multiturn_markdown(report), encoding="utf-8")
    hv = report["horizon_vs_myopic"]
    rho_s = (
        f"{report['spearman_rho_primary_vs_blind']:.4f}"
        if report["spearman_rho_primary_vs_blind"] is not None
        else "N/A"
    )
    print(
        f"[v10_multiturn_ltv] Horizon vs Myopic: LTV={hv['ltv_gain_pct']:+.2f}%, "
        f"Ret_5={hv['retention_5turn_gain_pp']:+.2f} pp, AvgLen={hv['avg_session_len_gain']:+.4f} "
        f"| Blind rho={rho_s} -> {json_path}"
    )


if __name__ == "__main__":
    main()
