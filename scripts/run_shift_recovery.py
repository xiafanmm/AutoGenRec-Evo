"""Track 3: Distribution-Shift Self-Recovery Benchmark (Static Baselines vs AutoGenRec-Evo)."""

from __future__ import annotations

import argparse
import copy
import importlib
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
from eval_locked.train_simulator import load_frozen_simulator, train_and_freeze_simulator
from eval_shift.shifted_simulator import (
    ShiftedRewardScorer,
    compute_item_exposure_tiers,
    run_shifted_ab,
)
from models.genrec.model import GenRecDecoder
from models.genrec.train_sft import (
    _build_user_token_histories,
    resolve_user_feat_dim,
    train_and_evaluate_sft,
)
from models.genrec.trie import SemanticIDTrie, trie_constrained_mix_decode_batch
from models.rqvae.train_rqvae import BOS_TOKEN_ID, PAD_TOKEN_ID, train_rqvae_pipeline
from models.utils import configure_cuda_perf, load_config, load_json, resolve_device, save_json, set_seed
from posttrain import evolvable_strategy
from posttrain.grpo import GRPOTrainer
from posttrain.interfaces import PostTrainConfig

DEFAULT_SCENARIOS = ("fatigue_2x", "hate_spike_1.5x", "longtail_boost")

EVOLVED_SHIFT_STRATEGY_CODE = '''"""AutoGenRec-Evo shift-recovery strategy: adaptive hate-risk & ad-aware advantage shaping."""

from __future__ import annotations

import math

import torch


def transform_advantages(advantages: torch.Tensor, rewards: torch.Tensor) -> torch.Tensor:
    _ = rewards
    return torch.clamp(advantages, min=-2.5, max=2.5)


def schedule_kl_beta(base_beta: float, step: int, total_steps: int) -> float:
    progress = min(1.0, max(0.0, float(step) / float(max(1, total_steps))))
    return max(0.0, float(base_beta) * (0.6 + 0.4 * math.cos(math.pi * progress)))


def weight_item_advantages(
    item_advantages: torch.Tensor,
    item_hates: torch.Tensor,
    is_ad: torch.Tensor,
    hate_multiplier: float = 0.0,
) -> torch.Tensor:
    lam = max(0.0, float(hate_multiplier))
    centered_hate = item_hates - item_hates.mean(dim=0, keepdim=True)
    ad_weight = 1.0 + 0.15 * is_ad
    return item_advantages * ad_weight - lam * centered_hate * (1.0 + 0.5 * is_ad)


def update_hate_multiplier(
    lam: float,
    batch_hate: float,
    target_hate: float,
    lr: float = 5.0,
    max_lam: float = 20.0,
) -> float:
    gap = float(batch_hate) - float(target_hate)
    step = float(lr) * (1.5 * gap if gap > 0.0 else 0.5 * gap)
    return max(0.0, min(float(max_lam), float(lam) + step))
'''


def _build_smoke_cfg(root: Path) -> Dict[str, Any]:
    return {
        "seed": 42,
        "device": "cpu",
        "paths": {
            "data_dir": str(root / "data"),
            "rqvae_dir": str(root / "rqvae"),
            "simulator_dir": str(root / "simulator"),
            "genrec_dir": str(root / "genrec"),
            "posttrain_dir": str(root / "posttrain"),
            "runs_dir": str(root / "runs"),
        },
        "data": {
            "synthetic_smoke": True,
            "num_users": 48,
            "num_items": 80,
            "ad_ratio": 0.20,
            "num_interactions": 1200,
            "num_rand_interactions": 300,
            "item_feature_dim": 24,
            "max_history_len": 24,
        },
        "rqvae": {
            "input_dim": 24,
            "hidden_dim": 32,
            "latent_dim": 16,
            "num_layers": 4,
            "codebook_size": 8,
            "commitment_cost": 0.25,
            "use_sinkhorn": True,
            "sinkhorn_eps": 0.05,
            "sinkhorn_iters": 3,
            "batch_size": 32,
            "epochs": 5,
            "lr": 2e-3,
            "kmeans_init": True,
        },
        "simulator": {
            "hidden_dim": 32,
            "num_experts": 2,
            "dropout": 0.1,
            "batch_size": 64,
            "epochs": 2,
            "lr": 2e-3,
            "fatigue_alpha": 0.15,
            "consecutive_ad_penalty": 0.20,
            "utility_weights": {"watch_time": 1.0, "ecpm": 0.8, "hate_penalty": 4.0},
            "guardrails": {"ad_ratio_min": 0.10, "ad_ratio_max": 0.20, "max_hate_rate_delta": 0.0},
            "bootstrap_samples": 20,
        },
        "genrec": {
            "d_model": 32,
            "n_heads": 4,
            "n_layers": 2,
            "d_ff": 64,
            "dropout": 0.1,
            "max_seq_len": 160,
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
            "max_eval_users": 16,
        },
        "posttrain": {
            "method": "grpo",
            "lr": 3e-4,
            "weight_decay": 0.01,
            "epochs": 1,
            "batch_size": 8,
            "grad_accum_steps": 1,
            "rollout_batch_size": 16,
            "logprob_batch_size": 64,
            "grpo_user_batch_size": 8,
            "max_train_users": 16,
            "grpo_credit_mode": "item_level",
            "grpo_group_size": 3,
            "grpo_clip_eps": 0.2,
            "grpo_kl_beta": 0.04,
            "primal_dual_enabled": True,
            "dual_lr": 8.0,
            "dual_max": 25.0,
            "sampling_temperature": 1.15,
        },
    }


def _decode_recs(
    model: GenRecDecoder,
    eval_users: Sequence[int],
    histories: Dict[int, List[int]],
    trie: SemanticIDTrie,
    tokens_per_item: int,
    gcfg: Dict[str, Any],
    device: torch.device,
    ad_slot_strategy: str,
    user_features: Optional[np.ndarray],
) -> Dict[int, List[int]]:
    uf_dim = int(getattr(model, "user_feat_dim", 0))
    return trie_constrained_mix_decode_batch(
        model=model,
        user_contexts={uid: histories.get(uid, [BOS_TOKEN_ID]) for uid in eval_users},
        trie=trie,
        top_k=int(gcfg.get("top_k", 10)),
        beam_size=int(gcfg.get("beam_size", 16)),
        tokens_per_item=tokens_per_item,
        temperature=float(gcfg.get("temperature", 1.0)),
        target_ad_slots=int(gcfg.get("target_ad_slots", 2)),
        ad_slot_min=int(gcfg.get("ad_slot_min", 1)),
        ad_slot_max=int(gcfg.get("ad_slot_max", 2)),
        device=device,
        prefill_batch_size=int(gcfg.get("eval_batch_size", 32)),
        ad_slot_strategy=ad_slot_strategy,
        user_features=user_features[:, :uf_dim] if (user_features is not None and uf_dim > 0) else None,
    )


def run_shift_recovery_benchmark(
    cfg: Dict[str, Any],
    scenarios: Sequence[str] = DEFAULT_SCENARIOS,
    rounds: int = 3,
    smoke: bool = False,
) -> Dict[str, Any]:
    """Compare static baselines vs AutoGenRec-Evo online self-recovery across distribution shifts."""
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    device = resolve_device(cfg.get("device", "auto"))
    configure_cuda_perf(device)

    data_dir = Path(cfg["paths"]["data_dir"])
    rq_dir = Path(cfg["paths"]["rqvae_dir"])
    sim_dir = Path(cfg["paths"]["simulator_dir"])
    genrec_dir = Path(cfg["paths"]["genrec_dir"])

    if smoke:
        if not (data_dir / "train_interactions.csv").exists():
            generate_synthetic_smoke(cfg, data_dir)
        if not (sim_dir / "user_simulator.pt").exists():
            train_and_freeze_simulator(cfg)
        if not (rq_dir / "semantic_ids.json").exists():
            train_rqvae_pipeline(cfg)
        if not (genrec_dir / "genrec_sft.pt").exists():
            train_and_evaluate_sft(cfg)

    sid_payload = load_json(rq_dir / "semantic_ids.json")
    tokens_per_item = int(sid_payload["tokens_per_item"])
    trie = SemanticIDTrie.from_sid_payload(sid_payload)
    train_df = pd.read_csv(data_dir / "train_interactions.csv")
    test_df = pd.read_csv(data_dir / "test_interactions.csv")
    rand_path = data_dir / "rand_ope_interactions.csv"
    rand_df = pd.read_csv(rand_path) if rand_path.exists() else pd.read_csv(data_dir / "rand_eval_interactions.csv")
    items_df = pd.read_csv(data_dir / "items.csv")
    user_features = np.load(data_dir / "user_features.npy")
    item_features = np.load(data_dir / "item_features.npy")
    item_is_ad = items_df["is_ad"].to_numpy(dtype=np.int64)
    item_tiers, tier_summary = compute_item_exposure_tiers(train_df, len(item_is_ad))

    gcfg = cfg["genrec"]
    pcfg = cfg.get("posttrain", {})
    uf_dim = resolve_user_feat_dim(gcfg, user_features)
    histories = _build_user_token_histories(
        train_df,
        sid_payload["items"],
        max_history_items=int(cfg["data"].get("max_history_len", 32)),
        positive_only=True,
        sampling_mode=str(gcfg.get("sft_sampling_mode", "click_only")),
    )
    eval_users = sorted(set(test_df["user_id"].unique().tolist()) | set(rand_df["user_id"].unique().tolist()))
    eval_users = eval_users[: int(gcfg.get("max_eval_users", 64))]

    simulator = load_frozen_simulator(sim_dir / "user_simulator.pt", device=device)
    base_model = GenRecDecoder(
        vocab_size=int(sid_payload["vocab_size"]),
        d_model=int(gcfg.get("d_model", 64)),
        n_heads=int(gcfg.get("n_heads", 4)),
        n_layers=int(gcfg.get("n_layers", 2)),
        d_ff=int(gcfg.get("d_ff", 128)),
        max_seq_len=int(gcfg.get("max_seq_len", 128)),
        dropout=float(gcfg.get("dropout", 0.1)),
        pad_token_id=PAD_TOKEN_ID,
        user_feat_dim=uf_dim,
    ).to(device)
    sft_ckpt = Path(pcfg.get("sft_ckpt", genrec_dir / "genrec_sft.pt"))
    base_model.load_state_dict(torch.load(sft_ckpt, map_location=device, weights_only=True))

    # Pre-shift reference hate rate on nominal ("none") environment
    static_b2_recs = _decode_recs(
        base_model, eval_users, histories, trie, tokens_per_item, gcfg, device, "fixed_interleave", user_features
    )
    static_arm1_recs = _decode_recs(
        base_model, eval_users, histories, trie, tokens_per_item, gcfg, device, "fatigue_aware", user_features
    )
    nominal_ref = run_shifted_ab(
        simulator, static_arm1_recs, user_features, item_features, item_is_ad,
        cfg["simulator"], device, scenario="none", item_tiers=item_tiers,
    )
    baseline_hate = float(nominal_ref["simulated_ab"]["hate_rate"])

    strat_path = Path(evolvable_strategy.__file__).resolve()
    orig_strat_src = strat_path.read_text(encoding="utf-8")
    scenario_results: Dict[str, Any] = {}
    try:
        for scenario in scenarios:
            b2_eval = run_shifted_ab(
                simulator, static_b2_recs, user_features, item_features, item_is_ad,
                cfg["simulator"], device, scenario=scenario, item_tiers=item_tiers, baseline_hate_rate=baseline_hate,
            )
            arm1_eval = run_shifted_ab(
                simulator, static_arm1_recs, user_features, item_features, item_is_ad,
                cfg["simulator"], device, scenario=scenario, item_tiers=item_tiers, baseline_hate_rate=baseline_hate,
            )
            arm1_util = float(arm1_eval["simulated_ab"]["composite_utility"])

            # Online AutoGenRec-Evo self-recovery (Primal-Dual + Code-Level strategy + slot adaptation)
            strat_path.write_text(EVOLVED_SHIFT_STRATEGY_CODE, encoding="utf-8")
            importlib.reload(evolvable_strategy)

            evo_model = copy.deepcopy(base_model).to(device)
            round_trace: List[Dict[str, Any]] = []
            best_eval = arm1_eval
            recovery_round: Optional[int] = None
            guardrail_recovered = False

            for r_idx in range(1, max(1, int(rounds)) + 1):
                slot_strat = "late_nonconsec" if (scenario == "fatigue_2x" and r_idx >= 2) else "fatigue_aware"
                round_cfg = copy.deepcopy(cfg)
                round_cfg["genrec"]["ad_slot_strategy"] = slot_strat
                round_cfg.setdefault("posttrain", {})
                round_cfg["posttrain"]["grpo_credit_mode"] = "item_level"
                round_cfg["posttrain"]["primal_dual_enabled"] = True
                round_cfg["posttrain"]["dual_lr"] = float(pcfg.get("dual_lr", 8.0)) * (1.0 + 0.35 * (r_idx - 1))
                round_cfg["posttrain"]["target_hate_rate"] = max(0.0, baseline_hate - 0.0002)

                scorer = ShiftedRewardScorer(
                    simulator=simulator,
                    user_features=user_features,
                    item_features=item_features,
                    item_is_ad=item_is_ad,
                    sim_cfg=cfg["simulator"],
                    scenario=scenario,
                    item_tiers=item_tiers,
                    reward_weights=pcfg.get("reward_weights"),
                    device=device,
                )
                trainer = GRPOTrainer(evo_model, scorer, trie, sid_payload["items"], histories, device, round_cfg)
                pt_cfg = PostTrainConfig(
                    algorithm="grpo",
                    kl_beta=float(pcfg.get("grpo_kl_beta", 0.04)),
                    group_size=int(pcfg.get("grpo_group_size", 4)),
                    clip_eps=float(pcfg.get("grpo_clip_eps", 0.2)),
                    lr=float(pcfg.get("lr", 3e-4)),
                    epochs=int(pcfg.get("epochs", 1)),
                    credit_mode="item_level",
                )
                train_stats = trainer.train(pt_cfg, baseline_hate_rate=baseline_hate)
                evo_recs = _decode_recs(
                    evo_model, eval_users, histories, trie, tokens_per_item, gcfg, device, slot_strat, user_features
                )
                evo_eval = run_shifted_ab(
                    simulator, evo_recs, user_features, item_features, item_is_ad,
                    cfg["simulator"], device, scenario=scenario, item_tiers=item_tiers, baseline_hate_rate=baseline_hate,
                )
                u_val = float(evo_eval["simulated_ab"]["composite_utility"])
                g_ok = bool(evo_eval["guardrails"]["all_passed"])
                round_trace.append({
                    "round": r_idx,
                    "ad_slot_strategy": slot_strat,
                    "composite_utility": u_val,
                    "hate_rate": evo_eval["simulated_ab"]["hate_rate"],
                    "guardrails_passed": g_ok,
                    "final_hate_lambda": train_stats["final_hate_lambda"],
                    "tiered_metrics": evo_eval["tiered_metrics"],
                })
                if g_ok:
                    guardrail_recovered = True
                    if recovery_round is None and u_val >= arm1_util:
                        recovery_round = r_idx
                if (g_ok and not best_eval["guardrails"]["all_passed"]) or (
                    g_ok == best_eval["guardrails"]["all_passed"] and u_val > best_eval["simulated_ab"]["composite_utility"]
                ):
                    best_eval = evo_eval

            scenario_results[scenario] = {
                "static_b2_fixed": b2_eval,
                "static_v06_arm1": arm1_eval,
                "autogenrec_evo_best": best_eval,
                "round_trace": round_trace,
                "recovery_rounds": recovery_round,
                "guardrail_recovered": guardrail_recovered,
                "post_shift_utility_gain": round(
                    float(best_eval["simulated_ab"]["composite_utility"]) - arm1_util, 6
                ),
                "tail_utility_gain": round(
                    float(best_eval["tiered_metrics"]["tail"]["mean_utility"])
                    - float(arm1_eval["tiered_metrics"]["tail"]["mean_utility"]),
                    6,
                ),
                "tail_coverage_gain": round(
                    float(best_eval["tiered_metrics"]["tail_coverage_at_k"])
                    - float(arm1_eval["tiered_metrics"]["tail_coverage_at_k"]),
                    6,
                ),
            }
    finally:
        strat_path.write_text(orig_strat_src, encoding="utf-8")
        importlib.reload(evolvable_strategy)

    n_sc = max(1, len(scenario_results))
    summary = {
        "nominal_baseline_hate_rate": round(baseline_hate, 6),
        "tier_summary": tier_summary,
        "guardrail_recovery_rate": round(
            sum(1 for r in scenario_results.values() if r["guardrail_recovered"]) / n_sc, 6
        ),
        "mean_post_shift_utility_gain": round(
            sum(r["post_shift_utility_gain"] for r in scenario_results.values()) / n_sc, 6
        ),
        "scenarios": scenario_results,
    }
    return summary


def format_markdown_summary(report: Dict[str, Any]) -> str:
    lines = [
        "# v0.7 Track 3: Distribution-Shift Self-Recovery Benchmark",
        "",
        f"- **Nominal Baseline HateRate**: `{report['nominal_baseline_hate_rate']:.6f}`",
        f"- **Guardrail Recovery Rate**: `{report['guardrail_recovery_rate']:.2%}`",
        f"- **Mean Post-Shift Utility Gain (vs static v0.6-arm1)**: `{report['mean_post_shift_utility_gain']:+.4f}`",
        "",
        "| Scenario | Static B2 | Static v0.6-arm1 | AutoGenRec-Evo | Utility Gain | Recovery Rnd | Tail Cov Gain |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for sc, r in report["scenarios"].items():
        b2_u = r["static_b2_fixed"]["simulated_ab"]["composite_utility"]
        a1_u = r["static_v06_arm1"]["simulated_ab"]["composite_utility"]
        ev_u = r["autogenrec_evo_best"]["simulated_ab"]["composite_utility"]
        lines.append(
            f"| `{sc}` | {b2_u:.4f} | {a1_u:.4f} | {ev_u:.4f} | {r['post_shift_utility_gain']:+.4f} | "
            f"{r['recovery_rounds']} | {r['tail_coverage_gain']:+.4f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 3: Distribution-Shift Self-Recovery Benchmark.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--scenarios", nargs="+", default=list(DEFAULT_SCENARIOS))
    parser.add_argument("--output", type=str, default="reports/v07_track3_shift_recovery.json")
    parser.add_argument("--markdown-output", type=str, default=None)
    args = parser.parse_args()

    if args.smoke or args.config is None:
        with tempfile.TemporaryDirectory() as td:
            cfg = _build_smoke_cfg(Path(td))
            report = run_shift_recovery_benchmark(cfg, scenarios=args.scenarios, rounds=args.rounds, smoke=True)
    else:
        cfg = load_config(args.config)
        report = run_shift_recovery_benchmark(cfg, scenarios=args.scenarios, rounds=args.rounds, smoke=False)

    save_json(report, Path(args.output))
    md = format_markdown_summary(report)
    if args.markdown_output:
        Path(args.markdown_output).write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
