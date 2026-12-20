"""Pillar A CLI: MAP-Elites 2D Quality-Diversity Evolution vs Single-Chain Baseline."""

from __future__ import annotations

import argparse
import copy
import difflib
import importlib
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

from agent_harness.llm_client import OpenAICompatibleLLMClient
from agent_harness.map_elites import (
    DEFAULT_TAIL_COV_BINS,
    DEFAULT_UTILITY_BINS,
    MAPElitesEvolutionRunner,
    StructuredCodeMutator,
)
from agent_harness.roles import CODE_EDIT_WHITELIST, CodingAgent, _set_dotted_key, verify_external_git_anchor
from agent_harness.schemas import PatchPlan
from data.preprocess import generate_synthetic_smoke
from eval_judge_b.blind_judge import (
    compute_spearman_rank_correlation,
    evaluate_recommendations_blind_judge,
    load_blind_judge,
    train_blind_judge,
)
from eval_locked.train_simulator import load_frozen_simulator, train_and_freeze_simulator
from eval_locked.user_simulator import run_simulated_ab
from eval_shift.shifted_simulator import ShiftedRewardScorer, compute_item_exposure_tiers, compute_tiered_metrics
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
from posttrain.reward import SimulatorRewardScorer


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
            "runs_dir": str(root / "map_elites_runs"),
            "blind_judge_dir": str(root / "blind_judge_b"),
        },
        "data": {
            "synthetic_smoke": True,
            "num_users": 64,
            "num_items": 100,
            "ad_ratio": 0.20,
            "num_interactions": 2000,
            "num_rand_interactions": 500,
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
            "hidden_dim": 32,
            "num_experts": 2,
            "dropout": 0.1,
            "batch_size": 64,
            "epochs": 4,
            "lr": 2e-3,
            "fatigue_alpha": 0.15,
            "consecutive_ad_penalty": 0.20,
            "utility_weights": {"watch_time": 1.0, "ecpm": 0.8, "hate_penalty": 4.0},
            "guardrails": {"ad_ratio_min": 0.10, "ad_ratio_max": 0.20, "max_hate_rate_delta": 0.005},
            "bootstrap_samples": 20,
        },
        "blind_judge": {"hidden_dim": 32, "num_cross_layers": 2, "num_res_blocks": 1, "epochs": 3, "batch_size": 64},
        "genrec": {
            "d_model": 32, "n_heads": 4, "n_layers": 2, "d_ff": 64, "dropout": 0.1,
            "max_seq_len": 128, "batch_size": 16, "epochs": 2, "lr": 1e-3, "weight_decay": 0.01,
            "top_k": 10, "beam_size": 16, "temperature": 1.0, "window_stride_items": 4,
            "eval_batch_size": 16, "target_ad_slots": 2, "ad_slot_min": 1, "ad_slot_max": 2,
            "ad_slot_strategy": "fatigue_aware", "max_eval_users": 24,
        },
        "posttrain": {
            "method": "grpo", "lr": 3e-4, "weight_decay": 0.01, "epochs": 1, "batch_size": 8,
            "grad_accum_steps": 1, "rollout_batch_size": 16, "logprob_batch_size": 64,
            "grpo_user_batch_size": 8, "max_train_users": 16, "grpo_credit_mode": "item_level",
            "grpo_group_size": 3, "grpo_clip_eps": 0.2, "grpo_kl_beta": 0.04,
            "primal_dual_enabled": True, "dual_lr": 5.0, "dual_max": 20.0, "sampling_temperature": 1.15,
        },
    }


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


def _eval_recs_with_tail(
    simulator: Any,
    recs: Dict[int, List[int]],
    user_features: np.ndarray,
    item_features: np.ndarray,
    item_is_ad: np.ndarray,
    item_tiers: np.ndarray,
    sim_cfg: Dict[str, Any],
    device: torch.device,
    baseline_hate_rate: Optional[float],
    seed: int,
) -> Dict[str, Any]:
    sim_ab = run_simulated_ab(
        simulator=simulator,
        recommendations=recs,
        user_features=user_features,
        item_features=item_features,
        item_is_ad=item_is_ad,
        sim_cfg=sim_cfg,
        device=device,
        baseline_hate_rate=baseline_hate_rate,
        seed=seed,
    )
    uids = sorted(recs.keys())
    slates = [recs[u] for u in uids]
    scorer = ShiftedRewardScorer(
        simulator=simulator,
        user_features=user_features,
        item_features=item_features,
        item_is_ad=item_is_ad,
        sim_cfg=sim_cfg,
        scenario="none",
        reward_weights={**sim_cfg.get("utility_weights", {}), "ad_ratio_penalty": 0.0},
        device=device,
    )
    det = scorer.score_slates_detailed(uids, slates)
    tiered = compute_tiered_metrics(slates, det["item_util"], det["eff_play"], det["eff_hate"], item_tiers)
    return {
        "utility": float(sim_ab["simulated_ab"]["composite_utility"]),
        "watch_time": float(sim_ab["simulated_ab"]["sim_watch_time"]),
        "ecpm": float(sim_ab["simulated_ab"]["sim_ecpm"]),
        "hate_rate": float(sim_ab["simulated_ab"]["hate_rate"]),
        "ad_ratio": float(sim_ab["simulated_ab"]["ad_ratio"]),
        "guardrails_passed": bool(sim_ab["guardrails"]["all_passed"]),
        "guardrails": sim_ab["guardrails"],
        "tail_cov": float(tiered["tail_coverage_at_k"]),
        "tail_exposure_share": float(tiered["tail"]["exposure_share"]),
        "tiered_metrics": tiered,
    }


def _make_policy(
    vocab_size: int, gcfg: Dict[str, Any], user_feat_dim: int, sft_state: Dict[str, Any], device: torch.device
) -> GenRecDecoder:
    m = GenRecDecoder(
        vocab_size=vocab_size,
        d_model=int(gcfg.get("d_model", 64)),
        n_heads=int(gcfg.get("n_heads", 4)),
        n_layers=int(gcfg.get("n_layers", 2)),
        d_ff=int(gcfg.get("d_ff", 128)),
        max_seq_len=int(gcfg.get("max_seq_len", 128)),
        dropout=float(gcfg.get("dropout", 0.1)),
        pad_token_id=PAD_TOKEN_ID,
        user_feat_dim=user_feat_dim,
    ).to(device)
    m.load_state_dict(sft_state)
    return m


def run_map_elites_benchmark(
    cfg: Dict[str, Any],
    budget: int = 8,
    seeds: Sequence[int] = (42,),
    use_llm: bool = False,
    llm_provider: str = "gemini",
    smoke: bool = False,
) -> Dict[str, Any]:
    base_seed = int(seeds[0]) if seeds else int(cfg.get("seed", 42))
    set_seed(base_seed)
    device = resolve_device(cfg.get("device", "auto"))
    configure_cuda_perf(device)

    if smoke:
        _ensure_smoke_artifacts(cfg)

    repo_root = Path(_REPO_ROOT)
    anchor_ok, anchor_diffs = verify_external_git_anchor(anchor_ref=str(cfg.get("harness", {}).get("git_anchor_ref", "v0.1-p0")), cwd=repo_root)
    if not anchor_ok:
        raise RuntimeError(f"eval_locked Git anchor verification failed: {anchor_diffs}")

    data_dir = Path(cfg["paths"]["data_dir"])
    rq_dir = Path(cfg["paths"]["rqvae_dir"])
    sim_dir = Path(cfg["paths"]["simulator_dir"])
    genrec_dir = Path(cfg["paths"]["genrec_dir"])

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
    item_tiers, tier_summary = compute_item_exposure_tiers(train_df, len(item_is_ad))
    tail_mask = item_tiers == 2

    gcfg = cfg["genrec"]
    histories = _build_user_token_histories(
        train_df,
        sid_payload["items"],
        max_history_items=int(cfg["data"].get("max_history_len", 16)),
        positive_only=True,
        sampling_mode=str(gcfg.get("sft_sampling_mode", "click_only")),
    )
    user_feat_dim = resolve_user_feat_dim(gcfg, user_features)
    model_uf = user_features[:, :user_feat_dim] if user_feat_dim > 0 else None
    eval_users = sorted(
        set(test_df["user_id"].unique().tolist()).union(set(rand_df["user_id"].unique().tolist()))
    )[: int(gcfg.get("max_eval_users", 64))]
    eval_contexts = {uid: histories.get(uid, [BOS_TOKEN_ID]) for uid in eval_users}

    sft_ckpt = Path(cfg.get("posttrain", {}).get("sft_ckpt", genrec_dir / "genrec_sft.pt"))
    sft_state = torch.load(sft_ckpt, map_location=device, weights_only=True)
    simulator = load_frozen_simulator(sim_dir / "user_simulator.pt", device=device)

    # Evaluate SFT anchor for reference point & baseline hate rate
    sft_model = _make_policy(vocab_size, gcfg, user_feat_dim, sft_state, device).eval()
    sft_recs = trie_constrained_mix_decode_batch(
        model=sft_model, user_contexts=eval_contexts, trie=trie, top_k=int(gcfg.get("top_k", 10)),
        beam_size=int(gcfg.get("beam_size", 16)), tokens_per_item=tokens_per_item,
        temperature=float(gcfg.get("temperature", 1.0)), target_ad_slots=int(gcfg.get("target_ad_slots", 2)),
        ad_slot_min=int(gcfg.get("ad_slot_min", 1)), ad_slot_max=int(gcfg.get("ad_slot_max", 2)),
        device=device, prefill_batch_size=int(gcfg.get("eval_batch_size", 32)),
        ad_slot_strategy=str(gcfg.get("ad_slot_strategy", "fatigue_aware")), user_features=model_uf,
    )
    sft_metrics = _eval_recs_with_tail(
        simulator, sft_recs, user_features, item_features, item_is_ad, item_tiers, cfg["simulator"], device, None, base_seed
    )
    baseline_hate = float(sft_metrics["hate_rate"])
    ref_u = round(float(sft_metrics["utility"]) * 0.75, 4) if smoke else float(sft_metrics["utility"])

    coding = CodingAgent(code_edit_whitelist=CODE_EDIT_WHITELIST, repo_root=repo_root)
    strat_path = repo_root / "posttrain" / "evolvable_strategy.py"
    base_code = strat_path.read_text(encoding="utf-8")
    recs_cache: Dict[str, Dict[int, List[int]]] = {}

    def evaluate_genome(genome_id: str, overrides: Dict[str, Any], strategy_code: str, run_seed: int) -> Dict[str, Any]:
        set_seed(run_seed)
        cand_cfg = copy.deepcopy(cfg)
        for k, v in overrides.items():
            if coding.is_config_key_allowed(k)[0]:
                _set_dotted_key(cand_cfg, k, v)
        plan = PatchPlan(
            hypothesis_id=genome_id,
            target_file="posttrain/evolvable_strategy.py",
            config_overrides=dict(overrides),
            code_edits=[{"file": "posttrain/evolvable_strategy.py", "content": strategy_code}],
            validated=True,
            validation_errors=[],
        )
        ok_apply, backups, err = coding.apply_and_verify_code_edits(plan, repo_root=repo_root)
        if not ok_apply:
            return {"utility": 0.0, "tail_cov": 0.0, "hate_rate": 1.0, "ad_ratio": 0.0, "guardrails_passed": False, "error": err}
        try:
            importlib.reload(evolvable_strategy)
            policy = _make_policy(vocab_size, cand_cfg["genrec"], user_feat_dim, sft_state, device)
            pcfg = cand_cfg["posttrain"]
            scorer = SimulatorRewardScorer(
                simulator=simulator, user_features=user_features, item_features=item_features,
                item_is_ad=item_is_ad, sim_cfg=cand_cfg["simulator"],
                reward_weights=pcfg.get("reward_weights"), device=device,
            )
            pt_cfg = PostTrainConfig(
                algorithm="grpo",
                kl_beta=float(pcfg.get("grpo_kl_beta", 0.04)),
                group_size=int(pcfg.get("grpo_group_size", 4)),
                clip_eps=float(pcfg.get("grpo_clip_eps", 0.2)),
                lr=float(pcfg.get("lr", 3e-4)),
                epochs=int(pcfg.get("epochs", 1)),
                credit_mode=str(pcfg.get("grpo_credit_mode", "item_level")),
            )
            trainer = GRPOTrainer(policy, scorer, trie, sid_payload["items"], histories, device, cand_cfg)
            trainer.train(pt_cfg, baseline_hate_rate=baseline_hate, item_tiers=item_tiers)
            cg = cand_cfg["genrec"]
            recs = trie_constrained_mix_decode_batch(
                model=policy, user_contexts=eval_contexts, trie=trie, top_k=int(cg.get("top_k", 10)),
                beam_size=int(cg.get("beam_size", 16)), tokens_per_item=tokens_per_item,
                temperature=float(cg.get("temperature", 1.0)), target_ad_slots=int(cg.get("target_ad_slots", 2)),
                ad_slot_min=int(cg.get("ad_slot_min", 1)), ad_slot_max=int(cg.get("ad_slot_max", 2)),
                device=device, prefill_batch_size=int(cg.get("eval_batch_size", 32)),
                ad_slot_strategy=str(cg.get("ad_slot_strategy", "fatigue_aware")), user_features=model_uf,
                tail_item_mask=tail_mask, tail_boost=float(cg.get("tail_boost", 0.0)),
            )
            recs_cache[genome_id] = recs
            return _eval_recs_with_tail(
                simulator, recs, user_features, item_features, item_is_ad, item_tiers,
                cand_cfg["simulator"], device, baseline_hate, run_seed,
            )
        finally:
            coding.rollback_code_edits(backups, repo_root=repo_root)
            importlib.reload(evolvable_strategy)

    llm_client: Optional[OpenAICompatibleLLMClient] = None
    if use_llm:
        llm_client = OpenAICompatibleLLMClient(provider=llm_provider)

    u_bins = (
        (0.0, ref_u, ref_u + 1.5, ref_u + 3.0, ref_u + 5.0, float("inf"))
        if smoke
        else DEFAULT_UTILITY_BINS
    )
    tc_bins = (0.0, 0.05, 0.15, 0.30, 0.50, 1.000001) if smoke else DEFAULT_TAIL_COV_BINS

    seed_runs: List[Dict[str, Any]] = []
    last_me_archive = None
    for s in seeds:
        mutator = StructuredCodeMutator(coding_agent=coding, llm_client=llm_client)
        runner = MAPElitesEvolutionRunner(
            eval_fn=lambda gid, ov, code, _s=int(s): evaluate_genome(f"s{_s}_{gid}", ov, code, _s),
            mutator=mutator,
            tail_cov_bins=tc_bins,
            utility_bins=u_bins,
            ref_point=(ref_u, 0.0),
        )
        sc_arch, sc_curve = runner.run_single_chain_baseline(base_code=base_code, budget=budget, seed=int(s))
        me_arch, me_curve = runner.run_map_elites(base_code=base_code, budget=budget, seed=int(s))
        last_me_archive = me_arch
        sc_sum = sc_arch.to_summary_dict(ref_point=(ref_u, 0.0))
        me_sum = me_arch.to_summary_dict(ref_point=(ref_u, 0.0))
        hv_sc = float(sc_sum["hypervolume"])
        hv_me = float(me_sum["hypervolume"])
        seed_runs.append(
            {
                "seed": int(s),
                "single_chain": {"summary": sc_sum, "hv_curve": sc_curve},
                "map_elites": {"summary": me_sum, "hv_curve": me_curve},
                "hv_gain_abs": round(hv_me - hv_sc, 6),
                "hv_gain_pct": round(((hv_me - hv_sc) / max(hv_sc, 1e-6)) * 100.0, 2) if hv_sc > 0 else None,
            }
        )

    # Blind Judge B audit on last seed's MAP-Elites Pareto frontier
    bj_dir = Path(cfg["paths"].get("blind_judge_dir", Path(cfg["paths"].get("runs_dir", "artifacts/map_elites")) / "blind_judge_b"))
    bj_ckpt = bj_dir / "blind_judge_b.pt"
    if bj_ckpt.exists():
        blind_judge = load_blind_judge(bj_ckpt, device=device)
    else:
        blind_judge, _ = train_blind_judge(cfg, output_dir=bj_dir)

    pareto_blind: List[Dict[str, Any]] = []
    if last_me_archive is not None:
        last_seed = int(seeds[-1])
        for g in last_me_archive.compute_pareto_frontier():
            cache_key = f"s{last_seed}_{g.genome_id}"
            recs = recs_cache.get(cache_key)
            if recs:
                bj_res = evaluate_recommendations_blind_judge(
                    blind_judge, recs, user_features, item_features, item_is_ad, cfg["simulator"], device
                )
                pareto_blind.append(
                    {
                        "genome_id": g.genome_id,
                        "primary_utility": round(g.utility, 6),
                        "tail_cov": round(g.tail_cov, 6),
                        "blind_utility": bj_res["blind_utility"],
                        "blind_hate_rate": bj_res["blind_hate_rate"],
                    }
                )
    bj_rho = (
        compute_spearman_rank_correlation(
            [p["primary_utility"] for p in pareto_blind], [p["blind_utility"] for p in pareto_blind]
        )
        if len(pareto_blind) >= 2
        else None
    )

    best_diff = ""
    if last_me_archive is not None and last_me_archive.elites():
        best_elite = max(last_me_archive.elites(), key=lambda g: last_me_archive.fitness(g))
        best_diff = "\n".join(
            difflib.unified_diff(
                base_code.splitlines(), best_elite.strategy_code.splitlines(),
                fromfile="a/posttrain/evolvable_strategy.py", tofile="b/posttrain/evolvable_strategy.py", lineterm=""
            )
        )

    me_hvs = [r["map_elites"]["summary"]["hypervolume"] for r in seed_runs]
    sc_hvs = [r["single_chain"]["summary"]["hypervolume"] for r in seed_runs]
    me_tcs = [r["map_elites"]["summary"]["max_tail_cov"] for r in seed_runs]
    sc_tcs = [r["single_chain"]["summary"]["max_tail_cov"] for r in seed_runs]
    return {
        "pillar": "A_MAP_Elites_AlphaEvolve",
        "smoke": bool(smoke),
        "mode": f"real_llm_{llm_provider}" if use_llm else "structured_no_llm",
        "budget": int(budget),
        "seeds": [int(s) for s in seeds],
        "tier_summary": tier_summary,
        "sft_anchor": sft_metrics,
        "ref_point": [ref_u, 0.0],
        "aggregate": {
            "single_chain_hv_mean": round(float(np.mean(sc_hvs)), 6),
            "map_elites_hv_mean": round(float(np.mean(me_hvs)), 6),
            "single_chain_max_tail_cov_mean": round(float(np.mean(sc_tcs)), 6),
            "map_elites_max_tail_cov_mean": round(float(np.mean(me_tcs)), 6),
        },
        "blind_judge_b_pareto": {"spearman_rho": bj_rho, "elites": pareto_blind},
        "grid_markdown": last_me_archive.render_grid_markdown() if last_me_archive is not None else "",
        "best_evolved_diff": best_diff,
        "seed_runs": seed_runs,
    }


def format_map_elites_markdown(report: Dict[str, Any]) -> str:
    agg = report["aggregate"]
    bj_rho = report["blind_judge_b_pareto"].get("spearman_rho")
    bj_rho_str = f"{bj_rho:.4f}" if bj_rho is not None else "N/A"
    lines = [
        "# Pillar A — MAP-Elites 2D Quality-Diversity Evolution Report",
        "",
        f"- **Mode**: `{report['mode']}` | **Budget**: `{report['budget']}` | **Seeds**: `{report['seeds']}`",
        f"- **Ref Point**: `{report['ref_point']}` | **SFT Anchor**: `U={report['sft_anchor']['utility']:.4f}, TailCov={report['sft_anchor']['tail_cov']:.4f}`",
        f"- **2D Hypervolume**: Single-Chain=`{agg['single_chain_hv_mean']:.4f}` vs MAP-Elites=`{agg['map_elites_hv_mean']:.4f}`",
        f"- **Max TailCov@10**: Single-Chain=`{agg['single_chain_max_tail_cov_mean']:.4f}` vs MAP-Elites=`{agg['map_elites_max_tail_cov_mean']:.4f}`",
        f"- **Blind Judge B Pareto Rho**: `{bj_rho_str}`",
        "",
        "## 5x5 MAP-Elites Archive Heatmap (Utility / TailCov@10)",
        "",
        report.get("grid_markdown", ""),
        "",
        "## Pareto Frontier (Last Seed)",
        "",
        "| Genome | Op | Utility | TailCov@10 | HateRate | AdRatio |",
        "|:---|:---|---:|---:|---:|---:|",
    ]
    if report["seed_runs"]:
        for g in report["seed_runs"][-1]["map_elites"]["summary"]["pareto_frontier"]:
            lines.append(
                f"| `{g['genome_id']}` | `{g['mutation_op']}` | {g['utility']:.4f} | "
                f"{g['tail_cov']:.4f} | {g['hate_rate']:.5f} | {g['ad_ratio']:.3f} |"
            )
    if report.get("best_evolved_diff"):
        lines.extend(["", "## Best Evolved Code Diff", "", "```diff", report["best_evolved_diff"], "```"])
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
    parser = argparse.ArgumentParser(description="Run Pillar A MAP-Elites 2D Quality-Diversity Evolution.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--budget", type=int, default=None)
    parser.add_argument("--seeds", type=str, default="42")
    parser.add_argument("--no-llm", action="store_true", help="Use zero-API structured AST evolution engine.")
    parser.add_argument("--llm-provider", type=str, choices=["gemini", "openai", "auto"], default="gemini")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=str, default="reports/v10_map_elites")
    args = parser.parse_args()

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    budget = int(args.budget) if args.budget is not None else (6 if args.smoke else 16)
    use_llm = (not args.no_llm) and (not args.smoke)

    if args.smoke and args.config is None:
        with tempfile.TemporaryDirectory(prefix="v10_me_smoke_") as tmp:
            cfg = _build_default_smoke_cfg(Path(tmp))
            report = run_map_elites_benchmark(
                cfg=cfg, budget=budget, seeds=seeds, use_llm=False, llm_provider=args.llm_provider, smoke=True
            )
    else:
        cfg_path = args.config or "configs/p2_smoke.yaml"
        cfg = load_config(cfg_path)
        report = run_map_elites_benchmark(
            cfg=cfg, budget=budget, seeds=seeds, use_llm=use_llm, llm_provider=args.llm_provider, smoke=args.smoke
        )

    json_path, md_path = _resolve_output_paths(args.output)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    save_json(report, json_path)
    md_path.write_text(format_map_elites_markdown(report), encoding="utf-8")
    agg = report["aggregate"]
    print(
        f"[v10_map_elites] mode={report['mode']} budget={budget} | "
        f"HV: Single-Chain={agg['single_chain_hv_mean']:.4f} vs MAP-Elites={agg['map_elites_hv_mean']:.4f} | "
        f"MaxTailCov: Single-Chain={agg['single_chain_max_tail_cov_mean']:.4f} vs MAP-Elites={agg['map_elites_max_tail_cov_mean']:.4f} "
        f"-> {json_path}"
    )


if __name__ == "__main__":
    main()
