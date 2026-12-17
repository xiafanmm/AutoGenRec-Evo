"""P2 Full Benchmark & 4-Ablation Runner: B0/B1/B2-DPO/B2-GRPO and A0~A3 with multi-seed aggregation."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import yaml

from agent_harness.llm_client import MockLLMClient
from agent_harness.orchestrator import AutoResearchOrchestrator
from eval_judge_b.blind_judge import run_blind_judge_audit, train_blind_judge
from models.baselines.ple_rerank import train_and_evaluate_ple_baseline
from models.genrec.train_sft import train_and_evaluate_sft
from models.utils import load_config, load_json, save_json
from posttrain.train_posttrain import run_posttrain

ALL_STAGES = ("b0", "b1", "b2_dpo", "b2_grpo", "a0", "a1", "a2", "a3")
AGENT_STAGE_MAP = {
    "a0": ("A0 (random)", "random"),
    "a1": ("A1 (no_reflection)", "no_reflection"),
    "a2": ("A2 (no_skill)", "no_skill"),
    "a3": ("A3 (full AutoGenRec-Evo)", "full"),
}


def _agg_mean_std(vals: Sequence[Optional[float]]) -> Dict[str, float]:
    clean = [float(v) for v in vals if v is not None and np.isfinite(float(v))]
    if not clean:
        return {"mean": 0.0, "std": 0.0}
    arr = np.asarray(clean, dtype=np.float64)
    ddof = 1 if len(arr) >= 2 else 0
    return {
        "mean": round(float(arr.mean()), 6),
        "std": round(float(arr.std(ddof=ddof)), 6),
    }


def aggregate_ragged_curves(
    curves: Sequence[Sequence[Optional[float]]],
) -> tuple[List[Optional[float]], List[Optional[float]]]:
    """Forward-fill ragged per-seed curves and aggregate with masked unbiased std (ddof=1 for n>=2)."""
    non_empty = [list(c) for c in curves if len(c) > 0]
    if not non_empty:
        return [], []
    max_len = max(len(c) for c in non_empty)
    padded = [c + [c[-1]] * (max_len - len(c)) for c in non_empty]
    mean_c: List[Optional[float]] = []
    std_c: List[Optional[float]] = []
    for col in range(max_len):
        valid = [float(row[col]) for row in padded if row[col] is not None and np.isfinite(float(row[col]))]
        if not valid:
            mean_c.append(None)
            std_c.append(None)
        else:
            arr = np.asarray(valid, dtype=np.float64)
            ddof = 1 if len(arr) >= 2 else 0
            mean_c.append(round(float(arr.mean()), 6))
            std_c.append(round(float(arr.std(ddof=ddof)), 6))
    return mean_c, std_c


def _extract_model_metrics(report: Dict[str, Any]) -> Dict[str, Any]:
    off = report["offline"]
    sab = report["simulated_ab"]
    gr = report["guardrails"]
    return {
        "ndcg_at_10": float(off["ndcg_at_10"]),
        "hr_at_10": float(off["hr_at_10"]),
        "ips_ndcg_at_10": float(off["ips_ndcg_at_10"]),
        "composite_utility": float(sab["composite_utility"]),
        "sim_watch_time": float(sab["sim_watch_time"]),
        "sim_ecpm": float(sab["sim_ecpm"]),
        "hate_rate": float(sab["hate_rate"]),
        "ad_ratio": float(sab["ad_ratio"]),
        "guardrails_passed": bool(gr["all_passed"]),
    }


def _aggregate_model_runs(per_seed: List[Dict[str, Any]]) -> Dict[str, Any]:
    keys = (
        "ndcg_at_10",
        "hr_at_10",
        "ips_ndcg_at_10",
        "composite_utility",
        "sim_watch_time",
        "sim_ecpm",
        "hate_rate",
        "ad_ratio",
    )
    agg = {k: _agg_mean_std([r[k] for r in per_seed]) for k in keys}
    agg["guardrails_all_passed"] = all(r["guardrails_passed"] for r in per_seed)
    agg["num_seeds"] = len(per_seed)
    return agg


def analyze_agent_trajectory(
    trajectory_path: Path, target_utility: Optional[float] = None
) -> Dict[str, Any]:
    """Compute Keep Rate (early vs late), Time-to-Target, running best utility curve, and best metrics."""
    records: List[Dict[str, Any]] = []
    if trajectory_path.exists():
        with open(trajectory_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))

    n = len(records)
    mid = max(1, n // 2)
    early = records[:mid]
    late = records[mid:] if n > 1 else records

    early_kr = sum(1 for r in early if r.get("decision") == "KEEP") / max(1, len(early))
    late_kr = sum(1 for r in late if r.get("decision") == "KEEP") / max(1, len(late))
    overall_kr = sum(1 for r in records if r.get("decision") == "KEEP") / max(1, n)

    best_curve: List[Optional[float]] = []
    round_best_recs_paths: List[Optional[str]] = []
    running_best = -1e9
    best_record: Optional[Dict[str, Any]] = None
    running_best_recs: Optional[str] = None
    ttt_round: Optional[int] = None
    ttt_gpu_hours: Optional[float] = None

    for idx, rec in enumerate(records, start=1):
        ev = rec.get("eval_report", {})
        sab = ev.get("simulated_ab", {})
        util = sab.get("composite_utility")
        if util is not None and ev.get("guardrails", {}).get("all_passed", False):
            u_val = float(util)
            if u_val > running_best:
                running_best = u_val
                best_record = rec
                m_path = ev.get("metrics_path")
                if m_path:
                    cand_recs = Path(m_path).parent / "recommendations.json"
                    if cand_recs.exists():
                        running_best_recs = str(cand_recs)
            if target_utility is not None and ttt_round is None and u_val >= target_utility:
                ttt_round = idx
                ttt_gpu_hours = float(rec.get("gpu_hours_cumulative", 0.0))
        best_curve.append(round(running_best, 6) if running_best > -1e8 else None)
        round_best_recs_paths.append(running_best_recs)

    best_metrics = None
    best_recs_path: Optional[str] = None
    if best_record is not None:
        ev = best_record["eval_report"]
        best_metrics = _extract_model_metrics(
            {
                "offline": ev["offline"],
                "simulated_ab": ev["simulated_ab"],
                "guardrails": ev["guardrails"],
            }
        )
        m_path = ev.get("metrics_path")
        if m_path:
            cand_recs = Path(m_path).parent / "recommendations.json"
            if cand_recs.exists():
                best_recs_path = str(cand_recs)

    return {
        "rounds": n,
        "overall_keep_rate": round(float(overall_kr), 4),
        "early_keep_rate": round(float(early_kr), 4),
        "late_keep_rate": round(float(late_kr), 4),
        "time_to_target_round": ttt_round,
        "time_to_target_gpu_hours": round(ttt_gpu_hours, 6) if ttt_gpu_hours is not None else None,
        "best_utility_curve": best_curve,
        "best_metrics": best_metrics,
        "best_recommendations_path": best_recs_path,
        "round_best_recommendations_paths": round_best_recs_paths,
        "gpu_hours_total": float(records[-1].get("gpu_hours_cumulative", 0.0)) if records else 0.0,
    }


def compute_fair_round_and_paired_stats(
    summary: Dict[str, Any],
    fair_round: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute fair-round utility cutoffs (default min(rounds)) and multi-seed paired deltas."""
    ablations = summary.get("ablations", {})
    present_keys = [k for k in ("a0", "a1", "a2", "a3") if k in ablations]
    if not present_keys:
        return summary

    # Determine fair_round = explicit override or min(rounds) across present ablation groups
    group_min_rounds: List[int] = []
    for k in present_keys:
        ab = ablations[k]
        per_seed_curves = ab.get("per_seed_curves") or {}
        if per_seed_curves:
            lengths = [len(c) for c in per_seed_curves.values() if c]
            if lengths:
                group_min_rounds.append(min(lengths))
        else:
            curve = ab.get("best_utility_curve") or []
            if curve:
                group_min_rounds.append(len(curve))

    auto_fair = min(group_min_rounds) if group_min_rounds else 1
    eff_fair = max(1, int(fair_round)) if fair_round is not None else auto_fair
    summary["fair_round"] = eff_fair

    # Populate best_utility_at_fair_round & final_best_utility per ablation
    for k in present_keys:
        ab = ablations[k]
        per_seed_curves = ab.get("per_seed_curves") or {}
        if per_seed_curves:
            fair_vals: List[float] = []
            final_vals: List[float] = []
            per_seed_fair: Dict[str, float] = {}
            per_seed_final: Dict[str, float] = {}
            for s_key, curve in sorted(per_seed_curves.items(), key=lambda kv: int(kv[0])):
                if not curve:
                    continue
                idx = min(eff_fair, len(curve)) - 1
                fv_raw = curve[idx]
                lv_raw = curve[-1]
                if fv_raw is not None:
                    fv = float(fv_raw)
                    fair_vals.append(fv)
                    per_seed_fair[str(s_key)] = round(fv, 6)
                if lv_raw is not None:
                    lv = float(lv_raw)
                    final_vals.append(lv)
                    per_seed_final[str(s_key)] = round(lv, 6)
            ab["best_utility_at_fair_round"] = _agg_mean_std(fair_vals)
            ab["final_best_utility"] = _agg_mean_std(final_vals)
            ab["per_seed_fair_round_utility"] = per_seed_fair
            ab["per_seed_final_utility"] = per_seed_final
        else:
            curve = ab.get("best_utility_curve") or []
            if curve:
                idx = min(eff_fair, len(curve)) - 1
                ab["best_utility_at_fair_round"] = _agg_mean_std([curve[idx]])
                ab["final_best_utility"] = _agg_mean_std([curve[-1]])
            elif ab.get("best_metrics_agg"):
                u = ab["best_metrics_agg"]["composite_utility"]
                ab["best_utility_at_fair_round"] = dict(u)
                ab["final_best_utility"] = dict(u)

        # W3: extract fair-round-best recommendation paths per ablation group
        per_seed_round_recs = ab.get("per_seed_round_rec_paths") or {}
        if per_seed_round_recs:
            fr_paths: List[str] = []
            for _s_key, r_paths in sorted(per_seed_round_recs.items(), key=lambda kv: int(kv[0])):
                if not r_paths:
                    continue
                idx = min(eff_fair, len(r_paths)) - 1
                if r_paths[idx]:
                    fr_paths.append(str(r_paths[idx]))
            ab["fair_round_rec_paths"] = fr_paths
            summary.setdefault("fair_round_rec_paths", {})[k] = fr_paths

    # Mirror static model rec_paths into fair_round_rec_paths so Blind Judge B can rank all systems
    for m_key, m_paths in summary.get("rec_paths", {}).items():
        if m_key not in ablations:
            summary.setdefault("fair_round_rec_paths", {})[m_key] = list(m_paths)

    # Multi-seed paired comparisons: A3 vs A0, A3 vs A2 (and A3 vs A1 if present)
    paired: Dict[str, Any] = {}
    a3 = ablations.get("a3")
    if a3 and isinstance(a3.get("per_seed_final_utility"), dict) and len(a3["per_seed_final_utility"]) >= 2:
        for ref_key in ("a0", "a1", "a2"):
            ref = ablations.get(ref_key)
            if not ref or not isinstance(ref.get("per_seed_final_utility"), dict):
                continue
            common_seeds = sorted(
                set(a3["per_seed_final_utility"].keys()) & set(ref["per_seed_final_utility"].keys()),
                key=lambda x: int(x),
            )
            if len(common_seeds) < 2:
                continue
            final_deltas = [
                round(float(a3["per_seed_final_utility"][s]) - float(ref["per_seed_final_utility"][s]), 6)
                for s in common_seeds
            ]
            fair_deltas = [
                round(
                    float(a3["per_seed_fair_round_utility"][s]) - float(ref["per_seed_fair_round_utility"][s]),
                    6,
                )
                for s in common_seeds
                if s in a3.get("per_seed_fair_round_utility", {})
                and s in ref.get("per_seed_fair_round_utility", {})
            ]
            f_agg = _agg_mean_std(final_deltas)
            fr_agg = _agg_mean_std(fair_deltas) if fair_deltas else f_agg
            paired[f"a3_vs_{ref_key}"] = {
                "num_paired_seeds": len(common_seeds),
                "paired_delta_mean": f_agg["mean"],
                "paired_delta_std": f_agg["std"],
                "fair_round_paired_delta_mean": fr_agg["mean"],
                "fair_round_paired_delta_std": fr_agg["std"],
                "per_seed_deltas": {s: d for s, d in zip(common_seeds, final_deltas)},
                "per_seed_fair_round_deltas": {s: d for s, d in zip(common_seeds, fair_deltas)},
            }
    summary["paired_comparisons"] = paired
    return summary


def _fmt_ms(d: Dict[str, float], multi_seed: bool, digits: int = 4) -> str:
    if not multi_seed:
        return f"{d['mean']:.{digits}f}"
    return f"{d['mean']:.{digits}f} ± {d['std']:.{digits}f}"


def render_ablation_markdown(summary: Dict[str, Any]) -> str:
    """Render clean Markdown tables for Model Comparison (B0~Ours) and Agent Ablations (A0~A3)."""
    seeds = summary.get("seeds", [42])
    multi = len(seeds) > 1
    lines: List[str] = [
        "# AutoGenRec-Evo P2 对比实验与消融汇总表",
        "",
        f"- **Seeds**: `{seeds}` | **Ablation Rounds**: `{summary.get('ablation_rounds')}` | **Mock LLM**: `{summary.get('mock_llm')}`",
        "",
        "## 1. 模型侧对比（B0 PLE vs B1 SFT vs B2 DPO/GRPO vs Ours A3）",
        "",
        "| 模型 | NDCG@10 | HR@10 | IPS-NDCG@10 | Composite Utility | Sim-WatchTime | Sim-eCPM | Hate Rate | Ad Ratio | Guardrails |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    model_rows = [
        ("B0 (PLE + 规则混排)", summary.get("models", {}).get("b0")),
        ("B1 (GenRec-SFT)", summary.get("models", {}).get("b1")),
        ("B2-DPO (GenRec-DPO)", summary.get("models", {}).get("b2_dpo")),
        ("B2-GRPO (GenRec-GRPO)", summary.get("models", {}).get("b2_grpo")),
    ]
    a3 = summary.get("ablations", {}).get("a3")
    if a3 and a3.get("best_metrics_agg"):
        model_rows.append(("Ours (A3 AutoGenRec-Evo)", a3["best_metrics_agg"]))

    for label, row in model_rows:
        if not row:
            continue
        gr_str = "PASS" if row.get("guardrails_all_passed", False) else "FAIL"
        lines.append(
            f"| {label} | {_fmt_ms(row['ndcg_at_10'], multi)} | {_fmt_ms(row['hr_at_10'], multi)} | "
            f"{_fmt_ms(row['ips_ndcg_at_10'], multi)} | **{_fmt_ms(row['composite_utility'], multi)}** | "
            f"{_fmt_ms(row['sim_watch_time'], multi, 2)} | {_fmt_ms(row['sim_ecpm'], multi, 3)} | "
            f"{_fmt_ms(row['hate_rate'], multi)} | {_fmt_ms(row['ad_ratio'], multi, 3)} | {gr_str} |"
        )

    fair_round = summary.get("fair_round")
    lines.extend(
        [
            "",
            "## 2. Agent 侧消融对比（A0 Random vs A1 No-Reflection vs A2 No-Skill vs A3 Full）",
            "",
            f"- **同预算公平对比轮次 (`fair_round`)**: `{fair_round}`" if fair_round is not None else "",
            "",
            "| 消融组 | Best Utility@FairRound | Final Best Utility | Early Keep Rate | Late Keep Rate | Overall Keep Rate | Skills Count | Time-to-Target (Round) | GPU-Hours |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for key in ("a0", "a1", "a2", "a3"):
        ab = summary.get("ablations", {}).get(key)
        if not ab:
            continue
        bm = ab.get("best_metrics_agg")
        fair_u = ab.get("best_utility_at_fair_round")
        final_u = ab.get("final_best_utility") or (bm["composite_utility"] if bm else None)
        fair_s = _fmt_ms(fair_u, multi) if fair_u else (_fmt_ms(final_u, multi) if final_u else "N/A")
        final_s = _fmt_ms(final_u, multi) if final_u else "N/A"
        ttt = ab.get("time_to_target_round_mean")
        reached = ab.get("ttt_reached_seeds")
        total_s = ab.get("ttt_total_seeds")
        if ttt is None:
            ttt_s = f"N/A ({reached}/{total_s})" if (reached is not None and total_s is not None) else "N/A"
        elif reached is not None and total_s is not None:
            ttt_s = f"{ttt:.1f} ({reached}/{total_s})"
        else:
            ttt_s = f"{ttt:.1f}"
        lines.append(
            f"| {ab['label']} | **{fair_s}** | **{final_s}** | {_fmt_ms(ab['early_keep_rate'], multi, 3)} | "
            f"{_fmt_ms(ab['late_keep_rate'], multi, 3)} | {_fmt_ms(ab['overall_keep_rate'], multi, 3)} | "
            f"{ab['skills_count_mean']:.1f} | {ttt_s} | {ab['gpu_hours_mean']:.4f} |"
        )

    paired = summary.get("paired_comparisons") or {}
    if paired:
        lines.extend(
            [
                "",
                "## 3. 多 Seed 配对提升统计（A3 vs Baselines）",
                "",
                "| 对比项 | Paired Seeds | Final `paired_delta_mean` ± std | Fair-Round `paired_delta_mean` ± std |",
                "| :--- | :---: | :---: | :---: |",
            ]
        )
        for comp_key, comp in paired.items():
            lines.append(
                f"| `{comp_key}` | {comp['num_paired_seeds']} | "
                f"{comp['paired_delta_mean']:+.4f} ± {comp['paired_delta_std']:.4f} | "
                f"{comp['fair_round_paired_delta_mean']:+.4f} ± {comp['fair_round_paired_delta_std']:.4f} |"
            )

    blind = summary.get("blind_judge_b") or {}
    if blind and blind.get("systems"):
        lines.extend(
            [
                "",
                f"## 4. 独立异构盲评裁判 B 交叉检验（{blind.get('arch', 'DCNv2-CrossNet+ResGLU')}）",
                "",
                f"- **Spearman 排序相关系数 $\\rho$**: **`{blind.get('spearman_rho', 0.0):.4f}`**（独立于 RL 训练，检验无 Goodhart / Reward Hacking）",
                "",
                "| 系统 | Primary Utility | Primary Rank | Blind Judge B Utility | Blind Rank |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for sys_key, sdata in blind["systems"].items():
            pu = sdata.get("primary_utility")
            pu_s = f"{pu:.4f}" if pu is not None else "N/A"
            bu_s = _fmt_ms(sdata["blind_utility"], multi)
            pr = sdata.get("primary_rank", "N/A")
            br = sdata.get("blind_rank", "N/A")
            lines.append(f"| `{sys_key}` | {pu_s} | {pr} | **{bu_s}** | {br} |")

    return "\n".join(lines) + "\n"


def run_p2_ablations(
    config_path: str | Path,
    stages: Sequence[str] = ALL_STAGES,
    seeds: Optional[Sequence[int]] = None,
    ablation_rounds: Optional[int] = None,
    fair_round: Optional[int] = None,
    with_blind_judge: bool = False,
    mock_llm: bool = True,
    dry_run_git: bool = True,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    base_cfg = load_config(config_path)
    p2_cfg = base_cfg.get("p2", {})
    seed_list = list(seeds) if seeds else [int(s) for s in p2_cfg.get("seeds", [42])]
    n_rounds = int(ablation_rounds or p2_cfg.get("ablation_rounds", 3))
    out_dir = Path(output_dir or base_cfg["paths"].get("p2_output_dir", "artifacts/p2_ablation"))
    out_dir.mkdir(parents=True, exist_ok=True)

    # Snapshot evolvable_strategy.py so every seed/ablation starts clean and repo stays clean
    evo_path = Path("posttrain/evolvable_strategy.py")
    evo_orig_content = evo_path.read_text(encoding="utf-8") if evo_path.exists() else None

    summary_path = out_dir / "ablation_summary.json"
    existing_summary = summary_path.exists()
    summary: Dict[str, Any] = (
        load_json(summary_path)
        if existing_summary
        else {"models": {}, "ablations": {}, "trajectories": {}, "rec_paths": {}}
    )
    summary.setdefault("rec_paths", {})
    stage_set = set(s.lower() for s in stages)
    is_partial_resume = existing_summary and stage_set != set(ALL_STAGES)

    if not is_partial_resume:
        summary["config_path"] = str(config_path)
        summary["seeds"] = seed_list
        summary["ablation_rounds"] = n_rounds
        summary["mock_llm"] = mock_llm
    else:
        # Preserve original metadata on --stages partial resume while recording resume history
        summary.setdefault("config_path", str(config_path))
        summary.setdefault("seeds", seed_list)
        summary.setdefault("ablation_rounds", n_rounds)
        summary.setdefault("mock_llm", mock_llm)
        summary.setdefault("resume_history", []).append(
            {"stages": sorted(stage_set), "seeds": seed_list, "ablation_rounds": n_rounds}
        )

    try:
        # 1. Model Baselines (B0, B1, B2-DPO, B2-GRPO)
        for stage_key in ("b0", "b1", "b2_dpo", "b2_grpo"):
            if stage_key not in stage_set:
                continue
            per_seed: List[Dict[str, Any]] = []
            stage_rec_paths: List[str] = []
            for s in seed_list:
                cfg_s = copy.deepcopy(base_cfg)
                cfg_s["seed"] = int(s)
                stage_dir = out_dir / stage_key / f"seed_{s}"
                if stage_key == "b0":
                    rep = train_and_evaluate_ple_baseline(cfg_s, output_dir=stage_dir)
                elif stage_key == "b1":
                    rep = train_and_evaluate_sft(cfg_s, output_dir=stage_dir)
                elif stage_key == "b2_dpo":
                    rep = run_posttrain(cfg_s, method="dpo", output_dir=stage_dir)
                else:
                    rep = run_posttrain(cfg_s, method="grpo", output_dir=stage_dir)
                per_seed.append(_extract_model_metrics(rep))
                rec_p = stage_dir / "recommendations.json"
                if rec_p.exists():
                    stage_rec_paths.append(str(rec_p))
            summary["models"][stage_key] = _aggregate_model_runs(per_seed)
            summary["rec_paths"][stage_key] = stage_rec_paths
            save_json(summary, summary_path)

        # Determine target utility for Time-to-Target (prefer B1 SFT or B0 PLE baseline utility)
        target_util: Optional[float] = None
        if "b1" in summary["models"]:
            target_util = float(summary["models"]["b1"]["composite_utility"]["mean"])
        elif "b0" in summary["models"]:
            target_util = float(summary["models"]["b0"]["composite_utility"]["mean"])

        # 2. Agent Ablations (A0~A3)
        for a_key in ("a0", "a1", "a2", "a3"):
            if a_key not in stage_set:
                continue
            label, mode = AGENT_STAGE_MAP[a_key]
            early_krs, late_krs, overall_krs = [], [], []
            skill_cnts, gpu_hrs, ttt_rounds = [], [], []
            best_metrics_list: List[Dict[str, Any]] = []
            curves: List[List[Optional[float]]] = []
            per_seed_curves: Dict[str, List[Optional[float]]] = {}
            per_seed_round_rec_paths: Dict[str, List[Optional[str]]] = {}
            traj_paths: List[str] = []
            ab_rec_paths: List[str] = []

            for s in seed_list:
                # Reset evolvable_strategy.py before each seed run for clean isolation
                if evo_orig_content is not None:
                    evo_path.write_text(evo_orig_content, encoding="utf-8")

                run_dir = out_dir / a_key / f"seed_{s}"
                # Clean fresh seed run dir to keep ablation trajectories unmixed
                if (run_dir / "trajectory.jsonl").exists():
                    (run_dir / "trajectory.jsonl").unlink()
                if (run_dir / "best_state.json").exists():
                    (run_dir / "best_state.json").unlink()
                if (run_dir / "episodic_memory.jsonl").exists():
                    (run_dir / "episodic_memory.jsonl").unlink()
                if (run_dir / "skill_library.json").exists():
                    (run_dir / "skill_library.json").unlink()

                cfg_s = copy.deepcopy(base_cfg)
                cfg_s["seed"] = int(s)
                seed_cfg_path = out_dir / f"cfg_{a_key}_seed_{s}.yaml"
                with open(seed_cfg_path, "w", encoding="utf-8") as f:
                    yaml.safe_dump(cfg_s, f, sort_keys=False, allow_unicode=True)

                orch = AutoResearchOrchestrator(
                    config_path=seed_cfg_path,
                    ablation_mode=mode,
                    mock_llm=mock_llm,
                    llm_client=(
                        MockLLMClient(seed=int(s), target_config_path=str(config_path))
                        if mock_llm
                        else None
                    ),
                    dry_run_git=dry_run_git,
                    runs_dir_override=run_dir,
                )
                orch_sum = orch.run(num_rounds=n_rounds)
                traj_p = Path(orch_sum["trajectory_path"])
                traj_paths.append(str(traj_p))

                diag = analyze_agent_trajectory(traj_p, target_utility=target_util)
                early_krs.append(diag["early_keep_rate"])
                late_krs.append(diag["late_keep_rate"])
                overall_krs.append(diag["overall_keep_rate"])
                skill_cnts.append(int(orch_sum.get("skills_count", 0)))
                gpu_hrs.append(float(orch_sum.get("gpu_hours_used", 0.0)))
                if diag["time_to_target_round"] is not None:
                    ttt_rounds.append(int(diag["time_to_target_round"]))
                if diag["best_metrics"] is not None:
                    best_metrics_list.append(diag["best_metrics"])
                if diag["best_utility_curve"]:
                    curves.append(diag["best_utility_curve"])
                    per_seed_curves[str(s)] = diag["best_utility_curve"]
                if diag.get("round_best_recommendations_paths"):
                    per_seed_round_rec_paths[str(s)] = diag["round_best_recommendations_paths"]
                if diag.get("best_recommendations_path"):
                    ab_rec_paths.append(str(diag["best_recommendations_path"]))

            # Forward-fill ragged curves (e.g. when a seed stops early due to GPU-hour fuse)
            mean_curve, std_curve = aggregate_ragged_curves(curves)
            ttt_reached = len(ttt_rounds)
            ttt_total = len(seed_list)
            summary["ablations"][a_key] = {
                "label": label,
                "ablation_mode": mode,
                "early_keep_rate": _agg_mean_std(early_krs),
                "late_keep_rate": _agg_mean_std(late_krs),
                "overall_keep_rate": _agg_mean_std(overall_krs),
                "skills_count_mean": round(float(np.mean(skill_cnts)), 2) if skill_cnts else 0.0,
                "gpu_hours_mean": round(float(np.mean(gpu_hrs)), 6) if gpu_hrs else 0.0,
                "time_to_target_round_mean": round(float(np.mean(ttt_rounds)), 2) if ttt_rounds else None,
                "ttt_reached_seeds": ttt_reached,
                "ttt_total_seeds": ttt_total,
                "ttt_reached_rate": round(float(ttt_reached / max(1, ttt_total)), 4),
                "best_utility_curve": mean_curve,
                "best_utility_curve_std": std_curve,
                "per_seed_curves": per_seed_curves,
                "per_seed_round_rec_paths": per_seed_round_rec_paths,
                "best_metrics_agg": _aggregate_model_runs(best_metrics_list) if best_metrics_list else None,
                "trajectory_paths": traj_paths,
            }
            summary["trajectories"][a_key] = traj_paths
            summary["rec_paths"][a_key] = ab_rec_paths
            save_json(summary, summary_path)

        compute_fair_round_and_paired_stats(summary, fair_round=fair_round)

        if with_blind_judge:
            fair_primary_utils: Dict[str, float] = {}
            final_primary_utils: Dict[str, float] = {}
            for m_key, m_val in summary.get("models", {}).items():
                if m_val and "composite_utility" in m_val:
                    u = float(m_val["composite_utility"]["mean"])
                    fair_primary_utils[m_key] = u
                    final_primary_utils[m_key] = u
            for a_key, a_val in summary.get("ablations", {}).items():
                if not a_val:
                    continue
                if a_val.get("best_utility_at_fair_round"):
                    fair_primary_utils[a_key] = float(a_val["best_utility_at_fair_round"]["mean"])
                if a_val.get("final_best_utility"):
                    final_primary_utils[a_key] = float(a_val["final_best_utility"]["mean"])
                elif a_val.get("best_metrics_agg"):
                    final_primary_utils[a_key] = float(a_val["best_metrics_agg"]["composite_utility"]["mean"])

            judge_dir = out_dir / "blind_judge_b"
            judge, judge_meta = train_blind_judge(base_cfg, output_dir=judge_dir)
            fair_rec_map = summary.get("fair_round_rec_paths") or summary.get("rec_paths", {})
            final_rec_map = summary.get("rec_paths", {})

            fair_report = run_blind_judge_audit(
                cfg=base_cfg,
                system_rec_paths=fair_rec_map,
                primary_utilities=fair_primary_utils,
                output_dir=judge_dir,
                judge=judge,
                judge_meta=judge_meta,
            )
            fair_report["eval_scope"] = "fair_round_best"
            fair_report["fair_round"] = summary.get("fair_round")

            final_report = run_blind_judge_audit(
                cfg=base_cfg,
                system_rec_paths=final_rec_map,
                primary_utilities=final_primary_utils,
                output_dir=None,
                judge=judge,
                judge_meta=judge_meta,
            )
            final_report["eval_scope"] = "final_best"
            fair_report["final_best_spearman_rho"] = final_report["spearman_rho"]
            summary["blind_judge_b"] = fair_report
            summary["blind_judge_b_final_best"] = final_report

        save_json(summary, summary_path)
    finally:
        if evo_orig_content is not None:
            evo_path.write_text(evo_orig_content, encoding="utf-8")

    md = render_ablation_markdown(summary)
    (out_dir / "ablation_table.md").write_text(md, encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run P2 model comparison and 4-ablation benchmarks.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument(
        "--stages",
        type=str,
        default="all",
        help="Comma-separated subset of b0,b1,b2_dpo,b2_grpo,a0,a1,a2,a3 or 'all'.",
    )
    parser.add_argument("--seeds", type=str, default=None, help="Comma-separated seeds, e.g. 42,1024,2026")
    parser.add_argument("--rounds", type=int, default=None, help="Override ablation rounds.")
    parser.add_argument(
        "--fair-round",
        type=int,
        default=None,
        help="Fair comparison cutoff round (defaults to min(rounds) across ablation groups).",
    )
    parser.add_argument(
        "--with-blind-judge",
        action="store_true",
        help="Train independent Blind Judge B (DCN-v2+ResGLU) and compute Spearman rank consistency.",
    )
    parser.add_argument("--mock-llm", action="store_true")
    parser.add_argument("--dry-run-git", action="store_true")
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    stages = ALL_STAGES if args.stages.strip().lower() == "all" else [s.strip() for s in args.stages.split(",") if s.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()] if args.seeds else None

    summary = run_p2_ablations(
        config_path=args.config,
        stages=stages,
        seeds=seeds,
        ablation_rounds=args.rounds,
        fair_round=args.fair_round,
        with_blind_judge=args.with_blind_judge,
        mock_llm=args.mock_llm,
        dry_run_git=args.dry_run_git,
        output_dir=Path(args.output_dir) if args.output_dir else None,
    )
    out_dir = Path(args.output_dir or load_config(args.config)["paths"].get("p2_output_dir", "artifacts/p2_ablation"))
    print((out_dir / "ablation_table.md").read_text(encoding="utf-8"))
    print(f"[p2_ablations] Summary saved to {out_dir / 'ablation_summary.json'}")


if __name__ == "__main__":
    main()
