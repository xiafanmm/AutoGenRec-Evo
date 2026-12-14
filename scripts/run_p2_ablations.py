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


def _agg_mean_std(vals: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 0:
        return {"mean": 0.0, "std": 0.0}
    return {
        "mean": round(float(arr.mean()), 6),
        "std": round(float(arr.std(ddof=0)), 6),
    }


def aggregate_ragged_curves(
    curves: Sequence[Sequence[float]],
) -> tuple[List[float], List[float]]:
    """Forward-fill ragged per-seed utility curves to max length and return (mean_curve, std_curve)."""
    non_empty = [list(c) for c in curves if len(c) > 0]
    if not non_empty:
        return [], []
    max_len = max(len(c) for c in non_empty)
    padded = np.asarray(
        [c + [c[-1]] * (max_len - len(c)) for c in non_empty],
        dtype=np.float64,
    )
    mean_c = [round(float(x), 6) for x in padded.mean(axis=0)]
    std_c = [round(float(x), 6) for x in padded.std(axis=0, ddof=0)]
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

    best_curve: List[float] = []
    running_best = -1e9
    best_record: Optional[Dict[str, Any]] = None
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
            if target_utility is not None and ttt_round is None and u_val >= target_utility:
                ttt_round = idx
                ttt_gpu_hours = float(rec.get("gpu_hours_cumulative", 0.0))
        best_curve.append(round(running_best, 6) if running_best > -1e8 else 0.0)

    best_metrics = None
    if best_record is not None:
        ev = best_record["eval_report"]
        best_metrics = _extract_model_metrics(
            {
                "offline": ev["offline"],
                "simulated_ab": ev["simulated_ab"],
                "guardrails": ev["guardrails"],
            }
        )

    return {
        "rounds": n,
        "overall_keep_rate": round(float(overall_kr), 4),
        "early_keep_rate": round(float(early_kr), 4),
        "late_keep_rate": round(float(late_kr), 4),
        "time_to_target_round": ttt_round,
        "time_to_target_gpu_hours": round(ttt_gpu_hours, 6) if ttt_gpu_hours is not None else None,
        "best_utility_curve": best_curve,
        "best_metrics": best_metrics,
        "gpu_hours_total": float(records[-1].get("gpu_hours_cumulative", 0.0)) if records else 0.0,
    }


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

    lines.extend(
        [
            "",
            "## 2. Agent 侧消融对比（A0 Random vs A1 No-Reflection vs A2 No-Skill vs A3 Full）",
            "",
            "| 消融组 | Best Utility | Early Keep Rate | Late Keep Rate | Overall Keep Rate | Skills Count | Time-to-Target (Round) | GPU-Hours |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for key in ("a0", "a1", "a2", "a3"):
        ab = summary.get("ablations", {}).get(key)
        if not ab:
            continue
        bm = ab.get("best_metrics_agg")
        util_s = _fmt_ms(bm["composite_utility"], multi) if bm else "N/A"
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
            f"| {ab['label']} | **{util_s}** | {_fmt_ms(ab['early_keep_rate'], multi, 3)} | "
            f"{_fmt_ms(ab['late_keep_rate'], multi, 3)} | {_fmt_ms(ab['overall_keep_rate'], multi, 3)} | "
            f"{ab['skills_count_mean']:.1f} | {ttt_s} | {ab['gpu_hours_mean']:.4f} |"
        )

    return "\n".join(lines) + "\n"


def run_p2_ablations(
    config_path: str | Path,
    stages: Sequence[str] = ALL_STAGES,
    seeds: Optional[Sequence[int]] = None,
    ablation_rounds: Optional[int] = None,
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

    summary_path = out_dir / "ablation_summary.json"
    existing_summary = summary_path.exists()
    summary: Dict[str, Any] = (
        load_json(summary_path)
        if existing_summary
        else {"models": {}, "ablations": {}, "trajectories": {}}
    )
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

    # 1. Model Baselines (B0, B1, B2-DPO, B2-GRPO)
    for stage_key in ("b0", "b1", "b2_dpo", "b2_grpo"):
        if stage_key not in stage_set:
            continue
        per_seed: List[Dict[str, Any]] = []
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
        summary["models"][stage_key] = _aggregate_model_runs(per_seed)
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
        curves: List[List[float]] = []
        traj_paths: List[str] = []

        for s in seed_list:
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
            "best_metrics_agg": _aggregate_model_runs(best_metrics_list) if best_metrics_list else None,
            "trajectory_paths": traj_paths,
        }
        summary["trajectories"][a_key] = traj_paths
        save_json(summary, summary_path)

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
        mock_llm=args.mock_llm,
        dry_run_git=args.dry_run_git,
        output_dir=Path(args.output_dir) if args.output_dir else None,
    )
    out_dir = Path(args.output_dir or load_config(args.config)["paths"].get("p2_output_dir", "artifacts/p2_ablation"))
    print((out_dir / "ablation_table.md").read_text(encoding="utf-8"))
    print(f"[p2_ablations] Summary saved to {out_dir / 'ablation_summary.json'}")


if __name__ == "__main__":
    main()
