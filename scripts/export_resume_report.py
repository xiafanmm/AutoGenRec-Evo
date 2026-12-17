"""Export publication/resume-ready matplotlib figures and Case Studies from P2 ablation results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from models.utils import load_json


def _plot_pareto_frontier(summary: Dict[str, Any], out_path: Path) -> None:
    points: List[Dict[str, Any]] = []
    name_map = [
        ("B0 (PLE)", summary.get("models", {}).get("b0")),
        ("B1 (SFT)", summary.get("models", {}).get("b1")),
        ("B2-DPO", summary.get("models", {}).get("b2_dpo")),
        ("B2-GRPO", summary.get("models", {}).get("b2_grpo")),
    ]
    a3 = summary.get("ablations", {}).get("a3")
    if a3 and a3.get("best_metrics_agg"):
        name_map.append(("Ours (A3)", a3["best_metrics_agg"]))

    for label, row in name_map:
        if not row:
            continue
        points.append(
            {
                "label": label,
                "watch": float(row["sim_watch_time"]["mean"]),
                "ecpm": float(row["sim_ecpm"]["mean"]),
                "hate": float(row["hate_rate"]["mean"]),
                "util": float(row["composite_utility"]["mean"]),
            }
        )

    fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=300)
    if points:
        xs = np.array([p["watch"] for p in points])
        ys = np.array([p["ecpm"] for p in points])
        hates = np.array([p["hate"] for p in points])

        sc = ax.scatter(
            xs,
            ys,
            c=hates,
            cmap="RdYlGn_r",
            s=170,
            edgecolors="#1f2937",
            linewidths=1.2,
            zorder=4,
        )
        cbar = fig.colorbar(sc, ax=ax)
        cbar.set_label("Hate Rate (lower is better)", fontsize=9)

        # Compute non-dominated Pareto front (maximize watch & ecpm)
        pareto_pts = []
        for i, p in enumerate(points):
            dominated = any(
                (q["watch"] >= p["watch"] and q["ecpm"] >= p["ecpm"])
                and (q["watch"] > p["watch"] or q["ecpm"] > p["ecpm"])
                for j, q in enumerate(points)
                if i != j
            )
            if not dominated:
                pareto_pts.append(p)
        pareto_pts.sort(key=lambda d: d["watch"])
        if len(pareto_pts) >= 2:
            ax.plot(
                [p["watch"] for p in pareto_pts],
                [p["ecpm"] for p in pareto_pts],
                linestyle="--",
                color="#2563eb",
                linewidth=1.5,
                alpha=0.8,
                label="Pareto Frontier",
                zorder=3,
            )

        for p in points:
            ax.annotate(
                f"{p['label']}\n(U={p['util']:.2f}, H={p['hate']:.3f})",
                (p["watch"], p["ecpm"]),
                textcoords="offset points",
                xytext=(8, 6),
                fontsize=8,
                fontweight="bold" if "Ours" in p["label"] else "normal",
            )

    ax.set_title("Simulated AB Pareto Frontier: WatchTime vs eCPM", fontsize=12, fontweight="bold")
    ax.set_xlabel("Sim-WatchTime (s / user)", fontsize=10)
    ax.set_ylabel("Sim-eCPM (proxy / user)", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.5)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _plot_keep_rate_evolution(summary: Dict[str, Any], out_path: Path) -> None:
    ablations = summary.get("ablations", {})
    keys = [k for k in ("a0", "a1", "a2", "a3") if k in ablations]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=300)
    colors = {"a0": "#9ca3af", "a1": "#f59e0b", "a2": "#3b82f6", "a3": "#10b981"}

    # Left: Best Utility vs Round (supports ragged lengths & optional ±1 std band)
    for k in keys:
        ab = ablations[k]
        curve = ab.get("best_utility_curve", [])
        if curve:
            arr = np.asarray(curve, dtype=np.float64)
            rounds = np.arange(1, len(arr) + 1)
            col = colors.get(k, "#111827")
            ax1.plot(
                rounds,
                arr,
                marker="o",
                linewidth=2.0,
                color=col,
                label=ab["label"],
            )
            std_c = ab.get("best_utility_curve_std", [])
            if std_c and len(std_c) == len(arr):
                std_arr = np.asarray(std_c, dtype=np.float64)
                ax1.fill_between(rounds, arr - std_arr, arr + std_arr, color=col, alpha=0.14)
    ax1.set_title("Best Composite Utility vs Iteration Round", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Iteration Round", fontsize=9)
    ax1.set_ylabel("Best Composite Utility", fontsize=9)
    ax1.grid(True, linestyle=":", alpha=0.5)
    if keys:
        ax1.legend(fontsize=8, loc="lower right")

    # Right: Early vs Late Keep Rate grouped bars
    if keys:
        labels = [ablations[k]["label"].split(" ")[0] for k in keys]
        early = [float(ablations[k]["early_keep_rate"]["mean"]) for k in keys]
        late = [float(ablations[k]["late_keep_rate"]["mean"]) for k in keys]
        x = np.arange(len(keys))
        w = 0.35
        ax2.bar(x - w / 2, early, width=w, label="Early Keep Rate", color="#93c5fd")
        ax2.bar(x + w / 2, late, width=w, label="Late Keep Rate", color="#1d4ed8")
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, fontsize=9)
        ax2.set_ylim(0.0, 1.05)
        ax2.legend(fontsize=8)
    ax2.set_title("Early vs Late Keep Rate Across Agent Ablations", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Keep Rate", fontsize=9)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _plot_ablation_comparison(summary: Dict[str, Any], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=300)

    # Left: Model side Utility & Hate Rate
    m_items = [
        ("B0\nPLE", summary.get("models", {}).get("b0")),
        ("B1\nSFT", summary.get("models", {}).get("b1")),
        ("B2\nDPO", summary.get("models", {}).get("b2_dpo")),
        ("B2\nGRPO", summary.get("models", {}).get("b2_grpo")),
    ]
    a3 = summary.get("ablations", {}).get("a3")
    if a3 and a3.get("best_metrics_agg"):
        m_items.append(("Ours\nA3", a3["best_metrics_agg"]))
    m_items = [(lbl, r) for lbl, r in m_items if r]

    if m_items:
        x = np.arange(len(m_items))
        utils = [float(r["composite_utility"]["mean"]) for _, r in m_items]
        hates = [float(r["hate_rate"]["mean"]) for _, r in m_items]
        bars = ax1.bar(x, utils, color=["#9ca3af", "#60a5fa", "#818cf8", "#34d399", "#059669"][: len(m_items)])
        ax1.set_xticks(x)
        ax1.set_xticklabels([lbl for lbl, _ in m_items], fontsize=9)
        ax1.set_ylabel("Composite Utility", fontsize=9)
        ax1.set_title("Model Progression: Composite Utility & Hate Rate", fontsize=11, fontweight="bold")
        ax1.grid(True, axis="y", linestyle=":", alpha=0.5)
        for bar, h in zip(bars, hates):
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.2,
                f"H={h:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    # Right: Agent ablation Best Utility & NDCG@10
    ablations = summary.get("ablations", {})
    a_keys = [k for k in ("a0", "a1", "a2", "a3") if k in ablations and ablations[k].get("best_metrics_agg")]
    if a_keys:
        x2 = np.arange(len(a_keys))
        a_utils = [float(ablations[k]["best_metrics_agg"]["composite_utility"]["mean"]) for k in a_keys]
        a_ndcg = [float(ablations[k]["best_metrics_agg"]["ndcg_at_10"]["mean"]) for k in a_keys]
        bars2 = ax2.bar(x2, a_utils, color=["#9ca3af", "#f59e0b", "#3b82f6", "#10b981"][: len(a_keys)])
        ax2.set_xticks(x2)
        ax2.set_xticklabels([ablations[k]["label"].split(" ")[0] for k in a_keys], fontsize=9)
        ax2.set_ylabel("Best Composite Utility", fontsize=9)
        ax2.set_title("Agent Ablations: Best Utility & NDCG@10", fontsize=11, fontweight="bold")
        ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
        for bar, nd in zip(bars2, a_ndcg):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.2,
                f"NDCG={nd:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def generate_case_studies_md(
    trajectory_paths: List[Path],
    out_path: Path,
    blind_judge_b: Optional[Dict[str, Any]] = None,
) -> str:
    """Extract structured self-correction & skill evolution Case Studies from trajectory.jsonl."""
    records: List[Dict[str, Any]] = []
    for tp in trajectory_paths:
        if tp.exists():
            with open(tp, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        records.append(json.loads(line))

    total = len(records)
    keeps = [r for r in records if r.get("decision") == "KEEP"]
    discards = [r for r in records if r.get("decision") == "DISCARD"]
    anchor_ok = sum(
        1
        for r in records
        if r.get("eval_report", {}).get("anchor_verified")
        and r.get("eval_report", {}).get("local_verified")
    )

    lines = [
        "# AutoGenRec-Evo Agent 自我修正与进化 Case Studies",
        "",
        f"- **总轨迹轮次**：`{total}` | **KEEP**：`{len(keeps)}` | **DISCARD**：`{len(discards)}` | **双锚点校验通过**：`{anchor_ok}/{total}`",
        "",
    ]

    case_idx = 1
    for i, rec in enumerate(records):
        hyp = rec.get("hypothesis", {})
        ev = rec.get("eval_report", {})
        refl = rec.get("reflection", {})
        sab = ev.get("simulated_ab", {})
        decision = rec.get("decision", "UNKNOWN")
        util = sab.get("composite_utility", "N/A")
        hate = sab.get("hate_rate", "N/A")

        if decision == "DISCARD":
            next_rec = records[i + 1] if i + 1 < len(records) else None
            lines.extend(
                [
                    f"## Case {case_idx}：失败归因与安全回滚（Round {rec.get('round_idx')} → {decision}）",
                    f"- **提出假设**：`[{hyp.get('category')}] {hyp.get('title')}`",
                    f"- **改动配置**：`{hyp.get('config_overrides')}`",
                    f"- **评测结果**：`status={ev.get('status')}`，`Utility={util}`，`Hate={hate}`",
                    f"- **Reflection 归因**：{refl.get('reason')}（`git_action={refl.get('git_action')}`）",
                    f"- **沉淀教训**：{refl.get('lesson') or '写入 Failure Memory 避免重复无效改动'}",
                ]
            )
            if next_rec is not None:
                nh = next_rec.get("hypothesis", {})
                lines.append(
                    f"- **下轮自我修正**：切换至 `[{nh.get('category')}] {nh.get('title')}` → 决策 `{next_rec.get('decision')}`"
                )
            lines.append("")
            case_idx += 1
        elif rec.get("promoted_skill") or i == 0:
            sk = rec.get("promoted_skill")
            tag = "Skill 沉淀与有效增益" if sk else "基线建立与护栏验证"
            lines.extend(
                [
                    f"## Case {case_idx}：{tag}（Round {rec.get('round_idx')} → KEEP）",
                    f"- **提出假设**：`[{hyp.get('category')}] {hyp.get('title')}`",
                    f"- **改动配置**：`{hyp.get('config_overrides')}`",
                    f"- **评测结果**：`Utility={util}`，`WatchTime={sab.get('sim_watch_time')}`，`eCPM={sab.get('sim_ecpm')}`，`Hate={hate}`，`AdRatio={sab.get('ad_ratio')}`",
                    f"- **Reflection 结论**：{refl.get('reason')}",
                ]
            )
            if sk:
                lines.append(f"- **沉淀 Skill**：`{sk.get('skill_id')}` (`{sk.get('name')}`)")
            if rec.get("code_patch_applied"):
                lines.append("- **Code-Level Patch**：已安全应用并通过 AST + `py_compile` + 接口 Smoke 验证（`posttrain/evolvable_strategy.py`）")
            lines.append("")
            case_idx += 1

    if case_idx == 1:
        lines.append("_暂无可提取的轨迹记录。_\n")

    if blind_judge_b and blind_judge_b.get("systems"):
        lines.extend(
            [
                "## 独立异构盲评裁判 B 交叉检验汇总",
                "",
                f"- **架构**：`{blind_judge_b.get('arch', 'DCNv2-CrossNet+ResGLU')}`（与主 PLE 模拟器异构，严格不参与 RL 训练）",
                f"- **Spearman 排序相关系数 $\\rho$**：**`{blind_judge_b.get('spearman_rho', 0.0):.4f}`**",
                "",
                "| 系统 | Primary Utility | Primary Rank | Blind Judge B Utility | Blind Rank |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for sys_key, sdata in blind_judge_b["systems"].items():
            pu = sdata.get("primary_utility")
            pu_s = f"{pu:.4f}" if pu is not None else "N/A"
            bu = sdata.get("blind_utility", {})
            bu_s = f"{bu.get('mean', 0.0):.4f}"
            if bu.get("std", 0.0) > 0:
                bu_s += f" ± {bu['std']:.4f}"
            lines.append(
                f"| `{sys_key}` | {pu_s} | {sdata.get('primary_rank', 'N/A')} | **{bu_s}** | {sdata.get('blind_rank', 'N/A')} |"
            )
        lines.append("")

    md = "\n".join(lines) + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")
    return md


def export_resume_artifacts(
    summary_path: str | Path,
    figures_dir: str | Path = "reports/figures",
    trajectory_override: Optional[str | Path] = None,
) -> Dict[str, str]:
    summary = load_json(summary_path)
    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    p_pareto = fig_dir / "pareto_frontier.png"
    p_keep = fig_dir / "keep_rate_evolution.png"
    p_ablation = fig_dir / "ablation_comparison.png"
    p_cases = fig_dir / "case_studies.md"

    _plot_pareto_frontier(summary, p_pareto)
    _plot_keep_rate_evolution(summary, p_keep)
    _plot_ablation_comparison(summary, p_ablation)

    traj_paths: List[Path] = []
    if trajectory_override:
        traj_paths.append(Path(trajectory_override))
    else:
        for k in ("a3", "a2", "a1", "a0"):
            paths = summary.get("trajectories", {}).get(k, [])
            if paths:
                traj_paths = [Path(p) for p in paths]
                break

    generate_case_studies_md(traj_paths, p_cases, blind_judge_b=summary.get("blind_judge_b"))
    return {
        "pareto_frontier": str(p_pareto),
        "keep_rate_evolution": str(p_keep),
        "ablation_comparison": str(p_ablation),
        "case_studies": str(p_cases),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export P2 resume figures and Case Studies.")
    parser.add_argument("--summary", type=str, required=True, help="Path to ablation_summary.json")
    parser.add_argument("--output-dir", type=str, default="reports/figures")
    parser.add_argument("--trajectory", type=str, default=None, help="Optional trajectory.jsonl override")
    args = parser.parse_args()

    outputs = export_resume_artifacts(
        summary_path=args.summary,
        figures_dir=args.output_dir,
        trajectory_override=args.trajectory,
    )
    print(json.dumps(outputs, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
