"""P1 Multi-Agent Auto Research Orchestrator: multi-round loop, loop-detection, GPU budget fuse, ablations."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch

from agent_harness.llm_client import BaseLLMClient, MockLLMClient, OpenAICompatibleLLMClient
from agent_harness.memory import EpisodicMemory, SkillLibrary
from agent_harness.roles import (
    BrainstormAgent,
    CodingAgent,
    EvaluationAgent,
    ReflectionAgent,
)
from agent_harness.run_experiment import get_git_commit
from models.utils import load_config, load_json, save_json


def _append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _normalize_target_config_path(
    raw_path: str | Path, whitelist_prefixes: Sequence[str]
) -> str:
    """Resolve a controlled, relative, whitelist-compliant target_config_path for LLM prompts."""
    p = Path(raw_path)
    cand = p.as_posix().lstrip("./")
    if p.is_absolute():
        try:
            cand = p.resolve().relative_to(Path.cwd().resolve()).as_posix()
        except ValueError:
            cand = ""
    if cand and ".." not in Path(cand).parts and any(cand.startswith(pref) for pref in whitelist_prefixes):
        return cand
    return f"configs/{p.name}"


class AutoResearchOrchestrator:
    """Coordinates Brainstorm -> Coding -> Evaluation -> Reflection with safety & budget guards."""

    def __init__(
        self,
        config_path: str | Path,
        ablation_mode: str = "full",
        mock_llm: bool = True,
        llm_client: Optional[BaseLLMClient] = None,
        num_workers: Optional[int] = None,
        max_gpu_hours: Optional[float] = None,
        dry_run_git: bool = False,
        anchor_ref: Optional[str] = None,
        runs_dir_override: Optional[Path] = None,
        target_config_path: Optional[str | Path] = None,
    ) -> None:
        if ablation_mode not in ("random", "no_reflection", "no_skill", "full"):
            raise ValueError(f"Invalid ablation_mode: {ablation_mode}")
        self.config_path = Path(config_path)
        self.cfg = load_config(self.config_path)
        self.ablation_mode = ablation_mode
        self.dry_run_git = dry_run_git

        hcfg = self.cfg.get("harness", {})
        self.runs_dir = Path(runs_dir_override or self.cfg["paths"]["runs_dir"])
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.trajectory_path = self.runs_dir / "trajectory.jsonl"
        self.best_state_path = self.runs_dir / "best_state.json"

        self.timeout_seconds = int(hcfg.get("timeout_seconds", 300))
        self.min_utility_gain = float(hcfg.get("min_utility_gain", 0.0))
        self.max_gpu_hours = float(
            max_gpu_hours if max_gpu_hours is not None else hcfg.get("max_gpu_hours", 5.0)
        )
        self.loop_threshold = int(hcfg.get("loop_detection_threshold", 3))
        self.num_workers = max(1, int(num_workers or hcfg.get("num_workers", 1)))
        self.anchor_ref = anchor_ref or str(hcfg.get("git_anchor_ref", "v0.1-p0"))

        g_cfg = self.cfg.get("simulator", {}).get("guardrails", {})
        self.ad_bounds = (
            float(g_cfg.get("ad_ratio_min", 0.10)),
            float(g_cfg.get("ad_ratio_max", 0.20)),
        )

        whitelist_prefixes = tuple(
            hcfg.get("whitelist_prefixes", ["configs/", "models/genrec/", "posttrain/"])
        )
        self.target_config_path = _normalize_target_config_path(
            target_config_path if target_config_path is not None else self.config_path,
            whitelist_prefixes,
        )
        self.llm = llm_client or (
            MockLLMClient(seed=int(self.cfg.get("seed", 42)), target_config_path=self.target_config_path)
            if mock_llm
            else OpenAICompatibleLLMClient(target_config_path=self.target_config_path)
        )
        self.memory = EpisodicMemory(self.runs_dir)
        self.skills = SkillLibrary(
            self.runs_dir,
            min_successes=int(hcfg.get("skill_min_successes", 1)),
        )

        self.brainstorm = BrainstormAgent(
            self.llm, top_k_context=int(hcfg.get("top_k_memory_context", 5))
        )
        self.coding = CodingAgent(whitelist_prefixes=whitelist_prefixes)
        self.evaluator = EvaluationAgent(anchor_ref=self.anchor_ref)
        self.reflector = ReflectionAgent(self.llm)

    def _load_best_state(self) -> Dict[str, Any]:
        return load_json(self.best_state_path) if self.best_state_path.exists() else {}

    def run(self, num_rounds: int = 3) -> Dict[str, Any]:
        gpu_hours_used = 0.0
        n_cuda = torch.cuda.device_count() if torch.cuda.is_available() else 0
        history: List[Dict[str, Any]] = []
        stopped_reason = "COMPLETED_ALL_ROUNDS"

        round_idx = 1
        while round_idx <= num_rounds:
            if gpu_hours_used >= self.max_gpu_hours:
                stopped_reason = f"BUDGET_EXCEEDED ({gpu_hours_used:.4f}h >= {self.max_gpu_hours:.4f}h)"
                break

            batch_count = min(self.num_workers, num_rounds - round_idx + 1)
            best_state = self._load_best_state()
            stuck_cat = (
                self.memory.detect_homogeneous_failure_loop(self.loop_threshold)
                if self.ablation_mode not in ("random", "no_reflection")
                else None
            )

            # Stage 1 & 2: Brainstorm + Coding for `batch_count` parallel candidate(s)
            prepared: List[Dict[str, Any]] = []
            for b in range(batch_count):
                r_num = round_idx + b
                run_id = f"p1_r{r_num:03d}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
                run_dir = self.runs_dir / run_id
                hyp = self.brainstorm.propose(
                    round_idx=r_num,
                    memory=self.memory,
                    skills=self.skills,
                    best_state=best_state,
                    ablation_mode=self.ablation_mode,
                    stuck_category=stuck_cat,
                )
                patch_plan, cand_cfg_path = self.coding.prepare_patch(
                    hypothesis=hyp, base_cfg=self.cfg, run_dir=run_dir
                )
                prepared.append(
                    {
                        "round_idx": r_num,
                        "run_id": run_id,
                        "run_dir": run_dir,
                        "hypothesis": hyp,
                        "patch_plan": patch_plan,
                        "cand_cfg_path": cand_cfg_path,
                        "gpu_id": (b % n_cuda) if n_cuda > 0 else None,
                    }
                )

            # Stage 3: Evaluation (sequential if 1 worker or any candidate mutates code, parallel otherwise)
            eval_results: Dict[int, Any] = {}
            code_backups_by_round: Dict[int, Dict[str, str]] = {}
            code_reject_by_round: Dict[int, str] = {}
            baseline_hate = best_state.get("hate_rate")
            has_code_edits = any(bool(item["patch_plan"].code_edits) for item in prepared)

            if batch_count == 1 or has_code_edits:
                for item in prepared:
                    r_idx = item["round_idx"]
                    plan = item["patch_plan"]
                    if not plan.validated or item["cand_cfg_path"] is None:
                        eval_results[r_idx] = None
                        continue
                    backups: Dict[str, str] = {}
                    if plan.code_edits:
                        ok_code, backups, err_or_diff = self.coding.apply_and_verify_code_edits(plan)
                        if not ok_code:
                            code_reject_by_round[r_idx] = err_or_diff
                            eval_results[r_idx] = None
                            continue
                        code_backups_by_round[r_idx] = backups
                    eval_results[r_idx] = self.evaluator.evaluate(
                        run_id=item["run_id"],
                        candidate_config_path=item["cand_cfg_path"],
                        run_dir=item["run_dir"],
                        timeout_seconds=self.timeout_seconds,
                        baseline_hate_rate=baseline_hate,
                        gpu_id=item["gpu_id"],
                        baseline_cfg=self.cfg,
                    )
                    # For multi-item sequential batches with code edits, restore before next candidate
                    if len(prepared) > 1 and backups:
                        self.coding.rollback_code_edits(backups)
            else:
                with ThreadPoolExecutor(max_workers=batch_count) as pool:
                    fut_map = {}
                    for item in prepared:
                        if not item["patch_plan"].validated or item["cand_cfg_path"] is None:
                            eval_results[item["round_idx"]] = None
                            continue
                        fut = pool.submit(
                            self.evaluator.evaluate,
                            item["run_id"],
                            item["cand_cfg_path"],
                            item["run_dir"],
                            self.timeout_seconds,
                            baseline_hate,
                            item["gpu_id"],
                            self.cfg,
                        )
                        fut_map[fut] = item["round_idx"]
                    for fut in as_completed(fut_map):
                        eval_results[fut_map[fut]] = fut.result()

            # Stage 4: Reflection & Trajectory logging (deterministic round order)
            for item in prepared:
                r_num = item["round_idx"]
                hyp = item["hypothesis"]
                plan = item["patch_plan"]
                ev = eval_results[r_num]
                cur_best = self._load_best_state()
                baseline_util_before = cur_best.get("composite_utility")
                baseline_hate_before = cur_best.get("hate_rate")

                if ev is None:
                    from agent_harness.schemas import EvalReport

                    if r_num in code_reject_by_round or any(
                        "CODE_PATCH_REJECTED" in e or "Code edit" in e or "Forbidden" in e or "AST" in e
                        for e in plan.validation_errors
                    ):
                        reject_status = "CODE_PATCH_REJECTED" if (plan.code_edits or r_num in code_reject_by_round) else "PATCH_REJECTED"
                    else:
                        reject_status = "PATCH_REJECTED"
                    ev = EvalReport(
                        run_id=item["run_id"],
                        status=reject_status,
                        elapsed_sec=0.0,
                        error_message="; ".join(plan.validation_errors),
                    )

                gpu_hours_used += float(ev.elapsed_sec) / 3600.0
                refl, new_best, promoted_skill = self.reflector.reflect(
                    hypothesis=hyp,
                    eval_report=ev,
                    best_state=cur_best,
                    best_state_path=self.best_state_path,
                    memory=self.memory,
                    skills=self.skills,
                    ablation_mode=self.ablation_mode,
                    min_utility_gain=self.min_utility_gain,
                    ad_ratio_bounds=self.ad_bounds,
                    dry_run_git=self.dry_run_git,
                )

                # Roll back mutated evolvable_strategy.py when candidate is discarded
                if r_num in code_backups_by_round:
                    if refl.decision != "KEEP":
                        self.coding.rollback_code_edits(code_backups_by_round[r_num])
                    elif len(prepared) > 1 and plan.code_edits:
                        # Re-apply kept code edit if it was temporarily restored in a multi-item batch
                        self.coding.apply_and_verify_code_edits(plan)

                traj_entry = {
                    "round_idx": r_num,
                    "run_id": item["run_id"],
                    "timestamp": refl.timestamp,
                    "ablation_mode": self.ablation_mode,
                    "git_commit": get_git_commit(),
                    "best_commit": new_best.get("best_commit"),
                    "anchor_ref": self.anchor_ref,
                    "loop_detected_category": stuck_cat,
                    "hypothesis": hyp.to_dict(),
                    "patch_plan": plan.to_dict(),
                    "code_patch_applied": bool(plan.code_patch_applied),
                    "code_diff_summary": plan.code_diff_summary,
                    "baseline_utility": baseline_util_before,
                    "baseline_hate_rate": baseline_hate_before,
                    "eval_report": ev.to_dict(),
                    "reflection": refl.to_dict(),
                    "decision": refl.decision,
                    "promoted_skill": promoted_skill,
                    "gpu_hours_cumulative": round(gpu_hours_used, 6),
                }
                _append_jsonl(self.trajectory_path, traj_entry)
                history.append(traj_entry)

            round_idx += batch_count

        keeps = sum(1 for h in history if h["decision"] == "KEEP")
        summary = {
            "ablation_mode": self.ablation_mode,
            "rounds_completed": len(history),
            "keep_count": keeps,
            "keep_rate": round(keeps / max(1, len(history)), 4),
            "gpu_hours_used": round(gpu_hours_used, 6),
            "stopped_reason": stopped_reason,
            "best_state": self._load_best_state(),
            "skills_count": len(self.skills.skills),
            "skills": [s.to_dict() for s in self.skills.retrieve(top_k=10)],
            "trajectory_path": str(self.trajectory_path),
        }
        save_json(summary, self.runs_dir / "summary.json")
        return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run P1 Multi-Agent Auto Research Orchestrator.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument(
        "--ablation",
        type=str,
        choices=["random", "no_reflection", "no_skill", "full"],
        default="full",
    )
    parser.add_argument("--mock-llm", action="store_true", help="Use deterministic MockLLMClient.")
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--max-gpu-hours", type=float, default=None)
    parser.add_argument("--dry-run-git", action="store_true")
    parser.add_argument("--anchor-ref", type=str, default=None)
    parser.add_argument("--runs-dir", type=str, default=None)
    args = parser.parse_args()

    orch = AutoResearchOrchestrator(
        config_path=args.config,
        ablation_mode=args.ablation,
        mock_llm=args.mock_llm,
        num_workers=args.num_workers,
        max_gpu_hours=args.max_gpu_hours,
        dry_run_git=args.dry_run_git,
        anchor_ref=args.anchor_ref,
        runs_dir_override=Path(args.runs_dir) if args.runs_dir else None,
    )
    summary = orch.run(num_rounds=args.rounds)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if summary["rounds_completed"] == 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
