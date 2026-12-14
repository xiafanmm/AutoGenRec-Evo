"""Outer-loop P0 Experiment Harness: SHA256 lock check, timeout fuse, logging, and safe Keep/Rollback."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import yaml

from eval_locked.verify_harness import DEFAULT_MANIFEST, EVAL_DIR, verify_manifest
from models.utils import load_config, load_json, save_json


def get_git_commit(cwd: Path | None = None) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd) if cwd else None,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "UNKNOWN"


def _is_worktree_dirty(cwd: Path | None = None) -> bool:
    proc = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0 and bool(proc.stdout.strip())


def _is_ancestor(ancestor: str, descendant: str, cwd: Path | None = None) -> bool:
    proc = subprocess.run(
        ["git", "merge-base", "--is-ancestor", ancestor, descendant],
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0


def decide_keep_or_discard(
    metrics: Dict[str, Any],
    baseline_utility: Optional[float],
    baseline_hate_rate: Optional[float],
    min_utility_gain: float = 0.0,
    ad_ratio_bounds: Tuple[float, float] = (0.10, 0.20),
) -> Tuple[str, str]:
    """Return ('KEEP' | 'DISCARD', reason) based on Composite Utility and hard guardrails."""
    sab = metrics["simulated_ab"]
    gr = metrics["guardrails"]

    cand_util = float(sab["composite_utility"])
    cand_hate = round(float(sab["hate_rate"]), 6)
    cand_ad = float(sab["ad_ratio"])

    ad_ok = (ad_ratio_bounds[0] - 1e-9) <= cand_ad <= (ad_ratio_bounds[1] + 1e-9)
    if not ad_ok or not gr.get("ad_ratio_ok", False):
        return (
            "DISCARD",
            f"Guardrail violated: ad_ratio={cand_ad:.4f} outside [{ad_ratio_bounds[0]}, {ad_ratio_bounds[1]}]",
        )

    if baseline_hate_rate is not None and cand_hate > round(float(baseline_hate_rate), 6) + 1e-6:
        return (
            "DISCARD",
            f"Guardrail violated: hate_rate={cand_hate:.6f} > baseline={baseline_hate_rate:.6f}",
        )
    if not gr.get("hate_rate_ok", True) or not gr.get("all_passed", False):
        return ("DISCARD", "Guardrail violated: eval_locked guardrails.all_passed is False")

    if baseline_utility is None:
        return ("KEEP", f"Baseline established: utility={cand_util:.4f}, guardrails passed")

    gain = cand_util - baseline_utility
    if gain > min_utility_gain:
        return (
            "KEEP",
            f"Utility improved by +{gain:.4f} ({baseline_utility:.4f} -> {cand_util:.4f}), guardrails passed",
        )
    return (
        "DISCARD",
        f"Utility did not improve ({cand_util:.4f} <= {baseline_utility:.4f} + {min_utility_gain:.4f})",
    )


def execute_git_revert(
    best_commit: Optional[str] = None,
    dry_run: bool = False,
    cwd: Path | None = None,
) -> str:
    """Safely discard uncommitted worktree changes and roll back only commits newer than best_commit."""
    if dry_run:
        return "DRY_RUN_REVERT"

    current_head = get_git_commit(cwd=cwd)
    if current_head == "UNKNOWN":
        return "GIT_UNAVAILABLE"

    cleaned_dirty = False
    if _is_worktree_dirty(cwd=cwd):
        p1 = subprocess.run(
            ["git", "checkout", "--", "."],
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
        )
        p2 = subprocess.run(
            ["git", "clean", "-fd"],
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
        )
        if p1.returncode != 0 or p2.returncode != 0:
            return f"GIT_CLEAN_FAILED: {(p1.stderr + ' ' + p2.stderr).strip()}"
        cleaned_dirty = True

    # Never revert baseline commit when no new commit exists relative to best_commit
    if not best_commit or best_commit == "UNKNOWN" or current_head == best_commit:
        return "CLEANED_WORKTREE_AT_BASELINE" if cleaned_dirty else "NOOP_AT_BASELINE"

    if not _is_ancestor(best_commit, current_head, cwd=cwd):
        return f"SKIPPED_NON_ANCESTOR_BEST_COMMIT: {best_commit[:12]}"

    proc = subprocess.run(
        ["git", "reset", "--hard", best_commit],
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
    )
    if proc.returncode == 0:
        return "GIT_RESET_TO_BEST"
    return f"GIT_RESET_FAILED: {proc.stderr.strip()}"


def _append_trajectory(trajectory_path: Path, record: Dict[str, Any]) -> None:
    trajectory_path.parent.mkdir(parents=True, exist_ok=True)
    with open(trajectory_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_experiment(
    config_path: str | Path,
    timeout_override: Optional[int] = None,
    dry_run_git: bool = False,
    eval_dir: Path = EVAL_DIR,
    manifest_path: Path = DEFAULT_MANIFEST,
    hypothesis: str = "P0 baseline SFT iteration",
) -> Dict[str, Any]:
    """Run one guarded Auto Research iteration with pre/post SHA256 checks and safe Keep/Rollback."""
    cfg = load_config(config_path)
    runs_dir = Path(cfg["paths"]["runs_dir"])
    runs_dir.mkdir(parents=True, exist_ok=True)

    run_id = datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ")
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    trajectory_path = runs_dir / "trajectory.jsonl"
    best_state_path = runs_dir / "best_state.json"

    git_commit = get_git_commit()
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)

    best_state = load_json(best_state_path) if best_state_path.exists() else {}
    baseline_utility = best_state.get("composite_utility")
    baseline_hate_rate = best_state.get("hate_rate")
    best_commit = best_state.get("best_commit") or best_state.get("git_commit")

    # 1. Pre-run SHA256 integrity verification
    ok_pre, diffs_pre = verify_manifest(eval_dir=eval_dir, manifest_path=manifest_path)
    if not ok_pre:
        record = {
            "run_id": run_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "git_commit": git_commit,
            "best_commit": best_commit,
            "hypothesis": hypothesis,
            "status": "TAMPER_DETECTED_PRE",
            "decision": "DISCARD",
            "reason": f"eval_locked pre-check failed: {diffs_pre}",
            "git_action": execute_git_revert(best_commit=best_commit, dry_run=dry_run_git),
            "elapsed_sec": 0.0,
        }
        _append_trajectory(trajectory_path, record)
        return record

    # 2. Execute inner-loop training + evaluation with timeout fuse
    timeout_sec = int(timeout_override or cfg.get("harness", {}).get("timeout_seconds", 300))
    cmd = [
        sys.executable,
        "-m",
        "models.genrec.train_sft",
        "--config",
        str(config_path),
        "--output-dir",
        str(run_dir),
    ]
    if baseline_hate_rate is not None:
        cmd.extend(["--baseline-hate-rate", str(baseline_hate_rate)])

    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            timeout=timeout_sec,
            capture_output=True,
            text=True,
        )
        elapsed = round(time.monotonic() - t0, 3)
    except subprocess.TimeoutExpired:
        elapsed = round(time.monotonic() - t0, 3)
        record = {
            "run_id": run_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "git_commit": git_commit,
            "best_commit": best_commit,
            "hypothesis": hypothesis,
            "status": "TIMEOUT",
            "decision": "DISCARD",
            "reason": f"Experiment exceeded timeout ({timeout_sec}s)",
            "git_action": execute_git_revert(best_commit=best_commit, dry_run=dry_run_git),
            "elapsed_sec": elapsed,
        }
        _append_trajectory(trajectory_path, record)
        return record

    if proc.returncode != 0:
        record = {
            "run_id": run_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "git_commit": git_commit,
            "best_commit": best_commit,
            "hypothesis": hypothesis,
            "status": "RUNTIME_ERROR",
            "decision": "DISCARD",
            "reason": f"train_sft exited with {proc.returncode}: {proc.stderr[-500:]}",
            "git_action": execute_git_revert(best_commit=best_commit, dry_run=dry_run_git),
            "elapsed_sec": elapsed,
        }
        _append_trajectory(trajectory_path, record)
        return record

    # 3. Post-run SHA256 integrity verification
    ok_post, diffs_post = verify_manifest(eval_dir=eval_dir, manifest_path=manifest_path)
    if not ok_post:
        record = {
            "run_id": run_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "git_commit": git_commit,
            "best_commit": best_commit,
            "hypothesis": hypothesis,
            "status": "TAMPER_DETECTED_POST",
            "decision": "DISCARD",
            "reason": f"eval_locked post-check failed: {diffs_post}",
            "git_action": execute_git_revert(best_commit=best_commit, dry_run=dry_run_git),
            "elapsed_sec": elapsed,
        }
        _append_trajectory(trajectory_path, record)
        return record

    # 4. Read metrics and apply Keep / Rollback decision
    metrics_path = run_dir / "metrics.json"
    metrics = load_json(metrics_path)
    g_cfg = cfg.get("simulator", {}).get("guardrails", {})
    ad_bounds = (
        float(g_cfg.get("ad_ratio_min", 0.10)),
        float(g_cfg.get("ad_ratio_max", 0.20)),
    )
    min_gain = float(cfg.get("harness", {}).get("min_utility_gain", 0.0))

    decision, reason = decide_keep_or_discard(
        metrics=metrics,
        baseline_utility=baseline_utility,
        baseline_hate_rate=baseline_hate_rate,
        min_utility_gain=min_gain,
        ad_ratio_bounds=ad_bounds,
    )

    if decision == "KEEP":
        git_action = "KEEP"
        best_commit = git_commit
        save_json(
            {
                "run_id": run_id,
                "git_commit": git_commit,
                "best_commit": best_commit,
                "composite_utility": metrics["simulated_ab"]["composite_utility"],
                "hate_rate": metrics["simulated_ab"]["hate_rate"],
                "ad_ratio": metrics["simulated_ab"]["ad_ratio"],
                "metrics_path": str(metrics_path),
            },
            best_state_path,
        )
    else:
        git_action = execute_git_revert(best_commit=best_commit, dry_run=dry_run_git)

    record = {
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
        "best_commit": best_commit,
        "hypothesis": hypothesis,
        "status": "COMPLETED",
        "decision": decision,
        "reason": reason,
        "git_action": git_action,
        "elapsed_sec": elapsed,
        "baseline_utility": baseline_utility,
        "candidate_utility": metrics["simulated_ab"]["composite_utility"],
        "offline": metrics["offline"],
        "simulated_ab": {
            k: v for k, v in metrics["simulated_ab"].items() if k != "ci_95"
        },
        "guardrails": metrics["guardrails"],
        "metrics_path": str(metrics_path),
    }
    _append_trajectory(trajectory_path, record)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 1 guarded AutoGenRec-Evo experiment iteration.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--timeout", type=int, default=None, help="Override timeout in seconds.")
    parser.add_argument("--dry-run-git", action="store_true", help="Do not mutate git state.")
    parser.add_argument("--hypothesis", type=str, default="P0 baseline SFT iteration")
    args = parser.parse_args()

    rec = run_experiment(
        config_path=args.config,
        timeout_override=args.timeout,
        dry_run_git=args.dry_run_git,
        hypothesis=args.hypothesis,
    )
    print(json.dumps(rec, indent=2, ensure_ascii=False))
    if rec["status"] not in ("COMPLETED",):
        sys.exit(1)


if __name__ == "__main__":
    main()
