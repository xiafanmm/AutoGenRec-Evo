"""Tests for outer-loop Keep/Revert decision logic and tamper-detection abort."""

from pathlib import Path
import subprocess

import yaml

from agent_harness.run_experiment import (
    decide_keep_or_discard,
    execute_git_revert,
    get_git_commit,
    run_experiment,
)
from eval_locked.verify_harness import write_manifest


def _mock_metrics(utility: float, hate: float, ad_ratio: float, all_passed: bool = True):
    return {
        "simulated_ab": {
            "composite_utility": utility,
            "hate_rate": hate,
            "ad_ratio": ad_ratio,
        },
        "guardrails": {
            "ad_ratio_ok": 0.10 <= ad_ratio <= 0.20,
            "hate_rate_ok": all_passed,
            "all_passed": all_passed and (0.10 <= ad_ratio <= 0.20),
        },
    }


def test_keep_and_discard_decisions() -> None:
    # 1. Baseline established
    dec, _ = decide_keep_or_discard(_mock_metrics(2.0, 0.05, 0.15), None, None)
    assert dec == "KEEP"

    # 2. Utility improved & guardrails passed -> KEEP
    dec, _ = decide_keep_or_discard(_mock_metrics(2.3, 0.049, 0.15), 2.0, 0.05)
    assert dec == "KEEP"

    # 3. Utility regressed -> DISCARD
    dec, _ = decide_keep_or_discard(_mock_metrics(1.9, 0.045, 0.15), 2.0, 0.05)
    assert dec == "DISCARD"

    # 4. Hate rate worsened despite higher utility -> DISCARD
    dec, reason = decide_keep_or_discard(_mock_metrics(2.8, 0.055, 0.15), 2.0, 0.05)
    assert dec == "DISCARD" and "hate_rate" in reason

    # 5. Ad ratio out of [0.10, 0.20] -> DISCARD
    dec, reason = decide_keep_or_discard(_mock_metrics(2.8, 0.04, 0.30), 2.0, 0.05)
    assert dec == "DISCARD" and "ad_ratio" in reason


def test_run_experiment_aborts_on_tampered_eval_locked(tmp_path: Path) -> None:
    eval_dir = tmp_path / "eval_locked"
    eval_dir.mkdir()
    locked_file = eval_dir / "metrics.py"
    locked_file.write_text("x = 1\n", encoding="utf-8")
    manifest = eval_dir / "manifest.sha256.json"
    write_manifest(eval_dir=eval_dir, manifest_path=manifest, files=["metrics.py"])

    # Tamper with locked file
    locked_file.write_text("x = 999\n", encoding="utf-8")

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump({"paths": {"runs_dir": str(tmp_path / "runs")}}),
        encoding="utf-8",
    )

    rec = run_experiment(
        config_path=cfg_path,
        dry_run_git=True,
        eval_dir=eval_dir,
        manifest_path=manifest,
        hypothesis="tamper test",
    )
    assert rec["status"] == "TAMPER_DETECTED_PRE"
    assert rec["decision"] == "DISCARD"
    assert rec["git_action"] == "DRY_RUN_REVERT"


def test_b3_git_rollback_dirty_worktree_and_baseline_protection(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    subprocess.run(["git", "config", "commit.gpgsign", "false"], cwd=repo, check=True)

    f = repo / "model.py"
    f.write_text("v = 0\n", encoding="utf-8")
    subprocess.run(["git", "add", "model.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "baseline"], cwd=repo, check=True, capture_output=True)
    c0 = get_git_commit(cwd=repo)

    # 1. Clean worktree at baseline -> must NOT revert baseline commit
    action1 = execute_git_revert(best_commit=c0, dry_run=False, cwd=repo)
    assert action1 == "NOOP_AT_BASELINE"
    assert get_git_commit(cwd=repo) == c0

    # 2. Dirty worktree (modified tracked + untracked file) at baseline -> cleans worktree, keeps C0
    f.write_text("v = 999\n", encoding="utf-8")
    untracked = repo / "tmp_experiment.py"
    untracked.write_text("junk\n", encoding="utf-8")
    action2 = execute_git_revert(best_commit=c0, dry_run=False, cwd=repo)
    assert action2 == "CLEANED_WORKTREE_AT_BASELINE"
    assert get_git_commit(cwd=repo) == c0
    assert f.read_text(encoding="utf-8") == "v = 0\n"
    assert not untracked.exists()

    # 3. New experimental commit C1 -> safely rolls back to C0
    f.write_text("v = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "model.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "exp1"], cwd=repo, check=True, capture_output=True)
    assert get_git_commit(cwd=repo) != c0

    action3 = execute_git_revert(best_commit=c0, dry_run=False, cwd=repo)
    assert action3 == "GIT_RESET_TO_BEST"
    assert get_git_commit(cwd=repo) == c0
    assert f.read_text(encoding="utf-8") == "v = 0\n"
