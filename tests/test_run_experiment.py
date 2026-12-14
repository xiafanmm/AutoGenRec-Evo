"""Tests for outer-loop Keep/Revert decision logic and tamper-detection abort."""

from pathlib import Path

import yaml

from agent_harness.run_experiment import decide_keep_or_discard, run_experiment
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
