"""Regression tests for P3 hardening: ragged curves, TTT & --stages resume, and KuaiRand-Pure validator."""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from data.validate_kuairand import validate_kuairand_raw_dir
from scripts.export_resume_report import export_resume_artifacts
from scripts.run_p2_ablations import (
    aggregate_ragged_curves,
    render_ablation_markdown,
    run_p2_ablations,
)


def test_p3_1_ragged_curves_forward_fill_and_plotting(tmp_path: Path) -> None:
    # Seed 1 ran 4 rounds; Seed 2 stopped early at round 2 due to GPU-hour fuse
    mean_c, std_c = aggregate_ragged_curves(
        [[10.0, 12.0, 15.0, 16.0], [11.0, 14.0]]
    )
    assert len(mean_c) == 4 and len(std_c) == 4
    # Forward-filled seed 2 is [11.0, 14.0, 14.0, 14.0]; W2 unbiased sample std (ddof=1 for n>=2)
    assert mean_c == [10.5, 13.0, 14.5, 15.0]
    assert std_c == [0.707107, 1.414214, 0.707107, 1.414214]

    def _ms(v: float):
        return {"mean": v, "std": 0.1}

    def _agg(u: float):
        return {
            "ndcg_at_10": _ms(0.08),
            "hr_at_10": _ms(0.28),
            "ips_ndcg_at_10": _ms(0.025),
            "composite_utility": _ms(u),
            "sim_watch_time": _ms(140.0),
            "sim_ecpm": _ms(3.5),
            "hate_rate": _ms(0.03),
            "ad_ratio": _ms(0.2),
            "guardrails_all_passed": True,
            "num_seeds": 2,
        }

    summary = {
        "seeds": [42, 1024],
        "ablation_rounds": 4,
        "mock_llm": True,
        "models": {"b0": _agg(12.0), "b1": _agg(13.0)},
        "ablations": {
            "a0": {
                "label": "A0 (random)",
                "early_keep_rate": _ms(0.5),
                "late_keep_rate": _ms(0.2),
                "overall_keep_rate": _ms(0.35),
                "skills_count_mean": 0.0,
                "gpu_hours_mean": 0.02,
                "time_to_target_round_mean": None,
                "ttt_reached_seeds": 0,
                "ttt_total_seeds": 2,
                "ttt_reached_rate": 0.0,
                "best_utility_curve": [10.0, 11.0],  # Shorter than a3's curve
                "best_utility_curve_std": [0.2, 0.3],
                "best_metrics_agg": _agg(11.0),
            },
            "a3": {
                "label": "A3 (full AutoGenRec-Evo)",
                "early_keep_rate": _ms(0.5),
                "late_keep_rate": _ms(0.75),
                "overall_keep_rate": _ms(0.625),
                "skills_count_mean": 1.5,
                "gpu_hours_mean": 0.03,
                "time_to_target_round_mean": 2.0,
                "ttt_reached_seeds": 1,
                "ttt_total_seeds": 2,
                "ttt_reached_rate": 0.5,
                "best_utility_curve": mean_c,
                "best_utility_curve_std": std_c,
                "best_metrics_agg": _agg(15.0),
            },
        },
        "trajectories": {},
    }
    sum_path = tmp_path / "ablation_summary.json"
    sum_path.write_text(json.dumps(summary), encoding="utf-8")

    # Must render TTT reached counts cleanly and plot ragged curves without ValueError
    md = render_ablation_markdown(summary)
    assert "N/A (0/2)" in md
    assert "2.0 (1/2)" in md

    outs = export_resume_artifacts(sum_path, figures_dir=tmp_path / "figs")
    for k in ("pareto_frontier", "keep_rate_evolution", "ablation_comparison", "case_studies"):
        assert Path(outs[k]).exists() and Path(outs[k]).stat().st_size > 50


def test_p3_2_stages_resume_preserves_existing_results_and_metadata(tmp_path: Path) -> None:
    # Seed an existing ablation_summary.json with prior stages and 3-seed metadata
    out_dir = tmp_path / "p2_out"
    out_dir.mkdir(parents=True)
    ms = {"mean": 1.0, "std": 0.0}
    b0_rec = {
        "sentinel": "keep_me",
        "ndcg_at_10": ms,
        "hr_at_10": ms,
        "ips_ndcg_at_10": ms,
        "composite_utility": ms,
        "sim_watch_time": ms,
        "sim_ecpm": ms,
        "hate_rate": ms,
        "ad_ratio": ms,
        "guardrails_all_passed": True,
    }
    prior = {
        "config_path": "configs/p2_kuairand_4090.yaml",
        "seeds": [42, 1024, 2026],
        "ablation_rounds": 25,
        "mock_llm": False,
        "models": {"b0": b0_rec},
        "ablations": {
            "a0": {
                "label": "A0 (random)",
                "sentinel": "keep_a0",
                "early_keep_rate": ms,
                "late_keep_rate": ms,
                "overall_keep_rate": ms,
                "skills_count_mean": 0.0,
                "gpu_hours_mean": 0.01,
                "time_to_target_round_mean": None,
                "ttt_reached_seeds": 0,
                "ttt_total_seeds": 3,
                "best_metrics_agg": b0_rec,
            }
        },
        "trajectories": {"a0": ["old_traj.jsonl"]},
    }
    sum_path = out_dir / "ablation_summary.json"
    sum_path.write_text(json.dumps(prior), encoding="utf-8")

    # Partial resume with an empty stage list (no heavy training needed) verifies metadata preservation
    res = run_p2_ablations(
        config_path="configs/p2_smoke.yaml",
        stages=[],
        seeds=[42],
        ablation_rounds=3,
        mock_llm=True,
        dry_run_git=True,
        output_dir=out_dir,
    )
    assert res["models"]["b0"]["sentinel"] == "keep_me"
    assert res["ablations"]["a0"]["sentinel"] == "keep_a0"
    assert res["seeds"] == [42, 1024, 2026]
    assert res["ablation_rounds"] == 25
    assert res["mock_llm"] is False
    assert len(res.get("resume_history", [])) == 1


def _make_valid_raw_dir(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    log_df = pd.DataFrame(
        {
            "user_id": [1, 2, 3],
            "video_id": [10, 11, 12],
            "time_ms": [1700000000, 1700001000, 1700002000],
            "is_click": [1, 0, 1],
            "play_time_ms": [12000, 500, 15000],
            "is_hate": [0, 0, 1],
        }
    )
    log_df.to_csv(raw_dir / "log_standard_pure.csv", index=False)
    log_df.to_csv(raw_dir / "log_random_pure.csv", index=False)
    vb_df = pd.DataFrame(
        {
            "video_id": [10, 11, 12],
            "video_type": ["NORMAL", "AD", "NORMAL"],
            "video_duration": [15000, 20000, 30000],
        }
    )
    vb_df.to_csv(raw_dir / "video_features_basic_pure.csv", index=False)


def test_p3_3_validate_kuairand_cli_and_error_cases(tmp_path: Path) -> None:
    good_dir = tmp_path / "good"
    _make_valid_raw_dir(good_dir)

    # CLI exit code 0 on valid raw directory
    proc = subprocess.run(
        [sys.executable, "-m", "data.validate_kuairand", "--raw-dir", str(good_dir)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Expected exit 0, got {proc.returncode}: {proc.stdout} {proc.stderr}"

    # Missing log_random*.csv -> fail (exit 1)
    no_rand = tmp_path / "no_rand"
    _make_valid_raw_dir(no_rand)
    (no_rand / "log_random_pure.csv").unlink()
    proc2 = subprocess.run(
        [sys.executable, "-m", "data.validate_kuairand", "--raw-dir", str(no_rand)],
        capture_output=True,
        text=True,
    )
    assert proc2.returncode == 1

    # Missing required column is_hate -> fail
    bad_col = tmp_path / "bad_col"
    _make_valid_raw_dir(bad_col)
    df = pd.read_csv(bad_col / "log_standard_pure.csv").drop(columns=["is_hate"])
    df.to_csv(bad_col / "log_standard_pure.csv", index=False)
    ok_col, rep_col = validate_kuairand_raw_dir(bad_col)
    assert not ok_col
    assert any("is_hate" in e for e in rep_col["errors"])

    # Potential leakage column in video_features_basic -> fail
    leak_dir = tmp_path / "leak_dir"
    _make_valid_raw_dir(leak_dir)
    vb = pd.read_csv(leak_dir / "video_features_basic_pure.csv")
    vb["future_total_clicks"] = [100, 200, 300]
    vb.to_csv(leak_dir / "video_features_basic_pure.csv", index=False)
    ok_leak, rep_leak = validate_kuairand_raw_dir(leak_dir)
    assert not ok_leak
    assert any("leakage" in e for e in rep_leak["errors"])
