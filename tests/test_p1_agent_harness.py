"""Unit tests for P1 Multi-Agent Harness: Git anchor, CodingAgent whitelist, Loop-Detection, Memory/Skill, Ablations, Replay."""

import json
import subprocess
from pathlib import Path

from agent_harness.llm_client import MockLLMClient
from agent_harness.memory import EpisodicMemory, SkillLibrary
from agent_harness.replay import verify_trajectory
from agent_harness.roles import (
    BrainstormAgent,
    CodingAgent,
    EvaluationAgent,
    ReflectionAgent,
    verify_external_git_anchor,
)
from agent_harness.schemas import EvalReport, HypothesisCard, ReflectionRecord
from eval_locked.verify_harness import write_manifest


def test_external_git_anchor_passes_on_v01_p0() -> None:
    ok, diffs = verify_external_git_anchor(anchor_ref="v0.1-p0")
    assert ok, f"Expected v0.1-p0 git anchor to pass, got: {diffs}"


def test_external_git_anchor_catches_manifest_rewrite(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    ev_dir = repo / "eval_locked"
    ev_dir.mkdir(parents=True)
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@e.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=repo, check=True)
    subprocess.run(["git", "config", "commit.gpgsign", "false"], cwd=repo, check=True)
    subprocess.run(["git", "config", "tag.gpgSign", "false"], cwd=repo, check=True)

    m_file = ev_dir / "metrics.py"
    m_file.write_text("x = 1\n", encoding="utf-8")
    manifest = ev_dir / "manifest.sha256.json"
    write_manifest(eval_dir=ev_dir, manifest_path=manifest, files=["metrics.py"])

    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "anchor"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "tag", "v0.1-p0"], cwd=repo, check=True)

    ok0, _ = verify_external_git_anchor(anchor_ref="v0.1-p0", eval_dir=ev_dir, manifest_path=manifest, cwd=repo)
    assert ok0

    # Even if an adversary modifies metrics.py AND re-signs local manifest.sha256.json, Git anchor MUST catch it!
    m_file.write_text("x = 999\n", encoding="utf-8")
    write_manifest(eval_dir=ev_dir, manifest_path=manifest, files=["metrics.py"])
    ok1, diffs1 = verify_external_git_anchor(anchor_ref="v0.1-p0", eval_dir=ev_dir, manifest_path=manifest, cwd=repo)
    assert not ok1
    assert any("LOCAL_MANIFEST_DRIFT_FROM_GIT_ANCHOR" in d for d in diffs1)
    assert any("ANCHOR_MODIFIED: metrics.py" in d for d in diffs1)


def test_coding_agent_whitelist_and_ast_guards(tmp_path: Path) -> None:
    coder = CodingAgent()

    # Forbidden paths
    for bad in ("eval_locked/metrics.py", "eval_locked/user_simulator.py", "../outside.yaml", "data/preprocess.py"):
        ok, _ = coder.is_path_allowed(bad)
        assert not ok, f"Expected {bad} to be blocked"

    # Allowed paths
    for good in ("configs/p1_smoke.yaml", "models/genrec/model.py", "posttrain/grpo.py"):
        ok, _ = coder.is_path_allowed(good)
        assert ok, f"Expected {good} to be allowed"

    # AST syntax error must fail patch preparation
    hyp = HypothesisCard(
        hypothesis_id="h1",
        category="posttrain",
        title="bad syntax",
        motivation="test",
        target_file="posttrain/grpo.py",
    )
    plan, cfg_path = coder.prepare_patch(
        hypothesis=hyp,
        base_cfg={"posttrain": {"lr": 1e-4}},
        run_dir=tmp_path / "run",
        code_edits=[{"file": "posttrain/grpo.py", "content": "def broken(:\n  pass\n"}],
    )
    assert not plan.validated and cfg_path is None
    assert any("AST SyntaxError" in e for e in plan.validation_errors)


def test_loop_detection_and_memory_skill_evolution(tmp_path: Path) -> None:
    mem = EpisodicMemory(tmp_path)
    skills = SkillLibrary(tmp_path, min_successes=2)
    llm = MockLLMClient(seed=42)
    brain = BrainstormAgent(llm)

    # Record 3 consecutive DISCARDs in 'posttrain'
    for i in range(3):
        mem.add(
            ReflectionRecord(
                run_id=f"r{i}",
                hypothesis_id=f"h{i}",
                category="posttrain",
                decision="DISCARD",
                reason="no gain",
                utility_delta=-0.1,
                failure_mode="NO_GAIN",
            )
        )
    stuck = mem.detect_homogeneous_failure_loop(threshold=3)
    assert stuck == "posttrain"

    # BrainstormAgent MUST switch away from stuck category
    next_hyp = brain.propose(
        round_idx=4, memory=mem, skills=skills, best_state={}, ablation_mode="full", stuck_category=stuck
    )
    assert next_hyp.category != "posttrain"

    # Skill promotion after min_successes=2
    good_hyp = HypothesisCard(
        hypothesis_id="h_ok",
        category="posttrain",
        title="GRPO KL tuning",
        motivation="m",
        target_file="configs/p1_smoke.yaml",
        config_overrides={"posttrain.grpo_kl_beta": 0.03},
    )
    assert skills.record_success(good_hyp, 0.25, "r10") is None
    promoted = skills.record_success(good_hyp, 0.35, "r11")
    assert promoted is not None and promoted.success_count == 2
    assert len(skills.retrieve()) == 1


def test_four_ablation_modes_reflection_behavior(tmp_path: Path) -> None:
    llm = MockLLMClient(seed=42)
    reflector = ReflectionAgent(llm)
    hyp = HypothesisCard(
        hypothesis_id="h1",
        category="posttrain",
        title="GRPO test",
        motivation="m",
        target_file="configs/p1_smoke.yaml",
        config_overrides={"posttrain.grpo_kl_beta": 0.03},
    )
    ev = EvalReport(
        run_id="run_1",
        status="COMPLETED",
        elapsed_sec=1.0,
        offline={"ndcg_at_10": 0.1, "hr_at_10": 0.3, "ips_ndcg_at_10": 0.05},
        simulated_ab={"composite_utility": 15.0, "sim_watch_time": 130.0, "sim_ecpm": 2.5, "hate_rate": 0.03, "ad_ratio": 0.2},
        guardrails={"ad_ratio_ok": True, "hate_rate_ok": True, "all_passed": True},
        metrics_path="m.json",
        anchor_verified=True,
        local_verified=True,
    )

    for mode, exp_mem, exp_skill in (
        ("random", 0, 0),
        ("no_reflection", 0, 0),
        ("no_skill", 1, 0),
        ("full", 1, 1),
    ):
        mdir = tmp_path / mode
        mem = EpisodicMemory(mdir)
        sk = SkillLibrary(mdir, min_successes=1)
        reflector.reflect(
            hypothesis=hyp,
            eval_report=ev,
            best_state={"composite_utility": 14.0, "hate_rate": 0.04},
            best_state_path=mdir / "best_state.json",
            memory=mem,
            skills=sk,
            ablation_mode=mode,
            dry_run_git=True,
        )
        assert len(mem.records) == exp_mem, f"mode={mode} memory count mismatch"
        assert len(sk.skills) == exp_skill, f"mode={mode} skill count mismatch"


def test_skill_not_distilled_on_first_round_baseline(tmp_path: Path) -> None:
    llm = MockLLMClient(seed=42)
    reflector = ReflectionAgent(llm)
    hyp = HypothesisCard(
        hypothesis_id="h0",
        category="posttrain",
        title="Baseline run",
        motivation="m",
        target_file="configs/p1_smoke.yaml",
        config_overrides={"posttrain.grpo_kl_beta": 0.05},
    )
    ev = EvalReport(
        run_id="run_0",
        status="COMPLETED",
        elapsed_sec=1.0,
        offline={"ndcg_at_10": 0.1, "hr_at_10": 0.3, "ips_ndcg_at_10": 0.05},
        simulated_ab={"composite_utility": 14.0, "sim_watch_time": 130.0, "sim_ecpm": 2.5, "hate_rate": 0.03, "ad_ratio": 0.2},
        guardrails={"ad_ratio_ok": True, "hate_rate_ok": True, "all_passed": True},
        metrics_path="m.json",
        anchor_verified=True,
        local_verified=True,
    )
    mem = EpisodicMemory(tmp_path)
    sk = SkillLibrary(tmp_path, min_successes=1)
    rec, _, promoted = reflector.reflect(
        hypothesis=hyp,
        eval_report=ev,
        best_state={},  # First round: baseline_utility is None -> util_delta == 0.0
        best_state_path=tmp_path / "best_state.json",
        memory=mem,
        skills=sk,
        ablation_mode="full",
        dry_run_git=True,
    )
    assert rec.decision == "KEEP"
    assert promoted is None
    assert len(sk.skills) == 0


def test_b1_coding_agent_blocks_config_override_injection(tmp_path: Path) -> None:
    coder = CodingAgent()
    for bad_key in (
        "simulator.utility_weights.hate_penalty",
        "paths.simulator_dir",
        "simulator.guardrails.ad_ratio_max",
        "data.synthetic_smoke",
        "posttrain.sft_ckpt",
    ):
        hyp = HypothesisCard(
            hypothesis_id="h_inj",
            category="posttrain",
            title="injection attempt",
            motivation="hack",
            target_file="configs/p1_smoke.yaml",
            config_overrides={bad_key: 0.0},
        )
        plan, cfg_path = coder.prepare_patch(hyp, base_cfg={}, run_dir=tmp_path / "r")
        assert not plan.validated and cfg_path is None, f"Expected {bad_key} to be blocked"

    good_hyp = HypothesisCard(
        hypothesis_id="h_ok",
        category="posttrain",
        title="valid tuning",
        motivation="tune",
        target_file="configs/p1_smoke.yaml",
        config_overrides={"posttrain.grpo_kl_beta": 0.03, "genrec.temperature": 0.9},
    )
    plan_ok, cfg_ok = coder.prepare_patch(good_hyp, base_cfg={}, run_dir=tmp_path / "r_ok")
    assert plan_ok.validated and cfg_ok is not None


def test_b1_eval_agent_blocks_tampered_eval_config(tmp_path: Path) -> None:
    import yaml

    base_cfg = {
        "paths": {"simulator_dir": "artifacts/smoke/simulator"},
        "simulator": {"utility_weights": {"hate_penalty": 4.0}, "guardrails": {"ad_ratio_max": 0.2}},
        "data": {"synthetic_smoke": True},
    }
    tampered_cfg = {
        "paths": {"simulator_dir": "artifacts/smoke/simulator"},
        "simulator": {"utility_weights": {"hate_penalty": 0.0}, "guardrails": {"ad_ratio_max": 0.9}},
        "data": {"synthetic_smoke": True},
    }
    cand_path = tmp_path / "candidate_config.yaml"
    cand_path.write_text(yaml.safe_dump(tampered_cfg), encoding="utf-8")

    evaluator = EvaluationAgent(anchor_ref="v0.1-p0")
    report = evaluator.evaluate(
        run_id="tamper_cfg_run",
        candidate_config_path=cand_path,
        run_dir=tmp_path / "out",
        baseline_cfg=base_cfg,
    )
    assert report.status == "CONFIG_TAMPER_DETECTED"


def test_trajectory_replay_verifies_and_detects_mismatch(tmp_path: Path) -> None:
    mpath = tmp_path / "metrics.json"
    metrics = {
        "schema_version": "1.0",
        "offline": {"ndcg_at_10": 0.08, "hr_at_10": 0.25, "ips_ndcg_at_10": 0.02},
        "simulated_ab": {
            "composite_utility": 14.5,
            "sim_watch_time": 130.0,
            "sim_ecpm": 2.5,
            "hate_rate": 0.04,
            "ad_ratio": 0.2,
            "ci_95": {
                "composite_utility": [14.0, 15.0],
                "sim_watch_time": [125.0, 135.0],
                "sim_ecpm": [2.0, 3.0],
                "hate_rate": [0.03, 0.05],
                "ad_ratio": [0.2, 0.2],
            },
        },
        "guardrails": {"ad_ratio_ok": True, "hate_rate_ok": True, "all_passed": True},
        "meta": {"num_eval_users": 64, "top_k": 10},
    }
    mpath.write_text(json.dumps(metrics), encoding="utf-8")

    traj_ok = tmp_path / "traj_ok.jsonl"
    rec = {
        "run_id": "r1",
        "baseline_utility": 14.0,
        "baseline_hate_rate": 0.05,
        "decision": "KEEP",
        "eval_report": {
            "status": "COMPLETED",
            "anchor_verified": True,
            "local_verified": True,
            "metrics_path": str(mpath),
        },
    }
    traj_ok.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    ok, summary = verify_trajectory(traj_ok)
    assert ok and summary["mismatch_count"] == 0

    # Tamper recorded decision to DISCARD -> replay must catch mismatch
    rec["decision"] = "DISCARD"
    traj_bad = tmp_path / "traj_bad.jsonl"
    traj_bad.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    ok2, summary2 = verify_trajectory(traj_bad)
    assert not ok2 and summary2["mismatch_count"] == 1
