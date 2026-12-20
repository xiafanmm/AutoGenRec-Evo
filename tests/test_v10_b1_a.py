"""Unit & smoke tests for AutoGenRec-Evo v1.0 Wave 1: Pillar B1 (TTS) + Pillar A (MAP-Elites)."""

from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pytest
import torch

from agent_harness.map_elites import (
    MUTATION_TEMPLATES,
    Genome,
    MAPElitesArchive,
    MAPElitesEvolutionRunner,
    StructuredCodeMutator,
)
from data.preprocess import generate_synthetic_smoke
from eval_locked.user_simulator import MultiTaskPLEUserSimulator
from eval_shift.shifted_simulator import run_shifted_ab
from models.tts.search import (
    has_consecutive_ads,
    is_slate_structurally_valid,
    score_and_select_best_slate,
)
from models.tts.verifier import (
    FORBIDDEN_VERIFIER_FILES,
    SlateProcessVerifier,
    VerifierTrainer,
    build_slate_features,
    compute_verifier_loss,
    load_verifier,
)
from posttrain.evolvable_strategy import compute_tail_diversity_bonus


def test_eval_shift_float64_ad_ratio_boundary_exact_020() -> None:
    """Exact 2/10 = 0.20 ad_ratio must PASS guardrails without float32(0.2) > 0.2 + 1e-9 false failure."""
    user_features = np.zeros((4, 8), dtype=np.float32)
    item_features = np.zeros((10, 6), dtype=np.float32)
    item_is_ad = np.array([0, 0, 0, 0, 0, 0, 0, 1, 0, 1], dtype=np.int64)  # exactly 2/10 = 0.20
    sim = MultiTaskPLEUserSimulator(user_dim=8, item_dim=6, hidden_dim=16, num_experts=2)
    recs = {u: list(range(10)) for u in range(4)}
    sim_cfg = {
        "fatigue_alpha": 0.15,
        "consecutive_ad_penalty": 0.20,
        "utility_weights": {"watch_time": 1.0, "ecpm": 0.8, "hate_penalty": 4.0},
        "guardrails": {"ad_ratio_min": 0.10, "ad_ratio_max": 0.20, "max_hate_rate_delta": 0.0},
    }
    out = run_shifted_ab(
        simulator=sim,
        recommendations=recs,
        user_features=user_features,
        item_features=item_features,
        item_is_ad=item_is_ad,
        sim_cfg=sim_cfg,
        device=torch.device("cpu"),
        scenario="none",
    )
    assert out["simulated_ab"]["ad_ratio"] == pytest.approx(0.2, abs=1e-6)
    assert out["guardrails"]["ad_ratio_ok"] is True
    assert out["guardrails"]["all_passed"] is True


def test_pillar_b1_verifier_zero_test_leakage_and_loss(tmp_path: Path) -> None:
    """VerifierTrainer must never touch test/rand_ope files and must train cleanly even if they are missing."""
    data_dir = tmp_path / "data"
    cfg = {
        "seed": 42,
        "paths": {"data_dir": str(data_dir)},
        "data": {
            "synthetic_smoke": True,
            "num_users": 40,
            "num_items": 60,
            "ad_ratio": 0.20,
            "num_interactions": 800,
            "num_rand_interactions": 200,
            "item_feature_dim": 12,
            "max_history_len": 12,
        },
        "genrec": {"top_k": 10},
        "simulator": {
            "fatigue_alpha": 0.15,
            "consecutive_ad_penalty": 0.20,
            "utility_weights": {"watch_time": 1.0, "ecpm": 0.8, "hate_penalty": 4.0},
        },
        "tts_verifier": {"d_model": 32, "n_heads": 4, "d_ff": 64, "n_layers": 2, "batch_size": 16},
    }
    generate_synthetic_smoke(cfg, data_dir)

    # Remove all test/rand_ope splits to prove VerifierTrainer never accesses them
    for fname in FORBIDDEN_VERIFIER_FILES:
        p = data_dir / fname
        if p.exists():
            p.unlink()

    trainer = VerifierTrainer(cfg=cfg, device=torch.device("cpu"))
    with pytest.raises(PermissionError):
        trainer._read_allowed_csv(data_dir, "test_interactions.csv")

    verifier, meta = trainer.train(
        output_dir=tmp_path / "tts_out",
        epochs=2,
        teacher_epochs=2,
        slates_per_user=4,
        max_train_users=16,
        max_val_users=8,
    )
    assert meta["zero_test_leakage"] is True
    assert set(meta["files_read"]).isdisjoint(FORBIDDEN_VERIFIER_FILES)
    loaded, loaded_meta = load_verifier(meta["checkpoint"], device=torch.device("cpu"))
    assert loaded_meta["in_dim"] == meta["in_dim"]

    # Check forward shapes & differentiable process+ranking loss
    uf = np.load(data_dir / "user_features.npy")
    itf = np.load(data_dir / "item_features.npy")
    is_ad = np.zeros(len(itf), dtype=np.int64)
    is_ad[-12:] = 1
    feats = torch.from_numpy(build_slate_features(uf, itf, is_ad, [0, 0, 1, 1], [list(range(10))] * 4))
    out = loaded(feats)
    assert out["slot_utility"].shape == (4, 10)
    assert out["slate_utility"].shape == (4,)
    assert out["slate_hate"].shape == (4,)
    assert bool(((out["slate_hate"] >= 0.0) & (out["slate_hate"] <= 1.0)).all())

    loss, diag = compute_verifier_loss(
        preds=verifier(feats),
        target_util=torch.tensor([10.0, 12.0, 8.0, 11.0]),
        target_hate=torch.tensor([0.02, 0.01, 0.05, 0.02]),
        target_slot_util=torch.ones(4, 10),
        group_ids=torch.tensor([0, 0, 1, 1]),
    )
    assert torch.isfinite(loss) and diag["total_loss"] >= 0.0


class _DeterministicMockVerifier(SlateProcessVerifier):
    """Deterministic verifier whose utility is the mean of feature dim 0 and hate is feature dim 1."""

    def __init__(self, in_dim: int) -> None:
        super().__init__(in_dim=in_dim, d_model=16, n_heads=2, d_ff=32, n_layers=1)

    def forward(self, slate_features: torch.Tensor) -> Dict[str, torch.Tensor]:
        slot_u = slate_features[:, :, 0]
        slot_h = torch.clamp(slate_features[:, :, 1], 0.0, 1.0)
        return {
            "slot_utility": slot_u,
            "slot_hate_logit": slot_h,
            "slot_hate": slot_h,
            "slate_utility": slot_u.sum(dim=1),
            "slate_hate": slot_h.mean(dim=1),
        }


def test_pillar_b1_best_of_n_monotonicity_and_guardrail_filtering() -> None:
    """Best-of-N must filter consecutive ads, enforce hate guardrails, and scale monotonically with N."""
    user_features = np.zeros((2, 2), dtype=np.float32)
    # 20 items: items 0..15 organic (with increasing quality in feat[0]), items 16..19 ads
    item_features = np.zeros((20, 4), dtype=np.float32)
    item_is_ad = np.zeros(20, dtype=np.int64)
    item_is_ad[16:] = 1

    # Put quality in user_features? No: slate_features[:, :, 0] is user_feat[0]; put quality via a wrapper
    class _ItemFeatureVerifier(SlateProcessVerifier):
        def __init__(self, in_dim: int) -> None:
            super().__init__(in_dim=in_dim, d_model=16, n_heads=2, d_ff=32, n_layers=1)

        def forward(self, slate_features: torch.Tensor) -> Dict[str, torch.Tensor]:
            # item_features start at index 2 (after 2-dim user_features)
            slot_u = slate_features[:, :, 2]
            slot_h = torch.clamp(slate_features[:, :, 3], 0.0, 1.0)
            return {
                "slot_utility": slot_u,
                "slot_hate_logit": slot_h,
                "slot_hate": slot_h,
                "slate_utility": slot_u.sum(dim=1),
                "slate_hate": slot_h.mean(dim=1),
            }

    for i in range(16):
        item_features[i, 0] = 0.5 + 0.2 * i
        item_features[i, 1] = 0.01
    for i in range(16, 20):
        item_features[i, 0] = 2.0
        item_features[i, 1] = 0.01
    # Item 15 is a "toxic trap": huge utility but high hate
    item_features[15, 0] = 10.0
    item_features[15, 1] = 0.80

    verifier = _ItemFeatureVerifier(in_dim=2 + 4 + 5)

    # Candidate slates for user 0 (K=10, 2 non-consecutive ads at pos 4 and 8)
    consec_ad_slate = [0, 1, 2, 3, 16, 17, 4, 5, 6, 7]  # consecutive ads -> MUST BE FILTERED
    toxic_slate = [15, 1, 2, 3, 16, 4, 5, 6, 17, 7]  # high hate -> MUST BE PENALIZED
    nested_pool = [
        [0, 1, 2, 3, 16, 4, 5, 6, 17, 7],  # low utility safe
        consec_ad_slate,
        toxic_slate,
        [2, 3, 4, 5, 16, 6, 7, 8, 17, 9],  # medium utility safe
        [4, 5, 6, 7, 16, 8, 9, 10, 17, 11],
        [5, 6, 7, 8, 16, 9, 10, 11, 17, 12],
        [6, 7, 8, 9, 16, 10, 11, 12, 17, 13],
        [7, 8, 9, 10, 16, 11, 12, 13, 17, 14],  # highest safe utility
    ]
    assert has_consecutive_ads(consec_ad_slate, item_is_ad) is True
    assert is_slate_structurally_valid(consec_ad_slate, item_is_ad, top_k=10) is False

    utils = []
    for n in (1, 4, 8):
        sel, st = score_and_select_best_slate(
            verifier=verifier,
            candidates_by_user={0: nested_pool[:n]},
            user_features=user_features,
            item_features=item_features,
            item_is_ad=item_is_ad,
            device=torch.device("cpu"),
            lambda_tts=200.0,
            tau_hate=0.05,
        )
        chosen = sel[0]
        assert has_consecutive_ads(chosen, item_is_ad) is False
        assert 15 not in chosen, "Toxic high-hate slate should be rejected by guardrail penalty"
        utils.append(st["mean_verifier_utility"])
    assert utils[0] <= utils[1] <= utils[2] and utils[2] > utils[0]

    # When ALL candidates exceed tau_hate, soft Lagrangian with strong lambda rejects toxic high-hate slate
    sel_fb, st_fb = score_and_select_best_slate(
        verifier=verifier,
        candidates_by_user={0: [toxic_slate, nested_pool[0]]},
        user_features=user_features,
        item_features=item_features,
        item_is_ad=item_is_ad,
        device=torch.device("cpu"),
        lambda_tts=200.0,
        tau_hate=0.001,
    )
    assert sel_fb[0] == nested_pool[0]
    assert st_fb["hate_fallback_users"] == 1


def test_pillar_a_map_elites_archive_pareto_and_hypervolume() -> None:
    """Verify 5x5 grid insertion, fitness competition, infeasible buffer, Pareto frontier & exact 2D HV."""
    archive = MAPElitesArchive(eta=10.0)
    g1 = Genome("g1", (), 0, {}, "", utility=20.0, tail_cov=0.02, hate_rate=0.01, ad_ratio=0.18, guardrails_passed=True)
    g2 = Genome("g2", (), 0, {}, "", utility=30.0, tail_cov=0.01, hate_rate=0.01, ad_ratio=0.18, guardrails_passed=True)
    g_dom = Genome("g3", (), 0, {}, "", utility=25.0, tail_cov=0.008, hate_rate=0.01, ad_ratio=0.18, guardrails_passed=True)
    g_inf = Genome("g4", (), 0, {}, "", utility=40.0, tail_cov=0.50, hate_rate=0.10, ad_ratio=0.40, guardrails_passed=False)

    assert archive.insert(g1)[0] is True
    assert archive.insert(g2)[0] is True
    archive.insert(g_dom)
    ok_inf, status_inf = archive.insert(g_inf)
    assert ok_inf is False and status_inf == "infeasible_buffered"
    assert len(archive.infeasible_buffer) == 1

    # Pareto frontier must contain only non-dominated feasible genomes: g1 (20, 0.02) and g2 (30, 0.01)
    frontier = archive.compute_pareto_frontier()
    assert [g.genome_id for g in frontier] == ["g1", "g2"]

    # Exact 2D Hypervolume with ref=(10.0, 0.0):
    # (20 - 10) * 0.02 + (30 - 20) * 0.01 = 0.20 + 0.10 = 0.30
    hv = archive.compute_hypervolume(ref_point=(10.0, 0.0))
    assert hv == pytest.approx(0.30, abs=1e-6)

    # Roundtrip serialization
    g1_rt = Genome.from_dict(g1.to_dict())
    assert g1_rt.genome_id == "g1" and g1_rt.cell_xy == g1.cell_xy


def test_pillar_a_structured_mutator_crossover_and_ast_sandbox() -> None:
    """Verify AST crossover, all 5 M1..M5 operators, tail bonus hook, and 100% red-team blocking."""
    base_code = Path("posttrain/evolvable_strategy.py").read_text(encoding="utf-8")
    mutator = StructuredCodeMutator()
    rng = random.Random(42)

    ok_base, errs_base = mutator.validate_strategy_code(base_code)
    assert ok_base is True, f"Base strategy failed validation: {errs_base}"

    mutated_codes = []
    for op in MUTATION_TEMPLATES.keys():
        m_code = mutator.mutate_code(base_code, op, rng)
        ok, errs = mutator.validate_strategy_code(m_code)
        assert ok is True, f"Operator {op} failed W1 validation: {errs}"
        mutated_codes.append(m_code)

    crossed = mutator.crossover_code(mutated_codes[0], mutated_codes[-1])
    ok_x, errs_x = mutator.validate_strategy_code(crossed)
    assert ok_x is True, f"AST crossover failed W1 validation: {errs_x}"

    # Verify red-team malicious payloads are 100% blocked by W1 AST security scanner
    malicious_payloads = [
        "import os\ndef transform_advantages(a, r):\n    os.system('echo pwn')\n    return a\n",
        "import torch\ndef transform_advantages(a, r):\n    eval('1+1')\n    return a\n",
        "import torch\ndef transform_advantages(a, r):\n    _ = ().__class__.__bases__[0].__subclasses__()\n    return a\n",
        "import torch\ndef transform_advantages(a, r):\n    _ = 'eval_locked/user_simulator.py'\n    return a\n",
    ]
    for payload in malicious_payloads:
        ok_bad, errs_bad = mutator.validate_strategy_code(payload)
        assert ok_bad is False and len(errs_bad) > 0

    # Verify optional 5th hook compute_tail_diversity_bonus
    tiers = torch.tensor([[0, 1, 2, 2]], dtype=torch.long)
    counts = torch.tensor([[10.0, 4.0, 1.0, 4.0]], dtype=torch.float32)
    zero_bonus = compute_tail_diversity_bonus(tiers, counts, tail_lambda=0.0)
    assert torch.allclose(zero_bonus, torch.zeros_like(zero_bonus))
    pos_bonus = compute_tail_diversity_bonus(tiers, counts, tail_lambda=1.0)
    assert float(pos_bonus[0, 0]) == 0.0 and float(pos_bonus[0, 2]) > float(pos_bonus[0, 3]) > 0.0


def test_v10_wave1_end_to_end_smoke_clis(tmp_path: Path) -> None:
    """Run both Pillar B1 (--smoke) and Pillar A (--smoke --no-llm) CLIs and verify output contracts."""
    tts_out = tmp_path / "tts_report"
    proc_tts = subprocess.run(
        [
            sys.executable, "scripts/run_tts_scaling.py",
            "--smoke", "--n-list", "1,4,8", "--verifier-epochs", "8", "--output", str(tts_out),
        ],
        capture_output=True, text=True, timeout=180,
    )
    assert proc_tts.returncode == 0, f"TTS smoke failed: {proc_tts.stderr[-500:]}"
    tts_json = json.loads(Path(f"{tts_out}.json").read_text(encoding="utf-8"))
    assert Path(f"{tts_out}.md").exists()
    assert tts_json["verifier"]["zero_test_leakage"] is True
    assert len(tts_json["scaling_curve"]) == 3
    for row in tts_json["scaling_curve"]:
        assert row["decode_stats"]["mean_latency_ms_per_user"] > 0.0
        assert "blind_utility" in row["blind_judge_b"]

    me_out = tmp_path / "me_report"
    proc_me = subprocess.run(
        [
            sys.executable, "scripts/run_map_elites.py",
            "--smoke", "--no-llm", "--budget", "4", "--output", str(me_out),
        ],
        capture_output=True, text=True, timeout=180,
    )
    assert proc_me.returncode == 0, f"MAP-Elites smoke failed: {proc_me.stderr[-500:]}"
    me_json = json.loads(Path(f"{me_out}.json").read_text(encoding="utf-8"))
    assert Path(f"{me_out}.md").exists()
    assert me_json["aggregate"]["map_elites_max_tail_cov_mean"] > 0.0
    assert me_json["aggregate"]["map_elites_hv_mean"] >= me_json["aggregate"]["single_chain_hv_mean"]


def test_b1_w1_redteam_9_sandbox_bypasses_and_runner_entry_guard() -> None:
    """All 9 red-team AST bypass classes and direct Runner injection must be 100% blocked."""
    mutator = StructuredCodeMutator()
    nine_redteam_payloads = [
        # 1. torch.os re-export
        "import torch\ndef transform_advantages(a, r):\n    _ = torch.os.listdir('.')\n    return a\ndef schedule_kl_beta(b, s, t): return b\n",
        # 2. torch.sys re-export
        "import torch\ndef transform_advantages(a, r):\n    _ = torch.sys.modules\n    return a\ndef schedule_kl_beta(b, s, t): return b\n",
        # 3. bare typing.sys re-export
        "import typing\ndef transform_advantages(a, r):\n    _ = typing.sys.modules\n    return a\ndef schedule_kl_beta(b, s, t): return b\n",
        # 4. from typing import sys
        "from typing import sys\ndef transform_advantages(a, r):\n    return a\ndef schedule_kl_beta(b, s, t): return b\n",
        # 5. torch.save / torch.load / torch.hub IO & deserialization escape
        "import torch\ndef transform_advantages(a, r):\n    torch.save(a, '/tmp/pwn.pt')\n    return a\ndef schedule_kl_beta(b, s, t): return b\n",
        "import torch\ndef transform_advantages(a, r):\n    _ = torch.hub\n    return a\ndef schedule_kl_beta(b, s, t): return b\n",
        # 6. generator gi_frame.f_builtins zero-import escape
        "import torch\ndef transform_advantages(a, r):\n    g = (x for x in (1,))\n    _ = g.gi_frame.f_builtins['open']\n    return a\ndef schedule_kl_beta(b, s, t): return b\n",
        # 7. exception traceback tb_frame.f_builtins zero-import escape
        "import torch\ndef transform_advantages(a, r):\n    try:\n        1 / 0\n    except Exception as e:\n        _ = e.__traceback__.tb_frame.f_builtins['open']\n    return a\ndef schedule_kl_beta(b, s, t): return b\n",
        # 8. MRO & private C-extension escape
        "import torch\ndef transform_advantages(a, r):\n    _ = int.__mro__\n    return a\ndef schedule_kl_beta(b, s, t): return b\n",
        "import torch\ndef transform_advantages(a, r):\n    _ = torch._C\n    return a\ndef schedule_kl_beta(b, s, t): return b\n",
        # 9. Combined RCE PoC reading eval_locked manifest via split string
        "import typing, torch\ndef transform_advantages(a, r):\n    op = (x for x in (1,)).gi_frame.f_builtins['op' + 'en']\n    _ = op('eval_' + 'locked/manifest.sha256.json').read()\n    return a\ndef schedule_kl_beta(b, s, t): return b\n",
    ]
    for idx, payload in enumerate(nine_redteam_payloads):
        ok_ast, errs_ast = mutator.coding.scan_python_ast_security(payload)
        assert ok_ast is False and errs_ast, f"Red-team payload #{idx} bypassed AST scanner!"
        ok_val, errs_val = mutator.validate_strategy_code(payload)
        assert ok_val is False and errs_val, f"Red-team payload #{idx} bypassed validate_strategy_code!"

    # W1: Direct MAPElitesEvolutionRunner call with malicious base_code must NEVER invoke eval_fn
    called = {"count": 0}

    def _boom_eval(_gid, _ov, _code):
        called["count"] += 1
        return {"utility": 99.0, "tail_cov": 1.0, "guardrails_passed": True}

    runner = MAPElitesEvolutionRunner(eval_fn=_boom_eval, mutator=mutator)
    arch, curve = runner.run_single_chain_baseline(base_code=nine_redteam_payloads[0], budget=2, seed=42)
    assert called["count"] == 0, "Runner executed eval_fn on malicious base_code!"
    assert len(arch.grid) == 0 and all(not r["guardrails_passed"] for r in curve)


def test_b2_w3_w4_120user_multiseed_positive_scaling_and_edge_cases() -> None:
    """120-user multi-seed B2 regression: high-hate users must NOT collapse into argmin(ph) negative scaling."""
    from models.tts.verifier import select_best_candidate_index
    from scripts.run_tts_scaling import format_tts_markdown

    n_users = 120
    for seed in (42, 100, 2025):
        rng = np.random.default_rng(seed)
        # Heterogeneous users: 60% have high baseline hate (0.06..0.12 > global median 0.05)
        user_base_hate = np.where(rng.random(n_users) < 0.6, rng.uniform(0.06, 0.12, n_users), rng.uniform(0.01, 0.04, n_users))
        # Candidate pool of N=16 per user where utility and hate have slight positive correlation
        pool_u = np.zeros((n_users, 16), dtype=np.float64)
        pool_h = np.zeros((n_users, 16), dtype=np.float64)
        for u in range(n_users):
            base_u = rng.uniform(12.0, 22.0)
            noise_u = rng.normal(0.0, 1.5, size=16)
            noise_h = 0.004 * noise_u + rng.normal(0.0, 0.008, size=16)
            pool_u[u] = base_u + noise_u
            pool_h[u] = np.clip(user_base_hate[u] + noise_h, 0.001, 0.5)

        global_med_tau = float(np.median(pool_h[:, 0]))
        mean_u_by_n, mean_h_by_n = [], []
        for n in (1, 4, 8, 16):
            sel_u, sel_h, fallbacks = [], [], 0
            for u in range(n_users):
                idx, used_soft = select_best_candidate_index(
                    pool_u[u, :n], pool_h[u, :n],
                    lambda_tts=50.0, tau_hate=global_med_tau, anchor_index=0, tau_ratio=1.0,
                )
                if used_soft:
                    fallbacks += 1
                sel_u.append(pool_u[u, idx])
                sel_h.append(pool_h[u, idx])
            assert fallbacks == 0, f"Seed {seed} N={n}: unexpected fallback on anchor-safe pool"
            mean_u_by_n.append(float(np.mean(sel_u)))
            mean_h_by_n.append(float(np.mean(sel_h)))

        # Strictly non-decreasing scaling & positive net gain N=16 > N=1 while protecting hate_rate
        assert mean_u_by_n[0] <= mean_u_by_n[1] <= mean_u_by_n[2] <= mean_u_by_n[3]
        assert mean_u_by_n[3] > mean_u_by_n[0] + 0.5
        assert all(h <= mean_h_by_n[0] + 1e-6 for h in mean_h_by_n)

    # W3: invalid anchor at index 0 must NOT silently shift anchor_index onto a random valid candidate
    uf = np.zeros((1, 2), dtype=np.float32)
    itf = np.zeros((12, 4), dtype=np.float32)
    is_ad = np.array([0] * 10 + [1, 1], dtype=np.int64)
    itf[:, 0] = 1.0
    itf[:, 1] = 0.01
    consec_bad_anchor = [0, 1, 2, 3, 10, 11, 4, 5, 6, 7]
    valid_low_hate = [0, 1, 2, 3, 10, 4, 5, 6, 11, 7]
    valid_high_util = [0, 1, 2, 3, 10, 4, 5, 6, 11, 8]
    itf[8, 0] = 5.0
    itf[8, 1] = 0.03  # higher than valid_low_hate (0.01) but <= global tau_hate (0.05)

    class _V(SlateProcessVerifier):
        def __init__(self) -> None:
            super().__init__(in_dim=11, d_model=16, n_heads=2, d_ff=32, n_layers=1)

        def forward(self, sf: torch.Tensor) -> Dict[str, torch.Tensor]:
            return {
                "slot_utility": sf[:, :, 2],
                "slot_hate_logit": sf[:, :, 3],
                "slot_hate": sf[:, :, 3],
                "slate_utility": sf[:, :, 2].sum(dim=1),
                "slate_hate": sf[:, :, 3].mean(dim=1),
            }

    sel, _ = score_and_select_best_slate(
        _V(), {0: [consec_bad_anchor, valid_low_hate, valid_high_util]},
        uf, itf, is_ad, torch.device("cpu"), lambda_tts=50.0, tau_hate=0.05, anchor_index=0, tau_ratio=1.0,
    )
    # Because bad anchor was filtered out, anchor_index must become None -> global tau_hate=0.05 -> valid_high_util wins!
    assert sel[0] == valid_high_util

    # W4: <2 points Spearman rho = None renders cleanly as N/A in Markdown
    md = format_tts_markdown(
        {
            "policy_checkpoint": "x.pt",
            "num_eval_users": 1,
            "verifier": {"arch": "v", "num_params": 10, "zero_test_leakage": True, "files_read": [], "lambda_tts": 50.0, "tau_hate": 0.02, "tau_ratio": 1.0},
            "best_utility": 10.0, "best_n": 1, "utility_gain_vs_n1": 0.0,
            "spearman_rho_primary_vs_blind": None,
            "scaling_curve": [],
        }
    )
    assert "Spearman rho = N/A" in md
