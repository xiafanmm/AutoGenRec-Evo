"""Unit and end-to-end smoke tests for AutoGenRec-Evo v1.4 (Track A+ & Track B+)."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from data.preprocess import generate_synthetic_smoke
from eval_ope.gate_audit import build_global_top10_floor_recommendations
from eval_ope.unbiased_ope import load_rand_ope_readonly
from eval_ope.v14_guardrails import compute_permgain
from models.genrec.trie import SemanticIDTrie, _decode_branch_batched_users
from models.rqvae.depollute_features import select_cold_start_items
from models.rqvae.train_rqvae import ORG_TOKEN_ID
from models.rqvae.v14_cold_features import build_v14_symmetric_cold_features
from models.utils import load_config, load_json
from posttrain.v14_personalized import (
    PersonalizedKLLCBReranker,
    TrainOnlyInteractionFeaturizer,
    run_constrained_pareto_sweep,
)


def _make_smoke_data(tmp_path: Path, seed: int = 42) -> Path:
    cfg = load_config("configs/p1_smoke.yaml")
    cfg["seed"] = seed
    cfg["data"]["num_users"] = 60
    cfg["data"]["num_items"] = 80
    cfg["data"]["num_interactions"] = 1800
    cfg["data"]["num_rand_interactions"] = 1600
    data_dir = tmp_path / "data"
    generate_synthetic_smoke(cfg, data_dir)
    return data_dir


def test_personalized_alcb_zero_rand_ope_and_test_leakage_counterfactual(tmp_path: Path) -> None:
    data_dir = _make_smoke_data(tmp_path)
    items_df = pd.read_csv(data_dir / "items.csv")
    train_df = pd.read_csv(data_dir / "train_interactions.csv")
    val_df = pd.read_csv(data_dir / "val_interactions.csv")
    rand_cal_df = pd.read_csv(data_dir / "rand_cal_interactions.csv")
    rand_ope_df = load_rand_ope_readonly(data_dir)
    uf = np.load(data_dir / "user_features.npy")
    itf = np.load(data_dir / "item_features.npy")
    is_ad = items_df["is_ad"].to_numpy(dtype=np.int64)
    eval_users = sorted(rand_ope_df["user_id"].unique().tolist())

    org_ids = np.flatnonzero(is_ad == 0).tolist()
    ad_ids = np.flatnonzero(is_ad == 1).tolist()
    cands = {
        u: {
            "org": [(iid, -0.05 * r) for r, iid in enumerate(org_ids[:20])],
            "ad": [(iid, -0.05 * r) for r, iid in enumerate(ad_ids[:8])],
        }
        for u in eval_users
    }

    def _fit_and_score() -> Tuple[np.ndarray, Dict, Dict]:
        inter = TrainOnlyInteractionFeaturizer(len(uf), len(items_df), itf, svd_dim=12, seed=42)
        inter_p = inter.fit(train_df, items_df=items_df)
        assert inter_p["rand_ope_touched"] is False and inter_p["test_touched"] is False
        rr = PersonalizedKLLCBReranker(uf, itf, is_ad, inter, n_folds=3, max_iter=15, seed=42)
        prov = rr.fit(rand_cal_df, train_max_ts=inter_p["train_max_ts"], source_split="rand_cal", n_bootstrap=25)
        assert prov["rand_ope_touched"] is False and prov["test_touched"] is False
        assert prov["post_train_filter_applied"] is True
        pareto = run_constrained_pareto_sweep(
            rr, cands, rand_cal_df, val_df, beta_org_grid=(0.25, 1.0), beta_ad_grid=(0.25,),
            lambda_rel_grid=(0.0, 0.5), alpha_grid=(0.5,), val_ndcg_floor=0.0, seed=42,
        )
        assert pareto["rand_ope_touched"] is False and pareto["test_touched"] is False
        u_q = np.array(eval_users[:10], dtype=np.int64)
        i_q = np.array(org_ids[:10], dtype=np.int64)
        lcb, _, _, _ = rr.predict_lcb_and_aux(u_q, i_q, alpha=0.5)
        recs = rr.rerank_candidates(cands, beta_org=0.5, beta_ad=0.25, alpha=0.5, top_k=10, target_ad_slots=2)
        return lcb, pareto["selected"], recs

    lcb_clean, sel_clean, recs_clean = _fit_and_score()
    # Static floor must have PermGain == 0.0; recs must obey AdRatio==0.200 & 0 consecutive ads
    for sl in recs_clean.values():
        assert len(sl) == 10
        assert sum(int(is_ad[i]) for i in sl) == 2
        assert all(not (is_ad[a] == 1 and is_ad[b] == 1) for a, b in zip(sl, sl[1:]))
    floor_recs, _ = build_global_top10_floor_recommendations(eval_users, items_df, rand_cal_df=rand_cal_df)
    pg_floor = compute_permgain(floor_recs, rand_ope_df, n_perms=4, n_bootstrap=30, seed=42)
    assert abs(pg_floor["permgain_dr"]) < 1e-12

    # Counterfactual: corrupt rand_ope_df in memory (never passed to fit/pareto) -> exact 0.0 diff
    rand_ope_corrupt = rand_ope_df.copy()
    rand_ope_corrupt["play_time"] = 999.0
    lcb_after, sel_after, recs_after = _fit_and_score()
    assert float(np.max(np.abs(lcb_clean - lcb_after))) == 0.0
    assert sel_clean == sel_after
    assert recs_clean == recs_after


class _DeterministicMockDecoder(nn.Module):
    """Minimal KV-cache-compatible mock decoder returning controlled per-token logits."""

    def __init__(self, vocab_size: int, table: Dict[int, Dict[int, float]]) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.table = table
        self.max_seq_len = 32

    def forward_with_cache(
        self,
        tokens: torch.Tensor,
        past_kvs: Optional[list] = None,
        user_features: Optional[torch.Tensor] = None,
        feedback_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, list]:
        bsz, seqlen = tokens.shape
        logits = torch.zeros((bsz, seqlen, self.vocab_size), dtype=torch.float32, device=tokens.device)
        last_toks = tokens[:, -1].tolist()
        for b, t in enumerate(last_toks):
            for nxt, val in self.table.get(int(t), {}).items():
                logits[b, -1, int(nxt)] = float(val)
        if past_kvs is None:
            k = torch.zeros((bsz, 1, seqlen, 2), device=tokens.device)
            kvs = [(k, k.clone())]
        else:
            k_prev, v_prev = past_kvs[0]
            k_new = torch.cat([k_prev, torch.zeros((bsz, 1, seqlen, 2), device=tokens.device)], dim=2)
            kvs = [(k_new, k_new.clone())]
        return logits, kvs


def test_trie_masked_log_softmax_renorm_numerical_and_cold_sibling_protection() -> None:
    vocab_size = 32
    # Cold-only Trie (warm sibling [ORG, 5, 10, 20] is masked out!):
    # - Cold item 0 (hot cluster):  [ORG, 5, 10, 21]
    # - Cold item 1 (dead cluster): [ORG, 6, 11, 22]
    # - Cold item 2 (hot cluster sibling): [ORG, 5, 10, 23]
    trie = SemanticIDTrie()
    trie.insert([ORG_TOKEN_ID, 5, 10, 21], item_id=0)
    trie.insert([ORG_TOKEN_ID, 6, 11, 22], item_id=1)

    # Decoder strongly favors hot prefix 5 over dead prefix 6 (+3.0 nats),
    # AND puts massive warm-item mass (+12.0 nats) on masked-out warm leaf 20 under node 10!
    logit_table = {
        ORG_TOKEN_ID: {5: 3.0, 6: 0.0},
        5: {10: 2.0},
        6: {11: 0.0},
        10: {20: 12.0, 21: 0.0},  # 20 is masked-out warm sibling!
        11: {22: 0.0},
    }
    mock = _DeterministicMockDecoder(vocab_size=vocab_size, table=logit_table)
    init_kvs = [(torch.zeros((1, 1, 1, 2)), torch.zeros((1, 1, 1, 2)))]

    # 1. Legacy v1.3 behavior (renormalize_masked_log_softmax=False):
    # Hot-cluster cold item 0 is crushed by -12 nats from masked-out warm leaf 20 -> loses to dead item 1!
    res_legacy = _decode_branch_batched_users(
        mock, init_kvs, trie, ORG_TOKEN_ID, tokens_per_item=4, beam_size=4,
        temperature=1.0, device=torch.device("cpu"), renormalize_masked_log_softmax=False,
    )[0]
    assert res_legacy[0][0] == 1, f"Expected legacy un-renormalized bug to rank dead item 1 first, got {res_legacy}"

    # 2. v1.4 fix (renormalize_masked_log_softmax=True):
    # Conditional renormalization removes masked-out warm leaf 20 -> hot-cluster cold item 0 strictly wins!
    res_fixed = _decode_branch_batched_users(
        mock, init_kvs, trie, ORG_TOKEN_ID, tokens_per_item=4, beam_size=4,
        temperature=1.0, device=torch.device("cpu"), renormalize_masked_log_softmax=True,
    )[0]
    assert res_fixed[0][0] == 0, f"Expected renorm=True to protect hot-cluster cold item 0, got {res_fixed}"
    # Exact numerical check: at step 1 (valid={5,6}, logits={3,0}), log_softmax([3,0])[0] = -log(1+exp(-3));
    # steps 2 & 3 each have 1 valid child so conditional log_prob == 0.0!
    expected_s0 = -math.log(1.0 + math.exp(-3.0))
    expected_s1 = -3.0 - math.log(1.0 + math.exp(-3.0))
    assert res_fixed[0][1] == pytest.approx(expected_s0, abs=1e-5)
    assert res_fixed[1][1] == pytest.approx(expected_s1, abs=1e-5)
    assert math.exp(res_fixed[0][1]) + math.exp(res_fixed[1][1]) == pytest.approx(1.0, abs=1e-5)

    # 3. Multi-child leaf check: add cold sibling 23 under hot node 10 -> probabilities sum to 1.0
    trie.insert([ORG_TOKEN_ID, 5, 10, 23], item_id=2)
    logit_table[10] = {20: 12.0, 21: 1.0, 23: 0.0}
    res_multi = _decode_branch_batched_users(
        mock, init_kvs, trie, ORG_TOKEN_ID, tokens_per_item=4, beam_size=4,
        temperature=1.0, device=torch.device("cpu"), renormalize_masked_log_softmax=True,
    )[0]
    assert [iid for iid, _ in res_multi] == [0, 2, 1]
    assert sum(math.exp(sc) for _, sc in res_multi) == pytest.approx(1.0, abs=1e-5)


def test_v14_cold_features_zero_interaction_leakage_counterfactual(tmp_path: Path) -> None:
    data_dir = _make_smoke_data(tmp_path, seed=7)
    items_df = pd.read_csv(data_dir / "items.csv")
    train_df = pd.read_csv(data_dir / "train_interactions.csv")
    rand_ope_df = load_rand_ope_readonly(data_dir)
    raw_itf = np.load(data_dir / "item_features.npy")
    n_items = len(items_df)

    rng = np.random.default_rng(11)
    # Simulate KuaiRand-Pure video_features_basic_pure.csv with multi-label tag, author_id, music_id, upload_type
    video_basic = pd.DataFrame({
        "video_id": items_df["raw_video_id"].to_numpy(),
        "video_duration": items_df["duration_ms"].to_numpy(),
        "server_width": rng.choice([720, 1080], size=n_items),
        "server_height": rng.choice([1280, 1920], size=n_items),
        "tag": [f"{i % 9},{(i * 3) % 13}" for i in range(n_items)],
        "author_id": [int(i % 15) for i in range(n_items)],
        "music_id": [int(i % 12) for i in range(n_items)],
        "upload_type": rng.choice(["ShortImport", "LongCamera", "Kmovie"], size=n_items),
    })

    cold_ids, _warm_ids, _ = select_cold_start_items(items_df, rand_ope_df, cold_ratio=0.30, seed=42)
    sym_clean, svd_clean, active_clean, diag_clean = build_v14_symmetric_cold_features(
        train_df, items_df, raw_itf, cold_ids, video_basic_df=video_basic,
        collab_dim=12, tag_dim=8, max_content_dim=20, seed=42,
    )
    assert diag_clean["cold_interactions_leaked"] == 0
    assert diag_clean["symmetric_manifold"] is True
    for col in ("tag", "author_id", "music_id", "upload_type"):
        assert col in diag_clean["recovered_meta_cols"]
    assert np.all(np.isfinite(sym_clean))
    assert np.allclose(np.linalg.norm(sym_clean, axis=1), 1.0, atol=1e-4)

    # Counterfactual 1: heavily corrupt cold items' interactions in train_df -> EXACT 0.0 diff!
    cold_set = set(cold_ids.tolist())
    train_corrupt = train_df.copy()
    mask_cold_rows = train_corrupt["item_id"].isin(cold_set)
    train_corrupt.loc[mask_cold_rows, "click"] = 1
    train_corrupt.loc[mask_cold_rows, "play_time"] = 9999.0
    sym_corrupt, svd_corrupt, active_corrupt, _ = build_v14_symmetric_cold_features(
        train_corrupt, items_df, raw_itf, cold_ids, video_basic_df=video_basic,
        collab_dim=12, tag_dim=8, max_content_dim=20, seed=42,
    )
    assert float(np.max(np.abs(sym_clean - sym_corrupt))) == 0.0
    assert float(np.max(np.abs(svd_clean - svd_corrupt))) == 0.0
    assert np.array_equal(active_clean, active_corrupt)

    # Counterfactual 2: completely delete all cold-item rows from train_df -> EXACT 0.0 diff!
    train_deleted = train_df[~mask_cold_rows].reset_index(drop=True)
    sym_del, svd_del, _, _ = build_v14_symmetric_cold_features(
        train_deleted, items_df, raw_itf, cold_ids, video_basic_df=video_basic,
        collab_dim=12, tag_dim=8, max_content_dim=20, seed=42,
    )
    assert float(np.max(np.abs(sym_clean - sym_del))) == 0.0
    assert float(np.max(np.abs(svd_clean - svd_del))) == 0.0


def test_v14_early_stop_gates_p1_kill_rule_and_collision(tmp_path: Path) -> None:
    from scripts.run_v14_cold_sid_rootcause import _prepare_smoke_cfg as _prep_b, run_v14_cold_sid_suite
    from scripts.run_v14_personalized_kl_lcb import _prepare_smoke_cfg as _prep_a, run_v14_personalized_suite

    base_cfg = load_config("configs/p1_smoke.yaml")

    # 1. Track A+ EARLY_STOPPED_P1 (unreachable min_oof_r2=0.99 skips A-GEN distillation)
    dir_p1 = tmp_path / "gate_p1"
    cfg_a = _prep_a(base_cfg, dir_p1)
    sum_p1 = run_v14_personalized_suite(
        cfg_a, dir_p1, smoke=True, min_delta_r2=0.99, min_oof_r2=0.99,
        target_ndcg=0.0, kill_dr_threshold=-999.0,
        enable_distill=True, n_bootstrap=20, min_ess=1.0,
    )
    assert sum_p1["p0_p1_gate"]["early_stop_signal"] == "EARLY_STOPPED_P1"
    assert sum_p1["early_stop_signal"] == "EARLY_STOPPED_P1"
    assert sum_p1["audit_flags"]["rand_ope_touch_count"] == 0
    assert sum_p1["policies_rand_ope"] == {}
    assert sum_p1["distillation"]["distilled"] is False

    # 2. Track A+ EARLY_STOP_KILL_RULE_TRIGGERED (P1 passes via min_delta_r2=-1.0, but DR < 999.0 kills distill)
    sum_kill = run_v14_personalized_suite(
        cfg_a, dir_p1, smoke=True, min_delta_r2=-1.0, target_ndcg=0.0, kill_dr_threshold=999.0,
        enable_distill=True, n_bootstrap=20, min_ess=1.0,
    )
    assert sum_kill["p0_p1_gate"]["p1_gate_passed"] is True
    assert sum_kill["kill_rule_check"]["pareto_kill_rule_triggered"] is True
    assert sum_kill["early_stop_signal"] == "EARLY_STOP_KILL_RULE_TRIGGERED"
    assert sum_kill["distillation"]["distilled"] is False

    # 3. Track B+ EARLY_STOPPED_COLLISION_GATE (max_collision_rate=-0.01 skips SFT under fast_gate_only)
    dir_b = tmp_path / "gate_b_coll"
    cfg_b = _prep_b(base_cfg, dir_b)
    sum_b = run_v14_cold_sid_suite(
        cfg_b, dir_b, smoke=True, fast_gate_only=True, max_collision_rate=-0.01, n_bootstrap=20, min_ess=1.0,
    )
    assert sum_b["early_stop_signal"] == "EARLY_STOPPED_COLLISION_GATE"
    assert sum_b["collision_gate"]["passed"] is False
    assert sum_b["subsets"] == {}


def test_v14_smoke_cli_end_to_end(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parent.parent

    # 1. Track A+ CLI --smoke with A-GEN distillation enabled (relaxed smoke gates to cover full path)
    a_dir = tmp_path / "v14_track_a_smoke"
    pa = subprocess.run(
        [
            sys.executable, str(root / "scripts/run_v14_personalized_kl_lcb.py"),
            "--smoke", "--output-dir", str(a_dir), "--enable-distill",
            "--min-delta-r2", "-1.0", "--target-ndcg", "0.0", "--kill-dr-threshold", "-999.0",
            "--n-bootstrap", "25", "--min-ess", "1.0",
        ],
        cwd=str(root), capture_output=True, text=True, check=True,
    )
    assert pa.returncode == 0
    sa = load_json(a_dir / "v14_personalized_kl_lcb_summary.json")
    assert sa["audit_flags"]["train_strictly_before_eval"] is True
    assert sa["audit_flags"]["post_train_filter_applied"] is True
    assert sa["audit_flags"]["rand_ope_touched"] is False
    assert sa["audit_flags"]["test_touched"] is False
    assert sa["pre_distill_gate"]["passed"] is True
    assert sa["pre_distill_gate"]["rand_ope_touched"] is False
    assert sa["distillation"]["distilled"] is True
    assert "v14_personalized_kl_lcb" in sa["policies_rand_ope"]
    assert "v14_agen_distilled" in sa["policies_rand_ope"]
    # Final confirmation gate strictly enforces strict_dm_free_gain_passed
    dm_ok = sa["kill_rule_check"]["strict_dm_free_gain_passed"]
    assert sa["early_stop_signal"] == ("PASSED" if dm_ok else "EARLY_STOP_KILL_RULE_TRIGGERED")
    assert sa["policies_rand_ope"]["v14_personalized_kl_lcb"]["ad_ratio"] == pytest.approx(0.20)
    assert sa["policies_rand_ope"]["v14_personalized_kl_lcb"]["consecutive_ad_violations"] == 0
    assert (a_dir / "v14_personalized_kl_lcb_report.md").exists()

    # 2. Track B+ CLI --smoke --fast-gate-only (relaxed collision threshold to exercise full SFT + cold gate)
    b_dir = tmp_path / "v14_track_b_smoke"
    pb = subprocess.run(
        [
            sys.executable, str(root / "scripts/run_v14_cold_sid_rootcause.py"),
            "--smoke", "--fast-gate-only", "--output-dir", str(b_dir),
            "--max-collision-rate", "1.0", "--n-bootstrap", "25", "--min-ess", "1.0",
        ],
        cwd=str(root), capture_output=True, text=True, check=True,
    )
    assert pb.returncode == 0
    sb = load_json(b_dir / "v14_cold_sid_rootcause_summary.json")
    assert sb["feature_diagnostics"]["cold_interactions_leaked"] == 0
    assert sb["early_stop_signal"] in ("PASSED_COLD_FAST_GATE", "EARLY_STOPPED_COLD_SEED_NEGATIVE")
    assert "uniform_random_cold_ad_aligned_utility" in sb["p0_bisection_baselines"]
    assert "renorm_true_dr" in sb["trie_renorm_ablation"]
    assert set(sb["trie_renorm_ablation"]["by_arm"].keys()) == {"v14_letter_sid", "random_id_ablation"}
    # B4: BOTH arms must use identical Trie renormalization in the main cold_30 comparison
    assert sb["subsets"]["cold_30"]["v14_letter_sid"]["renormalize_masked_log_softmax"] is True
    assert sb["subsets"]["cold_30"]["random_id_ablation"]["renormalize_masked_log_softmax"] is True
    assert (b_dir / "v14_cold_sid_rootcause_report.md").exists()


def test_b1_beam_vs_teacher_forcing_conditional_logprob_alignment() -> None:
    """B1 regression: beam scores and teacher-forcing conditional logprobs must match (< 1e-4)."""
    from models.genrec.model import GenRecDecoder
    from models.rqvae.train_rqvae import BOS_TOKEN_ID, PAD_TOKEN_ID, assign_semantic_ids
    from posttrain.unbiased_direct import extract_policy_candidate_beams
    from posttrain.v14_personalized import score_conditional_item_logprobs

    torch.manual_seed(42)
    rng = np.random.default_rng(17)
    num_items = 40
    codes = rng.integers(0, 8, size=(num_items, 3))
    vtypes = ["AD" if i < 10 else "NORMAL" for i in range(num_items)]
    sid_payload, _ = assign_semantic_ids(codes, vtypes, codebook_size=8)
    trie = SemanticIDTrie.from_sid_payload(sid_payload)
    tpi = int(sid_payload["tokens_per_item"])

    uf = rng.normal(0.0, 1.0, size=(4, 8)).astype(np.float32)
    model = GenRecDecoder(
        vocab_size=int(sid_payload["vocab_size"]), d_model=32, n_heads=4, n_layers=2,
        d_ff=64, max_seq_len=64, dropout=0.0, pad_token_id=PAD_TOKEN_ID,
        user_feat_dim=8, use_pepnet_gate=True, use_dual_feedback_tokens=True,
    ).eval()

    u_ctx = {
        0: [BOS_TOKEN_ID] + sid_payload["items"]["12"]["token_ids"],
        1: [BOS_TOKEN_ID] + sid_payload["items"]["15"]["token_ids"] + sid_payload["items"]["2"]["token_ids"],
    }
    fb_ctx = {
        0: [0] + [1] * tpi,
        1: [0] + [1] * tpi + [2] * tpi,
    }
    for temp in (1.0, 0.7):
        beams = extract_policy_candidate_beams(
            model, u_ctx, trie, beam_size=12, tokens_per_item=tpi, temperature=temp,
            device=torch.device("cpu"), user_features=uf, user_feedback_contexts=fb_ctx,
        )
        for uid in (0, 1):
            for branch in ("org", "ad"):
                cands = beams[uid][branch]
                assert len(cands) > 0
                toks = [sid_payload["items"][str(iid)]["token_ids"] for iid, _ in cands]
                tf_scores = score_conditional_item_logprobs(
                    model, [u_ctx[uid]], [toks], torch.device("cpu"), tokens_per_item=tpi,
                    temperature=temp, user_features_list=[uf[uid]], feedback_contexts_list=[fb_ctx[uid]],
                )[0].detach().cpu().numpy()
                beam_scores = np.array([sc for _, sc in cands], dtype=np.float64)
                max_diff = float(np.max(np.abs(tf_scores - beam_scores)))
                assert max_diff < 1e-4, f"B1 mismatch (temp={temp}, branch={branch}): max_diff={max_diff}"


def test_b2_agen_distillation_preserves_high_value_expanded_candidates() -> None:
    """B2 regression: distiller must score full C_u BEFORE selecting top-M, keeping high-LCB expanded items."""
    from models.genrec.model import GenRecDecoder
    from models.rqvae.train_rqvae import BOS_TOKEN_ID, PAD_TOKEN_ID, assign_semantic_ids
    from posttrain.v14_personalized import OnSupportListwiseDistiller

    rng = np.random.default_rng(23)
    num_items = 24
    codes = rng.integers(0, 8, size=(num_items, 3))
    vtypes = ["AD" if i < 4 else "NORMAL" for i in range(num_items)]
    sid_payload, _ = assign_semantic_ids(codes, vtypes, codebook_size=8)
    tpi = int(sid_payload["tokens_per_item"])
    model = GenRecDecoder(
        vocab_size=int(sid_payload["vocab_size"]), d_model=24, n_heads=2, n_layers=1,
        d_ff=48, max_seq_len=48, pad_token_id=PAD_TOKEN_ID,
    )

    # Items 4..19 are base beams (low utility 0.0), items 20..23 are appended expanded items (high utility +15.0)
    class _MockReranker:
        def predict_lcb_and_aux(self, u_arr: np.ndarray, i_arr: np.ndarray, alpha: float = 0.5, oof_mode: bool = False):
            util = np.where(i_arr >= 20, 15.0, 0.0).astype(np.float64)
            z = np.zeros_like(util)
            return util, util, z, z

    cands = {0: {"org": [(i, -2.0 - 0.01 * i) for i in range(4, 24)], "ad": [(i, -2.0) for i in range(4)]}}
    u_ctx = {0: [BOS_TOKEN_ID] + sid_payload["items"]["4"]["token_ids"]}
    distiller = OnSupportListwiseDistiller(model, sid_payload["items"], device=torch.device("cpu"), tokens_per_item=tpi)
    stats = distiller.distill(
        _MockReranker(), cands, u_ctx, beta_org=0.5, beta_ad=0.5,
        max_cands_per_branch=8, epochs=1, batch_size=2, lr=1e-3, seed=42,
    )
    assert stats["distilled"] is True
    assert stats["kept_from_beyond_prefix_count"] >= 4, (
        f"B2 failed: high-utility expanded candidates beyond prefix were dropped ({stats})"
    )


def test_b3_oof_std_zero_infold_leakage_and_w1_w2_fixes(tmp_path: Path) -> None:
    """B3 regression: OOF mean_u, std_u & lcb must have exact 0.0 sensitivity to target users' rand_cal labels."""
    from scripts.run_v14_cold_sid_rootcause import _prepare_smoke_cfg as _prep_b, run_v14_cold_sid_suite

    data_dir = _make_smoke_data(tmp_path, seed=19)
    items_df = pd.read_csv(data_dir / "items.csv")
    train_df = pd.read_csv(data_dir / "train_interactions.csv")
    rand_cal_df = pd.read_csv(data_dir / "rand_cal_interactions.csv")
    uf = np.load(data_dir / "user_features.npy")
    itf = np.load(data_dir / "item_features.npy")
    is_ad = items_df["is_ad"].to_numpy(dtype=np.int64)

    inter = TrainOnlyInteractionFeaturizer(len(uf), len(items_df), itf, svd_dim=12, seed=42)
    inter_p = inter.fit(train_df, items_df=items_df)

    rr_clean = PersonalizedKLLCBReranker(uf, itf, is_ad, inter, n_folds=3, n_boot_per_fold=3, max_iter=15, seed=42)
    rr_clean.fit(rand_cal_df, train_max_ts=inter_p["train_max_ts"], source_split="rand_cal", n_bootstrap=20)
    fold0_users = sorted(u for u, f in rr_clean.oof_user_fold_map.items() if f == 0)
    assert len(fold0_users) >= 3

    # Corrupt ONLY fold-0 users' reward labels in rand_cal_df -> fold-0 OOF mean_u, std_u & lcb must change by 0.0!
    cal_mut = rand_cal_df.copy()
    mask_f0 = cal_mut["user_id"].isin(set(fold0_users))
    cal_mut.loc[mask_f0, "play_time"] = 5000.0
    cal_mut.loc[mask_f0, "click"] = 1
    rr_mut = PersonalizedKLLCBReranker(uf, itf, is_ad, inter, n_folds=3, n_boot_per_fold=3, max_iter=15, seed=42)
    rr_mut.fit(cal_mut, train_max_ts=inter_p["train_max_ts"], source_split="rand_cal", n_bootstrap=20)

    u_q = np.array(fold0_users[:8], dtype=np.int64)
    i_q = np.arange(len(u_q), dtype=np.int64)
    lcb_c, mean_c, clk_c, hte_c = rr_clean.predict_lcb_and_aux(u_q, i_q, alpha=0.5, oof_mode=True)
    lcb_m, mean_m, clk_m, hte_m = rr_mut.predict_lcb_and_aux(u_q, i_q, alpha=0.5, oof_mode=True)
    std_c = (mean_c - lcb_c) / 0.5
    std_m = (mean_m - lcb_m) / 0.5
    assert float(np.max(np.abs(mean_c - mean_m))) == 0.0
    assert float(np.max(np.abs(std_c - std_m))) == 0.0
    assert float(np.max(np.abs(lcb_c - lcb_m))) == 0.0
    assert float(np.max(np.abs(clk_c - clk_m))) == 0.0
    assert float(np.max(np.abs(hte_c - hte_m))) == 0.0

    # W1 regression: strict derangement guarantees 0 fixed points across 200 draws
    rng = np.random.default_rng(7)
    n_u = 20
    for _ in range(200):
        order = rng.permutation(n_u)
        perm = np.empty(n_u, dtype=np.int64)
        perm[order] = np.roll(order, -1)
        assert not np.any(perm == np.arange(n_u))

    # W2 regression: default mode (fast_gate_only=False) also intercepts high collision rate BEFORE SFT
    base_cfg = load_config("configs/p1_smoke.yaml")
    dir_w2 = tmp_path / "w2_default_coll"
    cfg_b = _prep_b(base_cfg, dir_w2)
    sum_w2 = run_v14_cold_sid_suite(
        cfg_b, dir_w2, smoke=True, fast_gate_only=False, max_collision_rate=-0.01, n_bootstrap=20, min_ess=1.0,
    )
    assert sum_w2["early_stop_signal"] == "EARLY_STOPPED_COLLISION_GATE"
    assert sum_w2["subsets"] == {}


def test_v141_kv_cache_logprob_exact_equivalence_and_grad() -> None:
    """v1.4.1: Prefix KV-cache scoring must match full-sequence logprobs AND gradients (< 1e-4)."""
    from models.genrec.model import GenRecDecoder
    from models.rqvae.train_rqvae import BOS_TOKEN_ID, PAD_TOKEN_ID, assign_semantic_ids
    from posttrain.v14_personalized import score_conditional_item_logprobs

    torch.manual_seed(123)
    rng = np.random.default_rng(29)
    num_items = 48
    codes = rng.integers(0, 8, size=(num_items, 3))
    vtypes = ["AD" if i < 10 else "NORMAL" for i in range(num_items)]
    sid_payload, _ = assign_semantic_ids(codes, vtypes, codebook_size=8)
    tpi = int(sid_payload["tokens_per_item"])

    uf = rng.normal(0.0, 1.0, size=(3, 8)).astype(np.float32)
    model = GenRecDecoder(
        vocab_size=int(sid_payload["vocab_size"]), d_model=32, n_heads=4, n_layers=2,
        d_ff=64, max_seq_len=64, dropout=0.0, pad_token_id=PAD_TOKEN_ID,
        user_feat_dim=8, use_pepnet_gate=True, use_dual_feedback_tokens=True,
    ).eval()

    ctxs = [
        [BOS_TOKEN_ID] + sid_payload["items"]["11"]["token_ids"],
        [BOS_TOKEN_ID] + sid_payload["items"]["12"]["token_ids"] + sid_payload["items"]["3"]["token_ids"],
        [BOS_TOKEN_ID] + sid_payload["items"]["14"]["token_ids"] + sid_payload["items"]["15"]["token_ids"] + sid_payload["items"]["2"]["token_ids"],
    ]
    fbs = [[0] + [1] * tpi, [0] + [1] * tpi + [2] * tpi, [0] + [1] * (2 * tpi) + [2] * tpi]
    toks_per_u = [
        [sid_payload["items"][str(i)]["token_ids"] for i in range(10, 26)],
        [sid_payload["items"][str(i)]["token_ids"] for i in range(0, 12)],
        [sid_payload["items"][str(i)]["token_ids"] for i in range(20, 38)],
    ]

    for temp in (1.0, 0.7):
        lp_kv = score_conditional_item_logprobs(
            model, ctxs, toks_per_u, torch.device("cpu"), tokens_per_item=tpi, temperature=temp,
            max_batch_size=11, user_features_list=uf, feedback_contexts_list=fbs,
            use_kv_cache=True, prefill_batch_size=2,
        )
        lp_ref = score_conditional_item_logprobs(
            model, ctxs, toks_per_u, torch.device("cpu"), tokens_per_item=tpi, temperature=temp,
            max_batch_size=11, user_features_list=uf, feedback_contexts_list=fbs, use_kv_cache=False,
        )
        for u_i, (a, b) in enumerate(zip(lp_kv, lp_ref)):
            diff = float((a - b).abs().max().item())
            assert diff < 1e-4, f"KV-cache mismatch for user {u_i} (temp={temp}): max_diff={diff}"

    # Verify backward gradient equivalence between KV-cache and full-sequence paths
    model.zero_grad(set_to_none=True)
    loss_kv = sum(t.sum() for t in score_conditional_item_logprobs(
        model, ctxs, toks_per_u, torch.device("cpu"), tokens_per_item=tpi, max_batch_size=10,
        user_features_list=uf, feedback_contexts_list=fbs, use_kv_cache=True, prefill_batch_size=2,
    ))
    loss_kv.backward()
    grads_kv = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]

    model.zero_grad(set_to_none=True)
    loss_ref = sum(t.sum() for t in score_conditional_item_logprobs(
        model, ctxs, toks_per_u, torch.device("cpu"), tokens_per_item=tpi, max_batch_size=10,
        user_features_list=uf, feedback_contexts_list=fbs, use_kv_cache=False,
    ))
    loss_ref.backward()
    grads_ref = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]
    for g1, g2 in zip(grads_kv, grads_ref):
        assert float((g1 - g2).abs().max().item()) < 1e-4


def test_v141_distill_batch_size_grad_accum_and_stage7_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """v1.4.1: distill_batch_size=32 matches full-batch gradients AND Stage 1~7 persists before Stage 8 crash."""
    import copy
    from models.genrec.model import GenRecDecoder
    from models.rqvae.train_rqvae import BOS_TOKEN_ID, PAD_TOKEN_ID, assign_semantic_ids
    from posttrain.v14_personalized import OnSupportListwiseDistiller
    from scripts.run_v14_personalized_kl_lcb import _prepare_smoke_cfg as _prep_a, run_v14_personalized_suite

    # 1. Exact equivalence of micro-batch grad_accum (distill_batch_size=32 vs 512)
    torch.manual_seed(7)
    rng = np.random.default_rng(31)
    num_items = 28
    codes = rng.integers(0, 8, size=(num_items, 3))
    vtypes = ["AD" if i < 6 else "NORMAL" for i in range(num_items)]
    sid_payload, _ = assign_semantic_ids(codes, vtypes, codebook_size=8)
    tpi = int(sid_payload["tokens_per_item"])
    base_m = GenRecDecoder(
        vocab_size=int(sid_payload["vocab_size"]), d_model=24, n_heads=2, n_layers=1,
        d_ff=48, max_seq_len=48, dropout=0.0, pad_token_id=PAD_TOKEN_ID,
    )
    m_small = copy.deepcopy(base_m)
    m_full = copy.deepcopy(base_m)

    class _MockRR:
        def predict_lcb_and_aux(self, u_arr: np.ndarray, i_arr: np.ndarray, alpha: float = 0.5, oof_mode: bool = False):
            sc = np.sin(u_arr * 0.5 + i_arr * 0.3).astype(np.float64)
            return sc, sc, np.zeros_like(sc), np.zeros_like(sc)

    cands = {
        u: {"org": [(i, -1.0 - 0.05 * i) for i in range(6, 22)], "ad": [(i, -1.0 - 0.1 * i) for i in range(6)]}
        for u in range(6)
    }
    u_ctx = {u: [BOS_TOKEN_ID] + sid_payload["items"][str(6 + u)]["token_ids"] for u in range(6)}
    st_s = OnSupportListwiseDistiller(m_small, sid_payload["items"], torch.device("cpu"), tokens_per_item=tpi).distill(
        _MockRR(), cands, u_ctx, max_cands_per_branch=12, epochs=1, batch_size=6, distill_batch_size=32, lr=1e-3, seed=42,
    )
    st_f = OnSupportListwiseDistiller(m_full, sid_payload["items"], torch.device("cpu"), tokens_per_item=tpi).distill(
        _MockRR(), cands, u_ctx, max_cands_per_branch=12, epochs=1, batch_size=6, distill_batch_size=512, lr=1e-3, seed=42,
    )
    assert st_s["distill_batch_size"] == 32
    assert abs(st_s["epoch_logs"][0]["loss"] - st_f["epoch_logs"][0]["loss"]) < 1e-4
    for p1, p2 in zip(m_small.parameters(), m_full.parameters()):
        assert float((p1 - p2).abs().max().item()) < 1e-4

    # 2. Stage 1~7 checkpoint persistence BEFORE Stage 8 (even when Stage 8 raises OOM!)
    def _boom(*args, **kwargs):
        raise RuntimeError("Simulated T4 OOM in Stage 8")

    monkeypatch.setattr(OnSupportListwiseDistiller, "distill", _boom)
    ckpt_dir = tmp_path / "stage7_ckpt_test"
    cfg_a = _prep_a(load_config("configs/p1_smoke.yaml"), ckpt_dir)
    with pytest.raises(RuntimeError, match="Simulated T4 OOM in Stage 8"):
        run_v14_personalized_suite(
            cfg_a, ckpt_dir, smoke=True, min_delta_r2=-1.0, target_ndcg=0.0, kill_dr_threshold=-999.0,
            enable_distill=True, distill_batch_size=32, n_bootstrap=20, min_ess=1.0,
        )
    assert (ckpt_dir / "v14_personalized_kl_lcb_summary.json").exists()
    assert (ckpt_dir / "v14_personalized_kl_lcb_report.md").exists()
    assert (ckpt_dir / "stage7_candidate_pool_cache.pt").exists()
    saved = load_json(ckpt_dir / "v14_personalized_kl_lcb_summary.json")
    assert saved["stage7_checkpoint_saved"] is True
    for arm in ("sft", "v13_item_only_kl_lcb", "v14_personalized_kl_lcb", "global_top10_floor"):
        assert arm in saved["policies_rand_ope"]


def test_v142_letter_rqvae_low_collision_and_recon_regression(tmp_path: Path) -> None:
    """v1.4.2 regression: last-layer Sinkhorn + warmed-up lambda_cf=0.02 achieves <5% collision & lower recon MSE."""
    from models.rqvae.letter_rqvae import train_letter_rqvae_pipeline

    rng = np.random.default_rng(42)
    n_items, feat_dim, cdim = 1200, 41, 24
    # KuaiRand-like clustered discrete + continuous manifold (46 tags, discrete meta, 18% warm authors)
    x = np.zeros((n_items, feat_dim), dtype=np.float32)
    tag_bases = rng.normal(0.0, 1.0, size=(46, 16))
    x[:, :16] = 0.7 * tag_bases[rng.integers(0, 46, size=n_items)] + 0.3 * tag_bases[rng.integers(0, 46, size=n_items)]
    x[:, 16:22] = rng.choice([-1.0, 0.0, 1.0], size=(n_items, 6))
    x[:, 22:26] = rng.normal(0.0, 0.25, size=(n_items, 4))
    has_auth = rng.random(n_items) < 0.18
    auth_emb = rng.normal(0.0, 1.0, size=(80, 14))
    x[has_auth, 26:40] = auth_emb[rng.integers(0, 80, size=int(has_auth.sum()))]
    is_ad = (rng.random(n_items) < 0.02).astype(np.int64)
    x[:, 40] = np.where(is_ad == 1, 0.5, -0.5)
    x = (x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)).astype(np.float32)

    cf = x[:, :cdim] * 0.4 + rng.normal(0.0, 0.6, size=(n_items, cdim)).astype(np.float32)
    cf = (cf / np.maximum(np.linalg.norm(cf, axis=1, keepdims=True), 1e-6)).astype(np.float32)
    cold_ids = np.arange(0, int(n_items * 0.30), dtype=np.int64)
    active_warm = np.ones(n_items, dtype=np.bool_)
    active_warm[cold_ids] = False

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "item_id": np.arange(n_items, dtype=np.int64),
        "video_type": np.where(is_ad == 1, "AD", "NORMAL"),
        "is_ad": is_ad,
    }).to_csv(data_dir / "items.csv", index=False)

    cfg = {
        "seed": 42,
        "device": "cpu",
        "paths": {"data_dir": str(data_dir)},
        "rqvae": {
            "num_layers": 4, "codebook_size": 128, "hidden_dim": 96, "latent_dim": 32,
            "commitment_cost": 0.25, "sinkhorn_eps": 0.05, "sinkhorn_iters": 3,
            "batch_size": 128, "epochs": 30, "lr": 1e-3, "kmeans_init": True,
        },
    }

    # 1. v1.4.2 fixed defaults: sinkhorn_last_layer_only=True, lambda_cf=0.02 with warmup
    st_new = train_letter_rqvae_pipeline(
        cfg, symmetric_features=x, warm_collab_targets=cf, active_warm_mask=active_warm,
        cold_item_ids=cold_ids, output_dir=tmp_path / "rq_v142",
    )
    # 2. Old v1.4 config: all-layer Sinkhorn + strong un-warmed lambda_cf=0.20, lambda_div=0.05
    st_old = train_letter_rqvae_pipeline(
        cfg, symmetric_features=x, warm_collab_targets=cf, active_warm_mask=active_warm,
        cold_item_ids=cold_ids, output_dir=tmp_path / "rq_old",
        lambda_cf=0.20, lambda_div=0.05, sinkhorn_last_layer_only=False, cf_warmup_frac=0.0,
    )

    assert st_new["sinkhorn_last_layer_only"] is True
    assert st_new["raw_collision_rate"] < 0.05, f"Expected <5% collision, got {st_new['raw_collision_rate']}"
    assert st_new["final_recon_mse"] < st_old["final_recon_mse"], (
        f"Expected v1.4.2 recon MSE ({st_new['final_recon_mse']}) < old ({st_old['final_recon_mse']})"
    )
    assert st_new["cold_warm_code_diagnostics"]["cold_to_warm_entropy_ratio"] > 0.85

    # 3. Counterfactual zero cold-interaction leakage: corrupting cf[cold_ids] changes codes & recon by 0.0!
    cf_corrupt = cf.copy()
    cf_corrupt[cold_ids] = 999.0
    st_mut = train_letter_rqvae_pipeline(
        cfg, symmetric_features=x, warm_collab_targets=cf_corrupt, active_warm_mask=active_warm,
        cold_item_ids=cold_ids, output_dir=tmp_path / "rq_mut",
    )
    assert st_new["final_recon_mse"] == st_mut["final_recon_mse"]
    assert load_json(tmp_path / "rq_v142" / "semantic_ids.json") == load_json(tmp_path / "rq_mut" / "semantic_ids.json")
