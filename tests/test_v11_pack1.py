"""Unit & smoke tests for AutoGenRec-Evo v1.1 Pack 1:
#1 Prefix-MMR Diversity + Tail Quota, #2 Grouped PCOC Calibration + Value-Rank Fusion, #7 Dynamic-N Early Stop.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import pytest
import torch

from data.preprocess import generate_synthetic_smoke
from eval_shift.shifted_simulator import compute_item_exposure_tiers
from models.genrec.model import GenRecDecoder
from models.genrec.trie import SemanticIDTrie
from models.rqvae.train_rqvae import AD_TOKEN_ID, BOS_TOKEN_ID, ORG_TOKEN_ID, PAD_TOKEN_ID
from models.tts.search import (
    TTSBestOfNDecoder,
    compute_prefix_similarity,
    compute_slate_prefix_redundancy,
    count_organic_tail_items,
    has_consecutive_ads,
    is_slate_structurally_valid,
    score_and_select_best_slate,
    select_organic_items_prefix_mmr,
)
from models.tts.verifier import (
    FORBIDDEN_VERIFIER_FILES,
    GroupPCOCCalibrator,
    SlateProcessVerifier,
    VerifierTrainer,
    compute_user_activity_buckets,
    fuse_value_rank_scores,
    load_verifier,
)


class _ItemFeatureMockVerifier(SlateProcessVerifier):
    """Deterministic verifier: item_feat[0] -> slot utility, item_feat[1] -> slot hate."""

    def __init__(self, user_dim: int, item_dim: int) -> None:
        super().__init__(in_dim=user_dim + item_dim + 5, d_model=16, n_heads=2, d_ff=32, n_layers=1)
        self.user_dim = int(user_dim)

    def forward(self, slate_features: torch.Tensor) -> Dict[str, torch.Tensor]:
        slot_u = slate_features[:, :, self.user_dim]
        slot_h = torch.clamp(slate_features[:, :, self.user_dim + 1], 0.0, 1.0)
        return {
            "slot_utility": slot_u,
            "slot_hate_logit": slot_h,
            "slot_hate": slot_h,
            "slate_utility": slot_u.sum(dim=1),
            "slate_hate": slot_h.mean(dim=1),
        }


def test_v11_zero_test_leakage_pcoc_and_tail_tiers(tmp_path: Path) -> None:
    """PCOC calibrator, user activity buckets, and tail tiers must work with all test/rand_ope files deleted."""
    data_dir = tmp_path / "data"
    cfg = {
        "seed": 42,
        "paths": {"data_dir": str(data_dir)},
        "data": {
            "synthetic_smoke": True,
            "num_users": 48,
            "num_items": 60,
            "ad_ratio": 0.20,
            "num_interactions": 960,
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
        "tts_verifier": {
            "d_model": 32,
            "n_heads": 4,
            "d_ff": 64,
            "n_layers": 2,
            "batch_size": 16,
            "copr_pair_weighting": True,
        },
    }
    generate_synthetic_smoke(cfg, data_dir)

    for fname in FORBIDDEN_VERIFIER_FILES:
        p = data_dir / fname
        if p.exists():
            p.unlink()

    train_df = pd.read_csv(data_dir / "train_interactions.csv")
    user_buckets, b_meta = compute_user_activity_buckets(train_df, num_users=48)
    assert user_buckets.shape == (48,)
    assert set(np.unique(user_buckets).tolist()).issubset({0, 1, 2})
    assert sum(b_meta["counts"].values()) == 48

    item_tiers, t_meta = compute_item_exposure_tiers(train_df, num_items=60)
    assert item_tiers.shape == (60,)
    assert t_meta["tail_count"] > 0

    trainer = VerifierTrainer(cfg=cfg, device=torch.device("cpu"))
    _verifier, meta = trainer.train(
        output_dir=tmp_path / "tts_out",
        epochs=2,
        teacher_epochs=2,
        slates_per_user=4,
        max_train_users=20,
        max_val_users=12,
    )
    assert meta["zero_test_leakage"] is True
    assert set(meta["files_read"]).isdisjoint(FORBIDDEN_VERIFIER_FILES)
    assert "pcoc_calibration" in meta and meta["pcoc_calibration"]["fitted_samples"] > 0

    _loaded, loaded_meta = load_verifier(meta["checkpoint"], device=torch.device("cpu"))
    assert isinstance(loaded_meta["pcoc_calibrator"], GroupPCOCCalibrator)


def test_v11_pcoc_calibration_convergence_and_value_rank_fusion() -> None:
    """Grouped PCOC must pull Cold/Mid/Warm PCOC toward 1.0 and improve cross-group error; Value-Rank must damp outliers."""
    rng = np.random.default_rng(7)
    n_per_group = 40
    user_buckets = np.array([0] * n_per_group + [1] * n_per_group + [2] * n_per_group, dtype=np.int64)
    val_uids = np.arange(3 * n_per_group, dtype=np.int64)

    true_u = np.concatenate([
        rng.uniform(8.0, 14.0, n_per_group),
        rng.uniform(16.0, 24.0, n_per_group),
        rng.uniform(26.0, 36.0, n_per_group),
    ])
    true_h = np.concatenate([
        rng.uniform(0.02, 0.05, n_per_group),
        rng.uniform(0.03, 0.06, n_per_group),
        rng.uniform(0.01, 0.04, n_per_group),
    ])
    # Deliberate per-group calibration drift (under-predict cold, over-predict mid, under-predict warm)
    u_bias_mult = np.array([0.65] * n_per_group + [1.38] * n_per_group + [0.80] * n_per_group)
    h_bias_mult = np.array([1.50] * n_per_group + [0.68] * n_per_group + [1.35] * n_per_group)
    pred_u = true_u * u_bias_mult
    pred_h = np.clip(true_h * h_bias_mult, 0.0, 1.0)

    cal = GroupPCOCCalibrator(shrinkage=0.5, min_scale=0.5, max_scale=2.0)
    diag = cal.fit(val_uids, pred_u, pred_h, true_u, true_h, user_buckets)

    for grp in ("cold", "mid", "warm", "global"):
        assert abs(diag["post_pcoc_util"][grp] - 1.0) < abs(diag["pre_pcoc_util"][grp] - 1.0)
        assert abs(diag["post_pcoc_util"][grp] - 1.0) < 0.05
        assert abs(diag["post_pcoc_hate"][grp] - 1.0) < abs(diag["pre_pcoc_hate"][grp] - 1.0)
        assert abs(diag["post_pcoc_hate"][grp] - 1.0) < 0.05

    cal_u, cal_h = cal.calibrate(val_uids, pred_u, pred_h, user_buckets)
    assert float(np.mean((cal_u - true_u) ** 2)) < float(np.mean((pred_u - true_u) ** 2)) * 0.2
    assert float(np.mean((cal_h - true_h) ** 2)) < float(np.mean((pred_h - true_h) ** 2)) * 0.2

    # Roundtrip serialization
    cal_rt = GroupPCOCCalibrator.from_dict(cal.to_dict())
    cal_u_rt, cal_h_rt = cal_rt.calibrate(val_uids, pred_u, pred_h, user_buckets)
    assert np.allclose(cal_u, cal_u_rt, atol=1e-6)
    assert np.allclose(cal_h, cal_h_rt, atol=1e-6)

    # Value-Rank fusion: rank_weight=0 is exact identity; positive weight damps extreme spike while preserving order
    raw = np.array([10.0, 10.4, 10.8, 11.2, 25.0], dtype=np.float32)
    assert np.allclose(fuse_value_rank_scores(raw, rank_weight=0.0), raw, atol=1e-6)
    fused = fuse_value_rank_scores(raw, rank_weight=0.40, preserve_scale=True)
    assert list(np.argsort(fused)) == list(np.argsort(raw))
    assert float(fused[-1] - fused[-2]) < float(raw[-1] - raw[-2])


def test_v11_prefix_mmr_diversity_and_tail_quota_boosts_tail_cov() -> None:
    """Prefix-MMR + Tail Quota must reduce cluster redundancy and lift TailCov@10 >= 0.05 while keeping guardrails."""
    # 50 items: 0..19 head organic (all clustered in c0=10, c1=20), 20..39 tail organic (distinct c0/c1), 40..49 ads
    num_items = 50
    item_is_ad = np.zeros(num_items, dtype=np.int64)
    item_is_ad[40:] = 1
    tail_mask = np.zeros(num_items, dtype=np.bool_)
    tail_mask[20:40] = True

    trie = SemanticIDTrie()
    for i in range(20):
        trie.insert([ORG_TOKEN_ID, 10, 20, 40 + i], i)  # clustered head items sharing (c0=10, c1=20)
    for i in range(20, 40):
        trie.insert([ORG_TOKEN_ID, 11 + (i - 20) % 5, 21 + (i - 20) // 5, 60 + i], i)  # diverse tail items
    for i in range(40, 50):
        trie.insert([AD_TOKEN_ID, 18, 28, 90 + i], i)

    tail_trans = trie.get_tail_transition_mask(tail_mask, vocab_size=160, device=torch.device("cpu"))
    assert tail_trans.dtype == torch.bool and bool(tail_trans.any())
    assert compute_prefix_similarity(0, 1, trie.item_tokens) == pytest.approx(1.0)
    assert compute_prefix_similarity(0, 20, trie.item_tokens) == pytest.approx(0.0)

    # Greedy organic Prefix-MMR must satisfy min_tail_quota=2 and reduce redundancy
    org_pool = [(i, -0.1 * i) for i in range(8)] + [(20 + i, -2.0 - 0.1 * i) for i in range(6)]
    picked = select_organic_items_prefix_mmr(
        org_pool, n_org=8, mmr_lambda=0.6, tail_item_mask=tail_mask,
        tail_bonus=0.3, min_tail_quota=2, item_sid_tokens=trie.item_tokens,
    )
    picked_ids = [iid for iid, _ in picked]
    assert count_organic_tail_items(picked_ids, item_is_ad, tail_mask) >= 2
    assert compute_slate_prefix_redundancy(picked_ids, item_is_ad, trie.item_tokens) < compute_slate_prefix_redundancy(
        [i for i in range(8)], item_is_ad, trie.item_tokens
    )

    # Best-of-N reranking across 10 users: baseline picks clustered head slate (TailCov=0.0); Pack 1 lifts TailCov >= 0.05
    user_features = np.zeros((10, 2), dtype=np.float32)
    item_features = np.zeros((num_items, 4), dtype=np.float32)
    item_features[:20, 0] = 2.0  # head slightly higher utility
    item_features[20:40, 0] = 1.92  # tail slightly lower utility
    item_features[40:, 0] = 2.2
    item_features[:, 1] = 0.01  # safe hate
    item_features[25, 0] = 9.0
    item_features[25, 1] = 0.85  # toxic tail trap must still be blocked by hate guardrail!

    verifier = _ItemFeatureMockVerifier(user_dim=2, item_dim=4)
    cands_by_user: Dict[int, list[list[int]]] = {}
    for u in range(10):
        t1, t2 = 20 + (u % 5), 26 + (u % 10)  # never item 25 (toxic)
        head_slate = [0, 1, 2, 3, 40, 4, 5, 6, 41, 7]
        tail_div_slate = [0, 1, t1, t2, 40, 2, 3, 4, 41, 5]
        toxic_tail_slate = [25, 1, t1, t2, 40, 2, 3, 4, 41, 5]
        consec_ad_slate = [0, 1, t1, t2, 40, 41, 2, 3, 4, 5]
        cands_by_user[u] = [head_slate, toxic_tail_slate, consec_ad_slate, tail_div_slate]

    base_sel, _ = score_and_select_best_slate(
        verifier, cands_by_user, user_features, item_features, item_is_ad,
        device=torch.device("cpu"), lambda_tts=200.0, tau_hate=0.05,
    )
    mmr_sel, mmr_st = score_and_select_best_slate(
        verifier, cands_by_user, user_features, item_features, item_is_ad,
        device=torch.device("cpu"), lambda_tts=200.0, tau_hate=0.05,
        mmr_lambda=0.8, tail_item_mask=tail_mask, tail_bonus=1.5, min_tail_quota=2,
        item_sid_tokens=trie.item_tokens,
    )
    base_tail_uniq = {i for sl in base_sel.values() for i in sl if tail_mask[i]}
    mmr_tail_uniq = {i for sl in mmr_sel.values() for i in sl if tail_mask[i]}
    base_cov = len(base_tail_uniq) / float(tail_mask.sum())
    mmr_cov = len(mmr_tail_uniq) / float(tail_mask.sum())
    assert base_cov == 0.0
    assert mmr_cov >= 0.05 and mmr_cov > base_cov
    assert mmr_st["mean_tail_items_per_slate"] >= 2.0
    for sl in mmr_sel.values():
        assert is_slate_structurally_valid(sl, item_is_ad, top_k=10)
        assert not has_consecutive_ads(sl, item_is_ad)
        assert 25 not in sl


def test_v11_dynamic_n_early_stopping_reduces_avg_n_and_preserves_utility() -> None:
    """Dynamic-N must exit confident hate-safe users early (avg_N < max_N) while preserving utility & guardrails."""
    torch.manual_seed(42)
    num_items = 48
    item_is_ad = np.zeros(num_items, dtype=np.int64)
    item_is_ad[36:] = 1
    tail_mask = np.zeros(num_items, dtype=np.bool_)
    tail_mask[18:36] = True

    trie = SemanticIDTrie()
    # 4 tokens per item: [type, c0, c1, dedup]
    for i in range(36):
        trie.insert([ORG_TOKEN_ID, 4 + (i // 6), 10 + (i % 6), 20 + (i % 8)], i)
    for i in range(36, 48):
        trie.insert([AD_TOKEN_ID, 4 + ((i - 36) // 4), 10 + ((i - 36) % 4), 20 + ((i - 36) % 4)], i)

    vocab_size = 36
    model = GenRecDecoder(
        vocab_size=vocab_size, d_model=16, n_heads=2, n_layers=1, d_ff=32,
        max_seq_len=32, dropout=0.0, pad_token_id=PAD_TOKEN_ID, user_feat_dim=0,
    ).eval()

    rng = np.random.default_rng(42)
    user_features = rng.normal(0.0, 0.5, size=(12, 4)).astype(np.float32)
    item_features = np.zeros((num_items, 4), dtype=np.float32)
    item_features[:, 0] = np.linspace(1.0, 4.0, num_items, dtype=np.float32)
    item_features[:, 1] = 0.015  # well below tau_hate=0.05
    verifier = _ItemFeatureMockVerifier(user_dim=4, item_dim=4)
    contexts = {u: [BOS_TOKEN_ID, ORG_TOKEN_ID, 4, 10, 20] for u in range(12)}

    decoder = TTSBestOfNDecoder(
        model=model, trie=trie, verifier=verifier, user_features=user_features,
        item_features=item_features, item_is_ad=item_is_ad, tokens_per_item=4,
        top_k=10, beam_size=12, temperature=1.1, top_p=0.95, target_ad_slots=2,
        ad_slot_min=1, ad_slot_max=2, lambda_tts=50.0, tau_hate=0.05, tau_ratio=1.0,
        device=torch.device("cpu"), include_greedy_anchor=True,
        mmr_lambda=0.15, tail_item_mask=tail_mask, tail_bonus=0.4, min_tail_quota=1,
        value_rank_alpha=0.20, dynamic_n_stages=(4, 8, 16),
        early_stop_margin=0.05, early_stop_hate_ratio=0.98,
    )

    full_recs, full_st = decoder.decode_batch(contexts, num_candidates=16, prefill_batch_size=6, seed=42)
    dyn_recs, dyn_st = decoder.decode_dynamic_n(contexts, max_candidates=16, prefill_batch_size=6, seed=42)

    assert len(dyn_recs) == len(full_recs) == 12
    assert dyn_st["avg_n"] < 16.0
    assert dyn_st["early_stop_rate"] > 0.0
    assert dyn_st["compute_savings_pct"] > 0.0
    assert sum(dyn_st["stage_exit_counts"].values()) == 12
    # Evaluate true item_feat[0] slate utility directly: dynamic-N must not collapse utility
    full_u = float(np.mean([item_features[sl, 0].sum() for sl in full_recs.values()]))
    dyn_u = float(np.mean([item_features[sl, 0].sum() for sl in dyn_recs.values()]))
    assert dyn_u >= full_u - 2.0
    for sl in dyn_recs.values():
        assert is_slate_structurally_valid(sl, item_is_ad, top_k=10)
        assert not has_consecutive_ads(sl, item_is_ad)

    # Overload latency budget fallback must terminate gracefully at stage 1
    ov_recs, ov_st = decoder.decode_dynamic_n(
        contexts, max_candidates=16, latency_budget_ms_per_user=0.0, prefill_batch_size=6, seed=42
    )
    assert len(ov_recs) == 12 and ov_st["avg_n"] == pytest.approx(4.0)


def test_v11_industrial_fast_win_smoke_cli_end_to_end(tmp_path: Path) -> None:
    """End-to-end CLI smoke test for --smoke --industrial-fast-win verifying JSON/MD report & metrics."""
    out_prefix = tmp_path / "v11_pack1_smoke"
    cmd = [
        sys.executable,
        "scripts/run_tts_scaling.py",
        "--smoke",
        "--industrial-fast-win",
        "--n-list", "1,4,8,16",
        "--dynamic-stages", "4,8,16",
        "--verifier-epochs", "4",
        "--output", str(out_prefix),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert "[v11_pack1_fast_win]" in res.stdout

    json_path = out_prefix.with_suffix(".json")
    md_path = out_prefix.with_suffix(".md")
    assert json_path.exists() and md_path.exists()

    report = json.loads(json_path.read_text(encoding="utf-8"))
    assert report["verifier"]["zero_test_leakage"] is True
    fw = report["industrial_fast_win"]
    assert len(fw["arms"]) == 4

    by_arm = {a["arm"]: a for a in fw["arms"]}
    full_arm = by_arm["baseline_full_n16"]
    dyn_arm = by_arm["pack1_dynamic_n16"]
    assert dyn_arm["avg_n"] < 16.0
    assert dyn_arm["compute_savings_pct"] > 0.0
    assert dyn_arm["tail_cov_at_10"] >= 0.05
    assert "latency_savings_pct_vs_full_n" in dyn_arm
    assert full_arm["guardrails"]["all_passed"] is True
    assert dyn_arm["guardrails"]["all_passed"] is True
    assert "v1.1 Pack 1" in md_path.read_text(encoding="utf-8")
