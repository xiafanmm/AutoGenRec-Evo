"""Unit & integration tests for AutoGenRec-Evo v2.2 Taobao-MM Large-Vocab Semantic-ID Scaling."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data.taobao_mm_loader import (
    COL_HIST_ITEMS,
    COL_ITEM_ID,
    COL_LABEL,
    COL_USER_ID,
    SLICE_LONG_TAIL,
    SLICE_WARM,
    SLICE_ZERO_SHOT_COLD,
    build_taobao_mm_dataset_from_tables,
    dequantize_and_l2_normalize_int8,
    filter_scl_embedding_batches,
    generate_synthetic_taobao_mm_smoke,
    parse_click_labels,
)
from scripts.run_v22_taobao_mm_scaling import (
    compute_embedding_compression_stats,
    main as run_v22_main,
    train_taobao_mm_sinkhorn_rqvae,
)


def test_taobao_mm_schema_label_and_int8_streaming_filter() -> None:
    """Verify exact HF Taobao-MM label_0 parsing, int8 dequant+L2 norm, and streaming batch filter."""
    labels = parse_click_labels([[1, 0], [0, 1], [1, 0], [0, 1]])
    assert labels.tolist() == [0.0, 1.0, 0.0, 1.0]
    assert parse_click_labels([0, 1, 0]).tolist() == [0.0, 1.0, 0.0]

    # Int8 dequantize + L2 normalize (including zero row safety)
    raw = np.zeros((3, 128), dtype=np.int8)
    raw[0, 0] = 127
    raw[1, :] = 64
    normed = dequantize_and_l2_normalize_int8(raw)
    assert normed.dtype == np.float32
    assert np.isclose(np.linalg.norm(normed[0]), 1.0, atol=1e-5)
    assert np.isclose(np.linalg.norm(normed[1]), 1.0, atol=1e-5)
    assert np.allclose(normed[2], 0.0)

    # Streaming batch filter keeps only requested item IDs and stops early
    b1_ids = [10, 20, 30]
    b1_vecs = [np.full(128, 10, dtype=np.int8), np.full(128, 20, dtype=np.int8), np.full(128, 30, dtype=np.int8)]
    b2_ids = [40, 50]
    b2_vecs = [np.full(128, 40, dtype=np.int8), np.full(128, 50, dtype=np.int8)]
    out = filter_scl_embedding_batches([(b1_ids, b1_vecs), (b2_ids, b2_vecs)], target_raw_item_ids={20, 40}, emb_dim=128)
    assert set(out.keys()) == {20, 40}
    assert np.isclose(np.linalg.norm(out[20]), 1.0, atol=1e-5)
    assert np.isclose(np.linalg.norm(out[40]), 1.0, atol=1e-5)


def test_taobao_mm_counterfactual_zero_test_leakage() -> None:
    """Mutating test labels & adding cold test items must cause exact diff == 0.0 on train & RQ-VAE."""
    rng = np.random.default_rng(7)
    raw_items = list(range(100, 130))
    scl_map = {
        rid: dequantize_and_l2_normalize_int8(rng.integers(-120, 121, size=128, dtype=np.int8))
        for rid in raw_items
    }
    train_df = pd.DataFrame({
        COL_USER_ID: [1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
        COL_ITEM_ID: [100, 100, 100, 101, 101, 101, 102, 102, 103, 104],
        COL_LABEL: [[0, 1], [1, 0], [0, 1], [1, 0], [0, 1], [1, 0], [0, 1], [1, 0], [0, 1], [1, 0]],
        COL_HIST_ITEMS: [[100, 101]] * 10,
    })
    test_df_a = pd.DataFrame({
        COL_USER_ID: [1, 2, 3, 4],
        COL_ITEM_ID: [100, 102, 103, 120],
        COL_LABEL: [[1, 0], [0, 1], [1, 0], [0, 1]],
        COL_HIST_ITEMS: [[100, 101]] * 4,
    })
    # Counterfactual test: flip all labels & add totally different cold items
    test_df_b = pd.DataFrame({
        COL_USER_ID: [1, 2, 3, 4, 5, 6],
        COL_ITEM_ID: [100, 102, 103, 125, 126, 127],
        COL_LABEL: [[0, 1], [1, 0], [0, 1], [1, 0], [0, 1], [1, 0]],
        COL_HIST_ITEMS: [[100, 101]] * 6,
    })

    ds_a = build_taobao_mm_dataset_from_tables(train_df, test_df_a, scl_map, max_items=50, max_hist_len=8)
    ds_b = build_taobao_mm_dataset_from_tables(train_df, test_df_b, scl_map, max_items=50, max_hist_len=8)

    assert np.array_equal(ds_a.train_user_ids, ds_b.train_user_ids)
    assert np.array_equal(ds_a.train_item_ids, ds_b.train_item_ids)
    assert np.array_equal(ds_a.train_hist_items, ds_b.train_hist_items)
    assert float(np.max(np.abs(ds_a.train_labels - ds_b.train_labels))) == 0.0
    n_tr_vocab = ds_a.metadata["num_train_vocab_items"]
    assert np.array_equal(ds_a.train_item_counts[: n_tr_vocab + 1], ds_b.train_item_counts[: n_tr_vocab + 1])
    assert float(np.max(np.abs(ds_a.item_embeddings[: n_tr_vocab + 1] - ds_b.item_embeddings[: n_tr_vocab + 1]))) == 0.0

    # RQ-VAE codes on all train-vocab items must have exact diff == 0.0 under counterfactual test mutation
    codes_a, _ = train_taobao_mm_sinkhorn_rqvae(
        ds_a.item_embeddings, ds_a.item_has_scl, ds_a.train_item_counts,
        device=torch.device("cpu"), num_layers=4, codebook_size=4, epochs=2, batch_size=4, seed=42,
    )
    codes_b, _ = train_taobao_mm_sinkhorn_rqvae(
        ds_b.item_embeddings, ds_b.item_has_scl, ds_b.train_item_counts,
        device=torch.device("cpu"), num_layers=4, codebook_size=4, epochs=2, batch_size=4, seed=42,
    )
    assert float(np.max(np.abs(codes_a[: n_tr_vocab + 1] - codes_b[: n_tr_vocab + 1]))) == 0.0


def test_taobao_mm_warm_longtail_cold_slice_isolation() -> None:
    """Verify Warm (>2), Long-Tail (1..2), and Zero-Shot Cold (0) test slices are exact & disjoint."""
    ds = generate_synthetic_taobao_mm_smoke(num_items=400, num_users=80, num_train=1200, num_test=600, seed=11)
    tr_counts = ds.train_item_counts[ds.test_item_ids]

    warm_m = ds.test_slices == SLICE_WARM
    tail_m = ds.test_slices == SLICE_LONG_TAIL
    cold_m = ds.test_slices == SLICE_ZERO_SHOT_COLD

    assert int(warm_m.sum()) > 0
    assert int(tail_m.sum()) > 0
    assert int(cold_m.sum()) > 0
    # Mutually exclusive and exhaustive
    assert int((warm_m.astype(int) + tail_m.astype(int) + cold_m.astype(int) == 1).all()) == 1
    assert bool(np.all(tr_counts[warm_m] > 2))
    assert bool(np.all((tr_counts[tail_m] >= 1) & (tr_counts[tail_m] <= 2)))
    assert bool(np.all(tr_counts[cold_m] == 0))
    # Cold test item IDs must NEVER appear in train_item_ids
    cold_ids = set(ds.test_item_ids[cold_m].tolist())
    train_ids = set(ds.train_item_ids.tolist())
    assert len(cold_ids & train_ids) == 0


def test_embedding_vram_compression_ratio_200k() -> None:
    """Verify 200k-item Random-ID vs 4x256 and 4x512 Semantic-ID VRAM compression math."""
    c256 = compute_embedding_compression_stats(num_items=200000, d_model=64, num_layers=4, codebook_size=256)
    assert c256["random_id_embedding_params"] == 200001 * 64
    assert c256["sid_codebook_embedding_params"] == 4 * 256 * 64
    assert abs(c256["embedding_param_compression_ratio"] - (200001 / 1024)) < 0.05
    assert c256["embedding_param_compression_ratio"] > 195.0
    assert c256["embedding_total_vram_compression_ratio"] > 25.0

    c512 = compute_embedding_compression_stats(num_items=200000, d_model=64, num_layers=4, codebook_size=512)
    assert c512["sid_codebook_embedding_params"] == 4 * 512 * 64
    assert c512["embedding_param_compression_ratio"] > 97.0


def test_v22_taobao_mm_smoke_three_arms_e2e(tmp_path: Path) -> None:
    """Run full 3-arm --smoke benchmark and verify JSON/MD artifacts, collision gate, and cold gain."""
    summary = run_v22_main([
        "--smoke",
        "--max-items", "600",
        "--codebook-size", "32",
        "--rqvae-epochs", "25",
        "--rqvae-batch-size", "64",
        "--fail-on-collision-gate",
        "--epochs", "4",
        "--batch-size", "256",
        "--n-bootstrap", "20",
        "--device", "cpu",
        "--seed", "42",
        "--output-dir", str(tmp_path),
    ])
    json_path = tmp_path / "v22_taobao_mm_summary.json"
    md_path = tmp_path / "v22_taobao_mm_report.md"
    assert json_path.exists() and md_path.exists()

    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["rqvae_stats"]["collision_gate_passed"] is True
    assert loaded["rqvae_stats"]["raw_collision_rate"] < 0.05
    assert loaded["embedding_compression"]["embedding_param_compression_ratio"] > 4.0

    for arm in ("random_id_baseline", "multimodal_dense_baseline", "semantic_4l_sinkhorn_sid"):
        assert arm in loaded["arms"]
        for sl in ("all_test", "warm", "long_tail", "zero_shot_cold"):
            m = loaded["arms"][arm]["slices"][sl]["metrics"]
            ci = loaded["arms"][arm]["slices"][sl]["ci_95"]
            for key in ("auc", "logloss", "gauc", "recall@10", "ndcg@10"):
                assert key in m and key in ci
                assert ci[key][0] <= ci[key][1]

    # On zero-shot cold items, Semantic-ID must clearly outperform Random-ID baseline
    sid_cold_auc = loaded["arms"]["semantic_4l_sinkhorn_sid"]["slices"]["zero_shot_cold"]["metrics"]["auc"]
    rid_cold_auc = loaded["arms"]["random_id_baseline"]["slices"]["zero_shot_cold"]["metrics"]["auc"]
    assert sid_cold_auc > rid_cold_auc + 0.05
    assert summary["sid_vs_random_id_delta"]["zero_shot_cold"]["delta_auc"] > 0.05


def test_b1_streaming_hist_truncation_and_post_vocab_scl_filter(monkeypatch, tmp_path: Path) -> None:
    """B1: Parquet reader must truncate 1000-len histories in-batch & filter SCL only after <=max_items."""
    import sys
    import types
    import data.taobao_mm_loader as loader_mod

    class _FakeCol:
        def __init__(self, data):
            self._data = data
        def to_pylist(self):
            return list(self._data)
        def to_numpy(self, zero_copy_only: bool = False):
            return np.asarray(self._data, dtype=np.int64)

    class _FakeSchema:
        def __init__(self, names):
            self.names = list(names)
        def get_field_index(self, name):
            return self.names.index(name)

    class _FakeBatch:
        def __init__(self, cols):
            self._cols = cols
            self.schema = _FakeSchema(list(cols.keys()))
            self.num_rows = len(next(iter(cols.values())))
        def column(self, idx):
            return _FakeCol(self._cols[self.schema.names[idx]])
        def slice(self, offset, length):
            return _FakeBatch({k: v[offset : offset + length] for k, v in self._cols.items()})

    long_hist = list(range(1, 1001))
    cols_tr = {
        COL_USER_ID: list(range(200)),
        COL_ITEM_ID: list(range(1000, 1200)),
        COL_LABEL: [[0, 1] if i % 2 == 0 else [1, 0] for i in range(200)],
        COL_HIST_ITEMS: [long_hist for _ in range(200)],
    }
    cols_te = {
        COL_USER_ID: list(range(100)),
        COL_ITEM_ID: list(range(1150, 1250)),
        COL_LABEL: [[0, 1] if i % 2 == 0 else [1, 0] for i in range(100)],
        COL_HIST_ITEMS: [long_hist for _ in range(100)],
    }

    class _FakePF:
        def __init__(self, path: str):
            self._cols = cols_tr if "train" in path else cols_te
            self.schema_arrow = _FakeSchema(list(self._cols.keys()))
        def iter_batches(self, batch_size=65536, columns=None):
            yield _FakeBatch({c: self._cols[c] for c in columns})

    fake_pa = types.ModuleType("pyarrow")
    fake_pq = types.ModuleType("pyarrow.parquet")
    fake_pq.ParquetFile = _FakePF
    monkeypatch.setitem(sys.modules, "pyarrow", fake_pa)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", fake_pq)

    seen_scl_targets: list[int] = []
    def _fake_stream_scl(path, target_raw_item_ids, batch_size=65536, emb_dim=128):
        seen_scl_targets.append(len(target_raw_item_ids))
        return {int(rid): np.ones(emb_dim, dtype=np.float32) / np.sqrt(emb_dim) for rid in target_raw_item_ids}

    monkeypatch.setattr(loader_mod, "stream_filter_scl_embeddings", _fake_stream_scl)

    # Create dummy sentinel files so existence check passes
    (tmp_path / "train").mkdir(); (tmp_path / "test").mkdir(); (tmp_path / "raw").mkdir()
    (tmp_path / "train/train-shard-000000.parquet").touch()
    (tmp_path / "test/test-shard-000000.parquet").touch()
    (tmp_path / "raw/scl_embedding_int8_p90.parquet").touch()

    df_read = loader_mod._read_parquet_shards(
        [tmp_path / "train/train-shard-000000.parquet"],
        [COL_USER_ID, COL_ITEM_ID, COL_LABEL, COL_HIST_ITEMS],
        max_hist_len=16,
    )
    assert all(len(s) == 16 and s == list(range(985, 1001)) for s in df_read[COL_HIST_ITEMS].tolist())

    ds = loader_mod.load_taobao_mm_dataset(
        tmp_path, num_train_shards=1, num_test_shards=1, max_items=50, max_hist_len=16
    )
    assert ds.num_items <= 50
    assert seen_scl_targets and seen_scl_targets[0] <= 50


def test_b2_ranking_metrics_tie_breaking_and_strict_gauc() -> None:
    """B2: Constant 0.5 & reversed predictors must fail Recall@10/NDCG@10; 1-imp/user GAUC must be None."""
    from scripts.run_v22_taobao_mm_scaling import evaluate_slice_with_bootstrap_ci

    ds = generate_synthetic_taobao_mm_smoke(num_items=300, num_users=80, num_train=1000, num_test=600, seed=19)
    y = ds.test_labels
    u = ds.test_user_ids

    # Without same_user_cand_scores, Recall@10/NDCG@10 return None (never cross-user fallback)
    no_cand = evaluate_slice_with_bootstrap_ci(y, np.full_like(y, 0.5), u, k=10, n_bootstrap=10, seed=42)
    assert no_cand["metrics"]["recall@10"] is None and no_cand["metrics"]["ndcg@10"] is None

    # Constant 0.5 same-user candidate predictor: Recall@10 ~0.10, NDCG@10 ~0.045 (never inflated by row order!)
    const_cands = np.full((len(y), 100), 0.5, dtype=np.float32)
    const_res = evaluate_slice_with_bootstrap_ci(
        y, np.full_like(y, 0.5), u, k=10, n_bootstrap=20, seed=42, same_user_cand_scores=const_cands
    )
    assert const_res["metrics"]["auc"] == 0.5
    assert const_res["metrics"]["recall@10"] < 0.25
    assert const_res["metrics"]["ndcg@10"] < 0.15

    # Reversed predictor (pos=0.0 < all 99 same-user negs=1.0): AUC=0.0, Recall@10=0.0, NDCG@10=0.0
    rev_cands = np.ones((len(y), 100), dtype=np.float32)
    rev_cands[:, 0] = 0.0
    rev_res = evaluate_slice_with_bootstrap_ci(
        y, 1.0 - y, u, k=10, n_bootstrap=20, seed=42, same_user_cand_scores=rev_cands
    )
    assert rev_res["metrics"]["auc"] == 0.0
    assert rev_res["metrics"]["recall@10"] == 0.0
    assert rev_res["metrics"]["ndcg@10"] == 0.0

    # 1 impression per user: GAUC must be None (never silently fallback to AUC), reversed Recall@10=0.0
    u_single = np.arange(200, dtype=np.int64)
    y_single = np.array([1.0 if i % 2 == 0 else 0.0 for i in range(200)], dtype=np.float32)
    single_cands = np.ones((200, 100), dtype=np.float32)
    single_cands[:, 0] = 0.0
    single_rev = evaluate_slice_with_bootstrap_ci(
        y_single, 1.0 - y_single, u_single, k=10, n_bootstrap=10, seed=42, same_user_cand_scores=single_cands
    )
    assert single_rev["gauc_valid_users"] == 0
    assert single_rev["metrics"]["gauc"] is None
    assert single_rev["ci_95"]["gauc"] is None
    assert single_rev["metrics"]["recall@10"] == 0.0
    assert single_rev["metrics"]["ndcg@10"] == 0.0


def test_same_user_candidate_ranking_fixes_cross_user_calibration_bug() -> None:
    """Verify same-user 1+99 ranking is invariant to per-user score offsets & excludes user-interacted items."""
    from scripts.run_v22_taobao_mm_scaling import (
        TaobaoMMCTRModel,
        evaluate_slice_with_bootstrap_ci,
        predict_same_user_candidate_scores,
        sample_same_user_negatives,
    )

    ds = generate_synthetic_taobao_mm_smoke(num_items=300, num_users=40, num_train=600, num_test=240, seed=23)
    pos_idx, neg_mat = sample_same_user_negatives(ds, num_neg_sample=99, seed=23)
    assert neg_mat.shape == (len(pos_idx), 99)
    for p_i, r_idx in enumerate(pos_idx.tolist()):
        u = int(ds.test_user_ids[r_idx])
        negs = set(neg_mat[p_i].tolist())
        assert len(negs) == 99 and min(negs) >= 1 and max(negs) <= ds.num_items
        assert int(ds.test_item_ids[r_idx]) not in negs
        assert len(negs & set(ds.test_hist_items[r_idx][ds.test_hist_items[r_idx] > 0].tolist())) == 0
        u_tr_pos = set(ds.train_item_ids[(ds.train_user_ids == u) & (ds.train_labels > 0.5)].tolist())
        u_te_pos = set(ds.test_item_ids[(ds.test_user_ids == u) & (ds.test_labels > 0.5)].tolist())
        assert len(negs & (u_tr_pos | u_te_pos)) == 0

    model = TaobaoMMCTRModel(
        "multimodal_dense_baseline", num_items=ds.num_items, d_model=16, item_embeddings=ds.item_embeddings
    ).eval()
    cands_full = predict_same_user_candidate_scores(model, ds, pos_idx, neg_mat, torch.device("cpu"), batch_size=64)
    # Exact equivalence between score_candidates batching and per-candidate forward()
    r0 = int(pos_idx[0])
    h0 = torch.from_numpy(ds.test_hist_items[r0 : r0 + 1])
    with torch.no_grad():
        assert np.isclose(cands_full[r0, 0], float(model(h0, torch.tensor([ds.test_item_ids[r0]])).item()), atol=1e-5)
        assert np.isclose(cands_full[r0, 7], float(model(h0, torch.tensor([neg_mat[0, 6]])).item()), atol=1e-5)

    # Per-user large calibration shift (+50 * user_id in float64) keeps same-user Recall@10/NDCG@10 exact
    y_prob = 1.0 / (1.0 + np.exp(-np.clip(cands_full[:, 0], -20, 20)))
    cands_f64 = cands_full.astype(np.float64)
    base_res = evaluate_slice_with_bootstrap_ci(
        ds.test_labels, y_prob, ds.test_user_ids, k=10, n_bootstrap=10, seed=7, same_user_cand_scores=cands_f64
    )
    shifted_cands = cands_f64 + (ds.test_user_ids[:, None].astype(np.float64) * 50.0)
    shift_res = evaluate_slice_with_bootstrap_ci(
        ds.test_labels, y_prob, ds.test_user_ids, k=10, n_bootstrap=10, seed=7, same_user_cand_scores=shifted_cands
    )
    assert base_res["metrics"]["recall@10"] == shift_res["metrics"]["recall@10"]
    assert base_res["metrics"]["ndcg@10"] == shift_res["metrics"]["ndcg@10"]

    # Explicit cross-user calibration trap: User A ranks pos LAST (0.88 < 0.95), User B ranks pos FIRST (0.15 > 0.05)
    cands_ab = np.vstack([np.r_[0.88, np.full(99, 0.95)], np.r_[0.15, np.full(99, 0.05)]])
    res_a = evaluate_slice_with_bootstrap_ci(
        np.array([1.0]), np.array([0.88]), np.array([10]), k=10, n_bootstrap=1, seed=1, same_user_cand_scores=cands_ab[:1]
    )
    res_b = evaluate_slice_with_bootstrap_ci(
        np.array([1.0]), np.array([0.15]), np.array([20]), k=10, n_bootstrap=1, seed=1, same_user_cand_scores=cands_ab[1:]
    )
    assert res_a["metrics"]["recall@10"] == 0.0 and res_b["metrics"]["recall@10"] == 1.0
    assert res_a["metrics"]["ndcg@10"] == 0.0 and res_b["metrics"]["ndcg@10"] == 1.0


def test_b3_zero_shot_cold_excludes_train_history_items() -> None:
    """B3: Items seen in train histories (150_2_180) must NOT be classified as zero_shot_cold."""
    rng = np.random.default_rng(13)
    scl_map = {
        rid: dequantize_and_l2_normalize_int8(rng.integers(-100, 101, size=128, dtype=np.int8))
        for rid in (100, 101, 888, 999)
    }
    train_df = pd.DataFrame({
        COL_USER_ID: [1, 2, 3, 4, 5],
        COL_ITEM_ID: [100, 100, 100, 101, 101],
        COL_LABEL: [[0, 1], [1, 0], [0, 1], [1, 0], [0, 1]],
        # Item 999 appears 5 times in train histories (0 times in train targets); item 888 never appears
        COL_HIST_ITEMS: [[999, 100]] * 5,
    })
    test_df = pd.DataFrame({
        COL_USER_ID: [1, 2, 3],
        COL_ITEM_ID: [100, 999, 888],
        COL_LABEL: [[0, 1], [1, 0], [0, 1]],
        COL_HIST_ITEMS: [[100], [100], [100]],
    })
    ds = build_taobao_mm_dataset_from_tables(train_df, test_df, scl_map, max_items=50, max_hist_len=8)
    cid_999 = ds.raw_to_compact[999]
    cid_888 = ds.raw_to_compact[888]
    assert ds.train_item_counts[cid_999] == 0
    assert ds.train_seen_counts[cid_999] == 5
    assert ds.train_seen_counts[cid_888] == 0

    idx_999 = int(np.where(ds.test_item_ids == cid_999)[0][0])
    idx_888 = int(np.where(ds.test_item_ids == cid_888)[0][0])
    assert int(ds.test_slices[idx_999]) == SLICE_WARM
    assert int(ds.test_slices[idx_888]) == SLICE_ZERO_SHOT_COLD
    assert ds.metadata["num_test_only_cold_items"] == 1


def test_b4_random_id_weight_invariance_and_w2_sid_int16() -> None:
    """B4+W2: Adding/removing cold test items yields exact 0.0 weight diff on random_id_baseline; sid_table is int16."""
    from scripts.run_v22_taobao_mm_scaling import TaobaoMMCTRModel, train_and_predict_ctr_arm

    rng = np.random.default_rng(29)
    scl_map = {
        rid: dequantize_and_l2_normalize_int8(rng.integers(-100, 101, size=128, dtype=np.int8))
        for rid in range(100, 140)
    }
    train_df = pd.DataFrame({
        COL_USER_ID: [1, 1, 2, 2, 3, 3, 4, 4],
        COL_ITEM_ID: [100, 100, 101, 101, 102, 102, 103, 103],
        COL_LABEL: [[0, 1], [1, 0], [0, 1], [1, 0], [0, 1], [1, 0], [0, 1], [1, 0]],
        COL_HIST_ITEMS: [[100, 101]] * 8,
    })
    test_a = pd.DataFrame({
        COL_USER_ID: [1, 2],
        COL_ITEM_ID: [100, 120],
        COL_LABEL: [[0, 1], [1, 0]],
        COL_HIST_ITEMS: [[100, 101]] * 2,
    })
    # Add 10 extra unseen cold items in test_b
    test_b = pd.DataFrame({
        COL_USER_ID: list(range(1, 13)),
        COL_ITEM_ID: [100, 120] + list(range(121, 131)),
        COL_LABEL: [[0, 1], [1, 0]] * 6,
        COL_HIST_ITEMS: [[100, 101]] * 12,
    })
    ds_a = build_taobao_mm_dataset_from_tables(train_df, test_a, scl_map, max_items=50, max_hist_len=8)
    ds_b = build_taobao_mm_dataset_from_tables(train_df, test_b, scl_map, max_items=50, max_hist_len=8)
    assert ds_a.num_items != ds_b.num_items

    sd_a: dict[str, np.ndarray] = {}
    sd_b: dict[str, np.ndarray] = {}
    train_and_predict_ctr_arm("random_id_baseline", ds_a, torch.device("cpu"), d_model=16, epochs=2, batch_size=4, seed=42, state_dict_out=sd_a)
    train_and_predict_ctr_arm("random_id_baseline", ds_b, torch.device("cpu"), d_model=16, epochs=2, batch_size=4, seed=42, state_dict_out=sd_b)
    assert set(sd_a.keys()) == set(sd_b.keys())
    for k_name in sd_a:
        assert sd_a[k_name].shape == sd_b[k_name].shape
        assert float(np.max(np.abs(sd_a[k_name] - sd_b[k_name]))) == 0.0

    # W2 checks: int16 sid_table and symmetric LayerNorm on random_id_baseline
    m_rid = TaobaoMMCTRModel("random_id_baseline", num_items=10, d_model=16, num_train_vocab_items=4)
    assert hasattr(m_rid, "id_norm")
    m_sid = TaobaoMMCTRModel("semantic_4l_sinkhorn_sid", num_items=10, d_model=16, sid_codes=np.zeros((11, 4), dtype=np.int64), codebook_size=16)
    assert m_sid.sid_table.dtype == torch.int16


def test_w1_fast_vectorized_bootstrap_and_w3_edge_cases() -> None:
    """W1: 200 resamples on 20k rows <5s. W3: float one-hot, NaN guards, missing-SCL collision exclusion."""
    import time
    import pytest
    from scripts.run_v22_taobao_mm_scaling import evaluate_slice_with_bootstrap_ci

    # W1 speed test
    rng = np.random.default_rng(77)
    n_rows = 20000
    u_ids = rng.integers(0, 2000, size=n_rows, dtype=np.int64)
    y_true = rng.integers(0, 2, size=n_rows).astype(np.float32)
    y_prob = np.clip(0.3 + 0.4 * y_true + 0.15 * rng.normal(size=n_rows), 0.01, 0.99)
    t0 = time.perf_counter()
    res = evaluate_slice_with_bootstrap_ci(y_true, y_prob, u_ids, k=10, n_bootstrap=200, seed=42)
    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0
    assert res["metrics"]["auc"] > 0.85
    assert res["ci_95"]["auc"][0] <= res["metrics"]["auc"] <= res["ci_95"]["auc"][1]

    # W3: float one-hot & invalid labels
    assert parse_click_labels([[0.2, 0.8], [0.9, 0.1]]).tolist() == [1.0, 0.0]
    for bad in ([None], [float("nan")], [[]], [[0, 0]]):
        with pytest.raises(ValueError):
            parse_click_labels(bad)

    # W3: missing-SCL zero-vector items excluded from raw_collision_rate
    emb = np.zeros((101, 128), dtype=np.float32)
    has_scl = np.zeros(101, dtype=np.bool_)
    tr_cnt = np.ones(101, dtype=np.int64); tr_cnt[0] = 0
    valid_vecs = dequantize_and_l2_normalize_int8(rng.integers(-120, 121, size=(60, 128), dtype=np.int8))
    emb[1:61] = valid_vecs
    has_scl[1:61] = True  # items 61..100 missing SCL (40 zero vectors)
    _, st = train_taobao_mm_sinkhorn_rqvae(
        emb, has_scl, tr_cnt, device=torch.device("cpu"), num_layers=4, codebook_size=16, epochs=25, batch_size=32, seed=42
    )
    assert st["num_scl_valid_items"] == 60
    assert st["num_missing_scl_items"] == 40
    assert abs(st["scl_item_coverage"] - 0.6) < 1e-5
    assert st["raw_collision_rate"] < 0.05
