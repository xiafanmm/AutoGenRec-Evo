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
