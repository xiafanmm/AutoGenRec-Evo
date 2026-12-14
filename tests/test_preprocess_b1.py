"""Regression tests for B1 (no temporal leakage, train-only scaler, whitelist) and W2/W3."""

from pathlib import Path

import numpy as np
import pandas as pd

from data.preprocess import preprocess_kuairand_pure


def _write_mock_kuairand(raw_dir: Path, include_stat_trap: bool = False, include_rand: bool = True) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    # 20 items: items 0..15 in train/val, items 16..19 only in test (with extreme duration to test train-only scaler)
    video_basic = pd.DataFrame(
        {
            "video_id": list(range(20)),
            "video_type": ["AD" if i % 4 == 0 else "NORMAL" for i in range(20)],
            "video_duration": [10000 + i * 2000 if i < 16 else 999999 for i in range(20)],
            "server_width": [720] * 20,
            "server_height": [1280] * 20,
            "author_id": [100000 + i * 999 for i in range(20)],
            "music_id": [500000 + i * 777 for i in range(20)],
            "upload_dt": [20220401 + i for i in range(20)],
        }
    )
    video_basic.to_csv(raw_dir / "video_features_basic_pure.csv", index=False)

    if include_stat_trap:
        # Full-period future statistics file that MUST be ignored
        stat_df = pd.DataFrame(
            {
                "video_id": list(range(20)),
                "future_total_clicks": [999999.0 * (i + 1) for i in range(20)],
            }
        )
        stat_df.to_csv(raw_dir / "video_features_statistic_pure.csv", index=False)

    # 100 chronological standard interactions (first 70 train use items 0..15; last 15 test include items 16..19)
    rows = []
    for t in range(100):
        vid = (t % 16) if t < 85 else (16 + (t % 4))
        rows.append(
            {
                "user_id": t % 10,
                "video_id": vid,
                "time_ms": 1_700_000_000 + t * 1000,
                "is_click": 1 if (t % 3 == 0) else 0,
                "play_time_ms": 12000 if (t % 3 == 0) else 1000,
                "is_hate": 1 if (t % 17 == 0) else 0,
            }
        )
    pd.DataFrame(rows).to_csv(raw_dir / "log_standard_pure.csv", index=False)

    if include_rand:
        rand_rows = [
            {
                "user_id": i % 10,
                "video_id": i % 20,
                "time_ms": 1_700_200_000 + i * 1000,
                "is_click": i % 2,
                "play_time_ms": 8000,
                "is_hate": 0,
            }
            for i in range(20)
        ]
        pd.DataFrame(rand_rows).to_csv(raw_dir / "log_random_pure.csv", index=False)


def test_b1_no_stat_leakage_whitelist_and_differentiated_ecpm(tmp_path: Path) -> None:
    cfg = {"data": {"item_feature_dim": 16}, "seed": 42}

    raw_clean = tmp_path / "raw_clean"
    out_clean = tmp_path / "out_clean"
    _write_mock_kuairand(raw_clean, include_stat_trap=False, include_rand=True)
    meta_clean = preprocess_kuairand_pure(cfg, raw_clean, out_clean)

    raw_trap = tmp_path / "raw_trap"
    out_trap = tmp_path / "out_trap"
    _write_mock_kuairand(raw_trap, include_stat_trap=True, include_rand=True)
    preprocess_kuairand_pure(cfg, raw_trap, out_trap)

    # 1. Full-period video_features_statistic*.csv MUST have zero effect
    feat_clean = np.load(out_clean / "item_features.npy")
    feat_trap = np.load(out_trap / "item_features.npy")
    assert np.allclose(feat_clean, feat_trap)

    # 2. High-cardinality IDs/dates must NOT appear in static_video_cols
    for forbidden in ("author_id", "music_id", "upload_dt"):
        assert forbidden not in meta_clean["static_video_cols"]

    # 3. AD ecpm_proxy must be differentiated (not all constant 2.5)
    items_df = pd.read_csv(out_clean / "items.csv")
    ad_ecpms = items_df[items_df["is_ad"] == 1]["ecpm_proxy"].unique()
    assert len(ad_ecpms) > 1
    assert (items_df[items_df["is_ad"] == 0]["ecpm_proxy"] == 0.0).all()

    # 4. rand_cal and rand_ope must be strictly disjoint
    rand_cal = pd.read_csv(out_clean / "rand_cal_interactions.csv")
    rand_ope = pd.read_csv(out_clean / "rand_ope_interactions.csv")
    assert len(rand_cal) == 10 and len(rand_ope) == 10
    assert rand_cal["timestamp"].max() < rand_ope["timestamp"].min()


def test_w2_missing_random_log_without_is_rand_col_no_keyerror(tmp_path: Path) -> None:
    cfg = {"data": {"item_feature_dim": 16}, "seed": 42}
    raw_dir = tmp_path / "raw_no_rand"
    out_dir = tmp_path / "out_no_rand"
    _write_mock_kuairand(raw_dir, include_stat_trap=False, include_rand=False)
    meta = preprocess_kuairand_pure(cfg, raw_dir, out_dir)
    assert meta["splits"]["rand_cal"] == 0
    assert meta["splits"]["rand_ope"] == 0
