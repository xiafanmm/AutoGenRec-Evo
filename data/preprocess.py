"""KuaiRand-Pure preprocessing pipeline with strict temporal split, train-only stats, and synthetic smoke mode."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from models.utils import load_config, save_json, set_seed

INTERACTION_COLUMNS = [
    "user_id",
    "item_id",
    "timestamp",
    "video_type",
    "is_ad",
    "click",
    "play_time",
    "hate",
    "is_rand",
    "propensity",
    "ecpm_proxy",
]

# Explicit whitelist of safe static numeric video columns (excludes author_id, music_id, upload_dt, etc.)
STATIC_VIDEO_NUMERIC_WHITELIST = (
    "video_duration",
    "server_width",
    "server_height",
    "music_type",
    "visible_status",
    "video_tag_id",
)

STATIC_USER_NUMERIC_WHITELIST = (
    "follow_user_num",
    "fans_user_num",
    "friend_user_num",
    "register_days",
    "is_lowactive_period",
    "is_live_streamer",
    "is_video_author",
)


def _temporal_split(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Strict chronological 70% / 15% / 15% split without future leakage."""
    df_sorted = df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    n = len(df_sorted)
    if n < 10:
        raise ValueError(f"Too few interactions ({n}) to split into train/val/test.")
    t1 = int(n * 0.70)
    t2 = int(n * 0.85)
    return (
        df_sorted.iloc[:t1].reset_index(drop=True),
        df_sorted.iloc[t1:t2].reset_index(drop=True),
        df_sorted.iloc[t2:].reset_index(drop=True),
    )


def _split_rand_cal_ope(rand_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Strictly disjoint 50% / 50% chronological split of is_rand=1 into calibration and OPE sets."""
    if len(rand_df) == 0:
        empty = rand_df.reset_index(drop=True)
        return empty.copy(), empty.copy()
    sorted_r = rand_df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    mid = max(1, len(sorted_r) // 2)
    return (
        sorted_r.iloc[:mid].reset_index(drop=True),
        sorted_r.iloc[mid:].reset_index(drop=True),
    )


def _fit_transform_train_only(mat: np.ndarray, train_indices: np.ndarray) -> np.ndarray:
    """Fit Z-score scaler strictly on train_indices and transform all rows."""
    if len(train_indices) == 0:
        mean = mat.mean(axis=0, keepdims=True)
        std = mat.std(axis=0, keepdims=True) + 1e-6
    else:
        sub = mat[train_indices]
        mean = sub.mean(axis=0, keepdims=True)
        std = sub.std(axis=0, keepdims=True) + 1e-6
    return ((mat - mean) / std).astype(np.float32)


def _compute_train_only_item_stats(train_df: pd.DataFrame, num_items: int) -> np.ndarray:
    """Compute leak-free item statistics strictly from train_df: [log_exp, ctr, mean_play, hate_rate]."""
    stats = np.zeros((num_items, 4), dtype=np.float32)
    if len(train_df) == 0:
        return stats
    grouped = train_df.groupby("item_id").agg(
        exp_cnt=("click", "count"),
        ctr=("click", "mean"),
        mean_play=("play_time", "mean"),
        hate_rate=("hate", "mean"),
    )
    for iid, row in grouped.iterrows():
        idx = int(iid)
        if 0 <= idx < num_items:
            stats[idx, 0] = float(np.log1p(row["exp_cnt"]))
            stats[idx, 1] = float(row["ctr"])
            stats[idx, 2] = float(row["mean_play"])
            stats[idx, 3] = float(row["hate_rate"])
    return stats


def _build_differentiated_ad_ecpm(
    is_ad: np.ndarray,
    duration_ms: np.ndarray,
    train_item_stats: np.ndarray,
) -> np.ndarray:
    """Construct differentiated AD eCPM proxy in [1.5, 4.5] from duration and train-only CTR/exposure."""
    dur_norm = np.clip(duration_ms.astype(np.float32) / 60000.0, 0.0, 1.0)
    ctr = np.clip(train_item_stats[:, 1], 0.0, 1.0)
    log_exp = np.clip(train_item_stats[:, 0] / 5.0, 0.0, 1.0)
    score = 0.45 * dur_norm + 0.35 * ctr + 0.20 * log_exp
    ecpm = np.where(is_ad == 1, 1.5 + 3.0 * score, 0.0).astype(np.float32)
    return np.round(ecpm, 4)


def generate_synthetic_smoke(cfg: Dict, output_dir: Path) -> Dict:
    """Generate a KuaiRand-Pure schema-compatible synthetic dataset for fast local smoke tests."""
    dcfg = cfg["data"]
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    rng = np.random.default_rng(seed)

    num_users = int(dcfg.get("num_users", 160))
    num_items = int(dcfg.get("num_items", 240))
    ad_ratio = float(dcfg.get("ad_ratio", 0.18))
    num_interactions = int(dcfg.get("num_interactions", 4800))
    num_rand = int(dcfg.get("num_rand_interactions", 1200))
    item_dim = int(dcfg.get("item_feature_dim", 24))
    user_dim = 16

    num_clusters = min(16, max(4, num_items // 12))
    centers = rng.normal(0.0, 2.0, size=(num_clusters, item_dim)).astype(np.float32)
    cluster_ids = np.arange(num_items) % num_clusters
    rng.shuffle(cluster_ids)
    raw_item_features = (
        centers[cluster_ids] + rng.normal(0.0, 0.45, size=(num_items, item_dim))
    ).astype(np.float32)

    num_ads = max(2, int(round(num_items * ad_ratio)))
    is_ad = np.zeros(num_items, dtype=np.int64)
    is_ad[rng.choice(num_items, size=num_ads, replace=False)] = 1
    video_type = np.where(is_ad == 1, "AD", "NORMAL")

    raw_item_features[:, -1] = is_ad.astype(np.float32) * 2.0 - 1.0

    duration_ms = rng.integers(8000, 60000, size=num_items)
    ecpm_proxy_item = np.where(
        is_ad == 1, rng.uniform(1.5, 4.5, size=num_items), 0.0
    ).astype(np.float32)

    raw_user_features = rng.normal(0.0, 1.0, size=(num_users, user_dim)).astype(np.float32)
    proj = rng.normal(0.0, 0.5, size=(user_dim, item_dim)).astype(np.float32)
    norm_for_sim = (raw_item_features - raw_item_features.mean(axis=0)) / (
        raw_item_features.std(axis=0) + 1e-6
    )
    user_item_affinity = (raw_user_features @ proj) @ norm_for_sim.T / np.sqrt(item_dim)

    def _sample_logs(n_rows: int, is_rand_flag: int, start_ts: int) -> pd.DataFrame:
        users = rng.integers(0, num_users, size=n_rows)
        if is_rand_flag == 1:
            items = rng.integers(0, num_items, size=n_rows)
            propensity = np.full(n_rows, 1.0 / num_items, dtype=np.float32)
        else:
            items = np.empty(n_rows, dtype=np.int64)
            propensity = np.empty(n_rows, dtype=np.float32)
            pop_bias = rng.normal(0.0, 0.3, size=num_items)
            for i in range(n_rows):
                u = users[i]
                logits = user_item_affinity[u] + pop_bias
                logits = logits - logits.max()
                probs = np.exp(logits)
                probs /= probs.sum()
                it = int(rng.choice(num_items, p=probs))
                items[i] = it
                propensity[i] = float(probs[it])

        timestamps = start_ts + np.sort(rng.integers(0, n_rows * 10, size=n_rows))
        aff = user_item_affinity[users, items]
        ad_flags = is_ad[items]

        click_prob = 1.0 / (1.0 + np.exp(-(0.8 * aff - 0.35 * ad_flags - 0.2)))
        clicks = (rng.random(n_rows) < click_prob).astype(np.int64)

        base_play = np.clip(
            (duration_ms[items] / 1000.0) * (0.25 + 0.55 * click_prob), 0.5, 60.0
        )
        play_time = np.where(
            clicks == 1,
            np.clip(base_play + rng.normal(0.0, 2.0, size=n_rows), 1.0, 60.0),
            np.clip(rng.exponential(1.2, size=n_rows), 0.0, 5.0),
        ).astype(np.float32)

        hate_prob = 1.0 / (1.0 + np.exp(-(-2.8 - 0.6 * aff + 0.9 * ad_flags)))
        hates = (rng.random(n_rows) < hate_prob).astype(np.int64)
        ecpm = (ecpm_proxy_item[items] * clicks).astype(np.float32)

        return pd.DataFrame(
            {
                "user_id": users,
                "item_id": items,
                "timestamp": timestamps,
                "video_type": video_type[items],
                "is_ad": ad_flags,
                "click": clicks,
                "play_time": np.round(play_time, 3),
                "hate": hates,
                "is_rand": np.full(n_rows, is_rand_flag, dtype=np.int64),
                "propensity": np.round(propensity, 6),
                "ecpm_proxy": np.round(ecpm, 4),
            }
        )[INTERACTION_COLUMNS]

    std_df = _sample_logs(num_interactions, is_rand_flag=0, start_ts=1_700_000_000)
    rand_df = _sample_logs(num_rand, is_rand_flag=1, start_ts=1_700_050_000)

    train_df, val_df, test_df = _temporal_split(std_df)
    rand_cal_df, rand_ope_df = _split_rand_cal_ope(rand_df)

    # Fit scalers strictly on train_df entities
    train_items = np.sort(train_df["item_id"].unique())
    train_users = np.sort(train_df["user_id"].unique())
    item_features = _fit_transform_train_only(raw_item_features, train_items)
    user_features = _fit_transform_train_only(raw_user_features, train_users)

    pop_counts = train_df["item_id"].value_counts()
    popularity = np.array([pop_counts.get(i, 0) for i in range(num_items)], dtype=np.int64)

    items_df = pd.DataFrame(
        {
            "item_id": np.arange(num_items, dtype=np.int64),
            "raw_video_id": np.arange(num_items, dtype=np.int64),
            "video_type": video_type,
            "is_ad": is_ad,
            "duration_ms": duration_ms,
            "ecpm_proxy": np.round(ecpm_proxy_item, 4),
            "popularity": popularity,
        }
    )

    return _save_processed(
        output_dir=output_dir,
        items_df=items_df,
        item_features=item_features,
        user_features=user_features,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        rand_cal_df=rand_cal_df,
        rand_ope_df=rand_ope_df,
        synthetic=True,
    )


def preprocess_kuairand_pure(cfg: Dict, raw_dir: Path, output_dir: Path) -> Dict:
    """Preprocess real KuaiRand-Pure CSVs with strict temporal split and zero future leakage."""
    if not raw_dir.exists():
        raise FileNotFoundError(
            f"KuaiRand-Pure raw directory not found: {raw_dir}. "
            "Download KuaiRand-Pure CSVs there or run with --synthetic-smoke."
        )

    std_files = sorted(raw_dir.glob("log_standard*.csv"))
    rand_files = sorted(raw_dir.glob("log_random*.csv"))
    video_basic_files = sorted(raw_dir.glob("video_features_basic*.csv"))
    user_files = sorted(raw_dir.glob("user_features*.csv"))

    if not std_files:
        raise FileNotFoundError(f"No log_standard*.csv found in {raw_dir}")
    if not video_basic_files:
        raise FileNotFoundError(f"No video_features_basic*.csv found in {raw_dir}")

    std_raw = pd.concat([pd.read_csv(f) for f in std_files], ignore_index=True)
    if rand_files:
        rand_raw = pd.concat([pd.read_csv(f) for f in rand_files], ignore_index=True)
    elif "is_rand" in std_raw.columns:
        rand_raw = std_raw[std_raw["is_rand"] == 1].copy()
    else:
        rand_raw = std_raw.iloc[0:0].copy()

    if "is_rand" in std_raw.columns:
        std_raw = std_raw[std_raw["is_rand"] == 0].copy()

    # Strictly read ONLY static basic video features (NEVER merge full-period video_features_statistic*.csv)
    video_df = pd.read_csv(video_basic_files[0])

    all_users = sorted(
        set(std_raw["user_id"].unique()).union(set(rand_raw["user_id"].unique()))
    )
    all_videos = sorted(
        set(video_df["video_id"].unique())
        .union(set(std_raw["video_id"].unique()))
        .union(set(rand_raw["video_id"].unique()))
    )
    user_map = {u: idx for idx, u in enumerate(all_users)}
    video_map = {v: idx for idx, v in enumerate(all_videos)}

    num_users = len(all_users)
    num_items = len(all_videos)

    video_df = video_df.drop_duplicates(subset=["video_id"]).set_index("video_id")
    video_df = video_df.reindex(all_videos).reset_index()

    if "video_type" in video_df.columns:
        vtype_series = video_df["video_type"].fillna("NORMAL").astype(str).str.upper()
        is_ad = (vtype_series == "AD").astype(np.int64).to_numpy()
    else:
        is_ad = np.zeros(num_items, dtype=np.int64)
    video_type = np.where(is_ad == 1, "AD", "NORMAL")

    duration_ms = (
        video_df["video_duration"].fillna(15000).to_numpy(dtype=np.int64)
        if "video_duration" in video_df.columns
        else np.full(num_items, 15000, dtype=np.int64)
    )

    def _normalize_logs(df: pd.DataFrame, is_rand_flag: int) -> pd.DataFrame:
        if len(df) == 0:
            return pd.DataFrame(columns=INTERACTION_COLUMNS)
        out = pd.DataFrame()
        out["user_id"] = df["user_id"].map(user_map).astype(np.int64)
        out["item_id"] = df["video_id"].map(video_map).astype(np.int64)
        ts_col = "time_ms" if "time_ms" in df.columns else "timestamp"
        out["timestamp"] = df[ts_col].astype(np.int64)
        out["video_type"] = video_type[out["item_id"].to_numpy()]
        out["is_ad"] = is_ad[out["item_id"].to_numpy()]
        click_col = "is_click" if "is_click" in df.columns else "click"
        out["click"] = df[click_col].fillna(0).astype(np.int64)
        if "play_time_ms" in df.columns:
            out["play_time"] = (df["play_time_ms"].fillna(0) / 1000.0).clip(0.0, 300.0)
        elif "play_time" in df.columns:
            out["play_time"] = df["play_time"].fillna(0).clip(0.0, 300.0)
        else:
            out["play_time"] = out["click"].astype(np.float32) * 10.0
        hate_col = "is_hate" if "is_hate" in df.columns else "hate"
        out["hate"] = (
            df[hate_col].fillna(0).astype(np.int64) if hate_col in df.columns else 0
        )
        out["is_rand"] = np.full(len(df), is_rand_flag, dtype=np.int64)
        out["propensity"] = (
            np.full(len(df), 1.0 / max(1, num_items), dtype=np.float32)
            if is_rand_flag == 1
            else np.full(len(df), 1.0, dtype=np.float32)
        )
        out["ecpm_proxy"] = np.zeros(len(df), dtype=np.float32)
        return out[INTERACTION_COLUMNS]

    std_df = _normalize_logs(std_raw, is_rand_flag=0)
    rand_df = _normalize_logs(rand_raw, is_rand_flag=1)

    train_df, val_df, test_df = _temporal_split(std_df)
    rand_cal_df, rand_ope_df = _split_rand_cal_ope(rand_df)

    # Recompute item statistics strictly from train_df (zero Val/Test leakage)
    train_item_stats = _compute_train_only_item_stats(train_df, num_items)
    ecpm_proxy_item = _build_differentiated_ad_ecpm(is_ad, duration_ms, train_item_stats)

    for split_df in (train_df, val_df, test_df, rand_cal_df, rand_ope_df):
        if len(split_df) > 0:
            split_df["ecpm_proxy"] = np.round(
                ecpm_proxy_item[split_df["item_id"].to_numpy()] * split_df["click"].to_numpy(),
                4,
            )

    # Whitelist static numeric features only (exclude author_id, music_id, upload_dt, etc.)
    target_dim = int(cfg["data"].get("item_feature_dim", 32))
    static_cols = [
        c
        for c in STATIC_VIDEO_NUMERIC_WHITELIST
        if c in video_df.columns and pd.api.types.is_numeric_dtype(video_df[c])
    ]
    static_mat = (
        video_df[static_cols].fillna(0.0).to_numpy(dtype=np.float32)
        if static_cols
        else np.zeros((num_items, 1), dtype=np.float32)
    )
    raw_item_mat = np.concatenate([static_mat, train_item_stats], axis=1)

    train_item_indices = np.sort(train_df["item_id"].unique())
    norm_item_mat = _fit_transform_train_only(raw_item_mat, train_item_indices)

    if norm_item_mat.shape[1] >= target_dim - 1:
        feat = norm_item_mat[:, : target_dim - 1]
    else:
        pad = np.zeros((num_items, target_dim - 1 - norm_item_mat.shape[1]), dtype=np.float32)
        feat = np.concatenate([norm_item_mat, pad], axis=1)
    ad_col = (is_ad.astype(np.float32) * 2.0 - 1.0)[:, None]
    item_features = np.concatenate([feat, ad_col], axis=1).astype(np.float32)

    # User features: whitelist static numeric user columns + fit scaler strictly on train users
    user_dim = 16
    if user_files:
        u_df = pd.read_csv(user_files[0]).drop_duplicates(subset=["user_id"]).set_index("user_id")
        u_df = u_df.reindex(all_users).reset_index()
        u_cols = [
            c
            for c in STATIC_USER_NUMERIC_WHITELIST
            if c in u_df.columns and pd.api.types.is_numeric_dtype(u_df[c])
        ]
        u_raw = (
            u_df[u_cols].fillna(0.0).to_numpy(dtype=np.float32)
            if u_cols
            else np.zeros((num_users, 1), dtype=np.float32)
        )
        train_user_indices = np.sort(train_df["user_id"].unique())
        u_mat = _fit_transform_train_only(u_raw, train_user_indices)
        if u_mat.shape[1] >= user_dim:
            user_features = u_mat[:, :user_dim].astype(np.float32)
        else:
            pad = np.zeros((num_users, user_dim - u_mat.shape[1]), dtype=np.float32)
            user_features = np.concatenate([u_mat, pad], axis=1).astype(np.float32)
    else:
        user_features = np.zeros((num_users, user_dim), dtype=np.float32)

    pop_counts = train_df["item_id"].value_counts()
    popularity = np.array([pop_counts.get(i, 0) for i in range(num_items)], dtype=np.int64)

    items_df = pd.DataFrame(
        {
            "item_id": np.arange(num_items, dtype=np.int64),
            "raw_video_id": all_videos,
            "video_type": video_type,
            "is_ad": is_ad,
            "duration_ms": duration_ms,
            "ecpm_proxy": ecpm_proxy_item,
            "popularity": popularity,
        }
    )

    return _save_processed(
        output_dir=output_dir,
        items_df=items_df,
        item_features=item_features,
        user_features=user_features,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        rand_cal_df=rand_cal_df,
        rand_ope_df=rand_ope_df,
        synthetic=False,
        static_video_cols=static_cols,
    )


def _save_processed(
    output_dir: Path,
    items_df: pd.DataFrame,
    item_features: np.ndarray,
    user_features: np.ndarray,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    rand_cal_df: pd.DataFrame,
    rand_ope_df: pd.DataFrame,
    synthetic: bool,
    static_video_cols: List[str] | None = None,
) -> Dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    items_df.to_csv(output_dir / "items.csv", index=False)
    np.save(output_dir / "item_features.npy", item_features.astype(np.float32))
    np.save(output_dir / "user_features.npy", user_features.astype(np.float32))
    train_df.to_csv(output_dir / "train_interactions.csv", index=False)
    val_df.to_csv(output_dir / "val_interactions.csv", index=False)
    test_df.to_csv(output_dir / "test_interactions.csv", index=False)
    # Strictly disjoint calibration vs unbiased OPE splits
    rand_cal_df.to_csv(output_dir / "rand_cal_interactions.csv", index=False)
    rand_ope_df.to_csv(output_dir / "rand_ope_interactions.csv", index=False)

    meta = {
        "schema_version": "1.1",
        "synthetic_smoke": synthetic,
        "num_users": int(user_features.shape[0]),
        "num_items": int(item_features.shape[0]),
        "item_feature_dim": int(item_features.shape[1]),
        "user_feature_dim": int(user_features.shape[1]),
        "ad_item_ratio": float(items_df["is_ad"].mean()),
        "static_video_cols": static_video_cols or [],
        "splits": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
            "rand_cal": int(len(rand_cal_df)),
            "rand_ope": int(len(rand_ope_df)),
        },
        "temporal_boundaries": {
            "train_max_ts": int(train_df["timestamp"].max()),
            "val_min_ts": int(val_df["timestamp"].min()),
            "val_max_ts": int(val_df["timestamp"].max()),
            "test_min_ts": int(test_df["timestamp"].min()),
        },
    }
    save_json(meta, output_dir / "metadata.json")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess KuaiRand-Pure or synthetic smoke data.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Generate synthetic smoke dataset matching KuaiRand-Pure schema.",
    )
    parser.add_argument("--raw-dir", type=str, default=None, help="Override raw KuaiRand-Pure dir.")
    parser.add_argument("--output-dir", type=str, default=None, help="Override processed output dir.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(args.output_dir or cfg["paths"]["data_dir"])
    use_synth = args.synthetic_smoke or bool(cfg.get("data", {}).get("synthetic_smoke", False))

    if use_synth:
        meta = generate_synthetic_smoke(cfg, out_dir)
    else:
        raw_dir = Path(args.raw_dir or cfg["paths"].get("raw_data_dir", "data/raw/KuaiRand-Pure"))
        meta = preprocess_kuairand_pure(cfg, raw_dir, out_dir)

    print(f"[preprocess] Saved dataset to {out_dir}: {meta['splits']}, ad_ratio={meta['ad_item_ratio']:.3f}")


if __name__ == "__main__":
    main()
