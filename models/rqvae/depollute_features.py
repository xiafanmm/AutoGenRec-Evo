"""v1.3 Main Battle B: Feature Depollution & 30% Controlled Cold-Start Item Masking.

Fixes the triple feature pollution in `data/preprocess.py:433` without modifying legacy schemas:
1. Strips all zero-padded / near-constant columns (21/32 dims in KuaiRand-Pure).
2. Replaces pseudo-Euclidean Z-scored discrete IDs (`video_tag_id`, `music_type`, `visible_status`)
   with frequency encoding + top-K one-hot compressed representation.
3. Strips leak-prone train popularity/CTR shortcut columns and injects a strictly warm-train-only
   TruncatedSVD collaborative spectrum aligned to cold items via warm-fitted Ridge projection.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

DISCRETE_VIDEO_COLS = frozenset({"video_tag_id", "music_type", "visible_status"})


def select_cold_start_items(
    items_df: pd.DataFrame,
    rand_ope_df: Optional[pd.DataFrame] = None,
    cold_ratio: float = 0.30,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Stratified 30% cold-start item split inside the random exposure pool (preserving AD/ORG balance)."""
    rng = np.random.default_rng(int(seed))
    num_items = int(len(items_df))
    is_ad = items_df["is_ad"].to_numpy(dtype=np.int64)
    if rand_ope_df is not None and len(rand_ope_df) > 0:
        pool_items = np.sort(rand_ope_df["item_id"].unique().astype(np.int64))
        pool_items = pool_items[(pool_items >= 0) & (pool_items < num_items)]
    else:
        pool_items = np.arange(num_items, dtype=np.int64)

    ratio = float(np.clip(cold_ratio, 0.05, 0.80))
    cold_list: List[int] = []
    for ad_flag in (0, 1):
        grp = pool_items[is_ad[pool_items] == ad_flag]
        if grp.size == 0:
            continue
        n_cold = max(1, int(round(grp.size * ratio)))
        n_cold = min(n_cold, max(1, grp.size - 1)) if grp.size > 1 else 0
        if n_cold > 0:
            chosen = rng.choice(grp, size=n_cold, replace=False)
            cold_list.extend(int(x) for x in chosen.tolist())

    cold_ids = np.sort(np.asarray(cold_list, dtype=np.int64))
    cold_mask = np.zeros(num_items, dtype=np.bool_)
    cold_mask[cold_ids] = True
    warm_ids = np.flatnonzero(~cold_mask).astype(np.int64)
    meta = {
        "cold_ratio_target": round(ratio, 4),
        "pool_size": int(pool_items.size),
        "num_cold_items": int(cold_ids.size),
        "num_warm_items": int(warm_ids.size),
        "cold_ad_items": int(is_ad[cold_ids].sum()) if cold_ids.size > 0 else 0,
        "cold_org_items": int((is_ad[cold_ids] == 0).sum()) if cold_ids.size > 0 else 0,
    }
    return cold_ids, warm_ids, meta


def mask_cold_items_from_interactions(
    df: pd.DataFrame, cold_item_ids: Sequence[int] | np.ndarray
) -> pd.DataFrame:
    """Strictly remove all interactions involving `cold_item_ids` so SFT/SVD never see cold items."""
    cold_set = {int(x) for x in np.asarray(cold_item_ids, dtype=np.int64).tolist()}
    if not cold_set or len(df) == 0:
        return df.copy().reset_index(drop=True)
    masked = df[~df["item_id"].isin(cold_set)].reset_index(drop=True)
    assert not masked["item_id"].isin(cold_set).any(), "Cold-start item leaked into masked interactions!"
    return masked


def _encode_discrete_column(
    values: np.ndarray, top_k_onehot: int = 12
) -> np.ndarray:
    """Replace pseudo-Euclidean integer category IDs with log-frequency + top-K one-hot encoding."""
    keys = np.round(np.asarray(values, dtype=np.float64), 4)
    uniq, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    log_freq = np.log1p(counts[inv].astype(np.float32))[:, None]
    order = np.argsort(-counts, kind="mergesort")
    keep = order[: min(int(top_k_onehot), len(order))]
    onehot = np.zeros((len(keys), len(keep)), dtype=np.float32)
    for col_j, u_idx in enumerate(keep.tolist()):
        onehot[:, col_j] = (inv == u_idx).astype(np.float32)
    return np.concatenate([log_freq, onehot], axis=1)


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return (mat / np.maximum(norms, 1e-6)).astype(np.float32)


def encode_clean_content_features(
    items_df: pd.DataFrame,
    raw_item_features: np.ndarray,
    video_basic_df: Optional[pd.DataFrame] = None,
    static_video_cols: Optional[Sequence[str]] = None,
    warm_item_mask: Optional[np.ndarray] = None,
    top_k_onehot: int = 12,
    max_content_dim: int = 24,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Strip zero-padded cols & train-stat shortcuts; encode discrete IDs non-Euclideanly."""
    raw = np.asarray(raw_item_features, dtype=np.float32)
    num_items, raw_dim = raw.shape
    is_ad = items_df["is_ad"].to_numpy(dtype=np.float32)
    warm_idx = np.flatnonzero(warm_item_mask) if warm_item_mask is not None else np.arange(num_items)
    if warm_idx.size == 0:
        warm_idx = np.arange(num_items)

    zero_cols = int(np.sum(raw.std(axis=0) <= 1e-8))
    parts: List[np.ndarray] = []
    discrete_encoded: List[str] = []

    if video_basic_df is not None and len(video_basic_df) > 0 and "raw_video_id" in items_df.columns:
        vdf = video_basic_df.drop_duplicates(subset=["video_id"]).set_index("video_id")
        vdf = vdf.reindex(items_df["raw_video_id"].tolist()).reset_index()
        for col in ("video_duration", "server_width", "server_height"):
            if col in vdf.columns:
                vals = np.log1p(np.maximum(vdf[col].fillna(0.0).to_numpy(dtype=np.float32), 0.0))[:, None]
                parts.append(vals)
        if "server_width" in vdf.columns and "server_height" in vdf.columns:
            w = np.maximum(vdf["server_width"].fillna(1.0).to_numpy(dtype=np.float32), 1.0)
            h = np.maximum(vdf["server_height"].fillna(1.0).to_numpy(dtype=np.float32), 1.0)
            parts.append((w / h)[:, None])
        for col in ("video_tag_id", "music_type", "visible_status"):
            if col in vdf.columns:
                parts.append(_encode_discrete_column(vdf[col].fillna(-1).to_numpy(), top_k_onehot=top_k_onehot))
                discrete_encoded.append(col)
    elif static_video_cols:
        # Recover exact static continuous vs discrete columns from preprocessed KuaiRand matrix;
        # explicitly DROP train_item_stats cols [len(static_cols) : len(static_cols) + 4] and zero pads!
        for j, cname in enumerate(static_video_cols):
            if j >= raw_dim:
                break
            col_vals = raw[:, j]
            if float(col_vals.std()) <= 1e-8:
                continue
            if cname in DISCRETE_VIDEO_COLS:
                parts.append(_encode_discrete_column(col_vals, top_k_onehot=top_k_onehot))
                discrete_encoded.append(str(cname))
            else:
                parts.append(col_vals[:, None])
    else:
        # Synthetic or generic clean matrix: keep all non-zero/non-constant columns except final is_ad col
        active = [j for j in range(raw_dim - 1) if float(raw[:, j].std()) > 1e-8]
        if active:
            parts.append(raw[:, active])
        if "duration_ms" in items_df.columns:
            dur = np.log1p(np.maximum(items_df["duration_ms"].fillna(0.0).to_numpy(dtype=np.float32), 0.0))[:, None]
            parts.append(dur)

    parts.append((is_ad * 2.0 - 1.0)[:, None])
    mat = np.concatenate(parts, axis=1).astype(np.float32)

    # Fit Z-score strictly on warm items only
    mu = mat[warm_idx].mean(axis=0, keepdims=True)
    sd = mat[warm_idx].std(axis=0, keepdims=True) + 1e-6
    mat = ((mat - mu) / sd).astype(np.float32)
    if mat.shape[1] > int(max_content_dim):
        svd = TruncatedSVD(n_components=int(max_content_dim), random_state=int(seed))
        svd.fit(mat[warm_idx])
        mat = svd.transform(mat).astype(np.float32)

    content_norm = _l2_normalize_rows(mat)
    diag = {
        "raw_input_dim": int(raw_dim),
        "raw_zero_or_const_cols_removed": zero_cols,
        "discrete_cols_non_euclidean": discrete_encoded,
        "clean_content_dim": int(content_norm.shape[1]),
    }
    return content_norm, diag


def build_depolluted_collab_content_features(
    train_df: pd.DataFrame,
    items_df: pd.DataFrame,
    raw_item_features: np.ndarray,
    cold_item_ids: Sequence[int] | np.ndarray,
    video_basic_df: Optional[pd.DataFrame] = None,
    static_video_cols: Optional[Sequence[str]] = None,
    collab_dim: int = 24,
    max_content_dim: int = 16,
    ridge_alpha: float = 10.0,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Build zero-leakage depolluted features: warm-only TruncatedSVD collab + Ridge-aligned content."""
    num_items = int(len(items_df))
    cold_ids = np.unique(np.asarray(cold_item_ids, dtype=np.int64))
    warm_mask = np.ones(num_items, dtype=np.bool_)
    if cold_ids.size > 0:
        warm_mask[cold_ids] = False

    # Step 1: Strictly remove ALL cold-item interactions before touching collaborative graph
    warm_train = mask_cold_items_from_interactions(train_df, cold_ids)
    pos_warm = warm_train[warm_train["click"] > 0] if "click" in warm_train.columns else warm_train
    if len(pos_warm) == 0:
        pos_warm = warm_train

    # Step 2: Clean content features (zero cold-interaction dependence)
    e_content, content_diag = encode_clean_content_features(
        items_df=items_df, raw_item_features=raw_item_features, video_basic_df=video_basic_df,
        static_video_cols=static_video_cols, warm_item_mask=warm_mask,
        max_content_dim=max_content_dim, seed=seed,
    )

    # Step 3: Warm-only TruncatedSVD collaborative spectrum (PPMI / log-count weighted)
    u_raw = pos_warm["user_id"].to_numpy(dtype=np.int64)
    i_raw = pos_warm["item_id"].to_numpy(dtype=np.int64)
    uniq_u, u_idx = np.unique(u_raw, return_inverse=True)
    n_u = max(1, len(uniq_u))
    if len(i_raw) > 0 and n_u >= 2:
        mat_ui = sparse.csr_matrix(
            (np.ones(len(i_raw), dtype=np.float32), (i_raw, u_idx)), shape=(num_items, n_u)
        )
        mat_ui.data = np.log1p(mat_ui.data)
        row_cnt = np.asarray(mat_ui.sum(axis=1)).ravel()
        eff_dim = min(int(collab_dim), max(2, min(num_items - 1, n_u - 1)))
        svd = TruncatedSVD(n_components=eff_dim, random_state=int(seed))
        e_collab = svd.fit_transform(mat_ui).astype(np.float32)
    else:
        row_cnt = np.zeros(num_items, dtype=np.float32)
        eff_dim = min(int(collab_dim), 4)
        e_collab = np.zeros((num_items, eff_dim), dtype=np.float32)

    # Step 4: Fit Ridge projection W*: E_content -> E_collab strictly on active WARM items
    active_warm = warm_mask & (row_cnt > 0)
    e_collab_aligned = e_collab.copy()
    if int(active_warm.sum()) >= 2:
        xw = e_content[active_warm].astype(np.float64)
        yw = e_collab[active_warm].astype(np.float64)
        d = xw.shape[1]
        w_align = np.linalg.solve(xw.T @ xw + float(ridge_alpha) * np.eye(d), xw.T @ yw)
        # Project ALL cold items (and zero-interaction warm items) into the shared collab manifold
        proj_mask = ~active_warm
        if np.any(proj_mask):
            e_collab_aligned[proj_mask] = (e_content[proj_mask].astype(np.float64) @ w_align).astype(np.float32)

    e_collab_norm = _l2_normalize_rows(e_collab_aligned)
    ad_signed = (items_df["is_ad"].to_numpy(dtype=np.float32) * 2.0 - 1.0)[:, None] * 0.5
    fused = _l2_normalize_rows(np.concatenate([e_content, e_collab_norm, ad_signed], axis=1))

    cold_leaked_actual = int(warm_train["item_id"].isin(set(cold_ids.tolist())).sum()) if len(warm_train) > 0 else 0
    diag = {
        **content_diag,
        "collab_svd_dim": int(e_collab_norm.shape[1]),
        "fused_depolluted_dim": int(fused.shape[1]),
        "warm_train_rows": int(len(warm_train)),
        "cold_items_masked_out": int(cold_ids.size),
        "cold_interactions_leaked": cold_leaked_actual,
        "active_warm_items_for_align": int(active_warm.sum()),
    }
    return fused, diag
