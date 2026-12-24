"""v1.4 Track B+ Cold-Start Feature Recovery & Shared-Manifold Representation.

Fixes v1.3 root causes with strict zero cold-interaction leakage:
1. Recovers `tag` (multi-label string), `author_id`, `music_id`, `upload_type` from
   `video_features_basic_pure.csv` (or `items_df`) that v1.3 dropped.
2. Computes warm-train-only EB collaborative & engagement priors per `author_id`/`music_id`,
   so cold videos by known creators inherit warm audience signals with 0 cold interactions.
3. Outputs a 100% symmetric shared-manifold input vector for both warm and cold items
   (abolishing v1.3's warm-SVD vs cold-Ridge manifold split), paired with a warm-only
   collaborative target for LETTER-style contrastive RQ-VAE alignment.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

from models.rqvae.depollute_features import (
    DISCRETE_VIDEO_COLS,
    _encode_discrete_column,
    _l2_normalize_rows,
    mask_cold_items_from_interactions,
)

_TAG_SPLIT_RE = re.compile(r"[,;|\s]+")


def _parse_multilabel_tags(
    tag_series: pd.Series,
    warm_idx: np.ndarray,
    max_dim: int = 16,
    max_vocab: int = 256,
    seed: int = 42,
) -> Tuple[np.ndarray, int]:
    """Encode multi-label `tag` strings via warm-fitted TF-IDF + TruncatedSVD."""
    n = len(tag_series)
    parsed: List[List[str]] = []
    warm_set = set(int(x) for x in warm_idx.tolist())
    vocab_counts: Dict[str, int] = {}

    for idx, val in enumerate(tag_series.tolist()):
        if val is None or (isinstance(val, float) and np.isnan(val)):
            parsed.append([])
            continue
        s = str(val).strip()
        if not s or s.lower() in ("nan", "none", "null", "-1"):
            parsed.append([])
            continue
        toks = [t for t in _TAG_SPLIT_RE.split(s) if t and t != "-1"]
        uniq_toks = list(dict.fromkeys(toks))
        parsed.append(uniq_toks)
        if idx in warm_set:
            for t in uniq_toks:
                vocab_counts[t] = vocab_counts.get(t, 0) + 1

    if not vocab_counts:
        return np.zeros((n, 0), dtype=np.float32), 0

    top_toks = sorted(vocab_counts.items(), key=lambda kv: (-kv[1], kv[0]))[: int(max_vocab)]
    tok_to_col = {t: j for j, (t, _) in enumerate(top_toks)}
    v_size = len(tok_to_col)

    rows: List[int] = []
    cols: List[int] = []
    data: List[float] = []
    n_warm = max(1, len(warm_set))
    idf = np.array(
        [np.log((1.0 + n_warm) / (1.0 + vocab_counts[t])) + 1.0 for t, _ in top_toks],
        dtype=np.float32,
    )
    for r_idx, toks in enumerate(parsed):
        matched = [tok_to_col[t] for t in toks if t in tok_to_col]
        if not matched:
            continue
        w_row = 1.0 / np.sqrt(float(len(matched)))
        for c_idx in matched:
            rows.append(r_idx)
            cols.append(c_idx)
            data.append(float(w_row * idf[c_idx]))

    mat = sparse.csr_matrix((data, (rows, cols)), shape=(n, v_size), dtype=np.float32)
    eff_dim = min(int(max_dim), v_size)
    if v_size > eff_dim and len(warm_idx) >= 2 and eff_dim >= 1:
        svd = TruncatedSVD(n_components=eff_dim, random_state=int(seed))
        svd.fit(mat[warm_idx])
        dense = svd.transform(mat).astype(np.float32)
    else:
        dense = mat.toarray().astype(np.float32)
    return _l2_normalize_rows(dense), v_size


def _encode_group_warm_eb_prior(
    group_series: pd.Series,
    warm_mask: np.ndarray,
    warm_svd: np.ndarray,
    warm_ctr: np.ndarray,
    warm_play: np.ndarray,
    warm_active: np.ndarray,
    eb_prior: float = 5.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Aggregate strictly warm-only EB collaborative & engagement priors per `author_id`/`music_id`."""
    n_items = len(group_series)
    svd_dim = int(warm_svd.shape[1])
    raw_keys = [str(v).strip() if pd.notna(v) else "__MISSING__" for v in group_series.tolist()]
    invalid = {"", "nan", "none", "null", "-1", "-1.0", "__MISSING__"}
    keys = ["__MISSING__" if k.lower() in invalid else k for k in raw_keys]

    # Static log-frequency (zero interaction dependence)
    static_cnt: Dict[str, int] = {}
    for k in keys:
        if k != "__MISSING__":
            static_cnt[k] = static_cnt.get(k, 0) + 1
    static_log_freq = np.array(
        [np.log1p(static_cnt.get(k, 0)) if k != "__MISSING__" else 0.0 for k in keys],
        dtype=np.float32,
    )[:, None]

    # Warm-only collaborative & engagement aggregation (STRICTLY warm_mask & warm_active!)
    use_warm = np.asarray(warm_mask, dtype=np.bool_) & np.asarray(warm_active, dtype=np.bool_)
    warm_indices = np.flatnonzero(use_warm)
    if warm_indices.size == 0:
        g_svd = np.zeros(svd_dim, dtype=np.float32)
        g_ctr, g_play = 0.0, 0.0
    else:
        g_svd = warm_svd[warm_indices].mean(axis=0).astype(np.float32)
        g_ctr = float(warm_ctr[warm_indices].mean())
        g_play = float(warm_play[warm_indices].mean())

    grp_cnt: Dict[str, int] = {}
    grp_svd: Dict[str, np.ndarray] = {}
    grp_ctr: Dict[str, float] = {}
    grp_play: Dict[str, float] = {}
    for idx in warm_indices.tolist():
        k = keys[idx]
        if k == "__MISSING__":
            continue
        grp_cnt[k] = grp_cnt.get(k, 0) + 1
        if k not in grp_svd:
            grp_svd[k] = warm_svd[idx].astype(np.float64).copy()
            grp_ctr[k] = float(warm_ctr[idx])
            grp_play[k] = float(warm_play[idx])
        else:
            grp_svd[k] += warm_svd[idx].astype(np.float64)
            grp_ctr[k] += float(warm_ctr[idx])
            grp_play[k] += float(warm_play[idx])

    p = max(1.0, float(eb_prior))
    out_svd = np.zeros((n_items, svd_dim), dtype=np.float32)
    out_stats = np.zeros((n_items, 4), dtype=np.float32)
    cold_covered = 0
    cold_total = int(np.sum(~warm_mask))

    for i in range(n_items):
        k = keys[i]
        c = grp_cnt.get(k, 0) if k != "__MISSING__" else 0
        if c > 0 and use_warm[i]:
            c_eff = c - 1
            s_svd = grp_svd[k] - warm_svd[i].astype(np.float64)
            s_ctr = grp_ctr[k] - float(warm_ctr[i])
            s_play = grp_play[k] - float(warm_play[i])
        else:
            c_eff = c
            s_svd = grp_svd.get(k, np.zeros(svd_dim, dtype=np.float64))
            s_ctr = grp_ctr.get(k, 0.0)
            s_play = grp_play.get(k, 0.0)
        denom = float(c_eff) + p
        if c_eff > 0:
            out_svd[i] = ((s_svd + p * g_svd) / denom).astype(np.float32)
            out_stats[i, 0] = float((s_ctr + p * g_ctr) / denom)
            out_stats[i, 1] = float((s_play + p * g_play) / denom)
            out_stats[i, 2] = float(np.log1p(c_eff))
            out_stats[i, 3] = 1.0
            if not warm_mask[i]:
                cold_covered += 1
        else:
            out_svd[i] = g_svd
            out_stats[i, 0] = g_ctr
            out_stats[i, 1] = g_play
            out_stats[i, 2] = 0.0
            out_stats[i, 3] = 0.0

    feats = np.concatenate([_l2_normalize_rows(out_svd), out_stats, static_log_freq], axis=1)
    meta = {
        "unique_warm_groups": int(len(grp_cnt)),
        "cold_coverage_ratio": round(float(cold_covered / max(1, cold_total)), 4),
    }
    return feats.astype(np.float32), meta


def _align_video_metadata(
    items_df: pd.DataFrame, video_basic_df: Optional[pd.DataFrame]
) -> Optional[pd.DataFrame]:
    """Align `video_features_basic*.csv` (or columns on `items_df`) to `items_df` row order."""
    if video_basic_df is not None and len(video_basic_df) > 0:
        if "video_id" in video_basic_df.columns and "raw_video_id" in items_df.columns:
            vdf = video_basic_df.drop_duplicates(subset=["video_id"]).set_index("video_id")
            return vdf.reindex(items_df["raw_video_id"].tolist()).reset_index()
        if "item_id" in video_basic_df.columns and "item_id" in items_df.columns:
            vdf = video_basic_df.drop_duplicates(subset=["item_id"]).set_index("item_id")
            return vdf.reindex(items_df["item_id"].tolist()).reset_index()
    extra_cols = [c for c in ("tag", "author_id", "music_id", "upload_type", "video_duration") if c in items_df.columns]
    return items_df if extra_cols else None


def build_v14_symmetric_cold_features(
    train_df: pd.DataFrame,
    items_df: pd.DataFrame,
    raw_item_features: np.ndarray,
    cold_item_ids: Sequence[int] | np.ndarray,
    video_basic_df: Optional[pd.DataFrame] = None,
    static_video_cols: Optional[Sequence[str]] = None,
    collab_dim: int = 24,
    tag_dim: int = 16,
    max_content_dim: int = 40,
    top_k_onehot: int = 12,
    eb_prior: float = 5.0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Build v1.4 symmetric shared-manifold features + warm-only SVD targets (0 cold leakage)."""
    num_items = int(len(items_df))
    cold_ids = np.unique(np.asarray(cold_item_ids, dtype=np.int64))
    warm_mask = np.ones(num_items, dtype=np.bool_)
    if cold_ids.size > 0:
        warm_mask[cold_ids] = False
    warm_idx = np.flatnonzero(warm_mask)
    if warm_idx.size == 0:
        warm_idx = np.arange(num_items)

    # 1. Strictly remove ALL cold-item interactions before any collaborative computation
    warm_train = mask_cold_items_from_interactions(train_df, cold_ids)
    cold_leaked = int(warm_train["item_id"].isin(set(cold_ids.tolist())).sum()) if len(warm_train) > 0 else 0
    assert cold_leaked == 0, f"Cold-start leakage detected: {cold_leaked} rows!"

    pos_warm = warm_train[warm_train["click"] > 0] if "click" in warm_train.columns else warm_train
    if len(pos_warm) == 0:
        pos_warm = warm_train

    # 2. Warm-only TruncatedSVD collaborative targets & warm engagement stats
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
        eff_cdim = min(int(collab_dim), max(2, min(num_items - 1, n_u - 1)))
        svd_cf = TruncatedSVD(n_components=eff_cdim, random_state=int(seed))
        warm_svd = svd_cf.fit_transform(mat_ui).astype(np.float32)
    else:
        row_cnt = np.zeros(num_items, dtype=np.float32)
        eff_cdim = min(int(collab_dim), 4)
        warm_svd = np.zeros((num_items, eff_cdim), dtype=np.float32)

    active_warm = warm_mask & (row_cnt > 0)
    warm_ctr = np.zeros(num_items, dtype=np.float32)
    warm_play = np.zeros(num_items, dtype=np.float32)
    if len(warm_train) > 0:
        grp = warm_train.groupby("item_id").agg(ctr=("click", "mean"), play=("play_time", "mean"))
        for iid, row in grp.iterrows():
            idx = int(iid)
            if 0 <= idx < num_items and warm_mask[idx]:
                warm_ctr[idx] = float(row["ctr"])
                warm_play[idx] = float(row["play"])
    warm_svd_norm = _l2_normalize_rows(warm_svd)
    warm_svd_norm[~active_warm] = 0.0

    # 3. Recover pure content + tag + author_id/music_id warm EB priors (100% symmetric warm/cold)
    parts: List[np.ndarray] = []
    recovered_cols: List[str] = []
    tag_vocab_size = 0
    author_meta: Dict[str, Any] = {}
    music_meta: Dict[str, Any] = {}
    vdf = _align_video_metadata(items_df, video_basic_df)
    raw = np.asarray(raw_item_features, dtype=np.float32)

    if vdf is not None:
        for col in ("video_duration", "server_width", "server_height"):
            if col in vdf.columns:
                vals = np.log1p(np.maximum(vdf[col].fillna(0.0).to_numpy(dtype=np.float32), 0.0))[:, None]
                parts.append(vals)
                recovered_cols.append(col)
        if "server_width" in vdf.columns and "server_height" in vdf.columns:
            w = np.maximum(vdf["server_width"].fillna(1.0).to_numpy(dtype=np.float32), 1.0)
            h = np.maximum(vdf["server_height"].fillna(1.0).to_numpy(dtype=np.float32), 1.0)
            parts.append((w / h)[:, None])
        if "tag" in vdf.columns:
            tag_mat, tag_vocab_size = _parse_multilabel_tags(
                vdf["tag"], warm_idx=warm_idx, max_dim=tag_dim, seed=seed
            )
            if tag_mat.shape[1] > 0:
                parts.append(tag_mat)
                recovered_cols.append("tag")
        for col in ("upload_type", "music_type", "visible_status", "video_tag_id"):
            if col in vdf.columns:
                enc = _encode_discrete_column(
                    pd.factorize(vdf[col].fillna("__NA__").astype(str))[0], top_k_onehot=top_k_onehot
                )
                parts.append(enc)
                recovered_cols.append(col)
        if "author_id" in vdf.columns:
            auth_f, author_meta = _encode_group_warm_eb_prior(
                vdf["author_id"], warm_mask, warm_svd_norm, warm_ctr, warm_play, active_warm, eb_prior=eb_prior
            )
            parts.append(auth_f)
            recovered_cols.append("author_id")
        if "music_id" in vdf.columns:
            mus_f, music_meta = _encode_group_warm_eb_prior(
                vdf["music_id"], warm_mask, warm_svd_norm, warm_ctr, warm_play, active_warm, eb_prior=eb_prior
            )
            parts.append(mus_f)
            recovered_cols.append("music_id")

    if not parts:
        # Clean fallback when raw video_basic CSV is absent (e.g., synthetic smoke)
        if static_video_cols:
            for j, cname in enumerate(static_video_cols):
                if j >= raw.shape[1] or float(raw[:, j].std()) <= 1e-8:
                    continue
                if cname in DISCRETE_VIDEO_COLS:
                    parts.append(_encode_discrete_column(raw[:, j], top_k_onehot=top_k_onehot))
                else:
                    parts.append(raw[:, j : j + 1])
                recovered_cols.append(str(cname))
        else:
            act = [j for j in range(raw.shape[1] - 1) if float(raw[:, j].std()) > 1e-8]
            if act:
                parts.append(raw[:, act])
            if "duration_ms" in items_df.columns:
                dur = np.log1p(np.maximum(items_df["duration_ms"].fillna(0.0).to_numpy(dtype=np.float32), 0.0))[:, None]
                parts.append(dur)

    is_ad_signed = (items_df["is_ad"].to_numpy(dtype=np.float32) * 2.0 - 1.0)[:, None]
    parts.append(is_ad_signed)
    mat = np.concatenate(parts, axis=1).astype(np.float32)

    mu = mat[warm_idx].mean(axis=0, keepdims=True)
    sd = mat[warm_idx].std(axis=0, keepdims=True) + 1e-6
    mat = ((mat - mu) / sd).astype(np.float32)
    if mat.shape[1] > int(max_content_dim) and len(warm_idx) >= 2:
        svd_c = TruncatedSVD(n_components=int(max_content_dim), random_state=int(seed))
        svd_c.fit(mat[warm_idx])
        mat = svd_c.transform(mat).astype(np.float32)

    sym_feats = _l2_normalize_rows(np.concatenate([_l2_normalize_rows(mat), is_ad_signed * 0.5], axis=1))
    diag = {
        "symmetric_manifold": True,
        "recovered_meta_cols": recovered_cols,
        "tag_vocab_size": int(tag_vocab_size),
        "author_prior_meta": author_meta,
        "music_prior_meta": music_meta,
        "symmetric_input_dim": int(sym_feats.shape[1]),
        "warm_collab_target_dim": int(warm_svd_norm.shape[1]),
        "warm_train_rows": int(len(warm_train)),
        "cold_items_masked_out": int(cold_ids.size),
        "cold_interactions_leaked": int(cold_leaked),
        "active_warm_items_for_letter": int(active_warm.sum()),
    }
    return sym_feats, warm_svd_norm, active_warm, diag
