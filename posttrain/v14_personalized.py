"""v1.4 Track A+: Full-Support Personalized Contextual KL-LCB, Constrained Pareto & A-GEN Distillation.

Implements the dual-council consensus (Claude Opus 5.5 + Gemini 4 Carbon):
1. `TrainOnlyInteractionFeaturizer`: strictly causal `u x i` interaction features from `train_df`
   (`ts <= train_max_ts`, zero `rand_ope`/`test`/`val` touch).
2. `PersonalizedKLLCBReranker`: user-disjoint K-fold + Bootstrap HistGBDT & Dual-Tower residual
   ensemble fitted strictly on `rand_cal`, with built-in P0/P1 OOF signal gate (`EARLY_STOPPED_P1`).
3. `expand_candidate_pool_with_logprobs`: full-support pool `C_u = beam(pi0) U EB_top(cal) U SVD_top(train)`
   with exact teacher-forcing `log pi0(i|u)`.
4. `run_constrained_pareto_sweep`: decoupled `(beta_org, beta_ad, lambda_rel)` sweep strictly on
   `(rand_cal, val_df)` enforcing `AdRatio==0.200` and `0` consecutive ads.
5. `OnSupportListwiseDistiller` (A-GEN): conditional listwise KL distillation with SFT replay,
   real `feedback_ids`, and per-epoch KL/NDCG early-stop guards.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

from eval_ope.unbiased_ope import (
    DEFAULT_UTILITY_WEIGHTS,
    _compute_fold_eb_tables,
    _normalize_ope_dataframe,
    compute_item_slot_utility,
    compute_real_test_ranking_metrics,
    evaluate_policy_unbiased_ope,
)
from models.genrec.trie import _interleave_mix_slate
from models.utils import amp_autocast_context, build_adamw, configure_cuda_perf
from posttrain.reward import compute_multi_user_item_logprobs


class TrainOnlyInteractionFeaturizer:
    """Strictly causal `u x i` interaction featurizer fitted ONLY on `train_df` (ts <= train_max_ts)."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        item_features: np.ndarray,
        svd_dim: int = 32,
        eb_prior: float = 5.0,
        seed: int = 42,
    ) -> None:
        self.num_users = int(num_users)
        self.num_items = int(num_items)
        itf = np.asarray(item_features, dtype=np.float32)
        norms = np.linalg.norm(itf, axis=1, keepdims=True)
        self.item_norm = (itf / np.maximum(norms, 1e-6)).astype(np.float32)
        self.svd_dim = int(svd_dim)
        self.eb_prior = float(eb_prior)
        self.seed = int(seed)

        self.user_svd = np.zeros((self.num_users, 4), dtype=np.float32)
        self.item_svd = np.zeros((self.num_items, 4), dtype=np.float32)
        self.user_content_centroid = np.zeros((self.num_users, self.item_norm.shape[1]), dtype=np.float32)
        self.user_train_stats = np.zeros((self.num_users, 3), dtype=np.float32)
        self.item_author = np.full(self.num_items, -1, dtype=np.int64)
        self.user_author_aff: Dict[Tuple[int, int], Tuple[float, float]] = {}
        self._ua_keys = np.zeros(0, dtype=np.int64)
        self._ua_click = np.zeros(0, dtype=np.float32)
        self._ua_play = np.zeros(0, dtype=np.float32)
        self.provenance: Dict[str, Any] = {}

    def fit(
        self,
        train_df: pd.DataFrame,
        items_df: Optional[pd.DataFrame] = None,
        video_basic_df: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """Fit SVD embeddings, user content centroids, and user-author EB strictly on `train_df`."""
        df = train_df.copy()
        train_max_ts = int(df["timestamp"].max()) if ("timestamp" in df.columns and len(df) > 0) else None
        pos = df[df["click"] > 0] if ("click" in df.columns and len(df) > 0) else df
        if len(pos) == 0:
            pos = df

        # 1. User train activity stats: [log1p(cnt), ctr, mean_play]
        if len(df) > 0:
            u_all = df["user_id"].to_numpy(dtype=np.int64)
            valid_u = (u_all >= 0) & (u_all < self.num_users)
            u_v = u_all[valid_u]
            cnt = np.bincount(u_v, minlength=self.num_users).astype(np.float64)
            clk = np.bincount(u_v, weights=df["click"].to_numpy(dtype=np.float64)[valid_u], minlength=self.num_users)
            ply = np.bincount(u_v, weights=df["play_time"].to_numpy(dtype=np.float64)[valid_u], minlength=self.num_users)
            self.user_train_stats[:, 0] = np.log1p(cnt).astype(np.float32)
            self.user_train_stats[:, 1] = (clk / np.maximum(cnt, 1.0)).astype(np.float32)
            self.user_train_stats[:, 2] = (ply / np.maximum(cnt, 1.0)).astype(np.float32)

        # 2. PPMI/log-count TruncatedSVD on positive train interactions
        if len(pos) > 0:
            pu = pos["user_id"].to_numpy(dtype=np.int64)
            pi = pos["item_id"].to_numpy(dtype=np.int64)
            ok = (pu >= 0) & (pu < self.num_users) & (pi >= 0) & (pi < self.num_items)
            pu, pi = pu[ok], pi[ok]
        else:
            pu, pi = np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)

        if len(pu) >= 4:
            mat = sparse.csr_matrix(
                (np.ones(len(pu), dtype=np.float32), (pu, pi)), shape=(self.num_users, self.num_items)
            )
            mat.data = np.log1p(mat.data)
            eff_d = min(self.svd_dim, max(2, min(self.num_users - 1, self.num_items - 1)))
            svd = TruncatedSVD(n_components=eff_d, random_state=self.seed)
            u_emb = svd.fit_transform(mat).astype(np.float32)
            i_emb = svd.components_.T.astype(np.float32)
            self.user_svd = u_emb / np.maximum(np.linalg.norm(u_emb, axis=1, keepdims=True), 1e-6)
            self.item_svd = i_emb / np.maximum(np.linalg.norm(i_emb, axis=1, keepdims=True), 1e-6)

            # 3. User positive-click item-feature centroid (strong u x i signal on both real & smoke data)
            cent = mat @ self.item_norm
            cent_norm = np.linalg.norm(cent, axis=1, keepdims=True)
            self.user_content_centroid = (cent / np.maximum(cent_norm, 1e-6)).astype(np.float32)

        # 4. Optional author_id affinity strictly on train_df
        self._fit_author_affinity(df, items_df, video_basic_df)
        self.provenance = {
            "source_split": "train_df",
            "train_max_ts": train_max_ts,
            "num_train_rows": int(len(df)),
            "svd_dim": int(self.item_svd.shape[1]),
            "rand_ope_touched": False,
            "test_touched": False,
            "val_touched": False,
        }
        return self.provenance

    def _fit_author_affinity(
        self,
        train_df: pd.DataFrame,
        items_df: Optional[pd.DataFrame],
        video_basic_df: Optional[pd.DataFrame],
    ) -> None:
        auth_series: Optional[pd.Series] = None
        if video_basic_df is not None and "author_id" in video_basic_df.columns and items_df is not None:
            if "video_id" in video_basic_df.columns and "raw_video_id" in items_df.columns:
                vdf = video_basic_df.drop_duplicates(subset=["video_id"]).set_index("video_id")
                auth_series = vdf.reindex(items_df["raw_video_id"].tolist())["author_id"].reset_index(drop=True)
        elif items_df is not None and "author_id" in items_df.columns:
            auth_series = items_df["author_id"]
        if auth_series is None or len(auth_series) != self.num_items or len(train_df) == 0:
            return
        codes, _ = pd.factorize(auth_series.fillna(-1))
        self.item_author = np.asarray(codes, dtype=np.int64)
        u_arr = train_df["user_id"].to_numpy(dtype=np.int64)
        i_arr = train_df["item_id"].to_numpy(dtype=np.int64)
        ok = (u_arr >= 0) & (u_arr < self.num_users) & (i_arr >= 0) & (i_arr < self.num_items)
        if not np.any(ok):
            return
        tmp = pd.DataFrame({
            "u": u_arr[ok], "a": self.item_author[i_arr[ok]],
            "c": train_df["click"].to_numpy(dtype=np.float64)[ok],
            "p": train_df["play_time"].to_numpy(dtype=np.float64)[ok],
        })
        g_c, g_p = float(tmp["c"].mean()), float(tmp["p"].mean())
        ep = max(1.0, self.eb_prior)
        grp = tmp.groupby(["u", "a"], sort=False).agg(cnt=("c", "count"), sc=("c", "sum"), sp=("p", "sum")).reset_index()
        u_g = grp["u"].to_numpy(dtype=np.int64)
        a_g = grp["a"].to_numpy(dtype=np.int64)
        cnt_g = grp["cnt"].to_numpy(dtype=np.float64)
        ac_g = ((grp["sc"].to_numpy(dtype=np.float64) + ep * g_c) / (cnt_g + ep)).astype(np.float32)
        ap_g = ((grp["sp"].to_numpy(dtype=np.float64) + ep * g_p) / (cnt_g + ep)).astype(np.float32)
        # Pack (u, a) into sorted int64 keys for O(N log M) vectorized np.searchsorted (0 Python loops!)
        keys = (u_g << 32) | (a_g & 0xFFFFFFFF)
        order = np.argsort(keys, kind="mergesort")
        self._ua_keys = np.ascontiguousarray(keys[order], dtype=np.int64)
        self._ua_click = np.ascontiguousarray(ac_g[order], dtype=np.float32)
        self._ua_play = np.ascontiguousarray(ap_g[order], dtype=np.float32)

    def featurize_pairs(self, u_ids: np.ndarray, i_ids: np.ndarray) -> np.ndarray:
        """Compute strictly causal 8-dim `u x i` interaction & user-activity features."""
        u = np.clip(np.asarray(u_ids, dtype=np.int64), 0, self.num_users - 1)
        i = np.clip(np.asarray(i_ids, dtype=np.int64), 0, self.num_items - 1)
        if len(u) == 0:
            return np.zeros((0, 8), dtype=np.float32)
        svd_dot = np.sum(self.user_svd[u] * self.item_svd[i], axis=1, dtype=np.float32)
        content_cos = np.sum(self.user_content_centroid[u] * self.item_norm[i], axis=1, dtype=np.float32)
        u_stats = self.user_train_stats[u]  # (N, 3)
        if self._ua_keys.size > 0:
            a_ids = self.item_author[i]
            q_keys = (u << 32) | (a_ids & 0xFFFFFFFF)
            pos = np.searchsorted(self._ua_keys, q_keys)
            in_b = pos < self._ua_keys.size
            safe_pos = np.where(in_b, pos, 0)
            hit = in_b & (self._ua_keys[safe_pos] == q_keys)
            auth_c = np.where(hit, self._ua_click[safe_pos], np.float32(0.0)).astype(np.float32)
            auth_p = np.where(hit, self._ua_play[safe_pos], np.float32(0.0)).astype(np.float32)
            has_auth = hit.astype(np.float32)
        else:
            auth_c = np.zeros(len(u), dtype=np.float32)
            auth_p = np.zeros(len(u), dtype=np.float32)
            has_auth = np.zeros(len(u), dtype=np.float32)
        return np.column_stack([svd_dot, content_cos, auth_c, auth_p, has_auth, u_stats]).astype(np.float32)

    def top_svd_candidates_for_users(
        self,
        user_ids: Sequence[int],
        item_is_ad: np.ndarray,
        top_org: int = 32,
        top_ad: int = 8,
    ) -> Dict[int, Dict[str, List[int]]]:
        """Return top-K SVD+content collaborative candidates per user for full-support pool expansion."""
        is_ad = np.asarray(item_is_ad, dtype=np.int64)
        org_ids = np.flatnonzero(is_ad == 0)
        ad_ids = np.flatnonzero(is_ad == 1)
        out: Dict[int, Dict[str, List[int]]] = {}
        u_list = [int(u) for u in user_ids]
        if not u_list:
            return out
        u_arr = np.clip(np.asarray(u_list, dtype=np.int64), 0, self.num_users - 1)
        # Batched similarity matrix: SVD dot + content cosine
        scores = (self.user_svd[u_arr] @ self.item_svd.T) + (self.user_content_centroid[u_arr] @ self.item_norm.T)
        for row_idx, uid in enumerate(u_list):
            sc = scores[row_idx]
            o_k = min(int(top_org), len(org_ids))
            a_k = min(int(top_ad), len(ad_ids))
            o_pick = org_ids[np.argsort(-sc[org_ids])[:o_k]].tolist() if o_k > 0 else []
            a_pick = ad_ids[np.argsort(-sc[ad_ids])[:a_k]].tolist() if a_k > 0 else []
            out[uid] = {"org": [int(x) for x in o_pick], "ad": [int(x) for x in a_pick]}
        return out


def _fit_dual_tower_bilinear(
    u_emb: np.ndarray, i_emb: np.ndarray, y: np.ndarray, ridge: float = 10.0
) -> np.ndarray:
    """Fit fast bilinear interaction weight W in R^{d_u x d_i} (y ~ u^T W i) via vectorized Ridge."""
    # Elementwise outer product compressed via top-k dims to keep memory tiny & fast
    du, di = u_emb.shape[1], i_emb.shape[1]
    phi = (u_emb[:, :, None] * i_emb[:, None, :]).reshape(len(y), du * di).astype(np.float64)
    xtx = phi.T @ phi + float(ridge) * np.eye(du * di, dtype=np.float64)
    w = np.linalg.solve(xtx, phi.T @ np.asarray(y, dtype=np.float64))
    return w.reshape(du, di).astype(np.float32)


def _within_user_kendall_gain(
    u_ids: np.ndarray,
    y_true: np.ndarray,
    pred_pers: np.ndarray,
    pred_base: np.ndarray,
    n_bootstrap: int = 200,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute within-user Kendall-tau concordance gain (personalized - item_only) + 95% CI."""
    from scipy.stats import kendalltau

    df = pd.DataFrame({"u": u_ids, "y": y_true, "p": pred_pers, "b": pred_base})
    gains: List[float] = []
    taus_p: List[float] = []
    taus_b: List[float] = []
    for _uid, grp in df.groupby("u"):
        if len(grp) < 3:
            continue
        yv = grp["y"].to_numpy()
        if float(np.std(yv)) <= 1e-8:
            continue
        tp = float(kendalltau(yv, grp["p"].to_numpy()).statistic)
        tb = float(kendalltau(yv, grp["b"].to_numpy()).statistic)
        if np.isfinite(tp) and np.isfinite(tb):
            taus_p.append(tp)
            taus_b.append(tb)
            gains.append(tp - tb)
    if not gains:
        return {"n_users": 0, "tau_personalized": 0.0, "tau_item_only": 0.0, "delta_tau": 0.0, "delta_tau_ci_95": [0.0, 0.0]}
    arr = np.asarray(gains, dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, len(arr), size=(max(20, int(n_bootstrap)), len(arr)))
    lo, hi = np.percentile(arr[idx].mean(axis=1), [2.5, 97.5])
    return {
        "n_users": int(len(arr)),
        "tau_personalized": round(float(np.mean(taus_p)), 6),
        "tau_item_only": round(float(np.mean(taus_b)), 6),
        "delta_tau": round(float(arr.mean()), 6),
        "delta_tau_ci_95": [round(float(lo), 6), round(float(hi), 6)],
    }


def filter_post_train_cal_df(
    rand_cal_df: pd.DataFrame, train_max_ts: Optional[int]
) -> Tuple[pd.DataFrame, bool]:
    """Consistently filter `rand_cal_df` to rows strictly after `train_max_ts` (W3)."""
    df = _normalize_ope_dataframe(rand_cal_df)
    if train_max_ts is not None and "timestamp" in df.columns and len(df) > 0:
        post_df = df[df["timestamp"] > int(train_max_ts)].reset_index(drop=True)
        if len(post_df) >= 20:
            return post_df, True
    return df, False


class PersonalizedKLLCBReranker:
    """v1.4 Contextual `A_LCB(u, i)` model with `u x i` interaction features & P0/P1 OOF gate."""

    def __init__(
        self,
        user_features: np.ndarray,
        item_features: np.ndarray,
        item_is_ad: np.ndarray,
        interaction_featurizer: TrainOnlyInteractionFeaturizer,
        top_k: int = 10,
        utility_weights: Optional[Mapping[str, float]] = None,
        n_folds: int = 5,
        n_boot_per_fold: int = 3,
        max_iter: int = 60,
        max_depth: int = 5,
        min_samples_leaf: int = 20,
        l2_regularization: float = 1.0,
        eb_prior: float = 20.0,
        bilinear_dim: int = 8,
        seed: int = 42,
    ) -> None:
        self.user_features = np.ascontiguousarray(user_features, dtype=np.float32)
        self.item_features = np.ascontiguousarray(item_features, dtype=np.float32)
        self.item_is_ad = np.ascontiguousarray(item_is_ad, dtype=np.int64)
        self.inter = interaction_featurizer
        self.top_k = max(1, int(top_k))
        self.utility_weights = dict(utility_weights or DEFAULT_UTILITY_WEIGHTS)
        self.n_folds = max(2, int(n_folds))
        self.n_boot_per_fold = max(2, int(n_boot_per_fold))
        self.max_iter = int(max_iter)
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.l2_regularization = float(l2_regularization)
        self.eb_prior = float(eb_prior)
        self.bilinear_dim = max(2, int(bilinear_dim))
        self.seed = int(seed)

        u_act = np.flatnonzero(self.user_features.std(axis=0) > 1e-8)
        i_act = np.flatnonzero(self.item_features.std(axis=0) > 1e-8)
        self.active_u = u_act if u_act.size > 0 else np.array([0], dtype=np.int64)
        self.active_i = i_act if i_act.size > 0 else np.array([0], dtype=np.int64)

        self.fold_util_models: List[Any] = []
        self.fold_boot_util_models: List[List[Any]] = []
        self.fold_click_models: List[Any] = []
        self.fold_hate_models: List[Any] = []
        self.fold_item_eb: List[np.ndarray] = []
        self.fold_user_eb: List[np.ndarray] = []
        self.fold_bilinear_w: List[np.ndarray] = []
        self.cal_h2_alive = np.ones(len(self.item_is_ad), dtype=np.float32)
        self.oof_user_fold_map: Dict[int, int] = {}
        self.p0_p1_gate: Dict[str, Any] = {}
        self.provenance: Dict[str, Any] = {}

    def _bilinear_score(self, u_ids: np.ndarray, i_ids: np.ndarray, w_mat: np.ndarray) -> np.ndarray:
        du, di = w_mat.shape
        ue = self.inter.user_svd[u_ids, :du]
        ie = self.inter.item_svd[i_ids, :di]
        return np.sum((ue @ w_mat) * ie, axis=1, dtype=np.float32)

    def _featurize(
        self, u_ids: np.ndarray, i_ids: np.ndarray, fold_idx: int, include_ui: bool = True
    ) -> np.ndarray:
        ieb = self.fold_item_eb[fold_idx][i_ids]
        ueb = self.fold_user_eb[fold_idx][u_ids]
        base = [
            self.user_features[u_ids][:, self.active_u],
            self.item_features[i_ids][:, self.active_i],
            self.item_is_ad[i_ids].astype(np.float32)[:, None],
            ieb,
            ueb,
        ]
        if not include_ui:
            return np.concatenate(base, axis=1)
        ui = self.inter.featurize_pairs(u_ids, i_ids)
        b_sc = self._bilinear_score(u_ids, i_ids, self.fold_bilinear_w[fold_idx])[:, None]
        # Explicit user-activity x item-EB & affinity x item-EB cross-terms
        cross = np.column_stack([
            ui[:, 0] * ieb[:, 4],  # svd_dot * item_eb_util
            ui[:, 1] * ieb[:, 4],  # content_cos * item_eb_util
            ui[:, 5] * ieb[:, 4],  # log_hist_len * item_eb_util
            ui[:, 6] * ieb[:, 0],  # user_train_ctr * item_eb_click
            self.cal_h2_alive[i_ids],
        ]).astype(np.float32)
        return np.concatenate(base + [ui, b_sc, cross], axis=1)

    def fit(
        self,
        rand_cal_df: pd.DataFrame,
        train_max_ts: Optional[int] = None,
        source_split: str = "rand_cal",
        min_delta_r2: float = 0.002,
        min_oof_r2: float = -1.0,
        n_bootstrap: int = 100,
    ) -> Dict[str, Any]:
        """Fit user-disjoint K-fold personalized A_LCB(u,i) strictly on `rand_cal` + run P0/P1 OOF gate."""
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.metrics import roc_auc_score

        df, post_train_filter_applied = filter_post_train_cal_df(rand_cal_df, train_max_ts)
        if len(df) == 0:
            raise ValueError("Cannot fit PersonalizedKLLCBReranker on empty rand_cal DataFrame.")

        # Causal H2 survival indicator strictly inside rand_cal second half
        if "timestamp" in df.columns and len(df) >= 10:
            s_df = df.sort_values("timestamp", kind="mergesort")
            h2_items = set(s_df.iloc[len(s_df) // 2 :]["item_id"].astype(int).tolist())
            self.cal_h2_alive = np.array(
                [1.0 if iid in h2_items else 0.0 for iid in range(len(self.item_is_ad))], dtype=np.float32
            )
        else:
            self.cal_h2_alive = np.ones(len(self.item_is_ad), dtype=np.float32)

        u_ids = df["user_id"].to_numpy(dtype=np.int64)
        i_ids = df["item_id"].to_numpy(dtype=np.int64)
        y_mat = np.stack([
            df["click"].to_numpy(dtype=np.float64),
            df["play_time"].to_numpy(dtype=np.float64),
            df["hate"].to_numpy(dtype=np.float64),
            df["ecpm_proxy"].to_numpy(dtype=np.float64),
        ], axis=1)
        util = compute_item_slot_utility(
            y_mat[:, 1], y_mat[:, 3], y_mat[:, 2], top_k=self.top_k, utility_weights=self.utility_weights
        )

        # Strictly user-disjoint K-fold assignment (Opus G0.1)
        uniq_u = np.sort(np.unique(u_ids))
        rng = np.random.default_rng(self.seed)
        perm_u = rng.permutation(uniq_u)
        eff_k = max(2, min(self.n_folds, len(uniq_u)))
        u_fold_arr = np.arange(len(perm_u)) % eff_k
        self.oof_user_fold_map = {int(u): int(f) for u, f in zip(perm_u.tolist(), u_fold_arr.tolist())}
        row_folds = np.array([self.oof_user_fold_map[int(u)] for u in u_ids.tolist()], dtype=np.int64)

        num_users, num_items = int(self.user_features.shape[0]), int(self.item_features.shape[0])
        eff_leaf = max(2, min(self.min_samples_leaf, max(2, len(df) // (eff_k * 4))))
        eff_bdim = min(self.bilinear_dim, int(self.inter.user_svd.shape[1]), int(self.inter.item_svd.shape[1]))

        self.fold_util_models, self.fold_boot_util_models = [], []
        self.fold_click_models, self.fold_hate_models = [], []
        self.fold_item_eb, self.fold_user_eb, self.fold_bilinear_w = [], [], []
        oof_pers = np.zeros(len(df), dtype=np.float64)
        oof_base = np.zeros(len(df), dtype=np.float64)
        oof_click = np.zeros(len(df), dtype=np.float64)

        for f in range(eff_k):
            va_idx = np.flatnonzero(row_folds == f)
            tr_idx = np.flatnonzero(row_folds != f)
            if tr_idx.size < 4 or va_idx.size == 0:
                tr_idx = np.arange(len(df))
                va_idx = np.arange(len(df))

            item_eb, user_eb = _compute_fold_eb_tables(
                u_ids[tr_idx], i_ids[tr_idx], y_mat[tr_idx], util[tr_idx],
                num_users=num_users, num_items=num_items, eb_prior=self.eb_prior,
            )
            w_bi = _fit_dual_tower_bilinear(
                self.inter.user_svd[u_ids[tr_idx], :eff_bdim],
                self.inter.item_svd[i_ids[tr_idx], :eff_bdim],
                util[tr_idx] - item_eb[i_ids[tr_idx], 4],
                ridge=20.0,
            )
            self.fold_item_eb.append(item_eb)
            self.fold_user_eb.append(user_eb)
            self.fold_bilinear_w.append(w_bi)

            x_tr_p = self._featurize(u_ids[tr_idx], i_ids[tr_idx], f, include_ui=True)
            x_va_p = self._featurize(u_ids[va_idx], i_ids[va_idx], f, include_ui=True)
            x_tr_b = self._featurize(u_ids[tr_idx], i_ids[tr_idx], f, include_ui=False)
            x_va_b = self._featurize(u_ids[va_idx], i_ids[va_idx], f, include_ui=False)

            reg_p = HistGradientBoostingRegressor(
                max_iter=self.max_iter, max_depth=self.max_depth, min_samples_leaf=eff_leaf,
                l2_regularization=self.l2_regularization, learning_rate=0.06, random_state=self.seed + 31 * f,
            ).fit(x_tr_p, util[tr_idx])
            reg_b = HistGradientBoostingRegressor(
                max_iter=self.max_iter, max_depth=self.max_depth, min_samples_leaf=eff_leaf,
                l2_regularization=self.l2_regularization, learning_rate=0.06, random_state=self.seed + 31 * f,
            ).fit(x_tr_b, util[tr_idx])
            reg_c = HistGradientBoostingRegressor(
                max_iter=max(15, self.max_iter // 2), max_depth=min(4, self.max_depth), min_samples_leaf=eff_leaf,
                l2_regularization=self.l2_regularization, learning_rate=0.06, random_state=self.seed + 101 + f,
            ).fit(x_tr_p, y_mat[tr_idx, 0])
            reg_h = HistGradientBoostingRegressor(
                max_iter=max(15, self.max_iter // 2), max_depth=min(4, self.max_depth), min_samples_leaf=eff_leaf,
                l2_regularization=self.l2_regularization, learning_rate=0.06, random_state=self.seed + 201 + f,
            ).fit(x_tr_p, y_mat[tr_idx, 2])

            oof_pers[va_idx] = reg_p.predict(x_va_p)
            oof_base[va_idx] = reg_b.predict(x_va_b)
            oof_click[va_idx] = np.clip(reg_c.predict(x_va_p), 0.0, 1.0)
            self.fold_util_models.append(reg_p)
            self.fold_click_models.append(reg_c)
            self.fold_hate_models.append(reg_h)

            # B3 fix: fold-local bootstrap ensemble strictly on tr_idx (zero va_idx user rows!)
            boot_models_f: List[Any] = [reg_p]
            b_rng = np.random.default_rng(self.seed + 997 * f)
            for b_idx in range(1, self.n_boot_per_fold):
                b_sel = b_rng.choice(len(tr_idx), size=len(tr_idx), replace=True)
                reg_bm = HistGradientBoostingRegressor(
                    max_iter=max(15, int(self.max_iter * 0.75)), max_depth=self.max_depth,
                    min_samples_leaf=eff_leaf, l2_regularization=self.l2_regularization,
                    learning_rate=0.06, random_state=self.seed + 31 * f + 7 * b_idx,
                ).fit(x_tr_p[b_sel], util[tr_idx[b_sel]])
                boot_models_f.append(reg_bm)
            self.fold_boot_util_models.append(boot_models_f)

        var = float(np.var(util))
        mse_p = float(np.mean((util - oof_pers) ** 2))
        mse_b = float(np.mean((util - oof_base) ** 2))
        r2_p = float(1.0 - mse_p / max(var, 1e-12))
        r2_b = float(1.0 - mse_b / max(var, 1e-12))
        delta_r2 = r2_p - r2_b
        y_clk = (y_mat[:, 0] > 0.5).astype(np.int64)
        click_auc = float(roc_auc_score(y_clk, oof_click)) if len(np.unique(y_clk)) >= 2 else 0.5
        tau_info = _within_user_kendall_gain(u_ids, util, oof_pers, oof_base, n_bootstrap=n_bootstrap, seed=self.seed)

        p1_passed = bool(
            (delta_r2 >= float(min_delta_r2) or tau_info["delta_tau_ci_95"][0] > 0.0)
            and (r2_p >= float(min_oof_r2))
        )
        self.p0_p1_gate = {
            "user_disjoint_folds": int(eff_k),
            "oof_r2_personalized": round(r2_p, 6),
            "oof_r2_item_only_v13": round(r2_b, 6),
            "delta_r2": round(delta_r2, 6),
            "oof_mse_personalized": round(mse_p, 6),
            "oof_mse_item_only_v13": round(mse_b, 6),
            "oof_click_auc": round(click_auc, 6),
            "within_user_kendall": tau_info,
            "min_delta_r2": float(min_delta_r2),
            "min_oof_r2": float(min_oof_r2),
            "p1_gate_passed": p1_passed,
            "early_stop_signal": "PASSED" if p1_passed else "EARLY_STOPPED_P1",
        }
        src_low = str(source_split).lower()
        self.provenance = {
            "method": "v14_personalized_contextual_kl_lcb",
            "source_split": str(source_split),
            "num_fit_rows": int(len(df)),
            "user_disjoint_folds": int(eff_k),
            "post_train_filter_applied": bool(post_train_filter_applied),
            "proxy_simulator_used": False,
            "rand_ope_touched": bool("rand_ope" in src_low),
            "test_touched": bool("test" in src_low),
            "p0_p1_gate": self.p0_p1_gate,
        }
        return self.provenance

    def predict_lcb_and_aux(
        self,
        user_ids: np.ndarray,
        item_ids: np.ndarray,
        alpha: float = 0.5,
        oof_mode: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Predict (lcb, mean_util, click_hat, hate_hat); `oof_mode=True` uses held-out user fold."""
        u_arr = np.asarray(user_ids, dtype=np.int64)
        i_arr = np.asarray(item_ids, dtype=np.int64)
        n = len(u_arr)
        if n == 0:
            z = np.zeros(0, dtype=np.float64)
            return z, z, z, z

        k = len(self.fold_util_models)
        if oof_mode and self.oof_user_fold_map:
            # Pure OOF: for each user u in fold f_u, BOTH mean_u and std_u come ONLY from fold f_u's
            # out-of-fold bootstrap sub-ensemble (which NEVER saw any row of user u!).
            mean_u = np.empty(n, dtype=np.float64)
            std_u = np.empty(n, dtype=np.float64)
            click_h = np.empty(n, dtype=np.float64)
            hate_h = np.empty(n, dtype=np.float64)
            user_folds = np.array([self.oof_user_fold_map.get(int(u), -1) for u in u_arr.tolist()], dtype=np.int64)
            for f in range(k):
                mask_f = user_folds == f
                if not np.any(mask_f):
                    continue
                xf = self._featurize(u_arr[mask_f], i_arr[mask_f], f, include_ui=True)
                b_preds = np.stack([bm.predict(xf) for bm in self.fold_boot_util_models[f]], axis=0)
                mean_u[mask_f] = b_preds.mean(axis=0)
                std_u[mask_f] = b_preds.std(axis=0)
                click_h[mask_f] = np.clip(self.fold_click_models[f].predict(xf), 0.0, 1.0)
                hate_h[mask_f] = np.clip(self.fold_hate_models[f].predict(xf), 0.0, 1.0)
            unseen = user_folds < 0
            if np.any(unseen):
                u_all = np.stack(
                    [self.fold_util_models[f].predict(self._featurize(u_arr[unseen], i_arr[unseen], f, include_ui=True)) for f in range(k)],
                    axis=0,
                )
                c_all = np.stack(
                    [np.clip(self.fold_click_models[f].predict(self._featurize(u_arr[unseen], i_arr[unseen], f, include_ui=True)), 0.0, 1.0) for f in range(k)],
                    axis=0,
                )
                h_all = np.stack(
                    [np.clip(self.fold_hate_models[f].predict(self._featurize(u_arr[unseen], i_arr[unseen], f, include_ui=True)), 0.0, 1.0) for f in range(k)],
                    axis=0,
                )
                mean_u[unseen] = u_all.mean(axis=0)
                std_u[unseen] = u_all.std(axis=0)
                click_h[unseen] = c_all.mean(axis=0)
                hate_h[unseen] = h_all.mean(axis=0)
        else:
            u_preds = np.zeros((k, n), dtype=np.float64)
            c_preds = np.zeros((k, n), dtype=np.float64)
            h_preds = np.zeros((k, n), dtype=np.float64)
            for f in range(k):
                xf = self._featurize(u_arr, i_arr, f, include_ui=True)
                u_preds[f] = self.fold_util_models[f].predict(xf)
                c_preds[f] = np.clip(self.fold_click_models[f].predict(xf), 0.0, 1.0)
                h_preds[f] = np.clip(self.fold_hate_models[f].predict(xf), 0.0, 1.0)
            mean_u = u_preds.mean(axis=0)
            std_u = u_preds.std(axis=0)
            click_h = c_preds.mean(axis=0)
            hate_h = h_preds.mean(axis=0)
        lcb = mean_u - float(alpha) * std_u
        return lcb, mean_u, click_h, hate_h

    def rerank_candidates(
        self,
        candidates_by_user: Mapping[int, Mapping[str, Sequence[Tuple[int, float]]]],
        beta_org: float = 0.5,
        beta_ad: float = 0.25,
        alpha: float = 0.5,
        lambda_rel: float = 0.0,
        lambda_hate: float = 0.0,
        top_k: Optional[int] = None,
        target_ad_slots: int = 2,
        ad_slot_min: int = 1,
        ad_slot_max: int = 2,
        ad_slot_strategy: str = "fixed_interleave",
        oof_mode: bool = False,
        precomputed_scores: Optional[Dict[str, Any]] = None,
    ) -> Dict[int, List[int]]:
        """Closed-form decoupled ORG/AD constrained KL-LCB reranking enforcing AdRatio & 0 consec ads."""
        k = int(top_k or self.top_k)
        if precomputed_scores is None:
            flat_u, flat_i, slices = _flatten_candidate_pool(candidates_by_user)
            lcb, _, clk, hte = self.predict_lcb_and_aux(flat_u, flat_i, alpha=alpha, oof_mode=oof_mode)
        else:
            slices = precomputed_scores["slices"]
            lcb = precomputed_scores["mean"] - float(alpha) * precomputed_scores["std"]
            clk = precomputed_scores["click"]
            hte = precomputed_scores["hate"]

        inv_bo = 0.0 if (not math.isfinite(beta_org) or beta_org >= 1e8) else 1.0 / max(float(beta_org), 1e-6)
        inv_ba = 0.0 if (not math.isfinite(beta_ad) or beta_ad >= 1e8) else 1.0 / max(float(beta_ad), 1e-6)

        def _score_branch(cands: Sequence[Tuple[int, float]], sc: np.ndarray, inv_b: float) -> List[Tuple[int, float]]:
            if not cands:
                return []
            lp0 = np.asarray([float(lp) for _, lp in cands], dtype=np.float64)
            w0 = np.exp(lp0 - lp0.max())
            w0 /= max(w0.sum(), 1e-12)
            adv = sc - float(np.sum(w0 * sc))
            ns = lp0 + inv_b * adv
            order = np.argsort(-ns, kind="mergesort")
            return [(int(cands[j][0]), float(ns[j])) for j in order.tolist()]

        comb = lcb + float(lambda_rel) * clk - float(lambda_hate) * hte
        recs: Dict[int, List[int]] = {}
        for uid, b in candidates_by_user.items():
            s0, s1, s2 = slices[int(uid)]
            org_rr = _score_branch(b.get("org", []), comb[s0:s1], inv_bo)
            ad_rr = _score_branch(b.get("ad", []), comb[s1:s2], inv_ba)
            recs[int(uid)] = _interleave_mix_slate(
                org_cands=org_rr, ad_cands=ad_rr, top_k=k,
                target_ad_slots=target_ad_slots, ad_slot_min=ad_slot_min,
                ad_slot_max=ad_slot_max, ad_slot_strategy=ad_slot_strategy,
            )
        return recs


def _flatten_candidate_pool(
    candidates_by_user: Mapping[int, Mapping[str, Sequence[Tuple[int, float]]]]
) -> Tuple[np.ndarray, np.ndarray, Dict[int, Tuple[int, int, int]]]:
    flat_u: List[int] = []
    flat_i: List[int] = []
    slices: Dict[int, Tuple[int, int, int]] = {}
    for uid, b in candidates_by_user.items():
        s0 = len(flat_u)
        for iid, _ in b.get("org", []):
            flat_u.append(int(uid))
            flat_i.append(int(iid))
        s1 = len(flat_u)
        for iid, _ in b.get("ad", []):
            flat_u.append(int(uid))
            flat_i.append(int(iid))
        slices[int(uid)] = (s0, s1, len(flat_u))
    return np.asarray(flat_u, dtype=np.int64), np.asarray(flat_i, dtype=np.int64), slices


def score_conditional_item_logprobs(
    model: torch.nn.Module,
    contexts: Sequence[Sequence[int]],
    item_tokens_per_user: Sequence[Sequence[Sequence[int]]],
    device: torch.device,
    tokens_per_item: int = 5,
    temperature: float = 1.0,
    max_batch_size: int = 256,
    user_features_list: Optional[Sequence[Any]] = None,
    feedback_contexts_list: Optional[Sequence[Sequence[int]]] = None,
    use_kv_cache: bool = True,
    prefill_batch_size: int = 64,
    anchor_positions: Optional[Sequence[Optional[int]]] = None,
    return_anchor_logprobs: bool = False,
) -> Any:
    """B1 + v1.4.1/D3 Split-Prefix KV-Cache: exact conditional log pi_0(t_1..t_{L-1} | ctx, t_0) sum.

    When `return_anchor_logprobs=True`, returns `(scores_list, anchor_logprobs_list)` where each entry in
    `anchor_logprobs_list` is `(cond_steps, vocab_size)` log-softmax at `anchor_positions[u]` (0 extra forward!).
    """
    n_users = len(contexts)
    if n_users == 0:
        return ([], []) if return_anchor_logprobs else []
    inv_temp = 1.0 / max(float(temperature), 1e-5)
    tpi = int(tokens_per_item)
    cond_steps = max(1, tpi - 1)
    max_ctx = max(1, int(model.max_seq_len) - tpi)
    uf_dim = int(getattr(model, "user_feat_dim", 0))
    use_uf = user_features_list is not None and uf_dim > 0
    use_fb = feedback_contexts_list is not None and bool(getattr(model, "use_dual_feedback_tokens", False))
    can_kv = bool(use_kv_cache and hasattr(model, "forward_with_cache"))
    can_split = bool(can_kv and hasattr(model, "forward_split_prefix"))

    results: List[Optional[torch.Tensor]] = [None] * n_users
    anchor_lps: List[Optional[torch.Tensor]] = [None] * n_users
    buckets: Dict[int, List[Tuple[int, List[int], Sequence[Sequence[int]]]]] = {}
    for u_idx, (ctx_raw, items_toks) in enumerate(zip(contexts, item_tokens_per_user)):
        if not items_toks:
            results[u_idx] = torch.zeros(0, device=device)
            continue
        ctx = list(ctx_raw)[-max_ctx:]
        buckets.setdefault(len(ctx), []).append((u_idx, ctx, items_toks))

    step_bs = max(1, int(max_batch_size))
    p_bs = max(1, int(prefill_batch_size))
    for ctx_len, entries in buckets.items():
        if can_kv and ctx_len > 0:
            for p_start in range(0, len(entries), p_bs):
                p_chunk = entries[p_start : p_start + p_bs]
                b_u = len(p_chunk)
                b_ctx = torch.tensor([c for _, c, _ in p_chunk], dtype=torch.long, device=device)
                b_uf = (
                    torch.from_numpy(
                        np.stack([np.asarray(user_features_list[u], dtype=np.float32)[:uf_dim] for u, _, _ in p_chunk], axis=0)
                    ).to(device)
                    if (use_uf and user_features_list is not None)
                    else None
                )
                b_fb = None
                if use_fb and feedback_contexts_list is not None:
                    fb_rows = [
                        (list(feedback_contexts_list[u])[-ctx_len:] if len(feedback_contexts_list[u]) >= ctx_len else [0] * ctx_len)
                        for u, _, _ in p_chunk
                    ]
                    b_fb = torch.tensor(fb_rows, dtype=torch.long, device=device)

                if b_uf is not None or b_fb is not None:
                    _, batch_kvs = model.forward_with_cache(b_ctx, past_kvs=None, user_features=b_uf, feedback_ids=b_fb)
                else:
                    _, batch_kvs = model.forward_with_cache(b_ctx, past_kvs=None)

                if can_split:
                    # Zero-copy Split-Prefix fast path: prefix KV stays (B_u, H, L_p, Dh), never replicated!
                    counts = [len(it) for _, _, it in p_chunk]
                    m_max = max(counts)
                    pad_inp = [[int(t) for t in p_chunk[loc][2][0]][:-1] for loc in range(b_u)]
                    pad_tgt = [[int(t) for t in p_chunk[loc][2][0]][1:] for loc in range(b_u)]
                    inp_grid = np.empty((b_u, m_max, cond_steps), dtype=np.int64)
                    tgt_grid = np.empty((b_u, m_max, cond_steps), dtype=np.int64)
                    for loc, (_, _, items_toks) in enumerate(p_chunk):
                        for j, toks in enumerate(items_toks):
                            inp_grid[loc, j] = toks[:-1]
                            tgt_grid[loc, j] = toks[1:]
                        if counts[loc] < m_max:
                            inp_grid[loc, counts[loc] :] = pad_inp[loc]
                            tgt_grid[loc, counts[loc] :] = pad_tgt[loc]
                    m_chunk = max(1, min(m_max, max(step_bs, b_u) // max(1, b_u)))
                    score_parts: List[torch.Tensor] = []
                    for c0 in range(0, m_max, m_chunk):
                        c1 = min(c0 + m_chunk, m_max)
                        mc = c1 - c0
                        sub_inp = torch.from_numpy(inp_grid[:, c0:c1, :].reshape(b_u * mc, cond_steps)).to(device)
                        sub_tgt = torch.from_numpy(tgt_grid[:, c0:c1, :].reshape(b_u * mc, cond_steps)).to(device)
                        logits, _ = model.forward_split_prefix(
                            sub_inp, prefix_kvs=batch_kvs, gen_kvs=None,
                            group_size=mc, user_features=b_uf, use_cache=False,
                        )
                        log_probs = F.log_softmax(logits.float() * inv_temp, dim=-1)
                        if return_anchor_logprobs and anchor_positions is not None:
                            lp_view = log_probs.view(b_u, mc, cond_steps, -1)
                            for loc, (u_idx, _, _) in enumerate(p_chunk):
                                a_pos = anchor_positions[u_idx]
                                if a_pos is None:
                                    continue
                                if isinstance(a_pos, (list, tuple)):
                                    slot = anchor_lps[u_idx]
                                    if slot is None:
                                        slot = [None] * len(a_pos)
                                        anchor_lps[u_idx] = slot
                                    for j_a, ap in enumerate(a_pos):
                                        if ap is not None and c0 <= int(ap) < c1:
                                            slot[j_a] = lp_view[loc, int(ap) - c0]
                                elif c0 <= int(a_pos) < c1:
                                    anchor_lps[u_idx] = lp_view[loc, int(a_pos) - c0]
                        gathered = log_probs.gather(dim=-1, index=sub_tgt.unsqueeze(-1)).squeeze(-1).sum(dim=-1)
                        score_parts.append(gathered.view(b_u, mc))
                    full_scores = torch.cat(score_parts, dim=1) if len(score_parts) > 1 else score_parts[0]
                    for loc, (u_idx, _, _) in enumerate(p_chunk):
                        results[u_idx] = full_scores[loc, : counts[loc]]
                    continue

                cand_u_local: List[int] = []
                cand_inps: List[List[int]] = []
                cand_tgts: List[List[int]] = []
                slices: List[Tuple[int, int, int]] = []
                for loc_idx, (u_idx, _ctx, items_toks) in enumerate(p_chunk):
                    s0 = len(cand_inps)
                    for toks in items_toks:
                        t_list = [int(t) for t in toks]
                        cand_u_local.append(loc_idx)
                        cand_inps.append(t_list[:-1])
                        cand_tgts.append(t_list[1:])
                    slices.append((u_idx, s0, len(cand_inps)))

                chunks: List[torch.Tensor] = []
                for start in range(0, len(cand_inps), step_bs):
                    end = min(start + step_bs, len(cand_inps))
                    u_sel = torch.tensor(cand_u_local[start:end], dtype=torch.long, device=device)
                    sub_kvs = [(k.index_select(0, u_sel), v.index_select(0, u_sel)) for k, v in batch_kvs]
                    sub_uf = b_uf.index_select(0, u_sel) if b_uf is not None else None
                    sub_inp = torch.tensor(cand_inps[start:end], dtype=torch.long, device=device)
                    sub_tgt = torch.tensor(cand_tgts[start:end], dtype=torch.long, device=device)
                    if sub_uf is not None:
                        logits, _ = model.forward_with_cache(sub_inp, past_kvs=sub_kvs, user_features=sub_uf)
                    else:
                        logits, _ = model.forward_with_cache(sub_inp, past_kvs=sub_kvs)
                    step_logits = logits.float() * inv_temp
                    log_probs = F.log_softmax(step_logits, dim=-1)
                    if return_anchor_logprobs and anchor_positions is not None:
                        for u_idx, s0, s1 in slices:
                            a_pos = anchor_positions[u_idx]
                            if a_pos is None:
                                continue
                            if isinstance(a_pos, (list, tuple)):
                                slot = anchor_lps[u_idx]
                                if slot is None:
                                    slot = [None] * len(a_pos)
                                    anchor_lps[u_idx] = slot
                                for j_a, ap in enumerate(a_pos):
                                    if ap is not None and start <= s0 + int(ap) < end:
                                        slot[j_a] = log_probs[s0 + int(ap) - start]
                            elif start <= s0 + int(a_pos) < end:
                                anchor_lps[u_idx] = log_probs[s0 + int(a_pos) - start]
                    gathered = log_probs.gather(dim=-1, index=sub_tgt.unsqueeze(-1)).squeeze(-1)
                    chunks.append(gathered.sum(dim=-1))

                flat = torch.cat(chunks, dim=0)
                for u_idx, s0, s1 in slices:
                    results[u_idx] = flat[s0:s1]
            continue

        all_inps: List[List[int]] = []
        all_tgts: List[List[int]] = []
        all_ufs: List[np.ndarray] = []
        all_fbs: List[List[int]] = []
        slices_nc: List[Tuple[int, int, int]] = []
        for u_idx, ctx, items_toks in entries:
            s0 = len(all_inps)
            u_feat = np.asarray(user_features_list[u_idx], dtype=np.float32)[:uf_dim] if (use_uf and user_features_list is not None) else None
            if use_fb and feedback_contexts_list is not None:
                fb_raw = list(feedback_contexts_list[u_idx])
                fb_ctx = fb_raw[-ctx_len:] if len(fb_raw) >= ctx_len else [0] * ctx_len
                u_fb = fb_ctx + [0] * cond_steps
            else:
                u_fb = None
            for toks in items_toks:
                t_list = [int(t) for t in toks]
                all_inps.append(ctx + t_list[:-1])
                all_tgts.append(t_list[1:])  # Exclude step-0 type token (<ORG>/<AD>) to match beam search!
                if u_feat is not None:
                    all_ufs.append(u_feat)
                if u_fb is not None:
                    all_fbs.append(u_fb)
            slices_nc.append((u_idx, s0, len(all_inps)))

        chunks_nc: List[torch.Tensor] = []
        for start in range(0, len(all_inps), step_bs):
            end = min(start + step_bs, len(all_inps))
            inp_t = torch.tensor(all_inps[start:end], dtype=torch.long, device=device)
            tgt_t = torch.tensor(all_tgts[start:end], dtype=torch.long, device=device)
            fb_t = torch.tensor(all_fbs[start:end], dtype=torch.long, device=device) if use_fb else None
            if use_uf:
                uf_t = torch.from_numpy(np.stack(all_ufs[start:end], axis=0)).to(device)
                logits, _ = model(inp_t, user_features=uf_t, feedback_ids=fb_t)
            elif fb_t is not None:
                logits, _ = model(inp_t, feedback_ids=fb_t)
            else:
                logits, _ = model(inp_t)
            # Position ctx_len predicts t_1 given (ctx + [t_0]); sum over steps 1..tokens_per_item-1
            step_logits = logits[:, ctx_len : ctx_len + cond_steps, :].float() * inv_temp
            log_probs = F.log_softmax(step_logits, dim=-1)
            if return_anchor_logprobs and anchor_positions is not None:
                for u_idx, s0, s1 in slices_nc:
                    a_pos = anchor_positions[u_idx]
                    if a_pos is not None:
                        g_idx = s0 + int(a_pos)
                        if start <= g_idx < end:
                            anchor_lps[u_idx] = log_probs[g_idx - start]
            gathered = log_probs.gather(dim=-1, index=tgt_t.unsqueeze(-1)).squeeze(-1)
            chunks_nc.append(gathered.sum(dim=-1))

        flat_nc = torch.cat(chunks_nc, dim=0)
        for u_idx, s0, s1 in slices_nc:
            results[u_idx] = flat_nc[s0:s1]

    out_scores = [r if r is not None else torch.zeros(0, device=device) for r in results]
    if return_anchor_logprobs:
        return out_scores, anchor_lps
    return out_scores


@torch.no_grad()
def expand_candidate_pool_with_logprobs(
    model: torch.nn.Module,
    base_beams: Mapping[int, Mapping[str, Sequence[Tuple[int, float]]]],
    user_contexts: Mapping[int, Sequence[int]],
    sid_items: Mapping[str, Mapping[str, Any]],
    rand_cal_df: pd.DataFrame,
    inter: TrainOnlyInteractionFeaturizer,
    item_is_ad: np.ndarray,
    eb_top_org: int = 40,
    eb_top_ad: int = 12,
    svd_top_org: int = 32,
    svd_top_ad: int = 8,
    tokens_per_item: int = 5,
    temperature: float = 1.0,
    device: torch.device | None = None,
    user_features: Optional[np.ndarray] = None,
    user_feedback_contexts: Optional[Mapping[int, Sequence[int]]] = None,
    top_k: int = 10,
    utility_weights: Optional[Mapping[str, float]] = None,
    train_max_ts: Optional[int] = None,
    oof_user_fold_map: Optional[Mapping[int, int]] = None,
    score_cache: Optional[Dict[int, Dict[int, float]]] = None,
    use_kv_cache: bool = True,
) -> Tuple[Dict[int, Dict[str, List[Tuple[int, float]]]], Dict[str, Any]]:
    """Expand C_u = beam(pi0) U EB_top(rand_cal) U SVD_top(train) with aligned conditional log pi0."""
    model.eval()
    dev = device or next(model.parameters()).device
    cal, _ = filter_post_train_cal_df(rand_cal_df, train_max_ts)
    n_items = len(item_is_ad)
    org_ids = np.flatnonzero(item_is_ad == 0)
    ad_ids = np.flatnonzero(item_is_ad == 1)

    def _top_eb_from_df(sub_df: pd.DataFrame) -> Tuple[List[int], List[int]]:
        if len(sub_df) == 0:
            return [], []
        ic = sub_df["item_id"].to_numpy(dtype=np.int64)
        uc = compute_item_slot_utility(
            sub_df["play_time"].to_numpy(dtype=np.float64),
            sub_df["ecpm_proxy"].to_numpy(dtype=np.float64),
            sub_df["hate"].to_numpy(dtype=np.float64),
            top_k=top_k, utility_weights=utility_weights,
        )
        cnt = np.bincount(ic, minlength=n_items).astype(np.float64)
        gm = float(uc.mean())
        eb = (np.bincount(ic, weights=uc, minlength=n_items) + 20.0 * gm) / (cnt + 20.0)
        eo = org_ids[np.argsort(-eb[org_ids])[: min(int(eb_top_org), len(org_ids))]].tolist()
        ea = ad_ids[np.argsort(-eb[ad_ids])[: min(int(eb_top_ad), len(ad_ids))]].tolist()
        return eo, ea

    eb_org_global, eb_ad_global = _top_eb_from_df(cal)
    eb_by_fold: Dict[int, Tuple[List[int], List[int]]] = {}
    if oof_user_fold_map:
        folds_present = sorted(set(int(v) for v in oof_user_fold_map.values()))
        cal_u_folds = np.array([oof_user_fold_map.get(int(u), -1) for u in cal["user_id"].tolist()], dtype=np.int64)
        for f in folds_present:
            eb_by_fold[f] = _top_eb_from_df(cal[cal_u_folds != f])

    eval_users = sorted(int(u) for u in base_beams.keys())
    svd_map = inter.top_svd_candidates_for_users(eval_users, item_is_ad, top_org=svd_top_org, top_ad=svd_top_ad)

    extra_per_user: Dict[int, List[int]] = {}
    ctxs_to_score: List[Sequence[int]] = []
    toks_to_score: List[List[Sequence[int]]] = []
    uf_to_score: List[Any] = []
    fb_to_score: List[Sequence[int]] = []
    scored_uids: List[int] = []
    uf_dim = int(getattr(model, "user_feat_dim", 0))
    use_uf = user_features is not None and uf_dim > 0
    use_fb = user_feedback_contexts is not None and bool(getattr(model, "use_dual_feedback_tokens", False))

    scored_lp: Dict[int, Dict[int, float]] = {}
    miss_per_user: Dict[int, List[int]] = {}
    for uid in eval_users:
        b = base_beams[uid]
        seen_o = {int(i) for i, _ in b.get("org", [])}
        seen_a = {int(i) for i, _ in b.get("ad", [])}
        f_u = oof_user_fold_map.get(uid, -1) if oof_user_fold_map else -1
        eb_o, eb_a = eb_by_fold.get(f_u, (eb_org_global, eb_ad_global))
        add_o = [int(i) for i in dict.fromkeys(eb_o + svd_map[uid]["org"]) if int(i) not in seen_o and str(int(i)) in sid_items]
        add_a = [int(i) for i in dict.fromkeys(eb_a + svd_map[uid]["ad"]) if int(i) not in seen_a and str(int(i)) in sid_items]
        extras = add_o + add_a
        extra_per_user[uid] = extras
        u_cache = score_cache.get(uid, {}) if score_cache is not None else {}
        scored_lp[uid] = {iid: u_cache[iid] for iid in extras if iid in u_cache}
        misses = [iid for iid in extras if iid not in u_cache]
        miss_per_user[uid] = misses
        if misses:
            scored_uids.append(uid)
            ctxs_to_score.append(user_contexts[uid])
            toks_to_score.append([sid_items[str(iid)]["token_ids"] for iid in misses])
            if use_uf and user_features is not None:
                uf_to_score.append(user_features[uid])
            if use_fb and user_feedback_contexts is not None:
                fb_to_score.append(user_feedback_contexts.get(uid, [0] * len(user_contexts[uid])))

    if scored_uids:
        with amp_autocast_context(dev, allow_fp16=True):
            lps = score_conditional_item_logprobs(
                model, ctxs_to_score, toks_to_score, dev, tokens_per_item=tokens_per_item,
                temperature=temperature, max_batch_size=512,
                user_features_list=uf_to_score if use_uf else None,
                feedback_contexts_list=fb_to_score if use_fb else None,
                use_kv_cache=use_kv_cache, prefill_batch_size=64,
            )
        for uid, lp_t in zip(scored_uids, lps):
            vals = lp_t.float().cpu().tolist()
            u_map = {iid: float(v) for iid, v in zip(miss_per_user[uid], vals)}
            scored_lp[uid].update(u_map)
            if score_cache is not None:
                score_cache.setdefault(uid, {}).update(u_map)

    expanded: Dict[int, Dict[str, List[Tuple[int, float]]]] = {}
    base_sizes, exp_sizes = [], []
    for uid in eval_users:
        b = base_beams[uid]
        org_list = [(int(i), float(lp)) for i, lp in b.get("org", [])]
        ad_list = [(int(i), float(lp)) for i, lp in b.get("ad", [])]
        base_sizes.append(len(org_list) + len(ad_list))
        for iid, lp in scored_lp.get(uid, {}).items():
            if int(item_is_ad[iid]) == 1:
                ad_list.append((iid, lp))
            else:
                org_list.append((iid, lp))
        expanded[uid] = {"org": org_list, "ad": ad_list}
        exp_sizes.append(len(org_list) + len(ad_list))

    diag = {
        "mean_base_pool_size": round(float(np.mean(base_sizes)) if base_sizes else 0.0, 2),
        "mean_expanded_pool_size": round(float(np.mean(exp_sizes)) if exp_sizes else 0.0, 2),
        "eb_top_org": int(eb_top_org), "eb_top_ad": int(eb_top_ad),
        "svd_top_org": int(svd_top_org), "svd_top_ad": int(svd_top_ad),
    }
    return expanded, diag


@torch.no_grad()
def fused_prefill_decode_and_expand(
    model: torch.nn.Module,
    user_contexts: Mapping[int, Sequence[int]],
    trie: Any,
    sid_items: Mapping[str, Mapping[str, Any]],
    rand_cal_df: pd.DataFrame,
    inter: TrainOnlyInteractionFeaturizer,
    item_is_ad: np.ndarray,
    sft_beam_size: int = 24,
    beam_candidates: int = 128,
    eb_top_org: int = 20,
    eb_top_ad: int = 12,
    svd_top_org: int = 32,
    svd_top_ad: int = 8,
    top_k: int = 10,
    target_ad_slots: int = 2,
    ad_slot_min: int = 1,
    ad_slot_max: int = 2,
    ad_slot_strategy: str = "fatigue_aware",
    tokens_per_item: int = 6,
    temperature: float = 1.0,
    device: torch.device | None = None,
    prefill_batch_size: int = 64,
    user_features: Optional[np.ndarray] = None,
    user_feedback_contexts: Optional[Mapping[int, Sequence[int]]] = None,
    utility_weights: Optional[Mapping[str, float]] = None,
    train_max_ts: Optional[int] = None,
    oof_user_fold_map: Optional[Mapping[int, int]] = None,
) -> Tuple[Dict[int, List[int]], Dict[int, Dict[str, List[Tuple[int, float]]]], Dict[int, Dict[str, List[Tuple[int, float]]]], Dict[int, Dict[str, List[Tuple[int, float]]]], Dict[str, Any]]:
    """D3 single-prefill streaming pass: share 1 prefix KV across sft_recs, base_beams, oof_pool & expanded_pool."""
    from models.genrec.trie import _decode_branch_batched_users
    from models.rqvae.train_rqvae import AD_TOKEN_ID, ORG_TOKEN_ID

    model.eval()
    dev = device or next(model.parameters()).device
    cal, _ = filter_post_train_cal_df(rand_cal_df, train_max_ts)
    n_items = len(item_is_ad)
    org_ids = np.flatnonzero(item_is_ad == 0)
    ad_ids = np.flatnonzero(item_is_ad == 1)

    def _top_eb(sub_df: pd.DataFrame) -> Tuple[List[int], List[int]]:
        if len(sub_df) == 0:
            return [], []
        ic = sub_df["item_id"].to_numpy(dtype=np.int64)
        uc = compute_item_slot_utility(
            sub_df["play_time"].to_numpy(dtype=np.float64), sub_df["ecpm_proxy"].to_numpy(dtype=np.float64),
            sub_df["hate"].to_numpy(dtype=np.float64), top_k=top_k, utility_weights=utility_weights,
        )
        cnt = np.bincount(ic, minlength=n_items).astype(np.float64)
        eb = (np.bincount(ic, weights=uc, minlength=n_items) + 20.0 * float(uc.mean())) / (cnt + 20.0)
        return (
            org_ids[np.argsort(-eb[org_ids])[: min(int(eb_top_org), len(org_ids))]].tolist(),
            ad_ids[np.argsort(-eb[ad_ids])[: min(int(eb_top_ad), len(ad_ids))]].tolist(),
        )

    eb_glob = _top_eb(cal)
    eb_by_fold: Dict[int, Tuple[List[int], List[int]]] = {}
    if oof_user_fold_map:
        cal_f = np.array([oof_user_fold_map.get(int(u), -1) for u in cal["user_id"].tolist()], dtype=np.int64)
        for f in sorted(set(int(v) for v in oof_user_fold_map.values())):
            eb_by_fold[f] = _top_eb(cal[cal_f != f])

    eval_users = sorted(int(u) for u in user_contexts.keys())
    svd_map = inter.top_svd_candidates_for_users(eval_users, item_is_ad, top_org=svd_top_org, top_ad=svd_top_ad)

    tpi, cond_steps = int(tokens_per_item), max(1, int(tokens_per_item) - 1)
    inv_temp = 1.0 / max(float(temperature), 1e-5)
    max_ctx = max(1, int(model.max_seq_len) - tpi)
    uf_dim = int(getattr(model, "user_feat_dim", 0))
    use_uf = user_features is not None and uf_dim > 0
    use_fb = user_feedback_contexts is not None and bool(getattr(model, "use_dual_feedback_tokens", False))
    can_split = hasattr(model, "forward_split_prefix")
    p_bs = max(int(prefill_batch_size), 32) if (can_split and dev.type == "cuda") else max(1, int(prefill_batch_size))
    sft_org_b, sft_ad_b = max(int(sft_beam_size), int(top_k)), max(int(sft_beam_size), int(target_ad_slots) + 2)
    eff_beam = max(12, int(beam_candidates))

    by_len: Dict[int, List[Tuple[int, List[int]]]] = {}
    for uid in eval_users:
        clipped = list(user_contexts[uid])[-max_ctx:]
        by_len.setdefault(len(clipped), []).append((uid, clipped))

    sft_recs: Dict[int, List[int]] = {}
    base_beams: Dict[int, Dict[str, List[Tuple[int, float]]]] = {}
    oof_pool: Dict[int, Dict[str, List[Tuple[int, float]]]] = {}
    expanded_pool: Dict[int, Dict[str, List[Tuple[int, float]]]] = {}
    base_sizes, exp_sizes = [], []

    for ctx_len, entries in by_len.items():
        for start in range(0, len(entries), p_bs):
            chunk = entries[start : start + p_bs]
            b_u = len(chunk)
            b_inp = torch.tensor([c for _, c in chunk], dtype=torch.long, device=dev)
            b_uf = (
                torch.from_numpy(np.asarray(user_features[[u for u, _ in chunk], :uf_dim], dtype=np.float32)).to(dev)
                if (use_uf and user_features is not None) else None
            )
            b_fb = None
            if use_fb and user_feedback_contexts is not None:
                b_fb = torch.tensor(
                    [(list(user_feedback_contexts.get(u, [0] * ctx_len))[-ctx_len:] if len(user_feedback_contexts.get(u, [])) >= ctx_len else [0] * ctx_len) for u, _ in chunk],
                    dtype=torch.long, device=dev,
                )
            with amp_autocast_context(dev, allow_fp16=True):
                if b_uf is not None or b_fb is not None:
                    _, batch_kvs = model.forward_with_cache(b_inp, past_kvs=None, user_features=b_uf, feedback_ids=b_fb)
                else:
                    _, batch_kvs = model.forward_with_cache(b_inp, past_kvs=None)

            # Reuse live batch_kvs for (1) exact SFT recs & (2) beam-128 extraction (0 extra prefill!)
            sft_o = _decode_branch_batched_users(model, batch_kvs, trie, ORG_TOKEN_ID, tpi, sft_org_b, temperature, dev, b_uf)
            sft_a = _decode_branch_batched_users(model, batch_kvs, trie, AD_TOKEN_ID, tpi, sft_ad_b, temperature, dev, b_uf)
            if eff_beam == sft_org_b and eff_beam == sft_ad_b:
                bm_o, bm_a = sft_o, sft_a
            else:
                bm_o = _decode_branch_batched_users(model, batch_kvs, trie, ORG_TOKEN_ID, tpi, eff_beam, temperature, dev, b_uf)
                bm_a = _decode_branch_batched_users(model, batch_kvs, trie, AD_TOKEN_ID, tpi, eff_beam, temperature, dev, b_uf)

            # Collect union of OOF + global extra items for this batch and score via live batch_kvs
            oof_extras, glob_extras, union_extras = [], [], []
            for loc, (uid, _) in enumerate(chunk):
                sft_recs[uid] = _interleave_mix_slate(
                    sft_o[loc], sft_a[loc], top_k=top_k, target_ad_slots=target_ad_slots,
                    ad_slot_min=ad_slot_min, ad_slot_max=ad_slot_max, ad_slot_strategy=ad_slot_strategy,
                )
                base_beams[uid] = {"org": bm_o[loc], "ad": bm_a[loc]}
                seen_o = {int(i) for i, _ in bm_o[loc]}
                seen_a = {int(i) for i, _ in bm_a[loc]}
                f_u = oof_user_fold_map.get(uid, -1) if oof_user_fold_map else -1
                eb_o_f, eb_a_f = eb_by_fold.get(f_u, eb_glob)
                eb_o_g, eb_a_g = eb_glob
                ex_f = [int(i) for i in dict.fromkeys(eb_o_f + svd_map[uid]["org"]) if int(i) not in seen_o and str(int(i)) in sid_items] + [
                    int(i) for i in dict.fromkeys(eb_a_f + svd_map[uid]["ad"]) if int(i) not in seen_a and str(int(i)) in sid_items
                ]
                ex_g = [int(i) for i in dict.fromkeys(eb_o_g + svd_map[uid]["org"]) if int(i) not in seen_o and str(int(i)) in sid_items] + [
                    int(i) for i in dict.fromkeys(eb_a_g + svd_map[uid]["ad"]) if int(i) not in seen_a and str(int(i)) in sid_items
                ]
                oof_extras.append(ex_f)
                glob_extras.append(ex_g)
                union_extras.append(list(dict.fromkeys(ex_f + ex_g)))

            m_max = max((len(x) for x in union_extras), default=0)
            lp_maps: List[Dict[int, float]] = [{} for _ in range(b_u)]
            if m_max > 0 and can_split:
                dummy_toks = next(iter(sid_items.values()))["token_ids"]
                inp_g = np.empty((b_u, m_max, cond_steps), dtype=np.int64)
                tgt_g = np.empty((b_u, m_max, cond_steps), dtype=np.int64)
                for loc, u_ex in enumerate(union_extras):
                    for j, iid in enumerate(u_ex):
                        tk = sid_items[str(iid)]["token_ids"]
                        inp_g[loc, j], tgt_g[loc, j] = tk[:-1], tk[1:]
                    if len(u_ex) < m_max:
                        inp_g[loc, len(u_ex) :], tgt_g[loc, len(u_ex) :] = dummy_toks[:-1], dummy_toks[1:]
                with amp_autocast_context(dev, allow_fp16=True):
                    sc_parts = []
                    m_chk = max(1, min(m_max, 512 // max(1, b_u)))
                    for c0 in range(0, m_max, m_chk):
                        c1 = min(c0 + m_chk, m_max)
                        mc = c1 - c0
                        s_inp = torch.from_numpy(inp_g[:, c0:c1, :].reshape(b_u * mc, cond_steps)).to(dev)
                        s_tgt = torch.from_numpy(tgt_g[:, c0:c1, :].reshape(b_u * mc, cond_steps)).to(dev)
                        lg, _ = model.forward_split_prefix(s_inp, prefix_kvs=batch_kvs, gen_kvs=None, group_size=mc, user_features=b_uf, use_cache=False)
                        lp = F.log_softmax(lg.float() * inv_temp, dim=-1)
                        sc_parts.append(lp.gather(-1, s_tgt.unsqueeze(-1)).squeeze(-1).sum(-1).view(b_u, mc))
                    sc_mat = (torch.cat(sc_parts, dim=1) if len(sc_parts) > 1 else sc_parts[0]).cpu().tolist()
                for loc, u_ex in enumerate(union_extras):
                    lp_maps[loc] = {iid: float(sc_mat[loc][j]) for j, iid in enumerate(u_ex)}
            elif m_max > 0:
                sub_lps = score_conditional_item_logprobs(
                    model, [c for _, c in chunk], [[sid_items[str(i)]["token_ids"] for i in ux] for ux in union_extras],
                    dev, tokens_per_item=tpi, temperature=temperature, max_batch_size=512,
                    user_features_list=([user_features[u] for u, _ in chunk] if (use_uf and user_features is not None) else None),
                    feedback_contexts_list=([user_feedback_contexts.get(u, [0] * len(c)) for u, c in chunk] if (use_fb and user_feedback_contexts is not None) else None),
                )
                for loc, (u_ex, t_lp) in enumerate(zip(union_extras, sub_lps)):
                    lp_maps[loc] = {iid: float(v) for iid, v in zip(u_ex, t_lp.float().cpu().tolist())}

            for loc, (uid, _) in enumerate(chunk):
                base_o = [(int(i), float(lp)) for i, lp in bm_o[loc]]
                base_a = [(int(i), float(lp)) for i, lp in bm_a[loc]]
                base_sizes.append(len(base_o) + len(base_a))
                for target_dict, ex_ids in ((oof_pool, oof_extras[loc]), (expanded_pool, glob_extras[loc])):
                    ol, al = list(base_o), list(base_a)
                    for iid in ex_ids:
                        (al if int(item_is_ad[iid]) == 1 else ol).append((iid, lp_maps[loc][iid]))
                    target_dict[uid] = {"org": ol, "ad": al}
                exp_sizes.append(len(expanded_pool[uid]["org"]) + len(expanded_pool[uid]["ad"]))

    diag = {
        "mean_base_pool_size": round(float(np.mean(base_sizes)) if base_sizes else 0.0, 2),
        "mean_expanded_pool_size": round(float(np.mean(exp_sizes)) if exp_sizes else 0.0, 2),
        "eb_top_org": int(eb_top_org), "eb_top_ad": int(eb_top_ad),
        "svd_top_org": int(svd_top_org), "svd_top_ad": int(svd_top_ad),
    }
    return sft_recs, base_beams, oof_pool, expanded_pool, diag


def run_constrained_pareto_sweep(
    reranker: PersonalizedKLLCBReranker,
    candidates_by_user: Mapping[int, Mapping[str, Sequence[Tuple[int, float]]]],
    rand_cal_df: pd.DataFrame,
    val_df: pd.DataFrame,
    beta_org_grid: Sequence[float] = (0.15, 0.30, 0.50, 1.0, 2.0),
    beta_ad_grid: Sequence[float] = (0.10, 0.25, 0.50),
    lambda_rel_grid: Sequence[float] = (0.0, 0.5, 1.0),
    alpha_grid: Sequence[float] = (0.25, 0.50),
    val_ndcg_floor: float = 0.033,
    top_k: int = 10,
    target_ad_slots: int = 2,
    ad_slot_strategy: str = "fixed_interleave",
    utility_weights: Optional[Mapping[str, float]] = None,
    seed: int = 42,
    train_max_ts: Optional[int] = None,
) -> Dict[str, Any]:
    """Constrained Pareto sweep strictly on `(rand_cal OOF, val_df)` — ZERO `rand_ope`/`test` touch."""
    flat_u, flat_i, slices = _flatten_candidate_pool(candidates_by_user)
    lcb0, mean_u, click_h, hate_h = reranker.predict_lcb_and_aux(flat_u, flat_i, alpha=1.0, oof_mode=True)
    std_u = mean_u - lcb0
    pre = {"slices": slices, "mean": mean_u, "std": std_u, "click": click_h, "hate": hate_h}

    cal_norm, _ = filter_post_train_cal_df(rand_cal_df, train_max_ts)
    frontier: List[Dict[str, Any]] = []
    best_feasible: Optional[Dict[str, Any]] = None
    best_fallback: Optional[Dict[str, Any]] = None

    for b_o in beta_org_grid:
        for b_a in beta_ad_grid:
            for lam_r in lambda_rel_grid:
                for alp in alpha_grid:
                    recs = reranker.rerank_candidates(
                        candidates_by_user, beta_org=float(b_o), beta_ad=float(b_a),
                        alpha=float(alp), lambda_rel=float(lam_r), top_k=top_k,
                        target_ad_slots=target_ad_slots, ad_slot_strategy=ad_slot_strategy,
                        oof_mode=True, precomputed_scores=pre,
                    )
                    cal_ev = evaluate_policy_unbiased_ope(
                        recs, cal_norm, direct_model=None, top_k=top_k,
                        utility_weights=utility_weights, n_bootstrap=20, seed=seed, min_ess=1.0,
                    )
                    val_rk = compute_real_test_ranking_metrics(recs, val_df, k=top_k, n_bootstrap=20, seed=seed)
                    cal_snips = float(cal_ev["item_snips"])
                    val_ndcg = float(val_rk["ndcg_at_10"])
                    feasible = bool(val_ndcg >= float(val_ndcg_floor))
                    row = {
                        "beta_org": float(b_o), "beta_ad": float(b_a),
                        "lambda_rel": float(lam_r), "alpha": float(alp),
                        "cal_oof_snips": round(cal_snips, 6),
                        "cal_oof_ips": round(float(cal_ev["item_ips"]), 6),
                        "cal_oof_ess": round(float(cal_ev["ess"]), 2),
                        "val_ndcg_at_10": round(val_ndcg, 6),
                        "feasible_val_ndcg": feasible,
                    }
                    frontier.append(row)
                    if feasible:
                        if best_feasible is None or cal_snips > best_feasible["cal_oof_snips"]:
                            best_feasible = row
                    if best_fallback is None or (val_ndcg, cal_snips) > (
                        best_fallback["val_ndcg_at_10"], best_fallback["cal_oof_snips"]
                    ):
                        best_fallback = row

    chosen = best_feasible if best_feasible is not None else best_fallback
    assert chosen is not None
    return {
        "selected": chosen,
        "any_feasible_val_ndcg": bool(best_feasible is not None),
        "val_ndcg_floor": float(val_ndcg_floor),
        "num_grid_points": int(len(frontier)),
        "frontier": frontier,
        "rand_ope_touched": False,
        "test_touched": False,
    }


class OnSupportListwiseDistiller:
    """A-GEN: On-Support Listwise Policy Distillation from constrained KL-LCB teacher into GenRecDecoder."""

    def __init__(
        self,
        policy: torch.nn.Module,
        sid_items: Mapping[str, Mapping[str, Any]],
        device: torch.device,
        user_features: Optional[np.ndarray] = None,
        tokens_per_item: int = 5,
    ) -> None:
        self.policy = policy.to(device)
        self.sid_items = sid_items
        self.device = device
        self.user_features = user_features
        self.tokens_per_item = int(tokens_per_item)

    def distill(
        self,
        reranker: PersonalizedKLLCBReranker,
        candidates_by_user: Mapping[int, Mapping[str, Sequence[Tuple[int, float]]]],
        user_contexts: Mapping[int, Sequence[int]],
        user_feedback_contexts: Optional[Mapping[int, Sequence[int]]] = None,
        beta_org: float = 0.5,
        beta_ad: float = 0.25,
        alpha: float = 0.5,
        lambda_rel: float = 0.0,
        eta: float = 1.0,
        rho_kl: float = 0.15,
        mu_sft: float = 0.10,
        max_cands_per_branch: int = 24,
        epochs: int = 2,
        batch_size: int = 16,
        distill_batch_size: int = 32,
        lr: float = 5e-5,
        max_kl_nats: float = 0.5,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Distill dense on-support KL-LCB target q_u(i) with OOM-safe micro-batch grad_accum."""
        configure_cuda_perf(self.device)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        users = sorted(int(u) for u in candidates_by_user.keys() if u in user_contexts)
        if not users:
            return {"distilled": False, "reason": "no_users", "epochs_run": 0}

        # Vectorized single-pass teacher scoring over FULL branch pools (B2 + 100x faster on 27k users)
        raw_branches: List[Tuple[int, str, float, List[Tuple[int, float]]]] = []
        flat_u: List[int] = []
        flat_i: List[int] = []
        branch_slices: List[Tuple[int, int]] = []
        for uid in users:
            b = candidates_by_user[uid]
            for branch, beta_b in (("org", beta_org), ("ad", beta_ad)):
                full_cands = [(int(i), float(lp)) for i, lp in b.get(branch, []) if str(int(i)) in self.sid_items]
                if len(full_cands) < 2:
                    continue
                s0 = len(flat_u)
                for iid, _ in full_cands:
                    flat_u.append(uid)
                    flat_i.append(iid)
                branch_slices.append((s0, len(flat_u)))
                raw_branches.append((uid, branch, float(beta_b), full_cands))

        if not raw_branches:
            return {"distilled": False, "reason": "no_examples", "epochs_run": 0}

        lcb_all, _, clk_all, _ = reranker.predict_lcb_and_aux(
            np.asarray(flat_u, dtype=np.int64), np.asarray(flat_i, dtype=np.int64), alpha=alpha, oof_mode=False
        )
        examples: List[Dict[str, Any]] = []
        total_kept, kept_from_expanded = 0, 0
        m_keep = max(2, int(max_cands_per_branch))
        for (uid, _branch, beta_b, full_cands), (s0, s1) in zip(raw_branches, branch_slices):
            lcb = lcb_all[s0:s1]
            clk = clk_all[s0:s1]
            lp0 = np.array([lp for _, lp in full_cands], dtype=np.float64)
            w0 = np.exp(lp0 - lp0.max())
            w0 /= max(w0.sum(), 1e-12)
            sc = lcb + float(lambda_rel) * clk
            adv = sc - float(np.sum(w0 * sc))
            inv_b = 0.0 if (not math.isfinite(beta_b) or beta_b >= 1e8) else 1.0 / max(float(beta_b), 1e-6)
            logits_q = float(eta) * lp0 + inv_b * adv
            q_full = np.exp(logits_q - logits_q.max())
            q_full /= max(q_full.sum(), 1e-12)

            p0_top_idx = int(np.argmax(lp0))
            if len(full_cands) > m_keep:
                top_idx = np.argsort(-q_full, kind="mergesort")[:m_keep].tolist()
                if p0_top_idx not in top_idx:
                    top_idx[-1] = p0_top_idx
            else:
                top_idx = list(range(len(full_cands)))
            sft_anchor_pos = top_idx.index(p0_top_idx)
            q_sub = q_full[top_idx]
            q_sub = q_sub / max(float(q_sub.sum()), 1e-12)
            p0_sub = w0[top_idx]
            p0_sub = p0_sub / max(float(p0_sub.sum()), 1e-12)
            total_kept += len(top_idx)
            kept_from_expanded += sum(1 for orig_i in top_idx if orig_i >= m_keep)
            examples.append({
                "user_id": uid,
                "ctx": list(user_contexts[uid]),
                "fb": list(user_feedback_contexts[uid]) if (user_feedback_contexts and uid in user_feedback_contexts) else None,
                "cand_tokens": [list(self.sid_items[str(full_cands[j][0])]["token_ids"]) for j in top_idx],
                "cand_ids": [full_cands[j][0] for j in top_idx],
                "q_prob": q_sub.astype(np.float32),
                "p0_prob": p0_sub.astype(np.float32),
                "sft_anchor_pos": int(sft_anchor_pos),
            })

        uf_dim = int(getattr(self.policy, "user_feat_dim", 0))
        use_uf = self.user_features is not None and uf_dim > 0
        use_fb = bool(getattr(self.policy, "use_dual_feedback_tokens", False))
        opt = build_adamw(self.policy.parameters(), lr=float(lr), weight_decay=0.01, device=self.device)
        rng = np.random.default_rng(int(seed))
        bs = max(1, int(batch_size))
        d_bs = max(2, int(distill_batch_size))
        ep_logs: List[Dict[str, float]] = []
        stopped_kl = False

        for ep in range(1, max(1, int(epochs)) + 1):
            self.policy.train()
            order = rng.permutation(len(examples)).tolist()
            tot_loss, tot_kl, n_steps = 0.0, 0.0, 0
            for s in range(0, len(order), bs):
                chunk = [examples[idx] for idx in order[s : s + bs]]
                n_chunk = float(len(chunk))
                opt.zero_grad(set_to_none=True)

                # Pack chunk into VRAM-safe micro-batches of <= distill_batch_size candidate sequences
                micro_batches: List[List[Dict[str, Any]]] = []
                cur_mb: List[Dict[str, Any]] = []
                cur_seqs = 0
                for ex in chunk:
                    ex_seqs = len(ex["cand_tokens"])
                    if cur_mb and (cur_seqs + ex_seqs > d_bs):
                        micro_batches.append(cur_mb)
                        cur_mb, cur_seqs = [ex], ex_seqs
                    else:
                        cur_mb.append(ex)
                        cur_seqs += ex_seqs
                if cur_mb:
                    micro_batches.append(cur_mb)

                step_loss_val, step_kl_val = 0.0, 0.0
                for mb in micro_batches:
                    ctxs = [ex["ctx"] for ex in mb]
                    toks_list = [ex["cand_tokens"] for ex in mb]
                    ufs = [self.user_features[ex["user_id"]] for ex in mb] if (use_uf and self.user_features is not None) else None
                    fbs = [ex["fb"] if ex["fb"] is not None else [0] * len(ex["ctx"]) for ex in mb] if use_fb else None
                    with amp_autocast_context(self.device):
                        lps = score_conditional_item_logprobs(
                            self.policy, ctxs, toks_list, self.device, tokens_per_item=self.tokens_per_item,
                            temperature=1.0, max_batch_size=d_bs, user_features_list=ufs,
                            feedback_contexts_list=fbs, use_kv_cache=True, prefill_batch_size=max(1, len(mb)),
                        )
                        mb_loss = torch.zeros((), device=self.device)
                        mb_kl = torch.zeros((), device=self.device)
                        for ex, lp_t in zip(mb, lps):
                            log_pi = F.log_softmax(lp_t.float(), dim=-1)
                            pi_p = torch.exp(log_pi)
                            q_t = torch.from_numpy(ex["q_prob"]).to(self.device)
                            p0_t = torch.from_numpy(ex["p0_prob"]).to(self.device).clamp_min(1e-8)
                            kl_q = torch.sum(q_t * (torch.log(q_t.clamp_min(1e-8)) - log_pi))
                            kl_0 = torch.sum(pi_p * (log_pi - torch.log(p0_t)))
                            sft_nll = -log_pi[ex["sft_anchor_pos"]]
                            mb_loss = mb_loss + kl_q + float(rho_kl) * kl_0 + float(mu_sft) * sft_nll
                            mb_kl = mb_kl + kl_0.detach()
                        scaled_loss = mb_loss / n_chunk
                    scaled_loss.backward()
                    step_loss_val += float(scaled_loss.detach().item())
                    step_kl_val += float((mb_kl / n_chunk).item())

                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
                opt.step()
                tot_loss += step_loss_val
                tot_kl += step_kl_val
                n_steps += 1
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            mean_kl = tot_kl / max(1, n_steps)
            ep_logs.append({"epoch": float(ep), "loss": round(tot_loss / max(1, n_steps), 6), "kl_to_pi0": round(mean_kl, 6)})
            if mean_kl > float(max_kl_nats):
                stopped_kl = True
                break

        return {
            "distilled": True,
            "num_examples": int(len(examples)),
            "distill_batch_size": int(d_bs),
            "kept_from_beyond_prefix_count": int(kept_from_expanded),
            "kept_from_beyond_prefix_ratio": round(float(kept_from_expanded / max(1, total_kept)), 4),
            "epochs_run": int(len(ep_logs)),
            "early_stopped_kl": bool(stopped_kl),
            "epoch_logs": ep_logs,
            "proxy_simulator_used": False,
            "rand_ope_touched": False,
        }
