"""v1.5 Track A++: Two-Stage Orthogonal Residual KL-LCB & Strong-Teacher A-GEN+ Distillation.

Implements the dual-council v1.5 consensus (Gemini 4 Neon High + Gemini 4 Carbon):
1. `ResidualKLLCBReranker`:
   - Stage 1: Strictly OOF item-only main effect `A_v13_oof(i)` using nested 50/50 split-bagged
     item EB + HistGBDT (zero `tr_idx` in-sample EB leakage; zero `user_eb`).
   - Stage 2: Pure orthogonal `u x i` residual `Delta_A_pers_oof(u,i)` fitted ONLY on OOF residual
     `(r - A_v13_oof(i))` with fold-local bootstrap sub-ensembles for 0.0-leakage OOF uncertainty.
   - Combined score: `A_v13_LCB(i) + gamma * Delta_A_pers_LCB(u,i) - lambda_h * hate_hat(i)`.
2. Soft off-beam `log_pi0` floor + fine-grained constrained Pareto sweep on `(rand_cal OOF, val_df)`
   over `gamma in {0, 0.25, 0.5, 0.75, 1.0}`, `beta_org in {0.25..1.0}`, `beta_ad in {0.15, 0.25, 0.40}`
   (forbidding `0.05` Dirac spikes!), with `val_ndcg >= 0.0315`.
3. `AGENPlusDistiller`: Strong-teacher 8:2 ORG/AD weighted, 4-epoch Cosine LR, full-Trie
   token-level forward-KL distillation with `distill_batch_size=32` and Prefix KV-Cache.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from eval_ope.unbiased_ope import (
    DEFAULT_UTILITY_WEIGHTS,
    _compute_fold_eb_tables,
    compute_effective_sample_size,
    compute_item_slot_utility,
    compute_real_test_ranking_metrics,
    evaluate_policy_unbiased_ope,
    prepare_ope_eval_context,
)
from models.genrec.trie import _interleave_mix_slate, _select_ad_positions, select_ad_positions_batch_fatigue
from models.utils import amp_autocast_context, build_adamw, build_grad_scaler, configure_cuda_perf, get_cuda_amp_dtype
from posttrain.v14_personalized import (
    TrainOnlyInteractionFeaturizer,
    _fit_dual_tower_bilinear,
    _flatten_candidate_pool,
    _within_user_kendall_gain,
    filter_post_train_cal_df,
    score_conditional_item_logprobs,
)


def _compute_item_only_eb_and_se(
    i_ids: np.ndarray,
    y_mat: np.ndarray,
    util: np.ndarray,
    num_items: int,
    eb_prior: float = 20.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute item-only EB utility mean, analytical SE, and item EB hate strictly on a fold."""
    p = max(1.0, float(eb_prior))
    g_u = float(util.mean()) if len(util) > 0 else 0.0
    g_var = float(np.var(util)) if len(util) > 0 else 1.0
    g_h = float(y_mat[:, 2].mean()) if len(y_mat) > 0 else 0.0

    cnt = np.bincount(i_ids, minlength=num_items).astype(np.float64)
    s_u = np.bincount(i_ids, weights=util, minlength=num_items)
    s_u2 = np.bincount(i_ids, weights=util * util, minlength=num_items)
    s_h = np.bincount(i_ids, weights=y_mat[:, 2], minlength=num_items)

    denom = cnt + p
    mu = (s_u + p * g_u) / denom
    # Shrunk variance & analytical standard error s_i / sqrt(n_i + m_0)
    emp_var = np.maximum((s_u2 + p * (g_var + g_u * g_u)) / denom - mu * mu, 1e-4)
    se = np.sqrt(emp_var / denom)
    hate_eb = (s_h + p * g_h) / denom
    return mu.astype(np.float64), se.astype(np.float64), hate_eb.astype(np.float64)


class ResidualKLLCBReranker:
    """Two-stage orthogonal residual KL-LCB reranker with zero in-sample EB/user_eb leakage."""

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
        max_iter_stage1: int = 45,
        max_iter_stage2: int = 35,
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
        self.max_iter_stage1 = int(max_iter_stage1)
        self.max_iter_stage2 = int(max_iter_stage2)
        self.eb_prior = float(eb_prior)
        self.bilinear_dim = max(2, int(bilinear_dim))
        self.seed = int(seed)

        i_act = np.flatnonzero(self.item_features.std(axis=0) > 1e-8)
        self.active_i = i_act if i_act.size > 0 else np.array([0], dtype=np.int64)

        # User-centered train_df embeddings so E_u[u_c . i] == 0 identically for every item i (strict orthogonality)
        self._u_svd_c = (
            self.inter.user_svd - self.inter.user_svd.mean(axis=0, keepdims=True)
        ).astype(np.float32)
        self._u_cent_c = (
            self.inter.user_content_centroid - self.inter.user_content_centroid.mean(axis=0, keepdims=True)
        ).astype(np.float32)

        # Per-fold Stage 1 (item-only) & Stage 2 (pure orthogonal u x i residual) artifacts
        self.fold_s1_eb_mu: List[np.ndarray] = []
        self.fold_s1_eb_se: List[np.ndarray] = []
        self.fold_s1_hate: List[np.ndarray] = []
        self.fold_s1_item_eb: List[np.ndarray] = []
        self.fold_s1_models: List[List[Any]] = []
        self.fold_s2_bilinear: List[np.ndarray] = []
        self.fold_s2_models: List[List[Any]] = []
        self.fold_s2_item_offsets: List[np.ndarray] = []  # (n_boot, num_items) per-item de-meaning offsets
        self.oof_user_fold_map: Dict[int, int] = {}
        self.p0_residual_gate: Dict[str, Any] = {}
        self.provenance: Dict[str, Any] = {}

    def _featurize_stage1_item(self, i_ids: np.ndarray, item_eb_tbl: np.ndarray) -> np.ndarray:
        """Pure item-only features (zero user_eb or u x i leakage)."""
        return np.concatenate([
            self.item_features[i_ids][:, self.active_i],
            self.item_is_ad[i_ids].astype(np.float32)[:, None],
            item_eb_tbl[i_ids],
        ], axis=1)

    def _bilinear_score(self, u_ids: np.ndarray, i_ids: np.ndarray, w_mat: np.ndarray) -> np.ndarray:
        du, di = w_mat.shape
        return np.sum((self._u_svd_c[u_ids, :du] @ w_mat) * self.inter.item_svd[i_ids, :di], axis=1, dtype=np.float32)

    def _featurize_stage2_ui(
        self, u_ids: np.ndarray, i_ids: np.ndarray, w_bi: np.ndarray
    ) -> np.ndarray:
        """Pure orthogonal `u x i` residual features (ZERO rand_cal item_eb/user_eb, ZERO item main effects!)."""
        u = np.clip(np.asarray(u_ids, dtype=np.int64), 0, self.inter.num_users - 1)
        i = np.clip(np.asarray(i_ids, dtype=np.int64), 0, self.inter.num_items - 1)
        ui = self.inter.featurize_pairs(u, i)  # (N, 8) strictly train_df
        # Replace raw dot/cos with user-centered versions so item-level mean across users == 0
        svd_dot_c = np.sum(self._u_svd_c[u] * self.inter.item_svd[i], axis=1, dtype=np.float32)
        cent_cos_c = np.sum(self._u_cent_c[u] * self.inter.item_norm[i], axis=1, dtype=np.float32)
        b_sc = self._bilinear_score(u, i, w_bi)
        # Centered user-activity x centered affinity interactions (still zero-mean across users per item)
        u_act_c = ui[:, 5:8] - self.inter.user_train_stats.mean(axis=0, keepdims=True)
        return np.column_stack([
            svd_dot_c,
            cent_cos_c,
            b_sc,
            ui[:, 2],  # user-author click affinity (train_df only)
            ui[:, 3],  # user-author play affinity (train_df only)
            ui[:, 4],  # has_author_history (train_df only)
            svd_dot_c * u_act_c[:, 0],
            cent_cos_c * u_act_c[:, 1],
        ]).astype(np.float32)

    def _estimate_item_offsets(
        self,
        boot_models: Sequence[Any],
        w_bi: np.ndarray,
        num_users: int,
        num_items: int,
        rng: np.random.Generator,
        max_ref_users: int = 128,
    ) -> np.ndarray:
        """Compute per-item prediction mean E_{u in train_user_pop}[bm(u, i)] for exact orthogonality (0 label leak)."""
        n_b = len(boot_models)
        if num_users == 0 or num_items == 0:
            return np.zeros((n_b, num_items), dtype=np.float64)
        all_u = np.arange(int(num_users), dtype=np.int64)
        u_ref = all_u if len(all_u) <= max_ref_users else np.sort(rng.choice(all_u, size=max_ref_users, replace=False))
        n_u = len(u_ref)
        u_grid = np.repeat(u_ref, num_items)
        i_grid = np.tile(np.arange(num_items, dtype=np.int64), n_u)
        x_grid = self._featurize_stage2_ui(u_grid, i_grid, w_bi)
        offsets = np.zeros((n_b, num_items), dtype=np.float64)
        for b_i, bm in enumerate(boot_models):
            preds = bm.predict(x_grid).reshape(n_u, num_items)
            offsets[b_i] = preds.mean(axis=0)
        return offsets

    def fit(
        self,
        rand_cal_df: pd.DataFrame,
        train_max_ts: Optional[int] = None,
        source_split: str = "rand_cal",
        min_delta_r2: float = 0.002,
        n_bootstrap: int = 100,
    ) -> Dict[str, Any]:
        """Two-stage nested OOF fit strictly on post-train `rand_cal` (0 in-sample EB / user_eb leak)."""
        from sklearn.ensemble import HistGradientBoostingRegressor

        df, post_applied = filter_post_train_cal_df(rand_cal_df, train_max_ts)
        if len(df) == 0:
            raise ValueError("Cannot fit ResidualKLLCBReranker on empty rand_cal DataFrame.")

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

        # Strictly user-disjoint K-fold split
        uniq_u = np.sort(np.unique(u_ids))
        rng = np.random.default_rng(self.seed)
        perm_u = rng.permutation(uniq_u)
        eff_k = max(2, min(self.n_folds, len(uniq_u)))
        self.oof_user_fold_map = {int(u): int(idx % eff_k) for idx, u in enumerate(perm_u.tolist())}
        row_folds = np.array([self.oof_user_fold_map[int(u)] for u in u_ids.tolist()], dtype=np.int64)

        num_users, num_items = int(self.user_features.shape[0]), int(self.item_features.shape[0])
        eff_leaf = max(2, min(20, max(2, len(df) // (eff_k * 5))))
        eff_bdim = min(self.bilinear_dim, int(self.inter.user_svd.shape[1]), int(self.inter.item_svd.shape[1]))

        self.fold_s1_eb_mu, self.fold_s1_eb_se, self.fold_s1_hate = [], [], []
        self.fold_s1_item_eb, self.fold_s1_models = [], []
        self.fold_s2_bilinear, self.fold_s2_models, self.fold_s2_item_offsets = [], [], []
        oof_s1 = np.zeros(len(df), dtype=np.float64)
        oof_s2 = np.zeros(len(df), dtype=np.float64)

        for f in range(eff_k):
            va_idx = np.flatnonzero(row_folds == f)
            tr_idx = np.flatnonzero(row_folds != f)
            if tr_idx.size < 9 or va_idx.size == 0:
                tr_idx = np.arange(len(df))
                va_idx = np.arange(len(df))

            # Stage 1 outer-fold tables strictly on tr_idx (used ONLY for va_idx / inference, NEVER for tr_idx!)
            eb_mu, eb_se, hate_eb = _compute_item_only_eb_and_se(
                i_ids[tr_idx], y_mat[tr_idx], util[tr_idx], num_items=num_items, eb_prior=self.eb_prior
            )
            full_tr_ieb, _ = _compute_fold_eb_tables(
                u_ids[tr_idx], i_ids[tr_idx], y_mat[tr_idx], util[tr_idx],
                num_users=num_users, num_items=num_items, eb_prior=self.eb_prior,
            )

            # Nested 3-way user-disjoint inner split (b0, b1, b2) inside tr_idx:
            # For every row r in b_j, BOTH s1_tr_oof[r] AND x_tr_s2[r] depend STRICTLY on (b_p, b_q) != b_j!
            f_rng = np.random.default_rng(self.seed + 131 * f)
            tr_u_uniq = np.sort(np.unique(u_ids[tr_idx]))
            if len(tr_u_uniq) >= 3:
                u_perm = f_rng.permutation(tr_u_uniq)
                u_bag = {int(u): int(idx % 3) for idx, u in enumerate(u_perm.tolist())}
                tr_inner_f = np.array([u_bag[int(u)] for u in u_ids[tr_idx].tolist()], dtype=np.int64)
            else:
                tr_inner_f = f_rng.permutation(len(tr_idx)) % 3
            bags = [tr_idx[tr_inner_f == j] for j in range(3)]
            iebs = [
                _compute_fold_eb_tables(u_ids[b], i_ids[b], y_mat[b], util[b], num_users, num_items, self.eb_prior)[0]
                for b in bags
            ]
            eb_mus_bag = [
                _compute_item_only_eb_and_se(i_ids[b], y_mat[b], util[b], num_items=num_items, eb_prior=self.eb_prior)[0]
                for b in bags
            ]

            s1_inner_models: List[Any] = []
            w_bi_inner: List[np.ndarray] = []
            s1_tr_oof = np.empty(len(tr_idx), dtype=np.float64)
            x_tr_s2 = np.empty((len(tr_idx), 8), dtype=np.float32)

            for j in range(3):
                p, q = (j + 1) % 3, (j + 2) % 3
                other_j = np.concatenate([bags[p], bags[q]])
                eb_mu_other, _, _ = _compute_item_only_eb_and_se(
                    i_ids[other_j], y_mat[other_j], util[other_j], num_items=num_items, eb_prior=self.eb_prior
                )
                # Fit Stage-1 tree on (b_q, ieb_p) -> 0 in-sample EB leak AND 0 rows from b_j!
                reg_pq = HistGradientBoostingRegressor(
                    max_iter=self.max_iter_stage1, max_depth=4, min_samples_leaf=eff_leaf,
                    l2_regularization=1.0, learning_rate=0.06, random_state=self.seed + 37 * f + j,
                ).fit(self._featurize_stage1_item(i_ids[bags[q]], iebs[p]), util[bags[q]])
                s1_inner_models.append(reg_pq)

                # Fit bilinear residual strictly on (b_q, util[b_q] - eb_mu_p[b_q]) -> 0 rows from b_j!
                w_bi_j = _fit_dual_tower_bilinear(
                    self._u_svd_c[u_ids[bags[q]], :eff_bdim],
                    self.inter.item_svd[i_ids[bags[q]], :eff_bdim],
                    util[bags[q]] - eb_mus_bag[p][i_ids[bags[q]]], ridge=30.0,
                )
                w_bi_inner.append(w_bi_j)

                mask_j = tr_inner_f == j
                bj = bags[j]
                s1_tr_oof[mask_j] = (
                    0.5 * eb_mu_other[i_ids[bj]]
                    + 0.5 * reg_pq.predict(self._featurize_stage1_item(i_ids[bj], iebs[p]))
                )
                x_tr_s2[mask_j] = self._featurize_stage2_ui(u_ids[bj], i_ids[bj], w_bi_j)

            res_target_tr = util[tr_idx] - s1_tr_oof
            w_bi_fold = np.mean(w_bi_inner, axis=0).astype(np.float32)

            s2_boot: List[Any] = []
            for b_i in range(self.n_boot_per_fold):
                sel = np.arange(len(tr_idx)) if b_i == 0 else f_rng.choice(len(tr_idx), size=len(tr_idx), replace=True)
                reg_s2 = HistGradientBoostingRegressor(
                    max_iter=self.max_iter_stage2, max_depth=3, min_samples_leaf=max(eff_leaf, 12),
                    l2_regularization=4.0, learning_rate=0.05, random_state=self.seed + 503 * f + 11 * b_i,
                ).fit(x_tr_s2[sel], res_target_tr[sel])
                s2_boot.append(reg_s2)

            item_offsets = self._estimate_item_offsets(s2_boot, w_bi_fold, num_users, num_items, f_rng)

            self.fold_s1_eb_mu.append(eb_mu)
            self.fold_s1_eb_se.append(eb_se)
            self.fold_s1_hate.append(hate_eb)
            self.fold_s1_item_eb.append(full_tr_ieb)
            self.fold_s1_models.append(s1_inner_models)
            self.fold_s2_bilinear.append(w_bi_fold)
            self.fold_s2_models.append(s2_boot)
            self.fold_s2_item_offsets.append(item_offsets)

            s1_va, _, s2_va, _, _ = self._eval_fold_components(u_ids[va_idx], i_ids[va_idx], f)
            oof_s1[va_idx] = s1_va
            oof_s2[va_idx] = s2_va

        var_u = float(np.var(util))
        mse_s1 = float(np.mean((util - oof_s1) ** 2))
        mse_comb = float(np.mean((util - (oof_s1 + oof_s2)) ** 2))
        r2_s1 = float(1.0 - mse_s1 / max(var_u, 1e-12))
        r2_comb = float(1.0 - mse_comb / max(var_u, 1e-12))
        delta_r2 = r2_comb - r2_s1
        # Residual R^2 directly on (util - oof_s1)
        res_true = util - oof_s1
        res_r2 = float(1.0 - np.mean((res_true - oof_s2) ** 2) / max(float(np.var(res_true)), 1e-12))
        tau_info = _within_user_kendall_gain(u_ids, util, oof_s1 + oof_s2, oof_s1, n_bootstrap=n_bootstrap, seed=self.seed)

        # Between-item variance share of oof_s2 (orthogonality diagnostic: should stay near 0 on pure-item data)
        tot_s2_var = float(np.var(oof_s2))
        if tot_s2_var > 1e-12:
            cnt_i = np.bincount(i_ids, minlength=num_items).astype(np.float64)
            sum_i = np.bincount(i_ids, weights=oof_s2, minlength=num_items)
            mean_i = np.divide(sum_i, np.maximum(cnt_i, 1.0))
            between_var = float(np.var(mean_i[i_ids]))
            between_item_var_share = float(between_var / tot_s2_var)
        else:
            between_item_var_share = 0.0

        p0_passed = bool((delta_r2 >= float(min_delta_r2)) or (tau_info["delta_tau_ci_95"][0] > 0.0))
        self.p0_residual_gate = {
            "user_disjoint_folds": int(eff_k),
            "oof_r2_stage1_item_only": round(r2_s1, 6),
            "oof_r2_stage1_plus_residual": round(r2_comb, 6),
            "delta_r2": round(delta_r2, 6),
            "residual_target_r2": round(res_r2, 6),
            "s2_between_item_var_share": round(between_item_var_share, 6),
            "within_user_kendall": tau_info,
            "min_delta_r2": float(min_delta_r2),
            "residual_signal_passed": p0_passed,
            "recommended_fallback_gamma0": not p0_passed,
        }
        src_low = str(source_split).lower()
        self.provenance = {
            "method": "v15_two_stage_orthogonal_residual_kl_lcb",
            "source_split": str(source_split),
            "num_fit_rows": int(len(df)),
            "user_disjoint_folds": int(eff_k),
            "post_train_filter_applied": bool(post_applied),
            "user_eb_excluded": True,
            "proxy_simulator_used": False,
            "rand_ope_touched": bool("rand_ope" in src_low),
            "test_touched": bool("test" in src_low),
            "p0_residual_gate": self.p0_residual_gate,
        }
        return self.provenance

    def _eval_fold_components(
        self, u_arr: np.ndarray, i_arr: np.ndarray, f: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ieb = self.fold_s1_item_eb[f]
        x1 = self._featurize_stage1_item(i_arr, ieb)
        p_eb = self.fold_s1_eb_mu[f][i_arr]
        s1_preds = np.stack([m.predict(x1) for m in self.fold_s1_models[f]], axis=0)
        s1_mu = 0.5 * p_eb + 0.5 * s1_preds.mean(axis=0)
        s1_se = np.sqrt(self.fold_s1_eb_se[f][i_arr] ** 2 + s1_preds.var(axis=0))
        hate_i = self.fold_s1_hate[f][i_arr]

        x2 = self._featurize_stage2_ui(u_arr, i_arr, self.fold_s2_bilinear[f])
        item_offs = self.fold_s2_item_offsets[f]  # (n_boot, num_items)
        b_preds = np.stack(
            [bm.predict(x2) - item_offs[b_i, i_arr] for b_i, bm in enumerate(self.fold_s2_models[f])],
            axis=0,
        )
        s2_mu = b_preds.mean(axis=0)
        s2_std = b_preds.std(axis=0)
        return s1_mu, s1_se, s2_mu, s2_std, hate_i

    def predict_decomposed(
        self, user_ids: np.ndarray, item_ids: np.ndarray, oof_mode: bool = False
    ) -> Dict[str, np.ndarray]:
        """Return pure OOF (when oof_mode=True) or ensemble Stage-1 & Stage-2 mean/std & hate."""
        u_arr = np.asarray(user_ids, dtype=np.int64)
        i_arr = np.asarray(item_ids, dtype=np.int64)
        n = len(u_arr)
        if n == 0:
            z = np.zeros(0, dtype=np.float64)
            return {"s1_mu": z, "s1_std": z, "s2_mu": z, "s2_std": z, "hate": z}

        k = len(self.fold_s1_models)
        if oof_mode and self.oof_user_fold_map:
            s1_mu, s1_std = np.empty(n), np.empty(n)
            s2_mu, s2_std = np.empty(n), np.empty(n)
            hate = np.empty(n)
            uf = np.array([self.oof_user_fold_map.get(int(u), -1) for u in u_arr.tolist()], dtype=np.int64)
            for f in range(k):
                mf = uf == f
                if not np.any(mf):
                    continue
                a, b, c, d, h = self._eval_fold_components(u_arr[mf], i_arr[mf], f)
                s1_mu[mf], s1_std[mf], s2_mu[mf], s2_std[mf], hate[mf] = a, b, c, d, h
            unseen = uf < 0
            if np.any(unseen):
                comps = [self._eval_fold_components(u_arr[unseen], i_arr[unseen], f) for f in range(k)]
                s1_mu[unseen] = np.mean([x[0] for x in comps], axis=0)
                s1_std[unseen] = np.sqrt(np.mean([x[1] ** 2 for x in comps], axis=0) + np.var([x[0] for x in comps], axis=0))
                s2_mu[unseen] = np.mean([x[2] for x in comps], axis=0)
                s2_std[unseen] = np.sqrt(np.mean([x[3] ** 2 for x in comps], axis=0) + np.var([x[2] for x in comps], axis=0))
                hate[unseen] = np.mean([x[4] for x in comps], axis=0)
            return {"s1_mu": s1_mu, "s1_std": s1_std, "s2_mu": s2_mu, "s2_std": s2_std, "hate": hate}

        comps = [self._eval_fold_components(u_arr, i_arr, f) for f in range(k)]
        s1_mu = np.mean([x[0] for x in comps], axis=0)
        s1_std = np.sqrt(np.mean([x[1] ** 2 for x in comps], axis=0) + np.var([x[0] for x in comps], axis=0))
        s2_mu = np.mean([x[2] for x in comps], axis=0)
        s2_std = np.sqrt(np.mean([x[3] ** 2 for x in comps], axis=0) + np.var([x[2] for x in comps], axis=0))
        hate = np.mean([x[4] for x in comps], axis=0)
        return {"s1_mu": s1_mu, "s1_std": s1_std, "s2_mu": s2_mu, "s2_std": s2_std, "hate": hate}

    def predict_combined_lcb(
        self,
        user_ids: np.ndarray,
        item_ids: np.ndarray,
        gamma: float = 0.5,
        alpha_item: float = 0.5,
        alpha_res: float = 0.5,
        lambda_hate: float = 0.0,
        oof_mode: bool = False,
        precomputed: Optional[Dict[str, np.ndarray]] = None,
    ) -> np.ndarray:
        d = precomputed if precomputed is not None else self.predict_decomposed(user_ids, item_ids, oof_mode=oof_mode)
        a_v13 = d["s1_mu"] - float(alpha_item) * d["s1_std"]
        a_res = d["s2_mu"] - float(alpha_res) * d["s2_std"]
        return a_v13 + float(gamma) * a_res - float(lambda_hate) * d["hate"]

    def rerank_candidates(
        self,
        candidates_by_user: Mapping[int, Mapping[str, Sequence[Tuple[int, float]]]],
        gamma: float = 0.5,
        beta_org: float = 0.45,
        beta_ad: float = 0.25,
        alpha_item: float = 0.5,
        alpha_res: float = 0.5,
        lambda_hate: float = 0.0,
        offbeam_delta_max: float = 4.0,
        top_k: Optional[int] = None,
        target_ad_slots: int = 2,
        ad_slot_min: int = 1,
        ad_slot_max: int = 2,
        ad_slot_strategy: str = "fixed_interleave",
        oof_mode: bool = False,
        precomputed: Optional[Dict[str, Any]] = None,
    ) -> Dict[int, List[int]]:
        """Closed-form residual KL-LCB rerank with soft off-beam log_pi0 floor & AdRatio==0.200."""
        k = int(top_k or self.top_k)
        if precomputed is None:
            flat_u, flat_i, slices = _flatten_candidate_pool(candidates_by_user)
            dec = self.predict_decomposed(flat_u, flat_i, oof_mode=oof_mode)
        else:
            slices = precomputed["slices"]
            dec = precomputed["dec"]

        comb = self.predict_combined_lcb(
            np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64),
            gamma=gamma, alpha_item=alpha_item, alpha_res=alpha_res,
            lambda_hate=lambda_hate, precomputed=dec,
        )
        inv_bo = 0.0 if (not math.isfinite(beta_org) or beta_org >= 1e8) else 1.0 / max(float(beta_org), 1e-6)
        inv_ba = 0.0 if (not math.isfinite(beta_ad) or beta_ad >= 1e8) else 1.0 / max(float(beta_ad), 1e-6)
        dmax = float(offbeam_delta_max)

        def _score_branch(cands: Sequence[Tuple[int, float]], sc: np.ndarray, inv_b: float) -> List[Tuple[int, float]]:
            if not cands:
                return []
            lp0 = np.asarray([float(lp) for _, lp in cands], dtype=np.float64)
            if dmax > 0.0 and len(lp0) > 4:
                q25 = float(np.quantile(lp0, 0.25))
                lp0 = np.maximum(lp0, q25 - dmax)
            w0 = np.exp(lp0 - lp0.max())
            w0 /= max(w0.sum(), 1e-12)
            adv = sc - float(np.sum(w0 * sc))
            ns = lp0 + inv_b * adv
            order = np.argsort(-ns, kind="mergesort")
            return [(int(cands[j][0]), float(ns[j])) for j in order.tolist()]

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


def run_v15_residual_pareto_sweep(
    reranker: ResidualKLLCBReranker,
    candidates_by_user: Mapping[int, Mapping[str, Sequence[Tuple[int, float]]]],
    rand_cal_df: pd.DataFrame,
    val_df: pd.DataFrame,
    gamma_grid: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
    beta_org_grid: Sequence[float] = (0.25, 0.35, 0.45, 0.55, 0.70, 1.0),
    beta_ad_grid: Sequence[float] = (0.15, 0.25, 0.40),
    alpha_item: float = 0.5,
    alpha_res: float = 0.5,
    offbeam_delta_max: float = 4.0,
    val_ndcg_floor: float = 0.0315,
    top_k: int = 10,
    target_ad_slots: int = 2,
    ad_slot_strategy: str = "fixed_interleave",
    utility_weights: Optional[Mapping[str, float]] = None,
    seed: int = 42,
    train_max_ts: Optional[int] = None,
) -> Dict[str, Any]:
    """Fine-grained Pareto sweep strictly on `(rand_cal OOF, val_df)` — forbids `beta_ad < 0.10` Dirac spikes."""
    if any(float(b) < 0.10 for b in beta_ad_grid):
        raise ValueError(f"v1.5 forbids beta_ad < 0.10 Dirac spikes; got beta_ad_grid={list(beta_ad_grid)}")

    flat_u, flat_i, slices = _flatten_candidate_pool(candidates_by_user)
    dec = reranker.predict_decomposed(flat_u, flat_i, oof_mode=True)
    pre = {"slices": slices, "dec": dec}
    cal_norm, _ = filter_post_train_cal_df(rand_cal_df, train_max_ts)
    uids = list(candidates_by_user.keys())
    cal_ctx = prepare_ope_eval_context(
        cal_norm, uids, direct_model=None, top_k=top_k, utility_weights=utility_weights
    )
    click_col = "click" if "click" in val_df.columns else "is_click"
    pos_val = val_df[val_df[click_col] > 0] if (val_df is not None and len(val_df) > 0) else pd.DataFrame()
    val_gt: Dict[int, set[int]] = pos_val.groupby("user_id")["item_id"].apply(set).to_dict() if len(pos_val) > 0 else {}

    # Vectorized pre-pack fast path when all users have >= (top_k - n_ads) org & >= n_ads ad candidates
    k = int(top_k)
    n_u = len(uids)
    n_ad_t = min(max(1, min(2, int(target_ad_slots))), k)
    n_org_t = max(0, k - n_ad_t)
    can_vec = (
        n_u > 0 and n_ad_t > 0 and n_org_t > 0
        and all(len(candidates_by_user[u].get("org", [])) >= n_org_t and len(candidates_by_user[u].get("ad", [])) >= n_ad_t for u in uids)
    )
    if can_vec:
        a_v13_flat = dec["s1_mu"] - float(alpha_item) * dec["s1_std"]
        a_res_flat = dec["s2_mu"] - float(alpha_res) * dec["s2_std"]
        dmax = float(offbeam_delta_max)

        def _pack_branch(b_key: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            lens = [len(candidates_by_user[u].get(b_key, [])) for u in uids]
            m_max = max(lens)
            iids = np.zeros((n_u, m_max), dtype=np.int64)
            valid = np.zeros((n_u, m_max), dtype=np.bool_)
            lp0_m = np.full((n_u, m_max), -1e30, dtype=np.float64)
            w0_m = np.zeros((n_u, m_max), dtype=np.float64)
            s1_m = np.zeros((n_u, m_max), dtype=np.float64)
            s2_m = np.zeros((n_u, m_max), dtype=np.float64)
            for r_i, u in enumerate(uids):
                cands = candidates_by_user[u].get(b_key, [])
                m_i = len(cands)
                s0, s1, s2 = slices[int(u)]
                sl = slice(s0, s1) if b_key == "org" else slice(s1, s2)
                iids[r_i, :m_i] = [int(c[0]) for c in cands]
                valid[r_i, :m_i] = True
                lp = np.asarray([float(c[1]) for c in cands], dtype=np.float64)
                if dmax > 0.0 and m_i > 4:
                    lp = np.maximum(lp, float(np.quantile(lp, 0.25)) - dmax)
                lp0_m[r_i, :m_i] = lp
                w = np.exp(lp - lp.max())
                w0_m[r_i, :m_i] = w / max(w.sum(), 1e-12)
                s1_m[r_i, :m_i] = a_v13_flat[sl]
                s2_m[r_i, :m_i] = a_res_flat[sl]
            return iids, valid, lp0_m, w0_m, s1_m, s2_m

        o_iid, o_val, o_lp0, o_w0, o_s1, o_s2 = _pack_branch("org")
        a_iid, a_val, a_lp0, a_w0, a_s1, a_s2 = _pack_branch("ad")
        uid_arr = np.asarray(uids, dtype=np.int64)
        u_row_map = {int(u): r_i for r_i, u in enumerate(uids)}
        val_u_rows = [(u_row_map[int(u)], gt, sum(1.0 / math.log2(p + 2.0) for p in range(min(len(gt), k)))) for u, gt in sorted(val_gt.items()) if int(u) in u_row_map and gt]
        dcg_weights = np.array([1.0 / math.log2(p + 2.0) for p in range(k)], dtype=np.float64)
        fixed_ad_pos = None if ad_slot_strategy == "fatigue_aware" else _select_ad_positions(k, n_ad_t, ad_slot_strategy=ad_slot_strategy)
        rows_ar = np.arange(n_u)[:, None]

    frontier: List[Dict[str, Any]] = []
    best_feasible: Optional[Dict[str, Any]] = None
    best_fallback: Optional[Dict[str, Any]] = None

    for gam in gamma_grid:
        if can_vec:
            o_comb = o_s1 + float(gam) * o_s2
            o_adv = o_comb - np.sum(o_w0 * o_comb, axis=1, keepdims=True)
            a_comb = a_s1 + float(gam) * a_s2
            a_adv = a_comb - np.sum(a_w0 * a_comb, axis=1, keepdims=True)
        for b_o in beta_org_grid:
            inv_bo = 0.0 if (not math.isfinite(float(b_o)) or float(b_o) >= 1e8) else 1.0 / max(float(b_o), 1e-6)
            if can_vec:
                o_ns = np.where(o_val, o_lp0 + inv_bo * o_adv, -1e30)
                if o_ns.shape[1] > 2 * n_org_t:
                    o_part = np.argpartition(-o_ns, n_org_t, axis=1)[:, :n_org_t]
                    o_ps = o_ns[rows_ar, o_part]
                    o_ord = np.argsort(-o_ps, axis=1, kind="mergesort")
                    o_top_idx = o_part[rows_ar, o_ord]
                else:
                    o_top_idx = np.argsort(-o_ns, axis=1, kind="mergesort")[:, :n_org_t]
                o_top_ids = o_iid[rows_ar, o_top_idx]
                o_top_sc = o_ns[rows_ar, o_top_idx]
            for b_a in beta_ad_grid:
                if can_vec:
                    inv_ba = 0.0 if (not math.isfinite(float(b_a)) or float(b_a) >= 1e8) else 1.0 / max(float(b_a), 1e-6)
                    a_ns = np.where(a_val, a_lp0 + inv_ba * a_adv, -1e30)
                    a_top_idx = np.argsort(-a_ns, axis=1, kind="mergesort")[:, :n_ad_t]
                    a_top_ids = a_iid[rows_ar, a_top_idx]
                    a_top_sc = a_ns[rows_ar, a_top_idx]

                    slates = np.empty((n_u, k), dtype=np.int64)
                    if fixed_ad_pos is not None:
                        oi, ai = 0, 0
                        for s_p in range(k):
                            if s_p in fixed_ad_pos and ai < n_ad_t:
                                slates[:, s_p] = a_top_ids[:, ai]; ai += 1
                            else:
                                slates[:, s_p] = o_top_ids[:, oi]; oi += 1
                    else:
                        best_l, layouts = select_ad_positions_batch_fatigue(o_top_sc, a_top_sc, k, n_ad_t)
                        for l_idx, lay in enumerate(layouts):
                            m_l = best_l == l_idx
                            if not np.any(m_l):
                                continue
                            ad_s = set(lay)
                            oi, ai = 0, 0
                            for s_p in range(k):
                                if s_p in ad_s and ai < n_ad_t:
                                    slates[m_l, s_p] = a_top_ids[m_l, ai]; ai += 1
                                else:
                                    slates[m_l, s_p] = o_top_ids[m_l, oi]; oi += 1

                    # Exact vectorized OPE point estimate on cal_ctx (0 DataFrame copy, 0 bootstrap!)
                    s_keys = np.sort(((uid_arr[:, None] << 32) | (slates & 0xFFFFFFFF)).ravel())
                    pos = np.searchsorted(s_keys, cal_ctx.ui_keys)
                    in_b = pos < s_keys.size
                    hit = in_b & (s_keys[np.where(in_b, pos, 0)] == cal_ctx.ui_keys)
                    w = np.where(hit, (1.0 / float(k)) / cal_ctx.props, 0.0)
                    w_sum = float(w.sum())
                    cal_ips = float(np.mean(w * cal_ctx.slot_utils)) if len(w) > 0 else 0.0
                    cal_snips = float(np.sum(w * cal_ctx.slot_utils) / w_sum) if w_sum > 1e-12 else 0.0
                    cal_ess = compute_effective_sample_size(w)

                    if val_u_rows:
                        nd_sum = 0.0
                        for r_i, gt, idcg in val_u_rows:
                            sl_r = slates[r_i]
                            dcg = 0.0
                            for p_i in range(k):
                                if int(sl_r[p_i]) in gt:
                                    dcg += float(dcg_weights[p_i])
                            nd_sum += (dcg / idcg) if idcg > 0.0 else 0.0
                        val_ndcg = nd_sum / float(len(val_u_rows))
                    else:
                        val_ndcg = 0.0
                else:
                    recs = reranker.rerank_candidates(
                        candidates_by_user, gamma=float(gam), beta_org=float(b_o), beta_ad=float(b_a),
                        alpha_item=alpha_item, alpha_res=alpha_res, offbeam_delta_max=offbeam_delta_max,
                        top_k=top_k, target_ad_slots=target_ad_slots, ad_slot_strategy=ad_slot_strategy,
                        oof_mode=True, precomputed=pre,
                    )
                    cal_ev = evaluate_policy_unbiased_ope(
                        recs, cal_norm, direct_model=None, top_k=top_k,
                        utility_weights=utility_weights, n_bootstrap=20, seed=seed, min_ess=1.0,
                        ope_ctx=cal_ctx, fast_point_only=True,
                    )
                    val_rk = compute_real_test_ranking_metrics(recs, val_df, k=top_k, n_bootstrap=20, seed=seed, gt_by_user=val_gt, fast_point_only=True)
                    cal_snips = float(cal_ev["item_snips"])
                    cal_ips = float(cal_ev["item_ips"])
                    cal_ess = float(cal_ev["ess"])
                    val_ndcg = float(val_rk["ndcg_at_10"])

                feasible = bool(val_ndcg >= float(val_ndcg_floor))
                row = {
                    "gamma": float(gam), "beta_org": float(b_o), "beta_ad": float(b_a),
                    "cal_oof_snips": round(cal_snips, 6),
                    "cal_oof_ips": round(cal_ips, 6),
                    "cal_oof_ess": round(cal_ess, 2),
                    "val_ndcg_at_10": round(val_ndcg, 6),
                    "feasible_val_ndcg": feasible,
                }
                frontier.append(row)
                if feasible and (best_feasible is None or cal_snips > best_feasible["cal_oof_snips"]):
                    best_feasible = row
                if best_fallback is None or (val_ndcg, cal_snips) > (
                    best_fallback["val_ndcg_at_10"], best_fallback["cal_oof_snips"]
                ):
                    best_fallback = row

    chosen = best_feasible if best_feasible is not None else best_fallback
    assert chosen is not None
    return {
        "selected": chosen,
        "fallback_to_v13_item_only": bool(float(chosen["gamma"]) == 0.0),
        "any_feasible_val_ndcg": bool(best_feasible is not None),
        "val_ndcg_floor": float(val_ndcg_floor),
        "num_grid_points": int(len(frontier)),
        "frontier": frontier,
        "rand_ope_touched": False,
        "test_touched": False,
    }


def _compute_anchor_token_forward_kl(
    policy: torch.nn.Module,
    ref_policy: torch.nn.Module,
    ctxs: Sequence[Sequence[int]],
    anchor_toks: Sequence[Sequence[int]],
    device: torch.device,
    tokens_per_item: int = 5,
    user_features_list: Optional[Sequence[Any]] = None,
    feedback_contexts_list: Optional[Sequence[Sequence[int]]] = None,
) -> torch.Tensor:
    """Full-Trie token-level forward KL: mean_l KL(pi_0(. | h_u, t_{<l}) || pi_theta(. | h_u, t_{<l}))."""
    tpi = int(tokens_per_item)
    cond_steps = max(1, tpi - 1)
    max_ctx = max(1, int(policy.max_seq_len) - tpi)
    uf_dim = int(getattr(policy, "user_feat_dim", 0))
    use_uf = user_features_list is not None and uf_dim > 0
    use_fb = feedback_contexts_list is not None and bool(getattr(policy, "use_dual_feedback_tokens", False))

    buckets: Dict[int, List[int]] = {}
    clipped_ctxs: List[List[int]] = []
    for idx, c in enumerate(ctxs):
        cc = list(c)[-max_ctx:]
        clipped_ctxs.append(cc)
        buckets.setdefault(len(cc), []).append(idx)

    ordered_kls: List[Optional[torch.Tensor]] = [None] * len(ctxs)
    for ctx_len, idxs in buckets.items():
        b_inps = [clipped_ctxs[i] + [int(t) for t in anchor_toks[i]][:-1] for i in idxs]
        inp_t = torch.tensor(b_inps, dtype=torch.long, device=device)
        uf_t = (
            torch.from_numpy(np.stack([np.asarray(user_features_list[i], dtype=np.float32)[:uf_dim] for i in idxs], axis=0)).to(device)
            if (use_uf and user_features_list is not None)
            else None
        )
        fb_t = None
        if use_fb and feedback_contexts_list is not None:
            fb_rows = [
                (list(feedback_contexts_list[i])[-ctx_len:] if len(feedback_contexts_list[i]) >= ctx_len else [0] * ctx_len) + [0] * cond_steps
                for i in idxs
            ]
            fb_t = torch.tensor(fb_rows, dtype=torch.long, device=device)

        with torch.no_grad():
            if uf_t is not None:
                ref_logits, _ = ref_policy(inp_t, user_features=uf_t, feedback_ids=fb_t)
            elif fb_t is not None:
                ref_logits, _ = ref_policy(inp_t, feedback_ids=fb_t)
            else:
                ref_logits, _ = ref_policy(inp_t)
            ref_lp = F.log_softmax(ref_logits[:, ctx_len : ctx_len + cond_steps, :].float(), dim=-1)
            ref_p = torch.exp(ref_lp)

        if uf_t is not None:
            pol_logits, _ = policy(inp_t, user_features=uf_t, feedback_ids=fb_t)
        elif fb_t is not None:
            pol_logits, _ = policy(inp_t, feedback_ids=fb_t)
        else:
            pol_logits, _ = policy(inp_t)
        pol_lp = F.log_softmax(pol_logits[:, ctx_len : ctx_len + cond_steps, :].float(), dim=-1)
        kl = (ref_p * (ref_lp - pol_lp)).sum(dim=-1).mean(dim=-1)  # (B_bucket,)
        for pos, orig_idx in enumerate(idxs):
            ordered_kls[orig_idx] = kl[pos]

    return torch.stack([t for t in ordered_kls if t is not None], dim=0)


class AGENPlusDistiller:
    """v1.5 Strong-Teacher A-GEN+ Distiller: 8:2 ORG/AD weights, 4-ep Cosine LR & full-Trie token KL."""

    def __init__(
        self,
        policy: torch.nn.Module,
        ref_policy: torch.nn.Module,
        sid_items: Mapping[str, Mapping[str, Any]],
        device: torch.device,
        user_features: Optional[np.ndarray] = None,
        tokens_per_item: int = 5,
    ) -> None:
        self.policy = policy.to(device)
        self.ref_policy = ref_policy.to(device).eval()
        for p in self.ref_policy.parameters():
            p.requires_grad_(False)
        self.sid_items = sid_items
        self.device = device
        self.user_features = user_features
        self.tokens_per_item = int(tokens_per_item)

    @torch.no_grad()
    def _precompute_ref_anchor_logprobs(
        self,
        user_groups: Sequence[Dict[str, Any]],
        use_uf: bool,
        use_fb: bool,
        prefill_batch_size: int = 128,
    ) -> Optional[List[List[torch.Tensor]]]:
        """Precompute frozen ref_policy full-vocab log-probs at each user's ORG/AD anchor ONCE (FP16 CPU cache)."""
        vocab_size = int(getattr(self.ref_policy, "vocab_size", 1060))
        cond_steps = max(1, self.tokens_per_item - 1)
        total_anchors = sum(len(ug["branches"]) for ug in user_groups)
        est_bytes = total_anchors * cond_steps * vocab_size * 2
        if est_bytes > 2 * (1024**3):  # > 2 GiB safety cap
            return None

        self.ref_policy.eval()
        ctxs = [ug["ctx"] for ug in user_groups]
        anchor_toks_per_u = [[br["cand_tokens"][br["sft_anchor_pos"]] for br in ug["branches"]] for ug in user_groups]
        anchor_pos_per_u = [list(range(len(ug["branches"]))) for ug in user_groups]
        ufs = [self.user_features[ug["user_id"]] for ug in user_groups] if (use_uf and self.user_features is not None) else None
        fbs = [ug["fb"] if ug["fb"] is not None else [0] * len(ug["ctx"]) for ug in user_groups] if use_fb else None

        cached: List[List[torch.Tensor]] = []
        p_bs = max(1, int(prefill_batch_size))
        for start in range(0, len(user_groups), p_bs):
            end = min(start + p_bs, len(user_groups))
            with amp_autocast_context(self.device, allow_fp16=True):
                _, a_lps = score_conditional_item_logprobs(
                    self.ref_policy,
                    ctxs[start:end],
                    anchor_toks_per_u[start:end],
                    self.device,
                    tokens_per_item=self.tokens_per_item,
                    temperature=1.0,
                    max_batch_size=max(256, p_bs * 2),
                    user_features_list=ufs[start:end] if ufs is not None else None,
                    feedback_contexts_list=fbs[start:end] if fbs is not None else None,
                    use_kv_cache=True,
                    prefill_batch_size=p_bs,
                    anchor_positions=anchor_pos_per_u[start:end],
                    return_anchor_logprobs=True,
                )
            for slot in a_lps:
                cached.append([t.detach().to(device="cpu", dtype=torch.float16) for t in slot])
        return cached

    def distill(
        self,
        reranker: ResidualKLLCBReranker,
        candidates_by_user: Mapping[int, Mapping[str, Sequence[Tuple[int, float]]]],
        user_contexts: Mapping[int, Sequence[int]],
        user_feedback_contexts: Optional[Mapping[int, Sequence[int]]] = None,
        gamma: float = 0.5,
        beta_org: float = 0.45,
        beta_ad: float = 0.25,
        alpha_item: float = 0.5,
        alpha_res: float = 0.5,
        offbeam_delta_max: float = 4.0,
        w_org: float = 0.80,
        w_ad: float = 0.20,
        rho_tok_kl: float = 0.12,
        mu_sft: float = 0.12,
        max_cands_per_branch: int = 24,
        epochs: int = 4,
        batch_size: int = 32,
        distill_batch_size: int = 32,
        lr: float = 3e-5,
        min_lr: float = 3e-6,
        warmup_frac: float = 0.10,
        max_token_kl_nats: float = 1.50,
        seed: int = 42,
        precomputed_decomposed: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Distill strong teacher into GenRecDecoder with 8:2 ORG/AD weights & 4-ep full-Trie Token-KL."""
        torch.manual_seed(int(seed))
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
        configure_cuda_perf(self.device)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        eff_beta_ad = max(float(beta_ad), 0.15)  # Hard guard against Dirac AD spikes
        users = sorted(int(u) for u in candidates_by_user.keys() if u in user_contexts)
        if not users:
            return {"distilled": False, "reason": "no_users", "epochs_run": 0}

        raw_branches: List[Tuple[int, str, float, List[Tuple[int, float]]]] = []
        flat_u, flat_i, branch_slices = [], [], []
        for uid in users:
            b = candidates_by_user[uid]
            for branch, beta_b in (("org", float(beta_org)), ("ad", eff_beta_ad)):
                full_cands = [(int(i), float(lp)) for i, lp in b.get(branch, []) if str(int(i)) in self.sid_items]
                if len(full_cands) < 2:
                    continue
                s0 = len(flat_u)
                for iid, _ in full_cands:
                    flat_u.append(uid)
                    flat_i.append(iid)
                branch_slices.append((s0, len(flat_u)))
                raw_branches.append((uid, branch, beta_b, full_cands))

        if not raw_branches:
            return {"distilled": False, "reason": "no_examples", "epochs_run": 0}

        if precomputed_decomposed is not None and "slices" in precomputed_decomposed and "dec" in precomputed_decomposed:
            p_slices = precomputed_decomposed["slices"]
            p_lcb = reranker.predict_combined_lcb(
                np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64),
                gamma=gamma, alpha_item=alpha_item, alpha_res=alpha_res,
                precomputed=precomputed_decomposed["dec"],
            )
            parts_lcb = []
            aligned = True
            for uid, branch, _, full_cands in raw_branches:
                if uid not in p_slices:
                    aligned = False
                    break
                s0_p, s1_p, s2_p = p_slices[uid]
                seg = p_lcb[s0_p:s1_p] if branch == "org" else p_lcb[s1_p:s2_p]
                if len(seg) != len(full_cands):
                    aligned = False
                    break
                parts_lcb.append(seg)
            lcb_all = np.concatenate(parts_lcb, axis=0) if (aligned and parts_lcb) else reranker.predict_combined_lcb(
                np.asarray(flat_u, dtype=np.int64), np.asarray(flat_i, dtype=np.int64),
                gamma=gamma, alpha_item=alpha_item, alpha_res=alpha_res, oof_mode=False,
            )
        else:
            lcb_all = reranker.predict_combined_lcb(
                np.asarray(flat_u, dtype=np.int64), np.asarray(flat_i, dtype=np.int64),
                gamma=gamma, alpha_item=alpha_item, alpha_res=alpha_res, oof_mode=False,
            )
        m_keep = max(2, int(max_cands_per_branch))
        dmax = float(offbeam_delta_max)
        # Normalize 8:2 branch weights so mean weight over balanced ORG+AD pairs equals 1.0
        w_sum = max(float(w_org) + float(w_ad), 1e-6)
        norm_w_org = 2.0 * float(w_org) / w_sum
        norm_w_ad = 2.0 * float(w_ad) / w_sum

        examples: List[Dict[str, Any]] = []
        total_kept, kept_beyond = 0, 0
        for (uid, branch, beta_b, full_cands), (s0, s1) in zip(raw_branches, branch_slices):
            lcb = lcb_all[s0:s1]
            lp0 = np.array([lp for _, lp in full_cands], dtype=np.float64)
            if dmax > 0.0 and len(lp0) > 4:
                lp0 = np.maximum(lp0, float(np.quantile(lp0, 0.25)) - dmax)
            w0 = np.exp(lp0 - lp0.max())
            w0 /= max(w0.sum(), 1e-12)
            adv = lcb - float(np.sum(w0 * lcb))
            inv_b = 0.0 if (not math.isfinite(beta_b) or beta_b >= 1e8) else 1.0 / max(beta_b, 1e-6)
            logits_q = lp0 + inv_b * adv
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
            q_sub /= max(float(q_sub.sum()), 1e-12)
            total_kept += len(top_idx)
            kept_beyond += sum(1 for orig_i in top_idx if orig_i >= m_keep)
            examples.append({
                "user_id": uid, "branch": branch,
                "branch_weight": norm_w_org if branch == "org" else norm_w_ad,
                "ctx": list(user_contexts[uid]),
                "fb": list(user_feedback_contexts[uid]) if (user_feedback_contexts and uid in user_feedback_contexts) else None,
                "cand_tokens": [list(self.sid_items[str(full_cands[j][0])]["token_ids"]) for j in top_idx],
                "q_prob": q_sub.astype(np.float32),
                "sft_anchor_pos": int(sft_anchor_pos),
            })

        # Group branch examples by user_id so ORG + AD share 1 single prefix prefill & KV cache!
        by_user: Dict[int, Dict[str, Any]] = {}
        for ex in examples:
            uid = int(ex["user_id"])
            ug = by_user.get(uid)
            if ug is None:
                ug = {"user_id": uid, "ctx": ex["ctx"], "fb": ex["fb"], "branches": []}
                by_user[uid] = ug
            ug["branches"].append(ex)
        user_groups = [by_user[uid] for uid in sorted(by_user.keys())]

        uf_dim = int(getattr(self.policy, "user_feat_dim", 0))
        use_uf = self.user_features is not None and uf_dim > 0
        use_fb = bool(getattr(self.policy, "use_dual_feedback_tokens", False))
        can_split = hasattr(self.policy, "forward_split_prefix")
        opt = build_adamw(self.policy.parameters(), lr=float(lr), weight_decay=0.01, device=self.device)
        scaler = build_grad_scaler(self.device, allow_fp16=True)
        rng = np.random.default_rng(int(seed))
        bs = max(1, int(batch_size))
        d_bs = max(2, int(distill_batch_size))
        # Match optimizer step granularity (~bs branch examples == ~bs/2 users); pack true multi-user micro-batches
        users_per_step = max(1, (bs + 1) // 2)
        seq_budget = max(d_bs * 24, 512) if can_split else max(d_bs, 2 * m_keep)
        max_users_mb = max(1, min(users_per_step, d_bs)) if can_split else max(1, d_bs // max(1, m_keep))

        # Precompute frozen ref_policy full-vocab anchor log-probs ONCE (0 per-epoch ref_policy forward!)
        ref_cache = self._precompute_ref_anchor_logprobs(user_groups, use_uf=use_uf, use_fb=use_fb, prefill_batch_size=128)

        n_epochs = max(1, int(epochs))
        steps_per_ep = max(1, (len(user_groups) + users_per_step - 1) // users_per_step)
        total_steps = max(1, n_epochs * steps_per_ep)
        warmup_steps = max(1, int(round(total_steps * float(warmup_frac))))
        global_step = 0
        ep_logs: List[Dict[str, float]] = []
        stopped_kl = False
        use_cuda = self.device.type == "cuda"

        for ep in range(1, n_epochs + 1):
            self.policy.train()
            order = rng.permutation(len(user_groups)).tolist()
            tot_loss_t = torch.zeros((), dtype=torch.float32, device=self.device)
            tot_lkl_t = torch.zeros((), dtype=torch.float32, device=self.device)
            tot_tkl_t = torch.zeros((), dtype=torch.float32, device=self.device)
            n_steps = 0
            for s in range(0, len(order), users_per_step):
                global_step += 1
                if global_step <= warmup_steps:
                    cur_lr = float(lr) * (float(global_step) / float(warmup_steps))
                else:
                    prog = min(1.0, float(global_step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
                    cur_lr = float(min_lr) + 0.5 * (float(lr) - float(min_lr)) * (1.0 + math.cos(math.pi * prog))
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr

                chunk_idxs = order[s : s + users_per_step]
                n_chunk_branches = float(sum(len(user_groups[i]["branches"]) for i in chunk_idxs))
                opt.zero_grad(set_to_none=True)

                # Pack users into VRAM-safe multi-user micro-batches (fixes len(mb)==1 degeneracy!)
                micro_batches: List[List[int]] = []
                cur_mb: List[int] = []
                cur_seqs = 0
                for u_pos in chunk_idxs:
                    u_seqs = sum(len(br["cand_tokens"]) for br in user_groups[u_pos]["branches"])
                    if cur_mb and (len(cur_mb) >= max_users_mb or cur_seqs + u_seqs > seq_budget):
                        micro_batches.append(cur_mb)
                        cur_mb, cur_seqs = [u_pos], u_seqs
                    else:
                        cur_mb.append(u_pos)
                        cur_seqs += u_seqs
                if cur_mb:
                    micro_batches.append(cur_mb)

                for mb_idxs in micro_batches:
                    mb_ugs = [user_groups[i] for i in mb_idxs]
                    ctxs = [ug["ctx"] for ug in mb_ugs]
                    toks_list, anchor_pos_list, branch_spans = [], [], []
                    for ug in mb_ugs:
                        cat_toks, a_ps, spans = [], [], []
                        off = 0
                        for br in ug["branches"]:
                            m_b = len(br["cand_tokens"])
                            cat_toks.extend(br["cand_tokens"])
                            a_ps.append(off + int(br["sft_anchor_pos"]))
                            spans.append((off, off + m_b))
                            off += m_b
                        toks_list.append(cat_toks)
                        anchor_pos_list.append(a_ps)
                        branch_spans.append(spans)
                    ufs = [self.user_features[ug["user_id"]] for ug in mb_ugs] if (use_uf and self.user_features is not None) else None
                    fbs = [ug["fb"] if ug["fb"] is not None else [0] * len(ug["ctx"]) for ug in mb_ugs] if use_fb else None

                    with amp_autocast_context(self.device, allow_fp16=True):
                        # Single shared-prefix pass returns BOTH candidate logprobs AND anchor full-vocab logprobs!
                        lps, pol_anchor_lps = score_conditional_item_logprobs(
                            self.policy, ctxs, toks_list, self.device, tokens_per_item=self.tokens_per_item,
                            temperature=1.0, max_batch_size=seq_budget, user_features_list=ufs,
                            feedback_contexts_list=fbs, use_kv_cache=True, prefill_batch_size=max(1, len(mb_ugs)),
                            anchor_positions=anchor_pos_list, return_anchor_logprobs=True,
                        )
                        mb_loss = torch.zeros((), dtype=torch.float32, device=self.device)
                        mb_lkl = torch.zeros((), dtype=torch.float32, device=self.device)
                        mb_tkl = torch.zeros((), dtype=torch.float32, device=self.device)
                        for loc, (u_pos, ug, lp_u, a_lps_u, spans) in enumerate(zip(mb_idxs, mb_ugs, lps, pol_anchor_lps, branch_spans)):
                            for b_i, (br, (s0_b, s1_b), pol_alp) in enumerate(zip(ug["branches"], spans, a_lps_u)):
                                w_b = float(br["branch_weight"])
                                log_pi = F.log_softmax(lp_u[s0_b:s1_b].float(), dim=-1)
                                q_t = torch.from_numpy(br["q_prob"]).to(self.device, non_blocking=use_cuda)
                                kl_q = torch.sum(q_t * (torch.log(q_t.clamp_min(1e-8)) - log_pi))
                                sft_nll = -log_pi[br["sft_anchor_pos"]]
                                if ref_cache is not None:
                                    ref_lp = ref_cache[u_pos][b_i].to(device=self.device, dtype=torch.float32, non_blocking=use_cuda)
                                    tkl_i = (torch.exp(ref_lp) * (ref_lp - pol_alp.float())).sum(dim=-1).mean()
                                else:
                                    tkl_i = _compute_anchor_token_forward_kl(
                                        self.policy, self.ref_policy, [ug["ctx"]], [br["cand_tokens"][br["sft_anchor_pos"]]],
                                        self.device, tokens_per_item=self.tokens_per_item,
                                        user_features_list=[ufs[loc]] if ufs is not None else None,
                                        feedback_contexts_list=[fbs[loc]] if fbs is not None else None,
                                    )[0]
                                mb_loss = mb_loss + w_b * (kl_q + float(rho_tok_kl) * tkl_i + float(mu_sft) * sft_nll)
                                mb_lkl = mb_lkl + kl_q.detach()
                                mb_tkl = mb_tkl + tkl_i.detach()
                        scaled = mb_loss / n_chunk_branches
                    scaler.scale(scaled).backward()
                    tot_loss_t += scaled.detach().float()
                    tot_lkl_t += (mb_lkl / n_chunk_branches).float()
                    tot_tkl_t += (mb_tkl / n_chunk_branches).float()

                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                n_steps += 1
            if use_cuda:
                torch.cuda.empty_cache()
            denom_s = float(max(1, n_steps))
            m_tkl = float((tot_tkl_t / denom_s).item())
            ep_logs.append({
                "epoch": float(ep), "lr": round(cur_lr, 8),
                "loss": round(float((tot_loss_t / denom_s).item()), 6),
                "list_kl": round(float((tot_lkl_t / denom_s).item()), 6),
                "token_forward_kl": round(m_tkl, 6),
            })
            if m_tkl > float(max_token_kl_nats):
                stopped_kl = True
                break

        return {
            "distilled": True, "method": "v15_agen_plus_token_fkl",
            "num_examples": int(len(examples)),
            "branch_weights": {"org": float(w_org), "ad": float(w_ad), "norm_org": round(norm_w_org, 4), "norm_ad": round(norm_w_ad, 4)},
            "beta_org": float(beta_org), "beta_ad_effective": float(eff_beta_ad),
            "distill_batch_size": int(d_bs),
            "kept_from_beyond_prefix_count": int(kept_beyond),
            "kept_from_beyond_prefix_ratio": round(float(kept_beyond / max(1, total_kept)), 4),
            "epochs_run": int(len(ep_logs)),
            "early_stopped_token_kl": bool(stopped_kl),
            "epoch_logs": ep_logs,
            "proxy_simulator_used": False, "rand_ope_touched": False,
        }
