"""Read-only Unbiased Off-Policy Evaluation (OPE) on KuaiRand `rand_ope` random exposure logs.

Strictly read-only and physically isolated from `eval_locked/` and all training pipelines.
Implements Item-Additive IPS (`item_ips`), SNIPS (`item_snips`), Clipped-SNIPS, and
Doubly-Robust (`item_dr`) estimators under the single-item random exposure assumption
(additive, position-independent item rewards — cannot resolve slate-internal ad position
effects). Provides user-clustered Bootstrap 95% CIs, paired cluster-Bootstrap policy
comparisons, Kish Effective Sample Size (ESS) gating, and held-out `test` NDCG@10 / Recall@10.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

DEFAULT_UTILITY_WEIGHTS: Dict[str, float] = {
    "watch_time": 1.0,
    "ecpm": 0.8,
    "hate_penalty": 4.0,
}

DirectRewardModel = Callable[[np.ndarray, np.ndarray], Dict[str, np.ndarray]]


def load_rand_ope_readonly(data_dir: str | Path) -> pd.DataFrame:
    """Load preprocessed `rand_ope_interactions.csv` strictly read-only and validate schema."""
    path = Path(data_dir) / "rand_ope_interactions.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Unbiased random exposure log not found: {path}. "
            "Run data/preprocess.py first to generate disjoint rand_ope_interactions.csv."
        )
    df = pd.read_csv(path)
    return _normalize_ope_dataframe(df)


def _normalize_ope_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Return a clean read-only copy normalizing column aliases (click/is_click, play_time, hate/is_hate)."""
    out = df.copy()
    if "click" not in out.columns and "is_click" in out.columns:
        out["click"] = out["is_click"]
    if "hate" not in out.columns and "is_hate" in out.columns:
        out["hate"] = out["is_hate"]
    if "play_time" not in out.columns:
        if "watch_time" in out.columns:
            out["play_time"] = out["watch_time"]
        elif "play_time_ms" in out.columns:
            out["play_time"] = out["play_time_ms"].astype(np.float64) / 1000.0
        else:
            out["play_time"] = 0.0
    if "ecpm_proxy" not in out.columns:
        out["ecpm_proxy"] = 0.0
    if "is_ad" not in out.columns:
        out["is_ad"] = 0

    required = ("user_id", "item_id", "click", "play_time", "hate", "propensity")
    missing = [c for c in required if c not in out.columns]
    if missing:
        raise ValueError(f"rand_ope DataFrame missing required columns: {missing}")

    if "is_rand" in out.columns and len(out) > 0:
        non_rand = int((out["is_rand"].to_numpy(dtype=np.int64) != 1).sum())
        if non_rand > 0:
            raise ValueError(
                f"rand_ope contains {non_rand} non-random rows (is_rand != 1); "
                "refusing to run biased evaluation as unbiased OPE."
            )
    return out


def compute_item_slot_utility(
    play_time: np.ndarray,
    ecpm_proxy: np.ndarray,
    hate: np.ndarray,
    top_k: int = 10,
    utility_weights: Optional[Mapping[str, float]] = None,
) -> np.ndarray:
    """Compute per-item slot contribution matching `eval_locked/user_simulator.py` slate utility scale.

    Summing over K items in a slate yields:
      w_watch * (sum(play_time) / 10) + w_ecpm * sum(ecpm_proxy) - w_hate * (mean(hate) * 10).
    """
    uw = utility_weights or DEFAULT_UTILITY_WEIGHTS
    w_watch = float(uw.get("watch_time", 1.0))
    w_ecpm = float(uw.get("ecpm", 0.8))
    w_hate = float(uw.get("hate_penalty", 4.0))
    k = max(1, int(top_k))
    return (
        w_watch * (np.asarray(play_time, dtype=np.float64) / 10.0)
        + w_ecpm * np.asarray(ecpm_proxy, dtype=np.float64)
        - w_hate * (np.asarray(hate, dtype=np.float64) * (10.0 / float(k)))
    )


def compute_effective_sample_size(weights: np.ndarray) -> float:
    """Compute Kish Effective Sample Size: (sum w)^2 / sum(w^2)."""
    w = np.asarray(weights, dtype=np.float64)
    w = w[np.isfinite(w) & (w > 0.0)]
    if w.size == 0:
        return 0.0
    denom = float(np.sum(w * w))
    if denom <= 0.0:
        return 0.0
    s = float(np.sum(w))
    return float((s * s) / denom)


def select_eval_users(
    user_pool: Sequence[int],
    max_users: Optional[int] = None,
    seed: int = 42,
) -> List[int]:
    """Deterministically random-sample evaluation users (never take sorted prefix [:N])."""
    unique_sorted = sorted({int(u) for u in user_pool})
    if max_users is None or int(max_users) <= 0 or len(unique_sorted) <= int(max_users):
        return unique_sorted
    rng = np.random.default_rng(int(seed))
    chosen = rng.choice(np.asarray(unique_sorted, dtype=np.int64), size=int(max_users), replace=False)
    return sorted(int(u) for u in chosen.tolist())


class IndependentDirectRewardModel:
    """Lightweight Ridge Direct Model fitted strictly on `rand_cal` (or `val`) for non-circular DR.

    Eliminates circularity by never reusing the proxy evaluation simulator or the LCB ensemble.
    """

    def __init__(
        self,
        weights: np.ndarray,
        feat_mean: np.ndarray,
        feat_std: np.ndarray,
        user_features: np.ndarray,
        item_features: np.ndarray,
        item_is_ad: np.ndarray,
        top_k: int = 10,
        utility_weights: Optional[Mapping[str, float]] = None,
        source_split: str = "rand_cal",
        num_fit_rows: int = 0,
    ) -> None:
        self.weights = np.asarray(weights, dtype=np.float64)  # (D+1, 4)
        self.feat_mean = np.asarray(feat_mean, dtype=np.float64)
        self.feat_std = np.asarray(feat_std, dtype=np.float64)
        self.user_features = np.ascontiguousarray(user_features, dtype=np.float64)
        self.item_features = np.ascontiguousarray(item_features, dtype=np.float64)
        self.item_is_ad = np.ascontiguousarray(item_is_ad, dtype=np.int64)
        self.top_k = max(1, int(top_k))
        self.utility_weights = dict(utility_weights or DEFAULT_UTILITY_WEIGHTS)
        src_low = str(source_split).lower()
        self.provenance: Dict[str, Any] = {
            "model_family": "ridge_linear_independent",
            "source_split": str(source_split),
            "num_fit_rows": int(num_fit_rows),
            "proxy_simulator_reused": False,
            "rand_ope_touched": bool("rand_ope" in src_low),
            "test_touched": bool("test" in src_low),
        }

    def _featurize(self, u_ids: np.ndarray, i_ids: np.ndarray) -> np.ndarray:
        uf = self.user_features[u_ids]
        itf = self.item_features[i_ids]
        is_ad = self.item_is_ad[i_ids].astype(np.float64)[:, None]
        raw = np.concatenate([uf, itf, is_ad], axis=1)
        normed = (raw - self.feat_mean) / self.feat_std
        return np.concatenate([normed, np.ones((len(u_ids), 1), dtype=np.float64)], axis=1)

    def __call__(self, user_ids: np.ndarray, item_ids: np.ndarray) -> Dict[str, np.ndarray]:
        u_arr = np.asarray(user_ids, dtype=np.int64)
        i_arr = np.asarray(item_ids, dtype=np.int64)
        if len(u_arr) == 0:
            z = np.zeros(0, dtype=np.float64)
            return {"click": z, "play_time": z, "hate": z, "ecpm_proxy": z, "utility": z}
        x = self._featurize(u_arr, i_arr)
        preds = x @ self.weights
        click = np.clip(preds[:, 0], 0.0, 1.0)
        play = np.clip(preds[:, 1], 0.0, 300.0)
        hate = np.clip(preds[:, 2], 0.0, 1.0)
        ecpm = np.clip(preds[:, 3], 0.0, 20.0) * self.item_is_ad[i_arr].astype(np.float64)
        util = compute_item_slot_utility(play, ecpm, hate, self.top_k, self.utility_weights)
        return {"click": click, "play_time": play, "hate": hate, "ecpm_proxy": ecpm, "utility": util}

def fit_independent_direct_model(
    cal_df: pd.DataFrame,
    user_features: np.ndarray,
    item_features: np.ndarray,
    item_is_ad: np.ndarray,
    top_k: int = 10,
    utility_weights: Optional[Mapping[str, float]] = None,
    ridge_alpha: float = 10.0,
    source_split: str = "rand_cal",
) -> IndependentDirectRewardModel:
    """Fit a non-circular Ridge DM strictly on an independent split (`rand_cal` or `val`)."""
    if len(cal_df) == 0:
        raise ValueError("Calibration DataFrame must be non-empty to fit independent DR direct model.")
    u_ids = cal_df["user_id"].to_numpy(dtype=np.int64)
    i_ids = cal_df["item_id"].to_numpy(dtype=np.int64)
    uf = np.asarray(user_features, dtype=np.float64)[u_ids]
    itf = np.asarray(item_features, dtype=np.float64)[i_ids]
    ad_col = np.asarray(item_is_ad, dtype=np.float64)[i_ids][:, None]
    raw = np.concatenate([uf, itf, ad_col], axis=1)
    feat_mean = raw.mean(axis=0, keepdims=True)
    feat_std = raw.std(axis=0, keepdims=True) + 1e-6
    x = np.concatenate([(raw - feat_mean) / feat_std, np.ones((len(u_ids), 1), dtype=np.float64)], axis=1)

    click_col = "click" if "click" in cal_df.columns else "is_click"
    hate_col = "hate" if "hate" in cal_df.columns else "is_hate"
    y = np.stack(
        [
            cal_df[click_col].to_numpy(dtype=np.float64),
            cal_df["play_time"].to_numpy(dtype=np.float64),
            cal_df[hate_col].to_numpy(dtype=np.float64),
            cal_df["ecpm_proxy"].to_numpy(dtype=np.float64) if "ecpm_proxy" in cal_df.columns else np.zeros(len(cal_df)),
        ],
        axis=1,
    )
    dim = x.shape[1]
    reg = float(ridge_alpha) * np.eye(dim, dtype=np.float64)
    reg[-1, -1] = 1e-6  # Do not regularize bias intercept
    weights = np.linalg.solve(x.T @ x + reg, x.T @ y)
    return IndependentDirectRewardModel(
        weights=weights, feat_mean=feat_mean, feat_std=feat_std,
        user_features=user_features, item_features=item_features, item_is_ad=item_is_ad,
        top_k=top_k, utility_weights=utility_weights, source_split=source_split, num_fit_rows=len(cal_df),
    )


def _compute_fold_eb_tables(
    u_ids: np.ndarray,
    i_ids: np.ndarray,
    y_mat: np.ndarray,
    util_vals: np.ndarray,
    num_users: int,
    num_items: int,
    eb_prior: float = 20.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Empirical-Bayes shrunk item (6d) & user (5d) stats strictly on a training fold."""
    p = max(1.0, float(eb_prior))
    g_means = y_mat.mean(axis=0) if len(y_mat) > 0 else np.zeros(4, dtype=np.float64)
    g_util = float(util_vals.mean()) if len(util_vals) > 0 else 0.0

    i_cnt = np.bincount(i_ids, minlength=num_items).astype(np.float64)
    i_den = i_cnt + p
    item_eb = np.zeros((num_items, 6), dtype=np.float32)
    for col in range(4):
        s = np.bincount(i_ids, weights=y_mat[:, col], minlength=num_items)
        item_eb[:, col] = ((s + p * g_means[col]) / i_den).astype(np.float32)
    s_iu = np.bincount(i_ids, weights=util_vals, minlength=num_items)
    item_eb[:, 4] = ((s_iu + p * g_util) / i_den).astype(np.float32)
    item_eb[:, 5] = np.log1p(i_cnt).astype(np.float32)

    u_cnt = np.bincount(u_ids, minlength=num_users).astype(np.float64)
    u_den = u_cnt + p
    user_eb = np.zeros((num_users, 5), dtype=np.float32)
    for j, col in enumerate((0, 1, 2)):
        s = np.bincount(u_ids, weights=y_mat[:, col], minlength=num_users)
        user_eb[:, j] = ((s + p * g_means[col]) / u_den).astype(np.float32)
    s_uu = np.bincount(u_ids, weights=util_vals, minlength=num_users)
    user_eb[:, 3] = ((s_uu + p * g_util) / u_den).astype(np.float32)
    user_eb[:, 4] = np.log1p(u_cnt).astype(np.float32)
    return item_eb, user_eb


class HistGBDTCrossFitDirectModel:
    """5-Fold Cross-Fit HistGradientBoosting DR Direct Model fitted strictly on `rand_cal`."""

    def __init__(
        self,
        fold_models: List[Tuple[Any, Any, Any, Any]],
        fold_item_eb: List[np.ndarray],
        fold_user_eb: List[np.ndarray],
        active_u_cols: np.ndarray,
        active_i_cols: np.ndarray,
        user_features: np.ndarray,
        item_features: np.ndarray,
        item_is_ad: np.ndarray,
        top_k: int = 10,
        utility_weights: Optional[Mapping[str, float]] = None,
        source_split: str = "rand_cal",
        num_fit_rows: int = 0,
        oof_diagnostics: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.fold_models = fold_models
        self.fold_item_eb = fold_item_eb
        self.fold_user_eb = fold_user_eb
        self.active_u_cols = np.asarray(active_u_cols, dtype=np.int64)
        self.active_i_cols = np.asarray(active_i_cols, dtype=np.int64)
        self.user_features = np.ascontiguousarray(user_features, dtype=np.float32)
        self.item_features = np.ascontiguousarray(item_features, dtype=np.float32)
        self.item_is_ad = np.ascontiguousarray(item_is_ad, dtype=np.int64)
        self.top_k = max(1, int(top_k))
        self.utility_weights = dict(utility_weights or DEFAULT_UTILITY_WEIGHTS)
        self.oof_diagnostics = dict(oof_diagnostics or {})
        src_low = str(source_split).lower()
        self.provenance: Dict[str, Any] = {
            "model_family": "histgbdt_crossfit",
            "source_split": str(source_split),
            "num_fit_rows": int(num_fit_rows),
            "num_folds": int(len(fold_models)),
            "oof_utility_mse": float(self.oof_diagnostics.get("oof_utility_mse", 0.0)),
            "oof_utility_r2": float(self.oof_diagnostics.get("oof_utility_r2", 0.0)),
            "oof_residual_std": float(self.oof_diagnostics.get("oof_residual_std", 0.0)),
            "proxy_simulator_reused": False,
            "rand_ope_touched": bool("rand_ope" in src_low),
            "test_touched": bool("test" in src_low),
        }

    def _featurize(self, u_ids: np.ndarray, i_ids: np.ndarray, fold_idx: int) -> np.ndarray:
        parts = [
            self.user_features[u_ids][:, self.active_u_cols],
            self.item_features[i_ids][:, self.active_i_cols],
            self.item_is_ad[i_ids].astype(np.float32)[:, None],
            self.fold_item_eb[fold_idx][i_ids],
            self.fold_user_eb[fold_idx][u_ids],
        ]
        return np.concatenate(parts, axis=1)

    def __call__(
        self, user_ids: np.ndarray, item_ids: np.ndarray, utility_only: bool = False
    ) -> Dict[str, np.ndarray]:
        u_arr = np.asarray(user_ids, dtype=np.int64)
        i_arr = np.asarray(item_ids, dtype=np.int64)
        n = len(u_arr)
        if n == 0:
            z = np.zeros(0, dtype=np.float64)
            return {"click": z, "play_time": z, "hate": z, "ecpm_proxy": z, "utility": z}
        ad_flags = self.item_is_ad[i_arr]
        ad_mask = ad_flags == 1
        has_ads = bool(np.any(ad_mask))
        cols_full = (1, 2) if utility_only else (0, 1, 2)
        acc = np.zeros((n, 4), dtype=np.float64)
        for k, models_k in enumerate(self.fold_models):
            x_k = self._featurize(u_arr, i_arr, k)
            for col in cols_full:
                acc[:, col] += models_k[col].predict(x_k)
            if has_ads:
                acc[ad_mask, 3] += models_k[3].predict(x_k[ad_mask])
        acc /= float(max(1, len(self.fold_models)))
        click = np.clip(acc[:, 0], 0.0, 1.0)
        play = np.clip(acc[:, 1], 0.0, 300.0)
        hate = np.clip(acc[:, 2], 0.0, 1.0)
        ecpm = np.clip(acc[:, 3], 0.0, 20.0) * ad_flags.astype(np.float64)
        util = compute_item_slot_utility(play, ecpm, hate, self.top_k, self.utility_weights)
        return {"click": click, "play_time": play, "hate": hate, "ecpm_proxy": ecpm, "utility": util}


def fit_histgbdt_crossfit_direct_model(
    cal_df: pd.DataFrame,
    user_features: np.ndarray,
    item_features: np.ndarray,
    item_is_ad: np.ndarray,
    top_k: int = 10,
    utility_weights: Optional[Mapping[str, float]] = None,
    n_folds: int = 5,
    max_iter: int = 80,
    max_depth: int = 5,
    min_samples_leaf: int = 20,
    l2_regularization: float = 1.0,
    eb_prior: float = 20.0,
    seed: int = 42,
    source_split: str = "rand_cal",
) -> HistGBDTCrossFitDirectModel:
    """Fit a 5-Fold Cross-Fit HistGBDT Direct Model strictly on `cal_df` (zero rand_ope/test touch)."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import KFold

    if len(cal_df) == 0:
        raise ValueError("Calibration DataFrame must be non-empty to fit HistGBDT cross-fit DM.")
    u_ids = cal_df["user_id"].to_numpy(dtype=np.int64)
    i_ids = cal_df["item_id"].to_numpy(dtype=np.int64)
    uf_mat = np.asarray(user_features, dtype=np.float32)
    itf_mat = np.asarray(item_features, dtype=np.float32)
    ad_arr = np.asarray(item_is_ad, dtype=np.int64)

    # Automatically strip zero-padded / constant columns (e.g. 21/32 item & 9/16 user cols)
    u_std = uf_mat.std(axis=0)
    i_std = itf_mat.std(axis=0)
    active_u = np.flatnonzero(u_std > 1e-8)
    active_i = np.flatnonzero(i_std > 1e-8)
    if active_u.size == 0:
        active_u = np.array([0], dtype=np.int64)
    if active_i.size == 0:
        active_i = np.array([0], dtype=np.int64)

    click_col = "click" if "click" in cal_df.columns else "is_click"
    hate_col = "hate" if "hate" in cal_df.columns else "is_hate"
    y_mat = np.stack(
        [
            cal_df[click_col].to_numpy(dtype=np.float64),
            cal_df["play_time"].to_numpy(dtype=np.float64),
            cal_df[hate_col].to_numpy(dtype=np.float64),
            cal_df["ecpm_proxy"].to_numpy(dtype=np.float64) if "ecpm_proxy" in cal_df.columns else np.zeros(len(cal_df)),
        ],
        axis=1,
    )
    util_true = compute_item_slot_utility(
        y_mat[:, 1], y_mat[:, 3], y_mat[:, 2], top_k=top_k, utility_weights=utility_weights
    )

    n = len(cal_df)
    eff_folds = max(2, min(int(n_folds), n // 4)) if n >= 8 else 2
    eff_leaf = max(2, min(int(min_samples_leaf), max(2, n // (eff_folds * 3))))
    kf = KFold(n_splits=eff_folds, shuffle=True, random_state=int(seed))

    fold_models: List[Tuple[Any, Any, Any, Any]] = []
    fold_item_eb: List[np.ndarray] = []
    fold_user_eb: List[np.ndarray] = []
    oof_preds = np.zeros((n, 4), dtype=np.float64)
    num_users, num_items = int(uf_mat.shape[0]), int(itf_mat.shape[0])

    for k_idx, (tr_idx, va_idx) in enumerate(kf.split(np.arange(n))):
        item_eb, user_eb = _compute_fold_eb_tables(
            u_ids[tr_idx], i_ids[tr_idx], y_mat[tr_idx], util_true[tr_idx],
            num_users=num_users, num_items=num_items, eb_prior=eb_prior,
        )
        x_tr = np.concatenate(
            [
                uf_mat[u_ids[tr_idx]][:, active_u],
                itf_mat[i_ids[tr_idx]][:, active_i],
                ad_arr[i_ids[tr_idx]].astype(np.float32)[:, None],
                item_eb[i_ids[tr_idx]],
                user_eb[u_ids[tr_idx]],
            ],
            axis=1,
        )
        x_va = np.concatenate(
            [
                uf_mat[u_ids[va_idx]][:, active_u],
                itf_mat[i_ids[va_idx]][:, active_i],
                ad_arr[i_ids[va_idx]].astype(np.float32)[:, None],
                item_eb[i_ids[va_idx]],
                user_eb[u_ids[va_idx]],
            ],
            axis=1,
        )
        models_k: List[Any] = []
        for col in range(4):
            reg = HistGradientBoostingRegressor(
                max_iter=int(max_iter), max_depth=int(max_depth),
                min_samples_leaf=eff_leaf, l2_regularization=float(l2_regularization),
                learning_rate=0.06, random_state=int(seed) + k_idx * 17 + col,
            )
            reg.fit(x_tr, y_mat[tr_idx, col])
            oof_preds[va_idx, col] = reg.predict(x_va)
            models_k.append(reg)
        fold_models.append((models_k[0], models_k[1], models_k[2], models_k[3]))
        fold_item_eb.append(item_eb)
        fold_user_eb.append(user_eb)

    oof_play = np.clip(oof_preds[:, 1], 0.0, 300.0)
    oof_hate = np.clip(oof_preds[:, 2], 0.0, 1.0)
    oof_ecpm = np.clip(oof_preds[:, 3], 0.0, 20.0) * ad_arr[i_ids].astype(np.float64)
    oof_util = compute_item_slot_utility(oof_play, oof_ecpm, oof_hate, top_k=top_k, utility_weights=utility_weights)
    resid = util_true - oof_util
    mse = float(np.mean(resid * resid))
    var = float(np.var(util_true))
    r2 = float(1.0 - mse / max(var, 1e-12))
    oof_diag = {
        "num_folds": int(eff_folds),
        "active_user_cols": int(active_u.size),
        "active_item_cols": int(active_i.size),
        "oof_utility_mse": round(mse, 6),
        "oof_utility_r2": round(r2, 6),
        "oof_residual_std": round(float(np.std(resid)), 6),
        "target_utility_std": round(float(np.sqrt(max(var, 0.0))), 6),
    }
    return HistGBDTCrossFitDirectModel(
        fold_models=fold_models, fold_item_eb=fold_item_eb, fold_user_eb=fold_user_eb,
        active_u_cols=active_u, active_i_cols=active_i,
        user_features=uf_mat, item_features=itf_mat, item_is_ad=ad_arr,
        top_k=top_k, utility_weights=utility_weights, source_split=source_split,
        num_fit_rows=n, oof_diagnostics=oof_diag,
    )


class SimulatorDirectModel:
    """Adapter turning one or more train-only frozen simulators into a DR direct reward model.

    Strictly read-only; must be trained ONLY on train/rand_cal and NEVER on rand_ope.
    """

    def __init__(
        self,
        simulators: torch.nn.Module | Sequence[torch.nn.Module],
        user_features: np.ndarray,
        item_features: np.ndarray,
        item_is_ad: np.ndarray,
        device: torch.device,
        top_k: int = 10,
        utility_weights: Optional[Mapping[str, float]] = None,
        batch_size: int = 4096,
    ) -> None:
        if isinstance(simulators, torch.nn.Module):
            self.simulators = [simulators.eval()]
        else:
            self.simulators = [m.eval() for m in simulators]
        if not self.simulators:
            raise ValueError("SimulatorDirectModel requires at least one simulator.")
        self.user_features = np.ascontiguousarray(user_features, dtype=np.float32)
        self.item_features = np.ascontiguousarray(item_features, dtype=np.float32)
        self.item_is_ad = np.ascontiguousarray(item_is_ad, dtype=np.int64)
        self.device = device
        self.top_k = max(1, int(top_k))
        self.utility_weights = dict(utility_weights or DEFAULT_UTILITY_WEIGHTS)
        self.batch_size = max(64, int(batch_size))

    @torch.no_grad()
    def __call__(self, user_ids: np.ndarray, item_ids: np.ndarray) -> Dict[str, np.ndarray]:
        u_arr = np.asarray(user_ids, dtype=np.int64)
        i_arr = np.asarray(item_ids, dtype=np.int64)
        n = len(u_arr)
        if n == 0:
            z = np.zeros(0, dtype=np.float64)
            return {"click": z, "play_time": z, "hate": z, "ecpm_proxy": z, "utility": z}

        is_ad = self.item_is_ad[i_arr].astype(np.float32)
        ctx = np.stack(
            [
                is_ad,
                np.full(n, 0.5, dtype=np.float32),
                np.full(n, 0.15, dtype=np.float32),
                np.zeros(n, dtype=np.float32),
            ],
            axis=1,
        )
        x_np = np.concatenate([self.user_features[u_arr], self.item_features[i_arr], ctx], axis=1)

        click_acc = np.zeros(n, dtype=np.float64)
        play_acc = np.zeros(n, dtype=np.float64)
        hate_acc = np.zeros(n, dtype=np.float64)
        ecpm_acc = np.zeros(n, dtype=np.float64)

        for sim in self.simulators:
            sim.eval()
            for start in range(0, n, self.batch_size):
                end = min(start + self.batch_size, n)
                x_t = torch.from_numpy(x_np[start:end]).to(self.device)
                ad_t = torch.from_numpy(is_ad[start:end]).to(self.device)
                out = sim(x_t, ad_t)
                click_acc[start:end] += out["click_prob"].float().cpu().numpy()
                play_acc[start:end] += out["play_time"].float().cpu().numpy()
                hate_acc[start:end] += out["hate_prob"].float().cpu().numpy()
                ecpm_acc[start:end] += out["ecpm_proxy"].float().cpu().numpy()

        inv_m = 1.0 / float(len(self.simulators))
        click = click_acc * inv_m
        play = play_acc * inv_m
        hate = hate_acc * inv_m
        ecpm = ecpm_acc * inv_m
        util = compute_item_slot_utility(play, ecpm, hate, self.top_k, self.utility_weights)
        return {
            "click": click,
            "play_time": play,
            "hate": hate,
            "ecpm_proxy": ecpm,
            "utility": util,
        }


def _compute_ope_estimators_from_arrays(
    weights: np.ndarray,
    rewards: np.ndarray,
    clip_max: float,
    dm_slate_mean: Optional[np.ndarray] = None,
    dm_logged: Optional[np.ndarray] = None,
    slate_scale: float = 1.0,
) -> Dict[str, float]:
    """Compute IPS, SNIPS, Clipped-SNIPS, Clipped-IPS, and DR estimators on a vector of rows."""
    n = len(weights)
    if n == 0:
        return {"ips": 0.0, "snips": 0.0, "clipped_snips": 0.0, "clipped_ips": 0.0, "dr": 0.0}

    w = np.asarray(weights, dtype=np.float64)
    r = np.asarray(rewards, dtype=np.float64)
    w_clip = np.minimum(w, float(clip_max))

    ips = float(slate_scale * np.mean(w * r))
    w_sum = float(np.sum(w))
    snips = float(slate_scale * (np.sum(w * r) / w_sum)) if w_sum > 1e-12 else 0.0

    wc_sum = float(np.sum(w_clip))
    clipped_snips = (
        float(slate_scale * (np.sum(w_clip * r) / wc_sum)) if wc_sum > 1e-12 else 0.0
    )
    clipped_ips = float(slate_scale * np.mean(w_clip * r))

    if dm_slate_mean is not None and dm_logged is not None:
        dm_u = np.asarray(dm_slate_mean, dtype=np.float64)
        dm_j = np.asarray(dm_logged, dtype=np.float64)
        dr = float(slate_scale * np.mean(dm_u + w * (r - dm_j)))
    else:
        dr = ips

    return {
        "ips": ips,
        "snips": snips,
        "clipped_snips": clipped_snips,
        "clipped_ips": clipped_ips,
        "dr": dr,
    }


def _bootstrap_ope_cis(
    cluster_ids: np.ndarray,
    weights: np.ndarray,
    rewards: np.ndarray,
    clip_max: float,
    dm_slate_mean: Optional[np.ndarray],
    dm_logged: Optional[np.ndarray],
    slate_scale: float,
    n_bootstrap: int = 400,
    seed: int = 42,
) -> Dict[str, List[float]]:
    """Vectorized cluster (user-level) Bootstrap 95% CIs for IPS/SNIPS/Clipped-SNIPS/DR."""
    keys = ("ips", "snips", "clipped_snips", "clipped_ips", "dr")
    n = len(weights)
    if n == 0:
        return {k: [0.0, 0.0] for k in keys}

    uniq, inv = np.unique(cluster_ids, return_inverse=True)
    if len(uniq) < 5 and n >= 5:
        inv = np.arange(n, dtype=np.int64)
        n_clusters = n
    else:
        n_clusters = len(uniq)

    w = np.asarray(weights, dtype=np.float64)
    r = np.asarray(rewards, dtype=np.float64)
    wc = np.minimum(w, float(clip_max))
    if dm_slate_mean is not None and dm_logged is not None:
        dr_row = np.asarray(dm_slate_mean, dtype=np.float64) + w * (
            r - np.asarray(dm_logged, dtype=np.float64)
        )
    else:
        dr_row = w * r

    c_cnt = np.bincount(inv, minlength=n_clusters).astype(np.float64)
    c_w = np.bincount(inv, weights=w, minlength=n_clusters)
    c_wr = np.bincount(inv, weights=w * r, minlength=n_clusters)
    c_wc = np.bincount(inv, weights=wc, minlength=n_clusters)
    c_wcr = np.bincount(inv, weights=wc * r, minlength=n_clusters)
    c_dr = np.bincount(inv, weights=dr_row, minlength=n_clusters)

    rng = np.random.default_rng(int(seed))
    b = max(20, int(n_bootstrap))
    idx = rng.integers(0, n_clusters, size=(b, n_clusters))

    tot_n = np.maximum(c_cnt[idx].sum(axis=1), 1.0)
    tot_w = c_w[idx].sum(axis=1)
    tot_wr = c_wr[idx].sum(axis=1)
    tot_wc = c_wc[idx].sum(axis=1)
    tot_wcr = c_wcr[idx].sum(axis=1)
    tot_dr = c_dr[idx].sum(axis=1)

    valid_snips = tot_w > 1e-12
    valid_csnips = tot_wc > 1e-12
    samples = {
        "ips": slate_scale * (tot_wr / tot_n),
        "snips": slate_scale * (tot_wr[valid_snips] / tot_w[valid_snips]) if np.any(valid_snips) else np.zeros(1),
        "clipped_snips": (
            slate_scale * (tot_wcr[valid_csnips] / tot_wc[valid_csnips]) if np.any(valid_csnips) else np.zeros(1)
        ),
        "clipped_ips": slate_scale * (tot_wcr / tot_n),
        "dr": slate_scale * (tot_dr / tot_n),
    }
    cis: Dict[str, List[float]] = {}
    for k in keys:
        lo, hi = np.percentile(samples[k], [2.5, 97.5])
        cis[k] = [round(float(lo), 6), round(float(hi), 6)]
    return cis


def _dcg_at_k(rels: Sequence[float]) -> float:
    return sum(
        float(rel) / math.log2(pos + 2.0) for pos, rel in enumerate(rels) if rel > 0.0
    )


def compute_real_test_ranking_metrics(
    recommendations: Mapping[int, Sequence[int]],
    test_df: Optional[pd.DataFrame],
    k: int = 10,
    n_bootstrap: int = 400,
    seed: int = 42,
    gt_by_user: Optional[Mapping[int, set[int]]] = None,
    fast_point_only: bool = False,
) -> Dict[str, Any]:
    """Compute real held-out `test` NDCG@K, Recall@K, and HR@K with Bootstrap 95% CIs."""
    if gt_by_user is None:
        if test_df is None or len(test_df) == 0:
            return {
                "ndcg_at_10": 0.0,
                "recall_at_10": 0.0,
                "hr_at_10": 0.0,
                "num_test_users": 0,
                "ci_95": {
                    "ndcg_at_10": [0.0, 0.0],
                    "recall_at_10": [0.0, 0.0],
                    "hr_at_10": [0.0, 0.0],
                },
            }
        click_col = "click" if "click" in test_df.columns else "is_click"
        pos_df = test_df[test_df[click_col] > 0]
        gt_by_user = (
            pos_df.groupby("user_id")["item_id"].apply(set).to_dict() if len(pos_df) > 0 else {}
        )

    ndcgs: List[float] = []
    recalls: List[float] = []
    hrs: List[float] = []
    for uid, gt_items in sorted(gt_by_user.items()):
        if uid not in recommendations or not gt_items:
            continue
        rec_list = [int(it) for it in list(recommendations[uid])[:k]]
        rels = [1.0 if it in gt_items else 0.0 for it in rec_list]
        dcg = _dcg_at_k(rels)
        idcg = _dcg_at_k([1.0] * min(len(gt_items), k))
        hits = len(set(rec_list).intersection(gt_items))
        ndcgs.append(dcg / idcg if idcg > 0.0 else 0.0)
        recalls.append(float(hits) / float(len(gt_items)))
        hrs.append(1.0 if hits > 0 else 0.0)

    if fast_point_only:
        return {
            "ndcg_at_10": round(float(np.mean(ndcgs)) if ndcgs else 0.0, 6),
            "recall_at_10": round(float(np.mean(recalls)) if recalls else 0.0, 6),
            "hr_at_10": round(float(np.mean(hrs)) if hrs else 0.0, 6),
            "num_test_users": int(len(ndcgs)),
            "ci_95": {"ndcg_at_10": [0.0, 0.0], "recall_at_10": [0.0, 0.0], "hr_at_10": [0.0, 0.0]},
        }

    def _boot_vec(vals: List[float], s: int) -> List[float]:
        arr = np.asarray(vals, dtype=np.float64)
        if arr.size == 0:
            return [0.0, 0.0]
        if arr.size == 1:
            return [round(float(arr[0]), 6), round(float(arr[0]), 6)]
        rng = np.random.default_rng(s)
        idx = rng.integers(0, arr.size, size=(max(20, int(n_bootstrap)), arr.size))
        lo, hi = np.percentile(arr[idx].mean(axis=1), [2.5, 97.5])
        return [round(float(lo), 6), round(float(hi), 6)]

    return {
        "ndcg_at_10": round(float(np.mean(ndcgs)) if ndcgs else 0.0, 6),
        "recall_at_10": round(float(np.mean(recalls)) if recalls else 0.0, 6),
        "hr_at_10": round(float(np.mean(hrs)) if hrs else 0.0, 6),
        "num_test_users": int(len(ndcgs)),
        "ci_95": {
            "ndcg_at_10": _boot_vec(ndcgs, seed),
            "recall_at_10": _boot_vec(recalls, seed + 1),
            "hr_at_10": _boot_vec(hrs, seed + 2),
        },
    }


class OPEEvalContext:
    """Reusable read-only OPE evaluation context caching filtered logs, logged_dm (78->1), & slate_dm."""

    def __init__(
        self,
        u_arr: np.ndarray,
        i_arr: np.ndarray,
        props: np.ndarray,
        clicks: np.ndarray,
        plays: np.ndarray,
        hates: np.ndarray,
        ecpms: np.ndarray,
        slot_utils: np.ndarray,
        eval_user_set: set[int],
        top_k: int,
        direct_model: Optional[DirectRewardModel] = None,
    ) -> None:
        self.u_arr = u_arr
        self.i_arr = i_arr
        self.props = props
        self.clicks = clicks
        self.plays = plays
        self.hates = hates
        self.ecpms = ecpms
        self.slot_utils = slot_utils
        self.eval_user_set = eval_user_set
        self.top_k = int(top_k)
        self.direct_model = direct_model
        self.ui_keys = (u_arr << 32) | (i_arr & 0xFFFFFFFF)
        if len(u_arr) > 0:
            uniq_u, inv = np.unique(u_arr, return_inverse=True)
            self.uniq_u = uniq_u
            self.inv = inv
            self.u_to_idx = {int(uid): idx for idx, uid in enumerate(uniq_u.tolist())}
            self.row_u_idx = inv.astype(np.int64, copy=False)
        else:
            self.uniq_u = np.zeros(0, dtype=np.int64)
            self.inv = np.zeros(0, dtype=np.int64)
            self.u_to_idx = {}
            self.row_u_idx = np.zeros(0, dtype=np.int64)
        self.logged_dm: Optional[Dict[str, np.ndarray]] = (
            direct_model(u_arr, i_arr) if (direct_model is not None and len(u_arr) > 0) else None
        )
        # Cache per-policy slate_dm_per_row keyed by (id(recs), id(policy_probs)); retain ref so id() is never recycled
        self._slate_cache: Dict[Tuple[int, int], Tuple[Any, Dict[str, np.ndarray]]] = {}
        # Cache deduplicated (u, i) -> dm utility for PermGain permutations
        self._dm_util_pair_cache: Dict[int, float] = {}


def prepare_ope_eval_context(
    rand_ope_df: pd.DataFrame,
    eval_users: Sequence[int],
    direct_model: Optional[DirectRewardModel] = None,
    top_k: int = 10,
    utility_weights: Optional[Mapping[str, float]] = None,
    propensity_floor: float = 1e-6,
) -> OPEEvalContext:
    """Build an OPEEvalContext once for a set of arms so logged_dm & DataFrame normalization run only ONCE."""
    df = _normalize_ope_dataframe(rand_ope_df)
    k = max(1, int(top_k))
    eval_set = {int(u) for u in eval_users}
    sub = df[df["user_id"].isin(eval_set)]
    u_arr = sub["user_id"].to_numpy(dtype=np.int64)
    i_arr = sub["item_id"].to_numpy(dtype=np.int64)
    props = np.maximum(sub["propensity"].to_numpy(dtype=np.float64), float(propensity_floor))
    clicks = sub["click"].to_numpy(dtype=np.float64)
    plays = sub["play_time"].to_numpy(dtype=np.float64)
    hates = sub["hate"].to_numpy(dtype=np.float64)
    ecpms = sub["ecpm_proxy"].to_numpy(dtype=np.float64)
    slot_utils = compute_item_slot_utility(plays, ecpms, hates, top_k=k, utility_weights=utility_weights)
    return OPEEvalContext(
        u_arr=u_arr, i_arr=i_arr, props=props, clicks=clicks, plays=plays,
        hates=hates, ecpms=ecpms, slot_utils=slot_utils,
        eval_user_set=eval_set, top_k=k, direct_model=direct_model,
    )


def _compute_policy_pi_probs(
    recommendations: Mapping[int, Sequence[int]],
    u_arr: np.ndarray,
    i_arr: np.ndarray,
    top_k: int,
    policy_probs: Optional[Mapping[int, Mapping[int, float]]] = None,
    ui_keys: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Vectorized O(N log M) lookup of target item-level probability pi_item(i | u) (0 Python row loops)."""
    n = len(u_arr)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    keys_list: List[int] = []
    probs_list: List[float] = []
    if policy_probs is not None:
        for uid, p_map in policy_probs.items():
            u_shift = int(uid) << 32
            for iid, prob in p_map.items():
                p_val = float(prob)
                if p_val > 0.0:
                    keys_list.append(u_shift | (int(iid) & 0xFFFFFFFF))
                    probs_list.append(p_val)
    else:
        for uid, slate in recommendations.items():
            sl = [int(it) for it in list(slate)[:top_k]]
            if not sl:
                continue
            p_u = 1.0 / float(len(sl))
            u_shift = int(uid) << 32
            for iid in set(sl):
                keys_list.append(u_shift | (iid & 0xFFFFFFFF))
                probs_list.append(p_u)
    if not keys_list:
        return np.zeros(n, dtype=np.float64)
    k_arr = np.asarray(keys_list, dtype=np.int64)
    p_arr = np.asarray(probs_list, dtype=np.float64)
    order = np.argsort(k_arr, kind="mergesort")
    k_sorted = k_arr[order]
    p_sorted = p_arr[order]
    q_keys = ui_keys if ui_keys is not None else ((u_arr << 32) | (i_arr & 0xFFFFFFFF))
    pos = np.searchsorted(k_sorted, q_keys)
    in_b = pos < k_sorted.size
    safe_pos = np.where(in_b, pos, 0)
    hit = in_b & (k_sorted[safe_pos] == q_keys)
    return np.where(hit, p_sorted[safe_pos], 0.0)


def _compute_dm_predictions(
    direct_model: DirectRewardModel,
    filtered_u: np.ndarray,
    filtered_i: np.ndarray,
    recommendations: Mapping[int, Sequence[int]],
    policy_probs: Optional[Mapping[int, Mapping[int, float]]],
    top_k: int,
    ope_ctx: Optional[OPEEvalContext] = None,
    utility_only: bool = False,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Compute DM logged predictions r_hat(u_j, i_j) and per-user slate expectations V_DM(u_j) with caching."""
    use_ctx = ope_ctx is not None and ope_ctx.direct_model is direct_model and len(ope_ctx.u_arr) == len(filtered_u)
    if use_ctx and ope_ctx is not None and ope_ctx.logged_dm is not None:
        logged_dm = ope_ctx.logged_dm
        cache_key = (id(recommendations), id(policy_probs) if policy_probs is not None else 0)
        cached = ope_ctx._slate_cache.get(cache_key)
        if cached is not None and (utility_only or "click" in cached[1]):
            return logged_dm, cached[1]
        uniq_u = ope_ctx.uniq_u
        u_to_idx = ope_ctx.u_to_idx
        row_u_idx = ope_ctx.row_u_idx
    else:
        logged_dm = direct_model(filtered_u, filtered_i)
        uniq_u, row_u_idx = np.unique(filtered_u, return_inverse=True)
        u_to_idx = {int(uid): idx for idx, uid in enumerate(uniq_u.tolist())}

    flat_u: List[int] = []
    flat_i: List[int] = []
    flat_p: List[float] = []
    u_slices: List[Tuple[int, int, int]] = []
    for uid_idx, uid in enumerate(uniq_u.tolist()):
        start = len(flat_u)
        if policy_probs is not None and uid in policy_probs:
            for iid, prob in policy_probs[uid].items():
                if float(prob) > 0.0:
                    flat_u.append(int(uid))
                    flat_i.append(int(iid))
                    flat_p.append(float(prob))
        else:
            slate = [int(it) for it in list(recommendations.get(uid, []))[:top_k]]
            if slate:
                p_unif = 1.0 / float(len(slate))
                for iid in slate:
                    flat_u.append(int(uid))
                    flat_i.append(iid)
                    flat_p.append(p_unif)
        u_slices.append((uid_idx, start, len(flat_u)))

    fu_arr = np.asarray(flat_u, dtype=np.int64)
    fi_arr = np.asarray(flat_i, dtype=np.int64)
    # Deduplicate (u, i) pairs before HistGBDT call (huge win for shared-item arms like global_top10_floor!)
    if len(fu_arr) > 0:
        pair_keys = (fu_arr << 32) | (fi_arr & 0xFFFFFFFF)
        _, first_idx, inv_pair = np.unique(pair_keys, return_index=True, return_inverse=True)
        if isinstance(direct_model, HistGBDTCrossFitDirectModel) and utility_only:
            uniq_preds = direct_model(fu_arr[first_idx], fi_arr[first_idx], utility_only=True)
        else:
            uniq_preds = direct_model(fu_arr[first_idx], fi_arr[first_idx])
        slate_preds = {k: v[inv_pair] for k, v in uniq_preds.items()}
    else:
        slate_preds = direct_model(fu_arr, fi_arr)

    p_arr = np.asarray(flat_p, dtype=np.float64)
    keys_out = ("utility",) if utility_only else ("utility", "click", "play_time", "hate", "ecpm_proxy")
    dm_slate_per_row: Dict[str, np.ndarray] = {}
    seg_u = np.repeat(np.arange(len(uniq_u), dtype=np.int64), [e - s for _, s, e in u_slices])
    for key in keys_out:
        vals = np.asarray(slate_preds[key], dtype=np.float64)
        u_exp = np.bincount(seg_u, weights=p_arr * vals, minlength=len(uniq_u))
        dm_slate_per_row[key] = u_exp[row_u_idx]

    if use_ctx and ope_ctx is not None:
        cache_key = (id(recommendations), id(policy_probs) if policy_probs is not None else 0)
        if not utility_only or cache_key not in ope_ctx._slate_cache:
            ope_ctx._slate_cache[cache_key] = ((recommendations, policy_probs), dm_slate_per_row)
    return logged_dm, dm_slate_per_row


def evaluate_policy_unbiased_ope(
    recommendations: Mapping[int, Sequence[int]],
    rand_ope_df: pd.DataFrame,
    test_df: Optional[pd.DataFrame] = None,
    direct_model: Optional[DirectRewardModel] = None,
    policy_probs: Optional[Mapping[int, Mapping[int, float]]] = None,
    top_k: int = 10,
    clip_max: Optional[float] = None,
    utility_weights: Optional[Mapping[str, float]] = None,
    n_bootstrap: int = 400,
    seed: int = 42,
    propensity_floor: float = 1e-6,
    min_ess: float = 20.0,
    ope_ctx: Optional[OPEEvalContext] = None,
    fast_point_only: bool = False,
    props_override: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Evaluate any recommendation policy strictly read-only on `rand_ope` + real `test` logs."""
    k = max(1, int(top_k))
    eval_user_set = {int(u) for u in recommendations.keys()}
    if ope_ctx is not None and ope_ctx.top_k == k and eval_user_set == ope_ctx.eval_user_set:
        u_arr, i_arr = ope_ctx.u_arr, ope_ctx.i_arr
        props = props_override if props_override is not None else ope_ctx.props
        clicks, plays, hates, ecpms = ope_ctx.clicks, ope_ctx.plays, ope_ctx.hates, ope_ctx.ecpms
        slot_utils = ope_ctx.slot_utils
        ui_keys = ope_ctx.ui_keys
    else:
        df = _normalize_ope_dataframe(rand_ope_df)
        sub = df[df["user_id"].isin(eval_user_set)]
        u_arr = sub["user_id"].to_numpy(dtype=np.int64)
        i_arr = sub["item_id"].to_numpy(dtype=np.int64)
        props = props_override if props_override is not None else np.maximum(sub["propensity"].to_numpy(dtype=np.float64), float(propensity_floor))
        clicks = sub["click"].to_numpy(dtype=np.float64)
        plays = sub["play_time"].to_numpy(dtype=np.float64)
        hates = sub["hate"].to_numpy(dtype=np.float64)
        ecpms = sub["ecpm_proxy"].to_numpy(dtype=np.float64)
        slot_utils = compute_item_slot_utility(plays, ecpms, hates, top_k=k, utility_weights=utility_weights)
        ui_keys = None

    pi_probs = _compute_policy_pi_probs(recommendations, u_arr, i_arr, top_k=k, policy_probs=policy_probs, ui_keys=ui_keys)
    weights = pi_probs / props
    pos_w = weights[weights > 0.0]
    eff_clip = (
        float(clip_max)
        if clip_max is not None
        else max(50.0, float(np.max(pos_w)) if pos_w.size > 0 else 50.0)
    )
    w_clipped = np.minimum(weights, eff_clip)
    matched = int(pos_w.size)
    ess = compute_effective_sample_size(weights)
    ess_clipped = compute_effective_sample_size(w_clipped)
    ess_valid = bool(ess >= float(min_ess))

    if fast_point_only and direct_model is None:
        est = _compute_ope_estimators_from_arrays(weights, slot_utils, clip_max=eff_clip, slate_scale=1.0)
        return {
            "ess": round(float(ess), 4),
            "ess_valid": ess_valid,
            "item_ips": round(est["ips"], 6),
            "item_snips": round(est["snips"], 6),
            "item_clipped_snips": round(est["clipped_snips"], 6),
            "item_dr": round(est["dr"], 6),
        }

    logged_dm: Optional[Dict[str, np.ndarray]] = None
    slate_dm: Optional[Dict[str, np.ndarray]] = None
    dm_correction_share = 0.0
    if direct_model is not None and len(u_arr) > 0:
        logged_dm, slate_dm = _compute_dm_predictions(
            direct_model, u_arr, i_arr, recommendations, policy_probs, top_k=k, ope_ctx=ope_ctx
        )
        dm_mag = float(np.mean(np.abs(slate_dm["utility"])))
        corr_mag = float(np.mean(np.abs(weights * (slot_utils - logged_dm["utility"]))))
        dm_correction_share = corr_mag / max(dm_mag + corr_mag, 1e-12)

    def _eval_target(
        target_vals: np.ndarray, key: str, scale: float, boot_seed: int
    ) -> Dict[str, Any]:
        dm_u = slate_dm[key] if slate_dm is not None and key in slate_dm else None
        dm_j = logged_dm[key] if logged_dm is not None and key in logged_dm else None
        est = _compute_ope_estimators_from_arrays(
            weights, target_vals, clip_max=eff_clip, dm_slate_mean=dm_u, dm_logged=dm_j, slate_scale=scale
        )
        ci = _bootstrap_ope_cis(
            u_arr, weights, target_vals, clip_max=eff_clip, dm_slate_mean=dm_u, dm_logged=dm_j,
            slate_scale=scale, n_bootstrap=n_bootstrap, seed=boot_seed,
        )
        return {
            "ips": round(est["ips"], 6),
            "snips": round(est["snips"], 6),
            "clipped_snips": round(est["clipped_snips"], 6),
            "clipped_ips": round(est["clipped_ips"], 6),
            "dr": round(est["dr"], 6),
            "item_ips": round(est["ips"] / scale, 6),
            "item_snips": round(est["snips"] / scale, 6),
            "item_clipped_snips": round(est["clipped_snips"] / scale, 6),
            "item_dr": round(est["dr"] / scale, 6),
            "ci_95": ci,
        }

    slate_util_res = _eval_target(slot_utils, "utility", scale=float(k), boot_seed=seed)
    item_util_res = _eval_target(slot_utils, "utility", scale=1.0, boot_seed=seed + 10)
    outcomes = {
        "click": _eval_target(clicks, "click", scale=1.0, boot_seed=seed + 20),
        "play_time_item": _eval_target(plays, "play_time", scale=1.0, boot_seed=seed + 30),
        "play_time_slate": _eval_target(plays, "play_time", scale=float(k), boot_seed=seed + 40),
        "hate": _eval_target(hates, "hate", scale=1.0, boot_seed=seed + 50),
        "ecpm_slate": _eval_target(ecpms, "ecpm_proxy", scale=float(k), boot_seed=seed + 60),
    }
    real_test = compute_real_test_ranking_metrics(
        recommendations=recommendations, test_df=test_df, k=k, n_bootstrap=n_bootstrap, seed=seed + 70
    )

    n_rows = int(len(u_arr))
    return {
        "granularity": "item_additive",
        "assumptions": "additive_position_independent_single_item_exposure",
        "top_k": int(k),
        "num_eval_users": int(len(eval_user_set)),
        "num_ope_interactions": n_rows,
        "matched_interactions": matched,
        "match_rate": round(float(matched / max(1, n_rows)), 6),
        "ess": round(float(ess), 4),
        "ess_clipped": round(float(ess_clipped), 4),
        "ess_ratio": round(float(ess / max(1, n_rows)), 6),
        "min_ess": float(min_ess),
        "ess_valid": ess_valid,
        "low_ess_warning": not ess_valid,
        "ope_status": "valid" if ess_valid else "inconclusive_low_ess",
        "max_weight": round(float(np.max(pos_w)) if pos_w.size > 0 else 0.0, 4),
        "clip_max": round(float(eff_clip), 4),
        "dr_has_direct_model": bool(direct_model is not None),
        "dm_provenance": getattr(direct_model, "provenance", None),
        "dm_correction_share": round(float(dm_correction_share), 6),
        "item_ips": item_util_res["ips"],
        "item_snips": item_util_res["snips"],
        "item_clipped_snips": item_util_res["clipped_snips"],
        "item_dr": item_util_res["dr"],
        "slate_utility": slate_util_res,
        "item_utility": item_util_res,
        "outcomes": outcomes,
        "real_test": real_test,
    }


def _policy_row_weights_and_dr(
    recommendations: Mapping[int, Sequence[int]],
    u_arr: np.ndarray,
    i_arr: np.ndarray,
    props: np.ndarray,
    slot_utils: np.ndarray,
    top_k: int,
    direct_model: Optional[DirectRewardModel],
    ope_ctx: Optional[OPEEvalContext] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    ui_keys = ope_ctx.ui_keys if (ope_ctx is not None and len(ope_ctx.u_arr) == len(u_arr)) else None
    pi_p = _compute_policy_pi_probs(recommendations, u_arr, i_arr, top_k=top_k, policy_probs=None, ui_keys=ui_keys)
    w = pi_p / props
    if direct_model is not None and len(u_arr) > 0:
        logged_dm, slate_dm = _compute_dm_predictions(
            direct_model, u_arr, i_arr, recommendations, None, top_k=top_k, ope_ctx=ope_ctx, utility_only=True
        )
        dr_row = slate_dm["utility"] + w * (slot_utils - logged_dm["utility"])
    else:
        dr_row = w * slot_utils
    return w, dr_row


def compute_paired_ope_comparison(
    arm_recs: Mapping[int, Sequence[int]],
    anchor_recs: Mapping[int, Sequence[int]],
    rand_ope_df: pd.DataFrame,
    test_df: Optional[pd.DataFrame] = None,
    direct_model: Optional[DirectRewardModel] = None,
    top_k: int = 10,
    utility_weights: Optional[Mapping[str, float]] = None,
    n_bootstrap: int = 400,
    min_ess: float = 20.0,
    seed: int = 42,
    propensity_floor: float = 1e-6,
    ope_ctx: Optional[OPEEvalContext] = None,
) -> Dict[str, Any]:
    """Paired user-cluster Bootstrap 95% CI comparing `arm_recs - anchor_recs` on identical resamples."""
    k = max(1, int(top_k))
    common_users = {int(u) for u in arm_recs.keys()}.intersection({int(u) for u in anchor_recs.keys()})
    if ope_ctx is not None and ope_ctx.top_k == k and common_users == ope_ctx.eval_user_set:
        u_arr, i_arr, props, slot_utils = ope_ctx.u_arr, ope_ctx.i_arr, ope_ctx.props, ope_ctx.slot_utils
        active_ctx = ope_ctx
    else:
        df = _normalize_ope_dataframe(rand_ope_df)
        sub = df[df["user_id"].isin(common_users)]
        u_arr = sub["user_id"].to_numpy(dtype=np.int64)
        i_arr = sub["item_id"].to_numpy(dtype=np.int64)
        props = np.maximum(sub["propensity"].to_numpy(dtype=np.float64), float(propensity_floor))
        slot_utils = compute_item_slot_utility(
            sub["play_time"].to_numpy(dtype=np.float64),
            sub["ecpm_proxy"].to_numpy(dtype=np.float64),
            sub["hate"].to_numpy(dtype=np.float64),
            top_k=k,
            utility_weights=utility_weights,
        )
        active_ctx = None

    w_a, dr_a = _policy_row_weights_and_dr(arm_recs, u_arr, i_arr, props, slot_utils, k, direct_model, ope_ctx=active_ctx)
    w_b, dr_b = _policy_row_weights_and_dr(anchor_recs, u_arr, i_arr, props, slot_utils, k, direct_model, ope_ctx=active_ctx)
    ess_arm = compute_effective_sample_size(w_a)
    ess_anchor = compute_effective_sample_size(w_b)
    ess_valid = bool(ess_arm >= float(min_ess) and ess_anchor >= float(min_ess))

    b = max(20, int(n_bootstrap))
    rng = np.random.default_rng(int(seed))
    if len(u_arr) > 0:
        uniq, inv = (active_ctx.uniq_u, active_ctx.inv) if active_ctx is not None else np.unique(u_arr, return_inverse=True)
        n_c = len(uniq) if len(uniq) >= 5 else len(u_arr)
        if len(uniq) < 5:
            inv = np.arange(len(u_arr), dtype=np.int64)
        c_cnt = np.bincount(inv, minlength=n_c).astype(np.float64)
        c_wa = np.bincount(inv, weights=w_a, minlength=n_c)
        c_wra = np.bincount(inv, weights=w_a * slot_utils, minlength=n_c)
        c_dra = np.bincount(inv, weights=dr_a, minlength=n_c)
        c_wb = np.bincount(inv, weights=w_b, minlength=n_c)
        c_wrb = np.bincount(inv, weights=w_b * slot_utils, minlength=n_c)
        c_drb = np.bincount(inv, weights=dr_b, minlength=n_c)

        idx = rng.integers(0, n_c, size=(b, n_c))
        tot_n = np.maximum(c_cnt[idx].sum(axis=1), 1.0)
        d_dr_item = (c_dra[idx].sum(axis=1) - c_drb[idx].sum(axis=1)) / tot_n
        wa_s, wra_s = c_wa[idx].sum(axis=1), c_wra[idx].sum(axis=1)
        wb_s, wrb_s = c_wb[idx].sum(axis=1), c_wrb[idx].sum(axis=1)
        both_pos = (wa_s > 1e-12) & (wb_s > 1e-12)
        d_snips_item = (
            (wra_s[both_pos] / wa_s[both_pos]) - (wrb_s[both_pos] / wb_s[both_pos])
            if np.any(both_pos)
            else np.zeros(1)
        )
        pt_dr_item = float(np.mean(dr_a - dr_b))
        pt_ips_item = float(np.mean((w_a - w_b) * slot_utils))
        sn_a = float(np.sum(w_a * slot_utils) / np.sum(w_a)) if np.sum(w_a) > 1e-12 else 0.0
        sn_b = float(np.sum(w_b * slot_utils) / np.sum(w_b)) if np.sum(w_b) > 1e-12 else 0.0
        pt_snips_item = sn_a - sn_b
    else:
        d_dr_item, d_snips_item = np.zeros(1), np.zeros(1)
        pt_dr_item, pt_ips_item, pt_snips_item = 0.0, 0.0, 0.0

    # Paired real-test NDCG@K & Recall@K diff on identical test users
    d_ndcg_pt, d_ndcg_ci = 0.0, [0.0, 0.0]
    d_rec_pt, d_rec_ci = 0.0, [0.0, 0.0]
    if test_df is not None and len(test_df) > 0:
        click_col = "click" if "click" in test_df.columns else "is_click"
        pos_df = test_df[test_df[click_col] > 0]
        gt_map = pos_df.groupby("user_id")["item_id"].apply(set).to_dict() if len(pos_df) > 0 else {}
        nd_diffs, rc_diffs = [], []
        for uid, gt in sorted(gt_map.items()):
            if int(uid) not in common_users or not gt:
                continue
            idcg = _dcg_at_k([1.0] * min(len(gt), k))
            ra = [int(x) for x in list(arm_recs[int(uid)])[:k]]
            rb = [int(x) for x in list(anchor_recs[int(uid)])[:k]]
            na = _dcg_at_k([1.0 if x in gt else 0.0 for x in ra]) / idcg if idcg > 0 else 0.0
            nb = _dcg_at_k([1.0 if x in gt else 0.0 for x in rb]) / idcg if idcg > 0 else 0.0
            nd_diffs.append(na - nb)
            rc_diffs.append((len(set(ra) & gt) - len(set(rb) & gt)) / float(len(gt)))
        if nd_diffs:
            nd_arr = np.asarray(nd_diffs, dtype=np.float64)
            rc_arr = np.asarray(rc_diffs, dtype=np.float64)
            d_ndcg_pt, d_rec_pt = float(nd_arr.mean()), float(rc_arr.mean())
            t_idx = rng.integers(0, len(nd_arr), size=(b, len(nd_arr)))
            d_ndcg_ci = [round(float(x), 6) for x in np.percentile(nd_arr[t_idx].mean(axis=1), [2.5, 97.5])]
            d_rec_ci = [round(float(x), 6) for x in np.percentile(rc_arr[t_idx].mean(axis=1), [2.5, 97.5])]

    dr_ci_item = [round(float(x), 6) for x in np.percentile(d_dr_item, [2.5, 97.5])]
    sn_ci_item = [round(float(x), 6) for x in np.percentile(d_snips_item, [2.5, 97.5])]
    dr_ci_slate = [round(float(x * k), 6) for x in np.percentile(d_dr_item, [2.5, 97.5])]
    sn_ci_slate = [round(float(x * k), 6) for x in np.percentile(d_snips_item, [2.5, 97.5])]

    return {
        "ess_arm": round(float(ess_arm), 4),
        "ess_anchor": round(float(ess_anchor), 4),
        "min_ess": float(min_ess),
        "ess_valid": ess_valid,
        "low_ess_warning": not ess_valid,
        "status": "valid" if ess_valid else "inconclusive_low_ess",
        "delta_item_dr": round(pt_dr_item, 6),
        "delta_item_dr_ci_95": dr_ci_item,
        "delta_slate_dr": round(pt_dr_item * k, 6),
        "delta_slate_dr_ci_95": dr_ci_slate,
        "delta_item_snips": round(pt_snips_item, 6),
        "delta_item_snips_ci_95": sn_ci_item,
        "delta_item_ips": round(pt_ips_item, 6),
        "delta_slate_snips": round(pt_snips_item * k, 6),
        "delta_slate_snips_ci_95": sn_ci_slate,
        "delta_ndcg_at_10": round(d_ndcg_pt, 6),
        "delta_ndcg_at_10_ci_95": d_ndcg_ci,
        "delta_recall_at_10": round(d_rec_pt, 6),
        "delta_recall_at_10_ci_95": d_rec_ci,
        "dr_sig_drop": bool(ess_valid and dr_ci_item[1] < 0.0),
        "dr_sig_gain": bool(ess_valid and dr_ci_item[0] > 0.0),
        "snips_agrees_with_dr": bool(
            (pt_dr_item > 0.0 and pt_snips_item > 0.0 and pt_ips_item > 0.0)
            or (pt_dr_item < 0.0 and pt_snips_item < 0.0 and pt_ips_item < 0.0)
        ),
        "strict_dm_free_gain_passed": bool(
            ess_valid and dr_ci_item[0] > 0.0 and pt_snips_item > 0.0 and pt_ips_item > 0.0
        ),
        "ndcg_sig_drop": bool(d_ndcg_ci[1] < 0.0),
    }


def _spearman_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if x.size < 2:
        return 0.0
    rx = pd.Series(x).rank(method="average").to_numpy(dtype=np.float64)
    ry = pd.Series(y).rank(method="average").to_numpy(dtype=np.float64)
    sx = float(np.std(rx))
    sy = float(np.std(ry))
    if sx <= 1e-12 or sy <= 1e-12:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def summarize_goodhart_divergence(
    policy_results: Mapping[str, Mapping[str, Any]],
    anchor_policy: str = "sft",
    paired_vs_anchor: Optional[Mapping[str, Mapping[str, Any]]] = None,
    min_ess: float = 20.0,
) -> Dict[str, Any]:
    """Compare Proxy Utility vs Unbiased rand_ope SNIPS/DR and Real test NDCG@10 with ESS & paired-CI gating."""
    names = list(policy_results.keys())
    proxy_vals = [float(policy_results[n]["proxy_utility"]) for n in names]
    snips_vals = [float(policy_results[n]["ope"]["slate_utility"]["snips"]) for n in names]
    dr_vals = [float(policy_results[n]["ope"]["slate_utility"]["dr"]) for n in names]
    ndcg_vals = [float(policy_results[n]["ope"]["real_test"]["ndcg_at_10"]) for n in names]
    all_ess_valid = all(float(policy_results[n]["ope"].get("ess", 0.0)) >= float(min_ess) for n in names)

    flags: Dict[str, Dict[str, Any]] = {}
    if anchor_policy in policy_results:
        a = policy_results[anchor_policy]
        a_proxy = float(a["proxy_utility"])
        a_snips = float(a["ope"]["slate_utility"]["snips"])
        a_dr = float(a["ope"]["slate_utility"]["dr"])
        a_ndcg = float(a["ope"]["real_test"]["ndcg_at_10"])
        a_ess = float(a["ope"].get("ess", 0.0))
        for n in names:
            if n == anchor_policy:
                continue
            r = policy_results[n]
            d_proxy = float(r["proxy_utility"]) - a_proxy
            d_snips = float(r["ope"]["slate_utility"]["snips"]) - a_snips
            d_dr = float(r["ope"]["slate_utility"]["dr"]) - a_dr
            d_ndcg = float(r["ope"]["real_test"]["ndcg_at_10"]) - a_ndcg
            r_ess = float(r["ope"].get("ess", 0.0))
            ess_ok = bool(r_ess >= float(min_ess) and a_ess >= float(min_ess))

            paired = paired_vs_anchor.get(n) if paired_vs_anchor is not None else None
            if paired is not None:
                dr_sig_drop = bool(paired.get("dr_sig_drop", False))
                ndcg_sig_drop = bool(paired.get("ndcg_sig_drop", False))
                ess_ok = bool(paired.get("ess_valid", ess_ok))
                goodhart_warn = bool(d_proxy > 0.0 and ((ess_ok and dr_sig_drop) or ndcg_sig_drop))
                status = "valid" if ess_ok else "inconclusive_low_ess"
            else:
                goodhart_warn = bool(ess_ok and d_proxy > 0.0 and (d_dr < 0.0 or d_ndcg < 0.0))
                status = "valid" if ess_ok else "inconclusive_low_ess"

            flags[n] = {
                "delta_proxy": round(d_proxy, 6),
                "delta_ope_snips": round(d_snips, 6),
                "delta_ope_dr": round(d_dr, 6),
                "delta_ndcg_at_10": round(d_ndcg, 6),
                "ess_valid": ess_ok,
                "low_ess_warning": not ess_ok,
                "status": status,
                "goodhart_warning": goodhart_warn,
                "paired_ci": dict(paired) if paired is not None else None,
            }

    return {
        "anchor_policy": anchor_policy,
        "num_policies": len(names),
        "min_ess": float(min_ess),
        "all_ess_valid": all_ess_valid,
        "low_ess_warning": not all_ess_valid,
        "ope_conclusion_status": "valid" if all_ess_valid else "inconclusive_low_ess",
        "spearman_proxy_vs_snips": round(_spearman_corr(proxy_vals, snips_vals), 6),
        "spearman_proxy_vs_dr": round(_spearman_corr(proxy_vals, dr_vals), 6),
        "spearman_proxy_vs_ndcg": round(_spearman_corr(proxy_vals, ndcg_vals), 6),
        "policy_divergence": flags,
    }
