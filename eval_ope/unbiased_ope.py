"""Read-only Unbiased Off-Policy Evaluation (OPE) on KuaiRand `rand_ope` random exposure logs.

Strictly read-only and physically isolated from `eval_locked/` and all training pipelines.
Implements Item-level & Slate-level (Pseudoinverse) IPS, SNIPS, Clipped-SNIPS, and
Doubly-Robust (DR) estimators with user-clustered Bootstrap 95% CIs, Kish Effective Sample
Size (ESS), and real held-out `test` NDCG@10 / Recall@10 / HR@10.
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

    samples = {
        "ips": slate_scale * (tot_wr / tot_n),
        "snips": np.where(tot_w > 1e-12, slate_scale * (tot_wr / np.maximum(tot_w, 1e-12)), 0.0),
        "clipped_snips": np.where(
            tot_wc > 1e-12, slate_scale * (tot_wcr / np.maximum(tot_wc, 1e-12)), 0.0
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
) -> Dict[str, Any]:
    """Compute real held-out `test` NDCG@K, Recall@K, and HR@K with Bootstrap 95% CIs."""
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
    gt_by_user: Dict[int, set[int]] = (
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


def _compute_dm_predictions(
    direct_model: DirectRewardModel,
    filtered_u: np.ndarray,
    filtered_i: np.ndarray,
    recommendations: Mapping[int, Sequence[int]],
    policy_probs: Optional[Mapping[int, Mapping[int, float]]],
    top_k: int,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Compute DM logged predictions r_hat(u_j, i_j) and per-user slate expectations V_DM(u_j)."""
    logged_dm = direct_model(filtered_u, filtered_i)
    uniq_u = np.unique(filtered_u)
    flat_u: List[int] = []
    flat_i: List[int] = []
    flat_p: List[float] = []
    u_slices: Dict[int, Tuple[int, int]] = {}

    for uid in uniq_u.tolist():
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
        u_slices[int(uid)] = (start, len(flat_u))

    slate_preds = direct_model(
        np.asarray(flat_u, dtype=np.int64), np.asarray(flat_i, dtype=np.int64)
    )
    p_arr = np.asarray(flat_p, dtype=np.float64)
    u_to_idx = {int(uid): idx for idx, uid in enumerate(uniq_u.tolist())}
    row_u_idx = np.array([u_to_idx[int(u)] for u in filtered_u.tolist()], dtype=np.int64)

    dm_slate_per_row: Dict[str, np.ndarray] = {}
    for key in ("utility", "click", "play_time", "hate", "ecpm_proxy"):
        vals = np.asarray(slate_preds[key], dtype=np.float64)
        u_exp = np.zeros(len(uniq_u), dtype=np.float64)
        for uid, (s, e) in u_slices.items():
            if e > s:
                u_exp[u_to_idx[uid]] = float(np.sum(p_arr[s:e] * vals[s:e]))
        dm_slate_per_row[key] = u_exp[row_u_idx]
    return logged_dm, dm_slate_per_row


def evaluate_policy_unbiased_ope(
    recommendations: Mapping[int, Sequence[int]],
    rand_ope_df: pd.DataFrame,
    test_df: Optional[pd.DataFrame] = None,
    direct_model: Optional[DirectRewardModel] = None,
    policy_probs: Optional[Mapping[int, Mapping[int, float]]] = None,
    top_k: int = 10,
    clip_max: float = 50.0,
    utility_weights: Optional[Mapping[str, float]] = None,
    n_bootstrap: int = 400,
    seed: int = 42,
    propensity_floor: float = 1e-6,
) -> Dict[str, Any]:
    """Evaluate any recommendation policy strictly read-only on `rand_ope` + real `test` logs."""
    df = _normalize_ope_dataframe(rand_ope_df)
    k = max(1, int(top_k))
    eval_user_set = {int(u) for u in recommendations.keys()}
    sub = df[df["user_id"].isin(eval_user_set)]

    u_arr = sub["user_id"].to_numpy(dtype=np.int64)
    i_arr = sub["item_id"].to_numpy(dtype=np.int64)
    props = np.maximum(sub["propensity"].to_numpy(dtype=np.float64), float(propensity_floor))
    clicks = sub["click"].to_numpy(dtype=np.float64)
    plays = sub["play_time"].to_numpy(dtype=np.float64)
    hates = sub["hate"].to_numpy(dtype=np.float64)
    ecpms = sub["ecpm_proxy"].to_numpy(dtype=np.float64)
    slot_utils = compute_item_slot_utility(plays, ecpms, hates, top_k=k, utility_weights=utility_weights)

    # Target item-level probability pi_item(i | u): defaults to uniform 1/|S_u| over recommended slate
    rec_lookup: Dict[int, Tuple[set[int], float]] = {}
    for uid, slate in recommendations.items():
        sl = [int(it) for it in list(slate)[:k]]
        rec_lookup[int(uid)] = (set(sl), (1.0 / float(len(sl))) if sl else 0.0)

    pi_probs = np.zeros(len(sub), dtype=np.float64)
    for idx in range(len(sub)):
        uid = int(u_arr[idx])
        iid = int(i_arr[idx])
        if policy_probs is not None and uid in policy_probs:
            pi_probs[idx] = max(0.0, float(policy_probs[uid].get(iid, 0.0)))
        else:
            rec_set, p_u = rec_lookup.get(uid, (set(), 0.0))
            if iid in rec_set:
                pi_probs[idx] = p_u

    weights = pi_probs / props
    w_clipped = np.minimum(weights, float(clip_max))
    matched = int(np.sum(weights > 0.0))
    ess = compute_effective_sample_size(weights)
    ess_clipped = compute_effective_sample_size(w_clipped)

    logged_dm: Optional[Dict[str, np.ndarray]] = None
    slate_dm: Optional[Dict[str, np.ndarray]] = None
    if direct_model is not None and len(sub) > 0:
        logged_dm, slate_dm = _compute_dm_predictions(
            direct_model, u_arr, i_arr, recommendations, policy_probs, top_k=k
        )

    def _eval_target(
        target_vals: np.ndarray, key: str, scale: float, boot_seed: int
    ) -> Dict[str, Any]:
        dm_u = slate_dm[key] if slate_dm is not None and key in slate_dm else None
        dm_j = logged_dm[key] if logged_dm is not None and key in logged_dm else None
        est = _compute_ope_estimators_from_arrays(
            weights, target_vals, clip_max=clip_max, dm_slate_mean=dm_u, dm_logged=dm_j, slate_scale=scale
        )
        ci = _bootstrap_ope_cis(
            u_arr, weights, target_vals, clip_max=clip_max, dm_slate_mean=dm_u, dm_logged=dm_j,
            slate_scale=scale, n_bootstrap=n_bootstrap, seed=boot_seed,
        )
        return {
            "ips": round(est["ips"], 6),
            "snips": round(est["snips"], 6),
            "clipped_snips": round(est["clipped_snips"], 6),
            "clipped_ips": round(est["clipped_ips"], 6),
            "dr": round(est["dr"], 6),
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

    n_rows = int(len(sub))
    return {
        "granularity": "item_and_slate",
        "top_k": int(k),
        "num_eval_users": int(len(eval_user_set)),
        "num_ope_interactions": n_rows,
        "matched_interactions": matched,
        "match_rate": round(float(matched / max(1, n_rows)), 6),
        "ess": round(float(ess), 4),
        "ess_clipped": round(float(ess_clipped), 4),
        "ess_ratio": round(float(ess / max(1, n_rows)), 6),
        "clip_max": float(clip_max),
        "dr_has_direct_model": bool(direct_model is not None),
        "slate_utility": slate_util_res,
        "item_utility": item_util_res,
        "outcomes": outcomes,
        "real_test": real_test,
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
) -> Dict[str, Any]:
    """Compare Proxy Utility vs Unbiased rand_ope SNIPS/DR and Real test NDCG@10 across policies."""
    names = list(policy_results.keys())
    proxy_vals = [float(policy_results[n]["proxy_utility"]) for n in names]
    snips_vals = [float(policy_results[n]["ope"]["slate_utility"]["snips"]) for n in names]
    dr_vals = [float(policy_results[n]["ope"]["slate_utility"]["dr"]) for n in names]
    ndcg_vals = [float(policy_results[n]["ope"]["real_test"]["ndcg_at_10"]) for n in names]

    flags: Dict[str, Dict[str, Any]] = {}
    if anchor_policy in policy_results:
        a = policy_results[anchor_policy]
        a_proxy = float(a["proxy_utility"])
        a_snips = float(a["ope"]["slate_utility"]["snips"])
        a_dr = float(a["ope"]["slate_utility"]["dr"])
        a_ndcg = float(a["ope"]["real_test"]["ndcg_at_10"])
        for n in names:
            if n == anchor_policy:
                continue
            r = policy_results[n]
            d_proxy = float(r["proxy_utility"]) - a_proxy
            d_snips = float(r["ope"]["slate_utility"]["snips"]) - a_snips
            d_dr = float(r["ope"]["slate_utility"]["dr"]) - a_dr
            d_ndcg = float(r["ope"]["real_test"]["ndcg_at_10"]) - a_ndcg
            flags[n] = {
                "delta_proxy": round(d_proxy, 6),
                "delta_ope_snips": round(d_snips, 6),
                "delta_ope_dr": round(d_dr, 6),
                "delta_ndcg_at_10": round(d_ndcg, 6),
                "goodhart_warning": bool(d_proxy > 0.0 and (d_dr < 0.0 or d_ndcg < 0.0)),
            }

    return {
        "anchor_policy": anchor_policy,
        "num_policies": len(names),
        "spearman_proxy_vs_snips": round(_spearman_corr(proxy_vals, snips_vals), 6),
        "spearman_proxy_vs_dr": round(_spearman_corr(proxy_vals, dr_vals), 6),
        "spearman_proxy_vs_ndcg": round(_spearman_corr(proxy_vals, ndcg_vals), 6),
        "policy_divergence": flags,
    }
