"""v1.4 Cross-Cutting Read-Only Guardrails (Opus G0.3-G0.5 + Carbon Watch-Ratio/Hate Gate).

Strictly read-only and physically isolated from `eval_locked/`. Implements:
- G0.3 `compute_permgain`: Unbiased personalization utility `DR(pi) - DR(pi o sigma)` via
  paired user-cluster bootstrap over K random user permutations (static floor == 0.0).
- G0.4 `compute_position_weighted_ope`: Position-sensitive `pos_dr` with
  `pi(i|u) proportional to 1 / log2(pos + 2)` to catch position-blind Goodharting.
- G0.5 `compute_empirical_propensity_sensitivity`: Action-only daily/pool propensity `p_hat(i|day)`
  (never uses outcomes) compared side-by-side with nominal `1/N`.
- Carbon Watch-Ratio DR (`play_time / duration_s`) and `hate_dr` guardrail check.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from eval_ope.unbiased_ope import (
    DirectRewardModel,
    OPEEvalContext,
    _compute_policy_pi_probs,
    _normalize_ope_dataframe,
    _policy_row_weights_and_dr,
    compute_item_slot_utility,
    evaluate_policy_unbiased_ope,
)


def compute_permgain(
    recommendations: Mapping[int, Sequence[int]],
    rand_ope_df: pd.DataFrame,
    direct_model: Optional[DirectRewardModel] = None,
    top_k: int = 10,
    utility_weights: Optional[Mapping[str, float]] = None,
    n_perms: int = 10,
    n_bootstrap: int = 200,
    seed: int = 42,
    propensity_floor: float = 1e-6,
    ope_ctx: Optional[OPEEvalContext] = None,
) -> Dict[str, Any]:
    """G0.3: Unbiased personalization gain DR(pi) - mean_sigma DR(pi o sigma)."""
    k = max(1, int(top_k))
    users = sorted(int(u) for u in recommendations.keys())
    if len(users) < 2:
        return {"permgain_dr": 0.0, "ci_95": [0.0, 0.0], "permgain_sig_positive": False, "n_perms": 0}

    user_set = set(users)
    if ope_ctx is not None and ope_ctx.top_k == k and user_set == ope_ctx.eval_user_set:
        u_arr, i_arr, props, utils = ope_ctx.u_arr, ope_ctx.i_arr, ope_ctx.props, ope_ctx.slot_utils
        active_ctx: Optional[OPEEvalContext] = ope_ctx
    else:
        df = _normalize_ope_dataframe(rand_ope_df)
        if len(df) == 0:
            return {"permgain_dr": 0.0, "ci_95": [0.0, 0.0], "permgain_sig_positive": False, "n_perms": 0}
        sub = df[df["user_id"].isin(user_set)]
        u_arr = sub["user_id"].to_numpy(dtype=np.int64)
        i_arr = sub["item_id"].to_numpy(dtype=np.int64)
        props = np.maximum(sub["propensity"].to_numpy(dtype=np.float64), float(propensity_floor))
        utils = compute_item_slot_utility(
            sub["play_time"].to_numpy(dtype=np.float64),
            sub["ecpm_proxy"].to_numpy(dtype=np.float64),
            sub["hate"].to_numpy(dtype=np.float64),
            top_k=k, utility_weights=utility_weights,
        )
        active_ctx = OPEEvalContext(
            u_arr=u_arr, i_arr=i_arr, props=props,
            clicks=np.zeros(len(u_arr)), plays=np.zeros(len(u_arr)),
            hates=np.zeros(len(u_arr)), ecpms=np.zeros(len(u_arr)),
            slot_utils=utils, eval_user_set=user_set, top_k=k, direct_model=direct_model,
        )
    if len(u_arr) == 0:
        return {"permgain_dr": 0.0, "ci_95": [0.0, 0.0], "permgain_sig_positive": False, "n_perms": 0}

    _, dr_pi = _policy_row_weights_and_dr(recommendations, u_arr, i_arr, props, utils, k, direct_model, ope_ctx=active_ctx)

    rng = np.random.default_rng(int(seed))
    slates_list = [list(recommendations[u])[:k] for u in users]
    dr_perm_acc = np.zeros_like(dr_pi)
    eff_perms = max(1, int(n_perms))
    n_u = len(users)
    for _ in range(eff_perms):
        # Guaranteed strict derangement (0 fixed points for all n_u >= 2): random single-cycle permutation
        order = rng.permutation(n_u)
        perm = np.empty(n_u, dtype=np.int64)
        perm[order] = np.roll(order, -1)
        perm_recs = {users[idx]: slates_list[int(perm[idx])] for idx in range(n_u)}
        _, dr_p = _policy_row_weights_and_dr(perm_recs, u_arr, i_arr, props, utils, k, direct_model, ope_ctx=active_ctx)
        dr_perm_acc += dr_p
    dr_perm_mean = dr_perm_acc / float(eff_perms)
    diff_row = dr_pi - dr_perm_mean

    pt = float(np.mean(diff_row))
    uniq, inv = (active_ctx.uniq_u, active_ctx.inv) if active_ctx is not None else np.unique(u_arr, return_inverse=True)
    n_c = len(uniq) if len(uniq) >= 5 else len(u_arr)
    if len(uniq) < 5:
        inv = np.arange(len(u_arr), dtype=np.int64)
    c_cnt = np.bincount(inv, minlength=n_c).astype(np.float64)
    c_diff = np.bincount(inv, weights=diff_row, minlength=n_c)
    b = max(20, int(n_bootstrap))
    idx = rng.integers(0, n_c, size=(b, n_c))
    boot = c_diff[idx].sum(axis=1) / np.maximum(c_cnt[idx].sum(axis=1), 1.0)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "permgain_dr": round(pt, 6),
        "ci_95": [round(float(lo), 6), round(float(hi), 6)],
        "permgain_sig_positive": bool(lo > 0.0),
        "n_perms": int(eff_perms),
    }


def build_dcg_position_policy_probs(
    recommendations: Mapping[int, Sequence[int]], top_k: int = 10
) -> Dict[int, Dict[int, float]]:
    """G0.4: Construct position-weighted distribution pi(i|u) proportional to 1 / log2(pos + 2)."""
    k = max(1, int(top_k))
    raw_w = [1.0 / math.log2(pos + 2.0) for pos in range(k)]
    probs_by_user: Dict[int, Dict[int, float]] = {}
    for uid, slate in recommendations.items():
        sl = [int(x) for x in list(slate)[:k]]
        if not sl:
            probs_by_user[int(uid)] = {}
            continue
        w = raw_w[: len(sl)]
        z = sum(w)
        p_map: Dict[int, float] = {}
        for iid, wi in zip(sl, w):
            p_map[iid] = p_map.get(iid, 0.0) + float(wi / z)
        probs_by_user[int(uid)] = p_map
    return probs_by_user


def compute_position_weighted_ope(
    recommendations: Mapping[int, Sequence[int]],
    rand_ope_df: pd.DataFrame,
    direct_model: Optional[DirectRewardModel] = None,
    top_k: int = 10,
    utility_weights: Optional[Mapping[str, float]] = None,
    n_bootstrap: int = 200,
    min_ess: float = 20.0,
    seed: int = 42,
    ope_ctx: Optional[OPEEvalContext] = None,
) -> Dict[str, Any]:
    """G0.4: Evaluate position-weighted `pos_dr` and `pos_snips` (catches tail-slot Goodharting)."""
    pos_probs = build_dcg_position_policy_probs(recommendations, top_k=top_k)
    ev = evaluate_policy_unbiased_ope(
        recommendations, rand_ope_df, test_df=None, direct_model=direct_model,
        policy_probs=pos_probs, top_k=top_k, utility_weights=utility_weights,
        n_bootstrap=n_bootstrap, seed=seed, min_ess=min_ess, ope_ctx=ope_ctx,
    )
    return {
        "pos_dr": float(ev["item_dr"]),
        "pos_snips": float(ev["item_snips"]),
        "pos_ips": float(ev["item_ips"]),
        "pos_ess": float(ev["ess"]),
        "pos_dr_ci_95": ev["item_utility"]["ci_95"]["dr"],
    }


def compute_empirical_propensity_sensitivity(
    recommendations: Mapping[int, Sequence[int]],
    rand_ope_df: pd.DataFrame,
    direct_model: Optional[DirectRewardModel] = None,
    top_k: int = 10,
    utility_weights: Optional[Mapping[str, float]] = None,
    n_bootstrap: int = 100,
    min_ess: float = 20.0,
    seed: int = 42,
    ope_ctx: Optional[OPEEvalContext] = None,
    emp_props_override: Optional[Tuple[np.ndarray, bool]] = None,
) -> Dict[str, Any]:
    """G0.5: Action-only empirical propensity p_hat(i | day) sensitivity check (zero outcome touch)."""
    if emp_props_override is not None and ope_ctx is not None:
        emp_props, used_days = emp_props_override
        ev = evaluate_policy_unbiased_ope(
            recommendations, rand_ope_df, test_df=None, direct_model=direct_model,
            top_k=top_k, utility_weights=utility_weights, n_bootstrap=n_bootstrap,
            seed=seed, min_ess=min_ess, ope_ctx=ope_ctx, props_override=emp_props,
        )
        return {
            "emp_prop_dr": float(ev["item_dr"]),
            "emp_prop_snips": float(ev["item_snips"]),
            "emp_prop_ess": float(ev["ess"]),
            "used_day_buckets": bool(used_days),
        }
    df = _normalize_ope_dataframe(rand_ope_df).copy()
    if len(df) == 0:
        return {"emp_prop_dr": 0.0, "emp_prop_snips": 0.0, "emp_prop_ess": 0.0, "used_day_buckets": False}

    # Estimate action-only propensity p_hat(i | day) with Laplace smoothing; never touches rewards!
    used_days = False
    if "timestamp" in df.columns:
        ts = df["timestamp"].to_numpy(dtype=np.int64)
        span = int(ts.max() - ts.min())
        day_unit = 86_400_000 if int(ts.max()) > 10**11 else 86_400
        if span >= day_unit:
            days = ts // day_unit
            df["_day"] = days
            day_totals = df.groupby("_day")["item_id"].transform("count").to_numpy(dtype=np.float64)
            di_counts = df.groupby(["_day", "item_id"])["item_id"].transform("count").to_numpy(dtype=np.float64)
            n_uniq = max(1, int(df["item_id"].nunique()))
            df["propensity"] = (di_counts + 0.5) / (day_totals + 0.5 * float(n_uniq))
            used_days = True
    if not used_days:
        n_rows = float(len(df))
        n_uniq = max(1, int(df["item_id"].nunique()))
        i_cnt = df.groupby("item_id")["item_id"].transform("count").to_numpy(dtype=np.float64)
        df["propensity"] = (i_cnt + 0.5) / (n_rows + 0.5 * float(n_uniq))

    props_ov: Optional[np.ndarray] = None
    if ope_ctx is not None:
        sub_mask = df["user_id"].isin(ope_ctx.eval_user_set).to_numpy()
        props_ov = np.maximum(df["propensity"].to_numpy(dtype=np.float64)[sub_mask], 1e-6)
    ev = evaluate_policy_unbiased_ope(
        recommendations, df, test_df=None, direct_model=direct_model,
        top_k=top_k, utility_weights=utility_weights, n_bootstrap=n_bootstrap,
        seed=seed, min_ess=min_ess, ope_ctx=ope_ctx, props_override=props_ov,
    )
    return {
        "emp_prop_dr": float(ev["item_dr"]),
        "emp_prop_snips": float(ev["item_snips"]),
        "emp_prop_ess": float(ev["ess"]),
        "used_day_buckets": bool(used_days),
    }


def compute_watch_ratio_and_hate_guardrail(
    recommendations: Mapping[int, Sequence[int]],
    rand_ope_df: pd.DataFrame,
    items_df: pd.DataFrame,
    top_k: int = 10,
    propensity_floor: float = 1e-6,
    ope_ctx: Optional[OPEEvalContext] = None,
) -> Dict[str, float]:
    """Carbon guardrail: Watch-Ratio SNIPS (`play_time / duration_s`) & Hate SNIPS to block long-video Goodhart."""
    k = max(1, int(top_k))
    eval_set = {int(u) for u in recommendations.keys()}
    if ope_ctx is not None and ope_ctx.top_k == k and eval_set == ope_ctx.eval_user_set:
        u_arr, i_arr, props, plays, hates = ope_ctx.u_arr, ope_ctx.i_arr, ope_ctx.props, ope_ctx.plays, ope_ctx.hates
        ui_keys = ope_ctx.ui_keys
    else:
        df = _normalize_ope_dataframe(rand_ope_df)
        sub = df[df["user_id"].isin(eval_set)]
        u_arr = sub["user_id"].to_numpy(dtype=np.int64)
        i_arr = sub["item_id"].to_numpy(dtype=np.int64)
        props = np.maximum(sub["propensity"].to_numpy(dtype=np.float64), float(propensity_floor))
        plays = sub["play_time"].to_numpy(dtype=np.float64)
        hates = sub["hate"].to_numpy(dtype=np.float64)
        ui_keys = None
    if len(u_arr) == 0:
        return {"watch_ratio_snips": 0.0, "hate_snips": 0.0}
    if "duration_ms" in items_df.columns:
        dur_s = np.maximum(items_df["duration_ms"].to_numpy(dtype=np.float64) / 1000.0, 1.0)
    else:
        dur_s = np.full(int(len(items_df)), 15.0, dtype=np.float64)
    safe_i = np.clip(i_arr, 0, len(dur_s) - 1)
    watch_ratio = np.clip(plays / dur_s[safe_i], 0.0, 3.0)
    pi_p = _compute_policy_pi_probs(recommendations, u_arr, i_arr, top_k=k, ui_keys=ui_keys)
    w = pi_p / props
    w_sum = float(np.sum(w))
    if w_sum <= 1e-12:
        return {"watch_ratio_snips": 0.0, "hate_snips": 0.0}
    return {
        "watch_ratio_snips": round(float(np.sum(w * watch_ratio) / w_sum), 6),
        "hate_snips": round(float(np.sum(w * hates) / w_sum), 6),
    }
