"""Gate -1 & Gate 0 0-GPU OPE Audits: Support/Propensity, Global Top-10 Floors, and Pooled Cross-Fit OPE."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from eval_ope.unbiased_ope import (
    DEFAULT_UTILITY_WEIGHTS,
    DirectRewardModel,
    _bootstrap_ope_cis,
    _compute_ope_estimators_from_arrays,
    _normalize_ope_dataframe,
    _policy_row_weights_and_dr,
    compute_effective_sample_size,
    compute_item_slot_utility,
)
from models.genrec.trie import _select_ad_positions


def _chi2_uniformity_test(counts: np.ndarray) -> Dict[str, Any]:
    """Pearson chi-square goodness-of-fit test against a discrete uniform distribution."""
    c = np.asarray(counts, dtype=np.float64)
    k = int(c.size)
    total = float(c.sum())
    if k <= 1 or total <= 0.0:
        return {"chi2_stat": 0.0, "dof": max(0, k - 1), "p_value": 1.0, "is_uniform_p05": True}
    expected = total / float(k)
    chi2_stat = float(np.sum(((c - expected) ** 2) / expected))
    dof = k - 1
    try:
        from scipy.stats import chi2

        p_val = float(chi2.sf(chi2_stat, df=dof))
    except Exception:
        # Wilson-Hilferty normal approximation fallback
        z = ((chi2_stat / dof) ** (1.0 / 3.0) - (1.0 - 2.0 / (9.0 * dof))) / math.sqrt(2.0 / (9.0 * dof))
        p_val = float(0.5 * math.erfc(z / math.sqrt(2.0)))
    return {
        "chi2_stat": round(chi2_stat, 4),
        "dof": int(dof),
        "p_value": float(p_val),
        "is_uniform_p05": bool(p_val >= 0.05),
    }


def audit_rand_support_and_propensity(
    rand_cal_df: pd.DataFrame,
    rand_ope_df: pd.DataFrame,
    num_items: int,
    recommendations_by_arm: Optional[Mapping[str, Mapping[int, Sequence[int]]]] = None,
    top_k: int = 10,
    utility_weights: Optional[Mapping[str, float]] = None,
    propensity_floor: float = 1e-6,
) -> Dict[str, Any]:
    """Gate -1 (0-GPU): Audit item support, propensity uniformity, user uniformity, and arm ESS gaps."""
    cal = _normalize_ope_dataframe(rand_cal_df)
    ope = _normalize_ope_dataframe(rand_ope_df)
    n_items = max(1, int(num_items))
    n_cal, n_ope = int(len(cal)), int(len(ope))

    c_cal = np.bincount(cal["item_id"].to_numpy(dtype=np.int64), minlength=n_items) if n_cal > 0 else np.zeros(n_items, dtype=np.int64)
    c_ope = np.bincount(ope["item_id"].to_numpy(dtype=np.int64), minlength=n_items) if n_ope > 0 else np.zeros(n_items, dtype=np.int64)
    q_cal = c_cal.astype(np.float64) / float(max(1, n_cal))
    nominal_q = 1.0 / float(n_items)

    zero_cal = np.flatnonzero(c_cal == 0)
    zero_ope = np.flatnonzero(c_ope == 0)
    pos_cal = c_cal[c_cal > 0]
    pos_ope = c_ope[c_ope > 0]

    u_counts_ope = ope["user_id"].value_counts().to_numpy(dtype=np.float64) if n_ope > 0 else np.zeros(0, dtype=np.float64)
    u_mean = float(u_counts_ope.mean()) if u_counts_ope.size > 0 else 0.0
    u_std = float(u_counts_ope.std()) if u_counts_ope.size > 0 else 0.0

    support_pool_ope = max(1, int(n_items - zero_ope.size))
    support_pool_cal = max(1, int(n_items - zero_cal.size))
    emp_q_floor = max(float(propensity_floor), 0.5 / float(max(1, n_cal)))

    arm_audits: Dict[str, Dict[str, Any]] = {}
    if recommendations_by_arm:
        k = max(1, int(top_k))
        for arm_name, recs in recommendations_by_arm.items():
            eval_users = {int(u) for u in recs.keys()}
            sub = ope[ope["user_id"].isin(eval_users)]
            u_arr = sub["user_id"].to_numpy(dtype=np.int64)
            i_arr = sub["item_id"].to_numpy(dtype=np.int64)
            props_nom = np.maximum(sub["propensity"].to_numpy(dtype=np.float64), float(propensity_floor))
            props_emp = np.maximum(q_cal[i_arr], emp_q_floor) if len(i_arr) > 0 else np.zeros(0)
            utils = compute_item_slot_utility(
                sub["play_time"].to_numpy(dtype=np.float64),
                sub["ecpm_proxy"].to_numpy(dtype=np.float64),
                sub["hate"].to_numpy(dtype=np.float64),
                top_k=k, utility_weights=utility_weights,
            ) if len(sub) > 0 else np.zeros(0)

            slate_lens = [len(list(sl)[:k]) for sl in recs.values()]
            dup_slots = sum(len(list(sl)[:k]) - len(set(int(x) for x in list(sl)[:k])) for sl in recs.values())
            all_rec_items = [int(it) for sl in recs.values() for it in list(sl)[:k]]
            rec_arr = np.asarray(all_rec_items, dtype=np.int64)
            zero_cal_frac = float(np.mean(c_cal[rec_arr] == 0)) if rec_arr.size > 0 else 0.0
            zero_ope_frac = float(np.mean(c_ope[rec_arr] == 0)) if rec_arr.size > 0 else 0.0
            mean_q_ratio = float(np.mean(q_cal[rec_arr] / nominal_q)) if rec_arr.size > 0 else 0.0

            rec_lookup = {int(u): (set(int(x) for x in list(sl)[:k]), 1.0 / max(1, len(list(sl)[:k]))) for u, sl in recs.items()}
            pi_p = np.array(
                [rec_lookup[int(u)][1] if int(i) in rec_lookup[int(u)][0] else 0.0 for u, i in zip(u_arr, i_arr)],
                dtype=np.float64,
            ) if len(u_arr) > 0 else np.zeros(0)
            w_nom = pi_p / props_nom if len(u_arr) > 0 else np.zeros(0)
            w_emp = pi_p / props_emp if len(u_arr) > 0 else np.zeros(0)
            obs_hits = int(np.sum(pi_p > 0.0))
            exp_hits = float(len(sub) * k) / float(n_items)
            exp_hits_pool = float(len(sub) * k) / float(support_pool_ope)
            exp_hits_emp = float(len(sub) * k) * (float(np.mean(q_cal[rec_arr])) if rec_arr.size > 0 else nominal_q)
            z_hits = (float(obs_hits) - exp_hits) / math.sqrt(max(1.0, exp_hits))
            z_hits_pool = (float(obs_hits) - exp_hits_pool) / math.sqrt(max(1.0, exp_hits_pool))
            z_hits_emp = (float(obs_hits) - exp_hits_emp) / math.sqrt(max(1.0, exp_hits_emp))
            snips_nom = float(np.sum(w_nom * utils) / np.sum(w_nom)) if np.sum(w_nom) > 1e-12 else 0.0
            snips_emp = float(np.sum(w_emp * utils) / np.sum(w_emp)) if np.sum(w_emp) > 1e-12 else 0.0
            arm_audits[arm_name] = {
                "mean_slate_len": round(float(np.mean(slate_lens)) if slate_lens else 0.0, 3),
                "duplicate_item_slots": int(dup_slots),
                "has_duplicate_items": bool(dup_slots > 0),
                "expected_hits_uniform": round(exp_hits, 2),
                "expected_hits_support_pool": round(exp_hits_pool, 2),
                "expected_hits_empirical_cal_q": round(exp_hits_emp, 2),
                "observed_hits": obs_hits,
                "hit_z_score": round(z_hits, 3),
                "hit_z_score_support_pool": round(z_hits_pool, 3),
                "hit_z_score_empirical_cal_q": round(z_hits_emp, 3),
                "ess_nominal": round(compute_effective_sample_size(w_nom), 3),
                "ess_empirical_cal_q": round(compute_effective_sample_size(w_emp), 3),
                "zero_support_cal_slate_frac": round(zero_cal_frac, 6),
                "zero_support_ope_slate_frac": round(zero_ope_frac, 6),
                "mean_cal_propensity_ratio": round(mean_q_ratio, 4),
                "item_snips_nominal": round(snips_nom, 6),
                "item_snips_empirical_cal_q": round(snips_emp, 6),
                "support_gap_warning": bool(z_hits < -3.0 or zero_cal_frac > 0.05 or dup_slots > 0),
            }

    return {
        "num_items": n_items,
        "support_pool_size_cal": support_pool_cal,
        "support_pool_size_ope": support_pool_ope,
        "support_denominator_mismatch": int(n_items - support_pool_ope),
        "support_pool_propensity": round(1.0 / float(support_pool_ope), 8),
        "num_rand_cal_rows": n_cal,
        "num_rand_ope_rows": n_ope,
        "nominal_propensity": round(nominal_q, 8),
        "item_support_cal": {
            "positive_support_items": int(n_items - zero_cal.size),
            "zero_support_items": int(zero_cal.size),
            "support_coverage": round(float((n_items - zero_cal.size) / n_items), 6),
            "count_mean": round(float(c_cal.mean()), 4),
            "count_std": round(float(c_cal.std()), 4),
            "count_cv": round(float(c_cal.std() / max(c_cal.mean(), 1e-12)), 4),
            "count_min": int(c_cal.min()),
            "count_max": int(c_cal.max()),
            "chi2_all_items": _chi2_uniformity_test(c_cal),
            "chi2_positive_items": _chi2_uniformity_test(pos_cal),
        },
        "item_support_ope": {
            "positive_support_items": int(n_items - zero_ope.size),
            "zero_support_items": int(zero_ope.size),
            "support_coverage": round(float((n_items - zero_ope.size) / n_items), 6),
            "count_mean": round(float(c_ope.mean()), 4),
            "count_std": round(float(c_ope.std()), 4),
            "count_cv": round(float(c_ope.std() / max(c_ope.mean(), 1e-12)), 4),
            "chi2_all_items": _chi2_uniformity_test(c_ope),
            "chi2_positive_items": _chi2_uniformity_test(pos_ope),
        },
        "user_exposure_ope": {
            "num_unique_users": int(u_counts_ope.size),
            "mean_exposures_per_user": round(u_mean, 4),
            "std_exposures_per_user": round(u_std, 4),
            "cv_exposures_per_user": round(float(u_std / max(u_mean, 1e-12)), 4),
            "min_exposures_per_user": int(u_counts_ope.min()) if u_counts_ope.size > 0 else 0,
            "max_exposures_per_user": int(u_counts_ope.max()) if u_counts_ope.size > 0 else 0,
        },
        "arm_audits": arm_audits,
    }


def _build_nonconsec_global_slate(
    item_scores: np.ndarray,
    item_is_ad: np.ndarray,
    top_k: int = 10,
    target_ad_slots: int = 2,
) -> List[int]:
    """Select a global Top-K slate with non-consecutive ad slots matching the locked AdRatio budget."""
    k = max(1, int(top_k))
    scores = np.asarray(item_scores, dtype=np.float64)
    is_ad = np.asarray(item_is_ad, dtype=np.int64)
    org_ids = np.flatnonzero(is_ad == 0)
    ad_ids = np.flatnonzero(is_ad == 1)
    org_ranked = org_ids[np.argsort(-scores[org_ids], kind="mergesort")].tolist()
    ad_ranked = ad_ids[np.argsort(-scores[ad_ids], kind="mergesort")].tolist()

    n_ads = min(int(target_ad_slots), len(ad_ranked), (k + 1) // 2)
    ad_positions = _select_ad_positions(k, n_ads, ad_slot_strategy="fixed_interleave")
    slate: List[int] = []
    oi, ai = 0, 0
    for pos in range(k):
        if pos in ad_positions and ai < len(ad_ranked):
            slate.append(int(ad_ranked[ai]))
            ai += 1
        elif oi < len(org_ranked):
            slate.append(int(org_ranked[oi]))
            oi += 1
        elif ai < len(ad_ranked):
            slate.append(int(ad_ranked[ai]))
            ai += 1
    return slate[:k]


def build_global_top10_floor_recommendations(
    eval_users: Sequence[int],
    items_df: pd.DataFrame,
    rand_cal_df: Optional[pd.DataFrame] = None,
    train_df: Optional[pd.DataFrame] = None,
    mode: str = "rand_cal_eb_utility",
    top_k: int = 10,
    target_ad_slots: int = 2,
    eb_prior: float = 20.0,
    utility_weights: Optional[Mapping[str, float]] = None,
) -> Tuple[Dict[int, List[int]], Dict[str, Any]]:
    """Build 0-GPU non-personalized Global Top-K static floor strictly without touching `rand_ope`."""
    num_items = int(len(items_df))
    item_is_ad = items_df["is_ad"].to_numpy(dtype=np.int64)
    k = max(1, int(top_k))
    p = max(1.0, float(eb_prior))
    m = str(mode).lower()

    if m == "rand_cal_eb_utility":
        if rand_cal_df is None or len(rand_cal_df) == 0:
            raise ValueError("rand_cal_df is required for mode='rand_cal_eb_utility'.")
        cal = _normalize_ope_dataframe(rand_cal_df)
        i_ids = cal["item_id"].to_numpy(dtype=np.int64)
        utils = compute_item_slot_utility(
            cal["play_time"].to_numpy(dtype=np.float64),
            cal["ecpm_proxy"].to_numpy(dtype=np.float64),
            cal["hate"].to_numpy(dtype=np.float64),
            top_k=k, utility_weights=utility_weights,
        )
        cnt = np.bincount(i_ids, minlength=num_items).astype(np.float64)
        s_u = np.bincount(i_ids, weights=utils, minlength=num_items)
        scores = (s_u + p * float(utils.mean())) / (cnt + p)
        source_split = "rand_cal"
    elif m == "popularity":
        if train_df is not None and len(train_df) > 0:
            i_ids = train_df["item_id"].to_numpy(dtype=np.int64)
            scores = np.bincount(i_ids, minlength=num_items).astype(np.float64)
            source_split = "train"
        elif "popularity" in items_df.columns:
            scores = items_df["popularity"].to_numpy(dtype=np.float64)
            source_split = "items_metadata"
        else:
            scores = np.zeros(num_items, dtype=np.float64)
            source_split = "fallback"
    elif m == "watch_time":
        ref_df = train_df if (train_df is not None and len(train_df) > 0) else rand_cal_df
        if ref_df is None or len(ref_df) == 0:
            raise ValueError("train_df or rand_cal_df is required for mode='watch_time'.")
        i_ids = ref_df["item_id"].to_numpy(dtype=np.int64)
        plays = ref_df["play_time"].to_numpy(dtype=np.float64)
        cnt = np.bincount(i_ids, minlength=num_items).astype(np.float64)
        s_p = np.bincount(i_ids, weights=plays, minlength=num_items)
        scores = (s_p + p * float(plays.mean())) / (cnt + p)
        source_split = "train" if (train_df is not None and len(train_df) > 0) else "rand_cal"
    elif m == "duration":
        col = "duration_ms" if "duration_ms" in items_df.columns else "video_duration"
        scores = items_df[col].fillna(0.0).to_numpy(dtype=np.float64) if col in items_df.columns else np.zeros(num_items)
        source_split = "items_static"
    else:
        raise ValueError(f"Unsupported global floor mode={mode!r}")

    slate = _build_nonconsec_global_slate(scores, item_is_ad, top_k=k, target_ad_slots=target_ad_slots)
    recs = {int(u): list(slate) for u in eval_users}
    ad_cnt = int(sum(int(item_is_ad[iid]) for iid in slate))
    consec = sum(1 for a, b in zip(slate, slate[1:]) if int(item_is_ad[a]) == 1 and int(item_is_ad[b]) == 1)
    meta = {
        "mode": m,
        "source_split": source_split,
        "rand_ope_touched": False,
        "slate": slate,
        "ad_count": ad_cnt,
        "ad_ratio": round(float(ad_cnt / max(1, len(slate))), 4),
        "consecutive_ad_violations": int(consec),
    }
    return recs, meta


def _collect_crossfit_rows(
    fold_specs: Sequence[Tuple[Mapping[int, Sequence[int]], pd.DataFrame, Optional[DirectRewardModel]]],
    top_k: int,
    utility_weights: Optional[Mapping[str, float]],
    propensity_floor: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Dict[str, float]]]:
    """Collect concatenated per-row (user_id, weight, slot_util, dr_row) across disjoint cross-fit folds."""
    k = max(1, int(top_k))
    u_parts, w_parts, r_parts, dr_parts = [], [], [], []
    fold_summaries: List[Dict[str, float]] = []
    for f_idx, (recs, eval_df, dm) in enumerate(fold_specs):
        df = _normalize_ope_dataframe(eval_df)
        eval_users = {int(u) for u in recs.keys()}
        sub = df[df["user_id"].isin(eval_users)]
        if len(sub) == 0:
            fold_summaries.append({"fold": f_idx, "n_rows": 0, "ess": 0.0, "item_snips": 0.0, "item_dr": 0.0})
            continue
        u_arr = sub["user_id"].to_numpy(dtype=np.int64)
        i_arr = sub["item_id"].to_numpy(dtype=np.int64)
        props = np.maximum(sub["propensity"].to_numpy(dtype=np.float64), float(propensity_floor))
        utils = compute_item_slot_utility(
            sub["play_time"].to_numpy(dtype=np.float64),
            sub["ecpm_proxy"].to_numpy(dtype=np.float64),
            sub["hate"].to_numpy(dtype=np.float64),
            top_k=k, utility_weights=utility_weights,
        )
        w, dr_row = _policy_row_weights_and_dr(recs, u_arr, i_arr, props, utils, k, dm)
        w_sum = float(np.sum(w))
        fold_summaries.append({
            "fold": int(f_idx),
            "n_rows": int(len(sub)),
            "ess": round(compute_effective_sample_size(w), 4),
            "item_snips": round(float(np.sum(w * utils) / w_sum) if w_sum > 1e-12 else 0.0, 6),
            "item_dr": round(float(np.mean(dr_row)), 6),
        })
        u_parts.append(u_arr)
        w_parts.append(w)
        r_parts.append(utils)
        dr_parts.append(dr_row)
    if not u_parts:
        z_i, z_f = np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
        return z_i, z_f, z_f, z_f, fold_summaries
    return (
        np.concatenate(u_parts), np.concatenate(w_parts),
        np.concatenate(r_parts), np.concatenate(dr_parts), fold_summaries,
    )


def evaluate_crossfit_pooled_ope(
    fold_specs: Sequence[Tuple[Mapping[int, Sequence[int]], pd.DataFrame, Optional[DirectRewardModel]]],
    top_k: int = 10,
    utility_weights: Optional[Mapping[str, float]] = None,
    n_bootstrap: int = 400,
    seed: int = 42,
    min_ess: float = 20.0,
) -> Dict[str, Any]:
    """Pool disjoint bidirectional cross-fit OPE folds (`rand_cal <-> rand_ope`) to ~2x ESS and cut MDE by sqrt(2)."""
    u_arr, w_arr, r_arr, dr_arr, fold_sums = _collect_crossfit_rows(fold_specs, top_k, utility_weights)
    pos_w = w_arr[w_arr > 0.0]
    eff_clip = max(50.0, float(np.max(pos_w)) if pos_w.size > 0 else 50.0)
    ess = compute_effective_sample_size(w_arr)
    w_sum = float(np.sum(w_arr))
    item_ips = float(np.mean(w_arr * r_arr)) if len(w_arr) > 0 else 0.0
    item_snips = float(np.sum(w_arr * r_arr) / w_sum) if w_sum > 1e-12 else 0.0
    item_dr = float(np.mean(dr_arr)) if len(dr_arr) > 0 else 0.0

    # Cluster bootstrap over unique users using precomputed fold-specific dr_row
    dm_slate_equiv = dr_arr - w_arr * r_arr
    dm_logged_zero = np.zeros_like(r_arr)
    cis = _bootstrap_ope_cis(
        u_arr, w_arr, r_arr, clip_max=eff_clip,
        dm_slate_mean=dm_slate_equiv, dm_logged=dm_logged_zero,
        slate_scale=1.0, n_bootstrap=n_bootstrap, seed=seed,
    )
    return {
        "crossfit_folds": len(fold_specs),
        "num_pooled_interactions": int(len(w_arr)),
        "matched_interactions": int(pos_w.size),
        "ess": round(float(ess), 4),
        "ess_valid": bool(ess >= float(min_ess)),
        "item_ips": round(item_ips, 6),
        "item_snips": round(item_snips, 6),
        "item_dr": round(item_dr, 6),
        "ci_95": {"ips": cis["ips"], "snips": cis["snips"], "dr": cis["dr"]},
        "per_fold": fold_sums,
    }


def compute_paired_crossfit_ope_comparison(
    arm_fold_specs: Sequence[Tuple[Mapping[int, Sequence[int]], pd.DataFrame, Optional[DirectRewardModel]]],
    anchor_fold_specs: Sequence[Tuple[Mapping[int, Sequence[int]], pd.DataFrame, Optional[DirectRewardModel]]],
    top_k: int = 10,
    utility_weights: Optional[Mapping[str, float]] = None,
    n_bootstrap: int = 400,
    min_ess: float = 20.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired user-cluster Bootstrap 95% CI comparing two bidirectional cross-fit arms on identical folds."""
    u_a, w_a, r_a, dr_a, _ = _collect_crossfit_rows(arm_fold_specs, top_k, utility_weights)
    u_b, w_b, r_b, dr_b, _ = _collect_crossfit_rows(anchor_fold_specs, top_k, utility_weights)
    if len(u_a) != len(u_b) or (len(u_a) > 0 and not np.array_equal(u_a, u_b)):
        raise ValueError("Paired cross-fit arms must evaluate on identical user/row folds.")
    ess_a = compute_effective_sample_size(w_a)
    ess_b = compute_effective_sample_size(w_b)
    ess_ok = bool(ess_a >= float(min_ess) and ess_b >= float(min_ess))
    if len(u_a) == 0:
        return {
            "ess_arm": 0.0, "ess_anchor": 0.0, "ess_valid": False,
            "delta_item_dr": 0.0, "delta_item_dr_ci_95": [0.0, 0.0],
            "delta_item_snips": 0.0, "delta_item_snips_ci_95": [0.0, 0.0],
            "dr_sig_gain": False, "snips_sig_gain": False,
        }
    uniq, inv = np.unique(u_a, return_inverse=True)
    n_c = len(uniq) if len(uniq) >= 5 else len(u_a)
    if len(uniq) < 5:
        inv = np.arange(len(u_a), dtype=np.int64)
    c_cnt = np.bincount(inv, minlength=n_c).astype(np.float64)
    c_wa, c_wra, c_dra = np.bincount(inv, w_a, n_c), np.bincount(inv, w_a * r_a, n_c), np.bincount(inv, dr_a, n_c)
    c_wb, c_wrb, c_drb = np.bincount(inv, w_b, n_c), np.bincount(inv, w_b * r_b, n_c), np.bincount(inv, dr_b, n_c)
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n_c, size=(max(20, int(n_bootstrap)), n_c))
    tot_n = np.maximum(c_cnt[idx].sum(axis=1), 1.0)
    d_dr = (c_dra[idx].sum(axis=1) - c_drb[idx].sum(axis=1)) / tot_n
    wa_s, wra_s = c_wa[idx].sum(axis=1), c_wra[idx].sum(axis=1)
    wb_s, wrb_s = c_wb[idx].sum(axis=1), c_wrb[idx].sum(axis=1)
    both = (wa_s > 1e-12) & (wb_s > 1e-12)
    d_sn = (wra_s[both] / wa_s[both]) - (wrb_s[both] / wb_s[both]) if np.any(both) else np.zeros(1)
    dr_ci = [round(float(x), 6) for x in np.percentile(d_dr, [2.5, 97.5])]
    sn_ci = [round(float(x), 6) for x in np.percentile(d_sn, [2.5, 97.5])]
    pt_dr = float(np.mean(dr_a - dr_b))
    pt_sn = (float(np.sum(w_a * r_a) / np.sum(w_a)) if np.sum(w_a) > 1e-12 else 0.0) - (
        float(np.sum(w_b * r_b) / np.sum(w_b)) if np.sum(w_b) > 1e-12 else 0.0
    )
    se_dr = float(np.std(d_dr))
    return {
        "ess_arm": round(ess_a, 4), "ess_anchor": round(ess_b, 4), "ess_valid": ess_ok,
        "delta_item_dr": round(pt_dr, 6), "delta_item_dr_ci_95": dr_ci,
        "delta_item_snips": round(pt_sn, 6), "delta_item_snips_ci_95": sn_ci,
        "se_delta_item_dr": round(se_dr, 6), "mde_80_item_dr": round(2.8 * se_dr, 6),
        "dr_sig_gain": bool(ess_ok and dr_ci[0] > 0.0),
        "snips_sig_gain": bool(ess_ok and sn_ci[0] > 0.0),
    }
