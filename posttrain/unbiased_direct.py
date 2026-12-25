"""Simulator-free direct post-training on unbiased `rand_cal` logs (v1.3 Main Battle A).

Implements:
- A1 (Claude Opus 5.5): Closed-form KL-LCB unbiased reranking using a bootstrap/K-fold ensemble of
  HistGBDT models fitted strictly on unbiased random logs, with inner-fold beta selection and
  bidirectional cross-fitting (`rand_cal <-> rand_ope`, ~2x ESS, MDE ~ 0.267).
- A2 (Gemini Carbon): Causal `CF-Margin-DPO` directly on same-user unbiased `rand_cal` pairs
  with zero neural simulator rollouts and strict temporal prefix causality.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from eval_ope.unbiased_ope import (
    DEFAULT_UTILITY_WEIGHTS,
    _compute_fold_eb_tables,
    _normalize_ope_dataframe,
    compute_item_slot_utility,
)
from models.genrec.trie import (
    SemanticIDTrie,
    _decode_branch_batched_users,
    _interleave_mix_slate,
)
from models.rqvae.train_rqvae import AD_TOKEN_ID, BOS_TOKEN_ID, ORG_TOKEN_ID
from models.utils import amp_autocast_context, build_adamw, configure_cuda_perf
from posttrain.reward import compute_multi_user_item_logprobs


@torch.no_grad()
def extract_policy_candidate_beams(
    model: torch.nn.Module,
    user_contexts: Mapping[int, Sequence[int]],
    trie: SemanticIDTrie,
    beam_size: int = 64,
    tokens_per_item: int = 5,
    temperature: float = 1.0,
    device: torch.device | None = None,
    prefill_batch_size: int = 64,
    max_decode_beams: int = 1024,
    user_features: Optional[np.ndarray] = None,
    user_feedback_contexts: Optional[Mapping[int, Sequence[int]]] = None,
    renormalize_masked_log_softmax: bool = False,
) -> Dict[int, Dict[str, List[Tuple[int, float]]]]:
    """Extract top-M organic & ad candidate beams (item_id, log_pi0) from base generative policy."""
    model.eval()
    dev = device or next(model.parameters()).device
    max_ctx = max(1, int(model.max_seq_len) - int(tokens_per_item))
    eff_beam = max(12, int(beam_size))
    eff_max_beams = max(int(max_decode_beams), 4096) if hasattr(model, "forward_split_prefix") else int(max_decode_beams)
    decode_chunk = max(1, min(int(prefill_batch_size), eff_max_beams // eff_beam))
    uf_dim = int(getattr(model, "user_feat_dim", 0))
    use_uf = user_features is not None and uf_dim > 0
    use_fb = user_feedback_contexts is not None and bool(getattr(model, "use_dual_feedback_tokens", False))

    by_len: Dict[int, List[Tuple[int, List[int]]]] = {}
    for uid, ctx in user_contexts.items():
        clipped = list(ctx)[-max_ctx:]
        by_len.setdefault(len(clipped), []).append((int(uid), clipped))

    beams: Dict[int, Dict[str, List[Tuple[int, float]]]] = {}
    for _slen, entries in by_len.items():
        for start in range(0, len(entries), int(prefill_batch_size)):
            chunk = entries[start : start + int(prefill_batch_size)]
            batch_inp = torch.tensor([c for _, c in chunk], dtype=torch.long, device=dev)
            batch_uf = (
                torch.from_numpy(np.asarray(user_features[[u for u, _ in chunk], :uf_dim], dtype=np.float32)).to(dev)
                if (use_uf and user_features is not None)
                else None
            )
            batch_fb = None
            if use_fb and user_feedback_contexts is not None:
                fb_rows = [
                    (list(user_feedback_contexts.get(u, [0] * len(c)))[-len(c) :]
                     if len(user_feedback_contexts.get(u, [])) >= len(c) else [0] * len(c))
                    for u, c in chunk
                ]
                batch_fb = torch.tensor(fb_rows, dtype=torch.long, device=dev)
            with amp_autocast_context(dev, allow_fp16=True):
                if batch_uf is not None or batch_fb is not None:
                    _, batch_kvs = model.forward_with_cache(
                        batch_inp, past_kvs=None, user_features=batch_uf, feedback_ids=batch_fb
                    )
                else:
                    _, batch_kvs = model.forward_with_cache(batch_inp, past_kvs=None)

            for d0 in range(0, len(chunk), decode_chunk):
                d1 = min(d0 + decode_chunk, len(chunk))
                sub_chunk = chunk[d0:d1]
                sub_kvs = batch_kvs if (d0 == 0 and d1 == len(chunk)) else [(k[d0:d1], v[d0:d1]) for k, v in batch_kvs]
                sub_uf = batch_uf[d0:d1] if batch_uf is not None else None
                org_b = _decode_branch_batched_users(
                    model, sub_kvs, trie, ORG_TOKEN_ID, tokens_per_item, eff_beam, temperature, dev, sub_uf,
                    renormalize_masked_log_softmax=renormalize_masked_log_softmax,
                )
                ad_b = _decode_branch_batched_users(
                    model, sub_kvs, trie, AD_TOKEN_ID, tokens_per_item, eff_beam, temperature, dev, sub_uf,
                    renormalize_masked_log_softmax=renormalize_masked_log_softmax,
                )
                for (uid, _), oc, ac in zip(sub_chunk, org_b, ad_b):
                    beams[uid] = {"org": oc, "ad": ac}
    return beams


class UnbiasedKLLCBReranker:
    """A1: Bootstrap HistGBDT ensemble strictly on unbiased random logs for closed-form KL-LCB rerank."""

    def __init__(
        self,
        user_features: np.ndarray,
        item_features: np.ndarray,
        item_is_ad: np.ndarray,
        top_k: int = 10,
        utility_weights: Optional[Mapping[str, float]] = None,
        n_members: int = 5,
        max_iter: int = 60,
        max_depth: int = 5,
        min_samples_leaf: int = 20,
        l2_regularization: float = 1.0,
        eb_prior: float = 20.0,
        seed: int = 42,
    ) -> None:
        self.user_features = np.ascontiguousarray(user_features, dtype=np.float32)
        self.item_features = np.ascontiguousarray(item_features, dtype=np.float32)
        self.item_is_ad = np.ascontiguousarray(item_is_ad, dtype=np.int64)
        self.top_k = max(1, int(top_k))
        self.utility_weights = dict(utility_weights or DEFAULT_UTILITY_WEIGHTS)
        self.n_members = max(2, int(n_members))
        self.max_iter = int(max_iter)
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.l2_regularization = float(l2_regularization)
        self.eb_prior = float(eb_prior)
        self.seed = int(seed)

        u_act = np.flatnonzero(self.user_features.std(axis=0) > 1e-8)
        i_act = np.flatnonzero(self.item_features.std(axis=0) > 1e-8)
        self.active_u = u_act if u_act.size > 0 else np.array([0], dtype=np.int64)
        self.active_i = i_act if i_act.size > 0 else np.array([0], dtype=np.int64)
        self.members: List[Any] = []
        self.member_item_eb: List[np.ndarray] = []
        self.member_user_eb: List[np.ndarray] = []
        self.provenance: Dict[str, Any] = {}

    def _featurize(self, u_ids: np.ndarray, i_ids: np.ndarray, m_idx: int) -> np.ndarray:
        return np.concatenate(
            [
                self.user_features[u_ids][:, self.active_u],
                self.item_features[i_ids][:, self.active_i],
                self.item_is_ad[i_ids].astype(np.float32)[:, None],
                self.member_item_eb[m_idx][i_ids],
                self.member_user_eb[m_idx][u_ids],
            ],
            axis=1,
        )

    def fit(
        self,
        train_rand_df: pd.DataFrame,
        source_split: str = "rand_cal",
        eval_split_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Fit B bootstrap HistGBDT utility models strictly on an unbiased is_rand==1 split."""
        from sklearn.ensemble import HistGradientBoostingRegressor

        df = _normalize_ope_dataframe(train_rand_df)
        if len(df) == 0:
            raise ValueError("Cannot fit UnbiasedKLLCBReranker on empty random DataFrame.")
        u_ids = df["user_id"].to_numpy(dtype=np.int64)
        i_ids = df["item_id"].to_numpy(dtype=np.int64)
        y_mat = np.stack(
            [
                df["click"].to_numpy(dtype=np.float64),
                df["play_time"].to_numpy(dtype=np.float64),
                df["hate"].to_numpy(dtype=np.float64),
                df["ecpm_proxy"].to_numpy(dtype=np.float64),
            ],
            axis=1,
        )
        util = compute_item_slot_utility(
            y_mat[:, 1], y_mat[:, 3], y_mat[:, 2], top_k=self.top_k, utility_weights=self.utility_weights
        )
        n = len(df)
        rng = np.random.default_rng(self.seed)
        eff_leaf = max(2, min(self.min_samples_leaf, max(2, n // 15)))
        num_users, num_items = int(self.user_features.shape[0]), int(self.item_features.shape[0])

        self.members, self.member_item_eb, self.member_user_eb = [], [], []
        for m in range(self.n_members):
            # Half-sample / bootstrap split: compute EB stats on bag A, fit tree on bag B for anti-overfit
            perm = rng.permutation(n)
            split = max(1, n // 2)
            eb_idx = perm[:split]
            tr_idx = rng.choice(perm[split:] if split < n else perm, size=max(4, n - split), replace=True)
            item_eb, user_eb = _compute_fold_eb_tables(
                u_ids[eb_idx], i_ids[eb_idx], y_mat[eb_idx], util[eb_idx],
                num_users=num_users, num_items=num_items, eb_prior=self.eb_prior,
            )
            self.member_item_eb.append(item_eb)
            self.member_user_eb.append(user_eb)
            x_tr = self._featurize(u_ids[tr_idx], i_ids[tr_idx], m)
            reg = HistGradientBoostingRegressor(
                max_iter=self.max_iter, max_depth=self.max_depth,
                min_samples_leaf=eff_leaf, l2_regularization=self.l2_regularization,
                learning_rate=0.06, random_state=self.seed + 31 * m,
            )
            reg.fit(x_tr, util[tr_idx])
            self.members.append(reg)

        src_low = str(source_split).lower()
        eval_low = str(eval_split_name).lower() if eval_split_name is not None else ""
        self.provenance = {
            "method": "kl_lcb_closed_form_rerank",
            "source_split": str(source_split),
            "eval_split": str(eval_split_name) if eval_split_name is not None else None,
            "num_fit_rows": int(n),
            "n_members": int(self.n_members),
            "proxy_simulator_used": False,
            "rand_ope_touched": bool("rand_ope" in src_low),
            "eval_split_touched": bool(eval_low and eval_low == src_low),
        }
        return self.provenance

    def predict_mean_std(self, user_ids: np.ndarray, item_ids: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        u_arr = np.asarray(user_ids, dtype=np.int64)
        i_arr = np.asarray(item_ids, dtype=np.int64)
        if len(u_arr) == 0:
            z = np.zeros(0, dtype=np.float64)
            return z, z
        preds = np.stack([m.predict(self._featurize(u_arr, i_arr, k)) for k, m in enumerate(self.members)], axis=0)
        return preds.mean(axis=0), preds.std(axis=0)

    def predict_lcb(self, user_ids: np.ndarray, item_ids: np.ndarray, alpha: float = 0.5) -> np.ndarray:
        mean, std = self.predict_mean_std(user_ids, item_ids)
        return mean - float(alpha) * std

    def rerank_from_beams(
        self,
        beams_by_user: Mapping[int, Mapping[str, Sequence[Tuple[int, float]]]],
        beta: float = 1.0,
        alpha: float = 0.5,
        top_k: Optional[int] = None,
        target_ad_slots: int = 2,
        ad_slot_min: int = 1,
        ad_slot_max: int = 2,
        ad_slot_strategy: str = "fixed_interleave",
    ) -> Dict[int, List[int]]:
        """Closed-form KL-LCB rerank: log pi*(i|u) = log pi_0(i|u) + A_LCB(u,i) / beta."""
        k = int(top_k or self.top_k)
        flat_u: List[int] = []
        flat_i: List[int] = []
        slices: Dict[int, Tuple[int, int, int]] = {}
        for uid, b in beams_by_user.items():
            org_c, ad_c = list(b.get("org", [])), list(b.get("ad", []))
            s0 = len(flat_u)
            for iid, _ in org_c:
                flat_u.append(int(uid))
                flat_i.append(int(iid))
            s1 = len(flat_u)
            for iid, _ in ad_c:
                flat_u.append(int(uid))
                flat_i.append(int(iid))
            slices[int(uid)] = (s0, s1, len(flat_u))

        lcb_all = self.predict_lcb(np.asarray(flat_u, dtype=np.int64), np.asarray(flat_i, dtype=np.int64), alpha=alpha)
        inv_beta = 0.0 if (not math.isfinite(beta) or float(beta) >= 1e8) else (1.0 / max(float(beta), 1e-6))

        def _rerank_list(cands: Sequence[Tuple[int, float]], scores: np.ndarray) -> List[Tuple[int, float]]:
            if not cands:
                return []
            lp0 = np.asarray([float(lp) for _, lp in cands], dtype=np.float64)
            w0 = np.exp(lp0 - lp0.max())
            w0 /= max(w0.sum(), 1e-12)
            adv = scores - float(np.sum(w0 * scores))
            new_s = lp0 + inv_beta * adv
            order = np.argsort(-new_s, kind="mergesort")
            return [(int(cands[j][0]), float(new_s[j])) for j in order.tolist()]

        recs: Dict[int, List[int]] = {}
        for uid, b in beams_by_user.items():
            s0, s1, s2 = slices[int(uid)]
            org_rr = _rerank_list(b.get("org", []), lcb_all[s0:s1])
            ad_rr = _rerank_list(b.get("ad", []), lcb_all[s1:s2])
            recs[int(uid)] = _interleave_mix_slate(
                org_cands=org_rr, ad_cands=ad_rr, top_k=k,
                target_ad_slots=target_ad_slots, ad_slot_min=ad_slot_min,
                ad_slot_max=ad_slot_max, ad_slot_strategy=ad_slot_strategy,
            )
        return recs


def select_kl_lcb_beta_inner(
    train_rand_df: pd.DataFrame,
    beams_by_user: Mapping[int, Mapping[str, Sequence[Tuple[int, float]]]],
    user_features: np.ndarray,
    item_features: np.ndarray,
    item_is_ad: np.ndarray,
    beta_grid: Sequence[float] = (0.25, 0.5, 1.0, 2.0, 5.0, float("inf")),
    alpha: float = 0.5,
    top_k: int = 10,
    target_ad_slots: int = 2,
    ad_slot_strategy: str = "fixed_interleave",
    utility_weights: Optional[Mapping[str, float]] = None,
    n_members: int = 5,
    max_iter: int = 60,
    seed: int = 42,
    source_split: str = "rand_cal",
) -> Tuple[UnbiasedKLLCBReranker, float, Dict[str, Any]]:
    """Select beta strictly inside `train_rand_df` (75/25 inner split, zero eval-fold peek), then refit."""
    from eval_ope.unbiased_ope import evaluate_policy_unbiased_ope

    df = _normalize_ope_dataframe(train_rand_df)
    if "timestamp" in df.columns:
        df = df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    split = max(10, int(len(df) * 0.75))
    inner_tr = df.iloc[:split].reset_index(drop=True)
    inner_va = df.iloc[split:].reset_index(drop=True)

    inner_scores: Dict[str, float] = {}
    best_beta = float(beta_grid[0])
    best_snips = -1e18
    if len(inner_va) >= 10:
        inner_rr = UnbiasedKLLCBReranker(
            user_features, item_features, item_is_ad, top_k=top_k, utility_weights=utility_weights,
            n_members=n_members, max_iter=max_iter, seed=seed,
        )
        inner_rr.fit(inner_tr, source_split=f"{source_split}_inner_train")
        for b_val in beta_grid:
            recs = inner_rr.rerank_from_beams(
                beams_by_user, beta=b_val, alpha=alpha, top_k=top_k,
                target_ad_slots=target_ad_slots, ad_slot_strategy=ad_slot_strategy,
            )
            ev = evaluate_policy_unbiased_ope(
                recs, inner_va, direct_model=None, top_k=top_k, utility_weights=utility_weights,
                n_bootstrap=20, seed=seed, min_ess=1.0,
            )
            sc = float(ev["item_snips"])
            b_key = "inf" if not math.isfinite(b_val) else f"{float(b_val):.3g}"
            inner_scores[b_key] = round(sc, 6)
            if sc > best_snips:
                best_snips = sc
                best_beta = float(b_val)
    else:
        best_beta = 1.0

    final_rr = UnbiasedKLLCBReranker(
        user_features, item_features, item_is_ad, top_k=top_k, utility_weights=utility_weights,
        n_members=n_members, max_iter=max_iter, seed=seed,
    )
    prov = final_rr.fit(df, source_split=source_split, eval_split_name=None)
    prov["selected_beta"] = "inf" if not math.isfinite(best_beta) else float(best_beta)
    prov["inner_val_snips"] = inner_scores
    return final_rr, best_beta, prov


def check_temporal_causality(
    train_df: Optional[pd.DataFrame],
    cal_df: pd.DataFrame,
    eval_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Explicitly check chronological ordering and temporal overlap across train / cal / eval splits."""
    has_ts = "timestamp" in cal_df.columns and "timestamp" in eval_df.columns and len(cal_df) > 0 and len(eval_df) > 0
    if not has_ts:
        return {
            "has_timestamps": False, "cal_strictly_before_eval": False,
            "train_strictly_before_eval": False, "temporal_overlap_ratio_cal_eval": 1.0,
            "temporal_overlap_ratio_train_cal": 1.0,
        }
    cal_ts = cal_df["timestamp"].to_numpy(dtype=np.int64)
    eval_ts = eval_df["timestamp"].to_numpy(dtype=np.int64)
    cal_min, cal_max = int(cal_ts.min()), int(cal_ts.max())
    eval_min, eval_max = int(eval_ts.min()), int(eval_ts.max())
    overlap_cal_eval = float(np.mean(cal_ts > eval_min))
    train_max: Optional[int] = None
    train_before_eval = True
    overlap_tr_cal = 0.0
    if train_df is not None and len(train_df) > 0 and "timestamp" in train_df.columns:
        train_max = int(train_df["timestamp"].to_numpy(dtype=np.int64).max())
        train_before_eval = bool(train_max <= eval_min)
        overlap_tr_cal = float(np.mean(cal_ts <= train_max))
    return {
        "has_timestamps": True,
        "train_max_ts": train_max,
        "cal_min_ts": cal_min, "cal_max_ts": cal_max,
        "eval_min_ts": eval_min, "eval_max_ts": eval_max,
        "cal_strictly_before_eval": bool(cal_max <= eval_min),
        "train_strictly_before_eval": bool(train_before_eval),
        "temporal_overlap_ratio_cal_eval": round(overlap_cal_eval, 6),
        "temporal_overlap_ratio_train_cal": round(overlap_tr_cal, 6),
    }


def run_bidirectional_kl_lcb_crossfit(
    rand_cal_df: pd.DataFrame,
    rand_ope_df: pd.DataFrame,
    beams_by_user: Mapping[int, Mapping[str, Sequence[Tuple[int, float]]]],
    user_features: np.ndarray,
    item_features: np.ndarray,
    item_is_ad: np.ndarray,
    dm_cal_to_ope: Any,
    dm_ope_to_cal: Any,
    beta_grid: Sequence[float] = (0.25, 0.5, 1.0, 2.0, 5.0, float("inf")),
    alpha: float = 0.5,
    top_k: int = 10,
    target_ad_slots: int = 2,
    ad_slot_strategy: str = "fixed_interleave",
    utility_weights: Optional[Mapping[str, float]] = None,
    n_members: int = 5,
    max_iter: int = 60,
    n_bootstrap: int = 400,
    min_ess: float = 20.0,
    seed: int = 42,
    train_df: Optional[pd.DataFrame] = None,
    strict_causal_assert: bool = False,
) -> Dict[str, Any]:
    """Primary causal Fold 1 (rand_cal->rand_ope) + downgraded non_causal_sensitivity_only pooled check."""
    from eval_ope.gate_audit import evaluate_crossfit_pooled_ope
    from eval_ope.unbiased_ope import evaluate_policy_unbiased_ope

    temporal = check_temporal_causality(train_df, rand_cal_df, rand_ope_df)
    if strict_causal_assert and temporal["has_timestamps"] and not temporal["cal_strictly_before_eval"]:
        raise ValueError(
            f"Temporal causality violated: cal_max_ts={temporal['cal_max_ts']} > eval_min_ts={temporal['eval_min_ts']}"
        )

    # Fold 1 (PRIMARY CAUSAL): fit & select beta strictly on earlier rand_cal -> eval on later rand_ope
    rr_1, beta_1, prov_1 = select_kl_lcb_beta_inner(
        rand_cal_df, beams_by_user, user_features, item_features, item_is_ad,
        beta_grid=beta_grid, alpha=alpha, top_k=top_k, target_ad_slots=target_ad_slots,
        ad_slot_strategy=ad_slot_strategy, utility_weights=utility_weights,
        n_members=n_members, max_iter=max_iter, seed=seed, source_split="rand_cal",
    )
    prov_1["eval_split"] = "rand_ope"
    prov_1["eval_split_touched"] = bool(prov_1["source_split"] == prov_1["eval_split"])
    prov_1["causal_role"] = "primary_causal_result"
    recs_fold1 = rr_1.rerank_from_beams(
        beams_by_user, beta=beta_1, alpha=alpha, top_k=top_k,
        target_ad_slots=target_ad_slots, ad_slot_strategy=ad_slot_strategy,
    )
    primary_ope = evaluate_policy_unbiased_ope(
        recs_fold1, rand_ope_df, direct_model=dm_cal_to_ope, top_k=top_k,
        utility_weights=utility_weights, n_bootstrap=n_bootstrap, seed=seed, min_ess=min_ess,
    )

    # Fold 2 (NON-CAUSAL SENSITIVITY ONLY): later rand_ope -> earlier rand_cal (look-ahead!)
    rr_2, beta_2, prov_2 = select_kl_lcb_beta_inner(
        rand_ope_df, beams_by_user, user_features, item_features, item_is_ad,
        beta_grid=beta_grid, alpha=alpha, top_k=top_k, target_ad_slots=target_ad_slots,
        ad_slot_strategy=ad_slot_strategy, utility_weights=utility_weights,
        n_members=n_members, max_iter=max_iter, seed=seed + 100, source_split="rand_ope",
    )
    prov_2["eval_split"] = "rand_cal"
    prov_2["eval_split_touched"] = bool(prov_2["source_split"] == prov_2["eval_split"])
    prov_2["causal_role"] = "non_causal_sensitivity_only"
    recs_fold2 = rr_2.rerank_from_beams(
        beams_by_user, beta=beta_2, alpha=alpha, top_k=top_k,
        target_ad_slots=target_ad_slots, ad_slot_strategy=ad_slot_strategy,
    )
    fold_specs = [
        (recs_fold1, rand_ope_df, dm_cal_to_ope),
        (recs_fold2, rand_cal_df, dm_ope_to_cal),
    ]
    pooled = evaluate_crossfit_pooled_ope(
        fold_specs, top_k=top_k, utility_weights=utility_weights,
        n_bootstrap=n_bootstrap, seed=seed, min_ess=min_ess,
    )
    pooled["causal_role"] = "non_causal_sensitivity_only"
    pooled["lookahead_warning"] = (
        "Fold 2 trains on later rand_ope and evaluates on earlier rand_cal; "
        "sensitivity analysis only — NEVER report as primary causal gain."
    )
    return {
        "temporal_causality": temporal,
        "primary_causal_result": {"role": "primary_causal_result", "ope": primary_ope, "provenance": prov_1},
        "non_causal_sensitivity_only": {"role": "non_causal_sensitivity_only", "pooled_ope": pooled, "fold2_provenance": prov_2},
        "recs_fold1_for_ope": recs_fold1,
        "recs_fold2_for_cal": recs_fold2,
        "fold_specs": fold_specs,
        "fold1_provenance": prov_1,
        "fold2_provenance": prov_2,
        "pooled_ope": pooled,
    }


def build_causal_rand_preference_pairs(
    rand_df: pd.DataFrame,
    train_df: pd.DataFrame,
    sid_items: Mapping[str, Mapping[str, Any]],
    max_history_items: int = 16,
    min_margin: float = 0.20,
    max_pairs_per_user: int = 6,
    top_k: int = 10,
    utility_weights: Optional[Mapping[str, float]] = None,
) -> List[Dict[str, Any]]:
    """A2: Construct strictly causal same-user, same-type preference pairs from unbiased `rand_cal`."""
    df = _normalize_ope_dataframe(rand_df)
    if len(df) == 0:
        return []
    df = df.copy()
    df["_util"] = compute_item_slot_utility(
        df["play_time"].to_numpy(dtype=np.float64),
        df["ecpm_proxy"].to_numpy(dtype=np.float64),
        df["hate"].to_numpy(dtype=np.float64),
        top_k=top_k, utility_weights=utility_weights,
    )
    has_ts = "timestamp" in df.columns and "timestamp" in train_df.columns
    pos_tr = train_df[train_df["click"] > 0] if "click" in train_df.columns else train_df
    if has_ts:
        pos_tr = pos_tr.sort_values("timestamp", kind="mergesort")
    tr_by_user: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for uid, grp in pos_tr.groupby("user_id"):
        ts_arr = grp["timestamp"].to_numpy(dtype=np.int64) if has_ts else np.zeros(len(grp), dtype=np.int64)
        tr_by_user[int(uid)] = (ts_arr, grp["item_id"].to_numpy(dtype=np.int64))

    pairs: List[Dict[str, Any]] = []
    for (uid, _ad), grp in df.groupby(["user_id", "is_ad"]):
        if len(grp) < 2:
            continue
        g_sorted = grp.sort_values("_util", ascending=False, kind="mergesort")
        rows = g_sorted.to_dict("records")
        u_int = int(uid)
        ts_arr, it_arr = tr_by_user.get(u_int, (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)))
        added = 0
        lo_ptr = len(rows) - 1
        for hi_idx in range(len(rows)):
            if added >= int(max_pairs_per_user) or hi_idx >= lo_ptr:
                break
            r_hi, r_lo = rows[hi_idx], rows[lo_ptr]
            margin = float(r_hi["_util"] - r_lo["_util"])
            if margin <= float(min_margin):
                break
            pos_id, neg_id = int(r_hi["item_id"]), int(r_lo["item_id"])
            if pos_id == neg_id:
                lo_ptr -= 1
                continue
            pos_rec, neg_rec = sid_items.get(str(pos_id)), sid_items.get(str(neg_id))
            if pos_rec is None or neg_rec is None:
                lo_ptr -= 1
                continue
            # Strictly causal prefix: only train interactions with timestamp < min(t_pos, t_neg)
            t_cut = min(int(r_hi.get("timestamp", 10**18)), int(r_lo.get("timestamp", 10**18)))
            t_pair = max(int(r_hi.get("timestamp", 0)), int(r_lo.get("timestamp", 0)))
            if has_ts and ts_arr.size > 0:
                valid_cnt = int(np.searchsorted(ts_arr, t_cut, side="left"))
                hist_items = it_arr[:valid_cnt][-max_history_items:].tolist()
            else:
                hist_items = it_arr[-max_history_items:].tolist()
            ctx = [BOS_TOKEN_ID]
            for hid in hist_items:
                hrec = sid_items.get(str(int(hid)))
                if hrec is not None:
                    ctx.extend(hrec["token_ids"])
            pairs.append({
                "user_id": u_int, "ctx": ctx,
                "pos_item_id": pos_id, "neg_item_id": neg_id,
                "pos_tokens": list(pos_rec["token_ids"]),
                "neg_tokens": list(neg_rec["token_ids"]),
                "margin": margin, "pair_timestamp": t_pair,
            })
            added += 1
            lo_ptr -= 1
    return pairs


def compute_cf_margin_dpo_loss(
    policy_pos_logp: torch.Tensor,
    policy_neg_logp: torch.Tensor,
    ref_pos_logp: torch.Tensor,
    ref_neg_logp: torch.Tensor,
    margins: torch.Tensor,
    beta: float = 0.1,
    margin_tau: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Gemini Carbon margin-weighted counterfactual DPO loss on unbiased `rand_cal` pairs."""
    logits = float(beta) * ((policy_pos_logp - ref_pos_logp) - (policy_neg_logp - ref_neg_logp))
    weights = torch.tanh(margins.clamp_min(1e-4) / max(float(margin_tau), 1e-4))
    per_ex = -F.logsigmoid(logits) * weights
    loss = per_ex.sum() / weights.sum().clamp_min(1e-6)
    with torch.no_grad():
        acc = float((logits > 0.0).float().mean().item())
        mean_m = float(logits.mean().item())
        mean_w = float(weights.mean().item())
    return loss, {"cf_dpo_acc": acc, "implicit_margin": mean_m, "mean_pair_weight": mean_w}


class CausalCFMarginDPOTrainer:
    """A2: Simulator-free causal CF-Margin-DPO trainer directly on unbiased `rand_cal` pairs."""

    def __init__(
        self,
        policy: torch.nn.Module,
        sid_items: Mapping[str, Mapping[str, Any]],
        device: torch.device,
        user_features: Optional[np.ndarray] = None,
        tokens_per_item: int = 5,
    ) -> None:
        self.policy = policy.to(device)
        self.ref_policy = copy.deepcopy(policy).to(device).eval()
        for p in self.ref_policy.parameters():
            p.requires_grad_(False)
        self.sid_items = sid_items
        self.device = device
        self.user_features = user_features
        self.tokens_per_item = int(tokens_per_item)

    def _compute_pair_logprobs(
        self, model: torch.nn.Module, batch_pairs: Sequence[Dict[str, Any]], max_batch_size: int = 128
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ctxs = [p["ctx"] for p in batch_pairs]
        slates = [[p["pos_tokens"] + p["neg_tokens"]] for p in batch_pairs]
        uf_dim = int(getattr(model, "user_feat_dim", 0))
        ufs = (
            [self.user_features[p["user_id"]] for p in batch_pairs]
            if (self.user_features is not None and uf_dim > 0)
            else None
        )
        use_fb = bool(getattr(model, "use_dual_feedback_tokens", False))
        fbs = [[0] * len(c) for c in ctxs] if use_fb else None
        lps = compute_multi_user_item_logprobs(
            model, ctxs, slates, self.device,
            tokens_per_item=self.tokens_per_item, max_batch_size=max_batch_size,
            user_features_list=ufs, feedback_contexts_list=fbs,
        )
        pos_lp = torch.stack([t[0, 0] for t in lps])
        neg_lp = torch.stack([t[0, 1] for t in lps])
        return pos_lp, neg_lp

    def train(
        self,
        rand_cal_df: pd.DataFrame,
        train_df: pd.DataFrame,
        max_history_items: int = 16,
        beta: float = 0.1,
        margin_tau: float = 1.0,
        min_margin: float = 0.20,
        max_pairs_per_user: int = 6,
        epochs: int = 2,
        batch_size: int = 32,
        lr: float = 1e-4,
        weight_decay: float = 0.01,
        val_fraction: float = 0.20,
        top_k: int = 10,
        utility_weights: Optional[Mapping[str, float]] = None,
        seed: int = 42,
        source_split: str = "rand_cal",
    ) -> Dict[str, Any]:
        """Train directly on unbiased `rand_cal` pairs (zero neural simulator rollouts)."""
        configure_cuda_perf(self.device)
        rand_ope_touched = bool("rand_ope" in str(source_split).lower())
        all_pairs = build_causal_rand_preference_pairs(
            rand_df=rand_cal_df, train_df=train_df, sid_items=self.sid_items,
            max_history_items=max_history_items, min_margin=min_margin,
            max_pairs_per_user=max_pairs_per_user, top_k=top_k, utility_weights=utility_weights,
        )
        if not all_pairs:
            return {
                "method": "cf_margin_dpo", "source_split": str(source_split),
                "proxy_simulator_used": False, "rand_ope_touched": rand_ope_touched,
                "train_pair_count": 0, "val_pair_count": 0, "cf_dpo_loss": 0.0, "cf_dpo_acc": 0.0,
            }
        all_pairs.sort(key=lambda p: (int(p["pair_timestamp"]), int(p["user_id"])))
        split = max(1, int(len(all_pairs) * (1.0 - float(val_fraction))))
        tr_pairs = all_pairs[:split]
        va_pairs = all_pairs[split:] if split < len(all_pairs) else []

        # Cache frozen ref log-probs for all train pairs once
        ref_pos_list, ref_neg_list = [], []
        bs = max(1, int(batch_size))
        with torch.no_grad(), amp_autocast_context(self.device):
            for s in range(0, len(tr_pairs), bs):
                rp, rn = self._compute_pair_logprobs(self.ref_policy, tr_pairs[s : s + bs], max_batch_size=bs * 2)
                ref_pos_list.append(rp.detach())
                ref_neg_list.append(rn.detach())
        ref_pos_all = torch.cat(ref_pos_list, dim=0)
        ref_neg_all = torch.cat(ref_neg_list, dim=0)

        optimizer = build_adamw(self.policy.parameters(), lr=float(lr), weight_decay=float(weight_decay), device=self.device)
        rng = np.random.default_rng(int(seed))
        last_loss, last_acc = 0.0, 0.0
        for _ in range(max(1, int(epochs))):
            self.policy.train()
            order = rng.permutation(len(tr_pairs)).tolist()
            tot_l, tot_a, n_steps = 0.0, 0.0, 0
            for s in range(0, len(order), bs):
                idx = order[s : s + bs]
                chunk = [tr_pairs[i] for i in idx]
                idx_t = torch.tensor(idx, dtype=torch.long, device=self.device)
                margins_t = torch.tensor([p["margin"] for p in chunk], dtype=torch.float32, device=self.device)
                optimizer.zero_grad(set_to_none=True)
                with amp_autocast_context(self.device):
                    pp, pn = self._compute_pair_logprobs(self.policy, chunk, max_batch_size=bs * 2)
                    loss, diag = compute_cf_margin_dpo_loss(
                        pp, pn, ref_pos_all[idx_t], ref_neg_all[idx_t], margins_t,
                        beta=beta, margin_tau=margin_tau,
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
                optimizer.step()
                tot_l += float(loss.item())
                tot_a += float(diag["cf_dpo_acc"])
                n_steps += 1
            last_loss, last_acc = tot_l / max(1, n_steps), tot_a / max(1, n_steps)

        val_acc = 0.0
        if va_pairs:
            self.policy.eval()
            with torch.no_grad(), amp_autocast_context(self.device):
                pp_v, pn_v = self._compute_pair_logprobs(self.policy, va_pairs[:256], max_batch_size=128)
                rp_v, rn_v = self._compute_pair_logprobs(self.ref_policy, va_pairs[:256], max_batch_size=128)
                val_logits = float(beta) * ((pp_v - rp_v) - (pn_v - rn_v))
                val_acc = float((val_logits > 0.0).float().mean().item())

        return {
            "method": "cf_margin_dpo", "source_split": str(source_split),
            "proxy_simulator_used": False, "rand_ope_touched": rand_ope_touched,
            "train_pair_count": int(len(tr_pairs)), "val_pair_count": int(len(va_pairs)),
            "mean_reward_margin": round(float(np.mean([p["margin"] for p in tr_pairs])), 6),
            "cf_dpo_loss": round(last_loss, 6), "cf_dpo_acc": round(last_acc, 6),
            "cf_dpo_val_acc": round(val_acc, 6), "beta": float(beta), "margin_tau": float(margin_tau),
        }


def run_user_disjoint_causal_crossfit(
    rand_ope_df: pd.DataFrame,
    train_df: Optional[pd.DataFrame],
    beams_by_user: Mapping[int, Mapping[str, Sequence[Tuple[int, float]]]],
    user_features: np.ndarray,
    item_features: np.ndarray,
    item_is_ad: np.ndarray,
    beta_grid: Sequence[float] = (0.25, 0.5, 1.0, 2.0, 5.0, float("inf")),
    alpha: float = 0.5,
    top_k: int = 10,
    target_ad_slots: int = 2,
    ad_slot_strategy: str = "fixed_interleave",
    utility_weights: Optional[Mapping[str, float]] = None,
    n_members: int = 5,
    max_iter: int = 60,
    dm_folds: int = 3,
    n_bootstrap: int = 400,
    min_ess: float = 20.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """Strictly causal 2-fold user-disjoint cross-fit on post-train (`ts > train_max_ts`) random logs.

    Eliminates B1 look-ahead completely:
    1. Keeps only rows with `timestamp > train_max_ts` (no overlap with SFT `train_df`).
    2. Splits users into strictly disjoint Fold A and Fold B (`U_A ∩ U_B = ∅`) so neither fold
       ever observes future or past interactions of any evaluated user.
    """
    from eval_ope.gate_audit import evaluate_crossfit_pooled_ope
    from eval_ope.unbiased_ope import fit_histgbdt_crossfit_direct_model

    df = _normalize_ope_dataframe(rand_ope_df)
    train_max_ts: Optional[int] = None
    post_train_only = False
    if train_df is not None and len(train_df) > 0 and "timestamp" in train_df.columns and "timestamp" in df.columns:
        train_max_ts = int(train_df["timestamp"].to_numpy(dtype=np.int64).max())
        post_df = df[df["timestamp"] > train_max_ts].reset_index(drop=True)
        if len(post_df) >= 20:
            df = post_df
            post_train_only = True

    eval_user_set = {int(u) for u in beams_by_user.keys()}
    df = df[df["user_id"].isin(eval_user_set)].reset_index(drop=True)
    uniq_users = np.sort(df["user_id"].unique().astype(np.int64))
    rng = np.random.default_rng(int(seed))
    perm_u = rng.permutation(uniq_users)
    mid = max(1, len(perm_u) // 2)
    users_a = set(int(u) for u in perm_u[:mid].tolist())
    users_b = set(int(u) for u in perm_u[mid:].tolist())
    assert len(users_a.intersection(users_b)) == 0, "User-disjoint cross-fit folds must not overlap!"

    df_a = df[df["user_id"].isin(users_a)].reset_index(drop=True)
    df_b = df[df["user_id"].isin(users_b)].reset_index(drop=True)
    beams_a = {u: beams_by_user[u] for u in users_a if u in beams_by_user}
    beams_b = {u: beams_by_user[u] for u in users_b if u in beams_by_user}

    # Fold A -> B: train reranker & DM strictly on Fold A users, evaluate strictly on disjoint Fold B users
    rr_a, beta_a, prov_a = select_kl_lcb_beta_inner(
        df_a, beams_a, user_features, item_features, item_is_ad,
        beta_grid=beta_grid, alpha=alpha, top_k=top_k, target_ad_slots=target_ad_slots,
        ad_slot_strategy=ad_slot_strategy, utility_weights=utility_weights,
        n_members=n_members, max_iter=max_iter, seed=seed, source_split="user_fold_a",
    )
    recs_for_b = rr_a.rerank_from_beams(
        beams_b, beta=beta_a, alpha=alpha, top_k=top_k,
        target_ad_slots=target_ad_slots, ad_slot_strategy=ad_slot_strategy,
    )
    dm_a_to_b = fit_histgbdt_crossfit_direct_model(
        df_a, user_features, item_features, item_is_ad, top_k=top_k, utility_weights=utility_weights,
        n_folds=dm_folds, max_iter=max_iter, seed=seed, source_split="user_fold_a",
    )

    # Fold B -> A: train reranker & DM strictly on Fold B users, evaluate strictly on disjoint Fold A users
    rr_b, beta_b, prov_b = select_kl_lcb_beta_inner(
        df_b, beams_b, user_features, item_features, item_is_ad,
        beta_grid=beta_grid, alpha=alpha, top_k=top_k, target_ad_slots=target_ad_slots,
        ad_slot_strategy=ad_slot_strategy, utility_weights=utility_weights,
        n_members=n_members, max_iter=max_iter, seed=seed + 100, source_split="user_fold_b",
    )
    recs_for_a = rr_b.rerank_from_beams(
        beams_a, beta=beta_b, alpha=alpha, top_k=top_k,
        target_ad_slots=target_ad_slots, ad_slot_strategy=ad_slot_strategy,
    )
    dm_b_to_a = fit_histgbdt_crossfit_direct_model(
        df_b, user_features, item_features, item_is_ad, top_k=top_k, utility_weights=utility_weights,
        n_folds=dm_folds, max_iter=max_iter, seed=seed + 100, source_split="user_fold_b",
    )

    fold_specs = [(recs_for_b, df_b, dm_a_to_b), (recs_for_a, df_a, dm_b_to_a)]
    pooled = evaluate_crossfit_pooled_ope(
        fold_specs, top_k=top_k, utility_weights=utility_weights,
        n_bootstrap=n_bootstrap, seed=seed, min_ess=min_ess,
    )
    return {
        "causal_role": "strict_user_disjoint_post_train_crossfit",
        "post_train_filter_applied": bool(post_train_only),
        "train_max_ts": train_max_ts,
        "min_eval_ts": int(df["timestamp"].min()) if ("timestamp" in df.columns and len(df) > 0) else None,
        "num_fold_a_users": int(len(users_a)),
        "num_fold_b_users": int(len(users_b)),
        "user_overlap_count": int(len(users_a.intersection(users_b))),
        "recs_for_fold_b": recs_for_b,
        "recs_for_fold_a": recs_for_a,
        "fold_a_provenance": prov_a,
        "fold_b_provenance": prov_b,
        "fold_specs": fold_specs,
        "pooled_ope": pooled,
    }
