"""AutoGenRec-Evo v2.0 Phase 1+2: Causal Rolling Context, Hybrid Dense-SID Unified Head & Soft-AWR E2E.

Implements:
- P0: Strictly causal rolling context (`ts < target_ts`, zero future leakage) + log2(delta_t)
  & recency buckets + 4-state feedback (hate/skip/click/long-watch) + per-item D2Q utility
  weighting, Log-Q exposure debiasing, and skip-negative contrastive SFT.
- P1: 4L Sinkhorn RQ-VAE codebook-initialized Hybrid Dense-SID Unified Head for single-forward
  full-catalog scoring & exact mix-ranking (`AdRatio == 0.200`, 0 consecutive ad violations).
- P2: Backbone hidden-state orthogonal Neural Residual Critic (strictly on post-train `rand_cal`
  with exact per-item population de-meaning) + Full-Catalog Soft-AWR / DR-Weighted E2E alignment.
"""

from __future__ import annotations

import copy
import math
import warnings
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from eval_ope.unbiased_ope import (
    DEFAULT_UTILITY_WEIGHTS,
    _compute_policy_pi_probs,
    compute_item_slot_utility,
    compute_real_test_ranking_metrics,
    evaluate_policy_unbiased_ope,
    prepare_ope_eval_context,
)
from models.genrec.model import DecoderBlock, PEPNetGateNU, RMSNorm
from models.genrec.trie import _interleave_mix_slate
from models.utils import amp_autocast_context, build_adamw, build_grad_scaler, configure_cuda_perf
from posttrain.v14_personalized import _within_user_kendall_gain, filter_post_train_cal_df
from posttrain.v15_residual_agen import _compute_item_only_eb_and_se

# 4-state interaction feedback taxonomy (+ 0 for PAD)
FB_PAD = 0
FB_HATE = 1
FB_SKIP = 2
FB_CLICK = 3
FB_LONG_WATCH = 4
NUM_FB_STATES = 5

# Logarithmic delta-t & recency buckets (0 = PAD, 1..15 = log2(1 + dt_sec / 60))
NUM_DT_BUCKETS = 16
# D2Q play-time quantile buckets (0 = PAD/skip, 1..8 = octiles on train_df)
NUM_D2Q_BUCKETS = 9


def infer_timestamp_unit_scale(ts: np.ndarray) -> float:
    """Detect epoch timestamp scale: returns 1000.0 for milliseconds (> 1e11) else 1.0 for seconds."""
    arr = np.asarray(ts, dtype=np.float64)
    if arr.size == 0:
        return 1.0
    nz = np.abs(arr[arr != 0.0])
    if nz.size == 0:
        return 1.0
    return 1000.0 if float(np.median(nz)) > 1e11 else 1.0


def bucketize_delta_seconds(dt_sec: np.ndarray) -> np.ndarray:
    """Map non-negative time gap (seconds) to discrete log2 bucket in [1, 15]."""
    arr = np.maximum(0.0, np.asarray(dt_sec, dtype=np.float64))
    b = 1 + np.floor(np.log2(1.0 + arr / 60.0)).astype(np.int64)
    return np.clip(b, 1, NUM_DT_BUCKETS - 1)


def fit_train_d2q_and_logq_stats(
    train_df: pd.DataFrame,
    num_items: int,
    item_features: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Fit D2Q quantile edges, long-watch threshold, and Log-Q exposure prior strictly on train_df."""
    n_items = int(num_items)
    if len(train_df) == 0:
        return {
            "long_watch_thr": 15.0,
            "d2q_edges": np.linspace(0.0, 60.0, 9)[1:-1].astype(np.float64),
            "log_q": np.full(n_items, -math.log(max(1, n_items)), dtype=np.float32),
            "ecpm_scale": 1.0,
            "source_split": "train_df",
        }
    clk = train_df["click"].to_numpy(dtype=np.float64) > 0.0
    pt = train_df["play_time"].to_numpy(dtype=np.float64)
    pos_pt = pt[clk] if np.any(clk) else pt
    long_thr = float(np.quantile(pos_pt, 0.55)) if len(pos_pt) > 0 else 15.0
    edges = np.quantile(pos_pt, np.linspace(0.125, 0.875, 7)).astype(np.float64) if len(pos_pt) >= 8 else np.linspace(1.0, 60.0, 7)

    i_arr = train_df["item_id"].to_numpy(dtype=np.int64)
    valid = (i_arr >= 0) & (i_arr < n_items)
    cnt = np.bincount(i_arr[valid], minlength=n_items).astype(np.float64)
    prob = (cnt + 1.0) / float(cnt.sum() + n_items)
    log_q = np.log(np.maximum(prob, 1e-12)).astype(np.float32)
    ecpm = train_df["ecpm_proxy"].to_numpy(dtype=np.float64) if "ecpm_proxy" in train_df.columns else np.zeros(len(train_df))
    ecpm_scale = max(float(np.std(ecpm)), 1.0)
    return {
        "long_watch_thr": long_thr,
        "d2q_edges": edges,
        "log_q": log_q,
        "ecpm_scale": ecpm_scale,
        "source_split": "train_df",
    }


def classify_4state_feedback(
    click: np.ndarray,
    play_time: np.ndarray,
    hate: np.ndarray,
    long_watch_thr: float,
) -> np.ndarray:
    """Classify each interaction into 4 states: HATE(1), SKIP(2), CLICK(3), LONG_WATCH(4)."""
    fb = np.full(len(click), FB_SKIP, dtype=np.int64)
    pos = np.asarray(click, dtype=np.float64) > 0.0
    fb[pos] = FB_CLICK
    fb[pos & (np.asarray(play_time, dtype=np.float64) >= float(long_watch_thr))] = FB_LONG_WATCH
    fb[np.asarray(hate, dtype=np.float64) > 0.0] = FB_HATE
    return fb


class CausalRollingContextBuilder:
    """Strictly causal rolling history store: EVERY query `(u, target_ts)` sees ONLY `ts < target_ts`."""

    def __init__(
        self,
        d2q_stats: Mapping[str, Any],
        max_history_len: int = 32,
        ts_unit_scale: Optional[float] = None,
    ) -> None:
        self.long_watch_thr = float(d2q_stats["long_watch_thr"])
        self.d2q_edges = np.asarray(d2q_stats["d2q_edges"], dtype=np.float64)
        self.ecpm_scale = float(d2q_stats.get("ecpm_scale", 1.0))
        self.max_history_len = max(2, int(max_history_len))
        self._ts_unit_scale_override: Optional[float] = float(ts_unit_scale) if ts_unit_scale is not None else None
        self.ts_unit_scale: float = float(ts_unit_scale) if ts_unit_scale is not None else 1.0
        self._user_logs: Dict[int, Dict[str, np.ndarray]] = {}

    def ingest_dataframes(self, dfs: Sequence[pd.DataFrame]) -> "CausalRollingContextBuilder":
        """Merge prior interaction splits chronologically per user (NEVER pass future/eval splits)."""
        parts = [d for d in dfs if d is not None and len(d) > 0]
        if not parts:
            self._user_logs = {}
            self.ts_unit_scale = self._ts_unit_scale_override if self._ts_unit_scale_override is not None else 1.0
            return self
        df = pd.concat(parts, ignore_index=True)
        has_ts = "timestamp" in df.columns
        ts_all = pd.to_numeric(df["timestamp"], errors="coerce").fillna(0).to_numpy(dtype=np.int64) if has_ts else np.arange(len(df), dtype=np.int64)
        self.ts_unit_scale = (
            self._ts_unit_scale_override
            if self._ts_unit_scale_override is not None
            else (infer_timestamp_unit_scale(ts_all) if has_ts else 1.0)
        )
        u_all = df["user_id"].to_numpy(dtype=np.int64)
        i_all = df["item_id"].to_numpy(dtype=np.int64)
        clk_all = df["click"].to_numpy(dtype=np.float32) if "click" in df.columns else np.ones(len(df), dtype=np.float32)
        pt_all = df["play_time"].to_numpy(dtype=np.float32) if "play_time" in df.columns else np.zeros(len(df), dtype=np.float32)
        h_all = df["hate"].to_numpy(dtype=np.float32) if "hate" in df.columns else np.zeros(len(df), dtype=np.float32)
        ec_all = df["ecpm_proxy"].to_numpy(dtype=np.float32) if "ecpm_proxy" in df.columns else np.zeros(len(df), dtype=np.float32)

        order = np.lexsort((ts_all, u_all))
        u_s, ts_s, i_s = u_all[order], ts_all[order], i_all[order]
        clk_s, pt_s, h_s, ec_s = clk_all[order], pt_all[order], h_all[order], ec_all[order]
        fb_s = classify_4state_feedback(clk_s, pt_s, h_s, self.long_watch_thr)
        d2q_s = np.where(clk_s > 0.0, 1 + np.searchsorted(self.d2q_edges, pt_s, side="right"), 0).astype(np.int64)
        d2q_s = np.clip(d2q_s, 0, NUM_D2Q_BUCKETS - 1)

        uniq_u, starts = np.unique(u_s, return_index=True)
        ends = np.append(starts[1:], len(u_s))
        logs: Dict[int, Dict[str, np.ndarray]] = {}
        ts_scale = max(float(self.ts_unit_scale), 1e-12)
        for uid, s0, s1 in zip(uniq_u.tolist(), starts.tolist(), ends.tolist()):
            t_u = ts_s[s0:s1]
            dt_u = np.zeros(len(t_u), dtype=np.int64)
            if len(t_u) > 1:
                dt_u[1:] = bucketize_delta_seconds((t_u[1:] - t_u[:-1]).astype(np.float64) / ts_scale)
            dt_u[0] = 1
            logs[int(uid)] = {
                "ts": t_u, "item": i_s[s0:s1], "fb": fb_s[s0:s1], "dt": dt_u, "d2q": d2q_s[s0:s1],
                "click": clk_s[s0:s1], "play_time": pt_s[s0:s1], "hate": h_s[s0:s1], "ecpm": ec_s[s0:s1],
            }
        self._user_logs = logs
        return self

    def get_causal_context(self, user_id: int, target_ts: Optional[int]) -> Dict[str, np.ndarray]:
        """Return strictly `< target_ts` rolling history (left-padded/truncated to `max_history_len`)."""
        log = self._user_logs.get(int(user_id))
        if log is None or len(log["ts"]) == 0:
            z = np.zeros(0, dtype=np.int64)
            return {"item": z, "fb": z, "dt": z, "rec": z, "d2q": z, "max_ts": -1}
        t_u = log["ts"]
        end = int(np.searchsorted(t_u, int(target_ts), side="left")) if target_ts is not None else len(t_u)
        if end <= 0:
            z = np.zeros(0, dtype=np.int64)
            return {"item": z, "fb": z, "dt": z, "rec": z, "d2q": z, "max_ts": -1}
        start = max(0, end - self.max_history_len)
        ctx_ts = t_u[start:end]
        ts_scale = max(float(self.ts_unit_scale), 1e-12)
        if target_ts is not None:
            assert int(ctx_ts[-1]) < int(target_ts), f"Causal violation: ctx_max_ts={ctx_ts[-1]} >= target_ts={target_ts}"
            rec_b = bucketize_delta_seconds((int(target_ts) - ctx_ts).astype(np.float64) / ts_scale)
        else:
            rec_b = bucketize_delta_seconds((int(ctx_ts[-1]) - ctx_ts).astype(np.float64) / ts_scale)
        return {
            "item": log["item"][start:end].copy(),
            "fb": log["fb"][start:end].copy(),
            "dt": log["dt"][start:end].copy(),
            "rec": rec_b.astype(np.int64),
            "d2q": log["d2q"][start:end].copy(),
            "max_ts": int(ctx_ts[-1]),
        }

    def build_eval_contexts(
        self,
        eval_users: Sequence[int],
        target_ts_by_user: Optional[Mapping[int, int]] = None,
        global_cutoff_ts: Optional[int] = None,
    ) -> Tuple[Dict[int, Dict[str, np.ndarray]], Dict[str, Any]]:
        """Build strictly causal evaluation contexts for all eval users & verify `ctx_max_ts < cutoff`."""
        ctxs: Dict[int, Dict[str, np.ndarray]] = {}
        n_nonempty, violations, gaps_sec = 0, 0, []
        ts_scale = max(float(self.ts_unit_scale), 1e-12)
        for u in eval_users:
            uid = int(u)
            cutoff = target_ts_by_user.get(uid, global_cutoff_ts) if target_ts_by_user is not None else global_cutoff_ts
            c = self.get_causal_context(uid, cutoff)
            ctxs[uid] = c
            if len(c["item"]) > 0:
                n_nonempty += 1
                if cutoff is not None:
                    if c["max_ts"] >= int(cutoff):
                        violations += 1
                    else:
                        gaps_sec.append(float(int(cutoff) - int(c["max_ts"])) / ts_scale)
        assert violations == 0, f"Causal rolling context violation count={violations}"
        diag = {
            "num_eval_users": int(len(eval_users)),
            "nonempty_context_ratio": round(float(n_nonempty / max(1, len(eval_users))), 6),
            "strict_lt_violations": int(violations),
            "ts_unit_scale": float(self.ts_unit_scale),
            "ts_unit": "ms" if self.ts_unit_scale >= 1000.0 else "s",
            "median_recency_gap_hours": round(float(np.median(gaps_sec) / 3600.0), 3) if gaps_sec else None,
        }
        return ctxs, diag


def build_causal_sft_examples(
    builder: CausalRollingContextBuilder,
    max_examples_per_user: int = 24,
    alpha_d2q: float = 0.65,
    alpha_ecpm: float = 0.25,
    alpha_hate: float = 0.60,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Build strictly causal `< target_ts` per-item D2Q-weighted training examples with skip negatives."""
    rng = np.random.default_rng(int(seed))
    examples: List[Dict[str, Any]] = []
    ec_scale = max(builder.ecpm_scale, 1.0)
    for uid in sorted(builder._user_logs.keys()):
        log = builder._user_logs[uid]
        ts_u, item_u = log["ts"], log["item"]
        clk_u, d2q_u, h_u, ec_u = log["click"], log["d2q"], log["hate"], log["ecpm"]
        pos_idxs = np.flatnonzero(clk_u > 0.0)
        if pos_idxs.size == 0:
            continue
        if len(pos_idxs) > max_examples_per_user:
            pos_idxs = pos_idxs[-max_examples_per_user:]
        skip_idxs = np.flatnonzero((clk_u <= 0.0) | (h_u > 0.0))

        for pos_i in pos_idxs.tolist():
            t_target = int(ts_u[pos_i])
            ctx = builder.get_causal_context(uid, t_target)
            if len(ctx["item"]) == 0:
                continue
            d2q_norm = float(d2q_u[pos_i]) / float(NUM_D2Q_BUCKETS - 1)
            ec_norm = float(np.clip(ec_u[pos_i] / ec_scale, 0.0, 3.0))
            w_item = float(np.clip(1.0 + alpha_d2q * d2q_norm + alpha_ecpm * ec_norm - alpha_hate * float(h_u[pos_i]), 0.25, 4.0))
            # Pick a causal skip/hate negative from strictly prior window (ts < t_target) if available
            neg_item = -1
            if skip_idxs.size > 0:
                prior_skips = skip_idxs[ts_u[skip_idxs] < t_target]
                if prior_skips.size > 0:
                    neg_item = int(item_u[int(prior_skips[int(rng.integers(0, len(prior_skips)))])])
            examples.append({
                "user_id": int(uid),
                "target_item": int(item_u[pos_i]),
                "neg_item": int(neg_item),
                "weight": w_item,
                "ctx": ctx,
            })
    return examples


def extract_rqvae_codebook_init(
    sid_payload: Mapping[str, Any],
    num_items: int,
    rqvae_ckpt_path: Optional[str | Path] = None,
    strict: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Extract (item_codes[N, L], optional codebook_weights[L, K, D_cb]) from RQ-VAE artifacts."""
    num_layers = int(sid_payload["num_layers"])
    codebook_size = int(sid_payload["codebook_size"])
    items = sid_payload["items"]
    item_codes = np.zeros((int(num_items), num_layers), dtype=np.int64)
    for idx in range(int(num_items)):
        rec = items.get(str(idx))
        if rec is not None and "codes" in rec:
            item_codes[idx] = np.asarray(rec["codes"][:num_layers], dtype=np.int64) % max(1, codebook_size)

    cb_weights: Optional[np.ndarray] = None
    if rqvae_ckpt_path is not None and Path(rqvae_ckpt_path).exists():
        err_msg: Optional[str] = None
        try:
            raw_sd = torch.load(rqvae_ckpt_path, map_location="cpu", weights_only=True)
            if isinstance(raw_sd, Mapping):
                sd: Mapping[str, Any] = raw_sd.get("model_state_dict", raw_sd.get("state_dict", raw_sd))
            else:
                sd = {}
            layers: List[np.ndarray] = []
            for l in range(num_layers):
                cand_keys = (
                    f"quantizers.{l}.embedding.weight",
                    f"codebooks.{l}.weight",
                    f"quantizers.{l}.weight",
                )
                matched = None
                for key in cand_keys:
                    if key in sd:
                        t = sd[key]
                        if isinstance(t, torch.Tensor) and t.ndim == 2 and int(t.shape[0]) == codebook_size:
                            matched = t.detach().float().cpu().numpy()
                            break
                if matched is not None:
                    layers.append(matched)
            if len(layers) == num_layers and len({arr.shape[1] for arr in layers}) == 1:
                cb_weights = np.stack(layers, axis=0).astype(np.float32)  # (L, K, D_cb)
            else:
                sample_keys = sorted(str(k) for k in sd.keys())[:12] if isinstance(sd, Mapping) else []
                err_msg = (
                    f"Failed to extract {num_layers}x({codebook_size}, D) RQ-VAE codebook weights from "
                    f"{rqvae_ckpt_path} (matched={len(layers)}/{num_layers}, sample_keys={sample_keys})."
                )
        except Exception as exc:
            err_msg = f"Failed to load RQ-VAE checkpoint {rqvae_ckpt_path}: {exc}"
        if cb_weights is None and err_msg is not None:
            warnings.warn(err_msg, RuntimeWarning, stacklevel=2)
            if strict:
                raise RuntimeError(err_msg)
    return item_codes, cb_weights


def collate_causal_contexts(
    ctxs: Sequence[Mapping[str, np.ndarray]],
    max_len: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Right-pad causal context sequences; returns (items+1, fb, dt, rec, d2q, lengths)."""
    bsz = len(ctxs)
    eff_len = max(1, min(int(max_len), max((len(c["item"]) for c in ctxs), default=1)))
    it_t = np.zeros((bsz, eff_len), dtype=np.int64)  # 0 = PAD/BOS, item_id + 1 for real items
    fb_t = np.zeros((bsz, eff_len), dtype=np.int64)
    dt_t = np.zeros((bsz, eff_len), dtype=np.int64)
    rec_t = np.zeros((bsz, eff_len), dtype=np.int64)
    d2q_t = np.zeros((bsz, eff_len), dtype=np.int64)
    lens = np.ones(bsz, dtype=np.int64)
    for row, c in enumerate(ctxs):
        n = min(eff_len, len(c["item"]))
        if n > 0:
            it_t[row, :n] = c["item"][-n:] + 1
            fb_t[row, :n] = c["fb"][-n:]
            dt_t[row, :n] = c["dt"][-n:]
            rec_t[row, :n] = c["rec"][-n:]
            d2q_t[row, :n] = c["d2q"][-n:]
            lens[row] = n
    return (
        torch.from_numpy(it_t).to(device),
        torch.from_numpy(fb_t).to(device),
        torch.from_numpy(dt_t).to(device),
        torch.from_numpy(rec_t).to(device),
        torch.from_numpy(d2q_t).to(device),
        torch.from_numpy(lens).to(device),
    )


class V20UnifiedGenRec(nn.Module):
    """v2.0 Unified Causal Transformer with optional RQ-VAE Codebook-Initialized Hybrid Dense-SID Head."""

    def __init__(
        self,
        num_items: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 256,
        max_seq_len: int = 32,
        dropout: float = 0.1,
        user_feat_dim: int = 0,
        use_hybrid_sid_head: bool = True,
        item_codes: Optional[np.ndarray] = None,
        codebook_size: int = 64,
        rqvae_codebook_weights: Optional[np.ndarray] = None,
        item_semantic_features: Optional[np.ndarray] = None,
        item_is_ad: Optional[np.ndarray] = None,
        logit_temp: float = 0.20,
    ) -> None:
        super().__init__()
        self.num_items = int(num_items)
        self.d_model = int(d_model)
        self.max_seq_len = int(max_seq_len)
        self.user_feat_dim = max(0, int(user_feat_dim))
        self.use_hybrid_sid_head = bool(use_hybrid_sid_head)
        self.logit_temp = max(0.05, float(logit_temp))

        # Item representation: pure random-init (P0) OR RQ-VAE Codebook + Semantic + Learnable Residual (P1)
        self.pad_bos_emb = nn.Parameter(torch.zeros(1, d_model))
        if self.use_hybrid_sid_head and item_codes is not None:
            codes_arr = np.asarray(item_codes, dtype=np.int64)
            num_layers = int(codes_arr.shape[1])
            self.register_buffer("item_codes", torch.from_numpy(codes_arr))
            self.codebook_embs = nn.ModuleList([nn.Embedding(int(codebook_size), d_model) for _ in range(num_layers)])
            if rqvae_codebook_weights is not None:
                cb_w = torch.from_numpy(np.asarray(rqvae_codebook_weights, dtype=np.float32))
                cb_dim = int(cb_w.shape[-1])
                with torch.no_grad():
                    g = torch.Generator().manual_seed(42)
                    proj = torch.randn(cb_dim, d_model, generator=g) / math.sqrt(max(1, cb_dim))
                    for l in range(min(num_layers, cb_w.shape[0])):
                        w_init = F.normalize(cb_w[l] @ proj, dim=-1) * (1.0 / math.sqrt(num_layers))
                        self.codebook_embs[l].weight.copy_(w_init)
            self.item_residual = nn.Embedding(self.num_items, d_model)
            nn.init.normal_(self.item_residual.weight, mean=0.0, std=0.02)
            self.type_emb = nn.Embedding(2, d_model)
            ad_arr = np.zeros(self.num_items, dtype=np.int64) if item_is_ad is None else np.array(item_is_ad, dtype=np.int64, copy=True)
            self.register_buffer("item_is_ad_buf", torch.from_numpy(ad_arr))
            if item_semantic_features is not None and item_semantic_features.shape[1] > 0:
                sem = np.asarray(item_semantic_features, dtype=np.float32)
                sem = sem / np.maximum(np.linalg.norm(sem, axis=1, keepdims=True), 1e-6)
                self.register_buffer("item_sem_buf", torch.from_numpy(sem))
                self.sem_proj = nn.Linear(int(sem.shape[1]), d_model, bias=False)
            else:
                self.sem_proj = None
            self.item_norm = nn.LayerNorm(d_model)
            self.plain_item_emb = None
        else:
            self.plain_item_emb = nn.Embedding(self.num_items, d_model)
            nn.init.normal_(self.plain_item_emb.weight, mean=0.0, std=0.05)
            self.item_norm = nn.LayerNorm(d_model)
            self.codebook_embs = None
            self.sem_proj = None

        self.item_bias = nn.Parameter(torch.zeros(self.num_items))
        self.fb_emb = nn.Embedding(NUM_FB_STATES, d_model, padding_idx=FB_PAD)
        self.dt_emb = nn.Embedding(NUM_DT_BUCKETS, d_model, padding_idx=0)
        self.rec_emb = nn.Embedding(NUM_DT_BUCKETS, d_model, padding_idx=0)
        self.d2q_emb = nn.Embedding(NUM_D2Q_BUCKETS, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.user_proj = nn.Linear(self.user_feat_dim, d_model) if self.user_feat_dim > 0 else None
        self.pepnet_gate = PEPNetGateNU(self.user_feat_dim, d_model) if self.user_feat_dim > 0 else None
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([DecoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.query_proj = nn.Linear(d_model, d_model, bias=False)

    def get_all_item_embeddings(self) -> torch.Tensor:
        """Return unified `(num_items, d_model)` item embeddings for full-catalog scoring."""
        if self.codebook_embs is not None:
            e = self.item_residual.weight + self.type_emb(self.item_is_ad_buf)
            for l, cb in enumerate(self.codebook_embs):
                e = e + cb(self.item_codes[:, l])
            if self.sem_proj is not None:
                e = e + self.sem_proj(self.item_sem_buf)
            return self.item_norm(e)
        assert self.plain_item_emb is not None
        return self.item_norm(self.plain_item_emb.weight)

    def encode_user_hidden(
        self,
        item_ids_plus1: torch.Tensor,
        fb_ids: torch.Tensor,
        dt_ids: torch.Tensor,
        rec_ids: torch.Tensor,
        d2q_ids: torch.Tensor,
        lengths: torch.Tensor,
        user_features: Optional[torch.Tensor] = None,
        all_item_embs: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode causal rolling sequence into user hidden state `h_u` of shape `(B, d_model)`."""
        bsz, seq_len = item_ids_plus1.shape
        item_tbl = self.get_all_item_embeddings() if all_item_embs is None else all_item_embs
        full_tbl = torch.cat([self.pad_bos_emb, item_tbl], dim=0)  # (N + 1, d)
        pos = torch.arange(seq_len, device=item_ids_plus1.device).unsqueeze(0)
        x = (
            full_tbl[item_ids_plus1]
            + self.fb_emb(fb_ids)
            + self.dt_emb(dt_ids)
            + self.rec_emb(rec_ids)
            + self.d2q_emb(d2q_ids)
            + self.pos_emb(pos)
        )
        gate_out: Optional[torch.Tensor] = None
        if self.user_proj is not None and user_features is not None:
            uf = user_features[:, : self.user_feat_dim]
            x = x + self.user_proj(uf).unsqueeze(1)
            if self.pepnet_gate is not None:
                gate_in, gate_out = self.pepnet_gate(uf)
                x = x * gate_in.unsqueeze(1)
        x = self.drop(x)
        for blk in self.blocks:
            x, _ = blk(x, past_kv=None, use_cache=False)
        x = self.norm(x)
        if gate_out is not None:
            x = x * gate_out.unsqueeze(1)
        last_idx = (lengths - 1).clamp(min=0, max=seq_len - 1)
        return x[torch.arange(bsz, device=x.device), last_idx]

    def score_full_catalog(
        self,
        h_u: torch.Tensor,
        all_item_embs: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Single-matmul full-catalog exact logits `(B, num_items)`."""
        item_tbl = self.get_all_item_embeddings() if all_item_embs is None else all_item_embs
        q_u = F.normalize(self.query_proj(h_u), dim=-1)
        k_i = F.normalize(item_tbl, dim=-1)
        return (q_u @ k_i.t()) / self.logit_temp + self.item_bias.unsqueeze(0)


def resolve_v20_backbone_arch(
    cfg: Mapping[str, Any],
    smoke: bool = False,
    d_model: Optional[int] = None,
    n_heads: Optional[int] = None,
    n_layers: Optional[int] = None,
    d_ff: Optional[int] = None,
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    lr: Optional[float] = None,
) -> Dict[str, Any]:
    """Resolve v2.1 backbone architecture matching ~19.5M sft_v15 capacity in full mode & lightweight in smoke."""
    gcfg = cfg.get("genrec", {}) if isinstance(cfg, Mapping) else {}
    vcfg = cfg.get("v20", {}) if isinstance(cfg, Mapping) else {}
    if smoke:
        dm = int(d_model) if d_model is not None else 64
        nh = int(n_heads) if n_heads is not None else 4
        nl = int(n_layers) if n_layers is not None else 2
        ff = int(d_ff) if d_ff is not None else dm * 2
        ep = int(epochs) if epochs is not None else 3
        bs = int(batch_size) if batch_size is not None else 64
        lr_v = float(lr) if lr is not None else 2e-3
    else:
        dm = int(d_model if d_model is not None else vcfg.get("d_model", gcfg.get("d_model", 384)))
        nh = int(n_heads if n_heads is not None else vcfg.get("n_heads", gcfg.get("n_heads", 6)))
        default_nl = max(1, int(gcfg.get("n_layers", 8)) - 1) if int(gcfg.get("n_layers", 8)) >= 6 else int(gcfg.get("n_layers", 6))
        nl = int(n_layers if n_layers is not None else vcfg.get("n_layers", default_nl))
        ff = int(d_ff if d_ff is not None else vcfg.get("d_ff", gcfg.get("d_ff", dm * 4)))
        ep = int(epochs if epochs is not None else vcfg.get("epochs", gcfg.get("epochs", 12)))
        bs = int(batch_size if batch_size is not None else vcfg.get("batch_size", 256))
        lr_v = float(lr if lr is not None else vcfg.get("lr", 1e-3))
    return {"d_model": dm, "n_heads": nh, "n_layers": nl, "d_ff": ff, "epochs": ep, "batch_size": bs, "lr": lr_v}


def train_v20_causal_debiased_sft(
    model: V20UnifiedGenRec,
    examples: Sequence[Mapping[str, Any]],
    log_q: np.ndarray,
    device: torch.device,
    user_features: Optional[np.ndarray] = None,
    epochs: int = 5,
    batch_size: int = 128,
    lr: float = 2e-3,
    tau_logq: float = 0.50,
    lambda_neg: float = 0.15,
    allow_fp16: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train V20UnifiedGenRec with per-item D2Q weights, Log-Q exposure debiasing, skip-neg contrast & T4-safe AMP."""
    torch.manual_seed(int(seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))
    configure_cuda_perf(device)
    model = model.to(device)
    if not examples:
        return {"epochs_run": 0, "final_loss": 0.0, "num_examples": 0, "amp_fp16_enabled": False}

    log_q_t = torch.from_numpy(np.asarray(log_q, dtype=np.float32)).to(device)
    opt = build_adamw(model.parameters(), lr=float(lr), weight_decay=1e-2, device=device)
    scaler = build_grad_scaler(device, allow_fp16=bool(allow_fp16))
    rng = np.random.default_rng(int(seed))
    bs = max(1, int(batch_size))
    n_ep = max(1, int(epochs))
    steps_per_ep = max(1, (len(examples) + bs - 1) // bs)
    total_steps = n_ep * steps_per_ep
    warmup_steps = max(1, int(round(0.10 * total_steps)))
    use_uf = user_features is not None and model.user_feat_dim > 0
    g_step = 0
    ep_logs: List[Dict[str, float]] = []

    for ep in range(1, n_ep + 1):
        model.train()
        order = rng.permutation(len(examples)).tolist()
        sum_loss, sum_ce, sum_neg, n_st = 0.0, 0.0, 0.0, 0
        for s in range(0, len(order), bs):
            g_step += 1
            if g_step <= warmup_steps:
                cur_lr = float(lr) * (g_step / float(warmup_steps))
            else:
                prog = min(1.0, (g_step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
                cur_lr = float(lr) * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            chunk = [examples[i] for i in order[s : s + bs]]
            it_t, fb_t, dt_t, rec_t, d2q_t, lens = collate_causal_contexts([e["ctx"] for e in chunk], model.max_seq_len, device)
            targets = torch.tensor([int(e["target_item"]) for e in chunk], dtype=torch.long, device=device)
            weights = torch.tensor([float(e["weight"]) for e in chunk], dtype=torch.float32, device=device)
            negs = torch.tensor([int(e["neg_item"]) for e in chunk], dtype=torch.long, device=device)
            uf_t = torch.from_numpy(np.stack([user_features[int(e["user_id"])] for e in chunk], axis=0).astype(np.float32)).to(device) if use_uf else None

            opt.zero_grad(set_to_none=True)
            with amp_autocast_context(device, allow_fp16=bool(allow_fp16)):
                all_embs = model.get_all_item_embeddings()
                h_u = model.encode_user_hidden(it_t, fb_t, dt_t, rec_t, d2q_t, lens, user_features=uf_t, all_item_embs=all_embs)
                raw_logits = model.score_full_catalog(h_u, all_item_embs=all_embs)
                # Log-Q exposure prior correction during training -> raw_logits learns debiased preference
                debiased_logits = raw_logits + float(tau_logq) * log_q_t.unsqueeze(0)
                ce_per = F.cross_entropy(debiased_logits.float(), targets, reduction="none")
                ce_loss = (ce_per * weights).sum() / weights.sum().clamp_min(1e-6)

                neg_mask = negs >= 0
                if bool(neg_mask.any()) and float(lambda_neg) > 0.0:
                    pos_s = raw_logits[neg_mask, targets[neg_mask]].float()
                    neg_s = raw_logits[neg_mask, negs[neg_mask]].float()
                    neg_loss = F.softplus(neg_s - pos_s + 0.5).mean()
                else:
                    neg_loss = torch.zeros((), device=device)
                loss = ce_loss + float(lambda_neg) * neg_loss

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sum_loss += float(loss.detach().item())
            sum_ce += float(ce_loss.detach().item())
            sum_neg += float(neg_loss.detach().item())
            n_st += 1

        ep_logs.append({
            "epoch": float(ep), "lr": round(cur_lr, 6),
            "loss": round(sum_loss / max(1, n_st), 5),
            "ce_loss": round(sum_ce / max(1, n_st), 5),
            "neg_loss": round(sum_neg / max(1, n_st), 5),
        })
    return {
        "epochs_run": n_ep, "num_examples": int(len(examples)),
        "final_loss": ep_logs[-1]["loss"], "amp_fp16_enabled": bool(scaler.is_enabled()),
        "epoch_logs": ep_logs,
    }


@torch.no_grad()
def decode_hybrid_mix_slate_batch(
    model: V20UnifiedGenRec,
    user_contexts: Mapping[int, Mapping[str, np.ndarray]],
    item_is_ad: np.ndarray,
    device: torch.device,
    user_features: Optional[np.ndarray] = None,
    top_k: int = 10,
    target_ad_slots: int = 2,
    ad_slot_min: int = 1,
    ad_slot_max: int = 2,
    ad_slot_strategy: str = "fixed_interleave",
    batch_size: int = 256,
    exclude_seen: bool = False,
) -> Dict[int, List[int]]:
    """Single-forward full-catalog exact Top-K mix-ranking (zero beam pruning, AdRatio==0.200, 0 consec ads)."""
    model.eval()
    is_ad = np.asarray(item_is_ad, dtype=np.int64)
    org_idx = torch.from_numpy(np.flatnonzero(is_ad == 0)).to(device)
    ad_idx = torch.from_numpy(np.flatnonzero(is_ad == 1)).to(device)
    k_org = min(int(len(org_idx)), max(int(top_k), int(top_k) - int(target_ad_slots) + 4))
    k_ad = min(int(len(ad_idx)), max(int(target_ad_slots) + 2, 4))
    all_embs = model.get_all_item_embeddings()
    use_uf = user_features is not None and model.user_feat_dim > 0
    users = sorted(int(u) for u in user_contexts.keys())
    recs: Dict[int, List[int]] = {}

    for s in range(0, len(users), max(1, int(batch_size))):
        u_chunk = users[s : s + max(1, int(batch_size))]
        ctxs = [user_contexts[u] for u in u_chunk]
        it_t, fb_t, dt_t, rec_t, d2q_t, lens = collate_causal_contexts(ctxs, model.max_seq_len, device)
        uf_t = torch.from_numpy(np.stack([user_features[u] for u in u_chunk], axis=0).astype(np.float32)).to(device) if use_uf else None
        with amp_autocast_context(device, allow_fp16=True):
            h_u = model.encode_user_hidden(it_t, fb_t, dt_t, rec_t, d2q_t, lens, user_features=uf_t, all_item_embs=all_embs)
            logits = model.score_full_catalog(h_u, all_item_embs=all_embs).float()
        if exclude_seen:
            for row, c in enumerate(ctxs):
                if len(c["item"]) > 0:
                    logits[row, torch.from_numpy(c["item"]).to(device)] = -1e9
        org_sc, org_pos = torch.topk(logits[:, org_idx], k=k_org, dim=-1) if k_org > 0 else (None, None)
        ad_sc, ad_pos = torch.topk(logits[:, ad_idx], k=k_ad, dim=-1) if k_ad > 0 else (None, None)
        org_ids_b = org_idx[org_pos].cpu().numpy() if org_pos is not None else None
        org_sc_b = org_sc.cpu().numpy() if org_sc is not None else None
        ad_ids_b = ad_idx[ad_pos].cpu().numpy() if ad_pos is not None else None
        ad_sc_b = ad_sc.cpu().numpy() if ad_sc is not None else None

        for row, uid in enumerate(u_chunk):
            org_cands = [(int(i), float(sc)) for i, sc in zip(org_ids_b[row].tolist(), org_sc_b[row].tolist())] if org_ids_b is not None else []
            ad_cands = [(int(i), float(sc)) for i, sc in zip(ad_ids_b[row].tolist(), ad_sc_b[row].tolist())] if ad_ids_b is not None else []
            recs[uid] = _interleave_mix_slate(
                org_cands=org_cands, ad_cands=ad_cands, top_k=int(top_k),
                target_ad_slots=int(target_ad_slots), ad_slot_min=int(ad_slot_min),
                ad_slot_max=int(ad_slot_max), ad_slot_strategy=ad_slot_strategy,
            )
    return recs


@torch.no_grad()
def extract_backbone_user_hidden(
    model: V20UnifiedGenRec,
    user_contexts: Mapping[int, Mapping[str, np.ndarray]],
    device: torch.device,
    user_features: Optional[np.ndarray] = None,
    batch_size: int = 256,
) -> Tuple[Dict[int, np.ndarray], np.ndarray]:
    """Extract frozen backbone hidden states `h_u` (stop-gradient) and item embeddings `e_i`."""
    model.eval()
    all_embs = model.get_all_item_embeddings()
    use_uf = user_features is not None and model.user_feat_dim > 0
    users = sorted(int(u) for u in user_contexts.keys())
    h_map: Dict[int, np.ndarray] = {}
    for s in range(0, len(users), max(1, int(batch_size))):
        u_chunk = users[s : s + max(1, int(batch_size))]
        ctxs = [user_contexts[u] for u in u_chunk]
        it_t, fb_t, dt_t, rec_t, d2q_t, lens = collate_causal_contexts(ctxs, model.max_seq_len, device)
        uf_t = torch.from_numpy(np.stack([user_features[u] for u in u_chunk], axis=0).astype(np.float32)).to(device) if use_uf else None
        with amp_autocast_context(device, allow_fp16=True):
            h_u = model.encode_user_hidden(it_t, fb_t, dt_t, rec_t, d2q_t, lens, user_features=uf_t, all_item_embs=all_embs)
        h_np = h_u.detach().float().cpu().numpy()
        for row, uid in enumerate(u_chunk):
            h_map[uid] = h_np[row]
    return h_map, all_embs.detach().float().cpu().numpy()


class _OrthogonalNeuralResidualMember(nn.Module):
    """Low-rank dual-tower residual critic: `<P_u(h_u) - mu_u, P_i(e_i)>` (exact 0 between-item mean)."""

    def __init__(self, d_in: int, rank: int = 32, dropout: float = 0.15) -> None:
        super().__init__()
        self.u_net = nn.Sequential(
            nn.LayerNorm(d_in), nn.Linear(d_in, rank), nn.SiLU(), nn.Dropout(dropout), nn.Linear(rank, rank),
        )
        self.i_net = nn.Sequential(
            nn.LayerNorm(d_in), nn.Linear(d_in, rank), nn.SiLU(), nn.Dropout(dropout), nn.Linear(rank, rank),
        )
        self.register_buffer("u_pop_mean", torch.zeros(rank))

    def set_population_mean(self, h_pop: torch.Tensor) -> None:
        with torch.no_grad():
            self.u_pop_mean.copy_(self.u_net(h_pop).mean(dim=0))

    def forward_pairs(self, h_u: torch.Tensor, e_i: torch.Tensor) -> torch.Tensor:
        pu = self.u_net(h_u) - self.u_pop_mean.unsqueeze(0)
        pi = self.i_net(e_i)
        return (pu * pi).sum(dim=-1)

    @torch.no_grad()
    def forward_full_catalog(self, h_u: torch.Tensor, all_e: torch.Tensor) -> torch.Tensor:
        pu = self.u_net(h_u) - self.u_pop_mean.unsqueeze(0)
        pi = self.i_net(all_e)
        return pu @ pi.t()


class BackboneNeuralResidualCritic:
    """Strictly rand_cal-only Backbone hidden-state orthogonal Neural Residual Critic with Bootstrap LCB."""

    def __init__(
        self,
        num_items: int,
        d_model: int,
        top_k: int = 10,
        utility_weights: Optional[Mapping[str, float]] = None,
        n_folds: int = 5,
        n_boot_per_fold: int = 3,
        rank: int = 32,
        eb_prior: float = 20.0,
        epochs: int = 12,
        batch_size: int = 256,
        lr: float = 2e-3,
        seed: int = 42,
    ) -> None:
        self.num_items = int(num_items)
        self.d_model = int(d_model)
        self.top_k = max(1, int(top_k))
        self.utility_weights = dict(utility_weights or DEFAULT_UTILITY_WEIGHTS)
        self.n_folds = max(2, int(n_folds))
        self.n_boot_per_fold = max(2, int(n_boot_per_fold))
        self.rank = max(8, int(rank))
        self.eb_prior = float(eb_prior)
        self.epochs = max(2, int(epochs))
        self.batch_size = max(16, int(batch_size))
        self.lr = float(lr)
        self.seed = int(seed)

        self.fold_eb_mu: List[np.ndarray] = []
        self.fold_eb_se: List[np.ndarray] = []
        self.fold_hate: List[np.ndarray] = []
        self.fold_members: List[List[_OrthogonalNeuralResidualMember]] = []
        self.oof_user_fold_map: Dict[int, int] = {}
        self.all_item_embs_np: Optional[np.ndarray] = None
        self.p0_critic_gate: Dict[str, Any] = {}
        self.provenance: Dict[str, Any] = {}

    def _fit_one_member(
        self,
        h_tr: torch.Tensor,
        i_tr: torch.Tensor,
        y_res: torch.Tensor,
        e_all: torch.Tensor,
        h_pop: torch.Tensor,
        device: torch.device,
        seed: int,
    ) -> _OrthogonalNeuralResidualMember:
        torch.manual_seed(int(seed))
        m = _OrthogonalNeuralResidualMember(self.d_model, rank=self.rank, dropout=0.15).to(device)
        opt = build_adamw(m.parameters(), lr=self.lr, weight_decay=2e-2, device=device)
        n = int(h_tr.shape[0])
        bs = min(self.batch_size, max(8, n))
        rng = np.random.default_rng(int(seed))
        for _ in range(self.epochs):
            m.train()
            perm = rng.permutation(n)
            for s in range(0, n, bs):
                idx = torch.from_numpy(perm[s : s + bs]).to(device)
                pu = m.u_net(h_tr[idx])
                pu_c = pu - pu.mean(dim=0, keepdim=True)
                pred = (pu_c * m.i_net(e_all[i_tr[idx]])).sum(dim=-1)
                loss = F.huber_loss(pred, y_res[idx], delta=2.0)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
        m.eval()
        m.set_population_mean(h_pop)
        return m.to("cpu")


    def fit(
        self,
        rand_cal_df: pd.DataFrame,
        user_hidden_map: Mapping[int, np.ndarray],
        all_item_embs: np.ndarray,
        device: torch.device,
        train_max_ts: Optional[int] = None,
        source_split: str = "rand_cal",
        min_delta_r2: float = 0.002,
        n_bootstrap: int = 100,
    ) -> Dict[str, Any]:
        """Fit 5-fold user-disjoint OOF Backbone Neural Residual Critic strictly on post-train rand_cal."""
        df, post_applied = filter_post_train_cal_df(rand_cal_df, train_max_ts)
        if len(df) == 0:
            raise ValueError("Cannot fit BackboneNeuralResidualCritic on empty rand_cal DataFrame.")

        self.all_item_embs_np = np.ascontiguousarray(all_item_embs, dtype=np.float32)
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

        zero_h = np.zeros(self.d_model, dtype=np.float32)
        h_rows = np.stack([user_hidden_map.get(int(u), zero_h) for u in u_ids.tolist()], axis=0).astype(np.float32)
        pop_users = sorted(user_hidden_map.keys())
        h_pop_np = np.stack([user_hidden_map[u] for u in pop_users], axis=0).astype(np.float32) if pop_users else h_rows
        if len(h_pop_np) > 2048:
            p_rng = np.random.default_rng(self.seed)
            h_pop_np = h_pop_np[p_rng.choice(len(h_pop_np), size=2048, replace=False)]

        e_all_t = torch.from_numpy(self.all_item_embs_np).to(device)
        h_pop_t = torch.from_numpy(h_pop_np).to(device)

        uniq_u = np.sort(np.unique(u_ids))
        rng = np.random.default_rng(self.seed)
        perm_u = rng.permutation(uniq_u)
        eff_k = max(2, min(self.n_folds, len(uniq_u)))
        self.oof_user_fold_map = {int(u): int(idx % eff_k) for idx, u in enumerate(perm_u.tolist())}
        row_folds = np.array([self.oof_user_fold_map[int(u)] for u in u_ids.tolist()], dtype=np.int64)

        self.fold_eb_mu, self.fold_eb_se, self.fold_hate, self.fold_members = [], [], [], []
        oof_s1 = np.zeros(len(df), dtype=np.float64)
        oof_s2 = np.zeros(len(df), dtype=np.float64)

        for f in range(eff_k):
            va_idx = np.flatnonzero(row_folds == f)
            tr_idx = np.flatnonzero(row_folds != f)
            if tr_idx.size < 9 or va_idx.size == 0:
                tr_idx = np.arange(len(df))
                va_idx = np.arange(len(df))

            eb_mu, eb_se, hate_eb = _compute_item_only_eb_and_se(
                i_ids[tr_idx], y_mat[tr_idx], util[tr_idx], num_items=self.num_items, eb_prior=self.eb_prior
            )
            # Nested 3-way user-disjoint inner OOF for Stage-1 EB so tr_idx residuals have ZERO in-sample EB leak
            f_rng = np.random.default_rng(self.seed + 137 * f)
            tr_u_uniq = np.sort(np.unique(u_ids[tr_idx]))
            if len(tr_u_uniq) >= 3:
                u_perm = f_rng.permutation(tr_u_uniq)
                u_bag = {int(u): int(idx % 3) for idx, u in enumerate(u_perm.tolist())}
                tr_inner = np.array([u_bag[int(u)] for u in u_ids[tr_idx].tolist()], dtype=np.int64)
            else:
                tr_inner = f_rng.permutation(len(tr_idx)) % 3
            s1_tr_oof = np.empty(len(tr_idx), dtype=np.float64)
            for j in range(3):
                other = tr_idx[tr_inner != j]
                bj_mask = tr_inner == j
                eb_o, _, _ = _compute_item_only_eb_and_se(
                    i_ids[other], y_mat[other], util[other], num_items=self.num_items, eb_prior=self.eb_prior
                )
                s1_tr_oof[bj_mask] = eb_o[i_ids[tr_idx[bj_mask]]]
            res_tr = (util[tr_idx] - s1_tr_oof).astype(np.float32)

            h_tr_t = torch.from_numpy(h_rows[tr_idx]).to(device)
            i_tr_t = torch.from_numpy(i_ids[tr_idx]).to(device)
            y_res_t = torch.from_numpy(res_tr).to(device)

            members: List[_OrthogonalNeuralResidualMember] = []
            for b_i in range(self.n_boot_per_fold):
                sel = np.arange(len(tr_idx)) if b_i == 0 else f_rng.choice(len(tr_idx), size=len(tr_idx), replace=True)
                sel_t = torch.from_numpy(sel).to(device)
                members.append(self._fit_one_member(
                    h_tr_t[sel_t], i_tr_t[sel_t], y_res_t[sel_t], e_all_t, h_pop_t, device, seed=self.seed + 401 * f + 17 * b_i
                ))

            self.fold_eb_mu.append(eb_mu.astype(np.float32))
            self.fold_eb_se.append(eb_se.astype(np.float32))
            self.fold_hate.append(hate_eb.astype(np.float32))
            self.fold_members.append(members)

            oof_s1[va_idx] = eb_mu[i_ids[va_idx]]
            h_va_t = torch.from_numpy(h_rows[va_idx])
            e_va_t = torch.from_numpy(self.all_item_embs_np[i_ids[va_idx]])
            with torch.no_grad():
                va_preds = [m.forward_pairs(h_va_t, e_va_t).numpy() for m in members]
            oof_s2[va_idx] = np.mean(va_preds, axis=0)

        var_u = float(np.var(util))
        r2_s1 = float(1.0 - np.mean((util - oof_s1) ** 2) / max(var_u, 1e-12))
        r2_comb = float(1.0 - np.mean((util - (oof_s1 + oof_s2)) ** 2) / max(var_u, 1e-12))
        delta_r2 = r2_comb - r2_s1
        res_true = util - oof_s1
        res_r2 = float(1.0 - np.mean((res_true - oof_s2) ** 2) / max(float(np.var(res_true)), 1e-12))
        tot_s2_var = float(np.var(oof_s2))
        if tot_s2_var > 1e-12:
            cnt_i = np.bincount(i_ids, minlength=self.num_items).astype(np.float64)
            mean_i = np.bincount(i_ids, weights=oof_s2, minlength=self.num_items) / np.maximum(cnt_i, 1.0)
            between_share = float(np.var(mean_i[i_ids]) / tot_s2_var)
        else:
            between_share = 0.0
        tau_info = _within_user_kendall_gain(u_ids, util, oof_s1 + oof_s2, oof_s1, n_bootstrap=n_bootstrap, seed=self.seed)
        p0_ok = bool((delta_r2 >= float(min_delta_r2)) or (tau_info["delta_tau_ci_95"][0] > 0.0))
        self.p0_critic_gate = {
            "user_disjoint_folds": int(eff_k),
            "oof_r2_stage1_item_only": round(r2_s1, 6),
            "oof_r2_stage1_plus_neural_res": round(r2_comb, 6),
            "delta_r2": round(delta_r2, 6),
            "residual_target_r2": round(res_r2, 6),
            "s2_between_item_var_share": round(between_share, 6),
            "within_user_kendall": tau_info,
            "residual_signal_passed": p0_ok,
            "recommended_fallback_gamma0": not p0_ok,
        }
        src_low = str(source_split).lower()
        self.provenance = {
            "method": "v20_backbone_neural_residual_critic",
            "source_split": str(source_split),
            "num_fit_rows": int(len(df)),
            "post_train_filter_applied": bool(post_applied),
            "user_eb_excluded": True,
            "proxy_simulator_used": False,
            "rand_ope_touched": bool("rand_ope" in src_low),
            "test_touched": bool("test" in src_low),
            "p0_critic_gate": self.p0_critic_gate,
        }
        return self.provenance

    def _pooled_stage1_1d(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return pooled 1D float32 `(num_items,)` Stage-1 (mu, std, hate) vectors (~30 KB each)."""
        mu_arr = np.stack(self.fold_eb_mu, axis=0).astype(np.float32)
        se_arr = np.stack(self.fold_eb_se, axis=0).astype(np.float32)
        ht_arr = np.stack(self.fold_hate, axis=0).astype(np.float32)
        s1_mu = np.mean(mu_arr, axis=0, dtype=np.float32)
        s1_var = np.mean(se_arr * se_arr, axis=0, dtype=np.float32) + np.var(mu_arr, axis=0, dtype=np.float32)
        return s1_mu, np.sqrt(np.maximum(0.0, s1_var)).astype(np.float32), np.mean(ht_arr, axis=0, dtype=np.float32)

    @torch.no_grad()
    def _fold_s2_chunk(self, sub_h: torch.Tensor, e_t: torch.Tensor, f: int) -> Tuple[np.ndarray, np.ndarray]:
        members = self.fold_members[f]
        n_m = float(len(members))
        m_sum = np.zeros((int(sub_h.shape[0]), self.num_items), dtype=np.float32)
        m_sq = np.zeros_like(m_sum)
        for m in members:
            p = m.forward_full_catalog(sub_h, e_t).numpy().astype(np.float32, copy=False)
            m_sum += p
            m_sq += p * p
        mu = m_sum / n_m
        var = np.maximum(0.0, m_sq / n_m - mu * mu)
        return mu, var

    @torch.no_grad()
    def _pooled_s2_chunk(self, sub_h: torch.Tensor, e_t: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
        k = float(len(self.fold_members))
        sum_mu = np.zeros((int(sub_h.shape[0]), self.num_items), dtype=np.float32)
        sum_mu_sq = np.zeros_like(sum_mu)
        sum_var = np.zeros_like(sum_mu)
        for f in range(len(self.fold_members)):
            f_mu, f_var = self._fold_s2_chunk(sub_h, e_t, f)
            sum_mu += f_mu
            sum_mu_sq += f_mu * f_mu
            sum_var += f_var
        mu = sum_mu / k
        tot_var = np.maximum(0.0, sum_var / k + np.maximum(0.0, sum_mu_sq / k - mu * mu))
        return mu, np.sqrt(tot_var).astype(np.float32)

    @torch.no_grad()
    def predict_full_catalog_decomposed(
        self,
        h_batch: np.ndarray,
        user_ids: Optional[Sequence[int]] = None,
        oof_mode: bool = False,
        chunk_size: int = 1024,
    ) -> Dict[str, np.ndarray]:
        """Predict float32 Stage-1 (1D broadcast when pooled) & chunked Stage-2 residual mean/std."""
        assert self.all_item_embs_np is not None
        bsz, n_items = int(len(h_batch)), self.num_items
        cs = max(1, int(chunk_size))
        if bsz == 0:
            z = np.zeros((0, n_items), dtype=np.float32)
            return {"s1_mu": z, "s1_std": z, "s2_mu": z, "s2_std": z, "hate": z}

        k = len(self.fold_members)
        e_t = torch.from_numpy(self.all_item_embs_np)
        h_t = torch.from_numpy(np.ascontiguousarray(h_batch, dtype=np.float32))
        p_s1_mu, p_s1_std, p_hate = self._pooled_stage1_1d()
        s2_mu = np.empty((bsz, n_items), dtype=np.float32)
        s2_std = np.empty((bsz, n_items), dtype=np.float32)

        if oof_mode and user_ids is not None and self.oof_user_fold_map:
            s1_mu = np.empty((bsz, n_items), dtype=np.float32)
            s1_std = np.empty((bsz, n_items), dtype=np.float32)
            hate = np.empty((bsz, n_items), dtype=np.float32)
            uf = np.array([self.oof_user_fold_map.get(int(u), -1) for u in user_ids], dtype=np.int64)
            for f in range(k):
                idx = np.flatnonzero(uf == f)
                if idx.size == 0:
                    continue
                s1_mu[idx] = self.fold_eb_mu[f]
                s1_std[idx] = self.fold_eb_se[f]
                hate[idx] = self.fold_hate[f]
                for s in range(0, idx.size, cs):
                    sub = idx[s : s + cs]
                    fm, fv = self._fold_s2_chunk(h_t[torch.from_numpy(sub)], e_t, f)
                    s2_mu[sub], s2_std[sub] = fm, np.sqrt(fv).astype(np.float32)
            unseen = np.flatnonzero(uf < 0)
            if unseen.size > 0:
                s1_mu[unseen], s1_std[unseen], hate[unseen] = p_s1_mu, p_s1_std, p_hate
                for s in range(0, unseen.size, cs):
                    sub = unseen[s : s + cs]
                    s2_mu[sub], s2_std[sub] = self._pooled_s2_chunk(h_t[torch.from_numpy(sub)], e_t)
            return {"s1_mu": s1_mu, "s1_std": s1_std, "s2_mu": s2_mu, "s2_std": s2_std, "hate": hate}

        for s in range(0, bsz, cs):
            s2_mu[s : s + cs], s2_std[s : s + cs] = self._pooled_s2_chunk(h_t[s : s + cs], e_t)
        return {"s1_mu": p_s1_mu, "s1_std": p_s1_std, "s2_mu": s2_mu, "s2_std": s2_std, "hate": p_hate}

    def predict_full_catalog_lcb(
        self,
        h_batch: np.ndarray,
        gamma: float = 0.5,
        alpha_item: float = 0.5,
        alpha_res: float = 0.5,
        lambda_hate: float = 0.0,
        user_ids: Optional[Sequence[int]] = None,
        oof_mode: bool = False,
        chunk_size: int = 1024,
    ) -> np.ndarray:
        bsz, n_items = int(len(h_batch)), self.num_items
        if bsz == 0:
            return np.zeros((0, n_items), dtype=np.float32)
        cs = max(1, int(chunk_size))
        out = np.empty((bsz, n_items), dtype=np.float32)
        for s in range(0, bsz, cs):
            u_sub = user_ids[s : s + cs] if user_ids is not None else None
            d = self.predict_full_catalog_decomposed(h_batch[s : s + cs], user_ids=u_sub, oof_mode=oof_mode, chunk_size=cs)
            out[s : s + cs] = (
                (d["s1_mu"] - float(alpha_item) * d["s1_std"])
                + float(gamma) * (d["s2_mu"] - float(alpha_res) * d["s2_std"])
                - float(lambda_hate) * d["hate"]
            )
        return out


@torch.no_grad()
def select_soft_awr_hyperparams_on_cal_val(
    ref_model: V20UnifiedGenRec,
    critic: BackboneNeuralResidualCritic,
    cal_contexts: Mapping[int, Mapping[str, np.ndarray]],
    val_contexts: Mapping[int, Mapping[str, np.ndarray]],
    rand_cal_df: pd.DataFrame,
    val_df: pd.DataFrame,
    item_is_ad: np.ndarray,
    device: torch.device,
    user_features: Optional[np.ndarray] = None,
    gamma_grid: Sequence[float] = (0.0, 0.5, 1.0),
    beta_org_grid: Sequence[float] = (0.35, 0.55, 0.80, 1.20),
    beta_ad_grid: Sequence[float] = (0.20, 0.35),
    lambda_hate_grid: Sequence[float] = (0.0, 20.0, 50.0, 100.0),
    hate_snips_cap: Optional[float] = None,
    alpha_item: float = 0.5,
    alpha_res: float = 0.5,
    val_ndcg_floor: float = 0.0315,
    top_k: int = 10,
    target_ad_slots: int = 2,
    ad_slot_strategy: str = "fixed_interleave",
    utility_weights: Optional[Mapping[str, float]] = None,
    train_max_ts: Optional[int] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Select (gamma, lambda_hate, beta_org, beta_ad) strictly on `(rand_cal OOF, val_df)` (ZERO rand_ope/test touch!)."""
    if any(float(b) < 0.10 for b in beta_ad_grid):
        raise ValueError(f"v2.0 forbids beta_ad < 0.10 Dirac spikes; got {list(beta_ad_grid)}")

    cal_norm, _ = filter_post_train_cal_df(rand_cal_df, train_max_ts)
    is_ad = np.asarray(item_is_ad, dtype=np.int64)
    org_idx = np.flatnonzero(is_ad == 0)
    ad_idx = np.flatnonzero(is_ad == 1)
    k_o = min(len(org_idx), max(top_k, top_k - target_ad_slots + 2))
    k_a = min(len(ad_idx), max(target_ad_slots + 2, 4))
    eff_gammas = (0.0,) if critic.p0_critic_gate.get("recommended_fallback_gamma0", False) else tuple(float(g) for g in gamma_grid)
    lambdas_h = tuple(float(lh) for lh in lambda_hate_grid) if lambda_hate_grid else (0.0,)
    betas_o = tuple(float(b) for b in beta_org_grid)
    betas_a = tuple(float(b) for b in beta_ad_grid)
    cfgs = [(g, lh, bo, ba) for g in eff_gammas for lh in lambdas_h for bo in betas_o for ba in betas_a]

    def _row_topk(scores: np.ndarray, k_top: int) -> Tuple[np.ndarray, np.ndarray]:
        n_rows, n_cols = scores.shape
        if k_top <= 0 or n_cols == 0:
            return np.zeros((n_rows, 0), dtype=np.int64), np.zeros((n_rows, 0), dtype=np.float32)
        if n_cols > k_top:
            idx = np.argpartition(-scores, k_top - 1, axis=1)[:, :k_top]
            vals = np.take_along_axis(scores, idx, axis=1)
        else:
            idx = np.broadcast_to(np.arange(n_cols, dtype=np.int64)[None, :], (n_rows, n_cols)).copy()
            vals = scores
        order = np.argsort(-vals, axis=1, kind="mergesort")
        return np.take_along_axis(idx, order, axis=1), np.take_along_axis(vals, order, axis=1)

    def _stream_decode_split(
        u_ctxs: Mapping[int, Mapping[str, np.ndarray]], oof: bool, chunk_size: int = 1024
    ) -> Dict[Tuple[float, float, float, float], Dict[int, List[int]]]:
        """Stream users in float32 chunks (peak RAM < 0.5 GiB even at 27k x 7.5k)."""
        recs_by_cfg: Dict[Tuple[float, float, float, float], Dict[int, List[int]]] = {c: {} for c in cfgs}
        users = sorted(int(u) for u in u_ctxs.keys())
        if not users:
            return recs_by_cfg
        ref_model.eval()
        all_e = ref_model.get_all_item_embeddings()
        use_uf = user_features is not None and ref_model.user_feat_dim > 0
        cs = max(1, int(chunk_size))
        for s in range(0, len(users), cs):
            u_chunk = users[s : s + cs]
            h_list, lg_list = [], []
            for b0 in range(0, len(u_chunk), 256):
                ub = u_chunk[b0 : b0 + 256]
                it_t, fb_t, dt_t, rec_t, d2q_t, lens = collate_causal_contexts([u_ctxs[u] for u in ub], ref_model.max_seq_len, device)
                uf_t = torch.from_numpy(np.stack([user_features[u] for u in ub], axis=0).astype(np.float32)).to(device) if use_uf else None
                with amp_autocast_context(device, allow_fp16=True):
                    hb = ref_model.encode_user_hidden(it_t, fb_t, dt_t, rec_t, d2q_t, lens, user_features=uf_t, all_item_embs=all_e)
                    lg_b = ref_model.score_full_catalog(hb, all_item_embs=all_e)
                h_list.append(hb.detach().float().cpu().numpy())
                lg_list.append(lg_b.detach().float().cpu().numpy())
            h_arr = np.concatenate(h_list, axis=0)
            base_l = np.concatenate(lg_list, axis=0)
            dec = critic.predict_full_catalog_decomposed(h_arr, user_ids=u_chunk, oof_mode=oof, chunk_size=cs)
            s1_base = (dec["s1_mu"] - float(alpha_item) * dec["s1_std"]).astype(np.float32, copy=False)
            s2_base = (dec["s2_mu"] - float(alpha_res) * dec["s2_std"]).astype(np.float32, copy=False)
            dec_hate = dec["hate"].astype(np.float32, copy=False)
            lo = base_l[:, org_idx]
            po = np.exp(lo - lo.max(axis=1, keepdims=True)); po /= np.maximum(po.sum(axis=1, keepdims=True), 1e-12)
            la = base_l[:, ad_idx]
            pa = np.exp(la - la.max(axis=1, keepdims=True)); pa /= np.maximum(pa.sum(axis=1, keepdims=True), 1e-12)

            for gam in eff_gammas:
                lcb_g = s1_base + float(gam) * s2_base
                for lh in lambdas_h:
                    lcb = lcb_g - float(lh) * dec_hate if lh != 0.0 else lcb_g
                    lcb_o = lcb[:, org_idx]
                    ao = lcb_o - np.sum(po * lcb_o, axis=1, keepdims=True)
                    lcb_a = lcb[:, ad_idx]
                    aa = lcb_a - np.sum(pa * lcb_a, axis=1, keepdims=True)
                    org_top = {bo: _row_topk(lo + (1.0 / max(bo, 1e-6)) * ao, k_o) for bo in betas_o}
                    ad_top = {ba: _row_topk(la + (1.0 / max(ba, 1e-6)) * aa, k_a) for ba in betas_a}
                    for bo in betas_o:
                        oi, ov = org_top[bo]
                        for ba in betas_a:
                            ai, av = ad_top[ba]
                            dst = recs_by_cfg[(gam, lh, bo, ba)]
                            for r, uid in enumerate(u_chunk):
                                dst[uid] = _interleave_mix_slate(
                                    org_cands=[(int(org_idx[j]), float(sc)) for j, sc in zip(oi[r].tolist(), ov[r].tolist())],
                                    ad_cands=[(int(ad_idx[j]), float(sc)) for j, sc in zip(ai[r].tolist(), av[r].tolist())],
                                    top_k=int(top_k), target_ad_slots=int(target_ad_slots),
                                    ad_slot_min=min(1, int(target_ad_slots)), ad_slot_max=int(target_ad_slots),
                                    ad_slot_strategy=ad_slot_strategy,
                                )
        return recs_by_cfg

    cal_recs_all = _stream_decode_split(cal_contexts, oof=True)
    val_recs_all = _stream_decode_split(val_contexts, oof=False)
    cal_users_sorted = sorted(int(u) for u in cal_contexts.keys())
    cal_ope_ctx = prepare_ope_eval_context(
        cal_norm, cal_users_sorted, direct_model=None, top_k=top_k, utility_weights=utility_weights
    )
    frontier: List[Dict[str, Any]] = []
    best_feas: Optional[Dict[str, Any]] = None
    best_hate_fb: Optional[Dict[str, Any]] = None
    best_fb: Optional[Dict[str, Any]] = None

    for gam, lh, bo, ba in cfgs:
        c_recs = cal_recs_all[(gam, lh, bo, ba)]
        cal_ope = evaluate_policy_unbiased_ope(
            c_recs, cal_norm, test_df=None, direct_model=None,
            top_k=top_k, utility_weights=utility_weights, n_bootstrap=20, seed=seed, min_ess=1.0,
            ope_ctx=cal_ope_ctx,
        )
        if len(cal_ope_ctx.u_arr) > 0:
            pi_p = _compute_policy_pi_probs(c_recs, cal_ope_ctx.u_arr, cal_ope_ctx.i_arr, top_k=cal_ope_ctx.top_k, ui_keys=cal_ope_ctx.ui_keys)
            w_h = pi_p / cal_ope_ctx.props
            w_h_sum = float(np.sum(w_h))
            cal_hate_snips = float(np.sum(w_h * cal_ope_ctx.hates) / w_h_sum) if w_h_sum > 1e-12 else 0.0
        else:
            cal_hate_snips = 0.0
        val_rk = compute_real_test_ranking_metrics(val_recs_all[(gam, lh, bo, ba)], val_df, k=top_k, n_bootstrap=20, seed=seed)
        feas_ndcg = bool(val_rk["ndcg_at_10"] >= float(val_ndcg_floor))
        feas_hate = True if hate_snips_cap is None else bool(cal_hate_snips <= float(hate_snips_cap) + 1e-12)
        row = {
            "gamma": float(gam), "lambda_hate": float(lh), "beta_org": float(bo), "beta_ad": float(ba),
            "cal_oof_snips": round(float(cal_ope["item_snips"]), 6),
            "cal_oof_hate_snips": round(float(cal_hate_snips), 6),
            "cal_oof_ess": round(float(cal_ope["ess"]), 2),
            "val_ndcg_at_10": round(float(val_rk["ndcg_at_10"]), 6),
            "feasible_val_ndcg": feas_ndcg,
            "feasible_hate_guardrail": feas_hate,
        }
        frontier.append(row)
        if feas_ndcg and feas_hate and (best_feas is None or row["cal_oof_snips"] > best_feas["cal_oof_snips"]):
            best_feas = row
        if feas_hate and (best_hate_fb is None or (row["val_ndcg_at_10"], row["cal_oof_snips"]) > (best_hate_fb["val_ndcg_at_10"], best_hate_fb["cal_oof_snips"])):
            best_hate_fb = row
        if best_fb is None or (row["val_ndcg_at_10"], -row["cal_oof_hate_snips"], row["cal_oof_snips"]) > (best_fb["val_ndcg_at_10"], -best_fb["cal_oof_hate_snips"], best_fb["cal_oof_snips"]):
            best_fb = row

    selected = best_feas if best_feas is not None else (best_hate_fb if best_hate_fb is not None else best_fb)
    assert selected is not None
    return {
        "selection_splits": ["rand_cal_oof", "val_df"],
        "rand_ope_touched": False, "test_touched": False,
        "val_ndcg_floor": float(val_ndcg_floor),
        "hate_snips_cap": None if hate_snips_cap is None else round(float(hate_snips_cap), 6),
        "feasible_found": bool(best_feas is not None),
        "selected": selected,
        "frontier": frontier,
    }


class FullCatalogSoftAWRAligner:
    """v2.0 P2 End-to-End Full-Catalog Soft-AWR + DR Listwise Aligner (zero online reranking)."""

    def __init__(
        self,
        policy: V20UnifiedGenRec,
        ref_policy: V20UnifiedGenRec,
        item_is_ad: np.ndarray,
        device: torch.device,
        user_features: Optional[np.ndarray] = None,
    ) -> None:
        self.policy = policy.to(device)
        self.ref_policy = ref_policy.to(device).eval()
        for p in self.ref_policy.parameters():
            p.requires_grad_(False)
        self.item_is_ad = np.asarray(item_is_ad, dtype=np.int64)
        self.device = device
        self.user_features = user_features

    def align(
        self,
        critic: BackboneNeuralResidualCritic,
        cal_user_contexts: Mapping[int, Mapping[str, np.ndarray]],
        rand_cal_df: pd.DataFrame,
        train_replay_examples: Sequence[Mapping[str, Any]],
        gamma: float = 0.5,
        beta_org: float = 0.55,
        beta_ad: float = 0.25,
        alpha_item: float = 0.5,
        alpha_res: float = 0.5,
        lambda_hate: float = 0.0,
        w_org: float = 0.80,
        w_ad: float = 0.20,
        rho_kl: float = 0.12,
        lambda_awr: float = 0.25,
        mu_replay: float = 0.20,
        epochs: int = 4,
        batch_size: int = 64,
        lr: float = 5e-4,
        train_max_ts: Optional[int] = None,
        utility_weights: Optional[Mapping[str, float]] = None,
        top_k: int = 10,
        allow_fp16: bool = True,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Align V20UnifiedGenRec end-to-end on full catalog using rand_cal Soft-AWR + Listwise KL."""
        torch.manual_seed(int(seed))
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
        configure_cuda_perf(self.device)

        eff_beta_ad = max(float(beta_ad), 0.15)
        cal_df, _ = filter_post_train_cal_df(rand_cal_df, train_max_ts)
        org_idx_t = torch.from_numpy(np.flatnonzero(self.item_is_ad == 0)).to(self.device)
        ad_idx_t = torch.from_numpy(np.flatnonzero(self.item_is_ad == 1)).to(self.device)
        org_pos_map = {int(it): pos for pos, it in enumerate(org_idx_t.cpu().tolist())}
        ad_pos_map = {int(it): pos for pos, it in enumerate(ad_idx_t.cpu().tolist())}

        # Precompute frozen ref backbone hidden states for all alignment users
        users = sorted(int(u) for u in cal_user_contexts.keys())
        if not users:
            return {"aligned": False, "epochs_run": 0, "rand_ope_touched": False}
        ref_h_map, _ = extract_backbone_user_hidden(self.ref_policy, cal_user_contexts, self.device, user_features=self.user_features)

        # Direct rand_cal uniform-propensity AWR tuples `(user_id, item_id, util)`
        uw = dict(utility_weights or DEFAULT_UTILITY_WEIGHTS)
        cal_u_arr = cal_df["user_id"].to_numpy(dtype=np.int64)
        cal_i_arr = cal_df["item_id"].to_numpy(dtype=np.int64)
        cal_util = compute_item_slot_utility(
            cal_df["play_time"].to_numpy(dtype=np.float64),
            cal_df["ecpm_proxy"].to_numpy(dtype=np.float64),
            cal_df["hate"].to_numpy(dtype=np.float64),
            top_k=top_k, utility_weights=uw,
        )
        cal_h_arr = cal_df["hate"].to_numpy(dtype=np.float64)
        cal_u_set = set(users)
        awr_rows = [
            (int(u), int(it), float(r), float(h))
            for u, it, r, h in zip(cal_u_arr.tolist(), cal_i_arr.tolist(), cal_util.tolist(), cal_h_arr.tolist())
            if int(u) in cal_u_set
        ]
        cal_mean_r = float(np.mean(cal_util)) if len(cal_util) > 0 else 0.0

        w_sum = max(float(w_org) + float(w_ad), 1e-6)
        nw_org, nw_ad = 2.0 * float(w_org) / w_sum, 2.0 * float(w_ad) / w_sum
        opt = build_adamw(self.policy.parameters(), lr=float(lr), weight_decay=1e-2, device=self.device)
        scaler = build_grad_scaler(self.device, allow_fp16=bool(allow_fp16))
        rng = np.random.default_rng(int(seed))
        bs = max(1, int(batch_size))
        n_ep = max(1, int(epochs))
        use_uf = self.user_features is not None and self.policy.user_feat_dim > 0
        ref_all_e = self.ref_policy.get_all_item_embeddings()
        ep_logs: List[Dict[str, float]] = []

        for ep in range(1, n_ep + 1):
            self.policy.train()
            order = rng.permutation(len(users)).tolist()
            tot_l, tot_fkl, tot_awr, n_st = 0.0, 0.0, 0.0, 0
            for s in range(0, len(order), bs):
                u_chunk = [users[idx] for idx in order[s : s + bs]]
                ctxs = [cal_user_contexts[u] for u in u_chunk]
                it_t, fb_t, dt_t, rec_t, d2q_t, lens = collate_causal_contexts(ctxs, self.policy.max_seq_len, self.device)
                uf_t = torch.from_numpy(np.stack([self.user_features[u] for u in u_chunk], axis=0).astype(np.float32)).to(self.device) if use_uf else None

                h_ref_np = np.stack([ref_h_map[u] for u in u_chunk], axis=0)
                lcb_np = critic.predict_full_catalog_lcb(
                    h_ref_np, gamma=gamma, alpha_item=alpha_item, alpha_res=alpha_res,
                    lambda_hate=float(lambda_hate), user_ids=u_chunk, oof_mode=True,
                )
                lcb_t = torch.from_numpy(lcb_np).to(self.device)
                with torch.no_grad():
                    with amp_autocast_context(self.device, allow_fp16=bool(allow_fp16)):
                        ref_logits = self.ref_policy.score_full_catalog(torch.from_numpy(h_ref_np).to(self.device), all_item_embs=ref_all_e).float()

                opt.zero_grad(set_to_none=True)
                with amp_autocast_context(self.device, allow_fp16=bool(allow_fp16)):
                    pol_e = self.policy.get_all_item_embeddings()
                    h_pol = self.policy.encode_user_hidden(it_t, fb_t, dt_t, rec_t, d2q_t, lens, user_features=uf_t, all_item_embs=pol_e)
                    pol_logits = self.policy.score_full_catalog(h_pol, all_item_embs=pol_e).float()

                    def _branch_kl(idx_t: torch.Tensor, beta_b: float) -> Tuple[torch.Tensor, torch.Tensor]:
                        l0 = F.log_softmax(ref_logits[:, idx_t], dim=-1)
                        p0 = torch.exp(l0)
                        a_b = lcb_t[:, idx_t]
                        adv = a_b - (p0 * a_b).sum(dim=-1, keepdim=True)
                        q_log = F.log_softmax(l0 + (1.0 / max(beta_b, 1e-6)) * adv, dim=-1)
                        q_p = torch.exp(q_log)
                        lp = F.log_softmax(pol_logits[:, idx_t], dim=-1)
                        kl_q = (q_p * (q_log - lp)).sum(dim=-1).mean()
                        kl_ref = (p0 * (l0 - lp)).sum(dim=-1).mean()
                        return kl_q, kl_ref

                    kl_o, ref_o = _branch_kl(org_idx_t, float(beta_org))
                    kl_a, ref_a = _branch_kl(ad_idx_t, eff_beta_ad)
                    list_loss = nw_org * (kl_o + float(rho_kl) * ref_o) + nw_ad * (kl_a + float(rho_kl) * ref_a)
                    fkl_val = 0.5 * (ref_o + ref_a)

                    # Direct rand_cal Soft-AWR step on uniform-propensity observed outcomes
                    awr_loss = torch.zeros((), device=self.device)
                    if awr_rows and float(lambda_awr) > 0.0:
                        a_idx = rng.integers(0, len(awr_rows), size=min(bs, len(awr_rows)))
                        a_batch = [awr_rows[int(j)] for j in a_idx.tolist()]
                        a_it, a_fb, a_dt, a_rec, a_d2q, a_ln = collate_causal_contexts([cal_user_contexts[r[0]] for r in a_batch], self.policy.max_seq_len, self.device)
                        a_uf = torch.from_numpy(np.stack([self.user_features[r[0]] for r in a_batch], axis=0).astype(np.float32)).to(self.device) if use_uf else None
                        h_a = self.policy.encode_user_hidden(a_it, a_fb, a_dt, a_rec, a_d2q, a_ln, user_features=a_uf, all_item_embs=pol_e)
                        lg_a = self.policy.score_full_catalog(h_a, all_item_embs=pol_e).float()
                        lp_o = F.log_softmax(lg_a[:, org_idx_t], dim=-1)
                        lp_a = F.log_softmax(lg_a[:, ad_idx_t], dim=-1)
                        w_sum_a, nll_acc = 0.0, torch.zeros((), device=self.device)
                        for row_i, (_, it_id, r_val, h_val) in enumerate(a_batch):
                            adv_val = (r_val - cal_mean_r) - float(lambda_hate) * h_val
                            w_i = min(10.0, math.exp(max(-3.0, min(3.0, adv_val / max(float(beta_org), 0.25)))))
                            if it_id in org_pos_map:
                                nll_acc = nll_acc - (w_i * nw_org) * lp_o[row_i, org_pos_map[it_id]]
                                w_sum_a += w_i * nw_org
                            elif it_id in ad_pos_map:
                                nll_acc = nll_acc - (w_i * nw_ad) * lp_a[row_i, ad_pos_map[it_id]]
                                w_sum_a += w_i * nw_ad
                        if w_sum_a > 0.0:
                            awr_loss = nll_acc / w_sum_a

                    # Positive replay regularizer strictly on train_df
                    rep_loss = torch.zeros((), device=self.device)
                    if train_replay_examples and float(mu_replay) > 0.0:
                        r_idx = rng.integers(0, len(train_replay_examples), size=min(bs, len(train_replay_examples)))
                        r_chunk = [train_replay_examples[int(j)] for j in r_idx.tolist()]
                        r_it, r_fb, r_dt, r_rec, r_d2q, r_ln = collate_causal_contexts([e["ctx"] for e in r_chunk], self.policy.max_seq_len, self.device)
                        r_uf = torch.from_numpy(np.stack([self.user_features[int(e["user_id"])] for e in r_chunk], axis=0).astype(np.float32)).to(self.device) if use_uf else None
                        r_tgt = torch.tensor([int(e["target_item"]) for e in r_chunk], dtype=torch.long, device=self.device)
                        h_r = self.policy.encode_user_hidden(r_it, r_fb, r_dt, r_rec, r_d2q, r_ln, user_features=r_uf, all_item_embs=pol_e)
                        rep_loss = F.cross_entropy(self.policy.score_full_catalog(h_r, all_item_embs=pol_e).float(), r_tgt)

                    loss = list_loss + float(lambda_awr) * awr_loss + float(mu_replay) * rep_loss

                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                tot_l += float(loss.detach().item())
                tot_fkl += float(fkl_val.detach().item())
                tot_awr += float(awr_loss.detach().item())
                n_st += 1

            ep_logs.append({
                "epoch": float(ep),
                "loss": round(tot_l / max(1, n_st), 5),
                "ref_kl": round(tot_fkl / max(1, n_st), 5),
                "awr_loss": round(tot_awr / max(1, n_st), 5),
            })

        return {
            "aligned": True, "method": "v20_full_catalog_soft_awr_dr_e2e",
            "gamma": float(gamma), "lambda_hate": float(lambda_hate),
            "beta_org": float(beta_org), "beta_ad_effective": float(eff_beta_ad),
            "branch_weights": {"org": float(w_org), "ad": float(w_ad), "norm_org": round(nw_org, 4), "norm_ad": round(nw_ad, 4)},
            "epochs_run": int(len(ep_logs)), "epoch_logs": ep_logs,
            "amp_fp16_enabled": bool(scaler.is_enabled()),
            "critic_oof_mode": True,
            "zero_online_reranker": True, "proxy_simulator_used": False, "rand_ope_touched": False,
        }
