"""Independent Slate Process Verifier for Rec-Test-Time Scaling (Pillar B1).

Strictly isolated from `eval_locked/` and `Blind Judge B`: trains ONLY on
`train_interactions.csv` (+ optional `rand_cal_interactions.csv`) and `val_interactions.csv`,
never reading `test_interactions.csv` or `rand_ope_interactions.csv`.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from models.utils import (
    amp_autocast_context,
    build_adamw,
    configure_cuda_perf,
    save_json,
    set_seed,
)

FORBIDDEN_VERIFIER_FILES = frozenset(
    {"test_interactions.csv", "rand_ope_interactions.csv", "rand_eval_interactions.csv"}
)
ACTIVITY_BUCKET_NAMES: Tuple[str, str, str] = ("cold", "mid", "warm")


def compute_user_activity_buckets(
    train_df: pd.DataFrame,
    num_users: int,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Assign each user_id to Cold(0)/Mid(1)/Warm(2) strictly from train_df interaction counts."""
    n_users = max(0, int(num_users))
    counts = np.zeros(n_users, dtype=np.int64)
    if len(train_df) > 0 and "user_id" in train_df.columns:
        vc = train_df["user_id"].value_counts()
        for uid, cnt in vc.items():
            idx = int(uid)
            if 0 <= idx < n_users:
                counts[idx] = int(cnt)

    nonzero = counts[counts > 0]
    if nonzero.size >= 3:
        q_cold = float(np.quantile(nonzero, 1.0 / 3.0))
        q_warm = float(np.quantile(nonzero, 2.0 / 3.0))
        if q_warm <= q_cold:
            q_warm = q_cold + 1.0
    elif nonzero.size > 0:
        med = float(np.median(nonzero))
        q_cold, q_warm = med, med + 1.0
    else:
        q_cold, q_warm = 1.0, 2.0

    buckets = np.zeros(n_users, dtype=np.int64)
    buckets[(counts > q_cold) & (counts <= q_warm)] = 1
    buckets[counts > q_warm] = 2
    meta = {
        "thresholds": [round(q_cold, 4), round(q_warm, 4)],
        "counts": {
            "cold": int((buckets == 0).sum()),
            "mid": int((buckets == 1).sum()),
            "warm": int((buckets == 2).sum()),
        },
    }
    return buckets, meta


def _rank_normalize(values: np.ndarray) -> np.ndarray:
    """Average-tie rank normalization mapped cleanly into [0.0, 1.0]."""
    arr = np.asarray(values, dtype=np.float64)
    n = arr.size
    if n <= 1:
        return np.full(n, 0.5, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(sorted_vals[j] - sorted_vals[i]) <= 1e-12:
            j += 1
        avg_r = 0.5 * (i + j - 1)
        ranks[order[i:j]] = avg_r
        i = j
    return ranks / float(n - 1)


def fuse_value_rank_scores(
    calibrated_values: np.ndarray,
    rank_weight: float = 0.0,
    secondary_values: Optional[np.ndarray] = None,
    secondary_weight: float = 0.0,
    preserve_scale: bool = True,
) -> np.ndarray:
    """Blend calibrated value scores with within-pool rank-normalized scores (Value-Rank fusion)."""
    vals = np.asarray(calibrated_values, dtype=np.float64)
    w_r = float(np.clip(rank_weight, 0.0, 1.0))
    w_s = float(np.clip(secondary_weight, 0.0, 1.0)) if secondary_values is not None else 0.0
    if vals.size <= 1 or (w_r <= 0.0 and w_s <= 0.0):
        return vals.astype(np.float32, copy=True)

    v_min = float(np.min(vals))
    v_max = float(np.max(vals))
    span = v_max - v_min
    v_norm = (vals - v_min) / span if span > 1e-8 else np.full_like(vals, 0.5)
    r_norm = _rank_normalize(vals)

    base_w = max(0.0, 1.0 - w_r - w_s)
    total_w = base_w + w_r + w_s
    fused = (base_w * v_norm + w_r * r_norm) / max(1e-8, total_w)
    if secondary_values is not None and w_s > 0.0:
        sec_r = _rank_normalize(np.asarray(secondary_values, dtype=np.float64))
        fused = fused + (w_s / max(1e-8, total_w)) * sec_r

    if preserve_scale and span > 1e-8:
        return (v_min + span * fused).astype(np.float32)
    return fused.astype(np.float32)


class GroupPCOCCalibrator:
    """Val-only user-activity-grouped PCOC (Predicted/Observed Calibration) calibrator."""

    def __init__(
        self,
        shrinkage: float = 4.0,
        min_scale: float = 0.5,
        max_scale: float = 2.0,
    ) -> None:
        self.shrinkage = max(0.0, float(shrinkage))
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)
        self.util_scales: Dict[int, float] = {0: 1.0, 1: 1.0, 2: 1.0}
        self.util_biases: Dict[int, float] = {0: 0.0, 1: 0.0, 2: 0.0}
        self.hate_scales: Dict[int, float] = {0: 1.0, 1: 1.0, 2: 1.0}
        self.global_util_scale: float = 1.0
        self.global_util_bias: float = 0.0
        self.global_hate_scale: float = 1.0
        self.diagnostics: Dict[str, Any] = {}

    @staticmethod
    def _safe_pcoc(pred: np.ndarray, obs: np.ndarray) -> float:
        denom = float(np.mean(obs)) if obs.size > 0 else 0.0
        if abs(denom) <= 1e-6:
            return 1.0
        return float(np.mean(pred)) / denom

    def _fit_one(
        self, pu: np.ndarray, tu: np.ndarray, ph: np.ndarray, th: np.ndarray,
        g_pu: float, g_tu: float, g_ph: float, g_th: float,
    ) -> Tuple[float, float, float]:
        n = float(pu.size)
        m0 = self.shrinkage
        obs_u_sum = float(np.sum(tu)) + m0 * g_tu
        pred_u_sum = float(np.sum(pu)) + m0 * g_pu
        if obs_u_sum > 1e-5 and pred_u_sum > 1e-5:
            u_scale = float(np.clip(obs_u_sum / pred_u_sum, self.min_scale, self.max_scale))
            u_bias = 0.0
        else:
            u_scale = 1.0
            u_bias = (float(np.sum(tu - pu)) + m0 * (g_tu - g_pu)) / max(1.0, n + m0)
        obs_h_sum = float(np.sum(th)) + m0 * g_th + 1e-6
        pred_h_sum = float(np.sum(ph)) + m0 * g_ph + 1e-6
        h_scale = float(np.clip(obs_h_sum / pred_h_sum, self.min_scale, self.max_scale))
        return u_scale, u_bias, h_scale

    def fit(
        self,
        val_uids: Sequence[int],
        pred_u: np.ndarray,
        pred_h: np.ndarray,
        true_u: np.ndarray,
        true_h: np.ndarray,
        user_buckets: np.ndarray,
    ) -> Dict[str, Any]:
        pu = np.asarray(pred_u, dtype=np.float64)
        ph = np.asarray(pred_h, dtype=np.float64)
        tu = np.asarray(true_u, dtype=np.float64)
        th = np.asarray(true_h, dtype=np.float64)
        if pu.size == 0:
            self.diagnostics = {"fitted_samples": 0}
            return self.diagnostics

        uids = np.asarray(val_uids, dtype=np.int64)
        n_b = len(user_buckets)
        g_ids = np.array([int(user_buckets[u]) if 0 <= u < n_b else 0 for u in uids], dtype=np.int64)
        g_pu, g_tu = float(np.mean(pu)), float(np.mean(tu))
        g_ph, g_th = float(np.mean(ph)), float(np.mean(th))
        self.global_util_scale, self.global_util_bias, self.global_hate_scale = self._fit_one(
            pu, tu, ph, th, g_pu, g_tu, g_ph, g_th
        )

        pre_u, post_u, pre_h, post_h, counts = {}, {}, {}, {}, {}
        for gid, name in enumerate(ACTIVITY_BUCKET_NAMES):
            mask = g_ids == gid
            cnt = int(mask.sum())
            counts[name] = cnt
            if cnt > 0:
                us, ub, hs = self._fit_one(pu[mask], tu[mask], ph[mask], th[mask], g_pu, g_tu, g_ph, g_th)
                self.util_scales[gid], self.util_biases[gid], self.hate_scales[gid] = us, ub, hs
                pre_u[name] = round(self._safe_pcoc(pu[mask], tu[mask]), 6)
                post_u[name] = round(self._safe_pcoc(pu[mask] * us + ub, tu[mask]), 6)
                pre_h[name] = round(self._safe_pcoc(ph[mask], th[mask]), 6)
                post_h[name] = round(self._safe_pcoc(np.clip(ph[mask] * hs, 0.0, 1.0), th[mask]), 6)
            else:
                self.util_scales[gid] = self.global_util_scale
                self.util_biases[gid] = self.global_util_bias
                self.hate_scales[gid] = self.global_hate_scale

        cal_u, cal_h = self.calibrate(uids, pu, ph, user_buckets)
        self.diagnostics = {
            "fitted_samples": int(pu.size),
            "group_counts": counts,
            "util_scales": {ACTIVITY_BUCKET_NAMES[k]: round(v, 6) for k, v in self.util_scales.items()},
            "util_biases": {ACTIVITY_BUCKET_NAMES[k]: round(v, 6) for k, v in self.util_biases.items()},
            "hate_scales": {ACTIVITY_BUCKET_NAMES[k]: round(v, 6) for k, v in self.hate_scales.items()},
            "pre_pcoc_util": {**pre_u, "global": round(self._safe_pcoc(pu, tu), 6)},
            "post_pcoc_util": {**post_u, "global": round(self._safe_pcoc(cal_u, tu), 6)},
            "pre_pcoc_hate": {**pre_h, "global": round(self._safe_pcoc(ph, th), 6)},
            "post_pcoc_hate": {**post_h, "global": round(self._safe_pcoc(cal_h, th), 6)},
        }
        return self.diagnostics

    def calibrate(
        self,
        user_ids: Sequence[int],
        pred_u: np.ndarray,
        pred_h: np.ndarray,
        user_buckets: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        pu = np.asarray(pred_u, dtype=np.float64)
        ph = np.asarray(pred_h, dtype=np.float64)
        if pu.size == 0:
            return pu.astype(np.float32), ph.astype(np.float32)
        if user_buckets is None:
            cal_u = pu * self.global_util_scale + self.global_util_bias
            cal_h = np.clip(ph * self.global_hate_scale, 0.0, 1.0)
            return cal_u.astype(np.float32), cal_h.astype(np.float32)

        n_b = len(user_buckets)
        uids = np.asarray(user_ids, dtype=np.int64)
        u_sc = np.array([self.util_scales.get(int(user_buckets[u]), self.global_util_scale) if 0 <= u < n_b else self.global_util_scale for u in uids], dtype=np.float64)
        u_bi = np.array([self.util_biases.get(int(user_buckets[u]), self.global_util_bias) if 0 <= u < n_b else self.global_util_bias for u in uids], dtype=np.float64)
        h_sc = np.array([self.hate_scales.get(int(user_buckets[u]), self.global_hate_scale) if 0 <= u < n_b else self.global_hate_scale for u in uids], dtype=np.float64)
        return (pu * u_sc + u_bi).astype(np.float32), np.clip(ph * h_sc, 0.0, 1.0).astype(np.float32)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "shrinkage": self.shrinkage,
            "min_scale": self.min_scale,
            "max_scale": self.max_scale,
            "util_scales": {str(k): float(v) for k, v in self.util_scales.items()},
            "util_biases": {str(k): float(v) for k, v in self.util_biases.items()},
            "hate_scales": {str(k): float(v) for k, v in self.hate_scales.items()},
            "global_util_scale": float(self.global_util_scale),
            "global_util_bias": float(self.global_util_bias),
            "global_hate_scale": float(self.global_hate_scale),
            "diagnostics": dict(self.diagnostics),
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "GroupPCOCCalibrator":
        cal = cls(
            shrinkage=float(payload.get("shrinkage", 4.0)),
            min_scale=float(payload.get("min_scale", 0.5)),
            max_scale=float(payload.get("max_scale", 2.0)),
        )
        cal.util_scales = {int(k): float(v) for k, v in payload.get("util_scales", {}).items()} or {0: 1.0, 1: 1.0, 2: 1.0}
        cal.util_biases = {int(k): float(v) for k, v in payload.get("util_biases", {}).items()} or {0: 0.0, 1: 0.0, 2: 0.0}
        cal.hate_scales = {int(k): float(v) for k, v in payload.get("hate_scales", {}).items()} or {0: 1.0, 1: 1.0, 2: 1.0}
        cal.global_util_scale = float(payload.get("global_util_scale", 1.0))
        cal.global_util_bias = float(payload.get("global_util_bias", 0.0))
        cal.global_hate_scale = float(payload.get("global_hate_scale", 1.0))
        cal.diagnostics = dict(payload.get("diagnostics", {}))
        return cal


def build_slate_features(
    user_features: np.ndarray,
    item_features: np.ndarray,
    item_is_ad: np.ndarray,
    user_ids: Sequence[int],
    slates: Sequence[Sequence[int]],
) -> np.ndarray:
    """Build (B, K, user_dim + item_dim + 5) process features for candidate slates.

    Per-slot context vector: [is_ad, pos_norm, ads_so_far, ad_density, prev_ad].
    """
    bsz = len(slates)
    if bsz == 0:
        in_dim = int(user_features.shape[1]) + int(item_features.shape[1]) + 5
        return np.zeros((0, 0, in_dim), dtype=np.float32)
    k_len = len(slates[0])
    slates_arr = np.asarray(slates, dtype=np.int64)
    uids_arr = np.asarray(user_ids, dtype=np.int64)
    is_ad_2d = item_is_ad[slates_arr].astype(np.float32)

    ads_so_far = np.cumsum(is_ad_2d, axis=1) - is_ad_2d
    prev_ad = np.zeros_like(is_ad_2d, dtype=np.float32)
    if k_len > 1:
        prev_ad[:, 1:] = is_ad_2d[:, :-1]
    pos_arr = np.arange(k_len, dtype=np.float32)
    pos_norm = np.broadcast_to((pos_arr / max(1, k_len - 1))[None, :], (bsz, k_len))
    ad_density = ads_so_far / np.maximum(1.0, pos_arr)[None, :]

    u_feat = np.broadcast_to(user_features[uids_arr][:, None, :], (bsz, k_len, user_features.shape[1]))
    i_feat = item_features[slates_arr]
    ctx = np.stack([is_ad_2d, pos_norm, ads_so_far, ad_density, prev_ad], axis=-1)
    return np.concatenate([u_feat, i_feat, ctx], axis=-1).astype(np.float32, copy=False)


class SlateProcessVerifier(nn.Module):
    """Lightweight 2-layer Transformer Encoder predicting per-slot & whole-slate Utility and Hate."""

    ARCH_NAME = "SlateProcessVerifier-Transformer2L"

    def __init__(
        self,
        in_dim: int,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 256,
        n_layers: int = 2,
        max_slate_len: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_ff = int(d_ff)
        self.n_layers = int(n_layers)
        self.max_slate_len = int(max_slate_len)
        self.dropout = float(dropout)

        self.in_proj = nn.Linear(self.in_dim, self.d_model)
        self.in_norm = nn.LayerNorm(self.d_model)
        self.slot_residual = nn.Sequential(
            nn.LayerNorm(self.in_dim),
            nn.Linear(self.in_dim, self.d_model),
            nn.GELU(),
        )
        self.pos_emb = nn.Embedding(self.max_slate_len, self.d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.n_heads,
            dim_feedforward=self.d_ff,
            dropout=self.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer, num_layers=self.n_layers, enable_nested_tensor=False
        )
        self.out_norm = nn.LayerNorm(self.d_model)
        self.slot_utility_head = nn.Linear(self.d_model, 1)
        self.slot_hate_head = nn.Linear(self.d_model, 1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, slate_features: torch.Tensor) -> Dict[str, torch.Tensor]:
        _, k_len, _ = slate_features.shape
        pos = torch.arange(k_len, device=slate_features.device).clamp_max(self.max_slate_len - 1)
        h_in = self.in_norm(self.in_proj(slate_features)) + self.pos_emb(pos).unsqueeze(0)
        h = self.out_norm(self.encoder(h_in) + self.slot_residual(slate_features))
        slot_utility = self.slot_utility_head(h).squeeze(-1)
        slot_hate_logit = self.slot_hate_head(h).squeeze(-1)
        slot_hate = torch.sigmoid(slot_hate_logit)
        return {
            "slot_utility": slot_utility,
            "slot_hate_logit": slot_hate_logit,
            "slot_hate": slot_hate,
            "slate_utility": slot_utility.sum(dim=1),
            "slate_hate": slot_hate.mean(dim=1),
        }


class IndependentPointwiseTeacher(nn.Module):
    """Lightweight residual MLP teacher trained solely on train+rand_cal (isolated from eval_locked)."""

    def __init__(self, in_dim: int, hidden_dim: int = 96, dropout: float = 0.1) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden_dim), nn.GELU())
        self.res1 = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.head_norm = nn.LayerNorm(hidden_dim)
        self.click_head = nn.Linear(hidden_dim, 1)
        self.play_head = nn.Linear(hidden_dim, 1)
        self.hate_head = nn.Linear(hidden_dim, 1)
        self.ecpm_head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor, is_ad: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.in_proj(x)
        h = self.head_norm(h + self.res1(h))
        click_logit = self.click_head(h).squeeze(-1)
        hate_logit = self.hate_head(h).squeeze(-1)
        return {
            "click_logit": click_logit,
            "click_prob": torch.sigmoid(click_logit),
            "play_time": F.softplus(self.play_head(h).squeeze(-1)),
            "hate_logit": hate_logit,
            "hate_prob": torch.sigmoid(hate_logit),
            "ecpm_proxy": F.softplus(self.ecpm_head(h).squeeze(-1)) * is_ad.float(),
        }


def _build_pointwise_dataset(
    df: pd.DataFrame,
    user_features: np.ndarray,
    item_features: np.ndarray,
    play_weights: Optional[np.ndarray] = None,
    play_override: Optional[np.ndarray] = None,
) -> TensorDataset:
    u_ids = df["user_id"].to_numpy(dtype=np.int64)
    i_ids = df["item_id"].to_numpy(dtype=np.int64)
    is_ad = df["is_ad"].to_numpy(dtype=np.float32)
    n = len(df)
    ctx = np.stack(
        [is_ad, np.full(n, 0.5, dtype=np.float32), np.full(n, 0.15, dtype=np.float32), np.zeros(n, dtype=np.float32)],
        axis=1,
    )
    x = np.concatenate([user_features[u_ids], item_features[i_ids], ctx], axis=1).astype(np.float32)
    play_arr = (
        np.asarray(play_override, dtype=np.float32)
        if play_override is not None
        else df["play_time"].to_numpy(dtype=np.float32)
    )
    pw_arr = (
        np.asarray(play_weights, dtype=np.float32)
        if play_weights is not None
        else np.ones(n, dtype=np.float32)
    )
    return TensorDataset(
        torch.from_numpy(x),
        torch.from_numpy(is_ad),
        torch.from_numpy(df["click"].to_numpy(dtype=np.float32)),
        torch.from_numpy(play_arr),
        torch.from_numpy(df["hate"].to_numpy(dtype=np.float32)),
        torch.from_numpy(df["ecpm_proxy"].to_numpy(dtype=np.float32)),
        torch.from_numpy(pw_arr),
    )


def _train_pointwise_teacher(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    user_features: np.ndarray,
    item_features: np.ndarray,
    device: torch.device,
    epochs: int = 6,
    batch_size: int = 256,
    lr: float = 2e-3,
    hidden_dim: int = 96,
    use_d2q_deconfound: bool = False,
    item_durations_ms: Optional[np.ndarray] = None,
) -> Tuple[IndependentPointwiseTeacher, Dict[str, Any]]:
    in_dim = int(user_features.shape[1]) + int(item_features.shape[1]) + 4
    model = IndependentPointwiseTeacher(in_dim=in_dim, hidden_dim=hidden_dim).to(device)
    tr_pw: Optional[np.ndarray] = None
    tr_play_ov: Optional[np.ndarray] = None
    d2q_meta: Dict[str, Any] = {"use_d2q_deconfound": bool(use_d2q_deconfound)}
    if use_d2q_deconfound and len(train_df) > 0:
        from models.genrec.train_sft import D2QDurationDeconfounder

        deconf = D2QDurationDeconfounder()
        d2q_meta.update(deconf.fit(train_df, item_durations_ms=item_durations_ms))
        iids = train_df["item_id"].to_numpy(dtype=np.int64)
        plays = train_df["play_time"].to_numpy(dtype=np.float64)
        dur_sec = deconf._resolve_durations(iids, item_durations_ms, deconf.default_duration_sec)
        tr_play_ov = deconf.clip_play_d2co(plays, dur_sec).astype(np.float32)
        d2q_scores = deconf.transform(iids, plays, item_durations_ms=item_durations_ms)
        raw_w = 0.5 + d2q_scores
        tr_pw = (raw_w / max(1e-6, float(np.mean(raw_w)))).astype(np.float32)

    train_loader = DataLoader(
        _build_pointwise_dataset(train_df, user_features, item_features, play_weights=tr_pw, play_override=tr_play_ov),
        batch_size=max(32, int(batch_size)),
        shuffle=True,
    )
    val_loader = DataLoader(
        _build_pointwise_dataset(val_df, user_features, item_features),
        batch_size=max(64, int(batch_size)),
        shuffle=False,
    )
    opt = build_adamw(model.parameters(), lr=lr, weight_decay=1e-4, device=device)
    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    last_train = 0.0

    for _ in range(max(1, int(epochs))):
        model.train()
        tot, nb = 0.0, 0
        for x, is_ad, yc, yp, yh, ye, pw in train_loader:
            x, is_ad = x.to(device), is_ad.to(device)
            yc, yp, yh, ye, pw = yc.to(device), yp.to(device), yh.to(device), ye.to(device), pw.to(device)
            with amp_autocast_context(device):
                out = model(x, is_ad)
                play_l = (F.smooth_l1_loss(out["play_time"], yp, reduction="none") * pw).mean()
                loss = (
                    F.binary_cross_entropy_with_logits(out["click_logit"], yc)
                    + 0.1 * play_l
                    + 2.0 * F.binary_cross_entropy_with_logits(out["hate_logit"], yh)
                    + 0.5 * F.smooth_l1_loss(out["ecpm_proxy"], ye)
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot += float(loss.detach().item())
            nb += 1
        last_train = tot / max(1, nb)

        model.eval()
        vtot, vnb = 0.0, 0
        with torch.no_grad():
            for x, is_ad, yc, yp, yh, ye, _pw in val_loader:
                x, is_ad = x.to(device), is_ad.to(device)
                yc, yp, yh, ye = yc.to(device), yp.to(device), yh.to(device), ye.to(device)
                out = model(x, is_ad)
                vloss = (
                    F.binary_cross_entropy_with_logits(out["click_logit"], yc)
                    + 0.1 * F.smooth_l1_loss(out["play_time"], yp)
                    + 2.0 * F.binary_cross_entropy_with_logits(out["hate_logit"], yh)
                    + 0.5 * F.smooth_l1_loss(out["ecpm_proxy"], ye)
                )
                vtot += float(vloss.item())
                vnb += 1
        val_loss = vtot / max(1, vnb)
        if val_loss < best_val:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, {
        "teacher_train_loss": round(last_train, 6),
        "teacher_best_val_loss": round(best_val, 6),
        "teacher_d2q": d2q_meta,
    }


@torch.no_grad()
def _score_slates_with_teacher(
    teacher: IndependentPointwiseTeacher,
    user_features: np.ndarray,
    item_features: np.ndarray,
    item_is_ad: np.ndarray,
    user_ids: Sequence[int],
    slates: Sequence[Sequence[int]],
    sim_cfg: Dict[str, Any],
    device: torch.device,
    chunk_size: int = 4096,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate (slate_util, slate_hate, slot_util) supervision using the independent teacher."""
    bsz = len(slates)
    k_len = len(slates[0]) if bsz > 0 else 0
    if bsz == 0 or k_len == 0:
        return (
            np.zeros(bsz, dtype=np.float32),
            np.zeros(bsz, dtype=np.float32),
            np.zeros((bsz, k_len), dtype=np.float32),
        )

    slates_arr = np.asarray(slates, dtype=np.int64)
    uids_arr = np.asarray(user_ids, dtype=np.int64)
    is_ad_2d = item_is_ad[slates_arr].astype(np.float32)
    ads_so_far = np.cumsum(is_ad_2d, axis=1) - is_ad_2d
    prev_ad = np.zeros_like(is_ad_2d, dtype=np.float32)
    if k_len > 1:
        prev_ad[:, 1:] = is_ad_2d[:, :-1]
    consec = ((is_ad_2d == 1.0) & (prev_ad == 1.0)).astype(np.float32)
    pos_arr = np.arange(k_len, dtype=np.float32)
    dens = ads_so_far / np.maximum(1.0, pos_arr)[None, :]
    pos_norm = np.broadcast_to((pos_arr / max(1, k_len - 1))[None, :], (bsz, k_len))

    x_np = np.concatenate(
        [
            np.repeat(user_features[uids_arr], k_len, axis=0),
            item_features[slates_arr.reshape(-1)],
            np.stack([is_ad_2d, pos_norm, dens, prev_ad], axis=-1).reshape(-1, 4),
        ],
        axis=1,
    ).astype(np.float32, copy=False)
    ad_np = is_ad_2d.reshape(-1)

    clicks, plays, hates, ecpms = [], [], [], []
    for start in range(0, len(x_np), chunk_size):
        end = min(start + chunk_size, len(x_np))
        out = teacher(
            torch.from_numpy(x_np[start:end]).to(device),
            torch.from_numpy(ad_np[start:end]).to(device),
        )
        clicks.append(out["click_prob"].float().cpu().numpy())
        plays.append(out["play_time"].float().cpu().numpy())
        hates.append(out["hate_prob"].float().cpu().numpy())
        ecpms.append(out["ecpm_proxy"].float().cpu().numpy())

    base_click = np.concatenate(clicks, axis=0)
    base_play = np.concatenate(plays, axis=0)
    base_hate = np.concatenate(hates, axis=0)
    base_ecpm = np.concatenate(ecpms, axis=0)

    alpha_f = float(sim_cfg.get("fatigue_alpha", 0.15))
    consec_p = float(sim_cfg.get("consecutive_ad_penalty", 0.20))
    uw = sim_cfg.get("utility_weights", {})
    w_watch = float(uw.get("watch_time", 1.0))
    w_ecpm = float(uw.get("ecpm", 0.8))
    w_hate = float(uw.get("hate_penalty", 4.0))

    fatigue = np.exp(-alpha_f * ads_so_far.reshape(-1) - consec_p * consec.reshape(-1))
    eff_click = np.clip(base_click * fatigue, 0.0, 1.0)
    eff_play = base_play * fatigue
    eff_hate = np.clip(base_hate + 0.08 * dens.reshape(-1) * ad_np + 0.12 * consec.reshape(-1), 0.0, 1.0)
    eff_ecpm = base_ecpm * eff_click * ad_np

    slot_util = (
        w_watch * (eff_play / 10.0)
        + w_ecpm * eff_ecpm
        - w_hate * (eff_hate * (10.0 / float(k_len)))
    ).reshape(bsz, k_len).astype(np.float32)
    slate_util = slot_util.sum(axis=1).astype(np.float32)
    slate_hate = eff_hate.reshape(bsz, k_len).mean(axis=1).astype(np.float32)
    return slate_util, slate_hate, slot_util


def compute_verifier_loss(
    preds: Dict[str, torch.Tensor],
    target_util: torch.Tensor,
    target_hate: torch.Tensor,
    target_slot_util: torch.Tensor,
    group_ids: Optional[torch.Tensor] = None,
    alpha: float = 10.0,
    beta: float = 0.5,
    gamma: float = 0.5,
    copr_pair_weighting: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Process + whole-slate SmoothL1 + pairwise ranking (optional COPR delta-U) joint loss."""
    u_loss = F.smooth_l1_loss(preds["slate_utility"], target_util)
    h_loss = F.smooth_l1_loss(preds["slate_hate"], target_hate)
    r_loss = F.smooth_l1_loss(preds["slot_utility"], target_slot_util)

    rank_loss = torch.zeros((), dtype=u_loss.dtype, device=u_loss.device)
    if gamma > 0.0 and target_util.numel() >= 2:
        diff_true = target_util.unsqueeze(1) - target_util.unsqueeze(0)
        diff_pred = preds["slate_utility"].unsqueeze(1) - preds["slate_utility"].unsqueeze(0)
        valid = diff_true > 1e-4
        if group_ids is not None:
            valid = valid & (group_ids.unsqueeze(1) == group_ids.unsqueeze(0))
        if valid.any():
            pair_losses = F.softplus(-diff_pred[valid])
            if copr_pair_weighting:
                delta_u = diff_true[valid].detach()
                weights = (delta_u / delta_u.mean().clamp_min(1e-6)).clamp(0.25, 4.0)
                rank_loss = (pair_losses * weights).sum() / weights.sum().clamp_min(1e-6)
            else:
                rank_loss = pair_losses.mean()

    total = u_loss + float(alpha) * h_loss + float(beta) * r_loss + float(gamma) * rank_loss
    return total, {
        "total_loss": float(total.detach().item()),
        "util_loss": float(u_loss.detach().item()),
        "hate_loss": float(h_loss.detach().item()),
        "slot_loss": float(r_loss.detach().item()),
        "rank_loss": float(rank_loss.detach().item()),
    }


def _collect_split_slates(
    df: pd.DataFrame,
    item_is_ad: np.ndarray,
    top_k: int,
    slates_per_user: int,
    max_users: int,
    rng: np.random.Generator,
    extra_slates_by_user: Optional[Dict[int, List[List[int]]]] = None,
) -> Tuple[List[int], List[List[int]]]:
    """Build diverse valid & perturbed slates strictly from a split DataFrame (train or val)."""
    org_pool = np.flatnonzero(item_is_ad == 0)
    ad_pool = np.flatnonzero(item_is_ad == 1)
    if len(org_pool) == 0:
        org_pool = np.arange(len(item_is_ad), dtype=np.int64)
    if len(ad_pool) == 0:
        ad_pool = org_pool

    uids: List[int] = []
    slates: List[List[int]] = []
    grouped = df.groupby("user_id")["item_id"].apply(list)
    user_list = sorted(int(u) for u in grouped.index.tolist())[: max(1, int(max_users))]

    for uid in user_list:
        hist = [int(i) for i in grouped[uid]]
        cand_list: List[List[int]] = []

        # 1. Policy-sampled slates first (cand 0 = N=1 anchor) if provided
        if extra_slates_by_user and uid in extra_slates_by_user:
            for sl in extra_slates_by_user[uid]:
                if len(sl) == top_k:
                    cand_list.append(list(sl))

        # 2. Real sliding window from this split if long enough
        if len(hist) >= top_k:
            cand_list.append(hist[-top_k:])

        # 3. Synthetic mix slates covering varied ad counts (1..3) and organic mixes
        while len(cand_list) < slates_per_user:
            n_ads = int(rng.choice([1, 2, 2, 3]))
            n_ads = min(n_ads, top_k, len(ad_pool))
            n_org = top_k - n_ads
            o_rep = len(org_pool) < n_org
            a_rep = len(ad_pool) < n_ads
            o_items = rng.choice(org_pool, size=n_org, replace=o_rep).tolist()
            a_items = rng.choice(ad_pool, size=n_ads, replace=a_rep).tolist()
            slate = o_items + a_items
            rng.shuffle(slate)
            cand_list.append([int(x) for x in slate])

        for sl in cand_list[:slates_per_user]:
            uids.append(uid)
            slates.append(sl)
    return uids, slates


def select_best_candidate_index(
    pred_u: np.ndarray,
    pred_h: np.ndarray,
    lambda_tts: float = 50.0,
    tau_hate: float = 0.02,
    anchor_index: Optional[int] = None,
    tau_ratio: float = 1.0,
) -> Tuple[int, bool]:
    """Unified guardrail-aware Best-of-N selector shared by val calibration and inference.

    - Uses user-relative anchor budget `pred_h[anchor_index] * tau_ratio` when a valid anchor
      exists (preventing global median truncation of high-baseline-hate users), or `tau_hate`
      when no anchor is present.
    - Maximizes `pred_u` over feasible candidates (`pred_h <= eff_tau`).
    - When all candidates exceed `eff_tau`, uses soft-constrained Lagrangian scoring
      `pred_u - lambda_tts * max(0, pred_h - eff_tau)` instead of discarding utility via argmin(ph).
    """
    n = len(pred_u)
    if n <= 1:
        return 0, False
    has_anchor = anchor_index is not None and 0 <= int(anchor_index) < n
    eff_tau = float(pred_h[int(anchor_index)]) * float(tau_ratio) if has_anchor else float(tau_hate)
    feasible = pred_h <= (eff_tau + 1e-6)
    if np.any(feasible):
        masked_u = np.where(feasible, pred_u, -np.inf)
        return int(np.argmax(masked_u)), False
    # Soft-constrained Lagrangian fallback (preserves utility signal while penalizing hate excess)
    excess = np.maximum(0.0, pred_h - eff_tau)
    if has_anchor:
        # Candidates improving over anchor hate are treated as relatively safe
        rel_safe = pred_h <= (float(pred_h[int(anchor_index)]) + 1e-6)
        excess = np.where(rel_safe, excess * 0.25, excess)
    scores = pred_u - float(lambda_tts) * excess
    return int(np.argmax(scores)), True


def _calibrate_guardrail_params(
    val_uids: Sequence[int],
    pred_u: np.ndarray,
    pred_h: np.ndarray,
    true_u: np.ndarray,
    true_h: np.ndarray,
) -> Tuple[float, float, float]:
    """Grid-search (lambda_tts, tau_hate, tau_ratio) strictly on val using unified selector."""
    by_user: Dict[int, List[int]] = {}
    for idx, uid in enumerate(val_uids):
        by_user.setdefault(int(uid), []).append(idx)

    anchor_pred_h = [float(pred_h[idxs[0]]) for idxs in by_user.values() if idxs]
    anchor_true_h = [float(true_h[idxs[0]]) for idxs in by_user.values() if idxs]
    global_tau = max(0.001, round(float(np.median(anchor_pred_h)) if anchor_pred_h else 0.02, 6))
    target_hate_cap = (
        float(np.mean(anchor_true_h))
        if anchor_true_h
        else (float(np.quantile(true_h, 0.35)) if len(true_h) > 0 else 0.05)
    )

    ratio_grid = (0.92, 0.96, 1.00)
    lam_grid = (20.0, 50.0, 100.0, 200.0)
    best_tuple = (50.0, global_tau, 1.00)
    best_obj = -1e18

    for lam in lam_grid:
        for ratio in ratio_grid:
            sel_u, sel_h = [], []
            for idxs in by_user.values():
                pu = pred_u[idxs]
                ph = pred_h[idxs]
                loc, _ = select_best_candidate_index(
                    pu, ph, lambda_tts=lam, tau_hate=global_tau, anchor_index=0, tau_ratio=ratio
                )
                best_local = idxs[loc]
                sel_u.append(float(true_u[best_local]))
                sel_h.append(float(true_h[best_local]))
            mean_u = float(np.mean(sel_u)) if sel_u else 0.0
            mean_h = float(np.mean(sel_h)) if sel_h else 0.0
            obj = mean_u - 100.0 * max(0.0, mean_h - target_hate_cap)
            if obj > best_obj:
                best_obj = obj
                best_tuple = (float(lam), global_tau, float(ratio))
    return best_tuple


class VerifierTrainer:
    """Trains SlateProcessVerifier strictly on train+rand_cal and val (ZERO test/eval_locked access)."""

    def __init__(self, cfg: Dict[str, Any], device: torch.device) -> None:
        self.cfg = cfg
        self.device = device
        self.files_read: List[str] = []

    def _read_allowed_csv(self, data_dir: Path, filename: str) -> pd.DataFrame:
        if filename in FORBIDDEN_VERIFIER_FILES:
            raise PermissionError(f"VerifierTrainer is forbidden from reading {filename}")
        path = data_dir / filename
        self.files_read.append(filename)
        return pd.read_csv(path)

    def train(
        self,
        output_dir: Path,
        epochs: int = 12,
        teacher_epochs: int = 6,
        slates_per_user: int = 8,
        max_train_users: int = 400,
        max_val_users: int = 150,
        policy_train_slates: Optional[Dict[int, List[List[int]]]] = None,
        policy_val_slates: Optional[Dict[int, List[List[int]]]] = None,
        seed_offset: int = 101,
    ) -> Tuple[SlateProcessVerifier, Dict[str, Any]]:
        seed = int(self.cfg.get("seed", 42)) + int(seed_offset)
        set_seed(seed)
        configure_cuda_perf(self.device)
        rng = np.random.default_rng(seed)

        data_dir = Path(self.cfg["paths"]["data_dir"])
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.files_read = []

        train_df = self._read_allowed_csv(data_dir, "train_interactions.csv")
        val_df = self._read_allowed_csv(data_dir, "val_interactions.csv")
        rand_cal_path = data_dir / "rand_cal_interactions.csv"
        if rand_cal_path.exists():
            rand_cal_df = self._read_allowed_csv(data_dir, "rand_cal_interactions.csv")
            cal_df = pd.concat([train_df, rand_cal_df], ignore_index=True)
        else:
            cal_df = train_df

        items_df = self._read_allowed_csv(data_dir, "items.csv")
        user_features = np.load(data_dir / "user_features.npy")
        item_features = np.load(data_dir / "item_features.npy")
        item_is_ad = items_df["is_ad"].to_numpy(dtype=np.int64)

        vcfg = self.cfg.get("tts_verifier", {})
        top_k = int(self.cfg.get("genrec", {}).get("top_k", 10))
        item_durations_ms = (
            items_df["duration_ms"].to_numpy(dtype=np.float64) if "duration_ms" in items_df.columns else None
        )
        teacher, teacher_meta = _train_pointwise_teacher(
            train_df=cal_df,
            val_df=val_df,
            user_features=user_features,
            item_features=item_features,
            device=self.device,
            epochs=int(vcfg.get("teacher_epochs", teacher_epochs)),
            batch_size=int(vcfg.get("teacher_batch_size", 256)),
            lr=float(vcfg.get("teacher_lr", 3e-3)),
            hidden_dim=int(vcfg.get("teacher_hidden_dim", 96)),
            use_d2q_deconfound=bool(vcfg.get("use_d2q_deconfound", False)),
            item_durations_ms=item_durations_ms,
        )

        tr_uids, tr_slates = _collect_split_slates(
            train_df, item_is_ad, top_k, slates_per_user, max_train_users, rng, policy_train_slates
        )
        va_uids, va_slates = _collect_split_slates(
            val_df, item_is_ad, top_k, slates_per_user, max_val_users, rng, policy_val_slates
        )

        tr_x = build_slate_features(user_features, item_features, item_is_ad, tr_uids, tr_slates)
        va_x = build_slate_features(user_features, item_features, item_is_ad, va_uids, va_slates)
        tr_u, tr_h, tr_r = _score_slates_with_teacher(
            teacher, user_features, item_features, item_is_ad, tr_uids, tr_slates, self.cfg["simulator"], self.device
        )
        va_u, va_h, va_r = _score_slates_with_teacher(
            teacher, user_features, item_features, item_is_ad, va_uids, va_slates, self.cfg["simulator"], self.device
        )

        in_dim = int(tr_x.shape[-1])
        d_model = int(vcfg.get("d_model", 128))
        n_heads = int(vcfg.get("n_heads", 4))
        d_ff = int(vcfg.get("d_ff", 256))
        n_layers = int(vcfg.get("n_layers", 2))
        dropout = float(vcfg.get("dropout", 0.1))
        verifier = SlateProcessVerifier(
            in_dim=in_dim, d_model=d_model, n_heads=n_heads, d_ff=d_ff, n_layers=n_layers, dropout=dropout
        ).to(self.device)

        bs = max(16, int(vcfg.get("batch_size", 64)))
        copr_weight = bool(vcfg.get("copr_pair_weighting", False))
        tr_ds = TensorDataset(
            torch.from_numpy(tr_x),
            torch.from_numpy(tr_u),
            torch.from_numpy(tr_h),
            torch.from_numpy(tr_r),
            torch.tensor(tr_uids, dtype=torch.long),
        )
        va_ds = TensorDataset(
            torch.from_numpy(va_x),
            torch.from_numpy(va_u),
            torch.from_numpy(va_h),
            torch.from_numpy(va_r),
            torch.tensor(va_uids, dtype=torch.long),
        )
        tr_loader = DataLoader(tr_ds, batch_size=bs, shuffle=True)
        va_loader = DataLoader(va_ds, batch_size=bs, shuffle=False)
        opt = build_adamw(verifier.parameters(), lr=float(vcfg.get("lr", 2e-3)), weight_decay=1e-4, device=self.device)

        best_val = float("inf")
        best_state = copy.deepcopy(verifier.state_dict())
        last_tr_loss = 0.0
        for _ in range(max(1, int(epochs))):
            verifier.train()
            tot, nb = 0.0, 0
            for bx, bu, bh, br, bg in tr_loader:
                bx, bu, bh, br, bg = (
                    bx.to(self.device), bu.to(self.device), bh.to(self.device), br.to(self.device), bg.to(self.device)
                )
                with amp_autocast_context(self.device):
                    preds = verifier(bx)
                    loss, _ = compute_verifier_loss(
                        preds, bu, bh, br, group_ids=bg, copr_pair_weighting=copr_weight
                    )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(verifier.parameters(), 2.0)
                opt.step()
                tot += float(loss.detach().item())
                nb += 1
            last_tr_loss = tot / max(1, nb)

            verifier.eval()
            vtot, vnb = 0.0, 0
            with torch.no_grad():
                for bx, bu, bh, br, bg in va_loader:
                    bx, bu, bh, br, bg = (
                        bx.to(self.device), bu.to(self.device), bh.to(self.device), br.to(self.device), bg.to(self.device)
                    )
                    preds = verifier(bx)
                    vloss, _ = compute_verifier_loss(
                        preds, bu, bh, br, group_ids=bg, copr_pair_weighting=copr_weight
                    )
                    vtot += float(vloss.item())
                    vnb += 1
            val_loss = vtot / max(1, vnb)
            if val_loss < best_val:
                best_val = val_loss
                best_state = copy.deepcopy(verifier.state_dict())

        verifier.load_state_dict(best_state)
        verifier.eval()
        for p in verifier.parameters():
            p.requires_grad_(False)

        with torch.no_grad():
            va_pred_u, va_pred_h = [], []
            for start in range(0, len(va_x), bs):
                out = verifier(torch.from_numpy(va_x[start : start + bs]).to(self.device))
                va_pred_u.append(out["slate_utility"].float().cpu().numpy())
                va_pred_h.append(out["slate_hate"].float().cpu().numpy())
        pred_u_np = np.concatenate(va_pred_u, axis=0) if va_pred_u else np.zeros(0, dtype=np.float32)
        pred_h_np = np.concatenate(va_pred_h, axis=0) if va_pred_h else np.zeros(0, dtype=np.float32)
        lambda_tts, tau_hate, tau_ratio = _calibrate_guardrail_params(va_uids, pred_u_np, pred_h_np, va_u, va_h)

        # Fit val-only grouped PCOC calibrator using strictly train_df user activity buckets
        user_buckets, user_bucket_meta = compute_user_activity_buckets(train_df, int(user_features.shape[0]))
        pcoc_calibrator = GroupPCOCCalibrator(
            shrinkage=float(vcfg.get("pcoc_shrinkage", 4.0)),
            min_scale=float(vcfg.get("pcoc_min_scale", 0.5)),
            max_scale=float(vcfg.get("pcoc_max_scale", 2.0)),
        )
        pcoc_diag = pcoc_calibrator.fit(va_uids, pred_u_np, pred_h_np, va_u, va_h, user_buckets)
        pcoc_payload = pcoc_calibrator.to_dict()

        ckpt_path = out_dir / "slate_process_verifier.pt"
        torch.save(
            {
                "arch": SlateProcessVerifier.ARCH_NAME,
                "state_dict": verifier.state_dict(),
                "in_dim": in_dim,
                "d_model": d_model,
                "n_heads": n_heads,
                "d_ff": d_ff,
                "n_layers": n_layers,
                "dropout": dropout,
                "lambda_tts": lambda_tts,
                "tau_hate": tau_hate,
                "tau_ratio": tau_ratio,
                "pcoc_calibrator": pcoc_payload,
                "seed": seed,
            },
            ckpt_path,
        )
        meta = {
            "arch": SlateProcessVerifier.ARCH_NAME,
            "num_params": int(verifier.count_parameters()),
            "in_dim": in_dim,
            "epochs": int(epochs),
            "train_slates": len(tr_slates),
            "val_slates": len(va_slates),
            "train_loss": round(last_tr_loss, 6),
            "best_val_loss": round(best_val, 6),
            "lambda_tts": round(lambda_tts, 6),
            "tau_hate": round(tau_hate, 6),
            "tau_ratio": round(tau_ratio, 6),
            "user_activity_buckets": user_bucket_meta,
            "pcoc_calibration": pcoc_diag,
            "pcoc_calibrator": pcoc_payload,
            "files_read": list(self.files_read),
            "zero_test_leakage": not any(f in FORBIDDEN_VERIFIER_FILES for f in self.files_read),
            "checkpoint": str(ckpt_path),
            **teacher_meta,
        }
        save_json(meta, out_dir / "verifier_meta.json")
        return verifier, meta


def load_verifier(ckpt_path: str | Path, device: torch.device) -> Tuple[SlateProcessVerifier, Dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = SlateProcessVerifier(
        in_dim=int(ckpt["in_dim"]),
        d_model=int(ckpt["d_model"]),
        n_heads=int(ckpt["n_heads"]),
        d_ff=int(ckpt["d_ff"]),
        n_layers=int(ckpt["n_layers"]),
        dropout=float(ckpt["dropout"]),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    pcoc_payload = ckpt.get("pcoc_calibrator")
    return model, {
        "lambda_tts": float(ckpt.get("lambda_tts", 50.0)),
        "tau_hate": float(ckpt.get("tau_hate", 0.02)),
        "tau_ratio": float(ckpt.get("tau_ratio", 1.0)),
        "in_dim": int(ckpt["in_dim"]),
        "pcoc_calibrator": GroupPCOCCalibrator.from_dict(pcoc_payload) if isinstance(pcoc_payload, dict) else None,
    }
