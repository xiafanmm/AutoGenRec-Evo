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
    df: pd.DataFrame, user_features: np.ndarray, item_features: np.ndarray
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
    return TensorDataset(
        torch.from_numpy(x),
        torch.from_numpy(is_ad),
        torch.from_numpy(df["click"].to_numpy(dtype=np.float32)),
        torch.from_numpy(df["play_time"].to_numpy(dtype=np.float32)),
        torch.from_numpy(df["hate"].to_numpy(dtype=np.float32)),
        torch.from_numpy(df["ecpm_proxy"].to_numpy(dtype=np.float32)),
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
) -> Tuple[IndependentPointwiseTeacher, Dict[str, float]]:
    in_dim = int(user_features.shape[1]) + int(item_features.shape[1]) + 4
    model = IndependentPointwiseTeacher(in_dim=in_dim, hidden_dim=hidden_dim).to(device)
    train_loader = DataLoader(
        _build_pointwise_dataset(train_df, user_features, item_features),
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
        for x, is_ad, yc, yp, yh, ye in train_loader:
            x, is_ad = x.to(device), is_ad.to(device)
            yc, yp, yh, ye = yc.to(device), yp.to(device), yh.to(device), ye.to(device)
            with amp_autocast_context(device):
                out = model(x, is_ad)
                loss = (
                    F.binary_cross_entropy_with_logits(out["click_logit"], yc)
                    + 0.1 * F.smooth_l1_loss(out["play_time"], yp)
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
            for x, is_ad, yc, yp, yh, ye in val_loader:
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
    return model, {"teacher_train_loss": round(last_train, 6), "teacher_best_val_loss": round(best_val, 6)}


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
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Process + whole-slate SmoothL1 + pairwise ranking joint loss."""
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
            rank_loss = F.softplus(-diff_pred[valid]).mean()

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
                    loss, _ = compute_verifier_loss(preds, bu, bh, br, group_ids=bg)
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
                    vloss, _ = compute_verifier_loss(preds, bu, bh, br, group_ids=bg)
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
    return model, {
        "lambda_tts": float(ckpt.get("lambda_tts", 50.0)),
        "tau_hate": float(ckpt.get("tau_hate", 0.02)),
        "tau_ratio": float(ckpt.get("tau_ratio", 1.0)),
        "in_dim": int(ckpt["in_dim"]),
    }
