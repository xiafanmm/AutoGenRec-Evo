"""Pessimistic Ensemble Simulator (K=5 Bootstrap Heterogeneous Models) and LCB Reward Scorer.

Trains K independent bootstrap simulators strictly on the `train` split (never touching `test`
or `rand_ope`) and computes pessimistic Lower Confidence Bound rewards:
    R_LCB = mean(R_k) - beta * std(R_k)
to prevent proxy over-optimization (Goodhart's Law) during GRPO post-training.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from eval_locked.user_simulator import MultiTaskPLEUserSimulator
from models.utils import build_adamw, configure_cuda_perf, save_json, set_seed
from posttrain.interfaces import RewardScorer

DEFAULT_ENSEMBLE_ARCHS: Tuple[str, ...] = ("ple", "resmlp", "crossnet", "ple", "resmlp")


class ResidualSwiGLUSimulator(nn.Module):
    """Lightweight heterogeneous Multi-Task Residual SwiGLU simulator."""

    def __init__(
        self,
        user_dim: int,
        item_dim: int,
        hidden_dim: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.user_dim = int(user_dim)
        self.item_dim = int(item_dim)
        in_dim = self.user_dim + self.item_dim + 4
        self.in_proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden_dim))
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.w_gate1 = nn.Linear(hidden_dim, hidden_dim)
        self.w_val1 = nn.Linear(hidden_dim, hidden_dim)
        self.w_out1 = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.w_gate2 = nn.Linear(hidden_dim, hidden_dim)
        self.w_val2 = nn.Linear(hidden_dim, hidden_dim)
        self.w_out2 = nn.Linear(hidden_dim, hidden_dim)
        self.drop = nn.Dropout(dropout)

        self.click_head = nn.Linear(hidden_dim, 1)
        self.play_head = nn.Linear(hidden_dim, 1)
        self.hate_head = nn.Linear(hidden_dim, 1)
        self.ecpm_head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor, is_ad: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.in_proj(x)
        h1 = self.norm1(h)
        h = h + self.drop(self.w_out1(F.silu(self.w_gate1(h1)) * self.w_val1(h1)))
        h2 = self.norm2(h)
        h = h + self.drop(self.w_out2(F.silu(self.w_gate2(h2)) * self.w_val2(h2)))

        click_logit = self.click_head(h).squeeze(-1)
        play_time = F.softplus(self.play_head(h).squeeze(-1))
        hate_logit = self.hate_head(h).squeeze(-1)
        ecpm_raw = F.softplus(self.ecpm_head(h).squeeze(-1)) * is_ad.float()
        return {
            "click_logit": click_logit,
            "click_prob": torch.sigmoid(click_logit),
            "play_time": play_time,
            "hate_logit": hate_logit,
            "hate_prob": torch.sigmoid(hate_logit),
            "ecpm_proxy": ecpm_raw,
        }


class CrossNetMultiTaskSimulator(nn.Module):
    """Lightweight heterogeneous DCN-v2 CrossNet + MLP multi-task simulator."""

    def __init__(
        self,
        user_dim: int,
        item_dim: int,
        hidden_dim: int = 64,
        dropout: float = 0.1,
        num_cross_layers: int = 2,
    ) -> None:
        super().__init__()
        self.user_dim = int(user_dim)
        self.item_dim = int(item_dim)
        in_dim = self.user_dim + self.item_dim + 4
        rank = max(4, min(16, in_dim))
        self.in_norm = nn.LayerNorm(in_dim)
        self.cross_u = nn.ModuleList([nn.Linear(in_dim, rank, bias=False) for _ in range(num_cross_layers)])
        self.cross_v = nn.ModuleList([nn.Linear(rank, in_dim, bias=True) for _ in range(num_cross_layers)])
        self.cross_norm = nn.ModuleList([nn.LayerNorm(in_dim) for _ in range(num_cross_layers)])
        self.deep = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.LayerNorm(in_dim + hidden_dim),
            nn.Linear(in_dim + hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.click_head = nn.Linear(hidden_dim, 1)
        self.play_head = nn.Linear(hidden_dim, 1)
        self.hate_head = nn.Linear(hidden_dim, 1)
        self.ecpm_head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor, is_ad: torch.Tensor) -> Dict[str, torch.Tensor]:
        x0 = self.in_norm(x)
        xc = x0
        for u, v, ln in zip(self.cross_u, self.cross_v, self.cross_norm):
            xc = ln(x0 * v(u(xc)) + xc)
        xd = self.deep(x0)
        h = self.fuse(torch.cat([xc, xd], dim=-1))

        click_logit = self.click_head(h).squeeze(-1)
        play_time = F.softplus(self.play_head(h).squeeze(-1))
        hate_logit = self.hate_head(h).squeeze(-1)
        ecpm_raw = F.softplus(self.ecpm_head(h).squeeze(-1)) * is_ad.float()
        return {
            "click_logit": click_logit,
            "click_prob": torch.sigmoid(click_logit),
            "play_time": play_time,
            "hate_logit": hate_logit,
            "hate_prob": torch.sigmoid(hate_logit),
            "ecpm_proxy": ecpm_raw,
        }


def build_ensemble_member(
    arch: str,
    user_dim: int,
    item_dim: int,
    hidden_dim: int = 64,
    dropout: float = 0.1,
    num_experts: int = 2,
) -> nn.Module:
    """Construct a heterogeneous lightweight simulator member."""
    a = str(arch).lower()
    if a == "ple":
        return MultiTaskPLEUserSimulator(
            user_dim=user_dim,
            item_dim=item_dim,
            hidden_dim=hidden_dim,
            num_experts=num_experts,
            dropout=dropout,
        )
    if a == "resmlp":
        return ResidualSwiGLUSimulator(
            user_dim=user_dim, item_dim=item_dim, hidden_dim=hidden_dim, dropout=dropout
        )
    if a == "crossnet":
        return CrossNetMultiTaskSimulator(
            user_dim=user_dim, item_dim=item_dim, hidden_dim=hidden_dim, dropout=dropout
        )
    raise ValueError(f"Unsupported ensemble member architecture: {arch!r}")


def _build_train_only_dataset(
    df: pd.DataFrame,
    user_features: np.ndarray,
    item_features: np.ndarray,
) -> TensorDataset:
    u_ids = df["user_id"].to_numpy(dtype=np.int64)
    i_ids = df["item_id"].to_numpy(dtype=np.int64)
    is_ad = df["is_ad"].to_numpy(dtype=np.float32)
    n = len(df)
    ctx = np.stack(
        [
            is_ad,
            np.full(n, 0.5, dtype=np.float32),
            np.full(n, 0.15, dtype=np.float32),
            np.zeros(n, dtype=np.float32),
        ],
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


def train_ensemble_simulators(
    train_df: pd.DataFrame,
    user_features: np.ndarray,
    item_features: np.ndarray,
    device: torch.device,
    num_members: int = 5,
    hidden_dim: int = 64,
    num_experts: int = 2,
    dropout: float = 0.1,
    epochs: int = 6,
    batch_size: int = 256,
    lr: float = 2e-3,
    seed: int = 42,
    archs: Sequence[str] = DEFAULT_ENSEMBLE_ARCHS,
    output_dir: Optional[str | Path] = None,
) -> Tuple[List[nn.Module], Dict[str, Any]]:
    """Bootstrap-train K heterogeneous lightweight simulators strictly on `train_df` only.

    Guardrail: rejects DataFrames containing `is_rand == 1` rows to guarantee zero `rand_ope` leakage.
    """
    if len(train_df) == 0:
        raise ValueError("train_df must be non-empty for ensemble simulator training.")
    if "is_rand" in train_df.columns and int((train_df["is_rand"].to_numpy(dtype=np.int64) == 1).sum()) > 0:
        raise ValueError(
            "Leakage guard triggered: train_ensemble_simulators forbids is_rand=1 (rand_ope/rand_cal) rows!"
        )

    configure_cuda_perf(device)
    k_members = max(2, int(num_members))
    user_dim = int(user_features.shape[1])
    item_dim = int(item_features.shape[1])
    n_rows = len(train_df)
    members: List[nn.Module] = []
    member_meta: List[Dict[str, Any]] = []
    payload_members: List[Dict[str, Any]] = []

    for m_idx in range(k_members):
        m_seed = int(seed) + 101 * m_idx
        set_seed(m_seed)
        rng = np.random.default_rng(m_seed)
        boot_idx = rng.integers(0, n_rows, size=n_rows)
        boot_df = train_df.iloc[boot_idx].reset_index(drop=True)

        arch = str(archs[m_idx % len(archs)])
        m_hidden = int(hidden_dim) + (0 if m_idx % 2 == 0 else max(8, int(hidden_dim) // 4))
        model = build_ensemble_member(
            arch=arch,
            user_dim=user_dim,
            item_dim=item_dim,
            hidden_dim=m_hidden,
            dropout=float(dropout),
            num_experts=int(num_experts),
        ).to(device)

        ds = _build_train_only_dataset(boot_df, user_features, item_features)
        loader = DataLoader(ds, batch_size=max(16, int(batch_size)), shuffle=True, num_workers=0)
        opt = build_adamw(model.parameters(), lr=float(lr), weight_decay=1e-4, device=device)

        last_loss = 0.0
        for _ in range(max(1, int(epochs))):
            model.train()
            tot_l, n_b = 0.0, 0
            for x, is_ad, y_click, y_play, y_hate, y_ecpm in loader:
                x, is_ad = x.to(device), is_ad.to(device)
                y_click, y_play = y_click.to(device), y_play.to(device)
                y_hate, y_ecpm = y_hate.to(device), y_ecpm.to(device)
                out = model(x, is_ad)
                loss = (
                    F.binary_cross_entropy_with_logits(out["click_logit"], y_click)
                    + 0.1 * F.smooth_l1_loss(out["play_time"], y_play)
                    + 2.0 * F.binary_cross_entropy_with_logits(out["hate_logit"], y_hate)
                    + 0.5 * F.smooth_l1_loss(out["ecpm_proxy"], y_ecpm)
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                tot_l += float(loss.item())
                n_b += 1
            last_loss = tot_l / max(1, n_b)

        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        members.append(model)
        info = {
            "member_idx": m_idx,
            "arch": arch,
            "seed": m_seed,
            "hidden_dim": m_hidden,
            "num_experts": int(num_experts),
            "dropout": float(dropout),
            "bootstrap_rows": n_rows,
            "final_train_loss": round(last_loss, 6),
        }
        member_meta.append(info)
        payload_members.append({**info, "state_dict": model.state_dict()})

    report: Dict[str, Any] = {
        "k_members": k_members,
        "user_dim": user_dim,
        "item_dim": item_dim,
        "trained_splits": ["train"],
        "test_touched": False,
        "rand_ope_touched": False,
        "members": member_meta,
    }
    if output_dir is not None:
        out_p = Path(output_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        ckpt_path = out_p / "ensemble_simulators.pt"
        torch.save({**report, "member_payloads": payload_members}, ckpt_path)
        report["checkpoint"] = str(ckpt_path)
        save_json(report, out_p / "ensemble_report.json")
    return members, report


def load_ensemble_simulators(
    ckpt_path: str | Path, device: torch.device
) -> Tuple[List[nn.Module], Dict[str, Any]]:
    """Load frozen K-member ensemble simulators from checkpoint."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    user_dim = int(ckpt["user_dim"])
    item_dim = int(ckpt["item_dim"])
    models: List[nn.Module] = []
    for m_info in ckpt["member_payloads"]:
        model = build_ensemble_member(
            arch=str(m_info["arch"]),
            user_dim=user_dim,
            item_dim=item_dim,
            hidden_dim=int(m_info["hidden_dim"]),
            dropout=float(m_info.get("dropout", 0.1)),
            num_experts=int(m_info.get("num_experts", 2)),
        ).to(device)
        model.load_state_dict(m_info["state_dict"])
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        models.append(model)
    meta = {k: v for k, v in ckpt.items() if k != "member_payloads"}
    return models, meta


class EnsembleLCBRewardScorer(RewardScorer):
    """Pessimistic Ensemble LCB Reward Scorer: R_LCB = mean(R_k) - beta * std(R_k).

    Drop-in replacement for SimulatorRewardScorer in GRPO/DPO; default lcb_beta=0.0
    is 100% backward-compatible with risk-neutral ensemble mean scoring.
    """

    def __init__(
        self,
        simulators: Sequence[nn.Module],
        user_features: np.ndarray,
        item_features: np.ndarray,
        item_is_ad: np.ndarray,
        sim_cfg: Dict[str, Any],
        reward_weights: Optional[Dict[str, float]] = None,
        lcb_beta: float = 0.0,
        device: Optional[torch.device] = None,
        sim_batch_size: int = 8192,
    ) -> None:
        if not simulators:
            raise ValueError("EnsembleLCBRewardScorer requires at least one simulator.")
        if float(lcb_beta) < 0.0:
            raise ValueError(f"lcb_beta must be >= 0.0, got {lcb_beta}")
        self.simulators = [m.eval() for m in simulators]
        self.lcb_beta = float(lcb_beta)
        self.user_features = np.ascontiguousarray(user_features, dtype=np.float32)
        self.item_features = np.ascontiguousarray(item_features, dtype=np.float32)
        self.item_is_ad = np.ascontiguousarray(item_is_ad, dtype=np.int64)
        self.device = device or next(self.simulators[0].parameters()).device
        self.sim_batch_size = max(64, int(sim_batch_size))
        self.last_mean_epistemic_std: float = 0.0
        self.last_mean_raw_reward: float = 0.0

        from posttrain.reward import SimulatorRewardScorer

        self._member_scorers = [
            SimulatorRewardScorer(
                simulator=m,
                user_features=self.user_features,
                item_features=self.item_features,
                item_is_ad=self.item_is_ad,
                sim_cfg=sim_cfg,
                reward_weights=reward_weights,
                device=self.device,
                sim_batch_size=self.sim_batch_size,
            )
            for m in self.simulators
        ]

    @torch.no_grad()
    def score_slates_with_uncertainty(
        self,
        user_ids: Sequence[int],
        slates: Sequence[Sequence[int]],
        lcb_beta: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (r_lcb, r_mean, r_std, member_rewards[M, G]) at slate level."""
        beta = self.lcb_beta if lcb_beta is None else float(lcb_beta)
        if beta < 0.0:
            raise ValueError(f"lcb_beta must be >= 0.0, got {beta}")
        member_rows = [
            np.asarray(sc.score_slates(user_ids, slates), dtype=np.float64)
            for sc in self._member_scorers
        ]
        stacked = np.stack(member_rows, axis=0)  # (M, G)
        r_mean = stacked.mean(axis=0)
        r_std = stacked.std(axis=0, ddof=0)
        r_lcb = r_mean - beta * r_std
        self.last_mean_epistemic_std = float(r_std.mean()) if r_std.size > 0 else 0.0
        self.last_mean_raw_reward = float(r_mean.mean()) if r_mean.size > 0 else 0.0
        return r_lcb, r_mean, r_std, stacked

    @torch.no_grad()
    def score_slates(
        self,
        user_ids: Sequence[int],
        slates: Sequence[Sequence[int]],
        lcb_beta: Optional[float] = None,
    ) -> List[float]:
        r_lcb, _, _, _ = self.score_slates_with_uncertainty(user_ids, slates, lcb_beta=lcb_beta)
        return r_lcb.astype(np.float64).tolist()

    @torch.no_grad()
    def score_slates_per_item_with_uncertainty(
        self,
        user_ids: Sequence[int],
        slates: Sequence[Sequence[int]],
        lcb_beta: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (item_lcb, item_mean, item_std, item_hate_mean, item_is_ad) of shape (G, K)."""
        beta = self.lcb_beta if lcb_beta is None else float(lcb_beta)
        if beta < 0.0:
            raise ValueError(f"lcb_beta must be >= 0.0, got {beta}")
        utils_list, hates_list = [], []
        is_ad_ref: Optional[np.ndarray] = None
        for sc in self._member_scorers:
            iu, ih, ia = sc.score_slates_per_item(user_ids, slates)
            utils_list.append(iu.astype(np.float64))
            hates_list.append(ih.astype(np.float64))
            is_ad_ref = ia
        stacked_u = np.stack(utils_list, axis=0)  # (M, G, K)
        stacked_h = np.stack(hates_list, axis=0)  # (M, G, K)
        u_mean = stacked_u.mean(axis=0)
        u_std = stacked_u.std(axis=0, ddof=0)
        u_lcb = u_mean - beta * u_std
        h_mean = stacked_h.mean(axis=0)
        self.last_mean_epistemic_std = float(u_std.mean()) if u_std.size > 0 else 0.0
        self.last_mean_raw_reward = float(u_mean.sum(axis=-1).mean()) if u_mean.size > 0 else 0.0
        assert is_ad_ref is not None
        return (
            u_lcb.astype(np.float32),
            u_mean.astype(np.float32),
            u_std.astype(np.float32),
            h_mean.astype(np.float32),
            is_ad_ref.astype(np.float32),
        )

    @torch.no_grad()
    def score_slates_per_item(
        self,
        user_ids: Sequence[int],
        slates: Sequence[Sequence[int]],
        lcb_beta: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        u_lcb, _, _, h_mean, ia = self.score_slates_per_item_with_uncertainty(
            user_ids, slates, lcb_beta=lcb_beta
        )
        return u_lcb, h_mean, ia
