"""Independent Heterogeneous Blind Judge B: DCN-v2 CrossNet + Residual Gated Network.

Strictly separated from `eval_locked/` and NEVER used in GRPO/DPO training rewards.
Trained solely on `train_interactions.csv` + `rand_cal_interactions.csv` (never `rand_ope`
or `test`), and used exclusively for post-hoc rank-consistency cross-validation against
the primary PLE simulator to rule out Goodhart / Reward Hacking.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from models.utils import (
    amp_autocast_context,
    build_adamw,
    build_dataloader_kwargs,
    configure_cuda_perf,
    load_config,
    load_json,
    resolve_device,
    save_json,
    set_seed,
)


class _CrossNetV2Layer(nn.Module):
    """Explicit polynomial feature crossing: x_{l+1} = x_0 * (W_l x_l + b_l) + x_l."""

    def __init__(self, dim: int, low_rank: int = 16) -> None:
        super().__init__()
        r = max(4, min(low_rank, dim))
        self.u = nn.Linear(dim, r, bias=False)
        self.v = nn.Linear(r, dim, bias=True)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x0: torch.Tensor, xl: torch.Tensor) -> torch.Tensor:
        crossed = x0 * self.v(self.u(xl))
        return self.norm(crossed + xl)


class _ResidualGatedBlock(nn.Module):
    """Residual Gated Linear Unit (ResGLU) block with SiLU gating."""

    def __init__(self, dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.val_proj = nn.Linear(dim, dim)
        self.gate_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        gated = F.silu(self.gate_proj(h)) * self.val_proj(h)
        return x + self.drop(self.out_proj(gated))


class DCNv2ResGatedBlindJudge(nn.Module):
    """Heterogeneous Blind Judge B using DCN-v2 CrossNet + Residual Gated Blocks.

    Architecturally distinct from `eval_locked/user_simulator.py` (Multi-Task PLE MLP):
    - Uses explicit multiplicative feature crossing (DCN-v2) in parallel with
      Residual Gated Blocks (ResGLU), rather than mixture-of-experts PLE gates.
    """

    ARCH_NAME = "DCNv2-CrossNet+ResGLU"

    def __init__(
        self,
        user_dim: int,
        item_dim: int,
        hidden_dim: int = 64,
        num_cross_layers: int = 3,
        num_res_blocks: int = 2,
        cross_rank: int = 16,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.user_dim = user_dim
        self.item_dim = item_dim
        in_dim = user_dim + item_dim + 4

        self.in_norm = nn.LayerNorm(in_dim)
        self.cross_layers = nn.ModuleList(
            [_CrossNetV2Layer(in_dim, low_rank=cross_rank) for _ in range(num_cross_layers)]
        )
        self.deep_in = nn.Linear(in_dim, hidden_dim)
        self.res_blocks = nn.ModuleList(
            [_ResidualGatedBlock(hidden_dim, dropout=dropout) for _ in range(num_res_blocks)]
        )
        fused_dim = in_dim + hidden_dim
        self.fusion = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, hidden_dim),
            nn.SiLU(),
        )

        self.click_head = nn.Linear(hidden_dim, 1)
        self.play_head = nn.Linear(hidden_dim, 1)
        self.hate_head = nn.Linear(hidden_dim, 1)
        self.ecpm_head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor, is_ad: torch.Tensor) -> Dict[str, torch.Tensor]:
        x0 = self.in_norm(x)
        xc = x0
        for layer in self.cross_layers:
            xc = layer(x0, xc)

        xd = self.deep_in(x0)
        for blk in self.res_blocks:
            xd = blk(xd)

        rep = self.fusion(torch.cat([xc, xd], dim=-1))
        click_logit = self.click_head(rep).squeeze(-1)
        play_time = F.softplus(self.play_head(rep).squeeze(-1))
        hate_logit = self.hate_head(rep).squeeze(-1)
        ecpm_raw = F.softplus(self.ecpm_head(rep).squeeze(-1)) * is_ad.float()

        return {
            "click_logit": click_logit,
            "click_prob": torch.sigmoid(click_logit),
            "play_time": play_time,
            "hate_logit": hate_logit,
            "hate_prob": torch.sigmoid(hate_logit),
            "ecpm_proxy": ecpm_raw,
        }


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Compute average ranks (1-indexed) with proper tie handling."""
    n = len(values)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def compute_spearman_rank_correlation(
    x: Sequence[float], y: Sequence[float]
) -> float:
    """Compute Spearman rank correlation coefficient rho without scipy dependency."""
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    if len(ax) != len(ay) or len(ax) < 2:
        return 0.0
    rx = _average_ranks(ax)
    ry = _average_ranks(ay)
    rx_c = rx - rx.mean()
    ry_c = ry - ry.mean()
    denom = float(np.sqrt(np.sum(rx_c * rx_c) * np.sum(ry_c * ry_c)))
    if denom <= 1e-12:
        return 1.0 if np.allclose(rx, ry) else 0.0
    rho = float(np.sum(rx_c * ry_c) / denom)
    return round(max(-1.0, min(1.0, rho)), 6)


def _build_judge_dataset(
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
    x = np.concatenate([user_features[u_ids], item_features[i_ids], ctx], axis=1).astype(
        np.float32
    )
    return TensorDataset(
        torch.from_numpy(x),
        torch.from_numpy(is_ad),
        torch.from_numpy(df["click"].to_numpy(dtype=np.float32)),
        torch.from_numpy(df["play_time"].to_numpy(dtype=np.float32)),
        torch.from_numpy(df["hate"].to_numpy(dtype=np.float32)),
        torch.from_numpy(df["ecpm_proxy"].to_numpy(dtype=np.float32)),
    )


def train_blind_judge(
    cfg: Dict[str, Any],
    output_dir: Optional[Path] = None,
    seed_offset: int = 777,
) -> Tuple[DCNv2ResGatedBlindJudge, Dict[str, Any]]:
    """Train Blind Judge B strictly on train + rand_cal (never used for RL training)."""
    seed = int(cfg.get("seed", 42)) + int(seed_offset)
    set_seed(seed)
    device = resolve_device(cfg.get("device", "auto"))
    configure_cuda_perf(device)

    data_dir = Path(cfg["paths"]["data_dir"])
    out_dir = Path(
        output_dir
        or cfg["paths"].get("blind_judge_dir", Path(cfg["paths"].get("p2_output_dir", "artifacts/p2_ablation")) / "blind_judge_b")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    user_features = np.load(data_dir / "user_features.npy")
    item_features = np.load(data_dir / "item_features.npy")
    train_df = pd.read_csv(data_dir / "train_interactions.csv")
    rand_cal_df = pd.read_csv(data_dir / "rand_cal_interactions.csv")
    val_df = pd.read_csv(data_dir / "val_interactions.csv")

    cal_df = pd.concat([train_df, rand_cal_df], ignore_index=True)
    train_ds = _build_judge_dataset(cal_df, user_features, item_features)
    val_ds = _build_judge_dataset(val_df, user_features, item_features)

    jcfg = cfg.get("blind_judge", cfg.get("simulator", {}))
    batch_size = int(jcfg.get("batch_size", 128))
    epochs = int(jcfg.get("epochs", 8))
    lr = float(jcfg.get("lr", 2e-3))
    hidden_dim = int(jcfg.get("hidden_dim", 64))
    num_cross_layers = int(jcfg.get("num_cross_layers", 3))
    num_res_blocks = int(jcfg.get("num_res_blocks", 2))
    cross_rank = int(jcfg.get("cross_rank", 16))
    dropout = float(jcfg.get("dropout", 0.1))

    use_cuda = device.type == "cuda"
    dl_kwargs = build_dataloader_kwargs(device=device, num_workers=jcfg.get("num_workers"))
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        **dl_kwargs,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=max(batch_size, 2048) if use_cuda else batch_size,
        shuffle=False,
        **dl_kwargs,
    )

    model = DCNv2ResGatedBlindJudge(
        user_dim=int(user_features.shape[1]),
        item_dim=int(item_features.shape[1]),
        hidden_dim=hidden_dim,
        num_cross_layers=num_cross_layers,
        num_res_blocks=num_res_blocks,
        cross_rank=cross_rank,
        dropout=dropout,
    ).to(device)

    optimizer = build_adamw(model.parameters(), lr=lr, weight_decay=1e-4, device=device)
    last_train_loss = 0.0
    last_val_loss = 0.0

    for _ in range(epochs):
        model.train()
        tot_loss = torch.zeros((), dtype=torch.float32, device=device)
        n_b = 0
        for x, is_ad, y_click, y_play, y_hate, y_ecpm in train_loader:
            x = x.to(device, non_blocking=use_cuda)
            is_ad = is_ad.to(device, non_blocking=use_cuda)
            y_click = y_click.to(device, non_blocking=use_cuda)
            y_play = y_play.to(device, non_blocking=use_cuda)
            y_hate = y_hate.to(device, non_blocking=use_cuda)
            y_ecpm = y_ecpm.to(device, non_blocking=use_cuda)

            with amp_autocast_context(device):
                out = model(x, is_ad)
                loss = (
                    F.binary_cross_entropy_with_logits(out["click_logit"], y_click)
                    + 0.1 * F.smooth_l1_loss(out["play_time"], y_play)
                    + 2.0 * F.binary_cross_entropy_with_logits(out["hate_logit"], y_hate)
                    + 0.5 * F.smooth_l1_loss(out["ecpm_proxy"], y_ecpm)
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tot_loss += loss.detach().float()
            n_b += 1
        last_train_loss = float((tot_loss / max(1, n_b)).item())

        model.eval()
        val_loss = torch.zeros((), dtype=torch.float32, device=device)
        v_b = 0
        with torch.no_grad():
            for x, is_ad, y_click, y_play, y_hate, y_ecpm in val_loader:
                x = x.to(device, non_blocking=use_cuda)
                is_ad = is_ad.to(device, non_blocking=use_cuda)
                y_click = y_click.to(device, non_blocking=use_cuda)
                y_play = y_play.to(device, non_blocking=use_cuda)
                y_hate = y_hate.to(device, non_blocking=use_cuda)
                y_ecpm = y_ecpm.to(device, non_blocking=use_cuda)
                with amp_autocast_context(device):
                    out = model(x, is_ad)
                    l = (
                        F.binary_cross_entropy_with_logits(out["click_logit"], y_click)
                        + 0.1 * F.smooth_l1_loss(out["play_time"], y_play)
                        + 2.0 * F.binary_cross_entropy_with_logits(out["hate_logit"], y_hate)
                        + 0.5 * F.smooth_l1_loss(out["ecpm_proxy"], y_ecpm)
                    )
                val_loss += l.detach().float()
                v_b += 1
        last_val_loss = float((val_loss / max(1, v_b)).item())

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    ckpt_path = out_dir / "blind_judge_b.pt"
    torch.save(
        {
            "arch": DCNv2ResGatedBlindJudge.ARCH_NAME,
            "state_dict": model.state_dict(),
            "user_dim": int(user_features.shape[1]),
            "item_dim": int(item_features.shape[1]),
            "hidden_dim": hidden_dim,
            "num_cross_layers": num_cross_layers,
            "num_res_blocks": num_res_blocks,
            "cross_rank": cross_rank,
            "dropout": dropout,
            "seed": seed,
            "isolated_from_rl": True,
        },
        ckpt_path,
    )
    meta = {
        "arch": DCNv2ResGatedBlindJudge.ARCH_NAME,
        "device": str(device),
        "seed": seed,
        "epochs": epochs,
        "train_loss": round(last_train_loss, 6),
        "val_loss": round(last_val_loss, 6),
        "checkpoint": str(ckpt_path),
        "isolated_from_rl": True,
    }
    save_json(meta, out_dir / "blind_judge_meta.json")
    return model, meta


def load_blind_judge(ckpt_path: str | Path, device: torch.device) -> DCNv2ResGatedBlindJudge:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = DCNv2ResGatedBlindJudge(
        user_dim=int(ckpt["user_dim"]),
        item_dim=int(ckpt["item_dim"]),
        hidden_dim=int(ckpt["hidden_dim"]),
        num_cross_layers=int(ckpt["num_cross_layers"]),
        num_res_blocks=int(ckpt["num_res_blocks"]),
        cross_rank=int(ckpt["cross_rank"]),
        dropout=float(ckpt["dropout"]),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.no_grad()
def evaluate_recommendations_blind_judge(
    judge: DCNv2ResGatedBlindJudge,
    recommendations: Mapping[int, Sequence[int]],
    user_features: np.ndarray,
    item_features: np.ndarray,
    item_is_ad: np.ndarray,
    sim_cfg: Dict[str, Any],
    device: torch.device,
) -> Dict[str, float]:
    """Score candidate slates with independent Blind Judge B under identical fatigue/utility spec."""
    judge.eval()
    fatigue_alpha = float(sim_cfg.get("fatigue_alpha", 0.15))
    consec_penalty = float(sim_cfg.get("consecutive_ad_penalty", 0.20))
    u_weights = sim_cfg.get("utility_weights", {})
    w_watch = float(u_weights.get("watch_time", 1.0))
    w_ecpm = float(u_weights.get("ecpm", 0.8))
    w_hate = float(u_weights.get("hate_penalty", 4.0))

    user_ids = sorted(recommendations.keys())
    if not user_ids:
        raise ValueError("No recommendations provided to evaluate_recommendations_blind_judge.")

    u_list: List[int] = []
    i_list: List[int] = []
    ctx_rows: List[Tuple[float, float, float, float]] = []
    rows_ad: List[int] = []
    ads_so_far_list: List[int] = []
    consec_list: List[int] = []
    ad_density_list: List[float] = []
    slate_lengths: List[int] = []

    for uid in user_ids:
        slate = list(recommendations[uid])
        if not slate:
            continue
        k = len(slate)
        slate_lengths.append(k)
        ads_so_far = 0
        prev_ad = 0
        for pos, iid in enumerate(slate):
            is_ad = int(item_is_ad[iid])
            ad_density = ads_so_far / max(1, pos)
            u_list.append(int(uid))
            i_list.append(int(iid))
            ctx_rows.append((float(is_ad), float(pos) / max(1, k - 1), ad_density, float(prev_ad)))
            rows_ad.append(is_ad)
            ads_so_far_list.append(ads_so_far)
            consec_list.append(1 if (is_ad == 1 and prev_ad == 1) else 0)
            ad_density_list.append(ad_density)
            ads_so_far += is_ad
            prev_ad = is_ad

    if not slate_lengths:
        raise ValueError("All recommendation slates are empty.")

    u_arr = np.asarray(u_list, dtype=np.int64)
    i_arr = np.asarray(i_list, dtype=np.int64)
    ctx_arr = np.asarray(ctx_rows, dtype=np.float32)
    x_np = np.concatenate(
        [
            user_features[u_arr].astype(np.float32, copy=False),
            item_features[i_arr].astype(np.float32, copy=False),
            ctx_arr,
        ],
        axis=1,
    )
    is_ad_arr = np.asarray(rows_ad, dtype=np.float32)

    use_cuda = device.type == "cuda"
    chunk_bs = 8192
    clicks, plays, hates, ecpms = [], [], [], []
    for start in range(0, len(x_np), chunk_bs):
        end = min(start + chunk_bs, len(x_np))
        x_t = torch.from_numpy(x_np[start:end]).to(device, non_blocking=use_cuda)
        ad_t = torch.from_numpy(is_ad_arr[start:end]).to(device, non_blocking=use_cuda)
        with amp_autocast_context(device):
            preds = judge(x_t, ad_t)
        clicks.append(preds["click_prob"].float().cpu().numpy())
        plays.append(preds["play_time"].float().cpu().numpy())
        hates.append(preds["hate_prob"].float().cpu().numpy())
        ecpms.append(preds["ecpm_proxy"].float().cpu().numpy())

    base_click = clicks[0] if len(clicks) == 1 else np.concatenate(clicks, axis=0)
    base_play = plays[0] if len(plays) == 1 else np.concatenate(plays, axis=0)
    base_hate = hates[0] if len(hates) == 1 else np.concatenate(hates, axis=0)
    base_ecpm = ecpms[0] if len(ecpms) == 1 else np.concatenate(ecpms, axis=0)

    ads_arr = np.asarray(ads_so_far_list, dtype=np.float32)
    consec_arr = np.asarray(consec_list, dtype=np.float32)
    dens_arr = np.asarray(ad_density_list, dtype=np.float32)

    fatigue = np.exp(-fatigue_alpha * ads_arr - consec_penalty * consec_arr)
    eff_click = np.clip(base_click * fatigue, 0.0, 1.0)
    eff_play = base_play * fatigue
    eff_hate = np.clip(
        base_hate + 0.08 * dens_arr * is_ad_arr + 0.12 * consec_arr, 0.0, 1.0
    )
    eff_ecpm = base_ecpm * eff_click * is_ad_arr

    per_user_watch: List[float] = []
    per_user_ecpm: List[float] = []
    per_user_hate: List[float] = []
    per_user_ad_ratio: List[float] = []
    per_user_utility: List[float] = []

    offset = 0
    for k in slate_lengths:
        sl = slice(offset, offset + k)
        offset += k
        u_watch = float(eff_play[sl].sum())
        u_ecpm = float(eff_ecpm[sl].sum())
        u_hate = float(eff_hate[sl].mean())
        u_ad_ratio = float(is_ad_arr[sl].mean(dtype=np.float64))
        u_util = w_watch * (u_watch / 10.0) + w_ecpm * u_ecpm - w_hate * (u_hate * 10.0)

        per_user_watch.append(u_watch)
        per_user_ecpm.append(u_ecpm)
        per_user_hate.append(u_hate)
        per_user_ad_ratio.append(u_ad_ratio)
        per_user_utility.append(u_util)

    return {
        "blind_utility": round(float(np.mean(per_user_utility)), 6),
        "blind_watch_time": round(float(np.mean(per_user_watch)), 6),
        "blind_ecpm": round(float(np.mean(per_user_ecpm)), 6),
        "blind_hate_rate": round(float(np.mean(per_user_hate)), 6),
        "blind_ad_ratio": round(float(np.mean(per_user_ad_ratio)), 6),
    }


def _load_recs_json(path: str | Path) -> Dict[int, List[int]]:
    raw = load_json(path)
    return {int(k): [int(x) for x in v] for k, v in raw.items()}


def run_blind_judge_audit(
    cfg: Dict[str, Any],
    system_rec_paths: Mapping[str, Sequence[str | Path]],
    primary_utilities: Mapping[str, float],
    output_dir: Optional[Path] = None,
    judge: Optional[DCNv2ResGatedBlindJudge] = None,
    judge_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Cross-evaluate multiple systems with Blind Judge B and compute Spearman rank correlation."""
    device = resolve_device(cfg.get("device", "auto"))
    if judge is None or judge_meta is None:
        judge, judge_meta = train_blind_judge(cfg, output_dir=output_dir)

    data_dir = Path(cfg["paths"]["data_dir"])
    items_df = pd.read_csv(data_dir / "items.csv")
    user_features = np.load(data_dir / "user_features.npy")
    item_features = np.load(data_dir / "item_features.npy")
    item_is_ad = items_df["is_ad"].to_numpy(dtype=np.int64)

    systems: Dict[str, Dict[str, Any]] = {}
    for sys_key, rec_paths in system_rec_paths.items():
        valid_paths = [Path(p) for p in rec_paths if p and Path(p).exists()]
        if not valid_paths:
            continue
        seed_scores = [
            evaluate_recommendations_blind_judge(
                judge=judge,
                recommendations=_load_recs_json(p),
                user_features=user_features,
                item_features=item_features,
                item_is_ad=item_is_ad,
                sim_cfg=cfg["simulator"],
                device=device,
            )
            for p in valid_paths
        ]
        utils = [s["blind_utility"] for s in seed_scores]
        watches = [s["blind_watch_time"] for s in seed_scores]
        ecpms = [s["blind_ecpm"] for s in seed_scores]
        hates = [s["blind_hate_rate"] for s in seed_scores]
        ddof = 1 if len(utils) >= 2 else 0
        systems[sys_key] = {
            "primary_utility": round(float(primary_utilities[sys_key]), 6)
            if sys_key in primary_utilities
            else None,
            "blind_utility": {
                "mean": round(float(np.mean(utils)), 6),
                "std": round(float(np.std(utils, ddof=ddof)), 6),
            },
            "blind_watch_time": {
                "mean": round(float(np.mean(watches)), 6),
                "std": round(float(np.std(watches, ddof=ddof)), 6),
            },
            "blind_ecpm": {
                "mean": round(float(np.mean(ecpms)), 6),
                "std": round(float(np.std(ecpms, ddof=ddof)), 6),
            },
            "blind_hate_rate": {
                "mean": round(float(np.mean(hates)), 6),
                "std": round(float(np.std(hates, ddof=ddof)), 6),
            },
            "num_eval_files": len(valid_paths),
        }

    # Compute ranks (1 = highest utility) and Spearman rho across systems with both scores
    paired_keys = [
        k for k, v in systems.items() if v["primary_utility"] is not None
    ]
    if paired_keys:
        prim_vals = [float(systems[k]["primary_utility"]) for k in paired_keys]
        blind_vals = [float(systems[k]["blind_utility"]["mean"]) for k in paired_keys]
        spearman_rho = compute_spearman_rank_correlation(prim_vals, blind_vals)

        # Rank 1 = best (descending)
        prim_ranks = _average_ranks(-np.asarray(prim_vals, dtype=np.float64))
        blind_ranks = _average_ranks(-np.asarray(blind_vals, dtype=np.float64))
        for idx, k in enumerate(paired_keys):
            systems[k]["primary_rank"] = round(float(prim_ranks[idx]), 2)
            systems[k]["blind_rank"] = round(float(blind_ranks[idx]), 2)
    else:
        spearman_rho = 0.0

    report = {
        "arch": DCNv2ResGatedBlindJudge.ARCH_NAME,
        "isolated_from_rl": True,
        "meta": judge_meta,
        "num_systems_evaluated": len(paired_keys),
        "spearman_rho": spearman_rho,
        "systems": systems,
    }
    if output_dir is not None:
        save_json(report, Path(output_dir) / "blind_judge_report.json")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train independent heterogeneous Blind Judge B (DCN-v2 + ResGLU).")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    _, meta = train_blind_judge(cfg, output_dir=Path(args.output_dir) if args.output_dir else None)
    print(
        f"[blind_judge_b] Trained {meta['arch']} (train_loss={meta['train_loss']:.4f}, "
        f"val_loss={meta['val_loss']:.4f}) -> {meta['checkpoint']}"
    )


if __name__ == "__main__":
    main()
