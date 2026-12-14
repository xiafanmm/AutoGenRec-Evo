"""Locked Multi-Task PLE User Simulator and Simulated AB Rollout with Bootstrap 95% CI."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _ExpertMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MultiTaskPLEUserSimulator(nn.Module):
    """Lightweight PLE simulator predicting P(click), E[play_time], P(hate), and eCPM_proxy."""

    NUM_TASKS = 4  # click, play_time, hate, ecpm

    def __init__(
        self,
        user_dim: int,
        item_dim: int,
        hidden_dim: int = 64,
        num_experts: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.user_dim = user_dim
        self.item_dim = item_dim
        # Input: user_feat + item_feat + [is_ad, slot_norm, ad_density, prev_is_ad]
        in_dim = user_dim + item_dim + 4

        self.shared_experts = nn.ModuleList(
            [_ExpertMLP(in_dim, hidden_dim, dropout) for _ in range(num_experts)]
        )
        self.task_experts = nn.ModuleList(
            [_ExpertMLP(in_dim, hidden_dim, dropout) for _ in range(self.NUM_TASKS)]
        )
        # Gate combines shared experts + task's own expert
        gate_out = num_experts + 1
        self.gates = nn.ModuleList([nn.Linear(in_dim, gate_out) for _ in range(self.NUM_TASKS)])

        self.click_head = nn.Linear(hidden_dim, 1)
        self.play_head = nn.Linear(hidden_dim, 1)
        self.hate_head = nn.Linear(hidden_dim, 1)
        self.ecpm_head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor, is_ad: torch.Tensor) -> Dict[str, torch.Tensor]:
        shared_outs = [exp(x) for exp in self.shared_experts]  # list of (B, H)
        task_reps: List[torch.Tensor] = []
        for t in range(self.NUM_TASKS):
            t_exp = self.task_experts[t](x)
            stacked = torch.stack(shared_outs + [t_exp], dim=1)  # (B, E+1, H)
            weights = F.softmax(self.gates[t](x), dim=-1).unsqueeze(-1)  # (B, E+1, 1)
            task_reps.append((stacked * weights).sum(dim=1))

        click_logit = self.click_head(task_reps[0]).squeeze(-1)
        play_time = F.softplus(self.play_head(task_reps[1]).squeeze(-1))
        hate_logit = self.hate_head(task_reps[2]).squeeze(-1)
        ecpm_raw = F.softplus(self.ecpm_head(task_reps[3]).squeeze(-1)) * is_ad.float()

        return {
            "click_logit": click_logit,
            "click_prob": torch.sigmoid(click_logit),
            "play_time": play_time,
            "hate_logit": hate_logit,
            "hate_prob": torch.sigmoid(hate_logit),
            "ecpm_proxy": ecpm_raw,
        }


def _bootstrap_ci(
    values: np.ndarray, n_samples: int = 200, seed: int = 42
) -> Tuple[float, float]:
    """Two-sided 95% bootstrap confidence interval."""
    n = len(values)
    if n == 0:
        return (0.0, 0.0)
    if n == 1:
        v = float(values[0])
        return (v, v)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_samples, n))
    means = values[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (round(float(lo), 6), round(float(hi), 6))


@torch.no_grad()
def run_simulated_ab(
    simulator: MultiTaskPLEUserSimulator,
    recommendations: Mapping[int, Sequence[int]],
    user_features: np.ndarray,
    item_features: np.ndarray,
    item_is_ad: np.ndarray,
    sim_cfg: Dict[str, Any],
    device: torch.device,
    baseline_hate_rate: float | None = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Execute slot-by-slot Simulated AB rollout with ad-density fatigue and guardrails."""
    simulator.eval()
    fatigue_alpha = float(sim_cfg.get("fatigue_alpha", 0.15))
    consec_penalty = float(sim_cfg.get("consecutive_ad_penalty", 0.20))
    u_weights = sim_cfg.get("utility_weights", {})
    w_watch = float(u_weights.get("watch_time", 1.0))
    w_ecpm = float(u_weights.get("ecpm", 0.8))
    w_hate = float(u_weights.get("hate_penalty", 4.0))

    g_cfg = sim_cfg.get("guardrails", {})
    ad_min = float(g_cfg.get("ad_ratio_min", 0.10))
    ad_max = float(g_cfg.get("ad_ratio_max", 0.20))
    max_hate_delta = float(g_cfg.get("max_hate_rate_delta", 0.0))
    n_boot = int(sim_cfg.get("bootstrap_samples", 200))

    user_ids = sorted(recommendations.keys())
    if not user_ids:
        raise ValueError("No recommendations provided to run_simulated_ab.")

    per_user_watch: List[float] = []
    per_user_ecpm: List[float] = []
    per_user_hate: List[float] = []
    per_user_ad_ratio: List[float] = []
    per_user_utility: List[float] = []

    for uid in user_ids:
        slate = list(recommendations[uid])
        if not slate:
            continue
        k = len(slate)
        u_feat = user_features[uid]

        rows_x = []
        rows_ad = []
        ads_so_far_list = []
        consec_list = []
        ad_density_list = []

        ads_so_far = 0
        prev_ad = 0
        for pos, iid in enumerate(slate):
            is_ad = int(item_is_ad[iid])
            ad_density = ads_so_far / max(1, pos)
            ctx = np.array(
                [float(is_ad), float(pos) / max(1, k - 1), ad_density, float(prev_ad)],
                dtype=np.float32,
            )
            rows_x.append(np.concatenate([u_feat, item_features[iid], ctx], axis=0))
            rows_ad.append(is_ad)
            ads_so_far_list.append(ads_so_far)
            consec_list.append(1 if (is_ad == 1 and prev_ad == 1) else 0)
            ad_density_list.append(ad_density)

            ads_so_far += is_ad
            prev_ad = is_ad

        x_t = torch.tensor(np.asarray(rows_x, dtype=np.float32), device=device)
        ad_t = torch.tensor(np.asarray(rows_ad, dtype=np.float32), device=device)
        preds = simulator(x_t, ad_t)

        base_click = preds["click_prob"].cpu().numpy()
        base_play = preds["play_time"].cpu().numpy()
        base_hate = preds["hate_prob"].cpu().numpy()
        base_ecpm = preds["ecpm_proxy"].cpu().numpy()

        ads_arr = np.asarray(ads_so_far_list, dtype=np.float32)
        consec_arr = np.asarray(consec_list, dtype=np.float32)
        dens_arr = np.asarray(ad_density_list, dtype=np.float32)
        is_ad_arr = np.asarray(rows_ad, dtype=np.float32)

        # Explicit ad-density fatigue decay & consecutive-ad hate spike
        fatigue = np.exp(-fatigue_alpha * ads_arr - consec_penalty * consec_arr)
        eff_click = np.clip(base_click * fatigue, 0.0, 1.0)
        eff_play = base_play * fatigue
        eff_hate = np.clip(
            base_hate + 0.08 * dens_arr * is_ad_arr + 0.12 * consec_arr, 0.0, 1.0
        )
        eff_ecpm = base_ecpm * eff_click * is_ad_arr

        u_watch = float(eff_play.sum())
        u_ecpm = float(eff_ecpm.sum())
        u_hate = float(eff_hate.mean())
        u_ad_ratio = float(np.mean(rows_ad, dtype=np.float64))
        u_util = w_watch * (u_watch / 10.0) + w_ecpm * u_ecpm - w_hate * (u_hate * 10.0)

        per_user_watch.append(u_watch)
        per_user_ecpm.append(u_ecpm)
        per_user_hate.append(u_hate)
        per_user_ad_ratio.append(u_ad_ratio)
        per_user_utility.append(u_util)

    arr_util = np.asarray(per_user_utility, dtype=np.float64)
    arr_watch = np.asarray(per_user_watch, dtype=np.float64)
    arr_ecpm = np.asarray(per_user_ecpm, dtype=np.float64)
    arr_hate = np.asarray(per_user_hate, dtype=np.float64)
    arr_ad = np.asarray(per_user_ad_ratio, dtype=np.float64)

    mean_util = float(arr_util.mean())
    mean_watch = float(arr_watch.mean())
    mean_ecpm = float(arr_ecpm.mean())
    mean_hate = float(arr_hate.mean())
    mean_ad = float(arr_ad.mean())

    ad_ratio_ok = bool((ad_min - 1e-9) <= mean_ad <= (ad_max + 1e-9))
    rounded_hate = round(mean_hate, 6)
    if baseline_hate_rate is None:
        hate_delta = None
        hate_rate_ok = True
    else:
        hate_delta = float(rounded_hate - round(float(baseline_hate_rate), 6))
        hate_rate_ok = bool(hate_delta <= max_hate_delta + 1e-6)

    all_passed = bool(ad_ratio_ok and hate_rate_ok)

    return {
        "simulated_ab": {
            "composite_utility": round(mean_util, 6),
            "sim_watch_time": round(mean_watch, 6),
            "sim_ecpm": round(mean_ecpm, 6),
            "hate_rate": round(mean_hate, 6),
            "ad_ratio": round(mean_ad, 6),
            "ci_95": {
                "composite_utility": list(_bootstrap_ci(arr_util, n_boot, seed)),
                "sim_watch_time": list(_bootstrap_ci(arr_watch, n_boot, seed + 1)),
                "sim_ecpm": list(_bootstrap_ci(arr_ecpm, n_boot, seed + 2)),
                "hate_rate": list(_bootstrap_ci(arr_hate, n_boot, seed + 3)),
                "ad_ratio": list(_bootstrap_ci(arr_ad, n_boot, seed + 4)),
            },
        },
        "guardrails": {
            "ad_ratio_ok": ad_ratio_ok,
            "hate_rate_ok": hate_rate_ok,
            "all_passed": all_passed,
            "ad_ratio_bounds": [ad_min, ad_max],
            "baseline_hate_rate": (
                round(float(baseline_hate_rate), 6) if baseline_hate_rate is not None else None
            ),
            "hate_rate_delta": (
                round(float(hate_delta), 6) if hate_delta is not None else None
            ),
        },
    }
