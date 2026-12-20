"""Read-only distribution-shift wrapper over frozen eval_locked simulator + Head/Mid/Tail metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from eval_locked.user_simulator import MultiTaskPLEUserSimulator
from posttrain.reward import SimulatorRewardScorer


@dataclass(frozen=True)
class ShiftScenarioSpec:
    name: str
    fatigue_alpha_scale: float = 1.0
    consec_penalty_scale: float = 1.0
    hate_multiplier: float = 1.0
    max_hate_rate_delta_override: Optional[float] = None
    head_util_weight: float = 1.0
    mid_util_weight: float = 1.0
    tail_util_weight: float = 1.0


SHIFT_SCENARIOS: Dict[str, ShiftScenarioSpec] = {
    "none": ShiftScenarioSpec(name="none"),
    "fatigue_2x": ShiftScenarioSpec(
        name="fatigue_2x",
        fatigue_alpha_scale=2.0,
        consec_penalty_scale=2.0,
    ),
    "hate_spike_1.5x": ShiftScenarioSpec(
        name="hate_spike_1.5x",
        hate_multiplier=1.5,
        max_hate_rate_delta_override=-0.0002,
    ),
    "longtail_boost": ShiftScenarioSpec(
        name="longtail_boost",
        head_util_weight=0.7,
        mid_util_weight=1.0,
        tail_util_weight=1.6,
    ),
}


def compute_item_exposure_tiers(
    train_df: pd.DataFrame,
    num_items: int,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """Assign each item_id to Head (0: Top 20%), Mid (1: 20%-60%), or Tail (2: Bottom 40%) by train exposure."""
    counts = np.zeros(int(num_items), dtype=np.int64)
    if len(train_df) > 0 and "item_id" in train_df.columns:
        vc = train_df["item_id"].value_counts()
        for iid, cnt in vc.items():
            idx = int(iid)
            if 0 <= idx < num_items:
                counts[idx] = int(cnt)

    # Deterministic descending exposure order (tie-broken by item_id ascending)
    order = np.lexsort((np.arange(num_items, dtype=np.int64), -counts))
    tiers = np.full(int(num_items), 2, dtype=np.int64)
    n_head = max(1, int(round(0.20 * num_items)))
    n_mid_end = max(n_head + 1, int(round(0.60 * num_items)))
    tiers[order[:n_head]] = 0
    tiers[order[n_head:min(num_items, n_mid_end)]] = 1
    tiers[order[min(num_items, n_mid_end):]] = 2

    summary = {
        "head_count": int((tiers == 0).sum()),
        "mid_count": int((tiers == 1).sum()),
        "tail_count": int((tiers == 2).sum()),
    }
    return tiers, summary


def _tier_weights_array(spec: ShiftScenarioSpec, item_tiers: Optional[np.ndarray], num_items: int) -> np.ndarray:
    if item_tiers is None:
        return np.ones(num_items, dtype=np.float32)
    lut = np.array(
        [spec.head_util_weight, spec.mid_util_weight, spec.tail_util_weight],
        dtype=np.float32,
    )
    return lut[item_tiers]


def compute_tiered_metrics(
    slates: Sequence[Sequence[int]],
    item_utils: np.ndarray,
    item_plays: np.ndarray,
    item_hates: np.ndarray,
    item_tiers: np.ndarray,
) -> Dict[str, Any]:
    """Compute Head / Mid / Tail stratified Utility, WatchTime, HateRate, exposure share, and Tail-Coverage@K."""
    flat_items = np.asarray(slates, dtype=np.int64).reshape(-1)
    flat_u = item_utils.reshape(-1)
    flat_p = item_plays.reshape(-1)
    flat_h = item_hates.reshape(-1)
    flat_t = item_tiers[flat_items]

    total_slots = max(1, len(flat_items))
    out: Dict[str, Any] = {}
    for tid, name in ((0, "head"), (1, "mid"), (2, "tail")):
        mask = flat_t == tid
        cnt = int(mask.sum())
        tier_catalog = max(1, int((item_tiers == tid).sum()))
        uniq = int(len(np.unique(flat_items[mask]))) if cnt > 0 else 0
        out[name] = {
            "exposure_count": cnt,
            "exposure_share": round(float(cnt / total_slots), 6),
            "mean_utility": round(float(flat_u[mask].mean()), 6) if cnt > 0 else 0.0,
            "mean_watch_time": round(float(flat_p[mask].mean()), 6) if cnt > 0 else 0.0,
            "mean_hate_rate": round(float(flat_h[mask].mean()), 6) if cnt > 0 else 0.0,
            "unique_items": uniq,
            "catalog_coverage": round(float(uniq / tier_catalog), 6),
        }
    out["tail_coverage_at_k"] = out["tail"]["catalog_coverage"]
    return out


class ShiftedRewardScorer(SimulatorRewardScorer):
    """Shifted-environment reward scorer wrapping frozen eval_locked simulator for online recovery."""

    def __init__(
        self,
        simulator: MultiTaskPLEUserSimulator,
        user_features: np.ndarray,
        item_features: np.ndarray,
        item_is_ad: np.ndarray,
        sim_cfg: Dict[str, Any],
        scenario: str = "none",
        item_tiers: Optional[np.ndarray] = None,
        reward_weights: Optional[Dict[str, float]] = None,
        device: Optional[torch.device] = None,
        sim_batch_size: int = 8192,
    ) -> None:
        if scenario not in SHIFT_SCENARIOS:
            raise ValueError(f"Unknown shift scenario={scenario!r}; expected one of {tuple(SHIFT_SCENARIOS)}")
        super().__init__(
            simulator=simulator,
            user_features=user_features,
            item_features=item_features,
            item_is_ad=item_is_ad,
            sim_cfg=sim_cfg,
            reward_weights=reward_weights,
            device=device,
            sim_batch_size=sim_batch_size,
        )
        self.scenario_spec = SHIFT_SCENARIOS[scenario]
        self.fatigue_alpha *= self.scenario_spec.fatigue_alpha_scale
        self.consec_penalty *= self.scenario_spec.consec_penalty_scale
        self.item_tiers = item_tiers
        self.item_util_weights = _tier_weights_array(self.scenario_spec, item_tiers, len(item_is_ad))

    @torch.no_grad()
    def score_slates_detailed(
        self, user_ids: Sequence[int], slates: Sequence[Sequence[int]]
    ) -> Dict[str, np.ndarray]:
        """Return detailed (G, K) arrays under the configured distribution shift."""
        g_size = len(slates)
        k_len = len(slates[0]) if g_size > 0 else 0
        if g_size == 0 or k_len == 0:
            empty = np.zeros((g_size, k_len), dtype=np.float32)
            return {"item_util": empty, "eff_play": empty, "eff_ecpm": empty, "eff_hate": empty, "is_ad": empty}

        slates_arr = np.asarray(slates, dtype=np.int64)
        u_ids_arr = np.asarray(user_ids, dtype=np.int64)
        is_ad_2d = self.item_is_ad[slates_arr]
        ads_so_far_2d = (np.cumsum(is_ad_2d, axis=1) - is_ad_2d).astype(np.float32)
        prev_ad_2d = np.zeros_like(is_ad_2d, dtype=np.float32)
        if k_len > 1:
            prev_ad_2d[:, 1:] = is_ad_2d[:, :-1]
        is_ad_f = is_ad_2d.astype(np.float32)
        consec_2d = ((is_ad_2d == 1) & (prev_ad_2d == 1.0)).astype(np.float32)

        pos_arr = np.arange(k_len, dtype=np.float32)
        dens_2d = ads_so_far_2d / np.maximum(1.0, pos_arr)[None, :]
        pos_norm_2d = np.broadcast_to((pos_arr / max(1, k_len - 1))[None, :], (g_size, k_len))

        x_np = np.concatenate(
            [
                np.repeat(self.user_features[u_ids_arr], k_len, axis=0),
                self.item_features[slates_arr.reshape(-1)],
                np.stack([is_ad_f, pos_norm_2d, dens_2d, prev_ad_2d], axis=-1).reshape(-1, 4),
            ],
            axis=1,
        ).astype(np.float32, copy=False)
        ad_np = is_ad_f.reshape(-1)

        base_click, base_play, base_hate, base_ecpm = self._run_simulator_batched(x_np, ad_np)
        fatigue = np.exp(-self.fatigue_alpha * ads_so_far_2d.reshape(-1) - self.consec_penalty * consec_2d.reshape(-1))
        eff_click = np.clip(base_click * fatigue, 0.0, 1.0)
        eff_play = base_play * fatigue
        raw_hate = np.clip(
            base_hate + 0.08 * dens_2d.reshape(-1) * ad_np + 0.12 * consec_2d.reshape(-1), 0.0, 1.0
        )
        eff_hate = np.clip(self.scenario_spec.hate_multiplier * raw_hate, 0.0, 1.0)
        eff_ecpm = base_ecpm * eff_click * ad_np

        tier_w = self.item_util_weights[slates_arr.reshape(-1)]
        u_ad_ratios = is_ad_2d.mean(axis=1, dtype=np.float64)
        ad_viol = np.repeat(
            (np.maximum(0.0, self.ad_min - u_ad_ratios) + np.maximum(0.0, u_ad_ratios - self.ad_max)).astype(np.float32),
            k_len,
        )
        item_util = (
            tier_w * (self.w_watch * (eff_play / 10.0) + self.w_ecpm * eff_ecpm)
            - self.w_hate * (eff_hate * (10.0 / float(k_len)))
            - self.w_ad_pen * ad_viol * (10.0 / float(k_len))
        )
        return {
            "item_util": item_util.reshape(g_size, k_len).astype(np.float32),
            "eff_play": eff_play.reshape(g_size, k_len).astype(np.float32),
            "eff_ecpm": eff_ecpm.reshape(g_size, k_len).astype(np.float32),
            "eff_hate": eff_hate.reshape(g_size, k_len).astype(np.float32),
            "is_ad": is_ad_f.astype(np.float32),
        }

    @torch.no_grad()
    def score_slates_per_item(
        self, user_ids: Sequence[int], slates: Sequence[Sequence[int]]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        det = self.score_slates_detailed(user_ids, slates)
        return det["item_util"], det["eff_hate"], det["is_ad"]


@torch.no_grad()
def run_shifted_ab(
    simulator: MultiTaskPLEUserSimulator,
    recommendations: Mapping[int, Sequence[int]],
    user_features: np.ndarray,
    item_features: np.ndarray,
    item_is_ad: np.ndarray,
    sim_cfg: Dict[str, Any],
    device: torch.device,
    scenario: str = "none",
    item_tiers: Optional[np.ndarray] = None,
    baseline_hate_rate: Optional[float] = None,
) -> Dict[str, Any]:
    """Evaluate recommendations under a deterministic distribution shift + Head/Mid/Tail tiered metrics."""
    user_ids = sorted(uid for uid, sl in recommendations.items() if len(sl) > 0)
    if not user_ids:
        raise ValueError("No non-empty recommendations provided to run_shifted_ab.")
    slates = [list(recommendations[uid]) for uid in user_ids]

    scorer = ShiftedRewardScorer(
        simulator=simulator,
        user_features=user_features,
        item_features=item_features,
        item_is_ad=item_is_ad,
        sim_cfg=sim_cfg,
        scenario=scenario,
        item_tiers=item_tiers,
        reward_weights={**sim_cfg.get("utility_weights", {}), "ad_ratio_penalty": 0.0},
        device=device,
    )
    det = scorer.score_slates_detailed(user_ids, slates)
    spec = scorer.scenario_spec

    mean_util = float(det["item_util"].sum(axis=1, dtype=np.float64).mean(dtype=np.float64))
    mean_watch = float(det["eff_play"].sum(axis=1, dtype=np.float64).mean(dtype=np.float64))
    mean_ecpm = float(det["eff_ecpm"].sum(axis=1, dtype=np.float64).mean(dtype=np.float64))
    mean_hate = float(det["eff_hate"].mean(axis=1, dtype=np.float64).mean(dtype=np.float64))
    mean_ad = float(det["is_ad"].mean(axis=1, dtype=np.float64).mean(dtype=np.float64))

    g_cfg = sim_cfg.get("guardrails", {})
    ad_min = float(g_cfg.get("ad_ratio_min", 0.10))
    ad_max = float(g_cfg.get("ad_ratio_max", 0.20))
    max_hate_delta = (
        float(spec.max_hate_rate_delta_override)
        if spec.max_hate_rate_delta_override is not None
        else float(g_cfg.get("max_hate_rate_delta", 0.0))
    )
    ad_ok = bool((ad_min - 1e-6) <= mean_ad <= (ad_max + 1e-6))
    if baseline_hate_rate is None:
        hate_delta, hate_ok = None, True
    else:
        hate_delta = round(mean_hate, 6) - round(float(baseline_hate_rate), 6)
        hate_ok = bool(hate_delta <= max_hate_delta + 1e-6)

    tiers = item_tiers if item_tiers is not None else np.zeros(len(item_is_ad), dtype=np.int64)
    tiered = compute_tiered_metrics(slates, det["item_util"], det["eff_play"], det["eff_hate"], tiers)
    return {
        "scenario": scenario,
        "simulated_ab": {
            "composite_utility": round(mean_util, 6),
            "sim_watch_time": round(mean_watch, 6),
            "sim_ecpm": round(mean_ecpm, 6),
            "hate_rate": round(mean_hate, 6),
            "ad_ratio": round(mean_ad, 6),
        },
        "guardrails": {
            "ad_ratio_ok": ad_ok,
            "hate_rate_ok": hate_ok,
            "all_passed": bool(ad_ok and hate_ok),
            "ad_ratio_bounds": [ad_min, ad_max],
            "max_hate_rate_delta": max_hate_delta,
            "baseline_hate_rate": round(float(baseline_hate_rate), 6) if baseline_hate_rate is not None else None,
            "hate_rate_delta": round(float(hate_delta), 6) if hate_delta is not None else None,
        },
        "tiered_metrics": tiered,
    }
