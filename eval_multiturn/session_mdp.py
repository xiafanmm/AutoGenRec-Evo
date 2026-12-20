"""Pillar C: 5-Turn Session MDP wrapping frozen eval_locked simulator (strictly read-only).

Models cross-turn ad fatigue accumulation, negative-feedback memory, repeat-item decay,
interest drift via top-clicked items appended to history, probabilistic mid-session exit,
discounted Long-Term Value (LTV), 5-turn retention, and expected session length.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from models.utils import amp_autocast_context


@dataclass(frozen=True)
class SessionSpec:
    """Frozen, hash-verifiable 5-Turn Session MDP specification."""

    num_turns: int = 5
    gamma: float = 0.90
    fatigue_decay: float = 0.75
    hate_decay: float = 0.70
    cross_turn_fatigue_beta: float = 0.12
    repeat_item_decay: float = 0.30
    exit_bias: float = -1.80
    exit_fatigue_w: float = 0.55
    exit_hate_w: float = 18.0
    exit_watch_w: float = 0.006
    top_click_drift_k: int = 2
    ad_ratio_min: float = 0.10
    ad_ratio_max: float = 0.20

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def sha256_hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


@dataclass
class SessionState:
    """Mutable per-user state across turns t = 0 .. T-1."""

    user_id: int
    turn: int
    history_tokens: List[int]
    fatigue: float = 0.0
    hate_memory: float = 0.0
    alive_prob: float = 1.0
    visited_items: Set[int] = field(default_factory=set)
    total_ads: int = 0
    total_slots: int = 0

    def feature_vector(self, num_turns: int = 5) -> List[float]:
        avg_ad = self.total_ads / float(max(1, self.total_slots))
        return [
            self.fatigue / 5.0,
            self.hate_memory * 10.0,
            float(self.turn) / float(max(1, num_turns)),
            avg_ad,
        ]


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-clipped))


class MultiTurnSessionEnv:
    """Read-only 5-Turn Session MDP over any frozen simulator (PLE or Blind Judge B)."""

    def __init__(
        self,
        simulator: torch.nn.Module,
        user_features: np.ndarray,
        item_features: np.ndarray,
        item_is_ad: np.ndarray,
        sim_cfg: Dict[str, Any],
        sid_items: Optional[Dict[str, Dict[str, Any]]] = None,
        spec: Optional[SessionSpec] = None,
        device: Optional[torch.device] = None,
        max_history_tokens: int = 128,
        sim_batch_size: int = 8192,
    ) -> None:
        self.simulator = simulator.eval()
        self.user_features = np.ascontiguousarray(user_features, dtype=np.float32)
        self.item_features = np.ascontiguousarray(item_features, dtype=np.float32)
        self.item_is_ad = np.ascontiguousarray(item_is_ad, dtype=np.int64)
        self.sid_items = sid_items or {}
        self.spec = spec or SessionSpec()
        self.device = device or next(simulator.parameters()).device
        self.max_history_tokens = max(16, int(max_history_tokens))
        self.sim_batch_size = max(64, int(sim_batch_size))

        self.fatigue_alpha = float(sim_cfg.get("fatigue_alpha", 0.15))
        self.consec_penalty = float(sim_cfg.get("consecutive_ad_penalty", 0.20))
        uw = sim_cfg.get("utility_weights", {})
        self.w_watch = float(uw.get("watch_time", 1.0))
        self.w_ecpm = float(uw.get("ecpm", 0.8))
        self.w_hate = float(uw.get("hate_penalty", 4.0))

    def reset_batch(
        self, user_ids: Sequence[int], init_histories: Mapping[int, Sequence[int]], bos_token_id: int = 1
    ) -> List[SessionState]:
        return [
            SessionState(
                user_id=int(uid),
                turn=0,
                history_tokens=list(init_histories.get(int(uid), [bos_token_id]))[-self.max_history_tokens :],
            )
            for uid in user_ids
        ]

    @torch.no_grad()
    def _run_sim_batched(
        self, x_np: np.ndarray, ad_np: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = x_np.shape[0]
        if n == 0:
            z = np.zeros(0, dtype=np.float32)
            return z, z, z, z
        use_cuda = self.device.type == "cuda"
        clicks, plays, hates, ecpms = [], [], [], []
        for s0 in range(0, n, self.sim_batch_size):
            s1 = min(s0 + self.sim_batch_size, n)
            xt = torch.from_numpy(x_np[s0:s1]).to(self.device, non_blocking=use_cuda)
            adt = torch.from_numpy(ad_np[s0:s1]).to(self.device, non_blocking=use_cuda)
            with amp_autocast_context(self.device):
                out = self.simulator(xt, adt)
            clicks.append(out["click_prob"].float().cpu().numpy())
            plays.append(out["play_time"].float().cpu().numpy())
            hates.append(out["hate_prob"].float().cpu().numpy())
            ecpms.append(out["ecpm_proxy"].float().cpu().numpy())
        return (
            np.concatenate(clicks, axis=0),
            np.concatenate(plays, axis=0),
            np.concatenate(hates, axis=0),
            np.concatenate(ecpms, axis=0),
        )

    @torch.no_grad()
    def step_batch(
        self, states: Sequence[SessionState], slates: Sequence[Sequence[int]]
    ) -> Tuple[List[SessionState], Dict[str, np.ndarray]]:
        """Advance a batch of user sessions by 1 turn with cross-turn fatigue, repeat decay & exit."""
        bsz = len(states)
        if bsz == 0:
            return [], {}
        k_len = len(slates[0])
        slates_arr = np.asarray(slates, dtype=np.int64)
        uids_arr = np.asarray([s.user_id for s in states], dtype=np.int64)
        is_ad_2d = self.item_is_ad[slates_arr].astype(np.float32)

        ads_so_far_2d = np.cumsum(is_ad_2d, axis=1) - is_ad_2d
        prev_ad_2d = np.zeros_like(is_ad_2d, dtype=np.float32)
        if k_len > 1:
            prev_ad_2d[:, 1:] = is_ad_2d[:, :-1]
        consec_2d = ((is_ad_2d == 1.0) & (prev_ad_2d == 1.0)).astype(np.float32)
        pos_arr = np.arange(k_len, dtype=np.float32)
        dens_2d = ads_so_far_2d / np.maximum(1.0, pos_arr)[None, :]
        pos_norm_2d = np.broadcast_to((pos_arr / max(1, k_len - 1))[None, :], (bsz, k_len))

        # Repeat-item decay mask (0.3x for items already exposed in earlier turns of this session)
        rep_mult_2d = np.ones((bsz, k_len), dtype=np.float32)
        prev_fatigue = np.asarray([s.fatigue for s in states], dtype=np.float32)
        prev_hate = np.asarray([s.hate_memory for s in states], dtype=np.float32)
        alive_before = np.asarray([s.alive_prob for s in states], dtype=np.float64)
        for i, st in enumerate(states):
            if st.visited_items:
                for j in range(k_len):
                    if int(slates_arr[i, j]) in st.visited_items:
                        rep_mult_2d[i, j] = float(self.spec.repeat_item_decay)

        x_np = np.concatenate(
            [
                np.repeat(self.user_features[uids_arr], k_len, axis=0),
                self.item_features[slates_arr.reshape(-1)],
                np.stack([is_ad_2d, pos_norm_2d, dens_2d, prev_ad_2d], axis=-1).reshape(-1, 4),
            ],
            axis=1,
        ).astype(np.float32, copy=False)
        ad_np = is_ad_2d.reshape(-1)
        base_click, base_play, base_hate, base_ecpm = self._run_sim_batched(x_np, ad_np)

        f_prev_flat = np.repeat(prev_fatigue, k_len)
        fatigue = np.exp(
            -self.fatigue_alpha * ads_so_far_2d.reshape(-1)
            - float(self.spec.cross_turn_fatigue_beta) * f_prev_flat
            - self.consec_penalty * consec_2d.reshape(-1)
        )
        rep_flat = rep_mult_2d.reshape(-1)
        eff_click = np.clip(base_click * fatigue * rep_flat, 0.0, 1.0).reshape(bsz, k_len)
        eff_play = (base_play * fatigue * rep_flat).reshape(bsz, k_len)
        eff_hate = np.clip(
            base_hate + 0.08 * dens_2d.reshape(-1) * ad_np + 0.12 * consec_2d.reshape(-1), 0.0, 1.0
        ).reshape(bsz, k_len)
        eff_ecpm = (base_ecpm * eff_click.reshape(-1) * ad_np).reshape(bsz, k_len)

        watch_t = eff_play.sum(axis=1, dtype=np.float64)
        ecpm_t = eff_ecpm.sum(axis=1, dtype=np.float64)
        hate_t = eff_hate.mean(axis=1, dtype=np.float64)
        n_ads_t = is_ad_2d.sum(axis=1, dtype=np.float64)
        consec_t = consec_2d.sum(axis=1, dtype=np.float64)
        ad_ratio_t = is_ad_2d.mean(axis=1, dtype=np.float64)
        util_t = self.w_watch * (watch_t / 10.0) + self.w_ecpm * ecpm_t - self.w_hate * (hate_t * 10.0)

        f_next = float(self.spec.fatigue_decay) * prev_fatigue.astype(np.float64) + n_ads_t + 0.5 * consec_t
        d_next = float(self.spec.hate_decay) * prev_hate.astype(np.float64) + hate_t
        exit_logit = (
            float(self.spec.exit_bias)
            + float(self.spec.exit_fatigue_w) * f_next
            + float(self.spec.exit_hate_w) * d_next
            - float(self.spec.exit_watch_w) * watch_t
        )
        p_exit = _sigmoid_np(exit_logit)
        alive_after = alive_before * (1.0 - p_exit)

        next_states: List[SessionState] = []
        top_drift = max(0, int(self.spec.top_click_drift_k))
        for i, st in enumerate(states):
            new_hist = list(st.history_tokens)
            if top_drift > 0 and self.sid_items:
                top_pos = np.argsort(-eff_click[i])[:top_drift]
                for p in top_pos:
                    iid = int(slates_arr[i, int(p)])
                    rec = self.sid_items.get(str(iid))
                    if rec is not None:
                        new_hist.extend(int(t) for t in rec["token_ids"])
                new_hist = new_hist[-self.max_history_tokens :]
            new_visited = set(st.visited_items)
            new_visited.update(int(x) for x in slates_arr[i].tolist())
            next_states.append(
                SessionState(
                    user_id=st.user_id,
                    turn=st.turn + 1,
                    history_tokens=new_hist,
                    fatigue=float(f_next[i]),
                    hate_memory=float(d_next[i]),
                    alive_prob=float(alive_after[i]),
                    visited_items=new_visited,
                    total_ads=st.total_ads + int(round(float(n_ads_t[i]))),
                    total_slots=st.total_slots + k_len,
                )
            )

        info = {
            "utility": util_t,
            "watch_time": watch_t,
            "ecpm": ecpm_t,
            "hate_rate": hate_t,
            "ad_ratio": ad_ratio_t,
            "n_ads": n_ads_t,
            "consec_ads": consec_t,
            "p_exit": p_exit,
            "alive_before": alive_before,
            "alive_after": alive_after,
            "fatigue_next": f_next,
            "hate_mem_next": d_next,
        }
        return next_states, info

    @torch.no_grad()
    def evaluate_policy_fn(
        self,
        user_ids: Sequence[int],
        init_histories: Mapping[int, Sequence[int]],
        policy_fn: Callable[[List[SessionState], int], List[List[int]]],
        bos_token_id: int = 1,
    ) -> Dict[str, Any]:
        """Run a complete T-turn session and compute LTV, retention_5turn, avg_session_len & guardrails."""
        states = self.reset_batch(user_ids, init_histories, bos_token_id=bos_token_id)
        n_users = len(states)
        if n_users == 0:
            raise ValueError("No users provided to MultiTurnSessionEnv.evaluate_policy_fn")

        ltv = np.zeros(n_users, dtype=np.float64)
        exp_len = np.zeros(n_users, dtype=np.float64)
        total_hate = np.zeros(n_users, dtype=np.float64)
        per_turn: List[Dict[str, float]] = []
        ret_last_turn = np.ones(n_users, dtype=np.float64)

        for t in range(int(self.spec.num_turns)):
            slates = policy_fn(states, t)
            states, info = self.step_batch(states, slates)
            disc = float(self.spec.gamma) ** t
            alive_t = info["alive_before"]
            ltv += disc * alive_t * info["utility"]
            exp_len += alive_t
            total_hate += info["hate_rate"]
            if t == int(self.spec.num_turns) - 1:
                ret_last_turn = alive_t
            per_turn.append(
                {
                    "turn": int(t),
                    "alive_prob": round(float(alive_t.mean()), 6),
                    "utility": round(float(info["utility"].mean()), 6),
                    "watch_time": round(float(info["watch_time"].mean()), 6),
                    "ecpm": round(float(info["ecpm"].mean()), 6),
                    "hate_rate": round(float(info["hate_rate"].mean()), 6),
                    "ad_ratio": round(float(info["ad_ratio"].mean()), 6),
                    "p_exit": round(float(info["p_exit"].mean()), 6),
                }
            )

        session_ad_ratio = float(
            np.mean([st.total_ads / float(max(1, st.total_slots)) for st in states], dtype=np.float64)
        )
        mean_hate = float((total_hate / float(max(1, self.spec.num_turns))).mean())
        ad_ok = bool(
            (self.spec.ad_ratio_min - 1e-6) <= session_ad_ratio <= (self.spec.ad_ratio_max + 1e-6)
        )
        return {
            "num_users": n_users,
            "num_turns": int(self.spec.num_turns),
            "gamma": float(self.spec.gamma),
            "spec_sha256": self.spec.sha256_hash(),
            "ltv": round(float(ltv.mean()), 6),
            "retention_5turn": round(float(ret_last_turn.mean()), 6),
            "final_survival_prob": round(float(np.mean([st.alive_prob for st in states])), 6),
            "avg_session_len": round(float(exp_len.mean()), 6),
            "session_ad_ratio": round(session_ad_ratio, 6),
            "mean_hate_rate": round(mean_hate, 6),
            "ad_ratio_ok": ad_ok,
            "per_turn": per_turn,
        }
