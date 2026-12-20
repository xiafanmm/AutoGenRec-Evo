"""Pillar C: Horizon-Aware Multi-Turn GRPO & Session-State Quota Adapter."""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from eval_multiturn.session_mdp import MultiTurnSessionEnv, SessionState
from models.genrec.trie import (
    SemanticIDTrie,
    _decode_branch_batched_users,
    _interleave_mix_slate,
)
from models.rqvae.train_rqvae import AD_TOKEN_ID, BOS_TOKEN_ID, ORG_TOKEN_ID
from models.utils import amp_autocast_context, build_adamw, configure_cuda_perf
from posttrain.reward import (
    _sample_branch_batched_users,
    compute_multi_user_slate_logprobs,
    slate_to_token_ids,
)

QUOTA_ACTIONS: Tuple[int, int, int] = (0, 1, 2)


def feasible_quota_mask(
    state: SessionState,
    num_turns: int,
    top_k: int,
    ad_ratio_min: float = 0.10,
    ad_ratio_max: float = 0.20,
) -> List[bool]:
    """Return length-3 feasibility mask over target_ad_slots in {0, 1, 2} preserving session ad_ratio."""
    total_session_slots = int(num_turns) * int(top_k)
    min_total_ads = int(math.ceil(float(ad_ratio_min) * total_session_slots - 1e-9))
    max_total_ads = int(math.floor(float(ad_ratio_max) * total_session_slots + 1e-9))
    rem_future = max(0, int(num_turns) - 1 - int(state.turn))
    max_future_ads = 2 * rem_future

    mask: List[bool] = []
    for a in QUOTA_ACTIONS:
        lo_reachable = state.total_ads + a <= max_total_ads
        hi_reachable = state.total_ads + a + max_future_ads >= min_total_ads
        mask.append(bool(lo_reachable and hi_reachable))
    if not any(mask):
        return [False, True, False]
    return mask


class HorizonSessionAdapter(nn.Module):
    """Lightweight session-state adapter with zero-init bias + state-conditioned ad-quota head."""

    def __init__(self, state_dim: int = 4, d_model: int = 64, hidden_dim: int = 32) -> None:
        super().__init__()
        self.state_dim = int(state_dim)
        self.d_model = int(d_model)
        self.state_bias_proj = nn.Linear(self.state_dim, self.d_model)
        nn.init.zeros_(self.state_bias_proj.weight)
        nn.init.zeros_(self.state_bias_proj.bias)
        self.quota_head = nn.Sequential(
            nn.Linear(self.state_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, len(QUOTA_ACTIONS)),
        )

    def quota_logits(self, state_vecs: torch.Tensor) -> torch.Tensor:
        return self.quota_head(state_vecs)


def _rank_non_repeating(
    cands: List[Tuple[int, float]], visited: set[int], repeat_penalty: float = 5.0
) -> List[Tuple[int, float]]:
    if not visited or not cands:
        return cands
    return sorted(
        cands,
        key=lambda p: float(p[1]) - (float(repeat_penalty) if int(p[0]) in visited else 0.0),
        reverse=True,
    )


@torch.no_grad()
def decode_horizon_turn(
    policy: torch.nn.Module,
    adapter: HorizonSessionAdapter,
    states: Sequence[SessionState],
    trie: SemanticIDTrie,
    tokens_per_item: int,
    top_k: int,
    beam_size: int,
    num_turns: int,
    ad_ratio_bounds: Tuple[float, float],
    device: torch.device,
    temperature: float = 1.0,
    ad_slot_strategy: str = "fatigue_aware",
    user_features: Optional[np.ndarray] = None,
    stochastic: bool = False,
    avoid_repeats: bool = True,
    prefill_batch_size: int = 64,
) -> Tuple[List[List[int]], List[int], torch.Tensor]:
    """Decode one session turn across a batch of states, returning (slates, quota_actions, quota_logps)."""
    policy.eval()
    adapter.eval()
    n = len(states)
    if n == 0:
        return [], [], torch.zeros(0, device=device)

    state_vecs_np = np.asarray([s.feature_vector(num_turns=num_turns) for s in states], dtype=np.float32)
    mask_np = np.asarray(
        [feasible_quota_mask(s, num_turns, top_k, ad_ratio_bounds[0], ad_ratio_bounds[1]) for s in states],
        dtype=bool,
    )
    sv_t = torch.from_numpy(state_vecs_np).to(device)
    mask_t = torch.from_numpy(mask_np).to(device)
    q_logits = adapter.quota_logits(sv_t).masked_fill(~mask_t, float("-inf"))
    q_lps = F.log_softmax(q_logits, dim=-1)
    if stochastic:
        q_probs = torch.exp(q_lps)
        act_idx = torch.multinomial(q_probs, num_samples=1).squeeze(-1)
    else:
        act_idx = torch.argmax(q_logits, dim=-1)
    chosen_q_lp = q_lps.gather(1, act_idx.unsqueeze(1)).squeeze(1)
    actions = [int(QUOTA_ACTIONS[int(a)]) for a in act_idx.cpu().tolist()]

    max_ctx = max(1, int(policy.max_seq_len) - int(tokens_per_item))
    uf_dim = int(getattr(policy, "user_feat_dim", 0))
    use_uf = user_features is not None and uf_dim > 0
    org_beam = max(int(beam_size), int(top_k) + (12 if avoid_repeats else 0))
    ad_beam = max(int(beam_size), 6)

    # Group by clipped context length for padding-free exact batched KV prefill
    by_len: Dict[int, List[Tuple[int, List[int]]]] = {}
    for idx, st in enumerate(states):
        clipped = st.history_tokens[-max_ctx:] if st.history_tokens else [BOS_TOKEN_ID]
        by_len.setdefault(len(clipped), []).append((idx, clipped))

    slates_out: List[List[int]] = [[] for _ in range(n)]
    for _slen, entries in by_len.items():
        for start in range(0, len(entries), max(1, int(prefill_batch_size))):
            chunk = entries[start : start + max(1, int(prefill_batch_size))]
            batch_inp = torch.tensor([c for _, c in chunk], dtype=torch.long, device=device)
            with amp_autocast_context(device):
                if use_uf and user_features is not None:
                    uids_c = [states[i].user_id for i, _ in chunk]
                    buf = torch.from_numpy(
                        np.asarray(user_features[uids_c, :uf_dim], dtype=np.float32)
                    ).to(device)
                    _, batch_kvs = policy.forward_with_cache(batch_inp, past_kvs=None, user_features=buf)
                else:
                    _, batch_kvs = policy.forward_with_cache(batch_inp, past_kvs=None)

            if stochastic:
                org_s = _sample_branch_batched_users(
                    policy, batch_kvs, trie, ORG_TOKEN_ID, tokens_per_item, 1, org_beam, temperature, device
                )
                ad_s = _sample_branch_batched_users(
                    policy, batch_kvs, trie, AD_TOKEN_ID, tokens_per_item, 1, ad_beam, temperature, device
                )
                org_batch = [g[0] for g in org_s]
                ad_batch = [g[0] for g in ad_s]
            else:
                org_batch = _decode_branch_batched_users(
                    policy, batch_kvs, trie, ORG_TOKEN_ID, tokens_per_item, org_beam, temperature, device
                )
                ad_batch = _decode_branch_batched_users(
                    policy, batch_kvs, trie, AD_TOKEN_ID, tokens_per_item, ad_beam, temperature, device
                )

            for (orig_idx, _), org_c, ad_c in zip(chunk, org_batch, ad_batch):
                st = states[orig_idx]
                t_ads = actions[orig_idx]
                if avoid_repeats:
                    org_c = _rank_non_repeating(org_c, st.visited_items, repeat_penalty=5.0)
                    ad_c = _rank_non_repeating(ad_c, st.visited_items, repeat_penalty=5.0)
                sl = _interleave_mix_slate(
                    org_cands=org_c,
                    ad_cands=ad_c,
                    top_k=top_k,
                    target_ad_slots=t_ads,
                    ad_slot_min=t_ads,
                    ad_slot_max=t_ads,
                    ad_slot_strategy=ad_slot_strategy,
                )
                slates_out[orig_idx] = sl

    return slates_out, actions, chosen_q_lp


def compute_survival_return_to_go(
    turn_utilities: np.ndarray,
    turn_alive: np.ndarray,
    gamma: float = 0.90,
    retention_bonus_weight: float = 4.0,
) -> np.ndarray:
    """Compute survival-weighted Return-to-Go R_{g,t} of shape (N, T) from (N, T) utilities & alive probs."""
    n, t_len = turn_utilities.shape
    rtg = np.zeros((n, t_len), dtype=np.float32)
    final_alive = turn_alive[:, -1]
    for t in range(t_len):
        denom = np.maximum(turn_alive[:, t], 1e-6)
        acc = np.zeros(n, dtype=np.float64)
        for tau in range(t, t_len):
            acc += (float(gamma) ** (tau - t)) * (turn_alive[:, tau] / denom) * turn_utilities[:, tau]
        acc += float(retention_bonus_weight) * (float(gamma) ** (t_len - 1 - t)) * (final_alive / denom)
        rtg[:, t] = acc.astype(np.float32)
    return rtg


class HorizonAwareGRPOTrainer:
    """Optimizes GenRecDecoder + HorizonSessionAdapter on T-turn discounted LTV & Retention."""

    def __init__(
        self,
        policy: torch.nn.Module,
        env: MultiTurnSessionEnv,
        trie: SemanticIDTrie,
        sid_items: Dict[str, Dict[str, Any]],
        user_histories: Mapping[int, Sequence[int]],
        device: torch.device,
        cfg: Dict[str, Any],
        adapter: Optional[HorizonSessionAdapter] = None,
    ) -> None:
        self.policy = policy.to(device)
        self.ref_policy = copy.deepcopy(policy).to(device).eval()
        for p in self.ref_policy.parameters():
            p.requires_grad_(False)
        self.adapter = (adapter or HorizonSessionAdapter(state_dim=4, d_model=int(policy.d_model))).to(device)
        self.env = env
        self.trie = trie
        self.sid_items = sid_items
        self.user_histories = user_histories
        self.device = device
        self.cfg = cfg

    def make_eval_policy_fn(self) -> Any:
        gcfg = self.cfg["genrec"]
        tokens_per_item = len(next(iter(self.sid_items.values()))["token_ids"]) if self.sid_items else 5
        uf_arr = self.env.user_features if int(getattr(self.policy, "user_feat_dim", 0)) > 0 else None

        def _policy_fn(states: List[SessionState], _turn: int) -> List[List[int]]:
            slates, _, _ = decode_horizon_turn(
                policy=self.policy,
                adapter=self.adapter,
                states=states,
                trie=self.trie,
                tokens_per_item=tokens_per_item,
                top_k=int(gcfg.get("top_k", 10)),
                beam_size=int(gcfg.get("beam_size", 16)),
                num_turns=int(self.env.spec.num_turns),
                ad_ratio_bounds=(self.env.spec.ad_ratio_min, self.env.spec.ad_ratio_max),
                device=self.device,
                temperature=float(gcfg.get("temperature", 1.0)),
                ad_slot_strategy=str(gcfg.get("ad_slot_strategy", "fatigue_aware")),
                user_features=uf_arr,
                stochastic=False,
                avoid_repeats=True,
                prefill_batch_size=int(gcfg.get("eval_batch_size", 64)),
            )
            return slates

        return _policy_fn

    def train(
        self,
        epochs: int = 3,
        group_size: int = 4,
        max_train_users: int = 32,
        lr: float = 3e-4,
        quota_lr: float = 5e-3,
        clip_eps: float = 0.2,
        kl_beta: float = 0.05,
        retention_bonus_weight: float = 6.0,
        sampling_temperature: float = 1.10,
    ) -> Dict[str, Any]:
        configure_cuda_perf(self.device)
        gcfg = self.cfg["genrec"]
        top_k = int(gcfg.get("top_k", 10))
        beam_size = int(gcfg.get("beam_size", 16))
        ad_strat = str(gcfg.get("ad_slot_strategy", "fatigue_aware"))
        tokens_per_item = len(next(iter(self.sid_items.values()))["token_ids"]) if self.sid_items else 5
        t_len = int(self.env.spec.num_turns)
        g_size = max(2, int(group_size))
        train_users = sorted(int(u) for u in self.user_histories.keys())[: max(1, int(max_train_users))]
        uf_arr = self.env.user_features if int(getattr(self.policy, "user_feat_dim", 0)) > 0 else None

        opt = build_adamw(
            [
                {"params": list(self.policy.parameters()), "lr": float(lr)},
                {"params": list(self.adapter.parameters()), "lr": float(quota_lr)},
            ],
            lr=float(lr),
            weight_decay=0.01,
            device=self.device,
        )

        last_stats: Dict[str, Any] = {}
        for _ep in range(max(1, int(epochs))):
            # Expand each user into G parallel session rollouts
            exp_uids = [uid for uid in train_users for _ in range(g_size)]
            states = self.env.reset_batch(exp_uids, self.user_histories, bos_token_id=BOS_TOKEN_ID)
            n_roll = len(states)

            traj_ctxs: List[List[List[int]]] = []
            traj_slates: List[List[List[int]]] = []
            traj_sv: List[np.ndarray] = []
            traj_masks: List[np.ndarray] = []
            traj_acts: List[np.ndarray] = []
            traj_old_qlp: List[torch.Tensor] = []
            turn_utils = np.zeros((n_roll, t_len), dtype=np.float64)
            turn_alive = np.zeros((n_roll, t_len), dtype=np.float64)
            turn_ad_ratios = np.zeros((n_roll, t_len), dtype=np.float64)

            for t in range(t_len):
                sv_np = np.asarray([s.feature_vector(t_len) for s in states], dtype=np.float32)
                mk_np = np.asarray(
                    [
                        feasible_quota_mask(
                            s, t_len, top_k, self.env.spec.ad_ratio_min, self.env.spec.ad_ratio_max
                        )
                        for s in states
                    ],
                    dtype=bool,
                )
                slates_t, acts_t, old_qlp = decode_horizon_turn(
                    policy=self.policy, adapter=self.adapter, states=states, trie=self.trie,
                    tokens_per_item=tokens_per_item, top_k=top_k, beam_size=beam_size,
                    num_turns=t_len, ad_ratio_bounds=(self.env.spec.ad_ratio_min, self.env.spec.ad_ratio_max),
                    device=self.device, temperature=sampling_temperature, ad_slot_strategy=ad_strat,
                    user_features=uf_arr, stochastic=True, avoid_repeats=True,
                )
                traj_ctxs.append([list(s.history_tokens) for s in states])
                traj_slates.append(slates_t)
                traj_sv.append(sv_np)
                traj_masks.append(mk_np)
                traj_acts.append(np.asarray(acts_t, dtype=np.int64))
                traj_old_qlp.append(old_qlp.detach())

                states, info = self.env.step_batch(states, slates_t)
                turn_utils[:, t] = info["utility"]
                turn_alive[:, t] = info["alive_before"]
                turn_ad_ratios[:, t] = info["ad_ratio"]

            rtg = compute_survival_return_to_go(
                turn_utils, turn_alive, gamma=self.env.spec.gamma, retention_bonus_weight=retention_bonus_weight
            )
            # Group-relative normalization per (user, turn) across G trajectories
            n_u = len(train_users)
            rtg_3d = rtg.reshape(n_u, g_size, t_len)
            mean_g = rtg_3d.mean(axis=1, keepdims=True)
            std_g = rtg_3d.std(axis=1, keepdims=True)
            adv_2d = ((rtg_3d - mean_g) / (std_g + 1e-8)).reshape(n_roll, t_len)
            adv_t = torch.from_numpy(adv_2d.astype(np.float32)).to(self.device)

            # Old & ref slate log-probs (detached)
            flat_ctxs = [c for t in range(t_len) for c in traj_ctxs[t]]
            flat_stoks = [[slate_to_token_ids(sl, self.sid_items)] for t in range(t_len) for sl in traj_slates[t]]
            flat_ufs = (
                [uf_arr[uid] for _t in range(t_len) for uid in exp_uids]
                if uf_arr is not None
                else None
            )
            with torch.no_grad(), amp_autocast_context(self.device):
                old_slps = torch.cat(
                    compute_multi_user_slate_logprobs(
                        self.policy, flat_ctxs, flat_stoks, self.device, max_batch_size=128, user_features_list=flat_ufs
                    )
                )
                ref_slps = torch.cat(
                    compute_multi_user_slate_logprobs(
                        self.ref_policy, flat_ctxs, flat_stoks, self.device, max_batch_size=128, user_features_list=flat_ufs
                    )
                )

            self.policy.train()
            self.adapter.train()
            opt.zero_grad(set_to_none=True)
            with amp_autocast_context(self.device):
                new_slps = torch.cat(
                    compute_multi_user_slate_logprobs(
                        self.policy, flat_ctxs, flat_stoks, self.device, max_batch_size=128, user_features_list=flat_ufs
                    )
                )
                adv_flat = adv_t.transpose(0, 1).reshape(-1)  # matches (t, roll) flattening order
                log_ratio = torch.clamp(new_slps - old_slps, min=-10.0, max=10.0)
                ratio = torch.exp(log_ratio)
                pg_slate = -torch.minimum(
                    ratio * adv_flat, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_flat
                ).mean()
                ref_diff = torch.clamp(ref_slps - new_slps, min=-10.0, max=10.0)
                kl = (torch.exp(ref_diff) - ref_diff - 1.0).mean()

                # Quota head PPO-Clip + tiny entropy bonus
                sv_all = torch.from_numpy(np.concatenate(traj_sv, axis=0)).to(self.device)
                mk_all = torch.from_numpy(np.concatenate(traj_masks, axis=0)).to(self.device)
                act_all = torch.from_numpy(np.concatenate(traj_acts, axis=0)).to(self.device)
                old_qlp_all = torch.cat(traj_old_qlp, dim=0).to(self.device)
                q_logits = self.adapter.quota_logits(sv_all).masked_fill(~mk_all, float("-inf"))
                q_lps = F.log_softmax(q_logits, dim=-1)
                new_qlp = q_lps.gather(1, act_all.unsqueeze(1)).squeeze(1)
                q_ratio = torch.exp(torch.clamp(new_qlp - old_qlp_all, min=-10.0, max=10.0))
                pg_quota = -torch.minimum(
                    q_ratio * adv_flat, torch.clamp(q_ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_flat
                ).mean()
                q_probs = torch.exp(q_lps)
                q_ent = -(q_probs * torch.where(mk_all, q_lps, torch.zeros_like(q_lps))).sum(dim=-1).mean()

                total_loss = pg_slate + float(kl_beta) * kl + pg_quota - 0.01 * q_ent

            total_loss.backward()
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(
                    list(self.policy.parameters()) + list(self.adapter.parameters()), 1.0
                ).item()
            )
            opt.step()

            disc = np.array([float(self.env.spec.gamma) ** t for t in range(t_len)], dtype=np.float64)
            mean_ltv = float((turn_alive * turn_utils * disc[None, :]).sum(axis=1).mean())
            last_stats = {
                "loss": round(float(total_loss.detach().item()), 6),
                "pg_slate": round(float(pg_slate.detach().item()), 6),
                "pg_quota": round(float(pg_quota.detach().item()), 6),
                "kl": round(float(kl.detach().item()), 6),
                "grad_norm": round(grad_norm, 6),
                "mean_ltv": round(mean_ltv, 6),
                "mean_ret_5": round(float(turn_alive[:, -1].mean()), 6),
                "mean_session_len": round(float(turn_alive.sum(axis=1).mean()), 6),
            }
        return last_stats
