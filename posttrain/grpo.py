"""GRPO (Group Relative Policy Optimization) post-training without Critic network."""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Tuple

import torch

from models.genrec.trie import SemanticIDTrie
from models.utils import amp_autocast_context, build_adamw, configure_cuda_perf
from posttrain import evolvable_strategy
from posttrain.evolvable_strategy import schedule_kl_beta, transform_advantages
from posttrain.interfaces import PostTrainConfig, PostTrainerInterface
from posttrain.reward import (
    SimulatorRewardScorer,
    compute_multi_user_item_logprobs,
    compute_multi_user_slate_logprobs,
    sample_candidate_slates_batch,
    slate_to_token_ids,
)

VALID_GRPO_CREDIT_MODES = ("slate_level", "item_level")


def _apply_item_advantage_weights(
    adv: torch.Tensor,
    item_hates: torch.Tensor,
    item_is_ad: torch.Tensor,
    hate_multiplier: float,
) -> torch.Tensor:
    fn = getattr(evolvable_strategy, "weight_item_advantages", None)
    if fn is None:
        lam = max(0.0, float(hate_multiplier))
        return adv if lam == 0.0 else adv - lam * (item_hates - item_hates.mean(dim=0, keepdim=True))
    out = fn(adv, item_hates, item_is_ad, hate_multiplier=hate_multiplier)
    if out.shape != adv.shape or not torch.isfinite(out).all():
        raise ValueError("evolvable_strategy.weight_item_advantages returned invalid tensor")
    return out


def _apply_tail_diversity_bonus(
    item_tiers_t: torch.Tensor,
    exposure_counts_t: torch.Tensor,
    tail_lambda: float,
) -> torch.Tensor:
    lam = max(0.0, float(tail_lambda))
    if lam == 0.0:
        return torch.zeros_like(item_tiers_t, dtype=torch.float32)
    fn = getattr(evolvable_strategy, "compute_tail_diversity_bonus", None)
    if fn is None:
        is_tail = (item_tiers_t == 2).to(dtype=torch.float32)
        return lam * is_tail * torch.rsqrt(exposure_counts_t.to(dtype=torch.float32).clamp_min(1.0))
    out = fn(item_tiers_t, exposure_counts_t, tail_lambda=lam)
    if out.shape != item_tiers_t.shape or not torch.isfinite(out).all():
        raise ValueError("evolvable_strategy.compute_tail_diversity_bonus returned invalid tensor")
    return out


class AntiWindupPIDController:
    """Discrete Anti-Windup PID controller for Lagrangian dual guardrail multiplier (#6)."""

    def __init__(
        self,
        kp: float = 5.0,
        ki: float = 1.5,
        kd: float = 2.5,
        init_lam: float = 0.0,
        min_lam: float = 0.0,
        max_lam: float = 20.0,
        integral_min: float = -2.0,
        integral_max: float | None = None,
    ) -> None:
        self.kp = max(0.0, float(kp))
        self.ki = max(0.0, float(ki))
        self.kd = max(0.0, float(kd))
        self.base_lam = max(float(min_lam), min(float(max_lam), float(init_lam)))
        self.min_lam = float(min_lam)
        self.max_lam = float(max_lam)
        self.integral_min = float(integral_min)
        if integral_max is None:
            self.integral_max = self.max_lam / max(self.ki, 1e-6) if self.ki > 0.0 else 0.0
        else:
            self.integral_max = float(integral_max)
        self.integral: float = 0.0
        self.prev_error: float | None = None
        self.lam: float = self.base_lam
        self.steps: int = 0

    def update(self, batch_hate: float, target_hate: float) -> float:
        bh, th = float(batch_hate), float(target_hate)
        if not (math.isfinite(bh) and math.isfinite(th)):
            return self.lam
        err = bh - th
        deriv = 0.0 if self.prev_error is None else (err - self.prev_error)
        cand_int = max(self.integral_min, min(self.integral_max, self.integral + err))
        raw_out = self.base_lam + self.kp * err + self.ki * cand_int + self.kd * deriv

        # Standard conditional integration (Anti-Windup): freeze integrator on same-sign saturation
        # and clamp output directly to the saturated bound so output stays strictly monotonic.
        if raw_out >= self.max_lam:
            if err <= 0.0:
                self.integral = cand_int
            self.lam = self.max_lam
        elif raw_out <= self.min_lam:
            if err >= 0.0:
                self.integral = cand_int
            self.lam = self.min_lam
        else:
            self.integral = cand_int
            self.lam = float(raw_out)

        self.prev_error = err
        self.steps += 1
        return self.lam

    def state_dict(self) -> Dict[str, float | int | None]:
        return {
            "kp": self.kp,
            "ki": self.ki,
            "kd": self.kd,
            "lam": round(self.lam, 6),
            "integral": round(self.integral, 6),
            "prev_error": round(self.prev_error, 6) if self.prev_error is not None else None,
            "steps": self.steps,
        }


def _update_dual_multiplier(
    lam: float, batch_hate: float, target_hate: float, lr: float, max_lam: float
) -> float:
    fn = getattr(evolvable_strategy, "update_hate_multiplier", None)
    if fn is None:
        return max(0.0, min(float(max_lam), float(lam) + float(lr) * (float(batch_hate) - float(target_hate))))
    out = float(fn(lam, batch_hate, target_hate, lr=lr, max_lam=max_lam))
    if not torch.isfinite(torch.tensor(out)) or out < 0.0:
        raise ValueError(f"evolvable_strategy.update_hate_multiplier returned invalid value: {out}")
    return min(float(max_lam), out)


def compute_grpo_loss(
    new_logps: torch.Tensor,
    old_logps: torch.Tensor,
    ref_logps: torch.Tensor,
    rewards: torch.Tensor,
    clip_eps: float = 0.2,
    kl_beta: float = 0.05,
    step: int = 0,
    total_steps: int = 1,
    credit_mode: str = "slate_level",
    item_hates: torch.Tensor | None = None,
    item_is_ad: torch.Tensor | None = None,
    hate_multiplier: float = 0.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute critic-free GRPO loss (slate-level (G,) or item-level (G, K) + PPO-clip + k3 KL)."""
    if credit_mode not in VALID_GRPO_CREDIT_MODES:
        raise ValueError(
            f"Unsupported credit_mode={credit_mode!r}; expected one of {VALID_GRPO_CREDIT_MODES}"
        )
    if credit_mode == "item_level":
        if rewards.ndim != 2 or new_logps.shape != rewards.shape:
            raise ValueError(
                f"item_level credit_mode expects 2D (G, K) tensors, got rewards={tuple(rewards.shape)}, "
                f"new_logps={tuple(new_logps.shape)}"
            )
        # Per-slot group-relative normalization across the G rollouts
        slot_mean = rewards.mean(dim=0, keepdim=True)
        slot_std = rewards.std(dim=0, unbiased=False, keepdim=True)
        raw_adv = (rewards - slot_mean) / (slot_std + 1e-8)
    else:
        raw_adv = (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-8)

    adv = transform_advantages(raw_adv, rewards)
    if adv.shape != raw_adv.shape or not torch.isfinite(adv).all():
        raise ValueError("evolvable_strategy.transform_advantages returned invalid tensor")
    if credit_mode == "item_level" and item_hates is not None and item_is_ad is not None:
        adv = _apply_item_advantage_weights(adv, item_hates, item_is_ad, hate_multiplier=hate_multiplier)
    log_ratio = torch.clamp(new_logps - old_logps, min=-10.0, max=10.0)
    ratio = torch.exp(log_ratio)

    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    pg_loss = -torch.minimum(unclipped, clipped).mean()

    # Non-negative Schulman k3 KL approximation: exp(ref - new) - (ref - new) - 1
    ref_diff = torch.clamp(ref_logps - new_logps, min=-10.0, max=10.0)
    kl = (torch.exp(ref_diff) - ref_diff - 1.0).mean()

    eff_kl_beta = max(0.0, float(schedule_kl_beta(float(kl_beta), step=step, total_steps=max(1, total_steps))))
    total_loss = pg_loss + eff_kl_beta * kl
    with torch.no_grad():
        mean_rew = (
            float(rewards.sum(dim=-1).mean().item())
            if credit_mode == "item_level"
            else float(rewards.mean().item())
        )
        diag = {
            "pg_loss": float(pg_loss.item()),
            "kl": float(kl.item()),
            "mean_reward": mean_rew,
            "effective_kl_beta": eff_kl_beta,
        }
    return total_loss, diag


class GRPOTrainer(PostTrainerInterface):
    """Samples G slates per user, scores via frozen Simulator, and optimizes critic-free GRPO."""

    def __init__(
        self,
        policy: torch.nn.Module,
        reward_scorer: SimulatorRewardScorer,
        trie: SemanticIDTrie,
        sid_items: Dict[str, Dict[str, Any]],
        user_histories: Dict[int, List[int]],
        device: torch.device,
        cfg: Dict[str, Any],
        user_feedback_histories: Dict[int, List[int]] | None = None,
    ) -> None:
        self.policy = policy.to(device)
        self.ref_policy = copy.deepcopy(policy).to(device).eval()
        for p in self.ref_policy.parameters():
            p.requires_grad_(False)
        self.reward_scorer = reward_scorer
        self.trie = trie
        self.sid_items = sid_items
        self.user_histories = user_histories
        self.user_feedback_histories = user_feedback_histories
        self.device = device
        self.cfg = cfg

    def train(self, config: PostTrainConfig, **kwargs: Any) -> Dict[str, Any]:
        configure_cuda_perf(self.device)
        pcfg = self.cfg.get("posttrain", {})
        gcfg = self.cfg["genrec"]
        max_users = int(pcfg.get("max_train_users", 24))
        group_size = max(2, int(config.group_size))
        temp = float(pcfg.get("sampling_temperature", 1.15))
        top_k = int(gcfg.get("top_k", 10))
        target_ads = int(gcfg.get("target_ad_slots", 2))
        ad_min = int(gcfg.get("ad_slot_min", 1))
        ad_max = int(gcfg.get("ad_slot_max", 2))
        ad_slot_strategy = str(gcfg.get("ad_slot_strategy", "fixed_interleave"))
        slot_mode = str(gcfg.get("slot_mode", ad_slot_strategy))
        lcb_beta = float(pcfg.get("lcb_beta", config.lcb_beta))
        if lcb_beta < 0.0:
            raise ValueError(f"lcb_beta must be >= 0.0, got {lcb_beta}")
        if hasattr(self.reward_scorer, "lcb_beta"):
            self.reward_scorer.lcb_beta = lcb_beta
        ensemble_size = len(getattr(self.reward_scorer, "simulators", [])) or 1
        credit_mode = str(pcfg.get("grpo_credit_mode", config.credit_mode)).lower()
        if credit_mode not in VALID_GRPO_CREDIT_MODES:
            raise ValueError(
                f"Unsupported grpo_credit_mode={credit_mode!r}; expected one of {VALID_GRPO_CREDIT_MODES}"
            )
        tokens_per_item = len(next(iter(self.sid_items.values()))["token_ids"]) if self.sid_items else 5
        primal_dual = bool(pcfg.get("primal_dual_enabled", False))
        target_hate = float(
            pcfg.get(
                "target_hate_rate",
                kwargs.get("baseline_hate_rate") if kwargs.get("baseline_hate_rate") is not None else 0.002,
            )
        )
        dual_lr = float(pcfg.get("dual_lr", 5.0))
        dual_max = float(pcfg.get("dual_max", 20.0))
        dual_init = max(0.0, float(pcfg.get("dual_init", 0.0)))
        hate_lambda = dual_init if primal_dual else 0.0
        use_pid_dual = bool(pcfg.get("use_pid_dual", False))
        pid_ctrl = (
            AntiWindupPIDController(
                kp=float(pcfg.get("pid_kp", dual_lr)),
                ki=float(pcfg.get("pid_ki", max(0.5, dual_lr * 0.35))),
                kd=float(pcfg.get("pid_kd", max(0.5, dual_lr * 0.5))),
                init_lam=dual_init,
                min_lam=0.0,
                max_lam=dual_max,
                integral_min=float(pcfg.get("pid_integral_min", -2.0)),
                integral_max=(
                    float(pcfg["pid_integral_max"])
                    if pcfg.get("pid_integral_max") is not None
                    else None
                ),
            )
            if (primal_dual and use_pid_dual)
            else None
        )
        tail_lambda = max(0.0, float(pcfg.get("tail_lambda", 0.0)))
        item_tiers_arr = kwargs.get("item_tiers")
        use_tail_bonus = tail_lambda > 0.0 and item_tiers_arr is not None

        train_users = sorted(self.user_histories.keys())[:max_users]
        grad_accum_steps = max(1, int(pcfg.get("grad_accum_steps", 1)))
        rollout_bs = int(pcfg.get("rollout_batch_size", gcfg.get("eval_batch_size", 64)))
        logprob_bs = int(pcfg.get("logprob_batch_size", 256 if credit_mode == "item_level" else 128))
        default_u_bs = 8 if credit_mode == "item_level" else 16
        user_batch_size = max(1, int(pcfg.get("grpo_user_batch_size", default_u_bs)))
        optimizer = build_adamw(
            self.policy.parameters(),
            lr=float(config.lr),
            weight_decay=float(pcfg.get("weight_decay", 0.01)),
            device=self.device,
        )

        # Rollout G candidates per user via batched KV-cached GPU sampling, then optimize with PPO-clip + KL
        last_loss = 0.0
        last_kl = 0.0
        last_reward = 0.0
        last_eff_kl_beta = float(config.kl_beta)
        last_mean_hate = 0.0
        last_epistemic_std = 0.0
        total_groups = 0
        num_epochs = max(1, int(config.epochs))
        global_step = 0
        estimated_total_steps = max(1, num_epochs * max(1, len(train_users)))
        train_contexts = {uid: self.user_histories[uid] for uid in train_users}
        train_fb_contexts = (
            {uid: self.user_feedback_histories[uid] for uid in train_users if uid in self.user_feedback_histories}
            if self.user_feedback_histories is not None
            else None
        )
        uf_arr = (
            getattr(self.reward_scorer, "user_features", None)
            if int(getattr(self.policy, "user_feat_dim", 0)) > 0
            else None
        )

        for _epoch in range(num_epochs):
            slates_by_user = sample_candidate_slates_batch(
                model=self.policy,
                user_contexts=train_contexts,
                trie=self.trie,
                num_candidates=group_size,
                top_k=top_k,
                tokens_per_item=tokens_per_item,
                temperature=temp,
                target_ad_slots=target_ads,
                ad_slot_min=ad_min,
                ad_slot_max=ad_max,
                device=self.device,
                ad_slot_strategy=slot_mode,
                prefill_batch_size=rollout_bs,
                user_features=uf_arr,
                user_feedback_contexts=train_fb_contexts,
            )

            valid_entries: List[Tuple[int, List[List[int]], List[List[int]]]] = []
            flat_uids: List[int] = []
            flat_slates: List[List[int]] = []
            user_slices: List[Tuple[int, int]] = []
            for uid in train_users:
                slates = slates_by_user.get(uid, [])
                if len(slates) < 2:
                    continue
                s_start = len(flat_slates)
                flat_uids.extend([uid] * len(slates))
                flat_slates.extend(slates)
                user_slices.append((s_start, len(flat_slates)))
                slate_toks_list = [slate_to_token_ids(s, self.sid_items) for s in slates]
                valid_entries.append((uid, slates, slate_toks_list))

            if not valid_entries:
                continue

            # Batched simulator reward scoring across all rolled-out users
            need_per_item = credit_mode == "item_level" or primal_dual
            if need_per_item:
                all_item_utils, all_item_hates, all_item_ads = self.reward_scorer.score_slates_per_item(
                    flat_uids, flat_slates
                )
            else:
                all_slate_rewards = self.reward_scorer.score_slates(flat_uids, flat_slates)
            last_epistemic_std = float(getattr(self.reward_scorer, "last_mean_epistemic_std", 0.0))

            if use_tail_bonus and item_tiers_arr is not None and flat_slates:
                import numpy as _np

                sl_np = _np.asarray(flat_slates, dtype=_np.int64)
                tiers_np = _np.asarray(item_tiers_arr, dtype=_np.int64)[sl_np]
                n_cat = int(len(item_tiers_arr))
                bc = _np.bincount(sl_np.reshape(-1), minlength=n_cat).astype(_np.float32)
                exp_np = bc[sl_np]
                t_bonus = _apply_tail_diversity_bonus(
                    torch.from_numpy(tiers_np).to(self.device),
                    torch.from_numpy(exp_np).to(self.device),
                    tail_lambda=tail_lambda,
                ).cpu().numpy()
                if need_per_item:
                    all_item_utils = all_item_utils + t_bonus.astype(_np.float32)
                else:
                    all_slate_rewards = [
                        float(r + b) for r, b in zip(all_slate_rewards, t_bonus.sum(axis=-1).tolist())
                    ]

            # Batched old_logps & ref_logps across all valid users
            ctxs_list = [self.user_histories[uid] for uid, _, _ in valid_entries]
            toks_list = [st_list for _, _, st_list in valid_entries]
            ufs_list = [uf_arr[uid] for uid, _, _ in valid_entries] if uf_arr is not None else None
            fbs_list = (
                [self.user_feedback_histories.get(uid, [0] * len(self.user_histories[uid])) for uid, _, _ in valid_entries]
                if self.user_feedback_histories is not None
                else None
            )
            with torch.no_grad(), amp_autocast_context(self.device):
                if credit_mode == "item_level":
                    old_lps_list = compute_multi_user_item_logprobs(
                        self.policy, ctxs_list, toks_list, self.device,
                        tokens_per_item=tokens_per_item, max_batch_size=logprob_bs,
                        user_features_list=ufs_list, feedback_contexts_list=fbs_list,
                    )
                    ref_lps_list = compute_multi_user_item_logprobs(
                        self.ref_policy, ctxs_list, toks_list, self.device,
                        tokens_per_item=tokens_per_item, max_batch_size=logprob_bs,
                        user_features_list=ufs_list, feedback_contexts_list=fbs_list,
                    )
                else:
                    old_lps_list = compute_multi_user_slate_logprobs(
                        self.policy, ctxs_list, toks_list, self.device,
                        max_batch_size=logprob_bs, user_features_list=ufs_list,
                        feedback_contexts_list=fbs_list,
                    )
                    ref_lps_list = compute_multi_user_slate_logprobs(
                        self.ref_policy, ctxs_list, toks_list, self.device,
                        max_batch_size=logprob_bs, user_features_list=ufs_list,
                        feedback_contexts_list=fbs_list,
                    )

            rollouts: List[Tuple[int, List[List[int]], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, float | None]] = []
            for idx, (uid, _slates, slate_toks_list) in enumerate(valid_entries):
                s_start, s_end = user_slices[idx]
                if credit_mode == "item_level":
                    rew_t = torch.tensor(all_item_utils[s_start:s_end], dtype=torch.float32, device=self.device)
                    hates_np = all_item_hates[s_start:s_end]
                    hates_t = torch.tensor(hates_np, dtype=torch.float32, device=self.device)
                    ads_t = torch.tensor(all_item_ads[s_start:s_end], dtype=torch.float32, device=self.device)
                    mean_hate_val: float | None = float(hates_np.mean())
                elif primal_dual:
                    rew_np = all_item_utils[s_start:s_end].sum(axis=-1)
                    hates_np = all_item_hates[s_start:s_end]
                    rew_t = torch.tensor(rew_np, dtype=torch.float32, device=self.device)
                    hates_t = torch.tensor(hates_np, dtype=torch.float32, device=self.device)
                    ads_t = torch.tensor(all_item_ads[s_start:s_end], dtype=torch.float32, device=self.device)
                    mean_hate_val = float(hates_np.mean())
                else:
                    rew_t = torch.tensor(all_slate_rewards[s_start:s_end], dtype=torch.float32, device=self.device)
                    hates_t, ads_t, mean_hate_val = None, None, None
                rollouts.append((uid, slate_toks_list, old_lps_list[idx], ref_lps_list[idx], rew_t, hates_t, ads_t, mean_hate_val))

            self.policy.train()
            tot_loss, tot_kl, tot_rew, tot_hate = 0.0, 0.0, 0.0, 0.0
            optimizer.zero_grad(set_to_none=True)
            num_chunks = (len(rollouts) + user_batch_size - 1) // user_batch_size
            for c_idx, start in enumerate(range(0, len(rollouts), user_batch_size), start=1):
                chunk = rollouts[start : start + user_batch_size]
                chunk_ctxs = [self.user_histories[r[0]] for r in chunk]
                chunk_toks = [r[1] for r in chunk]
                chunk_ufs = [uf_arr[r[0]] for r in chunk] if uf_arr is not None else None
                chunk_fbs = (
                    [self.user_feedback_histories.get(r[0], [0] * len(self.user_histories[r[0]])) for r in chunk]
                    if self.user_feedback_histories is not None
                    else None
                )
                with amp_autocast_context(self.device):
                    if credit_mode == "item_level":
                        new_lps_chunk = compute_multi_user_item_logprobs(
                            self.policy, chunk_ctxs, chunk_toks, self.device,
                            tokens_per_item=tokens_per_item, max_batch_size=logprob_bs,
                            user_features_list=chunk_ufs, feedback_contexts_list=chunk_fbs,
                        )
                    else:
                        new_lps_chunk = compute_multi_user_slate_logprobs(
                            self.policy, chunk_ctxs, chunk_toks, self.device,
                            max_batch_size=logprob_bs, user_features_list=chunk_ufs,
                            feedback_contexts_list=chunk_fbs,
                        )

                    chunk_losses: List[torch.Tensor] = []
                    for (_uid, _st, old_lps, ref_lps, rew_t, hates_t, ads_t, mean_hate_val), new_lps in zip(chunk, new_lps_chunk):
                        if credit_mode == "item_level":
                            eff_rew = rew_t
                        else:
                            eff_rew = (
                                rew_t - hate_lambda * (hates_t.mean(dim=-1) - target_hate) * 10.0
                                if (primal_dual and hates_t is not None)
                                else rew_t
                            )
                        loss, diag = compute_grpo_loss(
                            new_logps=new_lps,
                            old_logps=old_lps,
                            ref_logps=ref_lps,
                            rewards=eff_rew,
                            clip_eps=float(config.clip_eps),
                            kl_beta=float(config.kl_beta),
                            step=global_step,
                            total_steps=estimated_total_steps,
                            credit_mode=credit_mode,
                            item_hates=hates_t,
                            item_is_ad=ads_t,
                            hate_multiplier=hate_lambda if primal_dual else 0.0,
                        )
                        global_step += 1
                        last_eff_kl_beta = diag["effective_kl_beta"]
                        chunk_losses.append(loss)
                        tot_kl += diag["kl"]
                        tot_rew += diag["mean_reward"]
                        if mean_hate_val is not None:
                            tot_hate += mean_hate_val
                            if primal_dual:
                                if pid_ctrl is not None:
                                    hate_lambda = pid_ctrl.update(mean_hate_val, target_hate)
                                else:
                                    hate_lambda = _update_dual_multiplier(
                                        hate_lambda, mean_hate_val, target_hate, lr=dual_lr, max_lam=dual_max
                                    )

                    chunk_loss = torch.stack(chunk_losses).mean()
                    scaled_loss = chunk_loss / grad_accum_steps
                scaled_loss.backward()
                if c_idx % grad_accum_steps == 0 or c_idx == num_chunks:
                    torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                tot_loss += float(chunk_loss.item()) * len(chunk)

            n = len(rollouts)
            total_groups = n
            last_loss = tot_loss / n
            last_kl = tot_kl / n
            last_reward = tot_rew / n
            last_mean_hate = tot_hate / n

        return {
            "method": "grpo",
            "credit_mode": credit_mode,
            "ad_slot_strategy": ad_slot_strategy,
            "slot_mode": slot_mode,
            "lcb_beta": round(lcb_beta, 6),
            "ensemble_size": int(ensemble_size),
            "mean_epistemic_std": round(last_epistemic_std, 6),
            "primal_dual_enabled": primal_dual,
            "use_pid_dual": use_pid_dual,
            "pid_state": pid_ctrl.state_dict() if pid_ctrl is not None else None,
            "final_hate_lambda": round(hate_lambda, 6),
            "mean_rollout_hate": round(last_mean_hate, 6),
            "group_size": group_size,
            "num_groups": total_groups,
            "grpo_loss": round(last_loss, 6),
            "grpo_kl": round(last_kl, 6),
            "effective_kl_beta": round(last_eff_kl_beta, 6),
            "mean_rollout_reward": round(last_reward, 6),
        }
