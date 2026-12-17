"""GRPO (Group Relative Policy Optimization) post-training without Critic network."""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Tuple

import torch

from models.genrec.trie import SemanticIDTrie
from models.utils import amp_autocast_context
from posttrain import evolvable_strategy
from posttrain.evolvable_strategy import schedule_kl_beta, transform_advantages
from posttrain.interfaces import PostTrainConfig, PostTrainerInterface
from posttrain.reward import (
    SimulatorRewardScorer,
    compute_item_logprobs_batch,
    compute_slate_logprobs_batch,
    sample_candidate_slates,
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
    ) -> None:
        self.policy = policy.to(device)
        self.ref_policy = copy.deepcopy(policy).to(device).eval()
        for p in self.ref_policy.parameters():
            p.requires_grad_(False)
        self.reward_scorer = reward_scorer
        self.trie = trie
        self.sid_items = sid_items
        self.user_histories = user_histories
        self.device = device
        self.cfg = cfg

    def train(self, config: PostTrainConfig, **kwargs: Any) -> Dict[str, Any]:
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
        hate_lambda = max(0.0, float(pcfg.get("dual_init", 0.0))) if primal_dual else 0.0

        train_users = sorted(self.user_histories.keys())[:max_users]
        grad_accum_steps = max(1, int(pcfg.get("grad_accum_steps", 1)))
        optimizer = torch.optim.AdamW(
            self.policy.parameters(),
            lr=float(config.lr),
            weight_decay=float(pcfg.get("weight_decay", 0.01)),
        )

        # Rollout G candidates per user via batched KV-cached sampling, then optimize with PPO-clip + KL
        last_loss = 0.0
        last_kl = 0.0
        last_reward = 0.0
        last_eff_kl_beta = float(config.kl_beta)
        last_mean_hate = 0.0
        total_groups = 0
        num_epochs = max(1, int(config.epochs))
        global_step = 0
        estimated_total_steps = max(1, num_epochs * max(1, len(train_users)))

        for _epoch in range(num_epochs):
            rollouts: List[Tuple[int, List[List[int]], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]] = []
            for uid in train_users:
                ctx = self.user_histories[uid]
                slates = sample_candidate_slates(
                    model=self.policy,
                    context_tokens=ctx,
                    trie=self.trie,
                    num_candidates=group_size,
                    top_k=top_k,
                    tokens_per_item=tokens_per_item,
                    temperature=temp,
                    target_ad_slots=target_ads,
                    ad_slot_min=ad_min,
                    ad_slot_max=ad_max,
                    device=self.device,
                    ad_slot_strategy=ad_slot_strategy,
                )
                if len(slates) < 2:
                    continue
                slate_toks_list = [slate_to_token_ids(s, self.sid_items) for s in slates]
                if credit_mode == "item_level":
                    item_utils, item_hates_np, item_is_ads_np = self.reward_scorer.score_slates_per_item(
                        [uid] * len(slates), slates
                    )
                    with torch.no_grad(), amp_autocast_context(self.device):
                        old_lps = compute_item_logprobs_batch(
                            self.policy, ctx, slate_toks_list, self.device, tokens_per_item=tokens_per_item
                        )
                        ref_lps = compute_item_logprobs_batch(
                            self.ref_policy, ctx, slate_toks_list, self.device, tokens_per_item=tokens_per_item
                        )
                    rew_t = torch.tensor(item_utils, dtype=torch.float32, device=self.device)
                    hates_t = torch.tensor(item_hates_np, dtype=torch.float32, device=self.device)
                    ads_t = torch.tensor(item_is_ads_np, dtype=torch.float32, device=self.device)
                else:
                    if primal_dual:
                        item_utils, item_hates_np, item_is_ads_np = self.reward_scorer.score_slates_per_item(
                            [uid] * len(slates), slates
                        )
                        rewards = item_utils.sum(axis=-1).tolist()
                        hates_t = torch.tensor(item_hates_np, dtype=torch.float32, device=self.device)
                        ads_t = torch.tensor(item_is_ads_np, dtype=torch.float32, device=self.device)
                    else:
                        rewards = self.reward_scorer.score_slates([uid] * len(slates), slates)
                        hates_t, ads_t = None, None
                    with torch.no_grad(), amp_autocast_context(self.device):
                        old_lps = compute_slate_logprobs_batch(
                            self.policy, ctx, slate_toks_list, self.device
                        )
                        ref_lps = compute_slate_logprobs_batch(
                            self.ref_policy, ctx, slate_toks_list, self.device
                        )
                    rew_t = torch.tensor(rewards, dtype=torch.float32, device=self.device)
                rollouts.append((uid, slate_toks_list, old_lps, ref_lps, rew_t, hates_t, ads_t))

            if not rollouts:
                continue

            self.policy.train()
            tot_loss, tot_kl, tot_rew, tot_hate = 0.0, 0.0, 0.0, 0.0
            optimizer.zero_grad()
            for r_idx, (uid, slate_toks_list, old_lps, ref_lps, rew_t, hates_t, ads_t) in enumerate(rollouts, start=1):
                ctx = self.user_histories[uid]
                with amp_autocast_context(self.device):
                    if credit_mode == "item_level":
                        new_lps = compute_item_logprobs_batch(
                            self.policy, ctx, slate_toks_list, self.device, tokens_per_item=tokens_per_item
                        )
                        eff_rew = rew_t
                    else:
                        new_lps = compute_slate_logprobs_batch(
                            self.policy, ctx, slate_toks_list, self.device
                        )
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
                    scaled_loss = loss / grad_accum_steps
                scaled_loss.backward()
                if r_idx % grad_accum_steps == 0 or r_idx == len(rollouts):
                    torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad()

                if hates_t is not None:
                    batch_hate = float(hates_t.mean().item())
                    tot_hate += batch_hate
                    if primal_dual:
                        hate_lambda = _update_dual_multiplier(
                            hate_lambda, batch_hate, target_hate, lr=dual_lr, max_lam=dual_max
                        )

                tot_loss += float(loss.item())
                tot_kl += diag["kl"]
                tot_rew += diag["mean_reward"]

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
            "primal_dual_enabled": primal_dual,
            "final_hate_lambda": round(hate_lambda, 6),
            "mean_rollout_hate": round(last_mean_hate, 6),
            "group_size": group_size,
            "num_groups": total_groups,
            "grpo_loss": round(last_loss, 6),
            "grpo_kl": round(last_kl, 6),
            "effective_kl_beta": round(last_eff_kl_beta, 6),
            "mean_rollout_reward": round(last_reward, 6),
        }
