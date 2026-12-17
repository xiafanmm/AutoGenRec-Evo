"""DPO (Direct Preference Optimization) post-training for multi-objective mix-ranking."""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F

from models.genrec.trie import SemanticIDTrie
from models.utils import amp_autocast_context
from posttrain.interfaces import PostTrainConfig, PostTrainerInterface
from posttrain.reward import (
    SimulatorRewardScorer,
    compute_slate_logprob,
    compute_slate_logprobs_batch,
    sample_candidate_slates,
    slate_to_token_ids,
)


def compute_dpo_loss(
    policy_chosen_logp: torch.Tensor,
    policy_rejected_logp: torch.Tensor,
    ref_chosen_logp: torch.Tensor,
    ref_rejected_logp: torch.Tensor,
    beta: float = 0.1,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute DPO loss and implicit reward diagnostics."""
    chosen_rewards = beta * (policy_chosen_logp - ref_chosen_logp)
    rejected_rewards = beta * (policy_rejected_logp - ref_rejected_logp)
    logits = chosen_rewards - rejected_rewards
    loss = -F.logsigmoid(logits).mean()
    with torch.no_grad():
        acc = float((logits > 0).float().mean().item())
        margin = float(logits.mean().item())
    return loss, {"dpo_acc": acc, "implicit_margin": margin}


class DPOTrainer(PostTrainerInterface):
    """Constructs Chosen/Rejected mix-ranking slate pairs via frozen Simulator and optimizes DPO."""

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

    def _build_preference_pairs(
        self, user_ids: List[int], num_candidates: int, temperature: float
    ) -> List[Tuple[int, List[int], List[int], float]]:
        gcfg = self.cfg["genrec"]
        top_k = int(gcfg.get("top_k", 10))
        target_ads = int(gcfg.get("target_ad_slots", 2))
        ad_min = int(gcfg.get("ad_slot_min", 1))
        ad_max = int(gcfg.get("ad_slot_max", 2))
        ad_slot_strategy = str(gcfg.get("ad_slot_strategy", "fixed_interleave"))

        pairs: List[Tuple[int, List[int], List[int], float]] = []
        for uid in user_ids:
            ctx = self.user_histories[uid]
            slates = sample_candidate_slates(
                model=self.policy,
                context_tokens=ctx,
                trie=self.trie,
                num_candidates=num_candidates,
                top_k=top_k,
                temperature=temperature,
                target_ad_slots=target_ads,
                ad_slot_min=ad_min,
                ad_slot_max=ad_max,
                device=self.device,
                ad_slot_strategy=ad_slot_strategy,
            )
            if len(slates) < 2:
                continue
            rewards = self.reward_scorer.score_slates([uid] * len(slates), slates)
            best_i = int(max(range(len(slates)), key=lambda i: rewards[i]))
            worst_i = int(min(range(len(slates)), key=lambda i: rewards[i]))
            margin = float(rewards[best_i] - rewards[worst_i])
            if margin > 1e-6:
                pairs.append(
                    (
                        uid,
                        slate_to_token_ids(slates[best_i], self.sid_items),
                        slate_to_token_ids(slates[worst_i], self.sid_items),
                        margin,
                    )
                )
        return pairs

    def train(self, config: PostTrainConfig, **kwargs: Any) -> Dict[str, Any]:
        pcfg = self.cfg.get("posttrain", {})
        max_users = int(pcfg.get("max_train_users", 24))
        num_cands = int(pcfg.get("dpo_candidates_per_user", 4))
        temp = float(pcfg.get("sampling_temperature", 1.15))
        beta = float(config.kl_beta)

        train_users = sorted(self.user_histories.keys())[:max_users]
        pairs = self._build_preference_pairs(train_users, num_cands, temp)
        if not pairs:
            return {"method": "dpo", "pair_count": 0, "dpo_loss": 0.0, "dpo_acc": 0.0}

        # Precompute frozen reference log-probs once
        ref_cache: List[Tuple[torch.Tensor, torch.Tensor]] = []
        with torch.no_grad(), amp_autocast_context(self.device):
            for uid, chosen_toks, rej_toks, _ in pairs:
                ctx = self.user_histories[uid]
                rc = compute_slate_logprob(self.ref_policy, ctx, chosen_toks, self.device)
                rr = compute_slate_logprob(self.ref_policy, ctx, rej_toks, self.device)
                ref_cache.append((rc, rr))

        optimizer = torch.optim.AdamW(
            self.policy.parameters(),
            lr=float(config.lr),
            weight_decay=float(pcfg.get("weight_decay", 0.01)),
        )
        batch_size = max(1, int(pcfg.get("batch_size", 8)))
        grad_accum_steps = max(1, int(pcfg.get("grad_accum_steps", 1)))

        last_loss = 0.0
        last_acc = 0.0
        for _epoch in range(max(1, int(config.epochs))):
            self.policy.train()
            tot_loss, tot_acc, steps = 0.0, 0.0, 0
            optimizer.zero_grad()
            num_chunks = (len(pairs) + batch_size - 1) // batch_size
            for c_idx, start in enumerate(range(0, len(pairs), batch_size), start=1):
                chunk = pairs[start : start + batch_size]
                ref_chunk = ref_cache[start : start + batch_size]

                with amp_autocast_context(self.device):
                    p_chosen, p_rej, r_chosen, r_rej = [], [], [], []
                    for (uid, c_toks, r_toks, _), (rc, rr) in zip(chunk, ref_chunk):
                        ctx = self.user_histories[uid]
                        pair_lps = compute_slate_logprobs_batch(
                            self.policy, ctx, [c_toks, r_toks], self.device
                        )
                        p_chosen.append(pair_lps[0])
                        p_rej.append(pair_lps[1])
                        r_chosen.append(rc)
                        r_rej.append(rr)

                    loss, diag = compute_dpo_loss(
                        torch.stack(p_chosen),
                        torch.stack(p_rej),
                        torch.stack(r_chosen),
                        torch.stack(r_rej),
                        beta=beta,
                    )
                    scaled_loss = loss / grad_accum_steps
                scaled_loss.backward()
                if c_idx % grad_accum_steps == 0 or c_idx == num_chunks:
                    torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad()

                tot_loss += float(loss.item())
                tot_acc += diag["dpo_acc"]
                steps += 1
            last_loss = tot_loss / max(1, steps)
            last_acc = tot_acc / max(1, steps)

        return {
            "method": "dpo",
            "pair_count": len(pairs),
            "mean_reward_margin": round(float(sum(p[3] for p in pairs) / len(pairs)), 6),
            "dpo_loss": round(last_loss, 6),
            "dpo_acc": round(last_acc, 6),
        }
