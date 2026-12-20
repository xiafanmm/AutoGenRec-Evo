"""DPO (Direct Preference Optimization) post-training for multi-objective mix-ranking."""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F

from models.genrec.trie import SemanticIDTrie
from models.utils import amp_autocast_context, build_adamw, configure_cuda_perf
from posttrain.interfaces import PostTrainConfig, PostTrainerInterface
from posttrain.reward import (
    SimulatorRewardScorer,
    compute_multi_user_slate_logprobs,
    sample_candidate_slates_batch,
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

    def _build_preference_pairs(
        self, user_ids: List[int], num_candidates: int, temperature: float
    ) -> List[Tuple[int, List[int], List[int], float]]:
        gcfg = self.cfg["genrec"]
        pcfg = self.cfg.get("posttrain", {})
        top_k = int(gcfg.get("top_k", 10))
        target_ads = int(gcfg.get("target_ad_slots", 2))
        ad_min = int(gcfg.get("ad_slot_min", 1))
        ad_max = int(gcfg.get("ad_slot_max", 2))
        ad_slot_strategy = str(gcfg.get("ad_slot_strategy", "fixed_interleave"))
        rollout_bs = int(pcfg.get("rollout_batch_size", gcfg.get("eval_batch_size", 64)))
        tokens_per_item = len(next(iter(self.sid_items.values()))["token_ids"]) if self.sid_items else 5
        uf_arr = (
            getattr(self.reward_scorer, "user_features", None)
            if int(getattr(self.policy, "user_feat_dim", 0)) > 0
            else None
        )

        user_contexts = {uid: self.user_histories[uid] for uid in user_ids}
        fb_contexts = (
            {uid: self.user_feedback_histories[uid] for uid in user_ids if uid in self.user_feedback_histories}
            if self.user_feedback_histories is not None
            else None
        )
        slates_by_user = sample_candidate_slates_batch(
            model=self.policy,
            user_contexts=user_contexts,
            trie=self.trie,
            num_candidates=num_candidates,
            top_k=top_k,
            tokens_per_item=tokens_per_item,
            temperature=temperature,
            target_ad_slots=target_ads,
            ad_slot_min=ad_min,
            ad_slot_max=ad_max,
            device=self.device,
            ad_slot_strategy=ad_slot_strategy,
            prefill_batch_size=rollout_bs,
            user_features=uf_arr,
            user_feedback_contexts=fb_contexts,
        )

        flat_uids: List[int] = []
        flat_slates: List[List[int]] = []
        user_slices: List[Tuple[int, int, int, List[List[int]]]] = []
        for uid in user_ids:
            slates = slates_by_user.get(uid, [])
            if len(slates) < 2:
                continue
            start = len(flat_slates)
            flat_uids.extend([uid] * len(slates))
            flat_slates.extend(slates)
            user_slices.append((uid, start, len(flat_slates), slates))

        if not flat_slates:
            return []

        all_rewards = self.reward_scorer.score_slates(flat_uids, flat_slates)
        pairs: List[Tuple[int, List[int], List[int], float]] = []
        for uid, start, end, slates in user_slices:
            rewards = all_rewards[start:end]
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
        configure_cuda_perf(self.device)
        pcfg = self.cfg.get("posttrain", {})
        max_users = int(pcfg.get("max_train_users", 24))
        num_cands = int(pcfg.get("dpo_candidates_per_user", 4))
        temp = float(pcfg.get("sampling_temperature", 1.15))
        beta = float(config.kl_beta)
        logprob_bs = int(pcfg.get("logprob_batch_size", 128))

        train_users = sorted(self.user_histories.keys())[:max_users]
        pairs = self._build_preference_pairs(train_users, num_cands, temp)
        if not pairs:
            return {"method": "dpo", "pair_count": 0, "dpo_loss": 0.0, "dpo_acc": 0.0}

        # Precompute frozen reference log-probs in batched forward passes
        uf_arr = (
            getattr(self.reward_scorer, "user_features", None)
            if int(getattr(self.policy, "user_feat_dim", 0)) > 0
            else None
        )
        all_ctxs = [self.user_histories[uid] for uid, _, _, _ in pairs]
        all_pair_toks = [[c_toks, r_toks] for _, c_toks, r_toks, _ in pairs]
        all_ufs = [uf_arr[uid] for uid, _, _, _ in pairs] if uf_arr is not None else None
        all_fbs = (
            [self.user_feedback_histories.get(uid, [0] * len(self.user_histories[uid])) for uid, _, _, _ in pairs]
            if self.user_feedback_histories is not None
            else None
        )
        with torch.no_grad(), amp_autocast_context(self.device):
            ref_lps_list = compute_multi_user_slate_logprobs(
                self.ref_policy,
                all_ctxs,
                all_pair_toks,
                self.device,
                max_batch_size=logprob_bs,
                user_features_list=all_ufs,
                feedback_contexts_list=all_fbs,
            )
        ref_cache: List[Tuple[torch.Tensor, torch.Tensor]] = [
            (lp[0], lp[1]) for lp in ref_lps_list
        ]

        optimizer = build_adamw(
            self.policy.parameters(),
            lr=float(config.lr),
            weight_decay=float(pcfg.get("weight_decay", 0.01)),
            device=self.device,
        )
        batch_size = max(1, int(pcfg.get("batch_size", 8)))
        grad_accum_steps = max(1, int(pcfg.get("grad_accum_steps", 1)))

        last_loss = 0.0
        last_acc = 0.0
        for _epoch in range(max(1, int(config.epochs))):
            self.policy.train()
            tot_loss, tot_acc, steps = 0.0, 0.0, 0
            optimizer.zero_grad(set_to_none=True)
            num_chunks = (len(pairs) + batch_size - 1) // batch_size
            for c_idx, start in enumerate(range(0, len(pairs), batch_size), start=1):
                chunk = pairs[start : start + batch_size]
                ref_chunk = ref_cache[start : start + batch_size]
                chunk_ctxs = [self.user_histories[uid] for uid, _, _, _ in chunk]
                chunk_toks = [[c_toks, r_toks] for _, c_toks, r_toks, _ in chunk]
                chunk_ufs = [uf_arr[uid] for uid, _, _, _ in chunk] if uf_arr is not None else None
                chunk_fbs = (
                    [self.user_feedback_histories.get(uid, [0] * len(self.user_histories[uid])) for uid, _, _, _ in chunk]
                    if self.user_feedback_histories is not None
                    else None
                )

                with amp_autocast_context(self.device):
                    policy_lps_list = compute_multi_user_slate_logprobs(
                        self.policy,
                        chunk_ctxs,
                        chunk_toks,
                        self.device,
                        max_batch_size=logprob_bs,
                        user_features_list=chunk_ufs,
                        feedback_contexts_list=chunk_fbs,
                    )
                    p_chosen = torch.stack([lp[0] for lp in policy_lps_list])
                    p_rej = torch.stack([lp[1] for lp in policy_lps_list])
                    r_chosen = torch.stack([rc for rc, _ in ref_chunk])
                    r_rej = torch.stack([rr for _, rr in ref_chunk])

                    loss, diag = compute_dpo_loss(
                        p_chosen,
                        p_rej,
                        r_chosen,
                        r_rej,
                        beta=beta,
                    )
                    scaled_loss = loss / grad_accum_steps
                scaled_loss.backward()
                if c_idx % grad_accum_steps == 0 or c_idx == num_chunks:
                    torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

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
