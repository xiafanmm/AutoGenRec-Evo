"""Frozen-simulator composite reward scorer and slate log-probability / sampling helpers."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from eval_locked.user_simulator import MultiTaskPLEUserSimulator
from models.genrec.trie import SemanticIDTrie, _interleave_mix_slate
from models.rqvae.train_rqvae import AD_TOKEN_ID, ORG_TOKEN_ID
from posttrain.interfaces import RewardScorer


class SimulatorRewardScorer(RewardScorer):
    """Scores (user_id, slate) pairs using the frozen Multi-Task PLE User Simulator."""

    def __init__(
        self,
        simulator: MultiTaskPLEUserSimulator,
        user_features: np.ndarray,
        item_features: np.ndarray,
        item_is_ad: np.ndarray,
        sim_cfg: Dict[str, Any],
        reward_weights: Dict[str, float] | None = None,
        device: torch.device | None = None,
    ) -> None:
        self.simulator = simulator.eval()
        self.user_features = user_features
        self.item_features = item_features
        self.item_is_ad = item_is_ad
        self.device = device or next(simulator.parameters()).device

        self.fatigue_alpha = float(sim_cfg.get("fatigue_alpha", 0.15))
        self.consec_penalty = float(sim_cfg.get("consecutive_ad_penalty", 0.20))

        rw = reward_weights or sim_cfg.get("utility_weights", {})
        self.w_watch = float(rw.get("watch_time", 1.0))
        self.w_ecpm = float(rw.get("ecpm", 0.8))
        self.w_hate = float(rw.get("hate_penalty", 4.0))
        self.w_ad_pen = float(rw.get("ad_ratio_penalty", 2.0))

        g_cfg = sim_cfg.get("guardrails", {})
        self.ad_min = float(g_cfg.get("ad_ratio_min", 0.10))
        self.ad_max = float(g_cfg.get("ad_ratio_max", 0.20))

    @torch.no_grad()
    def score_slates(
        self, user_ids: Sequence[int], slates: Sequence[Sequence[int]]
    ) -> List[float]:
        rewards: List[float] = []
        for uid, slate in zip(user_ids, slates):
            if not slate:
                rewards.append(-10.0)
                continue
            k = len(slate)
            u_feat = self.user_features[int(uid)]

            rows_x = []
            rows_ad = []
            ads_so_far_list = []
            consec_list = []
            dens_list = []

            ads_so_far = 0
            prev_ad = 0
            for pos, iid in enumerate(slate):
                is_ad = int(self.item_is_ad[int(iid)])
                dens = ads_so_far / max(1, pos)
                ctx = np.array(
                    [float(is_ad), float(pos) / max(1, k - 1), dens, float(prev_ad)],
                    dtype=np.float32,
                )
                rows_x.append(np.concatenate([u_feat, self.item_features[int(iid)], ctx], axis=0))
                rows_ad.append(is_ad)
                ads_so_far_list.append(ads_so_far)
                consec_list.append(1 if (is_ad == 1 and prev_ad == 1) else 0)
                dens_list.append(dens)
                ads_so_far += is_ad
                prev_ad = is_ad

            x_t = torch.tensor(np.asarray(rows_x, dtype=np.float32), device=self.device)
            ad_t = torch.tensor(np.asarray(rows_ad, dtype=np.float32), device=self.device)
            preds = self.simulator(x_t, ad_t)

            base_click = preds["click_prob"].cpu().numpy()
            base_play = preds["play_time"].cpu().numpy()
            base_hate = preds["hate_prob"].cpu().numpy()
            base_ecpm = preds["ecpm_proxy"].cpu().numpy()

            ads_arr = np.asarray(ads_so_far_list, dtype=np.float32)
            consec_arr = np.asarray(consec_list, dtype=np.float32)
            dens_arr = np.asarray(dens_list, dtype=np.float32)
            is_ad_arr = np.asarray(rows_ad, dtype=np.float32)

            fatigue = np.exp(-self.fatigue_alpha * ads_arr - self.consec_penalty * consec_arr)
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

            ad_violation = max(0.0, self.ad_min - u_ad_ratio) + max(0.0, u_ad_ratio - self.ad_max)
            reward = (
                self.w_watch * (u_watch / 10.0)
                + self.w_ecpm * u_ecpm
                - self.w_hate * (u_hate * 10.0)
                - self.w_ad_pen * ad_violation * 10.0
            )
            rewards.append(float(reward))
        return rewards


def slate_to_token_ids(
    slate: Sequence[int], sid_items: Dict[str, Dict[str, Any]]
) -> List[int]:
    toks: List[int] = []
    for iid in slate:
        toks.extend(sid_items[str(int(iid))]["token_ids"])
    return toks


def compute_slate_logprob(
    model: torch.nn.Module,
    context_tokens: Sequence[int],
    slate_tokens: Sequence[int],
    device: torch.device,
) -> torch.Tensor:
    """Compute differentiable average log-prob of `slate_tokens` conditioned on `context_tokens`."""
    n_slate = len(slate_tokens)
    if n_slate == 0:
        return torch.tensor(0.0, device=device)

    max_ctx = max(1, model.max_seq_len - n_slate)
    ctx = list(context_tokens)[-max_ctx:]
    full = ctx + list(slate_tokens)
    inp = torch.tensor([full[:-1]], dtype=torch.long, device=device)
    tgt = torch.tensor([full[1:]], dtype=torch.long, device=device)

    logits, _ = model(inp)
    log_probs = F.log_softmax(logits, dim=-1)
    # Gather log-probs for target tokens belonging strictly to the slate suffix
    slate_start = len(ctx) - 1
    slate_lp = log_probs[0, slate_start : slate_start + n_slate, :]
    slate_tgt = tgt[0, slate_start : slate_start + n_slate]
    gathered = slate_lp.gather(dim=-1, index=slate_tgt.unsqueeze(-1)).squeeze(-1)
    return gathered.mean()


@torch.no_grad()
def _sample_branch_from_trie(
    model: torch.nn.Module,
    ctx_kvs: Any,
    trie: SemanticIDTrie,
    first_token: int,
    tokens_per_item: int,
    num_items: int,
    temperature: float,
    device: torch.device,
) -> List[Tuple[int, float]]:
    """Stochastically sample `num_items` distinct valid items from the Trie under model distribution."""
    if first_token not in trie.valid_next_tokens([]):
        return []

    sampled: List[Tuple[int, float]] = []
    seen = set()
    max_attempts = max(num_items * 3, 12)
    temp = max(temperature, 1e-4)

    for _ in range(max_attempts):
        if len(sampled) >= num_items:
            break
        prefix = [first_token]
        cur_kvs = ctx_kvs
        cur_tok = torch.tensor([[first_token]], dtype=torch.long, device=device)
        score = 0.0
        valid = True
        for _step in range(1, tokens_per_item):
            logits, cur_kvs = model.forward_with_cache(cur_tok, past_kvs=cur_kvs)
            valid_toks = trie.valid_next_tokens(prefix)
            if not valid_toks:
                valid = False
                break
            step_logits = logits[0, -1, valid_toks] / temp
            probs = F.softmax(step_logits, dim=-1)
            choice_idx = int(torch.multinomial(probs, num_samples=1).item())
            chosen_tok = valid_toks[choice_idx]
            score += float(torch.log(probs[choice_idx] + 1e-12).item())
            prefix.append(chosen_tok)
            cur_tok = torch.tensor([[chosen_tok]], dtype=torch.long, device=device)
        if not valid:
            continue
        iid = trie.lookup_item(prefix)
        if iid is not None and iid not in seen:
            seen.add(iid)
            sampled.append((iid, score))
    return sampled


@torch.no_grad()
def sample_candidate_slates(
    model: torch.nn.Module,
    context_tokens: List[int],
    trie: SemanticIDTrie,
    num_candidates: int = 4,
    top_k: int = 10,
    tokens_per_item: int = 5,
    temperature: float = 1.15,
    target_ad_slots: int = 2,
    ad_slot_min: int = 1,
    ad_slot_max: int = 2,
    device: torch.device | None = None,
) -> List[List[int]]:
    """Sample `num_candidates` diverse valid mix-ranked slates for DPO/GRPO training."""
    model.eval()
    dev = device or next(model.parameters()).device
    max_ctx = max(1, model.max_seq_len - tokens_per_item)
    base_ctx = context_tokens[-max_ctx:]
    ctx_inp = torch.tensor([base_ctx], dtype=torch.long, device=dev)
    _, ctx_kvs = model.forward_with_cache(ctx_inp, past_kvs=None)

    slates: List[List[int]] = []
    for _ in range(num_candidates):
        org_cands = _sample_branch_from_trie(
            model=model,
            ctx_kvs=ctx_kvs,
            trie=trie,
            first_token=ORG_TOKEN_ID,
            tokens_per_item=tokens_per_item,
            num_items=top_k,
            temperature=temperature,
            device=dev,
        )
        ad_cands = _sample_branch_from_trie(
            model=model,
            ctx_kvs=ctx_kvs,
            trie=trie,
            first_token=AD_TOKEN_ID,
            tokens_per_item=tokens_per_item,
            num_items=max(ad_slot_max + 1, 3),
            temperature=temperature,
            device=dev,
        )
        slate = _interleave_mix_slate(
            org_cands=org_cands,
            ad_cands=ad_cands,
            top_k=top_k,
            target_ad_slots=target_ad_slots,
            ad_slot_min=ad_slot_min,
            ad_slot_max=ad_slot_max,
        )
        if len(slate) == top_k:
            slates.append(slate)
    return slates
