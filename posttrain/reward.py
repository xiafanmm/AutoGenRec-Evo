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

    @torch.no_grad()
    def score_slates_per_item(
        self, user_ids: Sequence[int], slates: Sequence[Sequence[int]]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return per-slot (item_util, item_hate, is_ad) arrays of shape (G, K)."""
        g_size = len(slates)
        if g_size == 0:
            empty = np.zeros((0, 0), dtype=np.float32)
            return empty, empty, empty
        k_len = len(slates[0])
        if k_len == 0:
            empty = np.zeros((g_size, 0), dtype=np.float32)
            return empty, empty, empty

        rows_x: List[np.ndarray] = []
        rows_ad: List[int] = []
        ads_so_far_list: List[int] = []
        consec_list: List[int] = []
        dens_list: List[float] = []
        ad_violations: List[float] = []

        for uid, slate in zip(user_ids, slates):
            if len(slate) != k_len:
                raise ValueError(f"All slates must share length K={k_len}, got {len(slate)}")
            u_feat = self.user_features[int(uid)]
            ads_so_far = 0
            prev_ad = 0
            slate_ads = 0
            for pos, iid in enumerate(slate):
                is_ad = int(self.item_is_ad[int(iid)])
                dens = ads_so_far / max(1, pos)
                ctx = np.array(
                    [float(is_ad), float(pos) / max(1, k_len - 1), dens, float(prev_ad)],
                    dtype=np.float32,
                )
                rows_x.append(np.concatenate([u_feat, self.item_features[int(iid)], ctx], axis=0))
                rows_ad.append(is_ad)
                ads_so_far_list.append(ads_so_far)
                consec_list.append(1 if (is_ad == 1 and prev_ad == 1) else 0)
                dens_list.append(dens)
                ads_so_far += is_ad
                prev_ad = is_ad
                slate_ads += is_ad
            u_ad_ratio = float(slate_ads) / float(k_len)
            ad_violations.append(
                max(0.0, self.ad_min - u_ad_ratio) + max(0.0, u_ad_ratio - self.ad_max)
            )

        x_t = torch.tensor(np.asarray(rows_x, dtype=np.float32), device=self.device)
        ad_t = torch.tensor(np.asarray(rows_ad, dtype=np.float32), device=self.device)
        preds = self.simulator(x_t, ad_t)

        base_click = preds["click_prob"].float().cpu().numpy()
        base_play = preds["play_time"].float().cpu().numpy()
        base_hate = preds["hate_prob"].float().cpu().numpy()
        base_ecpm = preds["ecpm_proxy"].float().cpu().numpy()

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

        ad_viol_arr = np.repeat(np.asarray(ad_violations, dtype=np.float32), k_len)
        item_util = (
            self.w_watch * (eff_play / 10.0)
            + self.w_ecpm * eff_ecpm
            - self.w_hate * (eff_hate * (10.0 / float(k_len)))
            - self.w_ad_pen * ad_viol_arr * (10.0 / float(k_len))
        )
        return (
            item_util.reshape(g_size, k_len).astype(np.float32),
            eff_hate.reshape(g_size, k_len).astype(np.float32),
            is_ad_arr.reshape(g_size, k_len).astype(np.float32),
        )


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
    return compute_slate_logprobs_batch(model, context_tokens, [slate_tokens], device)[0]


def compute_slate_logprobs_batch(
    model: torch.nn.Module,
    context_tokens: Sequence[int],
    slate_tokens_list: Sequence[Sequence[int]],
    device: torch.device,
) -> torch.Tensor:
    """Compute differentiable average log-probs for G equal-length slates in a single batched forward."""
    if not slate_tokens_list:
        return torch.zeros(0, device=device)
    n_slate = len(slate_tokens_list[0])
    if n_slate == 0:
        return torch.zeros(len(slate_tokens_list), device=device)

    max_ctx = max(1, model.max_seq_len - n_slate)
    ctx = list(context_tokens)[-max_ctx:]
    inps = [ctx + list(st)[:-1] for st in slate_tokens_list]
    tgts = [ctx[1:] + list(st) for st in slate_tokens_list]

    inp_t = torch.tensor(inps, dtype=torch.long, device=device)
    tgt_t = torch.tensor(tgts, dtype=torch.long, device=device)

    logits, _ = model(inp_t)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    slate_start = len(ctx) - 1
    slate_lp = log_probs[:, slate_start : slate_start + n_slate, :]
    slate_tgt = tgt_t[:, slate_start : slate_start + n_slate]
    gathered = slate_lp.gather(dim=-1, index=slate_tgt.unsqueeze(-1)).squeeze(-1)
    return gathered.mean(dim=-1)


def compute_item_logprobs_batch(
    model: torch.nn.Module,
    context_tokens: Sequence[int],
    slate_tokens_list: Sequence[Sequence[int]],
    device: torch.device,
    tokens_per_item: int = 5,
    max_batch_size: int = 64,
) -> torch.Tensor:
    """Compute per-item average log-probs (G, K) conditioned independently on `context_tokens`.

    Aligns training distribution log P(i_{g,k} | u) directly with Trie-constrained inference.
    """
    g_size = len(slate_tokens_list)
    if g_size == 0:
        return torch.zeros((0, 0), device=device)
    n_slate = len(slate_tokens_list[0])
    if n_slate == 0:
        return torch.zeros((g_size, 0), device=device)
    if n_slate % tokens_per_item != 0:
        raise ValueError(
            f"Slate token length {n_slate} is not divisible by tokens_per_item={tokens_per_item}"
        )
    k_items = n_slate // tokens_per_item

    # Deduplicate identical items across the (G, K) grid for fast batched forward with exact gradients
    unique_items: List[Tuple[int, ...]] = []
    item_to_uidx: Dict[Tuple[int, ...], int] = {}
    inv_indices: List[List[int]] = []
    for st in slate_tokens_list:
        if len(st) != n_slate:
            raise ValueError(f"Expected equal slate token length {n_slate}, got {len(st)}")
        row_idx: List[int] = []
        for k in range(k_items):
            toks = tuple(int(t) for t in st[k * tokens_per_item : (k + 1) * tokens_per_item])
            u_i = item_to_uidx.get(toks)
            if u_i is None:
                u_i = len(unique_items)
                item_to_uidx[toks] = u_i
                unique_items.append(toks)
            row_idx.append(u_i)
        inv_indices.append(row_idx)

    max_ctx = max(1, model.max_seq_len - tokens_per_item)
    ctx = list(context_tokens)[-max_ctx:]
    ctx_len = len(ctx)

    inps = [ctx + list(toks)[:-1] for toks in unique_items]
    tgts = [list(toks) for toks in unique_items]

    chunk_lps: List[torch.Tensor] = []
    step_bs = max(1, int(max_batch_size))
    for start in range(0, len(unique_items), step_bs):
        end = min(start + step_bs, len(unique_items))
        inp_t = torch.tensor(inps[start:end], dtype=torch.long, device=device)
        tgt_t = torch.tensor(tgts[start:end], dtype=torch.long, device=device)
        logits, _ = model(inp_t)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        item_lp = log_probs[:, ctx_len - 1 : ctx_len - 1 + tokens_per_item, :]
        gathered = item_lp.gather(dim=-1, index=tgt_t.unsqueeze(-1)).squeeze(-1)
        chunk_lps.append(gathered.mean(dim=-1))

    unique_lps = torch.cat(chunk_lps, dim=0)
    inv_t = torch.tensor(inv_indices, dtype=torch.long, device=device)
    return unique_lps[inv_t]


@torch.no_grad()
def _sample_branch_batched_from_trie(
    model: torch.nn.Module,
    ctx_kvs: Any,
    trie: SemanticIDTrie,
    first_token: int,
    tokens_per_item: int,
    num_candidates: int,
    items_per_candidate: int,
    temperature: float,
    device: torch.device,
) -> List[List[Tuple[int, float]]]:
    """Sample all `num_candidates` x `oversample` valid items in 4 batched KV-cached forward steps."""
    if first_token not in trie.valid_next_tokens([]):
        return [[] for _ in range(num_candidates)]

    oversample = max(items_per_candidate + 4, int(items_per_candidate * 1.5))
    total_streams = num_candidates * oversample
    temp = max(temperature, 1e-4)

    # Expand prefilled user KV-cache (1, H, T, Dh) -> (total_streams, H, T, Dh)
    cur_kvs = [
        (k.expand(total_streams, -1, -1, -1).contiguous(), v.expand(total_streams, -1, -1, -1).contiguous())
        for k, v in ctx_kvs
    ]
    prefixes: List[List[int]] = [[first_token] for _ in range(total_streams)]
    scores = [0.0] * total_streams
    cur_toks = torch.full((total_streams, 1), first_token, dtype=torch.long, device=device)

    for _step in range(1, tokens_per_item):
        logits, cur_kvs = model.forward_with_cache(cur_toks, past_kvs=cur_kvs)
        step_logits_all = (logits[:, -1, :].float() / temp).cpu()
        next_tok_ids: List[int] = []
        for s_idx in range(total_streams):
            valid_toks = trie.valid_next_tokens(prefixes[s_idx])
            if not valid_toks:
                next_tok_ids.append(first_token)
                continue
            probs = F.softmax(step_logits_all[s_idx, valid_toks], dim=-1)
            choice = int(torch.multinomial(probs, num_samples=1).item())
            chosen_tok = valid_toks[choice]
            scores[s_idx] += float(torch.log(probs[choice] + 1e-12).item())
            prefixes[s_idx].append(chosen_tok)
            next_tok_ids.append(chosen_tok)
        cur_toks = torch.tensor(next_tok_ids, dtype=torch.long, device=device).unsqueeze(1)

    grouped: List[List[Tuple[int, float]]] = []
    for c_idx in range(num_candidates):
        start = c_idx * oversample
        seen = set()
        cands: List[Tuple[int, float]] = []
        for s_idx in range(start, start + oversample):
            iid = trie.lookup_item(prefixes[s_idx])
            if iid is not None and iid not in seen:
                seen.add(iid)
                cands.append((iid, scores[s_idx]))
                if len(cands) >= items_per_candidate:
                    break
        grouped.append(cands)
    return grouped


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
    ad_slot_strategy: str = "fixed_interleave",
) -> List[List[int]]:
    """Sample `num_candidates` diverse valid mix-ranked slates via batched KV-cached rollout."""
    model.eval()
    dev = device or next(model.parameters()).device
    max_ctx = max(1, model.max_seq_len - tokens_per_item)
    base_ctx = context_tokens[-max_ctx:]
    ctx_inp = torch.tensor([base_ctx], dtype=torch.long, device=dev)
    _, ctx_kvs = model.forward_with_cache(ctx_inp, past_kvs=None)

    org_groups = _sample_branch_batched_from_trie(
        model=model,
        ctx_kvs=ctx_kvs,
        trie=trie,
        first_token=ORG_TOKEN_ID,
        tokens_per_item=tokens_per_item,
        num_candidates=num_candidates,
        items_per_candidate=top_k,
        temperature=temperature,
        device=dev,
    )
    ad_groups = _sample_branch_batched_from_trie(
        model=model,
        ctx_kvs=ctx_kvs,
        trie=trie,
        first_token=AD_TOKEN_ID,
        tokens_per_item=tokens_per_item,
        num_candidates=num_candidates,
        items_per_candidate=max(ad_slot_max + 1, 3),
        temperature=temperature,
        device=dev,
    )

    slates: List[List[int]] = []
    for org_cands, ad_cands in zip(org_groups, ad_groups):
        slate = _interleave_mix_slate(
            org_cands=org_cands,
            ad_cands=ad_cands,
            top_k=top_k,
            target_ad_slots=target_ad_slots,
            ad_slot_min=ad_slot_min,
            ad_slot_max=ad_slot_max,
            ad_slot_strategy=ad_slot_strategy,
        )
        if len(slate) == top_k:
            slates.append(slate)
    return slates
