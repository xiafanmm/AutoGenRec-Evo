"""Vectorized Trie-Constrained Best-of-N Search & Guardrail-Aware Pruning (Pillar B1)."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from models.genrec.trie import (
    SemanticIDTrie,
    _decode_branch_batched_users,
    _interleave_mix_slate,
)
from models.rqvae.train_rqvae import AD_TOKEN_ID, ORG_TOKEN_ID
from models.tts.verifier import (
    GroupPCOCCalibrator,
    SlateProcessVerifier,
    build_slate_features,
    fuse_value_rank_scores,
    select_best_candidate_index,
)
from models.utils import amp_autocast_context


def compute_prefix_similarity(
    item_a: int,
    item_b: int,
    item_sid_tokens: Optional[Dict[int, Tuple[int, ...]]] = None,
    item_features: Optional[np.ndarray] = None,
    prefix_depth: int = 2,
) -> float:
    """Zero-extra-inference similarity using Semantic ID (c0, c1) prefix overlap or feature cosine."""
    ia, ib = int(item_a), int(item_b)
    if ia == ib:
        return 1.0
    if item_sid_tokens is not None and ia in item_sid_tokens and ib in item_sid_tokens:
        ta = item_sid_tokens[ia]
        tb = item_sid_tokens[ib]
        ca = ta[1:-1] if len(ta) > 2 else ta
        cb = tb[1:-1] if len(tb) > 2 else tb
        depth = min(max(1, int(prefix_depth)), len(ca), len(cb))
        if depth > 0:
            lcp = 0
            for idx in range(depth):
                if ca[idx] == cb[idx]:
                    lcp += 1
                else:
                    break
            return float(lcp) / float(depth)
    if item_features is not None and 0 <= ia < len(item_features) and 0 <= ib < len(item_features):
        va = item_features[ia].astype(np.float64)
        vb = item_features[ib].astype(np.float64)
        denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
        if denom > 1e-8:
            return float(np.clip(np.dot(va, vb) / denom, 0.0, 1.0))
    return 0.0


def compute_slate_prefix_redundancy(
    slate: Sequence[int],
    item_is_ad: np.ndarray,
    item_sid_tokens: Optional[Dict[int, Tuple[int, ...]]] = None,
    item_features: Optional[np.ndarray] = None,
    prefix_depth: int = 2,
) -> float:
    """Mean max-prefix-similarity over organic items in a slate, bounded in [0.0, 1.0]."""
    n_ad = len(item_is_ad)
    org_items = [int(i) for i in slate if 0 <= int(i) < n_ad and int(item_is_ad[int(i)]) == 0]
    if len(org_items) <= 1:
        return 0.0
    max_sims: List[float] = []
    for idx in range(1, len(org_items)):
        cur = org_items[idx]
        best_sim = 0.0
        for prev in org_items[:idx]:
            sim = compute_prefix_similarity(cur, prev, item_sid_tokens, item_features, prefix_depth)
            if sim > best_sim:
                best_sim = sim
        max_sims.append(best_sim)
    return float(np.mean(max_sims)) if max_sims else 0.0


def count_organic_tail_items(
    slate: Sequence[int],
    item_is_ad: np.ndarray,
    tail_item_mask: Optional[np.ndarray],
) -> int:
    """Count unique organic items in `slate` belonging to the train-defined tail set."""
    if tail_item_mask is None:
        return 0
    n_ad, n_tail = len(item_is_ad), len(tail_item_mask)
    seen = set()
    cnt = 0
    for raw_i in slate:
        i = int(raw_i)
        if i in seen or i < 0 or i >= n_ad or i >= n_tail:
            continue
        seen.add(i)
        if int(item_is_ad[i]) == 0 and bool(tail_item_mask[i]):
            cnt += 1
    return cnt


def select_organic_items_prefix_mmr(
    org_cands: Sequence[Tuple[int, float]],
    n_org: int,
    mmr_lambda: float = 0.0,
    tail_item_mask: Optional[np.ndarray] = None,
    tail_bonus: float = 0.0,
    min_tail_quota: int = 0,
    item_sid_tokens: Optional[Dict[int, Tuple[int, ...]]] = None,
    item_features: Optional[np.ndarray] = None,
) -> List[Tuple[int, float]]:
    """Greedy Prefix-MMR selection + soft tail quota over organic candidates (no ad slot impact)."""
    if n_org <= 0 or not org_cands:
        return []
    if float(mmr_lambda) <= 0.0 and float(tail_bonus) <= 0.0 and int(min_tail_quota) <= 0:
        return list(org_cands[:n_org])

    pool = list(org_cands)
    raw_sc = np.array([float(sc) for _, sc in pool], dtype=np.float64)
    span = float(np.max(raw_sc) - np.min(raw_sc))
    lp_norm = (raw_sc - float(np.min(raw_sc))) / span if span > 1e-8 else np.ones_like(raw_sc)
    order_norm = np.linspace(1.0, 0.0, num=len(pool), dtype=np.float64)
    rel_norm = 0.65 * order_norm + 0.35 * lp_norm
    n_tail = len(tail_item_mask) if tail_item_mask is not None else 0
    is_tail = [
        bool(tail_item_mask is not None and 0 <= int(iid) < n_tail and bool(tail_item_mask[int(iid)]))
        for iid, _ in pool
    ]

    chosen_idx: List[int] = []
    remaining = list(range(len(pool)))
    tail_chosen = 0
    lam = float(mmr_lambda)
    tb = float(tail_bonus)
    quota = max(0, int(min_tail_quota))

    while len(chosen_idx) < n_org and remaining:
        rem_slots = n_org - len(chosen_idx)
        rem_tail_need = max(0, quota - tail_chosen)
        cand_indices = remaining
        if rem_tail_need >= rem_slots:
            tail_rem = [idx for idx in remaining if is_tail[idx]]
            if tail_rem:
                cand_indices = tail_rem

        best_i = cand_indices[0]
        best_val = -1e18
        for idx in cand_indices:
            iid = pool[idx][0]
            max_sim = 0.0
            if lam > 0.0 and chosen_idx:
                for c_idx in chosen_idx:
                    sim = compute_prefix_similarity(iid, pool[c_idx][0], item_sid_tokens, item_features)
                    if sim > max_sim:
                        max_sim = sim
            val = float(rel_norm[idx]) - lam * max_sim + (tb if is_tail[idx] else 0.0)
            if val > best_val:
                best_val = val
                best_i = idx
        chosen_idx.append(best_i)
        remaining.remove(best_i)
        if is_tail[best_i]:
            tail_chosen += 1

    return [pool[idx] for idx in chosen_idx]


def _apply_top_p_filter(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """Nucleus (top-p) filtering on masked logits while always preserving the top-1 token."""
    p = float(top_p)
    if p >= 1.0 or p <= 0.0:
        return logits
    sorted_logits, sorted_idx = torch.sort(logits, dim=-1, descending=True)
    probs = F.softmax(sorted_logits, dim=-1)
    cum_probs = torch.cumsum(probs, dim=-1)
    remove_mask = cum_probs > p
    remove_mask[..., 1:] = remove_mask[..., :-1].clone()
    remove_mask[..., 0] = False
    filtered_sorted = sorted_logits.masked_fill(remove_mask, float("-inf"))
    out = torch.full_like(logits, float("-inf"))
    out.scatter_(dim=-1, index=sorted_idx, src=filtered_sorted)
    return out


def has_consecutive_ads(slate: Sequence[int], item_is_ad: np.ndarray) -> bool:
    prev = 0
    for iid in slate:
        cur = int(item_is_ad[int(iid)])
        if cur == 1 and prev == 1:
            return True
        prev = cur
    return False


def is_slate_structurally_valid(
    slate: Sequence[int],
    item_is_ad: np.ndarray,
    top_k: int,
    ad_ratio_bounds: Tuple[float, float] = (0.10, 0.20),
    forbid_consecutive_ads: bool = True,
) -> bool:
    if len(slate) != int(top_k):
        return False
    ad_ratio = float(np.mean(item_is_ad[np.asarray(slate, dtype=np.int64)], dtype=np.float64))
    lo, hi = float(ad_ratio_bounds[0]), float(ad_ratio_bounds[1])
    if ad_ratio < lo - 1e-6 or ad_ratio > hi + 1e-6:
        return False
    if forbid_consecutive_ads and has_consecutive_ads(slate, item_is_ad):
        return False
    return True


@torch.no_grad()
def _sample_tts_branch_batched_users(
    model: torch.nn.Module,
    batch_kvs: Any,
    trie: SemanticIDTrie,
    first_token: int,
    tokens_per_item: int,
    num_candidates: int,
    items_per_candidate: int,
    temperature: float,
    top_p: float,
    device: torch.device,
    tail_item_mask: Optional[np.ndarray] = None,
    tail_branch_boost: float = 0.0,
    pool_size: Optional[int] = None,
    batch_user_features: Optional[torch.Tensor] = None,
) -> List[List[List[Tuple[int, float]]]]:
    """Vectorized GPU/CPU Trie-constrained temperature + top-p sampling sharing KV-cache."""
    bsz = batch_kvs[0][0].shape[0]
    if num_candidates <= 0 or first_token not in trie.root.children:
        return [[[] for _ in range(max(0, num_candidates))] for _ in range(bsz)]

    use_tail_boost = tail_item_mask is not None and float(tail_branch_boost) > 0.0
    oversample = max(items_per_candidate + 6, int(items_per_candidate * 2.0))
    streams_per_user = num_candidates * oversample
    total_streams = bsz * streams_per_user
    inv_temp = 1.0 / max(float(temperature), 1e-4)

    cur_kvs = [
        (k.repeat_interleave(streams_per_user, dim=0), v.repeat_interleave(streams_per_user, dim=0))
        for k, v in batch_kvs
    ]
    cur_uf = (
        batch_user_features.repeat_interleave(streams_per_user, dim=0)
        if batch_user_features is not None
        else None
    )
    cur_toks = torch.full((total_streams, 1), first_token, dtype=torch.long, device=device)
    scores = torch.zeros(total_streams, dtype=torch.float32, device=device)
    cur_nodes: Optional[torch.Tensor] = None
    valid_mask: Optional[torch.Tensor] = None
    next_node: Optional[torch.Tensor] = None
    tail_trans_mask: Optional[torch.Tensor] = None
    stream_tail_boost: Optional[torch.Tensor] = None
    leaf_item: List[Optional[int]] = []

    if use_tail_boost:
        n_tail_streams = max(2, oversample // 5)
        per_user_b = torch.zeros((num_candidates, oversample), dtype=torch.float32, device=device)
        for c_i in range(num_candidates):
            if num_candidates == 1 or (c_i % 2 == 1):
                per_user_b[c_i, -n_tail_streams:] = float(tail_branch_boost)
        stream_tail_boost = per_user_b.reshape(-1).repeat(bsz).unsqueeze(1)

    with amp_autocast_context(device):
        for step in range(1, tokens_per_item):
            if cur_uf is not None:
                logits, cur_kvs = model.forward_with_cache(cur_toks, past_kvs=cur_kvs, user_features=cur_uf)
            else:
                logits, cur_kvs = model.forward_with_cache(cur_toks, past_kvs=cur_kvs)
            step_logits = logits[:, -1, :].float() * inv_temp
            vocab_size = step_logits.shape[-1]

            if valid_mask is None or next_node is None or cur_nodes is None:
                valid_mask, next_node, leaf_item = trie.get_transition_tables(vocab_size, device)
                cur_nodes = next_node[0, first_token].long().expand(total_streams).clone()
                if use_tail_boost and tail_item_mask is not None:
                    tail_trans_mask = trie.get_tail_transition_mask(tail_item_mask, vocab_size, device)

            step_mask = valid_mask[cur_nodes]
            has_valid = step_mask.any(dim=-1)
            raw_masked = step_logits.masked_fill(~step_mask, float("-inf"))
            raw_safe = torch.where(has_valid.unsqueeze(-1), raw_masked, torch.zeros_like(raw_masked))
            if tail_trans_mask is not None and stream_tail_boost is not None:
                true_log_probs = F.log_softmax(raw_safe, dim=-1)
                prop_logits = step_logits + stream_tail_boost * tail_trans_mask[cur_nodes].float()
                prop_masked = prop_logits.masked_fill(~step_mask, float("-inf"))
                prop_safe = torch.where(has_valid.unsqueeze(-1), prop_masked, torch.zeros_like(prop_masked))
                if 0.0 < float(top_p) < 1.0:
                    prop_safe = _apply_top_p_filter(prop_safe, top_p=top_p)
                probs = F.softmax(prop_safe, dim=-1)
                chosen_tok = torch.multinomial(probs, num_samples=1).squeeze(-1)
                chosen_lp = true_log_probs.gather(1, chosen_tok.unsqueeze(1)).squeeze(1)
            else:
                safe_logits = _apply_top_p_filter(raw_safe, top_p=top_p) if (0.0 < float(top_p) < 1.0) else raw_safe
                log_probs = F.log_softmax(safe_logits, dim=-1)
                probs = torch.exp(log_probs)
                chosen_tok = torch.multinomial(probs, num_samples=1).squeeze(-1)
                chosen_lp = log_probs.gather(1, chosen_tok.unsqueeze(1)).squeeze(1)

            scores = scores + torch.where(has_valid, chosen_lp, torch.zeros_like(chosen_lp))
            cur_nodes = torch.where(has_valid, next_node[cur_nodes, chosen_tok].long(), cur_nodes)
            if step < tokens_per_item - 1:
                cur_toks = chosen_tok.unsqueeze(1)

    if cur_nodes is None:
        return [[[] for _ in range(num_candidates)] for _ in range(bsz)]

    nodes_cpu = cur_nodes.cpu().tolist()
    scores_cpu = scores.cpu().tolist()
    per_user: List[List[List[Tuple[int, float]]]] = []
    for u_idx in range(bsz):
        u_base = u_idx * streams_per_user
        grouped: List[List[Tuple[int, float]]] = []
        for c_idx in range(num_candidates):
            start = u_base + c_idx * oversample
            seen = set()
            cands: List[Tuple[int, float]] = []
            for s_idx in range(start, start + oversample):
                iid = leaf_item[nodes_cpu[s_idx]]
                if iid is not None and iid not in seen:
                    seen.add(iid)
                    cands.append((iid, float(scores_cpu[s_idx])))
                    if not use_tail_boost and len(cands) >= items_per_candidate:
                        break
            grouped.append(cands)
        per_user.append(grouped)
    return per_user


def _resolve_tail_branch_boost(
    tail_item_mask: Optional[np.ndarray],
    tail_bonus: float,
    min_tail_quota: int,
    tail_branch_boost: Optional[float],
) -> float:
    if tail_item_mask is None:
        return 0.0
    if tail_branch_boost is not None:
        return max(0.0, float(tail_branch_boost))
    return 2.5 if (int(min_tail_quota) > 0 or float(tail_bonus) > 0.0) else 0.0


@torch.no_grad()
def _sample_candidates_from_kvs(
    model: torch.nn.Module,
    sub_kvs: Any,
    sub_uids: Sequence[int],
    trie: SemanticIDTrie,
    item_is_ad: np.ndarray,
    n_stoch: int,
    include_greedy_anchor: bool,
    top_k: int,
    beam_size: int,
    tokens_per_item: int,
    temperature: float,
    top_p: float,
    target_ad_slots: int,
    ad_slot_min: int,
    ad_slot_max: int,
    ad_slot_strategy: str,
    device: torch.device,
    mmr_lambda: float = 0.0,
    tail_item_mask: Optional[np.ndarray] = None,
    tail_bonus: float = 0.0,
    min_tail_quota: int = 0,
    tail_branch_boost: Optional[float] = None,
    item_features: Optional[np.ndarray] = None,
    item_sid_tokens: Optional[Dict[int, Tuple[int, ...]]] = None,
    candidate_offset: int = 0,
    sub_user_features: Optional[torch.Tensor] = None,
) -> Dict[int, List[List[int]]]:
    """Roll out anchor + stochastic legal slates directly from prefilled KV-caches."""
    ad_bounds = (ad_slot_min / float(max(1, top_k)), ad_slot_max / float(max(1, top_k)))
    slot_strategies = (ad_slot_strategy, "late_nonconsec")
    eff_boost = _resolve_tail_branch_boost(tail_item_mask, tail_bonus, min_tail_quota, tail_branch_boost)
    sid_toks = item_sid_tokens if item_sid_tokens is not None else (trie.item_tokens or None)
    use_mmr_tail = float(mmr_lambda) > 0.0 or float(tail_bonus) > 0.0 or int(min_tail_quota) > 0
    in_slate_tb = min(0.25, max(0.0, float(tail_bonus) * 0.25))

    anchors_org = (
        _decode_branch_batched_users(
            model, sub_kvs, trie, ORG_TOKEN_ID, tokens_per_item, max(beam_size, top_k), 1.0, device,
            batch_user_features=sub_user_features,
        )
        if include_greedy_anchor
        else None
    )
    anchors_ad = (
        _decode_branch_batched_users(
            model, sub_kvs, trie, AD_TOKEN_ID, tokens_per_item, max(beam_size, target_ad_slots + 2), 1.0, device,
            batch_user_features=sub_user_features,
        )
        if include_greedy_anchor
        else None
    )
    org_s = (
        _sample_tts_branch_batched_users(
            model, sub_kvs, trie, ORG_TOKEN_ID, tokens_per_item, n_stoch, top_k, temperature, top_p, device,
            tail_item_mask=tail_item_mask, tail_branch_boost=eff_boost, batch_user_features=sub_user_features,
        )
        if n_stoch > 0
        else [[] for _ in sub_uids]
    )
    ad_s = (
        _sample_tts_branch_batched_users(
            model, sub_kvs, trie, AD_TOKEN_ID, tokens_per_item, n_stoch, max(ad_slot_max + 2, 4), temperature, top_p, device,
            batch_user_features=sub_user_features,
        )
        if n_stoch > 0
        else [[] for _ in sub_uids]
    )

    out: Dict[int, List[List[int]]] = {}
    for idx_u, uid in enumerate(sub_uids):
        cands: List[List[int]] = []
        if include_greedy_anchor and anchors_org is not None and anchors_ad is not None:
            anchor_slate = _interleave_mix_slate(
                anchors_org[idx_u], anchors_ad[idx_u], top_k,
                target_ad_slots, ad_slot_min, ad_slot_max, ad_slot_strategy,
            )
            if is_slate_structurally_valid(anchor_slate, item_is_ad, top_k, ad_bounds, True):
                cands.append(anchor_slate)
        for c_i, (oc, ac) in enumerate(zip(org_s[idx_u], ad_s[idx_u])):
            g_i = int(candidate_offset) + c_i
            strat = slot_strategies[g_i % len(slot_strategies)]
            t_ads = target_ad_slots if (g_i % 4 != 3 or ad_slot_min == ad_slot_max) else ad_slot_min
            n_ads_eff = min(len(ac), max(ad_slot_min, min(ad_slot_max, t_ads)))
            n_org_eff = max(0, top_k - n_ads_eff)
            eff_oc = (
                select_organic_items_prefix_mmr(
                    oc, n_org_eff, mmr_lambda=min(0.35, float(mmr_lambda)), tail_item_mask=tail_item_mask,
                    tail_bonus=in_slate_tb, min_tail_quota=min_tail_quota,
                    item_sid_tokens=sid_toks, item_features=item_features,
                )
                if (use_mmr_tail and (n_stoch == 1 or (c_i % 2 == 1)))
                else oc
            )
            sl = _interleave_mix_slate(eff_oc, ac, top_k, t_ads, ad_slot_min, ad_slot_max, strat)
            if is_slate_structurally_valid(sl, item_is_ad, top_k, ad_bounds, True):
                cands.append(sl)
        if not cands and include_greedy_anchor:
            fallback = _interleave_mix_slate(
                org_s[idx_u][0] if org_s[idx_u] else [],
                ad_s[idx_u][0] if ad_s[idx_u] else [],
                top_k, target_ad_slots, ad_slot_min, ad_slot_max, ad_slot_strategy,
            )
            if fallback:
                cands.append(fallback)
        out[int(uid)] = cands
    return out


def _build_feedback_tensor(
    chunk: Sequence[Tuple[int, List[int]]],
    user_feedback_contexts: Optional[Dict[int, List[int]]],
    model: torch.nn.Module,
    device: torch.device,
) -> Optional[torch.Tensor]:
    if user_feedback_contexts is None or not bool(getattr(model, "use_dual_feedback_tokens", False)):
        return None
    rows: List[List[int]] = []
    for uid, c in chunk:
        fb = user_feedback_contexts.get(uid)
        rows.append(list(fb[-len(c) :]) if (fb is not None and len(fb) >= len(c)) else [0] * len(c))
    return torch.tensor(rows, dtype=torch.long, device=device)


@torch.no_grad()
def sample_tts_candidates_batch(
    model: torch.nn.Module,
    user_contexts: Dict[int, List[int]],
    trie: SemanticIDTrie,
    item_is_ad: np.ndarray,
    num_candidates: int = 8,
    top_k: int = 10,
    beam_size: int = 16,
    tokens_per_item: int = 5,
    temperature: float = 1.05,
    top_p: float = 0.92,
    target_ad_slots: int = 2,
    ad_slot_min: int = 1,
    ad_slot_max: int = 2,
    ad_slot_strategy: str = "fatigue_aware",
    device: Optional[torch.device] = None,
    prefill_batch_size: int = 64,
    max_rollout_streams: int = 1024,
    user_features: Optional[np.ndarray] = None,
    include_greedy_anchor: bool = True,
    mmr_lambda: float = 0.0,
    tail_item_mask: Optional[np.ndarray] = None,
    tail_bonus: float = 0.0,
    min_tail_quota: int = 0,
    tail_branch_boost: Optional[float] = None,
    item_features: Optional[np.ndarray] = None,
    item_sid_tokens: Optional[Dict[int, Tuple[int, ...]]] = None,
    user_feedback_contexts: Optional[Dict[int, List[int]]] = None,
) -> Dict[int, List[List[int]]]:
    """Sample N legal, diverse mix-ranked candidate slates per user sharing one KV-cache prefill."""
    model.eval()
    dev = device or next(model.parameters()).device
    n_cands = max(1, int(num_candidates))
    max_ctx = max(1, model.max_seq_len - tokens_per_item)
    uf_dim = int(getattr(model, "user_feat_dim", 0))
    use_uf = user_features is not None and uf_dim > 0
    n_stoch = (n_cands - 1) if include_greedy_anchor else n_cands
    org_oversample = max(top_k + 4, int(top_k * 1.5))
    streams_per_user = max(1, max(1, n_stoch) * org_oversample)
    rollout_chunk = max(1, min(prefill_batch_size, max_rollout_streams // streams_per_user))

    by_len: Dict[int, List[Tuple[int, List[int]]]] = {}
    for uid, ctx in user_contexts.items():
        clipped = ctx[-max_ctx:]
        by_len.setdefault(len(clipped), []).append((uid, clipped))

    results: Dict[int, List[List[int]]] = {}
    for _seq_len, entries in by_len.items():
        for start in range(0, len(entries), prefill_batch_size):
            chunk = entries[start : start + prefill_batch_size]
            batch_inp = torch.tensor([c for _, c in chunk], dtype=torch.long, device=dev)
            batch_uf: Optional[torch.Tensor] = None
            batch_fb = _build_feedback_tensor(chunk, user_feedback_contexts, model, dev)
            with amp_autocast_context(dev):
                if use_uf and user_features is not None:
                    uids_c = [uid for uid, _ in chunk]
                    batch_uf = torch.from_numpy(
                        np.asarray(user_features[uids_c, :uf_dim], dtype=np.float32)
                    ).to(dev)
                    _, batch_kvs = model.forward_with_cache(
                        batch_inp, past_kvs=None, user_features=batch_uf, feedback_ids=batch_fb
                    )
                elif batch_fb is not None:
                    _, batch_kvs = model.forward_with_cache(batch_inp, past_kvs=None, feedback_ids=batch_fb)
                else:
                    _, batch_kvs = model.forward_with_cache(batch_inp, past_kvs=None)

            for r_start in range(0, len(chunk), rollout_chunk):
                r_end = min(r_start + rollout_chunk, len(chunk))
                sub_uids = [uid for uid, _ in chunk[r_start:r_end]]
                sub_kvs = (
                    batch_kvs
                    if (r_start == 0 and r_end == len(chunk))
                    else [(k[r_start:r_end], v[r_start:r_end]) for k, v in batch_kvs]
                )
                sub_uf = (
                    batch_uf
                    if (batch_uf is not None and r_start == 0 and r_end == len(chunk))
                    else (batch_uf[r_start:r_end] if batch_uf is not None else None)
                )
                sub_res = _sample_candidates_from_kvs(
                    model=model, sub_kvs=sub_kvs, sub_uids=sub_uids, trie=trie, item_is_ad=item_is_ad,
                    n_stoch=n_stoch, include_greedy_anchor=include_greedy_anchor, top_k=top_k,
                    beam_size=beam_size, tokens_per_item=tokens_per_item, temperature=temperature,
                    top_p=top_p, target_ad_slots=target_ad_slots, ad_slot_min=ad_slot_min,
                    ad_slot_max=ad_slot_max, ad_slot_strategy=ad_slot_strategy, device=dev,
                    mmr_lambda=mmr_lambda, tail_item_mask=tail_item_mask, tail_bonus=tail_bonus,
                    min_tail_quota=min_tail_quota, tail_branch_boost=tail_branch_boost,
                    item_features=item_features, item_sid_tokens=item_sid_tokens,
                    sub_user_features=sub_uf,
                )
                results.update(sub_res)
    return results


@torch.no_grad()
def score_and_select_best_slate(
    verifier: SlateProcessVerifier,
    candidates_by_user: Dict[int, List[List[int]]],
    user_features: np.ndarray,
    item_features: np.ndarray,
    item_is_ad: np.ndarray,
    device: torch.device,
    lambda_tts: float = 50.0,
    tau_hate: float = 0.02,
    ad_ratio_bounds: Tuple[float, float] = (0.10, 0.20),
    forbid_consecutive_ads: bool = True,
    verifier_batch_size: int = 512,
    anchor_index: Optional[int] = None,
    tau_ratio: float = 1.0,
    mmr_lambda: float = 0.0,
    tail_item_mask: Optional[np.ndarray] = None,
    tail_bonus: float = 0.0,
    min_tail_quota: int = 0,
    item_sid_tokens: Optional[Dict[int, Tuple[int, ...]]] = None,
    pcoc_calibrator: Optional[GroupPCOCCalibrator] = None,
    user_activity_buckets: Optional[np.ndarray] = None,
    value_rank_alpha: float = 0.0,
    return_per_user_details: bool = False,
) -> Tuple[Dict[int, List[int]], Dict[str, Any]]:
    """Score candidate slates with Verifier + optional PCOC/Value-Rank/Prefix-MMR/Tail Quota."""
    verifier.eval()
    flat_uids: List[int] = []
    flat_slates: List[List[int]] = []
    user_slices: List[Tuple[int, int, int, Optional[int]]] = []
    filtered_count = 0
    total_raw = 0

    for uid in sorted(candidates_by_user.keys()):
        raw_cands = candidates_by_user[uid]
        total_raw += len(raw_cands)
        if not raw_cands:
            continue
        top_k = len(raw_cands[0])
        valid: List[List[int]] = []
        retained_anchor: Optional[int] = None
        for orig_i, s in enumerate(raw_cands):
            if is_slate_structurally_valid(s, item_is_ad, top_k, ad_ratio_bounds, forbid_consecutive_ads):
                if anchor_index is not None and orig_i == int(anchor_index):
                    retained_anchor = len(valid)
                valid.append(s)
        filtered_count += len(raw_cands) - len(valid)
        chosen_pool = valid if valid else raw_cands
        eff_anchor = (
            retained_anchor
            if valid
            else (anchor_index if (anchor_index is not None and 0 <= anchor_index < len(raw_cands)) else None)
        )
        start = len(flat_slates)
        flat_uids.extend([uid] * len(chosen_pool))
        flat_slates.extend(chosen_pool)
        user_slices.append((uid, start, len(flat_slates), eff_anchor))

    if not flat_slates:
        empty_st: Dict[str, Any] = {"total_candidates": 0, "structurally_filtered": 0, "hate_fallback_users": 0}
        if return_per_user_details:
            empty_st["per_user_details"] = {}
        return {}, empty_st

    feats = build_slate_features(user_features, item_features, item_is_ad, flat_uids, flat_slates)
    pred_u_chunks, pred_h_chunks = [], []
    for start in range(0, len(feats), max(16, int(verifier_batch_size))):
        end = min(start + max(16, int(verifier_batch_size)), len(feats))
        bx = torch.from_numpy(feats[start:end]).to(device)
        with amp_autocast_context(device):
            out = verifier(bx)
        pred_u_chunks.append(out["slate_utility"].float().cpu().numpy())
        pred_h_chunks.append(out["slate_hate"].float().cpu().numpy())
    pred_u = np.concatenate(pred_u_chunks, axis=0)
    pred_h = np.concatenate(pred_h_chunks, axis=0)

    if pcoc_calibrator is not None:
        pred_u, pred_h = pcoc_calibrator.calibrate(flat_uids, pred_u, pred_h, user_activity_buckets)

    use_rerank = float(mmr_lambda) > 0.0 or float(tail_bonus) > 0.0 or int(min_tail_quota) > 0
    quota_pen = max(abs(float(tail_bonus)), 0.5) * 1.5 if int(min_tail_quota) > 0 else 0.0

    selected: Dict[int, List[int]] = {}
    hate_fallbacks = 0
    mean_pred_u, mean_pred_h, mean_red, mean_tail = [], [], [], []
    per_user_details: Dict[int, Dict[str, Any]] = {}

    for uid, s0, s1, eff_anchor in user_slices:
        pu = pred_u[s0:s1]
        ph = pred_h[s0:s1]
        score_u = fuse_value_rank_scores(pu, rank_weight=float(value_rank_alpha)) if float(value_rank_alpha) > 0.0 else pu
        pool_slates = flat_slates[s0:s1]
        red_arr = np.array(
            [compute_slate_prefix_redundancy(sl, item_is_ad, item_sid_tokens, item_features) for sl in pool_slates],
            dtype=np.float32,
        ) if (use_rerank or return_per_user_details) else np.zeros(len(pool_slates), dtype=np.float32)
        tail_arr = np.array(
            [count_organic_tail_items(sl, item_is_ad, tail_item_mask) for sl in pool_slates],
            dtype=np.float32,
        ) if (tail_item_mask is not None and (use_rerank or return_per_user_details)) else np.zeros(len(pool_slates), dtype=np.float32)

        if use_rerank:
            k_norm = float(max(1, len(pool_slates[0])))
            deficit = np.maximum(0.0, float(min_tail_quota) - tail_arr)
            adj_u = score_u - float(mmr_lambda) * red_arr + float(tail_bonus) * (tail_arr / k_norm) - quota_pen * deficit
        else:
            adj_u = score_u

        best_local, used_soft = select_best_candidate_index(
            adj_u, ph, lambda_tts=lambda_tts, tau_hate=tau_hate,
            anchor_index=eff_anchor, tau_ratio=tau_ratio,
        )
        if used_soft:
            hate_fallbacks += 1
        selected[uid] = pool_slates[best_local]
        mean_pred_u.append(float(pu[best_local]))
        mean_pred_h.append(float(ph[best_local]))
        mean_red.append(float(red_arr[best_local]))
        mean_tail.append(float(tail_arr[best_local]))

        if return_per_user_details:
            has_a = eff_anchor is not None and 0 <= int(eff_anchor) < len(ph)
            eff_tau = float(ph[int(eff_anchor)]) * float(tau_ratio) if has_a else float(tau_hate)
            feas = ph <= (eff_tau + 1e-6)
            others = [i for i in range(len(adj_u)) if i != best_local and (bool(feas[i]) if not used_soft else True)]
            if not others:
                others = [i for i in range(len(adj_u)) if i != best_local]
            second_best = float(np.max(adj_u[others])) if others else float(adj_u[best_local])
            per_user_details[uid] = {
                "best_util": float(pu[best_local]),
                "best_score": float(adj_u[best_local]),
                "margin": float(adj_u[best_local]) - second_best,
                "best_hate": float(ph[best_local]),
                "eff_tau": eff_tau,
                "used_soft": bool(used_soft),
                "tail_count": int(tail_arr[best_local]),
                "redundancy": float(red_arr[best_local]),
            }

    stats: Dict[str, Any] = {
        "total_candidates": total_raw,
        "structurally_filtered": filtered_count,
        "hate_fallback_users": hate_fallbacks,
        "mean_verifier_utility": round(float(np.mean(mean_pred_u)), 6) if mean_pred_u else 0.0,
        "mean_verifier_hate": round(float(np.mean(mean_pred_h)), 6) if mean_pred_h else 0.0,
        "mean_prefix_redundancy": round(float(np.mean(mean_red)), 6) if mean_red else 0.0,
        "mean_tail_items_per_slate": round(float(np.mean(mean_tail)), 6) if mean_tail else 0.0,
        "pcoc_enabled": bool(pcoc_calibrator is not None),
        "value_rank_alpha": float(value_rank_alpha),
    }
    if return_per_user_details:
        stats["per_user_details"] = per_user_details
    return selected, stats


class TTSBestOfNDecoder:
    """Rec-Test-Time Scaling Best-of-N Decoder (strictly isolated from eval_locked)."""

    def __init__(
        self,
        model: torch.nn.Module,
        trie: SemanticIDTrie,
        verifier: SlateProcessVerifier,
        user_features: np.ndarray,
        item_features: np.ndarray,
        item_is_ad: np.ndarray,
        tokens_per_item: int = 5,
        top_k: int = 10,
        beam_size: int = 16,
        temperature: float = 1.05,
        top_p: float = 0.92,
        target_ad_slots: int = 2,
        ad_slot_min: int = 1,
        ad_slot_max: int = 2,
        ad_slot_strategy: str = "fatigue_aware",
        lambda_tts: float = 50.0,
        tau_hate: float = 0.02,
        tau_ratio: float = 1.0,
        ad_ratio_bounds: Tuple[float, float] = (0.10, 0.20),
        device: Optional[torch.device] = None,
        include_greedy_anchor: bool = True,
        mmr_lambda: float = 0.0,
        tail_item_mask: Optional[np.ndarray] = None,
        tail_bonus: float = 0.0,
        min_tail_quota: int = 0,
        tail_branch_boost: Optional[float] = None,
        pcoc_calibrator: Optional[GroupPCOCCalibrator] = None,
        user_activity_buckets: Optional[np.ndarray] = None,
        value_rank_alpha: float = 0.0,
        dynamic_n_stages: Sequence[int] = (4, 8, 16, 32),
        early_stop_margin: float = 0.15,
        early_stop_hate_ratio: float = 0.98,
        latency_budget_ms_per_user: Optional[float] = None,
        user_feedback_contexts: Optional[Dict[int, List[int]]] = None,
    ) -> None:
        self.model = model.eval()
        self.trie = trie
        self.verifier = verifier.eval()
        self.user_features = np.ascontiguousarray(user_features, dtype=np.float32)
        self.item_features = np.ascontiguousarray(item_features, dtype=np.float32)
        self.item_is_ad = np.ascontiguousarray(item_is_ad, dtype=np.int64)
        self.tokens_per_item = int(tokens_per_item)
        self.top_k = int(top_k)
        self.beam_size = int(beam_size)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.target_ad_slots = int(target_ad_slots)
        self.ad_slot_min = int(ad_slot_min)
        self.ad_slot_max = int(ad_slot_max)
        self.ad_slot_strategy = str(ad_slot_strategy)
        self.lambda_tts = float(lambda_tts)
        self.tau_hate = float(tau_hate)
        self.tau_ratio = float(tau_ratio)
        self.ad_ratio_bounds = (float(ad_ratio_bounds[0]), float(ad_ratio_bounds[1]))
        self.device = device or next(model.parameters()).device
        self.include_greedy_anchor = bool(include_greedy_anchor)
        self.mmr_lambda = float(mmr_lambda)
        self.tail_item_mask = np.asarray(tail_item_mask, dtype=np.bool_) if tail_item_mask is not None else None
        self.tail_bonus = float(tail_bonus)
        self.min_tail_quota = max(0, int(min_tail_quota))
        self.tail_branch_boost = float(tail_branch_boost) if tail_branch_boost is not None else None
        self.pcoc_calibrator = pcoc_calibrator
        self.user_activity_buckets = (
            np.asarray(user_activity_buckets, dtype=np.int64) if user_activity_buckets is not None else None
        )
        self.value_rank_alpha = float(value_rank_alpha)
        self.dynamic_n_stages = tuple(sorted({max(1, int(s)) for s in dynamic_n_stages})) or (4, 8, 16, 32)
        self.early_stop_margin = float(early_stop_margin)
        self.early_stop_hate_ratio = float(early_stop_hate_ratio)
        self.latency_budget_ms_per_user = (
            float(latency_budget_ms_per_user) if latency_budget_ms_per_user is not None else None
        )
        self.user_feedback_contexts = user_feedback_contexts
        self._item_sid_tokens = self.trie.item_tokens or None

    @torch.no_grad()
    def decode_batch(
        self,
        user_contexts: Dict[int, List[int]],
        num_candidates: int = 8,
        prefill_batch_size: int = 64,
        verifier_batch_size: int = 512,
        seed: Optional[int] = None,
    ) -> Tuple[Dict[int, List[int]], Dict[str, Any]]:
        """Decode Best-of-N slates for all users and return (recommendations, latency_and_verifier_stats)."""
        if seed is not None:
            torch.manual_seed(int(seed))
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(int(seed))

        uf_dim = int(getattr(self.model, "user_feat_dim", 0))
        model_uf = self.user_features[:, :uf_dim] if uf_dim > 0 else None
        uids = sorted(user_contexts.keys())
        bs = max(1, int(prefill_batch_size))
        per_user_ms: List[float] = []
        recommendations: Dict[int, List[int]] = {}
        agg_cands = 0
        agg_filtered = 0
        agg_fallbacks = 0
        ver_u_sum = 0.0
        ver_h_sum = 0.0

        t_total_0 = time.perf_counter()
        for start in range(0, len(uids), bs):
            chunk_uids = uids[start : start + bs]
            chunk_ctx = {u: user_contexts[u] for u in chunk_uids}
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            t0 = time.perf_counter()
            cands = sample_tts_candidates_batch(
                model=self.model,
                user_contexts=chunk_ctx,
                trie=self.trie,
                item_is_ad=self.item_is_ad,
                num_candidates=num_candidates,
                top_k=self.top_k,
                beam_size=self.beam_size,
                tokens_per_item=self.tokens_per_item,
                temperature=self.temperature,
                top_p=self.top_p,
                target_ad_slots=self.target_ad_slots,
                ad_slot_min=self.ad_slot_min,
                ad_slot_max=self.ad_slot_max,
                ad_slot_strategy=self.ad_slot_strategy,
                device=self.device,
                prefill_batch_size=len(chunk_uids),
                user_features=model_uf,
                include_greedy_anchor=self.include_greedy_anchor,
                mmr_lambda=self.mmr_lambda,
                tail_item_mask=self.tail_item_mask,
                tail_bonus=self.tail_bonus,
                min_tail_quota=self.min_tail_quota,
                tail_branch_boost=self.tail_branch_boost,
                item_features=self.item_features,
                item_sid_tokens=self._item_sid_tokens,
                user_feedback_contexts=self.user_feedback_contexts,
            )
            sel, st = score_and_select_best_slate(
                verifier=self.verifier,
                candidates_by_user=cands,
                user_features=self.user_features,
                item_features=self.item_features,
                item_is_ad=self.item_is_ad,
                device=self.device,
                lambda_tts=self.lambda_tts,
                tau_hate=self.tau_hate,
                ad_ratio_bounds=self.ad_ratio_bounds,
                verifier_batch_size=verifier_batch_size,
                anchor_index=0 if self.include_greedy_anchor else None,
                tau_ratio=self.tau_ratio,
                mmr_lambda=self.mmr_lambda,
                tail_item_mask=self.tail_item_mask,
                tail_bonus=self.tail_bonus,
                min_tail_quota=self.min_tail_quota,
                item_sid_tokens=self._item_sid_tokens,
                pcoc_calibrator=self.pcoc_calibrator,
                user_activity_buckets=self.user_activity_buckets,
                value_rank_alpha=self.value_rank_alpha,
            )
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            per_u = dt_ms / max(1, len(chunk_uids))
            per_user_ms.extend([per_u] * len(chunk_uids))

            recommendations.update(sel)
            agg_cands += int(st["total_candidates"])
            agg_filtered += int(st["structurally_filtered"])
            agg_fallbacks += int(st["hate_fallback_users"])
            ver_u_sum += float(st["mean_verifier_utility"]) * len(sel)
            ver_h_sum += float(st["mean_verifier_hate"]) * len(sel)

        total_ms = (time.perf_counter() - t_total_0) * 1000.0
        n_sel = max(1, len(recommendations))
        stats = {
            "num_candidates": int(num_candidates),
            "num_users": len(recommendations),
            "total_candidates_scored": agg_cands,
            "structurally_filtered": agg_filtered,
            "hate_fallback_users": agg_fallbacks,
            "mean_verifier_utility": round(ver_u_sum / n_sel, 6),
            "mean_verifier_hate": round(ver_h_sum / n_sel, 6),
            "total_latency_ms": round(total_ms, 3),
            "mean_latency_ms_per_user": round(total_ms / n_sel, 4),
            "p95_latency_ms_per_user": round(float(np.percentile(per_user_ms, 95)), 4) if per_user_ms else 0.0,
        }
        return recommendations, stats

    @torch.no_grad()
    def decode_nested_scaling_curve(
        self,
        user_contexts: Dict[int, List[int]],
        n_list: Sequence[int],
        prefill_batch_size: int = 64,
        verifier_batch_size: int = 512,
        seed: Optional[int] = None,
    ) -> Dict[int, Tuple[Dict[int, List[int]], Dict[str, Any]]]:
        """Sample max(n_list) candidates once per user and score nested prefix pools [:N]."""
        sorted_ns = sorted({max(1, int(n)) for n in n_list})
        max_n = sorted_ns[-1]
        if seed is not None:
            torch.manual_seed(int(seed))
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(int(seed))

        uf_dim = int(getattr(self.model, "user_feat_dim", 0))
        model_uf = self.user_features[:, :uf_dim] if uf_dim > 0 else None
        uids = sorted(user_contexts.keys())
        bs = max(1, int(prefill_batch_size))

        all_cands: Dict[int, List[List[int]]] = {}
        gen_per_user_ms: List[float] = []
        t_gen_0 = time.perf_counter()
        for start in range(0, len(uids), bs):
            chunk_uids = uids[start : start + bs]
            chunk_ctx = {u: user_contexts[u] for u in chunk_uids}
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            t0 = time.perf_counter()
            cands = sample_tts_candidates_batch(
                model=self.model, user_contexts=chunk_ctx, trie=self.trie, item_is_ad=self.item_is_ad,
                num_candidates=max_n, top_k=self.top_k, beam_size=self.beam_size,
                tokens_per_item=self.tokens_per_item, temperature=self.temperature, top_p=self.top_p,
                target_ad_slots=self.target_ad_slots, ad_slot_min=self.ad_slot_min,
                ad_slot_max=self.ad_slot_max, ad_slot_strategy=self.ad_slot_strategy,
                device=self.device, prefill_batch_size=len(chunk_uids), user_features=model_uf,
                include_greedy_anchor=self.include_greedy_anchor,
                mmr_lambda=self.mmr_lambda, tail_item_mask=self.tail_item_mask,
                tail_bonus=self.tail_bonus, min_tail_quota=self.min_tail_quota,
                tail_branch_boost=self.tail_branch_boost, item_features=self.item_features,
                item_sid_tokens=self._item_sid_tokens, user_feedback_contexts=self.user_feedback_contexts,
            )
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            dt = (time.perf_counter() - t0) * 1000.0
            gen_per_user_ms.extend([dt / max(1, len(chunk_uids))] * len(chunk_uids))
            all_cands.update(cands)
        total_gen_ms = (time.perf_counter() - t_gen_0) * 1000.0

        out: Dict[int, Tuple[Dict[int, List[int]], Dict[str, Any]]] = {}
        for n_val in sorted_ns:
            sliced = {u: all_cands[u][:n_val] for u in uids if u in all_cands}
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            tv0 = time.perf_counter()
            sel, st = score_and_select_best_slate(
                verifier=self.verifier, candidates_by_user=sliced,
                user_features=self.user_features, item_features=self.item_features,
                item_is_ad=self.item_is_ad, device=self.device,
                lambda_tts=self.lambda_tts, tau_hate=self.tau_hate,
                ad_ratio_bounds=self.ad_ratio_bounds, verifier_batch_size=verifier_batch_size,
                anchor_index=0 if self.include_greedy_anchor else None, tau_ratio=self.tau_ratio,
                mmr_lambda=self.mmr_lambda, tail_item_mask=self.tail_item_mask,
                tail_bonus=self.tail_bonus, min_tail_quota=self.min_tail_quota,
                item_sid_tokens=self._item_sid_tokens, pcoc_calibrator=self.pcoc_calibrator,
                user_activity_buckets=self.user_activity_buckets, value_rank_alpha=self.value_rank_alpha,
            )
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            ver_ms = (time.perf_counter() - tv0) * 1000.0
            n_sel = max(1, len(sel))
            scale_ratio = float(n_val) / float(max(1, max_n))
            est_total_ms = total_gen_ms * scale_ratio + ver_ms
            ver_per_u = ver_ms / n_sel
            est_per_u = [g * scale_ratio + ver_per_u for g in gen_per_user_ms]
            stats = {
                "num_candidates": int(n_val),
                "num_users": len(sel),
                "total_candidates_scored": int(st["total_candidates"]),
                "structurally_filtered": int(st["structurally_filtered"]),
                "hate_fallback_users": int(st["hate_fallback_users"]),
                "mean_verifier_utility": float(st["mean_verifier_utility"]),
                "mean_verifier_hate": float(st["mean_verifier_hate"]),
                "total_latency_ms": round(est_total_ms, 3),
                "mean_latency_ms_per_user": round(est_total_ms / n_sel, 4),
                "p95_latency_ms_per_user": round(float(np.percentile(est_per_u, 95)), 4) if est_per_u else 0.0,
            }
            out[n_val] = (sel, stats)
        return out

    @torch.no_grad()
    def decode_dynamic_n(
        self,
        user_contexts: Dict[int, List[int]],
        max_candidates: int = 32,
        stages: Optional[Sequence[int]] = None,
        early_stop_margin: Optional[float] = None,
        early_stop_hate_ratio: Optional[float] = None,
        latency_budget_ms_per_user: Optional[float] = None,
        prefill_batch_size: int = 64,
        max_rollout_streams: int = 1024,
        verifier_batch_size: int = 512,
        seed: Optional[int] = None,
    ) -> Tuple[Dict[int, List[int]], Dict[str, Any]]:
        """Adaptive staged Best-of-N with KV-cache reuse and confidence/hate-safe early stopping (#7)."""
        if seed is not None:
            torch.manual_seed(int(seed))
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(int(seed))

        max_n = max(1, int(max_candidates))
        raw_stages = stages if stages is not None else self.dynamic_n_stages
        stage_list = sorted({max(1, int(s)) for s in raw_stages if int(s) < max_n}) + [max_n]
        margin_thr = self.early_stop_margin if early_stop_margin is None else float(early_stop_margin)
        hate_ratio_thr = self.early_stop_hate_ratio if early_stop_hate_ratio is None else float(early_stop_hate_ratio)
        budget_ms = self.latency_budget_ms_per_user if latency_budget_ms_per_user is None else float(latency_budget_ms_per_user)

        uf_dim = int(getattr(self.model, "user_feat_dim", 0))
        model_uf = self.user_features[:, :uf_dim] if uf_dim > 0 else None
        max_ctx = max(1, self.model.max_seq_len - self.tokens_per_item)
        by_len: Dict[int, List[Tuple[int, List[int]]]] = {}
        for uid in sorted(user_contexts.keys()):
            clipped = user_contexts[uid][-max_ctx:]
            by_len.setdefault(len(clipped), []).append((uid, clipped))

        recommendations: Dict[int, List[int]] = {}
        used_n: Dict[int, int] = {}
        per_user_ms: List[float] = []
        ver_scores, ver_hates, red_vals, tail_vals = [], [], [], []
        hate_fallbacks = 0
        total_scored = 0
        total_users = max(1, len(user_contexts))
        t_all_0 = time.perf_counter()

        for _seq_len, entries in by_len.items():
            for start in range(0, len(entries), max(1, int(prefill_batch_size))):
                chunk = entries[start : start + max(1, int(prefill_batch_size))]
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                t_c0 = time.perf_counter()
                batch_inp = torch.tensor([c for _, c in chunk], dtype=torch.long, device=self.device)
                b_uf: Optional[torch.Tensor] = None
                b_fb = _build_feedback_tensor(chunk, self.user_feedback_contexts, self.model, self.device)
                with amp_autocast_context(self.device):
                    if model_uf is not None:
                        b_uf = torch.from_numpy(np.asarray(model_uf[[u for u, _ in chunk]], dtype=np.float32)).to(self.device)
                        _, batch_kvs = self.model.forward_with_cache(
                            batch_inp, past_kvs=None, user_features=b_uf, feedback_ids=b_fb
                        )
                    elif b_fb is not None:
                        _, batch_kvs = self.model.forward_with_cache(batch_inp, past_kvs=None, feedback_ids=b_fb)
                    else:
                        _, batch_kvs = self.model.forward_with_cache(batch_inp, past_kvs=None)

                active_pos = list(range(len(chunk)))
                cands_pool: Dict[int, List[List[int]]] = {u: [] for u, _ in chunk}
                prev_best_score: Dict[int, float] = {}
                prev_n = 0
                for stage_n in stage_list:
                    if not active_pos:
                        break
                    inc_anchor = (prev_n == 0) and self.include_greedy_anchor
                    delta_total = stage_n - prev_n
                    n_stoch = max(0, delta_total - (1 if inc_anchor else 0))
                    active_uids = [chunk[p][0] for p in active_pos]
                    idx_t = torch.tensor(active_pos, dtype=torch.long, device=self.device)
                    act_kvs = batch_kvs if len(active_pos) == len(chunk) else [
                        (k.index_select(0, idx_t), v.index_select(0, idx_t)) for k, v in batch_kvs
                    ]
                    act_uf = (
                        b_uf
                        if (b_uf is not None and len(active_pos) == len(chunk))
                        else (b_uf.index_select(0, idx_t) if b_uf is not None else None)
                    )
                    streams_u = max(1, max(1, n_stoch) * max(self.top_k + 4, int(self.top_k * 1.6)))
                    r_chunk = max(1, min(len(active_pos), max_rollout_streams // streams_u))
                    cand_off = max(0, prev_n - (1 if self.include_greedy_anchor else 0))
                    for r0 in range(0, len(active_pos), r_chunk):
                        r1 = min(r0 + r_chunk, len(active_pos))
                        sub_kvs = act_kvs if (r0 == 0 and r1 == len(active_pos)) else [(k[r0:r1], v[r0:r1]) for k, v in act_kvs]
                        sub_uf = (
                            act_uf
                            if (act_uf is not None and r0 == 0 and r1 == len(active_pos))
                            else (act_uf[r0:r1] if act_uf is not None else None)
                        )
                        new_cands = _sample_candidates_from_kvs(
                            model=self.model, sub_kvs=sub_kvs, sub_uids=active_uids[r0:r1], trie=self.trie,
                            item_is_ad=self.item_is_ad, n_stoch=n_stoch, include_greedy_anchor=inc_anchor,
                            top_k=self.top_k, beam_size=self.beam_size, tokens_per_item=self.tokens_per_item,
                            temperature=self.temperature, top_p=self.top_p, target_ad_slots=self.target_ad_slots,
                            ad_slot_min=self.ad_slot_min, ad_slot_max=self.ad_slot_max, ad_slot_strategy=self.ad_slot_strategy,
                            device=self.device, mmr_lambda=self.mmr_lambda, tail_item_mask=self.tail_item_mask,
                            tail_bonus=self.tail_bonus, min_tail_quota=self.min_tail_quota,
                            tail_branch_boost=self.tail_branch_boost, item_features=self.item_features,
                            item_sid_tokens=self._item_sid_tokens, candidate_offset=cand_off,
                            sub_user_features=sub_uf,
                        )
                        for u, sls in new_cands.items():
                            cands_pool[u].extend(sls)

                    sel, st = score_and_select_best_slate(
                        verifier=self.verifier, candidates_by_user={u: cands_pool[u] for u in active_uids},
                        user_features=self.user_features, item_features=self.item_features,
                        item_is_ad=self.item_is_ad, device=self.device, lambda_tts=self.lambda_tts,
                        tau_hate=self.tau_hate, ad_ratio_bounds=self.ad_ratio_bounds,
                        verifier_batch_size=verifier_batch_size,
                        anchor_index=0 if self.include_greedy_anchor else None, tau_ratio=self.tau_ratio,
                        mmr_lambda=self.mmr_lambda, tail_item_mask=self.tail_item_mask, tail_bonus=self.tail_bonus,
                        min_tail_quota=self.min_tail_quota, item_sid_tokens=self._item_sid_tokens,
                        pcoc_calibrator=self.pcoc_calibrator, user_activity_buckets=self.user_activity_buckets,
                        value_rank_alpha=self.value_rank_alpha, return_per_user_details=True,
                    )
                    total_scored += int(st["total_candidates"])
                    details = st.get("per_user_details", {})
                    elapsed_all = (time.perf_counter() - t_all_0) * 1000.0
                    over_budget = budget_ms is not None and elapsed_all >= budget_ms * total_users

                    next_active: List[int] = []
                    for pos, uid in zip(active_pos, active_uids):
                        det = details.get(uid, {})
                        cur_best = float(det.get("best_score", 0.0))
                        b_hate = float(det.get("best_hate", 1.0))
                        e_tau = float(det.get("eff_tau", self.tau_hate))
                        hate_safe = (
                            (not det.get("used_soft", True))
                            and (
                                b_hate <= e_tau * hate_ratio_thr + 1e-6
                                or b_hate <= self.tau_hate * hate_ratio_thr + 1e-6
                            )
                        )
                        quota_ok = self.min_tail_quota <= 0 or int(det.get("tail_count", 0)) >= self.min_tail_quota
                        lead_ok = float(det.get("margin", 0.0)) >= margin_thr
                        saturated = (
                            prev_n > 0
                            and uid in prev_best_score
                            and (cur_best - prev_best_score[uid]) <= margin_thr * 0.5
                        )
                        confident = hate_safe and quota_ok and (lead_ok or saturated)
                        prev_best_score[uid] = cur_best
                        if stage_n >= max_n or over_budget or confident:
                            recommendations[uid] = sel[uid]
                            used_n[uid] = int(stage_n)
                            ver_scores.append(float(det.get("best_util", det.get("best_score", 0.0))))
                            ver_hates.append(float(det.get("best_hate", 0.0)))
                            red_vals.append(float(det.get("redundancy", 0.0)))
                            tail_vals.append(float(det.get("tail_count", 0)))
                            hate_fallbacks += int(bool(det.get("used_soft", False)))
                        else:
                            next_active.append(pos)
                    active_pos = next_active
                    prev_n = stage_n

                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                dt_ms = (time.perf_counter() - t_c0) * 1000.0
                per_user_ms.extend([dt_ms / max(1, len(chunk))] * len(chunk))

        total_ms = (time.perf_counter() - t_all_0) * 1000.0
        n_sel = max(1, len(recommendations))
        avg_n = float(np.mean(list(used_n.values()))) if used_n else float(max_n)
        exit_counts = {int(s): int(sum(1 for v in used_n.values() if v == s)) for s in stage_list}
        early_rate = float(sum(1 for v in used_n.values() if v < max_n)) / float(max(1, len(used_n)))
        return recommendations, {
            "mode": "dynamic_n",
            "max_candidates": int(max_n),
            "stages": [int(s) for s in stage_list],
            "avg_n": round(avg_n, 4),
            "stage_exit_counts": exit_counts,
            "early_stop_rate": round(early_rate, 6),
            "compute_savings_pct": round((1.0 - avg_n / float(max_n)) * 100.0, 3),
            "num_users": len(recommendations),
            "total_candidates_scored": total_scored,
            "hate_fallback_users": hate_fallbacks,
            "mean_verifier_utility": round(float(np.mean(ver_scores)), 6) if ver_scores else 0.0,
            "mean_verifier_hate": round(float(np.mean(ver_hates)), 6) if ver_hates else 0.0,
            "mean_prefix_redundancy": round(float(np.mean(red_vals)), 6) if red_vals else 0.0,
            "mean_tail_items_per_slate": round(float(np.mean(tail_vals)), 6) if tail_vals else 0.0,
            "total_latency_ms": round(total_ms, 3),
            "mean_latency_ms_per_user": round(total_ms / n_sel, 4),
            "p95_latency_ms_per_user": round(float(np.percentile(per_user_ms, 95)), 4) if per_user_ms else 0.0,
        }
