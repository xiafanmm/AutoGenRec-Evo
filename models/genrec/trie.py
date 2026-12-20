"""Prefix-Tree (Trie) and KV-cached Trie-Constrained Beam Search for organic+ad mix-ranking."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from models.genrec.model import KVCache
from models.rqvae.train_rqvae import AD_TOKEN_ID, ORG_TOKEN_ID
from models.utils import amp_autocast_context


@dataclass
class _TrieNode:
    children: Dict[int, "_TrieNode"] = field(default_factory=dict)
    item_id: Optional[int] = None


class SemanticIDTrie:
    """Prefix tree storing valid variable-length Semantic IDs: [type_token, c0, ..., c_{L-1}, dedup]."""

    def __init__(self) -> None:
        self.root = _TrieNode()
        self.item_count = 0
        self.item_tokens: Dict[int, Tuple[int, ...]] = {}
        self._table_cache: Dict[Tuple[str, int, int], Tuple[torch.Tensor, torch.Tensor, List[Optional[int]]]] = {}
        self._tail_mask_cache: Dict[Tuple[str, int, int, int], torch.Tensor] = {}

    def insert(self, token_ids: Sequence[int], item_id: int) -> None:
        node = self.root
        tok_tuple = tuple(int(t) for t in token_ids)
        for t in tok_tuple:
            if t not in node.children:
                node.children[t] = _TrieNode()
            node = node.children[t]
        node.item_id = int(item_id)
        self.item_tokens[int(item_id)] = tok_tuple
        self.item_count += 1
        if self._table_cache:
            self._table_cache.clear()
        if self._tail_mask_cache:
            self._tail_mask_cache.clear()

    def get_transition_tables(
        self, vocab_size: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, List[Optional[int]]]:
        """Compile/return cached (valid_mask, next_node, leaf_item) tables on `device` for vectorized GPU decoding."""
        cache_key = (str(device), int(vocab_size), self.item_count)
        cached = self._table_cache.get(cache_key)
        if cached is not None:
            return cached

        nodes: List[_TrieNode] = []
        node_ids: Dict[int, int] = {}

        def _register(n: _TrieNode) -> int:
            nid = node_ids.get(id(n))
            if nid is None:
                nid = len(nodes)
                node_ids[id(n)] = nid
                nodes.append(n)
                for child in n.children.values():
                    _register(child)
            return nid

        _register(self.root)
        num_nodes = len(nodes)
        valid_mask = torch.zeros((num_nodes, vocab_size), dtype=torch.bool)
        next_node = torch.zeros((num_nodes, vocab_size), dtype=torch.int32)
        leaf_item: List[Optional[int]] = [None] * num_nodes

        for nid, n in enumerate(nodes):
            leaf_item[nid] = n.item_id
            for tok, child in n.children.items():
                if 0 <= tok < vocab_size:
                    valid_mask[nid, tok] = True
                    next_node[nid, tok] = node_ids[id(child)]

        tables = (valid_mask.to(device), next_node.to(device), leaf_item)
        self._table_cache[cache_key] = tables
        return tables

    def get_tail_transition_mask(
        self, tail_item_mask: np.ndarray, vocab_size: int, device: torch.device
    ) -> torch.Tensor:
        """Return cached (num_nodes, vocab_size) bool mask of transitions leading to >=1 tail item."""
        mask_arr = np.asarray(tail_item_mask, dtype=np.bool_)
        mask_key = hash(mask_arr.tobytes())
        cache_key = (str(device), int(vocab_size), self.item_count, mask_key)
        cached = self._tail_mask_cache.get(cache_key)
        if cached is not None:
            return cached

        valid_mask, next_node, leaf_item = self.get_transition_tables(vocab_size, device)
        num_nodes = valid_mask.shape[0]
        next_cpu = next_node.cpu().numpy()
        valid_cpu = valid_mask.cpu().numpy()
        n_mask = len(mask_arr)

        # Nodes are registered in pre-order DFS (parent index < child index), so reverse order is bottom-up
        node_has_tail = np.zeros(num_nodes, dtype=np.bool_)
        for nid in range(num_nodes - 1, -1, -1):
            iid = leaf_item[nid]
            if iid is not None and 0 <= int(iid) < n_mask and bool(mask_arr[int(iid)]):
                node_has_tail[nid] = True
            valid_toks = np.flatnonzero(valid_cpu[nid])
            if valid_toks.size > 0 and np.any(node_has_tail[next_cpu[nid, valid_toks]]):
                node_has_tail[nid] = True

        tail_trans = np.zeros((num_nodes, int(vocab_size)), dtype=np.bool_)
        for nid in range(num_nodes):
            valid_toks = np.flatnonzero(valid_cpu[nid])
            if valid_toks.size > 0:
                child_ids = next_cpu[nid, valid_toks]
                tail_trans[nid, valid_toks] = node_has_tail[child_ids]

        out = torch.from_numpy(tail_trans).to(device)
        self._tail_mask_cache[cache_key] = out
        return out

    def valid_next_tokens(self, prefix: Sequence[int]) -> List[int]:
        node = self.root
        for tok in prefix:
            t = int(tok)
            if t not in node.children:
                return []
            node = node.children[t]
        return list(node.children.keys())

    def lookup_item(self, token_ids: Sequence[int]) -> Optional[int]:
        node = self.root
        for tok in token_ids:
            t = int(tok)
            if t not in node.children:
                return None
            node = node.children[t]
        return node.item_id

    @classmethod
    def from_sid_payload(cls, sid_payload: Dict) -> "SemanticIDTrie":
        trie = cls()
        for rec in sid_payload["items"].values():
            trie.insert(rec["token_ids"], int(rec["item_id"]))
        return trie


def _gather_kv_cache(kvs: KVCache, beam_indices: torch.Tensor) -> KVCache:
    return [
        (k.index_select(0, beam_indices), v.index_select(0, beam_indices))
        for k, v in kvs
    ]


@torch.no_grad()
def _decode_branch_batched_users(
    model: torch.nn.Module,
    batch_kvs: KVCache,
    trie: SemanticIDTrie,
    first_token: int,
    tokens_per_item: int,
    beam_size: int,
    temperature: float,
    device: torch.device,
    batch_user_features: Optional[torch.Tensor] = None,
) -> List[List[Tuple[int, float]]]:
    """Vectorized multi-user KV-cached Trie beam search with GPU-side masking and zero inner syncs."""
    bsz = batch_kvs[0][0].shape[0]
    if first_token not in trie.root.children:
        return [[] for _ in range(bsz)]

    inv_temp = 1.0 / max(temperature, 1e-5)
    cur_kvs = batch_kvs
    cur_uf = batch_user_features
    cur_k = 1
    cur_toks = torch.full((bsz, 1), first_token, dtype=torch.long, device=device)
    cur_scores = torch.zeros((bsz, 1), dtype=torch.float32, device=device)
    cur_nodes: Optional[torch.Tensor] = None
    valid_mask: Optional[torch.Tensor] = None
    next_node: Optional[torch.Tensor] = None
    leaf_item: List[Optional[int]] = []

    with amp_autocast_context(device):
        for step in range(1, tokens_per_item):
            if cur_uf is not None:
                logits, cur_kvs = model.forward_with_cache(cur_toks, past_kvs=cur_kvs, user_features=cur_uf)
            else:
                logits, cur_kvs = model.forward_with_cache(cur_toks, past_kvs=cur_kvs)
            next_logits = logits[:, -1, :].float() * inv_temp
            vocab_size = next_logits.shape[-1]

            if valid_mask is None or next_node is None or cur_nodes is None:
                valid_mask, next_node, leaf_item = trie.get_transition_tables(vocab_size, device)
                cur_nodes = next_node[0, first_token].long().view(1, 1).expand(bsz, 1)

            log_probs = F.log_softmax(next_logits, dim=-1).view(bsz, cur_k, vocab_size)
            step_mask = valid_mask[cur_nodes]  # (B, cur_k, V)
            cand_scores = (cur_scores.unsqueeze(-1) + log_probs).masked_fill(~step_mask, float("-inf"))
            flat_scores = cand_scores.view(bsz, cur_k * vocab_size)

            next_k = min(beam_size, cur_k * vocab_size)
            top_scores, top_idx = torch.topk(flat_scores, k=next_k, dim=-1)
            parent_beam = top_idx // vocab_size
            chosen_tok = top_idx % vocab_size

            parent_node = cur_nodes.gather(1, parent_beam)
            cur_nodes = next_node[parent_node, chosen_tok].long()
            cur_scores = top_scores

            if step < tokens_per_item - 1:
                user_offsets = (torch.arange(bsz, device=device) * cur_k).unsqueeze(1)
                global_parent = (user_offsets + parent_beam).reshape(-1)
                cur_kvs = _gather_kv_cache(cur_kvs, global_parent)
                if cur_uf is not None:
                    cur_uf = cur_uf.index_select(0, global_parent)
                cur_toks = chosen_tok.reshape(bsz * next_k, 1)
            cur_k = next_k

    if cur_nodes is None:
        return [[] for _ in range(bsz)]

    final_nodes = cur_nodes.cpu().tolist()
    final_scores = cur_scores.cpu().tolist()
    all_results: List[List[Tuple[int, float]]] = []
    for u_nodes, u_scores in zip(final_nodes, final_scores):
        res: List[Tuple[int, float]] = []
        seen = set()
        for nid, sc in zip(u_nodes, u_scores):
            if not math.isfinite(sc):
                continue
            iid = leaf_item[nid]
            if iid is not None and iid not in seen:
                seen.add(iid)
                res.append((iid, float(sc)))
        all_results.append(res)
    return all_results


@torch.no_grad()
def _decode_branch_cached(
    model: torch.nn.Module,
    ctx_kvs: KVCache,
    trie: SemanticIDTrie,
    first_token: int,
    tokens_per_item: int,
    beam_size: int,
    temperature: float,
    device: torch.device,
) -> List[Tuple[int, float]]:
    """KV-cached beam search constrained to Trie paths starting with `first_token`."""
    return _decode_branch_batched_users(
        model=model,
        batch_kvs=ctx_kvs,
        trie=trie,
        first_token=first_token,
        tokens_per_item=tokens_per_item,
        beam_size=beam_size,
        temperature=temperature,
        device=device,
    )[0]


VALID_AD_SLOT_STRATEGIES = ("fixed_interleave", "late_nonconsec", "fatigue_aware")
VALID_SLOT_MODES = ("fixed_interleave", "late_nonconsec", "fatigue_aware", "learned_dynamic")


def _select_ad_positions(
    top_k: int,
    n_ads: int,
    ad_slot_strategy: str = "fixed_interleave",
    org_scores: Optional[Sequence[float]] = None,
    ad_scores: Optional[Sequence[float]] = None,
    fatigue_alpha: float = 0.15,
) -> set[int]:
    """Select non-consecutive ad slot indices under the configured slot orchestration strategy."""
    if ad_slot_strategy not in VALID_AD_SLOT_STRATEGIES:
        raise ValueError(
            f"Unsupported ad_slot_strategy={ad_slot_strategy!r}; expected one of {VALID_AD_SLOT_STRATEGIES}"
        )
    if n_ads <= 0 or top_k <= 0:
        return set()

    if ad_slot_strategy == "fixed_interleave":
        ad_positions: set[int] = set()
        if n_ads == 1:
            ad_positions.add(min(3, top_k - 1))
        else:
            step = max(2, top_k // (n_ads + 1))
            pos = step
            for _ in range(n_ads):
                while pos in ad_positions or (pos - 1) in ad_positions:
                    pos += 1
                if pos < top_k:
                    ad_positions.add(pos)
                pos += step
        return ad_positions

    if ad_slot_strategy == "late_nonconsec":
        # Place ads as late as possible while remaining strictly non-consecutive (e.g. {7, 9} for K=10, n=2)
        ad_positions = set()
        pos = top_k - 1
        while len(ad_positions) < n_ads and pos >= 0:
            ad_positions.add(pos)
            pos -= 2
        return ad_positions

    # fatigue_aware: evaluate valid non-consecutive layouts using analytical fatigue + ad-density proxy
    min_start = 1 if top_k > n_ads else 0
    candidate_positions = list(range(min_start, top_k))
    valid_layouts: List[Tuple[int, ...]] = []
    for comb in combinations(candidate_positions, n_ads):
        if all(comb[i + 1] - comb[i] >= 2 for i in range(len(comb) - 1)):
            valid_layouts.append(comb)
    if not valid_layouts:
        return _select_ad_positions(top_k, n_ads, ad_slot_strategy="late_nonconsec")

    n_org = max(0, top_k - n_ads)
    if org_scores and len(org_scores) >= n_org and n_org > 0:
        s_o = list(org_scores[:n_org])
        m_o = max(s_o)
        w_org = [math.exp(max(-10.0, min(0.0, v - m_o))) for v in s_o]
    else:
        w_org = [1.0 - 0.05 * i for i in range(n_org)]

    if ad_scores and len(ad_scores) >= n_ads:
        s_a = list(ad_scores[:n_ads])
        m_a = max(s_a)
        w_ad = [math.exp(max(-10.0, min(0.0, v - m_a))) for v in s_a]
    else:
        w_ad = [1.0 - 0.05 * i for i in range(n_ads)]

    best_layout = valid_layouts[-1]
    best_score = -1e18
    for layout in valid_layouts:
        ad_set = set(layout)
        ads_so_far = 0
        org_idx = 0
        ad_idx = 0
        score = 0.0
        for pos in range(top_k):
            fat = math.exp(-fatigue_alpha * ads_so_far)
            if pos in ad_set:
                dens = ads_so_far / max(1, pos)
                score += w_ad[ad_idx] * fat - 0.32 * dens
                ad_idx += 1
                ads_so_far += 1
            else:
                if org_idx < len(w_org):
                    score += w_org[org_idx] * fat
                org_idx += 1
        if score > best_score:
            best_score = score
            best_layout = layout
    return set(best_layout)


def _interleave_mix_slate(
    org_cands: List[Tuple[int, float]],
    ad_cands: List[Tuple[int, float]],
    top_k: int,
    target_ad_slots: int,
    ad_slot_min: int,
    ad_slot_max: int,
    ad_slot_strategy: str = "fixed_interleave",
    fatigue_alpha: float = 0.15,
    tail_item_mask: Optional[np.ndarray] = None,
    tail_boost: float = 0.0,
) -> List[int]:
    n_ads = min(len(ad_cands), max(ad_slot_min, min(ad_slot_max, target_ad_slots)))
    n_org = max(0, top_k - n_ads)
    eff_org_cands = org_cands
    if float(tail_boost) > 0.0 and tail_item_mask is not None and org_cands:
        tb = float(tail_boost)
        n_mask = len(tail_item_mask)
        eff_org_cands = sorted(
            org_cands,
            key=lambda p: float(p[1]) + (tb if (0 <= int(p[0]) < n_mask and bool(tail_item_mask[int(p[0])])) else 0.0),
            reverse=True,
        )
    selected_org = [iid for iid, _ in eff_org_cands[:n_org]]
    selected_ads = [iid for iid, _ in ad_cands[:n_ads]]

    if not selected_ads:
        return selected_org[:top_k]

    ad_positions = _select_ad_positions(
        top_k=top_k,
        n_ads=len(selected_ads),
        ad_slot_strategy=ad_slot_strategy,
        org_scores=[sc for _, sc in eff_org_cands[:n_org]],
        ad_scores=[sc for _, sc in ad_cands[:n_ads]],
        fatigue_alpha=fatigue_alpha,
    )

    slate: List[int] = []
    org_idx = 0
    ad_idx = 0
    for slot in range(top_k):
        if slot in ad_positions and ad_idx < len(selected_ads):
            slate.append(selected_ads[ad_idx])
            ad_idx += 1
        elif org_idx < len(selected_org):
            slate.append(selected_org[org_idx])
            org_idx += 1
        elif ad_idx < len(selected_ads):
            slate.append(selected_ads[ad_idx])
            ad_idx += 1

    return slate[:top_k]


def _trim_kv_cache(kvs: KVCache, max_len: int) -> KVCache:
    cur_len = kvs[0][0].shape[2]
    if cur_len <= max_len:
        return kvs
    keep = max(1, int(max_len))
    return [(k[:, :, -keep:, :].contiguous(), v[:, :, -keep:, :].contiguous()) for k, v in kvs]


def _pick_unused_candidate(
    cands: Sequence[Tuple[int, float]],
    used: set[int],
    tail_item_mask: Optional[np.ndarray] = None,
    tail_boost: float = 0.0,
    stochastic: bool = False,
    temperature: float = 1.0,
) -> Optional[int]:
    ordered = cands
    if float(tail_boost) > 0.0 and tail_item_mask is not None and cands:
        tb = float(tail_boost)
        n_m = len(tail_item_mask)
        ordered = sorted(
            cands,
            key=lambda p: float(p[1]) + (tb if (0 <= int(p[0]) < n_m and bool(tail_item_mask[int(p[0])])) else 0.0),
            reverse=True,
        )
    avail = [(int(iid), float(sc)) for iid, sc in ordered if int(iid) not in used]
    if not avail:
        return None
    if stochastic and len(avail) > 1:
        sc_t = torch.tensor([s for _, s in avail], dtype=torch.float32) / max(float(temperature), 1e-4)
        probs = F.softmax(sc_t - sc_t.max(), dim=0)
        idx = int(torch.multinomial(probs, num_samples=1).item())
        return avail[idx][0]
    return avail[0][0]


@torch.no_grad()
def _decode_learned_dynamic_chunk(
    model: torch.nn.Module,
    init_logits: torch.Tensor,
    init_kvs: KVCache,
    trie: SemanticIDTrie,
    top_k: int,
    beam_size: int,
    tokens_per_item: int,
    temperature: float,
    ad_slot_min: int,
    ad_slot_max: int,
    device: torch.device,
    ad_ratio_max: float = 0.20,
    ad_logit_bias: float = 0.0,
    stochastic: bool = False,
    batch_user_features: Optional[torch.Tensor] = None,
    tail_item_mask: Optional[np.ndarray] = None,
    tail_boost: float = 0.0,
) -> List[List[int]]:
    """Autoregressive slot-by-slot decoder where model <AD>/<ORG> probabilities decide ad positions.

    Hard guardrails enforced at every slot:
      1) ad_ratio <= ad_ratio_max (default 0.20) and ads_placed <= ad_slot_max
      2) zero consecutive ads (never <AD> immediately after <AD>)
      3) ad_slot_min floor respected when feasible without consecutive ads
    """
    bsz = init_kvs[0][0].shape[0]
    max_ads = min(int(ad_slot_max), int(math.floor(float(ad_ratio_max) * top_k + 1e-9)))
    max_ads = max(0, max_ads)
    min_ads = max(0, min(int(ad_slot_min), max_ads))
    has_ad_branch = AD_TOKEN_ID in trie.root.children
    has_org_branch = ORG_TOKEN_ID in trie.root.children
    slot_beam = max(int(beam_size), top_k + 2)
    inv_temp = 1.0 / max(float(temperature), 1e-4)

    cur_logits = init_logits[:, -1, :].float()
    cur_kvs = init_kvs
    slates: List[List[int]] = [[] for _ in range(bsz)]
    used_sets: List[set[int]] = [set() for _ in range(bsz)]
    ads_placed = [0] * bsz
    prev_was_ad = [False] * bsz

    for slot in range(top_k):
        cur_kvs = _trim_kv_cache(cur_kvs, max(1, model.max_seq_len - tokens_per_item))
        rem_after = top_k - slot - 1
        max_rem_ads_if_org = (rem_after + 1) // 2

        org_l = cur_logits[:, ORG_TOKEN_ID].cpu().tolist()
        ad_l = cur_logits[:, AD_TOKEN_ID].cpu().tolist()
        want_ad = [False] * bsz
        for u in range(bsz):
            can_ad = (not prev_was_ad[u]) and (ads_placed[u] < max_ads) and has_ad_branch
            must_ad = can_ad and (ads_placed[u] < min_ads) and (max_rem_ads_if_org < (min_ads - ads_placed[u]))
            if must_ad or (can_ad and not has_org_branch):
                want_ad[u] = True
            elif can_ad:
                diff = (ad_l[u] + float(ad_logit_bias)) - org_l[u]
                if stochastic:
                    p_ad = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, diff * inv_temp))))
                    want_ad[u] = bool(torch.rand((), device="cpu").item() < p_ad)
                else:
                    want_ad[u] = diff > 0.0

        org_idx = [u for u in range(bsz) if not want_ad[u]]
        ad_idx = [u for u in range(bsz) if want_ad[u]]
        chosen_ids: List[Optional[int]] = [None] * bsz
        chosen_is_ad = [False] * bsz

        for group_idx, first_tok, is_ad_grp in (
            (org_idx, ORG_TOKEN_ID, False),
            (ad_idx, AD_TOKEN_ID, True),
        ):
            if not group_idx:
                continue
            idx_t = torch.tensor(group_idx, dtype=torch.long, device=device)
            sub_kvs = _gather_kv_cache(cur_kvs, idx_t)
            sub_uf = batch_user_features.index_select(0, idx_t) if batch_user_features is not None else None
            cands_grp = _decode_branch_batched_users(
                model=model, batch_kvs=sub_kvs, trie=trie, first_token=first_tok,
                tokens_per_item=tokens_per_item, beam_size=slot_beam, temperature=temperature,
                device=device, batch_user_features=sub_uf,
            )
            for u, cands in zip(group_idx, cands_grp):
                pick = _pick_unused_candidate(
                    cands, used_sets[u],
                    tail_item_mask=None if is_ad_grp else tail_item_mask,
                    tail_boost=0.0 if is_ad_grp else tail_boost,
                    stochastic=stochastic,
                    temperature=temperature,
                )
                if pick is not None:
                    chosen_ids[u] = pick
                    chosen_is_ad[u] = is_ad_grp

        # Fallback if any user's chosen branch had all candidates exhausted
        fallback_toks: List[Tuple[int, ...]] = []
        for u in range(bsz):
            if chosen_ids[u] is None:
                for iid, toks in trie.item_tokens.items():
                    if iid in used_sets[u]:
                        continue
                    is_a = toks[0] == AD_TOKEN_ID
                    if is_a and (prev_was_ad[u] or ads_placed[u] >= max_ads):
                        continue
                    chosen_ids[u] = iid
                    chosen_is_ad[u] = is_a
                    break
            if chosen_ids[u] is not None:
                iid = int(chosen_ids[u])
                slates[u].append(iid)
                used_sets[u].add(iid)
                if chosen_is_ad[u]:
                    ads_placed[u] += 1
                    prev_was_ad[u] = True
                else:
                    prev_was_ad[u] = False
                fallback_toks.append(trie.item_tokens[iid])
            else:
                fallback_toks.append((ORG_TOKEN_ID,) * tokens_per_item)

        if slot < top_k - 1:
            step_toks = torch.tensor(fallback_toks, dtype=torch.long, device=device)
            with amp_autocast_context(device):
                if batch_user_features is not None:
                    out_l, cur_kvs = model.forward_with_cache(
                        step_toks, past_kvs=cur_kvs, user_features=batch_user_features
                    )
                else:
                    out_l, cur_kvs = model.forward_with_cache(step_toks, past_kvs=cur_kvs)
            cur_logits = out_l[:, -1, :].float()

    return slates


@torch.no_grad()
def trie_constrained_mix_decode(
    model: torch.nn.Module,
    context_tokens: List[int],
    trie: SemanticIDTrie,
    top_k: int = 10,
    beam_size: int = 16,
    tokens_per_item: int = 5,
    temperature: float = 1.0,
    target_ad_slots: int = 2,
    ad_slot_min: int = 1,
    ad_slot_max: int = 2,
    device: torch.device | None = None,
    ad_slot_strategy: str = "fixed_interleave",
    user_feature: Optional[Any] = None,
    feedback_tokens: Optional[Sequence[int]] = None,
    slot_mode: Optional[str] = None,
    ad_ratio_max: float = 0.20,
    ad_logit_bias: float = 0.0,
) -> List[int]:
    """Decode Top-K mix-ranked slate (organic + ad) using shared KV-cache prefill."""
    model.eval()
    dev = device or next(model.parameters()).device
    eff_mode = str(slot_mode or ad_slot_strategy)
    if eff_mode not in VALID_SLOT_MODES:
        raise ValueError(f"Unsupported slot_mode={eff_mode!r}; expected one of {VALID_SLOT_MODES}")

    ctx_reserve = top_k * tokens_per_item if eff_mode == "learned_dynamic" else tokens_per_item
    max_ctx = max(1, model.max_seq_len - ctx_reserve)
    base_ctx = context_tokens[-max_ctx:]
    ctx_inp = torch.tensor([base_ctx], dtype=torch.long, device=dev)
    fb_t = None
    if feedback_tokens is not None and bool(getattr(model, "use_dual_feedback_tokens", False)):
        fb_t = torch.tensor([list(feedback_tokens)[-len(base_ctx) :]], dtype=torch.long, device=dev)
    uf_dim = int(getattr(model, "user_feat_dim", 0))
    uf_t = None
    if user_feature is not None and uf_dim > 0:
        uf_t = torch.as_tensor(user_feature, dtype=torch.float32, device=dev)
        if uf_t.ndim == 1:
            uf_t = uf_t.unsqueeze(0)
        uf_t = uf_t[:, :uf_dim]
    decode_uf = uf_t
    with amp_autocast_context(dev):
        if uf_t is not None or fb_t is not None:
            init_logits, ctx_kvs = model.forward_with_cache(
                ctx_inp, past_kvs=None, user_features=uf_t, feedback_ids=fb_t
            )
        else:
            init_logits, ctx_kvs = model.forward_with_cache(ctx_inp, past_kvs=None)

    if eff_mode == "learned_dynamic":
        return _decode_learned_dynamic_chunk(
            model=model, init_logits=init_logits, init_kvs=ctx_kvs, trie=trie,
            top_k=top_k, beam_size=beam_size, tokens_per_item=tokens_per_item,
            temperature=temperature, ad_slot_min=ad_slot_min, ad_slot_max=ad_slot_max,
            device=dev, ad_ratio_max=ad_ratio_max, ad_logit_bias=ad_logit_bias,
            stochastic=False, batch_user_features=decode_uf,
        )[0]

    org_cands = _decode_branch_batched_users(
        model=model,
        batch_kvs=ctx_kvs,
        trie=trie,
        first_token=ORG_TOKEN_ID,
        tokens_per_item=tokens_per_item,
        beam_size=max(beam_size, top_k),
        temperature=temperature,
        device=dev,
        batch_user_features=decode_uf,
    )[0]
    ad_cands = _decode_branch_batched_users(
        model=model,
        batch_kvs=ctx_kvs,
        trie=trie,
        first_token=AD_TOKEN_ID,
        tokens_per_item=tokens_per_item,
        beam_size=max(beam_size, target_ad_slots + 2),
        temperature=temperature,
        device=dev,
        batch_user_features=decode_uf,
    )[0]

    return _interleave_mix_slate(
        org_cands=org_cands,
        ad_cands=ad_cands,
        top_k=top_k,
        target_ad_slots=target_ad_slots,
        ad_slot_min=ad_slot_min,
        ad_slot_max=ad_slot_max,
        ad_slot_strategy=ad_slot_strategy,
    )


@torch.no_grad()
def trie_constrained_mix_decode_batch(
    model: torch.nn.Module,
    user_contexts: Dict[int, List[int]],
    trie: SemanticIDTrie,
    top_k: int = 10,
    beam_size: int = 16,
    tokens_per_item: int = 5,
    temperature: float = 1.0,
    target_ad_slots: int = 2,
    ad_slot_min: int = 1,
    ad_slot_max: int = 2,
    device: torch.device | None = None,
    prefill_batch_size: int = 64,
    ad_slot_strategy: str = "fixed_interleave",
    max_decode_beams: int = 1024,
    user_features: Optional[np.ndarray] = None,
    tail_item_mask: Optional[np.ndarray] = None,
    tail_boost: float = 0.0,
    user_feedback_contexts: Optional[Dict[int, List[int]]] = None,
    slot_mode: Optional[str] = None,
    ad_ratio_max: float = 0.20,
    ad_logit_bias: float = 0.0,
) -> Dict[int, List[int]]:
    """Batch-prefill and vectorized multi-user KV-cached Trie beam search grouped by context length."""
    model.eval()
    dev = device or next(model.parameters()).device
    eff_mode = str(slot_mode or ad_slot_strategy)
    if eff_mode not in VALID_SLOT_MODES:
        raise ValueError(f"Unsupported slot_mode={eff_mode!r}; expected one of {VALID_SLOT_MODES}")
    ctx_reserve = top_k * tokens_per_item if eff_mode == "learned_dynamic" else tokens_per_item
    max_ctx = max(1, model.max_seq_len - ctx_reserve)
    org_beam = max(beam_size, top_k)
    ad_beam = max(beam_size, target_ad_slots + 2)
    decode_chunk_size = max(1, min(prefill_batch_size, max_decode_beams // max(1, max(org_beam, ad_beam))))
    uf_dim = int(getattr(model, "user_feat_dim", 0))
    use_uf = user_features is not None and uf_dim > 0
    use_gate = use_uf and bool(getattr(model, "use_pepnet_gate", False))
    use_fb = user_feedback_contexts is not None and bool(getattr(model, "use_dual_feedback_tokens", False))

    # Group users by clipped context length for padding-free exact batched prefill + decode
    by_len: Dict[int, List[Tuple[int, List[int]]]] = {}
    for uid, ctx in user_contexts.items():
        clipped = ctx[-max_ctx:]
        by_len.setdefault(len(clipped), []).append((uid, clipped))

    results: Dict[int, List[int]] = {}
    for _seq_len, entries in by_len.items():
        for start in range(0, len(entries), prefill_batch_size):
            chunk = entries[start : start + prefill_batch_size]
            batch_inp = torch.tensor([c for _, c in chunk], dtype=torch.long, device=dev)
            batch_uf: Optional[torch.Tensor] = None
            batch_fb: Optional[torch.Tensor] = None
            if use_fb and user_feedback_contexts is not None:
                fb_rows = [
                    (user_feedback_contexts.get(uid, [0] * len(c))[-len(c) :] if len(user_feedback_contexts.get(uid, [])) >= len(c) else [0] * len(c))
                    for uid, c in chunk
                ]
                batch_fb = torch.tensor(fb_rows, dtype=torch.long, device=dev)
            with amp_autocast_context(dev):
                if use_uf and user_features is not None:
                    uids_chunk = [uid for uid, _ in chunk]
                    batch_uf = torch.from_numpy(
                        np.asarray(user_features[uids_chunk, :uf_dim], dtype=np.float32)
                    ).to(dev)
                    batch_logits, batch_kvs = model.forward_with_cache(
                        batch_inp, past_kvs=None, user_features=batch_uf, feedback_ids=batch_fb
                    )
                elif batch_fb is not None:
                    batch_logits, batch_kvs = model.forward_with_cache(batch_inp, past_kvs=None, feedback_ids=batch_fb)
                else:
                    batch_logits, batch_kvs = model.forward_with_cache(batch_inp, past_kvs=None)

            for d_start in range(0, len(chunk), decode_chunk_size):
                d_end = min(d_start + decode_chunk_size, len(chunk))
                sub_chunk = chunk[d_start:d_end]
                if d_start == 0 and d_end == len(chunk):
                    sub_kvs = batch_kvs
                    sub_uf = batch_uf
                    sub_logits = batch_logits
                else:
                    sub_kvs = [(k[d_start:d_end], v[d_start:d_end]) for k, v in batch_kvs]
                    sub_uf = batch_uf[d_start:d_end] if batch_uf is not None else None
                    sub_logits = batch_logits[d_start:d_end]

                if eff_mode == "learned_dynamic":
                    dyn_slates = _decode_learned_dynamic_chunk(
                        model=model, init_logits=sub_logits, init_kvs=sub_kvs, trie=trie,
                        top_k=top_k, beam_size=beam_size, tokens_per_item=tokens_per_item,
                        temperature=temperature, ad_slot_min=ad_slot_min, ad_slot_max=ad_slot_max,
                        device=dev, ad_ratio_max=ad_ratio_max, ad_logit_bias=ad_logit_bias,
                        stochastic=False, batch_user_features=sub_uf,
                        tail_item_mask=tail_item_mask, tail_boost=tail_boost,
                    )
                    for (uid, _ctx), sl in zip(sub_chunk, dyn_slates):
                        results[uid] = sl
                    continue

                org_cands_batch = _decode_branch_batched_users(
                    model=model,
                    batch_kvs=sub_kvs,
                    trie=trie,
                    first_token=ORG_TOKEN_ID,
                    tokens_per_item=tokens_per_item,
                    beam_size=org_beam,
                    temperature=temperature,
                    device=dev,
                    batch_user_features=sub_uf,
                )
                ad_cands_batch = _decode_branch_batched_users(
                    model=model,
                    batch_kvs=sub_kvs,
                    trie=trie,
                    first_token=AD_TOKEN_ID,
                    tokens_per_item=tokens_per_item,
                    beam_size=ad_beam,
                    temperature=temperature,
                    device=dev,
                    batch_user_features=sub_uf,
                )
                for (uid, _ctx), org_cands, ad_cands in zip(sub_chunk, org_cands_batch, ad_cands_batch):
                    results[uid] = _interleave_mix_slate(
                        org_cands=org_cands,
                        ad_cands=ad_cands,
                        top_k=top_k,
                        target_ad_slots=target_ad_slots,
                        ad_slot_min=ad_slot_min,
                        ad_slot_max=ad_slot_max,
                        ad_slot_strategy=ad_slot_strategy,
                        tail_item_mask=tail_item_mask,
                        tail_boost=tail_boost,
                    )
    return results
