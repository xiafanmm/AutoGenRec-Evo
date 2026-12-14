"""Prefix-Tree (Trie) and KV-cached Trie-Constrained Beam Search for organic+ad mix-ranking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from models.genrec.model import KVCache
from models.rqvae.train_rqvae import AD_TOKEN_ID, ORG_TOKEN_ID


@dataclass
class _TrieNode:
    children: Dict[int, "_TrieNode"] = field(default_factory=dict)
    item_id: Optional[int] = None


class SemanticIDTrie:
    """Prefix tree storing valid 5-token Semantic IDs: [type_token, c0, c1, c2, c3]."""

    def __init__(self) -> None:
        self.root = _TrieNode()
        self.item_count = 0

    def insert(self, token_ids: Sequence[int], item_id: int) -> None:
        node = self.root
        for tok in token_ids:
            t = int(tok)
            if t not in node.children:
                node.children[t] = _TrieNode()
            node = node.children[t]
        node.item_id = int(item_id)
        self.item_count += 1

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
    if first_token not in trie.valid_next_tokens([]):
        return []

    beams: List[Tuple[List[int], float]] = [([first_token], 0.0)]
    cur_kvs = ctx_kvs
    cur_toks = torch.tensor([[first_token]], dtype=torch.long, device=device)

    for _step in range(1, tokens_per_item):
        logits, cur_kvs = model.forward_with_cache(cur_toks, past_kvs=cur_kvs)
        next_logits = logits[:, -1, :] / max(temperature, 1e-5)
        log_probs = F.log_softmax(next_logits, dim=-1).cpu()

        # Candidate tuple: (parent_beam_idx, new_prefix, new_score)
        candidates: List[Tuple[int, List[int], float]] = []
        for b_idx, (prefix, score) in enumerate(beams):
            valid_toks = trie.valid_next_tokens(prefix)
            if not valid_toks:
                continue
            for tok in valid_toks:
                candidates.append(
                    (b_idx, prefix + [tok], score + float(log_probs[b_idx, tok].item()))
                )

        if not candidates:
            break
        candidates.sort(key=lambda x: x[2], reverse=True)
        selected = candidates[:beam_size]

        parent_idx = torch.tensor([c[0] for c in selected], dtype=torch.long, device=device)
        cur_kvs = _gather_kv_cache(cur_kvs, parent_idx)
        cur_toks = torch.tensor([[c[1][-1]] for c in selected], dtype=torch.long, device=device)
        beams = [(c[1], c[2]) for c in selected]

    results: List[Tuple[int, float]] = []
    seen = set()
    for prefix, score in beams:
        iid = trie.lookup_item(prefix)
        if iid is not None and iid not in seen:
            seen.add(iid)
            results.append((iid, score))
    return results


def _interleave_mix_slate(
    org_cands: List[Tuple[int, float]],
    ad_cands: List[Tuple[int, float]],
    top_k: int,
    target_ad_slots: int,
    ad_slot_min: int,
    ad_slot_max: int,
) -> List[int]:
    n_ads = min(len(ad_cands), max(ad_slot_min, min(ad_slot_max, target_ad_slots)))
    n_org = max(0, top_k - n_ads)
    selected_org = [iid for iid, _ in org_cands[:n_org]]
    selected_ads = [iid for iid, _ in ad_cands[:n_ads]]

    if not selected_ads:
        return selected_org[:top_k]

    ad_positions = set()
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
) -> List[int]:
    """Decode Top-K mix-ranked slate (organic + ad) using shared KV-cache prefill."""
    model.eval()
    dev = device or next(model.parameters()).device

    max_ctx = max(1, model.max_seq_len - tokens_per_item)
    base_ctx = context_tokens[-max_ctx:]
    ctx_inp = torch.tensor([base_ctx], dtype=torch.long, device=dev)
    _, ctx_kvs = model.forward_with_cache(ctx_inp, past_kvs=None)

    org_cands = _decode_branch_cached(
        model=model,
        ctx_kvs=ctx_kvs,
        trie=trie,
        first_token=ORG_TOKEN_ID,
        tokens_per_item=tokens_per_item,
        beam_size=max(beam_size, top_k),
        temperature=temperature,
        device=dev,
    )
    ad_cands = _decode_branch_cached(
        model=model,
        ctx_kvs=ctx_kvs,
        trie=trie,
        first_token=AD_TOKEN_ID,
        tokens_per_item=tokens_per_item,
        beam_size=max(beam_size, target_ad_slots + 2),
        temperature=temperature,
        device=dev,
    )

    return _interleave_mix_slate(
        org_cands=org_cands,
        ad_cands=ad_cands,
        top_k=top_k,
        target_ad_slots=target_ad_slots,
        ad_slot_min=ad_slot_min,
        ad_slot_max=ad_slot_max,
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
) -> Dict[int, List[int]]:
    """Batch-prefill users grouped by exact context length, then run KV-cached Trie beam search."""
    model.eval()
    dev = device or next(model.parameters()).device
    max_ctx = max(1, model.max_seq_len - tokens_per_item)

    # Group users by clipped context length for padding-free exact batched prefill
    by_len: Dict[int, List[Tuple[int, List[int]]]] = {}
    for uid, ctx in user_contexts.items():
        clipped = ctx[-max_ctx:]
        by_len.setdefault(len(clipped), []).append((uid, clipped))

    results: Dict[int, List[int]] = {}
    for _seq_len, entries in by_len.items():
        for start in range(0, len(entries), prefill_batch_size):
            chunk = entries[start : start + prefill_batch_size]
            batch_inp = torch.tensor([c for _, c in chunk], dtype=torch.long, device=dev)
            _, batch_kvs = model.forward_with_cache(batch_inp, past_kvs=None)

            for local_i, (uid, _ctx) in enumerate(chunk):
                idx_t = torch.tensor([local_i], dtype=torch.long, device=dev)
                u_kvs = _gather_kv_cache(batch_kvs, idx_t)
                org_cands = _decode_branch_cached(
                    model=model,
                    ctx_kvs=u_kvs,
                    trie=trie,
                    first_token=ORG_TOKEN_ID,
                    tokens_per_item=tokens_per_item,
                    beam_size=max(beam_size, top_k),
                    temperature=temperature,
                    device=dev,
                )
                ad_cands = _decode_branch_cached(
                    model=model,
                    ctx_kvs=u_kvs,
                    trie=trie,
                    first_token=AD_TOKEN_ID,
                    tokens_per_item=tokens_per_item,
                    beam_size=max(beam_size, target_ad_slots + 2),
                    temperature=temperature,
                    device=dev,
                )
                results[uid] = _interleave_mix_slate(
                    org_cands=org_cands,
                    ad_cands=ad_cands,
                    top_k=top_k,
                    target_ad_slots=target_ad_slots,
                    ad_slot_min=ad_slot_min,
                    ad_slot_max=ad_slot_max,
                )
    return results
