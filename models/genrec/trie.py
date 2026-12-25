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
        self._chain_cache: Dict[Tuple[str, int, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._tail_mask_cache: Dict[Tuple[str, int, int, int], torch.Tensor] = {}
        self._branch_counts: Dict[int, int] = {}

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
        if tok_tuple:
            self._branch_counts[tok_tuple[0]] = self._branch_counts.get(tok_tuple[0], 0) + 1
        if self._table_cache:
            self._table_cache.clear()
        if self._chain_cache:
            self._chain_cache.clear()
        if self._tail_mask_cache:
            self._tail_mask_cache.clear()

    def count_branch_items(self, first_token: int) -> int:
        """Return exact number of items registered under `first_token` (e.g. AD_TOKEN_ID)."""
        return int(self._branch_counts.get(int(first_token), 0))

    def get_chain_tables(
        self, vocab_size: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compile/return cached single-child chain tables (is_chain, chain_len, chain_leaf, chain_toks)."""
        cache_key = (str(device), int(vocab_size), self.item_count)
        cached = self._chain_cache.get(cache_key)
        if cached is not None:
            return cached

        valid_mask, next_node, leaf_item = self.get_transition_tables(vocab_size, device)
        valid_cpu = valid_mask.cpu().numpy()
        next_cpu = next_node.cpu().numpy()
        num_nodes = valid_cpu.shape[0]
        is_chain = np.zeros(num_nodes, dtype=np.bool_)
        chain_len = np.zeros(num_nodes, dtype=np.int32)
        chain_leaf = np.zeros(num_nodes, dtype=np.int64)
        chain_toks_list: List[List[int]] = [[] for _ in range(num_nodes)]

        # Pre-order DFS registration guarantees parent < child, so reverse pass is strictly bottom-up
        for nid in range(num_nodes - 1, -1, -1):
            children = np.flatnonzero(valid_cpu[nid])
            if children.size == 0:
                if leaf_item[nid] is not None:
                    is_chain[nid] = True
                    chain_len[nid] = 0
                    chain_leaf[nid] = nid
            elif children.size == 1 and leaf_item[nid] is None:
                tok = int(children[0])
                child = int(next_cpu[nid, tok])
                if is_chain[child]:
                    is_chain[nid] = True
                    chain_len[nid] = chain_len[child] + 1
                    chain_leaf[nid] = chain_leaf[child]
                    chain_toks_list[nid] = [tok] + chain_toks_list[child]

        max_d = max(1, int(chain_len.max()) if num_nodes > 0 else 1)
        chain_toks = np.zeros((num_nodes, max_d), dtype=np.int64)
        for nid, toks in enumerate(chain_toks_list):
            if toks:
                chain_toks[nid, : len(toks)] = toks

        res = (
            torch.from_numpy(is_chain).to(device),
            torch.from_numpy(chain_len).to(device),
            torch.from_numpy(chain_leaf).to(device),
            torch.from_numpy(chain_toks).to(device),
        )
        self._chain_cache[cache_key] = res
        return res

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
    renormalize_masked_log_softmax: bool = False,
    renorm_start_step: int = 1,
    fine_temperature: float = 1.0,
) -> List[List[Tuple[int, float]]]:
    """Vectorized multi-user KV-cached Trie beam search with Split-Prefix zero-copy KV & single-child chain collapse."""
    bsz = batch_kvs[0][0].shape[0]
    if first_token not in trie.root.children:
        return [[] for _ in range(bsz)]

    branch_total = trie.count_branch_items(first_token)
    eff_beam = min(int(beam_size), max(1, branch_total)) if branch_total > 0 else int(beam_size)
    inv_temp = 1.0 / max(temperature, 1e-5)
    use_split = hasattr(model, "forward_split_prefix")
    prefix_kvs = batch_kvs
    gen_kvs: Optional[KVCache] = None
    cur_kvs = batch_kvs
    cur_uf = batch_user_features
    cur_k = 1
    cur_toks = torch.full((bsz, 1), first_token, dtype=torch.long, device=device)
    cur_scores = torch.zeros((bsz, 1), dtype=torch.float32, device=device)
    cur_nodes: Optional[torch.Tensor] = None
    valid_mask: Optional[torch.Tensor] = None
    next_node: Optional[torch.Tensor] = None
    leaf_item: List[Optional[int]] = []
    chain_tables: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None

    with amp_autocast_context(device, allow_fp16=True):
        for step in range(1, tokens_per_item):
            if use_split:
                logits, gen_kvs = model.forward_split_prefix(
                    cur_toks, prefix_kvs=prefix_kvs, gen_kvs=gen_kvs,
                    group_size=cur_k, user_features=batch_user_features, use_cache=True,
                )
            elif cur_uf is not None:
                logits, cur_kvs = model.forward_with_cache(cur_toks, past_kvs=cur_kvs, user_features=cur_uf)
            else:
                logits, cur_kvs = model.forward_with_cache(cur_toks, past_kvs=cur_kvs)
            next_logits = logits[:, -1, :].float() * inv_temp
            vocab_size = next_logits.shape[-1]

            if valid_mask is None or next_node is None or cur_nodes is None:
                valid_mask, next_node, leaf_item = trie.get_transition_tables(vocab_size, device)
                cur_nodes = next_node[0, first_token].long().view(1, 1).expand(bsz, 1)

            step_mask = valid_mask[cur_nodes]  # (B, cur_k, V)
            if renormalize_masked_log_softmax and step >= int(renorm_start_step):
                logits_view = next_logits.view(bsz, cur_k, vocab_size)
                if float(fine_temperature) != 1.0:
                    logits_view = logits_view / max(float(fine_temperature), 1e-5)
                has_valid = step_mask.any(dim=-1, keepdim=True)
                masked_logits = logits_view.masked_fill(~step_mask, float("-inf"))
                safe_logits = torch.where(has_valid, masked_logits, torch.zeros_like(masked_logits))
                log_probs = F.log_softmax(safe_logits, dim=-1)
            else:
                log_probs = F.log_softmax(next_logits, dim=-1).view(bsz, cur_k, vocab_size)
            cand_scores = (cur_scores.unsqueeze(-1) + log_probs).masked_fill(~step_mask, float("-inf"))
            flat_scores = cand_scores.view(bsz, cur_k * vocab_size)

            next_k = min(eff_beam, cur_k * vocab_size)
            top_scores, top_idx = torch.topk(flat_scores, k=next_k, dim=-1)
            parent_beam = top_idx // vocab_size
            chosen_tok = top_idx % vocab_size

            parent_node = cur_nodes.gather(1, parent_beam)
            cur_nodes = next_node[parent_node, chosen_tok].long()
            cur_scores = top_scores

            rem_steps = tokens_per_item - 1 - step
            if rem_steps > 0:
                user_offsets = (torch.arange(bsz, device=device) * cur_k).unsqueeze(1)
                global_parent = (user_offsets + parent_beam).reshape(-1)
                if use_split:
                    assert gen_kvs is not None
                    gen_kvs = _gather_kv_cache(gen_kvs, global_parent)
                else:
                    cur_kvs = _gather_kv_cache(cur_kvs, global_parent)
                    if cur_uf is not None:
                        cur_uf = cur_uf.index_select(0, global_parent)

                # Exact Trie single-child chain collapse: parallel-score remaining deterministic suffix in 1 pass
                if use_split and rem_steps >= 2:
                    if chain_tables is None:
                        chain_tables = trie.get_chain_tables(vocab_size, device)
                    is_chain, chain_len, chain_leaf, chain_toks = chain_tables
                    active_m = torch.isfinite(cur_scores)
                    if bool(((is_chain[cur_nodes] & (chain_len[cur_nodes] == rem_steps)) | ~active_m).all().item()):
                        if renormalize_masked_log_softmax and (step + 1) >= int(renorm_start_step):
                            cur_nodes = torch.where(active_m, chain_leaf[cur_nodes], cur_nodes)
                            break
                        suffix = chain_toks[cur_nodes, :rem_steps]  # (B, next_k, rem_steps)
                        chain_inps = torch.cat([chosen_tok.unsqueeze(-1), suffix[:, :, :-1]], dim=-1).reshape(
                            bsz * next_k, rem_steps
                        )
                        logits_c, _ = model.forward_split_prefix(
                            chain_inps, prefix_kvs=prefix_kvs, gen_kvs=gen_kvs,
                            group_size=next_k, user_features=batch_user_features, use_cache=False,
                        )
                        lp_c = F.log_softmax(logits_c.float() * inv_temp, dim=-1)
                        delta_sc = lp_c.gather(-1, suffix.reshape(bsz * next_k, rem_steps, 1)).squeeze(-1).sum(dim=-1)
                        cur_scores = torch.where(active_m, cur_scores + delta_sc.view(bsz, next_k), cur_scores)
                        cur_nodes = torch.where(active_m, chain_leaf[cur_nodes], cur_nodes)
                        sort_idx = torch.argsort(cur_scores, dim=-1, descending=True)
                        cur_scores = cur_scores.gather(1, sort_idx)
                        cur_nodes = cur_nodes.gather(1, sort_idx)
                        break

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
    renormalize_masked_log_softmax: bool = False,
    renorm_start_step: int = 1,
    fine_temperature: float = 1.0,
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
        renormalize_masked_log_softmax=renormalize_masked_log_softmax,
        renorm_start_step=renorm_start_step,
        fine_temperature=fine_temperature,
    )[0]


VALID_AD_SLOT_STRATEGIES = ("fixed_interleave", "late_nonconsec", "fatigue_aware")
VALID_SLOT_MODES = ("fixed_interleave", "late_nonconsec", "fatigue_aware", "learned_dynamic")


_FATIGUE_LAYOUT_CACHE: Dict[Tuple[int, int, float], Tuple[List[Tuple[int, ...]], np.ndarray, np.ndarray, np.ndarray]] = {}


def _get_fatigue_layout_matrices(
    top_k: int, n_ads: int, fatigue_alpha: float
) -> Tuple[List[Tuple[int, ...]], np.ndarray, np.ndarray, np.ndarray]:
    """Return cached (layouts, org_weight_mat (L, n_org), ad_weight_mat (L, n_ads), ad_dens_pen (L,)) for GEMM scoring."""
    key = (int(top_k), int(n_ads), round(float(fatigue_alpha), 8))
    cached = _FATIGUE_LAYOUT_CACHE.get(key)
    if cached is not None:
        return cached
    min_start = 1 if top_k > n_ads else 0
    layouts = [
        comb
        for comb in combinations(range(min_start, top_k), n_ads)
        if all(comb[i + 1] - comb[i] >= 2 for i in range(len(comb) - 1))
    ]
    n_org = max(0, top_k - n_ads)
    n_lay = len(layouts)
    org_mat = np.zeros((n_lay, n_org), dtype=np.float64)
    ad_mat = np.zeros((n_lay, n_ads), dtype=np.float64)
    dens_pen = np.zeros(n_lay, dtype=np.float64)
    for l_idx, lay in enumerate(layouts):
        ad_set = set(lay)
        ads_so_far, oi, ai = 0, 0, 0
        for pos in range(top_k):
            fat = math.exp(-fatigue_alpha * ads_so_far)
            if pos in ad_set:
                ad_mat[l_idx, ai] = fat
                dens_pen[l_idx] -= 0.32 * (ads_so_far / max(1, pos))
                ai += 1
                ads_so_far += 1
            else:
                if oi < n_org:
                    org_mat[l_idx, oi] = fat
                oi += 1
    out = (layouts, org_mat, ad_mat, dens_pen)
    _FATIGUE_LAYOUT_CACHE[key] = out
    return out


def select_ad_positions_batch_fatigue(
    org_scores_mat: np.ndarray,
    ad_scores_mat: np.ndarray,
    top_k: int,
    n_ads: int,
    fatigue_alpha: float = 0.15,
) -> Tuple[np.ndarray, List[Tuple[int, ...]]]:
    """Vectorized GEMM fatigue-aware ad-slot selection for N users simultaneously (exact match to scalar)."""
    layouts, org_mat, ad_mat, dens_pen = _get_fatigue_layout_matrices(top_k, n_ads, fatigue_alpha)
    if not layouts:
        return np.zeros(len(org_scores_mat), dtype=np.int64), [()]
    # Normalize org_scores and ad_scores identically to _select_ad_positions
    s_o = np.asarray(org_scores_mat, dtype=np.float64)
    m_o = s_o.max(axis=1, keepdims=True)
    w_o = np.exp(np.clip(s_o - m_o, -10.0, 0.0))
    s_a = np.asarray(ad_scores_mat, dtype=np.float64)
    m_a = s_a.max(axis=1, keepdims=True)
    w_a = np.exp(np.clip(s_a - m_a, -10.0, 0.0))
    # (N, n_org) @ (n_org, L) + (N, n_ads) @ (n_ads, L) + (1, L)
    scores = (w_o @ org_mat.T) + (w_a @ ad_mat.T) + dens_pen[None, :]
    best_idx = np.argmax(scores, axis=1)
    return best_idx, layouts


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


def _valid_nonconsec_layouts(top_k: int, n_ads: int) -> List[Tuple[int, ...]]:
    if n_ads <= 0 or top_k <= 0:
        return [()]
    return [
        comb
        for comb in combinations(range(top_k), n_ads)
        if all(comb[i + 1] - comb[i] >= 2 for i in range(len(comb) - 1))
    ]


def analyze_ad_slot_distribution(
    recommendations: Dict[int, List[int]],
    item_is_ad: np.ndarray,
) -> Dict[str, Any]:
    """Audit ad-ratio equality, consecutive-ad violations, layout entropy, and position histogram."""
    layouts: Dict[Tuple[int, ...], int] = {}
    pos_hist: Dict[int, int] = {}
    ad_ratios: List[float] = []
    consec_violations = 0
    for slate in recommendations.values():
        if not slate:
            continue
        ad_pos = tuple(idx for idx, iid in enumerate(slate) if int(item_is_ad[int(iid)]) == 1)
        layouts[ad_pos] = layouts.get(ad_pos, 0) + 1
        ad_ratios.append(len(ad_pos) / float(len(slate)))
        for p in ad_pos:
            pos_hist[p] = pos_hist.get(p, 0) + 1
        for a, b in zip(ad_pos, ad_pos[1:]):
            if b - a == 1:
                consec_violations += 1
    total = max(1, sum(layouts.values()))
    entropy = -sum((c / total) * math.log(c / total) for c in layouts.values() if c > 0)
    return {
        "num_users": int(len(ad_ratios)),
        "ad_ratio_mean": round(float(np.mean(ad_ratios)) if ad_ratios else 0.0, 6),
        "ad_ratio_min": round(float(np.min(ad_ratios)) if ad_ratios else 0.0, 6),
        "ad_ratio_max": round(float(np.max(ad_ratios)) if ad_ratios else 0.0, 6),
        "consecutive_ad_violations": int(consec_violations),
        "num_unique_layouts": int(len(layouts)),
        "layout_entropy": round(float(entropy), 6),
        "position_histogram": {str(k): int(v) for k, v in sorted(pos_hist.items())},
        "top_layouts": [
            {"positions": list(k), "count": int(v)}
            for k, v in sorted(layouts.items(), key=lambda kv: kv[1], reverse=True)[:5]
        ],
    }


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
    """Equal-budget autoregressive dynamic ad-slot decoder driven by model <AD>/<ORG> log-odds.

    Hard guardrails enforced for every user:
      1) Exact ad budget matching baseline: exact_num_ads = min(ad_slot_max, round(top_k * ad_ratio_max))
         (e.g. K=10, ad_ratio_max=0.20 -> exactly 2 non-consecutive ads, eliminating ad-reduction bias)
      2) Zero consecutive ads across all valid layouts L in combinations(range(K), exact_num_ads)
      3) Model-driven selection: argmax / Softmax over layout log-odds sum_{s in L} (logit(<AD>|h_s) - logit(<ORG>|h_s))
    """
    bsz = init_kvs[0][0].shape[0]
    exact_ads = min(
        int(ad_slot_max),
        int(round(float(ad_ratio_max) * top_k)),
        int(math.floor(float(ad_ratio_max) * top_k + 1e-9)),
        (top_k + 1) // 2,
    )
    exact_ads = max(0, exact_ads)
    org_beam = max(int(beam_size), top_k + 4)
    ad_beam = max(int(beam_size), exact_ads + 4)

    org_batch = _decode_branch_batched_users(
        model=model, batch_kvs=init_kvs, trie=trie, first_token=ORG_TOKEN_ID,
        tokens_per_item=tokens_per_item, beam_size=org_beam, temperature=temperature,
        device=device, batch_user_features=batch_user_features,
    )
    ad_batch = (
        _decode_branch_batched_users(
            model=model, batch_kvs=init_kvs, trie=trie, first_token=AD_TOKEN_ID,
            tokens_per_item=tokens_per_item, beam_size=ad_beam, temperature=temperature,
            device=device, batch_user_features=batch_user_features,
        )
        if exact_ads > 0 and AD_TOKEN_ID in trie.root.children
        else [[] for _ in range(bsz)]
    )

    all_org_items = [iid for iid, toks in trie.item_tokens.items() if toks[0] == ORG_TOKEN_ID]
    all_ad_items = [iid for iid, toks in trie.item_tokens.items() if toks[0] == AD_TOKEN_ID]

    org_seqs: List[List[int]] = []
    ad_seqs: List[List[int]] = []
    for u in range(bsz):
        used_o: set[int] = set()
        o_list: List[int] = []
        while len(o_list) < top_k:
            pick = _pick_unused_candidate(
                org_batch[u], used_o, tail_item_mask=tail_item_mask, tail_boost=tail_boost,
                stochastic=stochastic, temperature=temperature,
            )
            if pick is None:
                rem = [i for i in all_org_items if i not in used_o]
                if not rem:
                    break
                pick = rem[0]
            used_o.add(pick)
            o_list.append(pick)
        org_seqs.append(o_list)

        used_a: set[int] = set()
        a_list: List[int] = []
        while len(a_list) < exact_ads:
            pick = _pick_unused_candidate(
                ad_batch[u], used_a, stochastic=stochastic, temperature=temperature,
            )
            if pick is None:
                rem = [i for i in all_ad_items if i not in used_a]
                if not rem:
                    break
                pick = rem[0]
            used_a.add(pick)
            a_list.append(pick)
        ad_seqs.append(a_list)

    # Probe autoregressive per-slot log-odds delta[u, s] = logit(<AD>|h_{u,s}) - logit(<ORG>|h_{u,s})
    slot_deltas = torch.zeros((bsz, top_k), dtype=torch.float32, device=device)
    init_step = init_logits[:, -1, :].float()
    slot_deltas[:, 0] = (init_step[:, AD_TOKEN_ID] + float(ad_logit_bias)) - init_step[:, ORG_TOKEN_ID]

    if top_k > 1:
        probe_rows: List[List[int]] = []
        for u in range(bsz):
            toks_row: List[int] = []
            for s in range(top_k - 1):
                iid = org_seqs[u][s] if s < len(org_seqs[u]) else (org_seqs[u][-1] if org_seqs[u] else None)
                toks_row.extend(trie.item_tokens[iid] if iid is not None else (ORG_TOKEN_ID,) * tokens_per_item)
            probe_rows.append(toks_row)
        probe_t = torch.tensor(probe_rows, dtype=torch.long, device=device)
        probe_len = probe_t.shape[1]
        trimmed_kvs = _trim_kv_cache(init_kvs, max(1, model.max_seq_len - probe_len))
        if trimmed_kvs[0][0].shape[2] + probe_len <= model.max_seq_len:
            with amp_autocast_context(device):
                if batch_user_features is not None:
                    p_logits, _ = model.forward_with_cache(
                        probe_t, past_kvs=trimmed_kvs, user_features=batch_user_features
                    )
                else:
                    p_logits, _ = model.forward_with_cache(probe_t, past_kvs=trimmed_kvs)
            slot_pos = torch.tensor(
                [(s * tokens_per_item) - 1 for s in range(1, top_k)], dtype=torch.long, device=device
            )
            step_l = p_logits.index_select(1, slot_pos).float()  # (B, K-1, V)
            slot_deltas[:, 1:] = (
                (step_l[:, :, AD_TOKEN_ID] + float(ad_logit_bias)) - step_l[:, :, ORG_TOKEN_ID]
            )

    deltas_cpu = slot_deltas.cpu().tolist()
    inv_temp = 1.0 / max(float(temperature), 1e-4)
    slates: List[List[int]] = []
    for u in range(bsz):
        n_a = min(exact_ads, len(ad_seqs[u]))
        layouts = _valid_nonconsec_layouts(top_k, n_a)
        scores = [sum(deltas_cpu[u][pos] for pos in lay) for lay in layouts]
        if stochastic and len(layouts) > 1:
            sc_t = torch.tensor(scores, dtype=torch.float32) * inv_temp
            probs = F.softmax(sc_t - sc_t.max(), dim=0)
            chosen_lay = set(layouts[int(torch.multinomial(probs, num_samples=1).item())])
        else:
            best_idx = int(max(range(len(scores)), key=lambda i: scores[i]))
            chosen_lay = set(layouts[best_idx])

        slate: List[int] = []
        oi, ai = 0, 0
        for s in range(top_k):
            if s in chosen_lay and ai < len(ad_seqs[u]):
                slate.append(ad_seqs[u][ai])
                ai += 1
            elif oi < len(org_seqs[u]):
                slate.append(org_seqs[u][oi])
                oi += 1
            elif ai < len(ad_seqs[u]):
                slate.append(ad_seqs[u][ai])
                ai += 1
        slates.append(slate[:top_k])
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
    renormalize_masked_log_softmax: bool = False,
    renorm_start_step: int = 1,
    fine_temperature: float = 1.0,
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
        renormalize_masked_log_softmax=renormalize_masked_log_softmax,
        renorm_start_step=renorm_start_step,
        fine_temperature=fine_temperature,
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
        renormalize_masked_log_softmax=renormalize_masked_log_softmax,
        renorm_start_step=renorm_start_step,
        fine_temperature=fine_temperature,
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
    renormalize_masked_log_softmax: bool = False,
    renorm_start_step: int = 1,
    fine_temperature: float = 1.0,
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
    eff_max_beams = max(int(max_decode_beams), 4096) if hasattr(model, "forward_split_prefix") else int(max_decode_beams)
    decode_chunk_size = max(1, min(prefill_batch_size, eff_max_beams // max(1, max(org_beam, ad_beam))))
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
            with amp_autocast_context(dev, allow_fp16=True):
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
                    renormalize_masked_log_softmax=renormalize_masked_log_softmax,
                    renorm_start_step=renorm_start_step,
                    fine_temperature=fine_temperature,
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
                    renormalize_masked_log_softmax=renormalize_masked_log_softmax,
                    renorm_start_step=renorm_start_step,
                    fine_temperature=fine_temperature,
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
