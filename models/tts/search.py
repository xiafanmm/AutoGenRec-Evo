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
    SlateProcessVerifier,
    build_slate_features,
    select_best_candidate_index,
)
from models.utils import amp_autocast_context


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
) -> List[List[List[Tuple[int, float]]]]:
    """Vectorized GPU/CPU Trie-constrained temperature + top-p sampling sharing KV-cache."""
    bsz = batch_kvs[0][0].shape[0]
    if num_candidates <= 0 or first_token not in trie.root.children:
        return [[[] for _ in range(max(0, num_candidates))] for _ in range(bsz)]

    oversample = max(items_per_candidate + 6, int(items_per_candidate * 2.0))
    streams_per_user = num_candidates * oversample
    total_streams = bsz * streams_per_user
    inv_temp = 1.0 / max(float(temperature), 1e-4)

    cur_kvs = [
        (k.repeat_interleave(streams_per_user, dim=0), v.repeat_interleave(streams_per_user, dim=0))
        for k, v in batch_kvs
    ]
    cur_toks = torch.full((total_streams, 1), first_token, dtype=torch.long, device=device)
    scores = torch.zeros(total_streams, dtype=torch.float32, device=device)
    cur_nodes: Optional[torch.Tensor] = None
    valid_mask: Optional[torch.Tensor] = None
    next_node: Optional[torch.Tensor] = None
    leaf_item: List[Optional[int]] = []

    with amp_autocast_context(device):
        for step in range(1, tokens_per_item):
            logits, cur_kvs = model.forward_with_cache(cur_toks, past_kvs=cur_kvs)
            step_logits = logits[:, -1, :].float() * inv_temp
            vocab_size = step_logits.shape[-1]

            if valid_mask is None or next_node is None or cur_nodes is None:
                valid_mask, next_node, leaf_item = trie.get_transition_tables(vocab_size, device)
                cur_nodes = next_node[0, first_token].long().expand(total_streams).clone()

            step_mask = valid_mask[cur_nodes]
            has_valid = step_mask.any(dim=-1)
            masked_logits = step_logits.masked_fill(~step_mask, float("-inf"))
            safe_logits = torch.where(has_valid.unsqueeze(-1), masked_logits, torch.zeros_like(masked_logits))
            if 0.0 < float(top_p) < 1.0:
                safe_logits = _apply_top_p_filter(safe_logits, top_p=top_p)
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
                    if len(cands) >= items_per_candidate:
                        break
            grouped.append(cands)
        per_user.append(grouped)
    return per_user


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
) -> Dict[int, List[List[int]]]:
    """Sample N legal, diverse mix-ranked candidate slates per user sharing one KV-cache prefill."""
    model.eval()
    dev = device or next(model.parameters()).device
    n_cands = max(1, int(num_candidates))
    max_ctx = max(1, model.max_seq_len - tokens_per_item)
    uf_dim = int(getattr(model, "user_feat_dim", 0))
    use_uf = user_features is not None and uf_dim > 0
    ad_bounds = (ad_slot_min / float(max(1, top_k)), ad_slot_max / float(max(1, top_k)))
    n_stoch = (n_cands - 1) if include_greedy_anchor else n_cands
    org_oversample = max(top_k + 4, int(top_k * 1.5))
    streams_per_user = max(1, max(1, n_stoch) * org_oversample)
    rollout_chunk = max(1, min(prefill_batch_size, max_rollout_streams // streams_per_user))
    slot_strategies = (ad_slot_strategy, "late_nonconsec")

    by_len: Dict[int, List[Tuple[int, List[int]]]] = {}
    for uid, ctx in user_contexts.items():
        clipped = ctx[-max_ctx:]
        by_len.setdefault(len(clipped), []).append((uid, clipped))

    results: Dict[int, List[List[int]]] = {}
    for _seq_len, entries in by_len.items():
        for start in range(0, len(entries), prefill_batch_size):
            chunk = entries[start : start + prefill_batch_size]
            batch_inp = torch.tensor([c for _, c in chunk], dtype=torch.long, device=dev)
            with amp_autocast_context(dev):
                if use_uf and user_features is not None:
                    uids_c = [uid for uid, _ in chunk]
                    batch_uf = torch.from_numpy(
                        np.asarray(user_features[uids_c, :uf_dim], dtype=np.float32)
                    ).to(dev)
                    _, batch_kvs = model.forward_with_cache(batch_inp, past_kvs=None, user_features=batch_uf)
                else:
                    _, batch_kvs = model.forward_with_cache(batch_inp, past_kvs=None)

            for r_start in range(0, len(chunk), rollout_chunk):
                r_end = min(r_start + rollout_chunk, len(chunk))
                sub_chunk = chunk[r_start:r_end]
                sub_kvs = (
                    batch_kvs
                    if (r_start == 0 and r_end == len(chunk))
                    else [(k[r_start:r_end], v[r_start:r_end]) for k, v in batch_kvs]
                )

                anchors_org = (
                    _decode_branch_batched_users(
                        model, sub_kvs, trie, ORG_TOKEN_ID, tokens_per_item, max(beam_size, top_k), 1.0, dev
                    )
                    if include_greedy_anchor
                    else None
                )
                anchors_ad = (
                    _decode_branch_batched_users(
                        model, sub_kvs, trie, AD_TOKEN_ID, tokens_per_item, max(beam_size, target_ad_slots + 2), 1.0, dev
                    )
                    if include_greedy_anchor
                    else None
                )
                org_s = (
                    _sample_tts_branch_batched_users(
                        model, sub_kvs, trie, ORG_TOKEN_ID, tokens_per_item, n_stoch, top_k, temperature, top_p, dev
                    )
                    if n_stoch > 0
                    else [[] for _ in sub_chunk]
                )
                ad_s = (
                    _sample_tts_branch_batched_users(
                        model, sub_kvs, trie, AD_TOKEN_ID, tokens_per_item, n_stoch, max(ad_slot_max + 2, 4), temperature, top_p, dev
                    )
                    if n_stoch > 0
                    else [[] for _ in sub_chunk]
                )

                for idx_u, (uid, _ctx) in enumerate(sub_chunk):
                    cands: List[List[int]] = []
                    if include_greedy_anchor and anchors_org is not None and anchors_ad is not None:
                        anchor_slate = _interleave_mix_slate(
                            anchors_org[idx_u], anchors_ad[idx_u], top_k,
                            target_ad_slots, ad_slot_min, ad_slot_max, ad_slot_strategy,
                        )
                        if is_slate_structurally_valid(anchor_slate, item_is_ad, top_k, ad_bounds, True):
                            cands.append(anchor_slate)
                    for c_i, (oc, ac) in enumerate(zip(org_s[idx_u], ad_s[idx_u])):
                        strat = slot_strategies[c_i % len(slot_strategies)]
                        t_ads = target_ad_slots if (c_i % 4 != 3 or ad_slot_min == ad_slot_max) else ad_slot_min
                        sl = _interleave_mix_slate(
                            oc, ac, top_k, t_ads, ad_slot_min, ad_slot_max, strat
                        )
                        if is_slate_structurally_valid(sl, item_is_ad, top_k, ad_bounds, True):
                            cands.append(sl)
                    if not cands:
                        # Fallback to anchor or first raw sample to guarantee non-empty output
                        fallback = _interleave_mix_slate(
                            org_s[idx_u][0] if org_s[idx_u] else [],
                            ad_s[idx_u][0] if ad_s[idx_u] else [],
                            top_k, target_ad_slots, ad_slot_min, ad_slot_max, ad_slot_strategy,
                        )
                        if fallback:
                            cands.append(fallback)
                    results[uid] = cands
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
) -> Tuple[Dict[int, List[int]], Dict[str, Any]]:
    """Score all candidate slates with SlateProcessVerifier and apply guardrail-aware Best-of-N selection."""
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
        if valid:
            chosen_pool = valid
            eff_anchor = retained_anchor
        else:
            chosen_pool = raw_cands
            eff_anchor = anchor_index if (anchor_index is not None and 0 <= anchor_index < len(raw_cands)) else None
        start = len(flat_slates)
        flat_uids.extend([uid] * len(chosen_pool))
        flat_slates.extend(chosen_pool)
        user_slices.append((uid, start, len(flat_slates), eff_anchor))

    if not flat_slates:
        return {}, {"total_candidates": 0, "structurally_filtered": 0, "hate_fallback_users": 0}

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

    selected: Dict[int, List[int]] = {}
    hate_fallbacks = 0
    mean_pred_u, mean_pred_h = [], []
    for uid, s0, s1, eff_anchor in user_slices:
        pu = pred_u[s0:s1]
        ph = pred_h[s0:s1]
        best_local, used_soft = select_best_candidate_index(
            pu, ph, lambda_tts=lambda_tts, tau_hate=tau_hate,
            anchor_index=eff_anchor, tau_ratio=tau_ratio,
        )
        if used_soft:
            hate_fallbacks += 1
        selected[uid] = flat_slates[s0 + best_local]
        mean_pred_u.append(float(pu[best_local]))
        mean_pred_h.append(float(ph[best_local]))

    stats = {
        "total_candidates": total_raw,
        "structurally_filtered": filtered_count,
        "hate_fallback_users": hate_fallbacks,
        "mean_verifier_utility": round(float(np.mean(mean_pred_u)), 6) if mean_pred_u else 0.0,
        "mean_verifier_hate": round(float(np.mean(mean_pred_h)), 6) if mean_pred_h else 0.0,
    }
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
