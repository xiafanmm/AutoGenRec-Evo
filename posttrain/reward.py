"""Frozen-simulator composite reward scorer and slate log-probability / sampling helpers."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from eval_locked.user_simulator import MultiTaskPLEUserSimulator
from models.genrec.trie import SemanticIDTrie, _decode_learned_dynamic_chunk, _interleave_mix_slate
from models.rqvae.train_rqvae import AD_TOKEN_ID, ORG_TOKEN_ID
from models.utils import amp_autocast_context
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
        sim_batch_size: int = 8192,
    ) -> None:
        self.simulator = simulator.eval()
        self.user_features = np.ascontiguousarray(user_features, dtype=np.float32)
        self.item_features = np.ascontiguousarray(item_features, dtype=np.float32)
        self.item_is_ad = np.ascontiguousarray(item_is_ad, dtype=np.int64)
        self.device = device or next(simulator.parameters()).device
        self.sim_batch_size = max(64, int(sim_batch_size))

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
    def _run_simulator_batched(
        self, x_np: np.ndarray, ad_np: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Run frozen simulator in large GPU chunks to avoid tiny batch=10 kernel launches."""
        n = x_np.shape[0]
        if n == 0:
            empty = np.zeros(0, dtype=np.float32)
            return empty, empty, empty, empty

        use_cuda = self.device.type == "cuda"
        clicks, plays, hates, ecpms = [], [], [], []
        for start in range(0, n, self.sim_batch_size):
            end = min(start + self.sim_batch_size, n)
            x_t = torch.from_numpy(x_np[start:end]).to(self.device, non_blocking=use_cuda)
            ad_t = torch.from_numpy(ad_np[start:end]).to(self.device, non_blocking=use_cuda)
            preds = self.simulator(x_t, ad_t)
            clicks.append(preds["click_prob"].float().cpu().numpy())
            plays.append(preds["play_time"].float().cpu().numpy())
            hates.append(preds["hate_prob"].float().cpu().numpy())
            ecpms.append(preds["ecpm_proxy"].float().cpu().numpy())
        if len(clicks) == 1:
            return clicks[0], plays[0], hates[0], ecpms[0]
        return (
            np.concatenate(clicks, axis=0),
            np.concatenate(plays, axis=0),
            np.concatenate(hates, axis=0),
            np.concatenate(ecpms, axis=0),
        )

    @torch.no_grad()
    def score_slates(
        self, user_ids: Sequence[int], slates: Sequence[Sequence[int]]
    ) -> List[float]:
        n_total = len(slates)
        if n_total == 0:
            return []

        # Fast path: all slates non-empty and share uniform length K
        first_k = len(slates[0])
        if first_k > 0 and all(len(s) == first_k for s in slates):
            item_utils, _, _ = self.score_slates_per_item(user_ids, slates)
            return item_utils.sum(axis=-1).astype(np.float64).tolist()

        # General path: variable-length or empty slates, still batched in one simulator pass
        rewards = [-10.0] * n_total
        valid_indices: List[int] = []
        lengths: List[int] = []
        u_list: List[int] = []
        i_list: List[int] = []
        ctx_rows: List[Tuple[float, float, float, float]] = []
        ads_so_far_list: List[int] = []
        consec_list: List[int] = []
        dens_list: List[float] = []
        rows_ad: List[int] = []

        for idx, (uid, slate) in enumerate(zip(user_ids, slates)):
            if not slate:
                continue
            valid_indices.append(idx)
            k = len(slate)
            lengths.append(k)
            ads_so_far = 0
            prev_ad = 0
            for pos, iid in enumerate(slate):
                is_ad = int(self.item_is_ad[int(iid)])
                dens = ads_so_far / max(1, pos)
                u_list.append(int(uid))
                i_list.append(int(iid))
                ctx_rows.append((float(is_ad), float(pos) / max(1, k - 1), dens, float(prev_ad)))
                rows_ad.append(is_ad)
                ads_so_far_list.append(ads_so_far)
                consec_list.append(1 if (is_ad == 1 and prev_ad == 1) else 0)
                dens_list.append(dens)
                ads_so_far += is_ad
                prev_ad = is_ad

        if not valid_indices:
            return rewards

        u_arr = np.asarray(u_list, dtype=np.int64)
        i_arr = np.asarray(i_list, dtype=np.int64)
        ctx_arr = np.asarray(ctx_rows, dtype=np.float32)
        x_np = np.concatenate([self.user_features[u_arr], self.item_features[i_arr], ctx_arr], axis=1)
        ad_np = np.asarray(rows_ad, dtype=np.float32)

        base_click, base_play, base_hate, base_ecpm = self._run_simulator_batched(x_np, ad_np)
        ads_arr = np.asarray(ads_so_far_list, dtype=np.float32)
        consec_arr = np.asarray(consec_list, dtype=np.float32)
        dens_arr = np.asarray(dens_list, dtype=np.float32)

        fatigue = np.exp(-self.fatigue_alpha * ads_arr - self.consec_penalty * consec_arr)
        eff_click = np.clip(base_click * fatigue, 0.0, 1.0)
        eff_play = base_play * fatigue
        eff_hate = np.clip(base_hate + 0.08 * dens_arr * ad_np + 0.12 * consec_arr, 0.0, 1.0)
        eff_ecpm = base_ecpm * eff_click * ad_np

        offset = 0
        for idx, k in zip(valid_indices, lengths):
            sl = slice(offset, offset + k)
            offset += k
            u_watch = float(eff_play[sl].sum())
            u_ecpm = float(eff_ecpm[sl].sum())
            u_hate = float(eff_hate[sl].mean())
            u_ad_ratio = float(ad_np[sl].mean(dtype=np.float64))
            ad_violation = max(0.0, self.ad_min - u_ad_ratio) + max(0.0, u_ad_ratio - self.ad_max)
            rewards[idx] = float(
                self.w_watch * (u_watch / 10.0)
                + self.w_ecpm * u_ecpm
                - self.w_hate * (u_hate * 10.0)
                - self.w_ad_pen * ad_violation * 10.0
            )
        return rewards

    @torch.no_grad()
    def score_slates_per_item(
        self, user_ids: Sequence[int], slates: Sequence[Sequence[int]]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return per-slot (item_util, item_hate, is_ad) arrays of shape (G, K) via vectorized batching."""
        g_size = len(slates)
        if g_size == 0:
            empty = np.zeros((0, 0), dtype=np.float32)
            return empty, empty, empty
        k_len = len(slates[0])
        if k_len == 0:
            empty = np.zeros((g_size, 0), dtype=np.float32)
            return empty, empty, empty

        for slate in slates:
            if len(slate) != k_len:
                raise ValueError(f"All slates must share length K={k_len}, got {len(slate)}")

        slates_arr = np.asarray(slates, dtype=np.int64)  # (G, K)
        u_ids_arr = np.asarray(user_ids, dtype=np.int64)  # (G,)
        is_ad_2d = self.item_is_ad[slates_arr]  # (G, K)

        ads_cumsum = np.cumsum(is_ad_2d, axis=1)
        ads_so_far_2d = (ads_cumsum - is_ad_2d).astype(np.float32)
        prev_ad_2d = np.zeros_like(is_ad_2d, dtype=np.float32)
        if k_len > 1:
            prev_ad_2d[:, 1:] = is_ad_2d[:, :-1]
        is_ad_f = is_ad_2d.astype(np.float32)
        consec_2d = ((is_ad_2d == 1) & (prev_ad_2d == 1.0)).astype(np.float32)

        pos_arr = np.arange(k_len, dtype=np.float32)
        denom_pos = np.maximum(1.0, pos_arr)
        dens_2d = ads_so_far_2d / denom_pos[None, :]
        pos_norm_2d = np.broadcast_to((pos_arr / max(1, k_len - 1))[None, :], (g_size, k_len))

        u_feat_flat = np.repeat(self.user_features[u_ids_arr], k_len, axis=0)
        i_feat_flat = self.item_features[slates_arr.reshape(-1)]
        ctx_flat = np.stack([is_ad_f, pos_norm_2d, dens_2d, prev_ad_2d], axis=-1).reshape(-1, 4)
        x_np = np.concatenate([u_feat_flat, i_feat_flat, ctx_flat], axis=1).astype(np.float32, copy=False)
        ad_np = is_ad_f.reshape(-1)

        base_click, base_play, base_hate, base_ecpm = self._run_simulator_batched(x_np, ad_np)

        ads_arr = ads_so_far_2d.reshape(-1)
        consec_arr = consec_2d.reshape(-1)
        dens_arr = dens_2d.reshape(-1)

        fatigue = np.exp(-self.fatigue_alpha * ads_arr - self.consec_penalty * consec_arr)
        eff_click = np.clip(base_click * fatigue, 0.0, 1.0)
        eff_play = base_play * fatigue
        eff_hate = np.clip(
            base_hate + 0.08 * dens_arr * ad_np + 0.12 * consec_arr, 0.0, 1.0
        )
        eff_ecpm = base_ecpm * eff_click * ad_np

        u_ad_ratios = is_ad_2d.mean(axis=1, dtype=np.float64)
        ad_violations = np.maximum(0.0, self.ad_min - u_ad_ratios) + np.maximum(0.0, u_ad_ratios - self.ad_max)
        ad_viol_arr = np.repeat(ad_violations.astype(np.float32), k_len)

        item_util = (
            self.w_watch * (eff_play / 10.0)
            + self.w_ecpm * eff_ecpm
            - self.w_hate * (eff_hate * (10.0 / float(k_len)))
            - self.w_ad_pen * ad_viol_arr * (10.0 / float(k_len))
        )
        return (
            item_util.reshape(g_size, k_len).astype(np.float32),
            eff_hate.reshape(g_size, k_len).astype(np.float32),
            is_ad_f.astype(np.float32),
        )


def slate_to_token_ids(
    slate: Sequence[int], sid_items: Dict[str, Dict[str, Any]]
) -> List[int]:
    toks: List[int] = []
    for iid in slate:
        toks.extend(sid_items[str(int(iid))]["token_ids"])
    return toks


def _align_ctx_feedback(
    fb_raw: Sequence[int] | None, ctx_len: int, suffix_len: int
) -> List[int]:
    if fb_raw is not None and len(fb_raw) >= ctx_len:
        base = [int(x) for x in list(fb_raw)[-ctx_len:]]
    else:
        base = [0] * ctx_len
    return base + [0] * max(0, int(suffix_len))


def compute_slate_logprob(
    model: torch.nn.Module,
    context_tokens: Sequence[int],
    slate_tokens: Sequence[int],
    device: torch.device,
    user_feature: Any = None,
    feedback_tokens: Sequence[int] | None = None,
) -> torch.Tensor:
    """Compute differentiable average log-prob of `slate_tokens` conditioned on `context_tokens`."""
    return compute_slate_logprobs_batch(
        model, context_tokens, [slate_tokens], device,
        user_feature=user_feature, feedback_tokens=feedback_tokens,
    )[0]


def compute_slate_logprobs_batch(
    model: torch.nn.Module,
    context_tokens: Sequence[int],
    slate_tokens_list: Sequence[Sequence[int]],
    device: torch.device,
    user_feature: Any = None,
    feedback_tokens: Sequence[int] | None = None,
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
    fb_t = None
    if feedback_tokens is not None and bool(getattr(model, "use_dual_feedback_tokens", False)):
        fb_row = _align_ctx_feedback(feedback_tokens, len(ctx), n_slate - 1)
        fb_t = torch.tensor([fb_row] * len(inps), dtype=torch.long, device=device)

    uf_dim = int(getattr(model, "user_feat_dim", 0))
    if user_feature is not None and uf_dim > 0:
        uf_t = torch.as_tensor(user_feature, dtype=torch.float32, device=device)
        if uf_t.ndim == 1:
            uf_t = uf_t.unsqueeze(0)
        uf_t = uf_t[:, :uf_dim].expand(inp_t.shape[0], -1)
        logits, _ = model(inp_t, user_features=uf_t, feedback_ids=fb_t)
    elif fb_t is not None:
        logits, _ = model(inp_t, feedback_ids=fb_t)
    else:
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
    user_feature: Any = None,
    feedback_tokens: Sequence[int] | None = None,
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
    uf_dim = int(getattr(model, "user_feat_dim", 0))
    uf_base = None
    if user_feature is not None and uf_dim > 0:
        uf_base = torch.as_tensor(user_feature, dtype=torch.float32, device=device)
        if uf_base.ndim == 1:
            uf_base = uf_base.unsqueeze(0)
        uf_base = uf_base[:, :uf_dim]
    fb_row = (
        _align_ctx_feedback(feedback_tokens, ctx_len, tokens_per_item - 1)
        if (feedback_tokens is not None and bool(getattr(model, "use_dual_feedback_tokens", False)))
        else None
    )
    for start in range(0, len(unique_items), step_bs):
        end = min(start + step_bs, len(unique_items))
        inp_t = torch.tensor(inps[start:end], dtype=torch.long, device=device)
        tgt_t = torch.tensor(tgts[start:end], dtype=torch.long, device=device)
        fb_t = torch.tensor([fb_row] * inp_t.shape[0], dtype=torch.long, device=device) if fb_row is not None else None
        if uf_base is not None:
            logits, _ = model(inp_t, user_features=uf_base.expand(inp_t.shape[0], -1), feedback_ids=fb_t)
        elif fb_t is not None:
            logits, _ = model(inp_t, feedback_ids=fb_t)
        else:
            logits, _ = model(inp_t)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        item_lp = log_probs[:, ctx_len - 1 : ctx_len - 1 + tokens_per_item, :]
        gathered = item_lp.gather(dim=-1, index=tgt_t.unsqueeze(-1)).squeeze(-1)
        chunk_lps.append(gathered.mean(dim=-1))

    unique_lps = torch.cat(chunk_lps, dim=0)
    inv_t = torch.tensor(inv_indices, dtype=torch.long, device=device)
    return unique_lps[inv_t]


def compute_multi_user_slate_logprobs(
    model: torch.nn.Module,
    contexts: Sequence[Sequence[int]],
    slates_per_user: Sequence[Sequence[Sequence[int]]],
    device: torch.device,
    max_batch_size: int = 128,
    user_features_list: Sequence[Any] | None = None,
    feedback_contexts_list: Sequence[Sequence[int]] | None = None,
) -> List[torch.Tensor]:
    """Batch slate-level log-probs across multiple users grouped by clipped context length."""
    n_users = len(contexts)
    if n_users == 0:
        return []

    uf_dim = int(getattr(model, "user_feat_dim", 0))
    use_uf = user_features_list is not None and uf_dim > 0
    use_fb = feedback_contexts_list is not None and bool(getattr(model, "use_dual_feedback_tokens", False))
    results: List[torch.Tensor | None] = [None] * n_users
    buckets: Dict[Tuple[int, int], List[Tuple[int, List[int], Sequence[Sequence[int]]]]] = {}
    for u_idx, (ctx_raw, slates) in enumerate(zip(contexts, slates_per_user)):
        if not slates:
            results[u_idx] = torch.zeros(0, device=device)
            continue
        n_slate = len(slates[0])
        if n_slate == 0:
            results[u_idx] = torch.zeros(len(slates), device=device)
            continue
        max_ctx = max(1, model.max_seq_len - n_slate)
        ctx = list(ctx_raw)[-max_ctx:]
        buckets.setdefault((len(ctx), n_slate), []).append((u_idx, ctx, slates))

    step_bs = max(1, int(max_batch_size))
    for (ctx_len, n_slate), entries in buckets.items():
        all_inps: List[List[int]] = []
        all_tgts: List[List[int]] = []
        all_ufs: List[np.ndarray] = []
        all_fbs: List[List[int]] = []
        slices: List[Tuple[int, int, int]] = []
        for u_idx, ctx, slates in entries:
            s_start = len(all_inps)
            u_feat = (
                np.asarray(user_features_list[u_idx], dtype=np.float32)[:uf_dim]
                if (use_uf and user_features_list is not None)
                else None
            )
            u_fb = (
                _align_ctx_feedback(feedback_contexts_list[u_idx], ctx_len, n_slate - 1)
                if (use_fb and feedback_contexts_list is not None)
                else None
            )
            for st in slates:
                all_inps.append(ctx + list(st)[:-1])
                all_tgts.append(list(st))
                if u_feat is not None:
                    all_ufs.append(u_feat)
                if u_fb is not None:
                    all_fbs.append(u_fb)
            slices.append((u_idx, s_start, len(all_inps)))

        chunk_lps: List[torch.Tensor] = []
        for start in range(0, len(all_inps), step_bs):
            end = min(start + step_bs, len(all_inps))
            inp_t = torch.tensor(all_inps[start:end], dtype=torch.long, device=device)
            tgt_t = torch.tensor(all_tgts[start:end], dtype=torch.long, device=device)
            fb_t = torch.tensor(all_fbs[start:end], dtype=torch.long, device=device) if use_fb else None
            if use_uf:
                uf_t = torch.from_numpy(np.stack(all_ufs[start:end], axis=0)).to(device)
                logits, _ = model(inp_t, user_features=uf_t, feedback_ids=fb_t)
            elif fb_t is not None:
                logits, _ = model(inp_t, feedback_ids=fb_t)
            else:
                logits, _ = model(inp_t)
            log_probs = F.log_softmax(logits.float(), dim=-1)
            slate_lp = log_probs[:, ctx_len - 1 : ctx_len - 1 + n_slate, :]
            gathered = slate_lp.gather(dim=-1, index=tgt_t.unsqueeze(-1)).squeeze(-1)
            chunk_lps.append(gathered.mean(dim=-1))

        flat_lps = torch.cat(chunk_lps, dim=0)
        for u_idx, s_start, s_end in slices:
            results[u_idx] = flat_lps[s_start:s_end]

    return [r if r is not None else torch.zeros(0, device=device) for r in results]


def compute_multi_user_item_logprobs(
    model: torch.nn.Module,
    contexts: Sequence[Sequence[int]],
    slates_per_user: Sequence[Sequence[Sequence[int]]],
    device: torch.device,
    tokens_per_item: int = 5,
    max_batch_size: int = 256,
    user_features_list: Sequence[Any] | None = None,
    feedback_contexts_list: Sequence[Sequence[int]] | None = None,
) -> List[torch.Tensor]:
    """Batch item-level log-probs across multiple users grouped by clipped context length with deduplication."""
    n_users = len(contexts)
    if n_users == 0:
        return []

    uf_dim = int(getattr(model, "user_feat_dim", 0))
    use_uf = user_features_list is not None and uf_dim > 0
    use_fb = feedback_contexts_list is not None and bool(getattr(model, "use_dual_feedback_tokens", False))
    results: List[torch.Tensor | None] = [None] * n_users
    max_ctx = max(1, model.max_seq_len - tokens_per_item)
    buckets: Dict[int, List[Tuple[int, List[int], Sequence[Sequence[int]]]]] = {}
    for u_idx, (ctx_raw, slates) in enumerate(zip(contexts, slates_per_user)):
        if not slates:
            results[u_idx] = torch.zeros((0, 0), device=device)
            continue
        if len(slates[0]) == 0:
            results[u_idx] = torch.zeros((len(slates), 0), device=device)
            continue
        ctx = list(ctx_raw)[-max_ctx:]
        buckets.setdefault(len(ctx), []).append((u_idx, ctx, slates))

    step_bs = max(1, int(max_batch_size))
    for ctx_len, entries in buckets.items():
        all_inps: List[List[int]] = []
        all_tgts: List[List[int]] = []
        all_ufs: List[np.ndarray] = []
        all_fbs: List[List[int]] = []
        user_maps: List[Tuple[int, int, List[List[int]]]] = []

        for u_idx, ctx, slates in entries:
            n_slate = len(slates[0])
            if n_slate % tokens_per_item != 0:
                raise ValueError(
                    f"Slate token length {n_slate} is not divisible by tokens_per_item={tokens_per_item}"
                )
            k_items = n_slate // tokens_per_item
            base_offset = len(all_inps)
            item_to_local: Dict[Tuple[int, ...], int] = {}
            inv_indices: List[List[int]] = []
            u_feat = (
                np.asarray(user_features_list[u_idx], dtype=np.float32)[:uf_dim]
                if (use_uf and user_features_list is not None)
                else None
            )
            u_fb = (
                _align_ctx_feedback(feedback_contexts_list[u_idx], ctx_len, tokens_per_item - 1)
                if (use_fb and feedback_contexts_list is not None)
                else None
            )
            for st in slates:
                row_idx: List[int] = []
                for k in range(k_items):
                    toks = tuple(int(t) for t in st[k * tokens_per_item : (k + 1) * tokens_per_item])
                    loc = item_to_local.get(toks)
                    if loc is None:
                        loc = len(item_to_local)
                        item_to_local[toks] = loc
                        all_inps.append(ctx + list(toks)[:-1])
                        all_tgts.append(list(toks))
                        if u_feat is not None:
                            all_ufs.append(u_feat)
                        if u_fb is not None:
                            all_fbs.append(u_fb)
                    row_idx.append(loc)
                inv_indices.append(row_idx)
            user_maps.append((u_idx, base_offset, inv_indices))

        chunk_lps: List[torch.Tensor] = []
        for start in range(0, len(all_inps), step_bs):
            end = min(start + step_bs, len(all_inps))
            inp_t = torch.tensor(all_inps[start:end], dtype=torch.long, device=device)
            tgt_t = torch.tensor(all_tgts[start:end], dtype=torch.long, device=device)
            fb_t = torch.tensor(all_fbs[start:end], dtype=torch.long, device=device) if use_fb else None
            if use_uf:
                uf_t = torch.from_numpy(np.stack(all_ufs[start:end], axis=0)).to(device)
                logits, _ = model(inp_t, user_features=uf_t, feedback_ids=fb_t)
            elif fb_t is not None:
                logits, _ = model(inp_t, feedback_ids=fb_t)
            else:
                logits, _ = model(inp_t)
            log_probs = F.log_softmax(logits.float(), dim=-1)
            item_lp = log_probs[:, ctx_len - 1 : ctx_len - 1 + tokens_per_item, :]
            gathered = item_lp.gather(dim=-1, index=tgt_t.unsqueeze(-1)).squeeze(-1)
            chunk_lps.append(gathered.mean(dim=-1))

        flat_lps = torch.cat(chunk_lps, dim=0)
        for u_idx, base_offset, inv_indices in user_maps:
            inv_t = torch.tensor(inv_indices, dtype=torch.long, device=device) + base_offset
            results[u_idx] = flat_lps[inv_t]

    return [r if r is not None else torch.zeros((0, 0), device=device) for r in results]


@torch.no_grad()
def _sample_branch_batched_users(
    model: torch.nn.Module,
    batch_kvs: Any,
    trie: SemanticIDTrie,
    first_token: int,
    tokens_per_item: int,
    num_candidates: int,
    items_per_candidate: int,
    temperature: float,
    device: torch.device,
    batch_user_features: torch.Tensor | None = None,
) -> List[List[List[Tuple[int, float]]]]:
    """Vectorized GPU-side Trie sampling across B users x num_candidates x oversample streams."""
    bsz = batch_kvs[0][0].shape[0]
    if first_token not in trie.root.children:
        return [[[] for _ in range(num_candidates)] for _ in range(bsz)]

    oversample = max(items_per_candidate + 4, int(items_per_candidate * 1.5))
    streams_per_user = num_candidates * oversample
    total_streams = bsz * streams_per_user
    inv_temp = 1.0 / max(temperature, 1e-4)

    # Expand prefilled KV-cache (B, H, T, Dh) -> (B * streams_per_user, H, T, Dh)
    cur_kvs = [
        (
            k.repeat_interleave(streams_per_user, dim=0),
            v.repeat_interleave(streams_per_user, dim=0),
        )
        for k, v in batch_kvs
    ]
    cur_uf = (
        batch_user_features.repeat_interleave(streams_per_user, dim=0)
        if batch_user_features is not None
        else None
    )
    cur_toks = torch.full((total_streams, 1), first_token, dtype=torch.long, device=device)
    scores = torch.zeros(total_streams, dtype=torch.float32, device=device)
    cur_nodes: torch.Tensor | None = None
    valid_mask: torch.Tensor | None = None
    next_node: torch.Tensor | None = None
    leaf_item: List[int | None] = []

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

            step_mask = valid_mask[cur_nodes]  # (total_streams, V)
            has_valid = step_mask.any(dim=-1)
            masked_logits = step_logits.masked_fill(~step_mask, float("-inf"))
            # Guard any dead-end stream against all -inf softmax NaNs
            safe_logits = torch.where(
                has_valid.unsqueeze(-1), masked_logits, torch.zeros_like(masked_logits)
            )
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

    per_user_grouped: List[List[List[Tuple[int, float]]]] = []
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
        per_user_grouped.append(grouped)
    return per_user_grouped


@torch.no_grad()
def sample_candidate_slates_batch(
    model: torch.nn.Module,
    user_contexts: Dict[int, List[int]],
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
    prefill_batch_size: int = 64,
    max_rollout_streams: int = 1024,
    user_features: np.ndarray | None = None,
    user_feedback_contexts: Dict[int, List[int]] | None = None,
) -> Dict[int, List[List[int]]]:
    """Sample `num_candidates` slates per user across multiple users via batched KV-cached GPU rollout."""
    model.eval()
    dev = device or next(model.parameters()).device
    is_dynamic = str(ad_slot_strategy) == "learned_dynamic"
    ctx_reserve = top_k * tokens_per_item if is_dynamic else tokens_per_item
    max_ctx = max(1, model.max_seq_len - ctx_reserve)
    ad_items_per_cand = max(ad_slot_max + 1, 3)
    org_oversample = max(top_k + 4, int(top_k * 1.5))
    streams_per_user = max(1, num_candidates * org_oversample)
    rollout_chunk = max(1, min(prefill_batch_size, max_rollout_streams // streams_per_user))
    uf_dim = int(getattr(model, "user_feat_dim", 0))
    use_uf = user_features is not None and uf_dim > 0
    use_fb = user_feedback_contexts is not None and bool(getattr(model, "use_dual_feedback_tokens", False))

    by_len: Dict[int, List[Tuple[int, List[int]]]] = {}
    for uid, ctx in user_contexts.items():
        clipped = ctx[-max_ctx:]
        by_len.setdefault(len(clipped), []).append((uid, clipped))

    results: Dict[int, List[List[int]]] = {}
    for _seq_len, entries in by_len.items():
        for start in range(0, len(entries), prefill_batch_size):
            chunk = entries[start : start + prefill_batch_size]
            batch_inp = torch.tensor([c for _, c in chunk], dtype=torch.long, device=dev)
            batch_uf: torch.Tensor | None = None
            batch_fb: torch.Tensor | None = None
            if use_fb and user_feedback_contexts is not None:
                fb_rows = [
                    _align_ctx_feedback(user_feedback_contexts.get(uid), len(c), 0)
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

            for r_start in range(0, len(chunk), rollout_chunk):
                r_end = min(r_start + rollout_chunk, len(chunk))
                sub_chunk = chunk[r_start:r_end]
                if r_start == 0 and r_end == len(chunk):
                    sub_kvs = batch_kvs
                    sub_uf = batch_uf
                    sub_logits = batch_logits
                else:
                    sub_kvs = [(k[r_start:r_end], v[r_start:r_end]) for k, v in batch_kvs]
                    sub_uf = batch_uf[r_start:r_end] if batch_uf is not None else None
                    sub_logits = batch_logits[r_start:r_end]

                if is_dynamic:
                    rep_logits = sub_logits.repeat_interleave(num_candidates, dim=0)
                    rep_kvs = [
                        (k.repeat_interleave(num_candidates, dim=0), v.repeat_interleave(num_candidates, dim=0))
                        for k, v in sub_kvs
                    ]
                    rep_uf = sub_uf.repeat_interleave(num_candidates, dim=0) if sub_uf is not None else None
                    dyn_all = _decode_learned_dynamic_chunk(
                        model=model, init_logits=rep_logits, init_kvs=rep_kvs, trie=trie,
                        top_k=top_k, beam_size=max(top_k + 2, 12), tokens_per_item=tokens_per_item,
                        temperature=temperature, ad_slot_min=ad_slot_min, ad_slot_max=ad_slot_max,
                        device=dev, stochastic=True, batch_user_features=rep_uf,
                    )
                    for u_i, (uid, _ctx) in enumerate(sub_chunk):
                        u_slates = dyn_all[u_i * num_candidates : (u_i + 1) * num_candidates]
                        results[uid] = [s for s in u_slates if len(s) == top_k]
                    continue

                org_batch = _sample_branch_batched_users(
                    model=model,
                    batch_kvs=sub_kvs,
                    trie=trie,
                    first_token=ORG_TOKEN_ID,
                    tokens_per_item=tokens_per_item,
                    num_candidates=num_candidates,
                    items_per_candidate=top_k,
                    temperature=temperature,
                    device=dev,
                    batch_user_features=sub_uf,
                )
                ad_batch = _sample_branch_batched_users(
                    model=model,
                    batch_kvs=sub_kvs,
                    trie=trie,
                    first_token=AD_TOKEN_ID,
                    tokens_per_item=tokens_per_item,
                    num_candidates=num_candidates,
                    items_per_candidate=ad_items_per_cand,
                    temperature=temperature,
                    device=dev,
                    batch_user_features=sub_uf,
                )
                for (uid, _ctx), org_groups, ad_groups in zip(sub_chunk, org_batch, ad_batch):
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
                    results[uid] = slates
    return results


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
    return sample_candidate_slates_batch(
        model=model,
        user_contexts={0: context_tokens},
        trie=trie,
        num_candidates=num_candidates,
        top_k=top_k,
        tokens_per_item=tokens_per_item,
        temperature=temperature,
        target_ad_slots=target_ad_slots,
        ad_slot_min=ad_slot_min,
        ad_slot_max=ad_slot_max,
        device=device,
        ad_slot_strategy=ad_slot_strategy,
        prefill_batch_size=1,
    )[0]
