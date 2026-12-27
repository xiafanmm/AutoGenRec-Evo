"""AutoGenRec-Evo v2.2: Taobao-MM (MUSE) 100k-300k Large-Vocab Semantic-ID Scaling Benchmark.

Compares 3 fair, identical-backbone CTR + Ranking arms on Taobao-MM (or `--smoke` 2k-item synthetic):
  a) `random_id_baseline`: standard large-vocab random ID embedding table
  b) `multimodal_dense_baseline`: 128-dim SCL multimodal embedding projection (continuous reference)
  c) `semantic_4l_sinkhorn_sid`: 4L last-layer-only Sinkhorn RQ-VAE Semantic-IDs (4x256 / 4x512)

Reports All-Test, Warm, Long-Tail (train_count<=2), and Zero-Shot Cold (train_count==0)
CTR AUC, LogLoss, GAUC, Recall@10, NDCG@10 with 95% Bootstrap CIs, plus Embedding VRAM Compression Ratio.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import log_loss, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from data.taobao_mm_loader import (
    SLICE_LONG_TAIL,
    SLICE_NAMES,
    SLICE_WARM,
    SLICE_ZERO_SHOT_COLD,
    TaobaoMMDataset,
    generate_synthetic_taobao_mm_smoke,
    load_taobao_mm_dataset,
)
from models.rqvae.model import RQVAE
from models.utils import (
    amp_autocast_context,
    build_adamw,
    build_dataloader_kwargs,
    build_grad_scaler,
    configure_cuda_perf,
    resolve_device,
    save_json,
    set_seed,
)


def compute_embedding_compression_stats(
    num_items: int,
    d_model: int,
    num_layers: int = 4,
    codebook_size: int = 256,
    emb_dim: int = 128,
) -> Dict[str, Any]:
    """Compute exact parameter counts, FP32 VRAM (MB), and SID vs Random-ID compression ratio."""
    v = int(num_items) + 1  # +1 for PAD index 0
    d = int(d_model)
    l_cnt = int(num_layers)
    k = int(codebook_size)

    random_id_params = v * d
    sid_codebook_params = l_cnt * k * d
    dense_proj_params = int(emb_dim) * d + d  # Linear(emb_dim, d)
    dense_frozen_table_bytes = v * int(emb_dim) * 4  # FP32 SCL lookup table
    sid_code_index_bytes = v * l_cnt * 2  # int16 semantic code lookup table

    mb = float(1024 * 1024)
    random_id_vram_mb = (random_id_params * 4) / mb
    sid_codebook_vram_mb = (sid_codebook_params * 4) / mb
    sid_total_vram_mb = (sid_codebook_params * 4 + sid_code_index_bytes) / mb
    dense_total_vram_mb = (dense_proj_params * 4 + dense_frozen_table_bytes) / mb

    compression_ratio_params = float(random_id_params) / float(max(1, sid_codebook_params))
    compression_ratio_total_vram = float(random_id_vram_mb) / float(max(1e-9, sid_total_vram_mb))

    return {
        "num_items": int(num_items),
        "d_model": d,
        "num_layers": l_cnt,
        "codebook_size": k,
        "random_id_embedding_params": int(random_id_params),
        "random_id_embedding_vram_mb": round(random_id_vram_mb, 4),
        "sid_codebook_embedding_params": int(sid_codebook_params),
        "sid_codebook_embedding_vram_mb": round(sid_codebook_vram_mb, 4),
        "sid_code_index_vram_mb": round(sid_code_index_bytes / mb, 4),
        "sid_total_embedding_vram_mb": round(sid_total_vram_mb, 4),
        "dense_proj_params": int(dense_proj_params),
        "dense_total_vram_mb": round(dense_total_vram_mb, 4),
        "embedding_param_compression_ratio": round(compression_ratio_params, 2),
        "embedding_total_vram_compression_ratio": round(compression_ratio_total_vram, 2),
    }


def train_taobao_mm_sinkhorn_rqvae(
    item_embeddings: np.ndarray,
    item_has_scl: np.ndarray,
    train_item_counts: np.ndarray,
    device: torch.device,
    num_layers: int = 4,
    codebook_size: int = 256,
    hidden_dim: int = 128,
    latent_dim: int = 32,
    epochs: int = 25,
    batch_size: int = 1024,
    lr: float = 2e-3,
    commitment_cost: float = 0.25,
    sinkhorn_eps: float = 0.05,
    sinkhorn_iters: int = 3,
    max_collision_rate: float = 0.05,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Train 4L last-layer-only Sinkhorn RQ-VAE strictly on train-active items (zero test leakage)."""
    set_seed(seed)
    n_total = int(item_embeddings.shape[0])  # includes PAD at index 0
    emb_dim = int(item_embeddings.shape[1])

    # Strictly train-only active items with valid SCL vectors (cold items NEVER seen in training)
    warm_active = (train_item_counts > 0) & item_has_scl
    warm_active[0] = False
    warm_idx = np.nonzero(warm_active)[0]
    if warm_idx.size < max(8, codebook_size):
        # Fallback if synthetic test has very few warm items
        warm_idx = np.nonzero(train_item_counts > 0)[0]
        warm_idx = warm_idx[warm_idx > 0]

    x_warm = np.ascontiguousarray(item_embeddings[warm_idx], dtype=np.float32)
    model = RQVAE(
        input_dim=emb_dim,
        hidden_dim=int(hidden_dim),
        latent_dim=int(latent_dim),
        num_layers=int(num_layers),
        codebook_size=int(codebook_size),
        commitment_cost=float(commitment_cost),
        use_sinkhorn=True,
        sinkhorn_eps=float(sinkhorn_eps),
        sinkhorn_iters=int(sinkhorn_iters),
        sinkhorn_last_layer_only=True,
    ).to(device)

    # KMeans init on <=32768 warm-only items to stay fast & T4-memory-safe
    rng = np.random.default_rng(int(seed))
    init_sub = x_warm if len(x_warm) <= 32768 else x_warm[rng.choice(len(x_warm), size=32768, replace=False)]
    init_t = torch.from_numpy(init_sub).to(device)
    model.kmeans_init(init_t, seed=seed)

    eff_bs = min(int(batch_size), max(16, len(x_warm)))
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_warm)),
        batch_size=eff_bs,
        shuffle=True,
        **build_dataloader_kwargs(device, num_workers=0),
    )
    opt = build_adamw(model.parameters(), lr=float(lr), weight_decay=1e-4, device=device)
    scaler = build_grad_scaler(device, allow_fp16=True)

    last_loss, last_recon = 0.0, 0.0
    for ep in range(1, int(epochs) + 1):
        model.train()
        tl, tr, nb = 0.0, 0.0, 0
        for (bx,) in loader:
            bx = bx.to(device, non_blocking=(device.type == "cuda"))
            opt.zero_grad(set_to_none=True)
            with amp_autocast_context(device, allow_fp16=True):
                out = model(bx)
                loss = out["loss"]
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            tl += float(loss.detach().item())
            tr += float(out["recon_loss"].detach().item())
            nb += 1
        last_loss = tl / max(1, nb)
        last_recon = tr / max(1, nb)
        if ep < int(epochs) and ep % 5 == 0:
            model.reset_dead_codes(init_t)

    # Deterministic item-independent encoding (argmin on Sinkhorn-trained codebooks -> zero test leakage)
    model.eval()
    prev_flags = [vq.use_sinkhorn for vq in model.quantizers]
    for vq in model.quantizers:
        vq.use_sinkhorn = False
    codes = np.zeros((n_total, int(num_layers)), dtype=np.int64)
    with torch.no_grad():
        for start in range(1, n_total, 4096):
            end = min(n_total, start + 4096)
            bx = torch.from_numpy(item_embeddings[start:end]).to(device)
            codes[start:end] = model.encode_codes(bx)
    for vq, flg in zip(model.quantizers, prev_flags):
        vq.use_sinkhorn = flg

    valid_codes = codes[1:]
    layer_util = [round(float(len(np.unique(valid_codes[:, l])) / codebook_size), 6) for l in range(int(num_layers))]
    uniq_tuples = np.unique(valid_codes, axis=0) if len(valid_codes) > 0 else np.empty((0, int(num_layers)))
    raw_collisions = int(len(valid_codes) - len(uniq_tuples))
    raw_collision_rate = float(raw_collisions / max(1, len(valid_codes)))
    stats = {
        "num_train_items_used": int(len(warm_idx)),
        "num_items_encoded": int(len(valid_codes)),
        "num_layers": int(num_layers),
        "codebook_size": int(codebook_size),
        "sinkhorn_last_layer_only": True,
        "final_loss": round(last_loss, 6),
        "final_recon_loss": round(last_recon, 6),
        "layer_utilization": layer_util,
        "mean_codebook_utilization": round(float(np.mean(layer_util)), 6),
        "raw_collision_count": raw_collisions,
        "raw_collision_rate": round(raw_collision_rate, 6),
        "max_collision_rate_gate": float(max_collision_rate),
        "collision_gate_passed": bool(raw_collision_rate < float(max_collision_rate)),
    }
    return codes, stats


class TaobaoMMCTRModel(nn.Module):
    """Fair identical-backbone DIN-style Target-Attention CTR model for 3 item-encoding arms."""

    def __init__(
        self,
        arm: str,
        num_items: int,
        d_model: int = 64,
        item_embeddings: Optional[np.ndarray] = None,
        sid_codes: Optional[np.ndarray] = None,
        codebook_size: int = 256,
        num_layers: int = 4,
    ) -> None:
        super().__init__()
        self.arm = str(arm)
        self.d_model = int(d_model)
        self.num_items = int(num_items)

        if self.arm == "random_id_baseline":
            self.item_emb = nn.Embedding(self.num_items + 1, self.d_model, padding_idx=0)
            nn.init.normal_(self.item_emb.weight, mean=0.0, std=0.02)
            with torch.no_grad():
                self.item_emb.weight[0].zero_()
        elif self.arm == "multimodal_dense_baseline":
            if item_embeddings is None:
                raise ValueError("multimodal_dense_baseline requires item_embeddings")
            self.register_buffer("dense_table", torch.from_numpy(np.ascontiguousarray(item_embeddings, dtype=np.float32)))
            self.dense_proj = nn.Sequential(nn.Linear(int(item_embeddings.shape[1]), self.d_model), nn.LayerNorm(self.d_model))
        elif self.arm == "semantic_4l_sinkhorn_sid":
            if sid_codes is None:
                raise ValueError("semantic_4l_sinkhorn_sid requires sid_codes")
            self.register_buffer("sid_table", torch.from_numpy(np.ascontiguousarray(sid_codes, dtype=np.int64)))
            self.sid_embs = nn.ModuleList([nn.Embedding(int(codebook_size), self.d_model) for _ in range(int(num_layers))])
            for emb in self.sid_embs:
                nn.init.normal_(emb.weight, mean=0.0, std=0.02)
            self.sid_norm = nn.LayerNorm(self.d_model)
        else:
            raise ValueError(f"Unknown arm: {arm}")

        # Shared DIN-style target attention + interaction MLP head across all 3 arms
        self.attn_scale = 1.0 / math.sqrt(float(self.d_model))
        self.mlp = nn.Sequential(
            nn.Linear(self.d_model * 5, self.d_model * 2),
            nn.LayerNorm(self.d_model * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(self.d_model * 2, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, 1),
        )

    def encode_items(self, item_ids: torch.Tensor) -> torch.Tensor:
        pad_mask = (item_ids == 0).unsqueeze(-1)
        if self.arm == "random_id_baseline":
            return self.item_emb(item_ids)
        if self.arm == "multimodal_dense_baseline":
            x = self.dense_proj(self.dense_table[item_ids])
            return x.masked_fill(pad_mask, 0.0)
        # semantic_4l_sinkhorn_sid: sum of L semantic codebook embeddings + LayerNorm
        codes = self.sid_table[item_ids]  # (..., L)
        acc = torch.zeros((*item_ids.shape, self.d_model), device=item_ids.device, dtype=self.sid_embs[0].weight.dtype)
        for l_idx, emb in enumerate(self.sid_embs):
            acc = acc + emb(codes[..., l_idx])
        return self.sid_norm(acc).masked_fill(pad_mask, 0.0)

    def forward(self, hist_items: torch.Tensor, target_item: torch.Tensor) -> torch.Tensor:
        h_emb = self.encode_items(hist_items)  # (B, L, D)
        t_emb = self.encode_items(target_item)  # (B, D)
        valid = (hist_items > 0)  # (B, L)
        valid_f = valid.unsqueeze(-1).to(h_emb.dtype)
        denom = valid_f.sum(dim=1).clamp_min(1.0)
        h_mean = (h_emb * valid_f).sum(dim=1) / denom

        # Target-to-history scaled dot-product attention (DIN-style)
        scores = (h_emb * t_emb.unsqueeze(1)).sum(dim=-1) * self.attn_scale  # (B, L)
        scores = scores.masked_fill(~valid, -1e4)
        attn_w = torch.softmax(scores, dim=-1) * valid.to(scores.dtype)
        attn_w = attn_w / attn_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        h_attn = torch.bmm(attn_w.unsqueeze(1), h_emb).squeeze(1)

        feat = torch.cat([t_emb, h_mean, h_attn, t_emb * h_attn, t_emb - h_attn], dim=-1)
        return self.mlp(feat).squeeze(-1)


def train_and_predict_ctr_arm(
    arm: str,
    dataset: TaobaoMMDataset,
    device: torch.device,
    sid_codes: Optional[np.ndarray] = None,
    d_model: int = 64,
    codebook_size: int = 256,
    num_layers: int = 4,
    epochs: int = 4,
    batch_size: int = 512,
    lr: float = 2e-3,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Train one CTR arm with T4-safe FP16 AMP and return test click probabilities + metadata."""
    set_seed(seed)
    t0 = time.perf_counter()
    model = TaobaoMMCTRModel(
        arm=arm, num_items=dataset.num_items, d_model=d_model,
        item_embeddings=dataset.item_embeddings if arm == "multimodal_dense_baseline" else None,
        sid_codes=sid_codes if arm == "semantic_4l_sinkhorn_sid" else None,
        codebook_size=codebook_size, num_layers=num_layers,
    ).to(device)

    tr_ds = TensorDataset(
        torch.from_numpy(dataset.train_hist_items),
        torch.from_numpy(dataset.train_item_ids),
        torch.from_numpy(dataset.train_labels),
    )
    te_ds = TensorDataset(torch.from_numpy(dataset.test_hist_items), torch.from_numpy(dataset.test_item_ids))
    dl_kw = build_dataloader_kwargs(device, num_workers=0)
    tr_loader = DataLoader(tr_ds, batch_size=int(batch_size), shuffle=True, **dl_kw)
    te_loader = DataLoader(te_ds, batch_size=int(batch_size) * 2, shuffle=False, **dl_kw)

    opt = build_adamw(model.parameters(), lr=float(lr), weight_decay=1e-4, device=device)
    scaler = build_grad_scaler(device, allow_fp16=True)
    criterion = nn.BCEWithLogitsLoss()
    use_cuda = device.type == "cuda"

    final_loss = 0.0
    for _ in range(int(epochs)):
        model.train()
        tot, nb = 0.0, 0
        for bh, bi, by in tr_loader:
            bh = bh.to(device, non_blocking=use_cuda)
            bi = bi.to(device, non_blocking=use_cuda)
            by = by.to(device, non_blocking=use_cuda)
            opt.zero_grad(set_to_none=True)
            with amp_autocast_context(device, allow_fp16=True):
                logits = model(bh, bi)
                loss = criterion(logits, by)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            tot += float(loss.detach().item())
            nb += 1
        final_loss = tot / max(1, nb)

    model.eval()
    preds: List[np.ndarray] = []
    with torch.no_grad():
        for bh, bi in te_loader:
            bh = bh.to(device, non_blocking=use_cuda)
            bi = bi.to(device, non_blocking=use_cuda)
            with amp_autocast_context(device, allow_fp16=True):
                probs = torch.sigmoid(model(bh, bi)).float().cpu().numpy()
            preds.append(probs)
    y_prob = np.concatenate(preds, axis=0) if preds else np.zeros(0, dtype=np.float32)
    trainable_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    info = {
        "arm": arm,
        "trainable_params": trainable_params,
        "final_train_bce": round(final_loss, 6),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    return y_prob, info


def _compute_point_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    user_ids: np.ndarray,
    k: int = 10,
) -> Dict[str, float]:
    """Compute CTR AUC, LogLoss, Group-AUC (GAUC), Recall@K, and NDCG@K."""
    n = int(len(y_true))
    if n == 0:
        return {"auc": 0.5, "logloss": 0.693147, "gauc": 0.5, f"recall@{k}": 0.0, f"ndcg@{k}": 0.0}

    p_clip = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y_bin = np.asarray(y_true, dtype=np.float64)
    auc = float(roc_auc_score(y_bin, p_clip)) if (0.0 < y_bin.mean() < 1.0) else 0.5
    ll = float(log_loss(y_bin, p_clip, labels=[0.0, 1.0]))

    # Group-AUC (weighted by impression count) & per-user Recall@K / NDCG@K
    order_u = np.argsort(user_ids, kind="mergesort")
    u_sorted = user_ids[order_u]
    y_sorted = y_bin[order_u]
    p_sorted = p_clip[order_u]
    _, split_idx = np.unique(u_sorted, return_index=True)
    ends = np.append(split_idx[1:], n)

    gauc_num, gauc_den = 0.0, 0.0
    recalls: List[float] = []
    ndcgs: List[float] = []
    discounts = 1.0 / np.log2(np.arange(2, int(k) + 2, dtype=np.float64))

    for s, e in zip(split_idx.tolist(), ends.tolist()):
        yu = y_sorted[s:e]
        pu = p_sorted[s:e]
        n_pos = float(yu.sum())
        cnt = e - s
        if n_pos > 0.0 and n_pos < float(cnt):
            gauc_num += float(roc_auc_score(yu, pu)) * float(cnt)
            gauc_den += float(cnt)
        if n_pos > 0.0:
            rank = np.argsort(-pu, kind="mergesort")[: int(k)]
            rel = yu[rank]
            recalls.append(float(rel.sum() / n_pos))
            dcg = float(np.sum(rel * discounts[: len(rel)]))
            ideal_len = min(int(n_pos), int(k))
            idcg = float(np.sum(discounts[:ideal_len]))
            ndcgs.append(dcg / max(idcg, 1e-9))

    return {
        "auc": auc,
        "logloss": ll,
        "gauc": (gauc_num / gauc_den) if gauc_den > 0.0 else auc,
        f"recall@{k}": float(np.mean(recalls)) if recalls else 0.0,
        f"ndcg@{k}": float(np.mean(ndcgs)) if ndcgs else 0.0,
    }


def evaluate_slice_with_bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    user_ids: np.ndarray,
    k: int = 10,
    n_bootstrap: int = 100,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate a test slice with point estimates and 95% user-clustered Bootstrap CIs."""
    point = _compute_point_metrics(y_true, y_prob, user_ids, k=k)
    n = int(len(y_true))
    uniq_u = np.unique(user_ids)
    n_u = int(len(uniq_u))
    if n < 4 or n_u < 2 or int(n_bootstrap) <= 1:
        ci = {m: [round(v, 6), round(v, 6)] for m, v in point.items()}
        return {
            "num_samples": n,
            "num_users": n_u,
            "metrics": {m: round(v, 6) for m, v in point.items()},
            "ci_95": ci,
        }

    # Pre-index user groups for fast user-level cluster bootstrap
    u_to_idx: Dict[int, np.ndarray] = {}
    order_u = np.argsort(user_ids, kind="mergesort")
    u_sorted = user_ids[order_u]
    u_vals, split_idx = np.unique(u_sorted, return_index=True)
    ends = np.append(split_idx[1:], n)
    groups = [order_u[s:e] for s, e in zip(split_idx.tolist(), ends.tolist())]
    del u_to_idx, u_vals

    rng = np.random.default_rng(int(seed))
    boot: Dict[str, List[float]] = {m: [] for m in point}
    for _ in range(int(n_bootstrap)):
        sampled_g = rng.integers(0, len(groups), size=len(groups))
        idx = np.concatenate([groups[g] for g in sampled_g])
        # Assign distinct synthetic user IDs per resampled cluster to preserve GAUC grouping
        synth_u = np.concatenate([np.full(len(groups[g]), j, dtype=np.int64) for j, g in enumerate(sampled_g)])
        res = _compute_point_metrics(y_true[idx], y_prob[idx], synth_u, k=k)
        for m, v in res.items():
            boot[m].append(v)

    ci_95 = {
        m: [round(float(np.percentile(vals, 2.5)), 6), round(float(np.percentile(vals, 97.5)), 6)]
        for m, vals in boot.items()
    }
    return {
        "num_samples": n,
        "num_users": n_u,
        "metrics": {m: round(v, 6) for m, v in point.items()},
        "ci_95": ci_95,
    }


def evaluate_all_slices(
    dataset: TaobaoMMDataset,
    y_prob: np.ndarray,
    k: int = 10,
    n_bootstrap: int = 100,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate predictions on All-Test, Warm, Long-Tail, and Zero-Shot Cold slices."""
    out: Dict[str, Any] = {}
    out["all_test"] = evaluate_slice_with_bootstrap_ci(
        dataset.test_labels, y_prob, dataset.test_user_ids, k=k, n_bootstrap=n_bootstrap, seed=seed
    )
    for slice_id in (SLICE_WARM, SLICE_LONG_TAIL, SLICE_ZERO_SHOT_COLD):
        name = SLICE_NAMES[slice_id]
        mask = dataset.test_slices == slice_id
        out[name] = evaluate_slice_with_bootstrap_ci(
            dataset.test_labels[mask],
            y_prob[mask],
            dataset.test_user_ids[mask],
            k=k,
            n_bootstrap=n_bootstrap,
            seed=seed + int(slice_id) + 1,
        )
    return out


def render_v22_markdown_report(summary: Mapping[str, Any]) -> str:
    """Render concise Markdown report for `v22_taobao_mm_report.md`."""
    meta = summary["dataset"]
    comp = summary["embedding_compression"]
    rq = summary["rqvae_stats"]
    arms = summary["arms"]
    lines = [
        "# AutoGenRec-Evo v2.2: Taobao-MM Large-Vocab Semantic-ID Scaling Report",
        "",
        "## 1. Dataset & Vocabulary Scale",
        f"- **Source**: `{meta.get('source', 'unknown')}` | **Items**: `{meta['num_items']:,}` "
        f"(Train vocab: `{meta['num_train_vocab_items']:,}`, Test-only Cold: `{meta['num_test_only_cold_items']:,}`)",
        f"- **Rows**: Train `{meta['num_train_rows']:,}` | Test `{meta['num_test_rows']:,}` | "
        f"**Zero Test Leakage**: `{meta.get('zero_test_leakage', True)}`",
        f"- **Test Slices**: Warm `{meta['test_slice_counts']['warm']:,}` | "
        f"Long-Tail (<=2) `{meta['test_slice_counts']['long_tail']:,}` | "
        f"Zero-Shot Cold (0) `{meta['test_slice_counts']['zero_shot_cold']:,}`",
        "",
        "## 2. 4L Sinkhorn RQ-VAE & Embedding VRAM Compression",
        f"- **Codebook**: `{rq['num_layers']} x {rq['codebook_size']}` (last-layer-only Sinkhorn) | "
        f"**Mean Utilization**: `{rq['mean_codebook_utilization']:.2%}` | "
        f"**Raw Collision Rate**: `{rq['raw_collision_rate']:.4%}` (Gate `< {rq['max_collision_rate_gate']:.0%}`: "
        f"`{'PASS' if rq['collision_gate_passed'] else 'FAIL'}`)",
        f"- **Random-ID Embedding Table**: `{comp['random_id_embedding_params']:,}` params (`{comp['random_id_embedding_vram_mb']:.3f} MB` FP32)",
        f"- **4L SID Codebook Table**: `{comp['sid_codebook_embedding_params']:,}` params (`{comp['sid_codebook_embedding_vram_mb']:.3f} MB` FP32, "
        f"total w/ int16 index `{comp['sid_total_embedding_vram_mb']:.3f} MB`)",
        f"- **Embedding Param Compression Ratio**: **`{comp['embedding_param_compression_ratio']:.2f}x`** "
        f"(Total VRAM Compression: **`{comp['embedding_total_vram_compression_ratio']:.2f}x`**)",
        "",
        "## 3. Three-Arm Fair Comparison (CTR AUC / LogLoss / GAUC / Recall@10 / NDCG@10)",
    ]
    for sl in ("all_test", "warm", "long_tail", "zero_shot_cold"):
        lines.append(f"\n### Slice: `{sl}`")
        lines.append("| Arm | AUC (95% CI) | LogLoss | GAUC | Recall@10 | NDCG@10 |")
        lines.append("|---|---|---|---|---|---|")
        for arm_name in ("random_id_baseline", "multimodal_dense_baseline", "semantic_4l_sinkhorn_sid"):
            if arm_name not in arms:
                continue
            sdata = arms[arm_name]["slices"][sl]
            m = sdata["metrics"]
            ci = sdata["ci_95"]["auc"]
            lines.append(
                f"| `{arm_name}` | {m['auc']:.4f} [{ci[0]:.4f}, {ci[1]:.4f}] | "
                f"{m['logloss']:.4f} | {m['gauc']:.4f} | {m['recall@10']:.4f} | {m['ndcg@10']:.4f} |"
            )
    deltas = summary.get("sid_vs_random_id_delta", {})
    if deltas:
        lines.extend(["", "## 4. Semantic-ID vs Random-ID Delta (`SID - RandomID`)"])
        for sl, d in deltas.items():
            lines.append(
                f"- `{sl}`: ΔAUC `{d['delta_auc']:+.4f}`, ΔGAUC `{d['delta_gauc']:+.4f}`, "
                f"ΔLogLoss `{d['delta_logloss']:+.4f}`, ΔNDCG@10 `{d['delta_ndcg@10']:+.4f}`"
            )
    return "\n".join(lines) + "\n"


def run_v22_benchmark(args: argparse.Namespace) -> Dict[str, Any]:
    """End-to-end orchestrator for v2.2 Taobao-MM 3-arm scaling benchmark."""
    set_seed(int(args.seed))
    device = resolve_device(args.device)
    perf = configure_cuda_perf(device)

    if args.smoke:
        dataset = generate_synthetic_taobao_mm_smoke(
            num_items=int(args.max_items),
            num_users=300,
            num_train=6000,
            num_test=2400,
            max_hist_len=int(args.max_hist_len),
            seed=int(args.seed),
        )
    else:
        dataset = load_taobao_mm_dataset(
            data_dir=args.data_dir,
            num_train_shards=int(args.num_train_shards),
            num_test_shards=int(args.num_test_shards),
            max_items=int(args.max_items),
            max_hist_len=int(args.max_hist_len),
            max_train_rows=args.max_train_rows,
            max_test_rows=args.max_test_rows,
            auto_download=bool(args.auto_download),
        )

    comp = compute_embedding_compression_stats(
        num_items=dataset.num_items,
        d_model=int(args.d_model),
        num_layers=int(args.num_layers),
        codebook_size=int(args.codebook_size),
        emb_dim=dataset.emb_dim,
    )

    sid_codes, rq_stats = train_taobao_mm_sinkhorn_rqvae(
        item_embeddings=dataset.item_embeddings,
        item_has_scl=dataset.item_has_scl,
        train_item_counts=dataset.train_item_counts,
        device=device,
        num_layers=int(args.num_layers),
        codebook_size=int(args.codebook_size),
        epochs=int(args.rqvae_epochs),
        batch_size=int(args.rqvae_batch_size),
        max_collision_rate=float(args.max_collision_rate),
        seed=int(args.seed),
    )

    if bool(args.fail_on_collision_gate) and not rq_stats["collision_gate_passed"]:
        raise RuntimeError(
            f"RQ-VAE raw collision gate FAILED: {rq_stats['raw_collision_rate']:.4%} >= "
            f"{rq_stats['max_collision_rate_gate']:.2%}. Aborting before downstream CTR training."
        )

    arms_out: Dict[str, Any] = {}
    for arm_name in ("random_id_baseline", "multimodal_dense_baseline", "semantic_4l_sinkhorn_sid"):
        y_prob, train_info = train_and_predict_ctr_arm(
            arm=arm_name,
            dataset=dataset,
            device=device,
            sid_codes=sid_codes if arm_name == "semantic_4l_sinkhorn_sid" else None,
            d_model=int(args.d_model),
            codebook_size=int(args.codebook_size),
            num_layers=int(args.num_layers),
            epochs=int(args.epochs),
            batch_size=int(args.batch_size),
            lr=float(args.lr),
            seed=int(args.seed),
        )
        slices = evaluate_all_slices(
            dataset, y_prob, k=10, n_bootstrap=int(args.n_bootstrap), seed=int(args.seed)
        )
        arms_out[arm_name] = {"train": train_info, "slices": slices}

    deltas: Dict[str, Dict[str, float]] = {}
    for sl in ("all_test", "warm", "long_tail", "zero_shot_cold"):
        m_sid = arms_out["semantic_4l_sinkhorn_sid"]["slices"][sl]["metrics"]
        m_rid = arms_out["random_id_baseline"]["slices"][sl]["metrics"]
        deltas[sl] = {
            "delta_auc": round(m_sid["auc"] - m_rid["auc"], 6),
            "delta_gauc": round(m_sid["gauc"] - m_rid["gauc"], 6),
            "delta_logloss": round(m_sid["logloss"] - m_rid["logloss"], 6),
            "delta_recall@10": round(m_sid["recall@10"] - m_rid["recall@10"], 6),
            "delta_ndcg@10": round(m_sid["ndcg@10"] - m_rid["ndcg@10"], 6),
        }

    summary = {
        "version": "v2.2-taobao-mm-scaling",
        "device_perf": perf,
        "dataset": dataset.metadata,
        "embedding_compression": comp,
        "rqvae_stats": rq_stats,
        "arms": arms_out,
        "sid_vs_random_id_delta": deltas,
    }
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(summary, out_dir / "v22_taobao_mm_summary.json")
    (out_dir / "v22_taobao_mm_report.md").write_text(render_v22_markdown_report(summary), encoding="utf-8")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="AutoGenRec-Evo v2.2 Taobao-MM Large-Vocab SID Scaling Benchmark")
    p.add_argument("--smoke", action="store_true", help="Run zero-network 2k-item synthetic smoke benchmark")
    p.add_argument("--data-dir", type=str, default="data/raw/taobao_mm")
    p.add_argument("--output-dir", type=str, default="reports/v22_taobao_mm")
    p.add_argument("--auto-download", action="store_true", help="Auto-download <7GB Taobao-MM subset from HF")
    p.add_argument("--num-train-shards", type=int, default=2)
    p.add_argument("--num-test-shards", type=int, default=1)
    p.add_argument("--max-items", type=int, default=200000)
    p.add_argument("--max-hist-len", type=int, default=50)
    p.add_argument("--max-train-rows", type=int, default=None)
    p.add_argument("--max-test-rows", type=int, default=None)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--num-layers", type=int, default=4)
    p.add_argument("--codebook-size", type=int, default=256)
    p.add_argument("--rqvae-epochs", type=int, default=25)
    p.add_argument("--rqvae-batch-size", type=int, default=1024)
    p.add_argument("--max-collision-rate", type=float, default=0.05)
    p.add_argument("--fail-on-collision-gate", action="store_true")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--n-bootstrap", type=int, default=100)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.smoke:
        # Sensible fast CPU defaults when --smoke is passed without overriding scale flags
        if args.max_items == 200000:
            args.max_items = 2000
        if args.codebook_size == 256:
            args.codebook_size = 64
        if args.max_hist_len == 50:
            args.max_hist_len = 24
        if args.rqvae_epochs == 25:
            args.rqvae_epochs = 25
        if args.rqvae_batch_size == 1024:
            args.rqvae_batch_size = 128
        if args.epochs == 4:
            args.epochs = 4
        if args.n_bootstrap == 100:
            args.n_bootstrap = 50
    summary = run_v22_benchmark(args)
    d = summary["sid_vs_random_id_delta"]
    comp = summary["embedding_compression"]
    rq = summary["rqvae_stats"]
    print(
        f"[v2.2 Taobao-MM] items={summary['dataset']['num_items']} | "
        f"RQ-VAE util={rq['mean_codebook_utilization']:.2%} coll={rq['raw_collision_rate']:.4%} "
        f"(gate={'PASS' if rq['collision_gate_passed'] else 'FAIL'}) | "
        f"VRAM compress={comp['embedding_param_compression_ratio']:.1f}x | "
        f"Cold dAUC={d['zero_shot_cold']['delta_auc']:+.4f} "
        f"Tail dAUC={d['long_tail']['delta_auc']:+.4f} "
        f"All dAUC={d['all_test']['delta_auc']:+.4f}"
    )
    return summary


if __name__ == "__main__":
    main()
