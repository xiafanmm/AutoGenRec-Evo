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

    # W3: Evaluate codebook utilization & raw collision strictly on items with valid SCL embeddings
    all_codes = codes[1:]
    has_scl_items = np.asarray(item_has_scl[1:], dtype=np.bool_)
    scl_valid_codes = all_codes[has_scl_items]
    n_scl_valid = int(len(scl_valid_codes))
    n_missing_scl = int(len(all_codes) - n_scl_valid)
    scl_cov = float(n_scl_valid / max(1, len(all_codes)))

    if n_scl_valid > 0:
        layer_util = [round(float(len(np.unique(scl_valid_codes[:, l])) / codebook_size), 6) for l in range(int(num_layers))]
        uniq_tuples = np.unique(scl_valid_codes, axis=0)
        raw_collisions = int(n_scl_valid - len(uniq_tuples))
        raw_collision_rate = float(raw_collisions / n_scl_valid)
    else:
        layer_util = [0.0 for _ in range(int(num_layers))]
        raw_collisions = 0
        raw_collision_rate = 0.0

    stats = {
        "num_train_items_used": int(len(warm_idx)),
        "num_items_encoded": int(len(all_codes)),
        "num_scl_valid_items": n_scl_valid,
        "num_missing_scl_items": n_missing_scl,
        "scl_item_coverage": round(scl_cov, 6),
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
        num_train_vocab_items: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.arm = str(arm)
        self.d_model = int(d_model)
        self.num_items = int(num_items)
        # B4: random_id_baseline allocates embedding table strictly on train vocab size (unseen test cold -> <UNK>=0)
        self.num_train_vocab_items = int(num_train_vocab_items) if num_train_vocab_items is not None else self.num_items

        if self.arm == "random_id_baseline":
            self.item_emb = nn.Embedding(self.num_train_vocab_items + 1, self.d_model, padding_idx=0)
            nn.init.normal_(self.item_emb.weight, mean=0.0, std=0.02)
            with torch.no_grad():
                self.item_emb.weight[0].zero_()
            self.id_norm = nn.LayerNorm(self.d_model)  # W2: symmetric LayerNorm across all 3 arms
        elif self.arm == "multimodal_dense_baseline":
            if item_embeddings is None:
                raise ValueError("multimodal_dense_baseline requires item_embeddings")
            self.register_buffer("dense_table", torch.from_numpy(np.ascontiguousarray(item_embeddings, dtype=np.float32)))
            self.dense_proj = nn.Sequential(nn.Linear(int(item_embeddings.shape[1]), self.d_model), nn.LayerNorm(self.d_model))
        elif self.arm == "semantic_4l_sinkhorn_sid":
            if sid_codes is None:
                raise ValueError("semantic_4l_sinkhorn_sid requires sid_codes")
            # W2: store sid_table in int16 (2 bytes/token) to match VRAM compression accounting
            self.register_buffer("sid_table", torch.from_numpy(np.ascontiguousarray(sid_codes, dtype=np.int16)))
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
            unk_mask = (item_ids <= 0) | (item_ids > self.num_train_vocab_items)
            safe_ids = torch.where(unk_mask, torch.zeros_like(item_ids), item_ids)
            return self.id_norm(self.item_emb(safe_ids)).masked_fill(unk_mask.unsqueeze(-1), 0.0)
        if self.arm == "multimodal_dense_baseline":
            x = self.dense_proj(self.dense_table[item_ids])
            return x.masked_fill(pad_mask, 0.0)
        # semantic_4l_sinkhorn_sid: sum of L semantic codebook embeddings + LayerNorm
        codes = self.sid_table[item_ids].long()  # (..., L)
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

    def score_candidates(self, hist_items: torch.Tensor, candidate_items: torch.Tensor) -> torch.Tensor:
        """Score C candidates [i_pos, i_neg_1..M] per user under identical history context (B, L)."""
        h_emb = self.encode_items(hist_items)  # (B, L, D)
        t_emb = self.encode_items(candidate_items)  # (B, C, D)
        valid = (hist_items > 0)  # (B, L)
        valid_f = valid.unsqueeze(-1).to(h_emb.dtype)
        denom = valid_f.sum(dim=1).clamp_min(1.0)
        h_mean = ((h_emb * valid_f).sum(dim=1) / denom).unsqueeze(1).expand(-1, candidate_items.size(1), -1)

        scores = torch.bmm(t_emb, h_emb.transpose(1, 2)) * self.attn_scale  # (B, C, L)
        scores = scores.masked_fill(~valid.unsqueeze(1), -1e4)
        attn_w = torch.softmax(scores, dim=-1) * valid.unsqueeze(1).to(scores.dtype)
        attn_w = attn_w / attn_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        h_attn = torch.bmm(attn_w, h_emb)  # (B, C, D)

        feat = torch.cat([t_emb, h_mean, h_attn, t_emb * h_attn, t_emb - h_attn], dim=-1)
        return self.mlp(feat).squeeze(-1)


def sample_same_user_negatives(
    dataset: TaobaoMMDataset,
    num_neg_sample: int = 99,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample M=99 uninteracted catalog items per positive test row for same-user candidate ranking."""
    pos_test_idx = np.nonzero(dataset.test_labels > 0.5)[0].astype(np.int64)
    n_pos = int(len(pos_test_idx))
    num_items = int(dataset.num_items)
    m_neg = min(int(num_neg_sample), max(1, num_items - 1))
    if n_pos == 0 or num_items <= 1:
        return pos_test_idx, np.zeros((n_pos, 0), dtype=np.int64)

    pos_users = {int(u) for u in dataset.test_user_ids[pos_test_idx].tolist()}
    user_interacted: Dict[int, set[int]] = {u: set() for u in pos_users}
    for u_arr, i_arr, y_arr, h_mat in (
        (dataset.train_user_ids, dataset.train_item_ids, dataset.train_labels, dataset.train_hist_items),
        (dataset.test_user_ids, dataset.test_item_ids, dataset.test_labels, dataset.test_hist_items),
    ):
        for r_idx, u_raw in enumerate(u_arr.tolist()):
            u = int(u_raw)
            if u not in user_interacted:
                continue
            if float(y_arr[r_idx]) > 0.5 and int(i_arr[r_idx]) > 0:
                user_interacted[u].add(int(i_arr[r_idx]))
            nz_h = h_mat[r_idx][h_mat[r_idx] > 0]
            if nz_h.size > 0:
                user_interacted[u].update(int(x) for x in nz_h.tolist())

    rng = np.random.default_rng(int(seed) + 17)
    neg_mat = np.empty((n_pos, m_neg), dtype=np.int64)
    pre_draws = rng.integers(1, num_items + 1, size=(n_pos, m_neg + 48), dtype=np.int64)
    all_items: Optional[np.ndarray] = None
    for p_i, row_idx in enumerate(pos_test_idx.tolist()):
        u = int(dataset.test_user_ids[row_idx])
        i_pos = int(dataset.test_item_ids[row_idx])
        forbid = user_interacted[u] | {i_pos}
        if num_items - len(forbid) >= m_neg * 2:
            chosen: List[int] = []
            seen: set[int] = set()
            for cand in pre_draws[p_i].tolist():
                c_id = int(cand)
                if c_id not in forbid and c_id not in seen:
                    seen.add(c_id)
                    chosen.append(c_id)
                    if len(chosen) == m_neg:
                        break
            while len(chosen) < m_neg:
                c_id = int(rng.integers(1, num_items + 1))
                if c_id not in forbid and c_id not in seen:
                    seen.add(c_id)
                    chosen.append(c_id)
            neg_mat[p_i] = chosen
        else:
            if all_items is None:
                all_items = np.arange(1, num_items + 1, dtype=np.int64)
            forbid_arr = np.fromiter(forbid, dtype=np.int64, count=len(forbid))
            avail = np.setdiff1d(all_items, forbid_arr, assume_unique=False)
            if avail.size == 0:
                avail = all_items[all_items != i_pos]
            neg_mat[p_i] = rng.choice(avail, size=m_neg, replace=(avail.size < m_neg))
    return pos_test_idx, neg_mat


def predict_same_user_candidate_scores(
    model: TaobaoMMCTRModel,
    dataset: TaobaoMMDataset,
    pos_test_idx: np.ndarray,
    neg_item_ids: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    """Score [i_pos, i_neg_1..M] for each positive test row under its own user history context."""
    n_test = int(len(dataset.test_labels))
    m_neg = int(neg_item_ids.shape[1]) if neg_item_ids.ndim == 2 else 0
    cand_scores = np.zeros((n_test, 1 + m_neg), dtype=np.float32)
    if len(pos_test_idx) == 0 or m_neg == 0:
        return cand_scores

    pos_hists = dataset.test_hist_items[pos_test_idx]
    pos_items = dataset.test_item_ids[pos_test_idx][:, None]
    all_cands = np.concatenate([pos_items, neg_item_ids], axis=1)
    use_cuda = device.type == "cuda"
    eff_bs = max(16, int(batch_size) // 2)

    model.eval()
    chunks: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(pos_test_idx), eff_bs):
            end = min(len(pos_test_idx), start + eff_bs)
            bh = torch.from_numpy(pos_hists[start:end]).to(device, non_blocking=use_cuda)
            bc = torch.from_numpy(all_cands[start:end]).to(device, non_blocking=use_cuda)
            with amp_autocast_context(device, allow_fp16=True):
                logits = model.score_candidates(bh, bc).float().cpu().numpy()
            chunks.append(logits)
    cand_scores[pos_test_idx] = np.concatenate(chunks, axis=0)
    return cand_scores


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
    state_dict_out: Optional[Dict[str, np.ndarray]] = None,
    ranking_candidates: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    cand_scores_out: Optional[Dict[str, np.ndarray]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Train one CTR arm with T4-safe FP16 AMP and return test click probabilities + metadata."""
    set_seed(seed)
    t0 = time.perf_counter()
    n_train_vocab = int(dataset.metadata.get("num_train_vocab_items", dataset.num_items))
    model = TaobaoMMCTRModel(
        arm=arm, num_items=dataset.num_items, d_model=d_model,
        item_embeddings=dataset.item_embeddings if arm == "multimodal_dense_baseline" else None,
        sid_codes=sid_codes if arm == "semantic_4l_sinkhorn_sid" else None,
        codebook_size=codebook_size, num_layers=num_layers,
        num_train_vocab_items=n_train_vocab,
    ).to(device)

    tr_ds = TensorDataset(
        torch.from_numpy(dataset.train_hist_items),
        torch.from_numpy(dataset.train_item_ids),
        torch.from_numpy(dataset.train_labels),
    )
    te_ds = TensorDataset(torch.from_numpy(dataset.test_hist_items), torch.from_numpy(dataset.test_item_ids))
    dl_kw = build_dataloader_kwargs(device, num_workers=0)
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    tr_loader = DataLoader(tr_ds, batch_size=int(batch_size), shuffle=True, generator=gen, **dl_kw)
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
    if state_dict_out is not None:
        for k_name, param in model.named_parameters():
            state_dict_out[k_name] = param.detach().cpu().numpy().copy()
    if ranking_candidates is not None and cand_scores_out is not None:
        pos_idx_r, neg_ids_r = ranking_candidates
        cand_scores_out["cand_scores"] = predict_same_user_candidate_scores(
            model=model,
            dataset=dataset,
            pos_test_idx=pos_idx_r,
            neg_item_ids=neg_ids_r,
            device=device,
            batch_size=int(batch_size),
        )
    trainable_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    info = {
        "arm": arm,
        "trainable_params": trainable_params,
        "final_train_bce": round(final_loss, 6),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    return y_prob, info


def _eval_per_user_stats(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    user_ids: np.ndarray,
    k: int = 10,
    seed: int = 42,
    same_user_cand_scores: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute exact point metrics + per-user sufficient stats for fast vectorized Bootstrap (B2+W1).

    - GAUC: strictly weighted over users with 0 < n_pos < cnt; returns None (never falls back to AUC) when 0 valid users.
    - Recall@K / NDCG@K: strictly same-user candidate ranking over [i_pos, i_neg_1..M] scored under the same user's
      history context (never cross-user negative scores), with deterministic random tie-breaking; returns None if
      same_user_cand_scores is not provided.
    """
    n = int(len(y_true))
    if n == 0:
        return {
            "point": {"auc": 0.5, "logloss": 0.693147, "gauc": None, f"recall@{k}": 0.0, f"ndcg@{k}": 0.0},
            "gauc_valid_users": 0, "num_users": 0, "num_samples": 0,
        }

    p_clip = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y_bin = np.asarray(y_true, dtype=np.float64)
    auc = float(roc_auc_score(y_bin, p_clip)) if (0.0 < y_bin.mean() < 1.0) else 0.5
    sample_ll = -(y_bin * np.log(p_clip) + (1.0 - y_bin) * np.log(1.0 - p_clip))
    ll = float(np.mean(sample_ll))

    # Group by user
    order_u = np.argsort(user_ids, kind="mergesort")
    u_sorted = user_ids[order_u]
    y_sorted = y_bin[order_u]
    p_sorted = p_clip[order_u]
    ll_sorted = sample_ll[order_u]
    _, split_idx = np.unique(u_sorted, return_index=True)
    ends = np.append(split_idx[1:], n)
    n_u = int(len(split_idx))

    # Map each original sample to its user-group index [0..n_u-1]
    u_group_of_sample = np.empty(n, dtype=np.int64)
    u_ll_sum = np.zeros(n_u, dtype=np.float64)
    u_cnt = np.zeros(n_u, dtype=np.float64)
    u_gauc_num = np.zeros(n_u, dtype=np.float64)
    u_gauc_w = np.zeros(n_u, dtype=np.float64)
    gauc_valid_users = 0

    for g, (s, e) in enumerate(zip(split_idx.tolist(), ends.tolist())):
        u_group_of_sample[order_u[s:e]] = g
        cnt = e - s
        u_cnt[g] = float(cnt)
        u_ll_sum[g] = float(ll_sorted[s:e].sum())
        yu = y_sorted[s:e]
        n_pos = float(yu.sum())
        if n_pos > 0.0 and n_pos < float(cnt):
            u_auc = float(roc_auc_score(yu, p_sorted[s:e]))
            u_gauc_num[g] = u_auc * float(cnt)
            u_gauc_w[g] = float(cnt)
            gauc_valid_users += 1

    gauc_den = float(u_gauc_w.sum())
    gauc: Optional[float] = float(u_gauc_num.sum() / gauc_den) if gauc_valid_users > 0 and gauc_den > 0.0 else None

    # Same-user candidate ranking Recall@K & NDCG@K (never cross-user negative draws)
    pos_idx = np.nonzero(y_bin > 0.5)[0]
    u_hit_sum = np.zeros(n_u, dtype=np.float64)
    u_ndcg_sum = np.zeros(n_u, dtype=np.float64)
    u_pos_cnt = np.zeros(n_u, dtype=np.float64)
    recall_k: Optional[float]
    ndcg_k: Optional[float]

    if same_user_cand_scores is None:
        recall_k, ndcg_k = None, None
    else:
        cand_arr = np.asarray(same_user_cand_scores, dtype=np.float64)
        if cand_arr.ndim != 2 or cand_arr.shape[1] < 2:
            raise ValueError(f"Expected same_user_cand_scores shape (N, 1+M) with M>=1, got {cand_arr.shape}")
        if cand_arr.shape[0] == n:
            pos_cands = cand_arr[pos_idx]
        elif cand_arr.shape[0] == len(pos_idx):
            pos_cands = cand_arr
        else:
            raise ValueError(
                f"same_user_cand_scores row count {cand_arr.shape[0]} matches neither slice len {n} nor pos len {len(pos_idx)}"
            )
        if len(pos_idx) > 0:
            rng = np.random.default_rng(int(seed) + 17)
            pos_scores = pos_cands[:, :1]  # (N_pos, 1) score(u, hist_u, i_pos)
            neg_scores = pos_cands[:, 1:]  # (N_pos, M) score(u, hist_u, i_neg_1..M) for SAME user u
            strictly_higher = (neg_scores > pos_scores).sum(axis=1)
            tied = (neg_scores == pos_scores)
            tie_wins = (tied & (rng.random(size=tied.shape) < 0.5)).sum(axis=1)
            ranks = strictly_higher + tie_wins
            hits = (ranks < int(k)).astype(np.float64)
            ndcgs = np.where(ranks < int(k), 1.0 / np.log2(ranks.astype(np.float64) + 2.0), 0.0)
            pos_g = u_group_of_sample[pos_idx]
            np.add.at(u_hit_sum, pos_g, hits)
            np.add.at(u_ndcg_sum, pos_g, ndcgs)
            np.add.at(u_pos_cnt, pos_g, 1.0)
            recall_k = float(hits.mean())
            ndcg_k = float(ndcgs.mean())
        else:
            recall_k, ndcg_k = 0.0, 0.0

    return {
        "point": {"auc": auc, "logloss": ll, "gauc": gauc, f"recall@{k}": recall_k, f"ndcg@{k}": ndcg_k},
        "gauc_valid_users": gauc_valid_users, "num_users": n_u, "num_samples": n,
        "u_group_of_sample": u_group_of_sample, "u_ll_sum": u_ll_sum, "u_cnt": u_cnt,
        "u_gauc_num": u_gauc_num, "u_gauc_w": u_gauc_w,
        "u_hit_sum": u_hit_sum, "u_ndcg_sum": u_ndcg_sum, "u_pos_cnt": u_pos_cnt,
        "p_clip": p_clip, "y_bin": y_bin,
    }


def _compute_point_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    user_ids: np.ndarray,
    k: int = 10,
    seed: int = 42,
    same_user_cand_scores: Optional[np.ndarray] = None,
) -> Dict[str, Optional[float]]:
    """Compute CTR AUC, LogLoss, strict GAUC, and same-user tie-broken Recall@K / NDCG@K."""
    return _eval_per_user_stats(
        y_true, y_prob, user_ids, k=k, seed=seed, same_user_cand_scores=same_user_cand_scores
    )["point"]


def _histogram_weighted_auc(
    score_bins: np.ndarray,
    y_bin: np.ndarray,
    sample_weights: np.ndarray,
    n_bins: int,
) -> float:
    """O(N + B) exact trapezoidal ROC-AUC on binned scores with cluster weights."""
    pos_h = np.bincount(score_bins, weights=sample_weights * y_bin, minlength=n_bins)
    neg_h = np.bincount(score_bins, weights=sample_weights * (1.0 - y_bin), minlength=n_bins)
    tot_pos = float(pos_h.sum())
    tot_neg = float(neg_h.sum())
    if tot_pos <= 0.0 or tot_neg <= 0.0:
        return 0.5
    # Integrate from high score to low score
    cum_neg_below = np.cumsum(neg_h) - neg_h
    concordant = float(np.sum(pos_h * (cum_neg_below + 0.5 * neg_h)))
    return concordant / (tot_pos * tot_neg)


def evaluate_slice_with_bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    user_ids: np.ndarray,
    k: int = 10,
    n_bootstrap: int = 100,
    seed: int = 42,
    same_user_cand_scores: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Evaluate a test slice with exact point estimates & fast vectorized user-cluster Bootstrap CI (W1)."""
    st = _eval_per_user_stats(
        y_true, y_prob, user_ids, k=k, seed=seed, same_user_cand_scores=same_user_cand_scores
    )
    point = st["point"]
    n = int(st["num_samples"])
    n_u = int(st["num_users"])
    gauc_valid = int(st["gauc_valid_users"])

    def _round_opt(val: Optional[float]) -> Optional[float]:
        return round(float(val), 6) if val is not None else None

    if n < 4 or n_u < 2 or int(n_bootstrap) <= 1:
        ci = {m: ([round(v, 6), round(v, 6)] if v is not None else None) for m, v in point.items()}
        return {
            "num_samples": n, "num_users": n_u, "gauc_valid_users": gauc_valid,
            "metrics": {m: _round_opt(v) for m, v in point.items()}, "ci_95": ci,
        }

    # Pre-bin scores into 1024 quantile/linear bins once for O(N) vectorized AUC bootstrap
    n_bins = 1024
    p_clip = st["p_clip"]
    y_bin = st["y_bin"]
    p_min, p_max = float(p_clip.min()), float(p_clip.max())
    if p_max > p_min:
        score_bins = np.clip(((p_clip - p_min) / (p_max - p_min) * (n_bins - 1)).astype(np.int64), 0, n_bins - 1)
    else:
        score_bins = np.zeros(n, dtype=np.int64)

    u_g = st["u_group_of_sample"]
    u_ll_sum, u_cnt = st["u_ll_sum"], st["u_cnt"]
    u_gauc_num, u_gauc_w = st["u_gauc_num"], st["u_gauc_w"]
    u_hit_sum, u_ndcg_sum, u_pos_cnt = st["u_hit_sum"], st["u_ndcg_sum"], st["u_pos_cnt"]

    rng = np.random.default_rng(int(seed))
    n_b = int(n_bootstrap)
    # Draw user-cluster bootstrap weights: shape (n_b, n_u)
    probs = np.full(n_u, 1.0 / float(n_u), dtype=np.float64)
    w_mat = rng.multinomial(n_u, probs, size=n_b).astype(np.float64)

    # Vectorized LogLoss, GAUC, Recall@K, NDCG@K across all n_b resamples in milliseconds
    ll_boot = (w_mat @ u_ll_sum) / np.maximum(w_mat @ u_cnt, 1e-9)
    pos_den_b = w_mat @ u_pos_cnt
    valid_pos_b = pos_den_b > 0.0
    rec_boot = (w_mat[valid_pos_b] @ u_hit_sum) / pos_den_b[valid_pos_b] if np.any(valid_pos_b) else np.empty(0)
    ndcg_boot = (w_mat[valid_pos_b] @ u_ndcg_sum) / pos_den_b[valid_pos_b] if np.any(valid_pos_b) else np.empty(0)

    gauc_den_b = w_mat @ u_gauc_w
    valid_gauc_b = gauc_den_b > 0.0
    gauc_boot = (w_mat[valid_gauc_b] @ u_gauc_num) / gauc_den_b[valid_gauc_b] if np.any(valid_gauc_b) else np.empty(0)

    auc_boot = np.empty(n_b, dtype=np.float64)
    for b_idx in range(n_b):
        auc_boot[b_idx] = _histogram_weighted_auc(score_bins, y_bin, w_mat[b_idx][u_g], n_bins)

    def _ci_arr(arr: np.ndarray) -> Optional[List[float]]:
        if arr.size == 0:
            return None
        return [round(float(np.percentile(arr, 2.5)), 6), round(float(np.percentile(arr, 97.5)), 6)]

    ci_95 = {
        "auc": _ci_arr(auc_boot),
        "logloss": _ci_arr(ll_boot),
        "gauc": _ci_arr(gauc_boot) if point["gauc"] is not None else None,
        f"recall@{k}": _ci_arr(rec_boot) if point[f"recall@{k}"] is not None else None,
        f"ndcg@{k}": _ci_arr(ndcg_boot) if point[f"ndcg@{k}"] is not None else None,
    }
    return {
        "num_samples": n, "num_users": n_u, "gauc_valid_users": gauc_valid,
        "metrics": {m: _round_opt(v) for m, v in point.items()}, "ci_95": ci_95,
    }


def evaluate_all_slices(
    dataset: TaobaoMMDataset,
    y_prob: np.ndarray,
    same_user_cand_scores: np.ndarray,
    k: int = 10,
    n_bootstrap: int = 100,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate predictions on All-Test, Warm, Long-Tail, and Zero-Shot Cold slices using same-user candidates."""
    if same_user_cand_scores is None or len(same_user_cand_scores) != len(dataset.test_labels):
        raise ValueError("evaluate_all_slices requires full-test same_user_cand_scores aligned to dataset.test_labels")
    out: Dict[str, Any] = {}
    out["all_test"] = evaluate_slice_with_bootstrap_ci(
        dataset.test_labels, y_prob, dataset.test_user_ids,
        k=k, n_bootstrap=n_bootstrap, seed=seed, same_user_cand_scores=same_user_cand_scores,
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
            same_user_cand_scores=same_user_cand_scores[mask],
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
            gauc_str = f"{m['gauc']:.4f}" if m["gauc"] is not None else "N/A"
            lines.append(
                f"| `{arm_name}` | {m['auc']:.4f} [{ci[0]:.4f}, {ci[1]:.4f}] | "
                f"{m['logloss']:.4f} | {gauc_str} | {m['recall@10']:.4f} | {m['ndcg@10']:.4f} |"
            )
    deltas = summary.get("sid_vs_random_id_delta", {})
    if deltas:
        lines.extend(["", "## 4. Semantic-ID vs Random-ID Delta (`SID - RandomID`)"])
        for sl, d in deltas.items():
            dg_str = f"{d['delta_gauc']:+.4f}" if d["delta_gauc"] is not None else "N/A"
            lines.append(
                f"- `{sl}`: ΔAUC `{d['delta_auc']:+.4f}`, ΔGAUC `{dg_str}`, "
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
        train_item_counts=dataset.train_seen_counts,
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

    ranking_cands = sample_same_user_negatives(dataset, num_neg_sample=99, seed=int(args.seed))
    arms_out: Dict[str, Any] = {}
    for arm_name in ("random_id_baseline", "multimodal_dense_baseline", "semantic_4l_sinkhorn_sid"):
        cand_out: Dict[str, np.ndarray] = {}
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
            ranking_candidates=ranking_cands,
            cand_scores_out=cand_out,
        )
        slices = evaluate_all_slices(
            dataset,
            y_prob,
            same_user_cand_scores=cand_out["cand_scores"],
            k=10,
            n_bootstrap=int(args.n_bootstrap),
            seed=int(args.seed),
        )
        arms_out[arm_name] = {"train": train_info, "slices": slices}

    deltas: Dict[str, Dict[str, Optional[float]]] = {}
    for sl in ("all_test", "warm", "long_tail", "zero_shot_cold"):
        m_sid = arms_out["semantic_4l_sinkhorn_sid"]["slices"][sl]["metrics"]
        m_rid = arms_out["random_id_baseline"]["slices"][sl]["metrics"]
        dg = round(m_sid["gauc"] - m_rid["gauc"], 6) if (m_sid["gauc"] is not None and m_rid["gauc"] is not None) else None
        deltas[sl] = {
            "delta_auc": round(m_sid["auc"] - m_rid["auc"], 6),
            "delta_gauc": dg,
            "delta_logloss": round(m_sid["logloss"] - m_rid["logloss"], 6),
            "delta_recall@10": round(m_sid["recall@10"] - m_rid["recall@10"], 6),
            "delta_ndcg@10": round(m_sid["ndcg@10"] - m_rid["ndcg@10"], 6),
        }

    summary = {
        "version": "v2.2-taobao-mm-scaling",
        "ranking_protocol": "same_user_1pos_99uninteracted_catalog_neg",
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
