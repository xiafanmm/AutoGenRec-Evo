"""v1.4 Track B+: LETTER-Style Symmetric Contrastive RQ-VAE for Cold-Start Generalization.

Key properties:
1. Symmetric encoder input: warm and cold items enter the RQ-VAE via the exact same
   shared-manifold feature representation (no warm-SVD vs cold-Ridge asymmetry).
2. Warm-only InfoNCE collaborative alignment: aligns quantized representations `q_sum`
   to warm-train SVD embeddings strictly on `active_warm` items (0 cold interactions).
3. Hyperspherical codebook diversity regularization + full-layer Sinkhorn balancing +
   residual-norm randomized dedup ordering to reduce raw collision rate (< 5%).
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from models.rqvae.model import RQVAE
from models.rqvae.train_rqvae import (
    AD_TOKEN_ID,
    BOS_TOKEN_ID,
    CODE_TOKEN_OFFSET,
    EOS_TOKEN_ID,
    ORG_TOKEN_ID,
    PAD_TOKEN_ID,
)
from models.utils import build_adamw, build_dataloader_kwargs, configure_cuda_perf, resolve_device, save_json, set_seed


class LETTERRQVAE(RQVAE):
    """RQ-VAE augmented with warm-only InfoNCE collaborative alignment and codebook uniformity loss."""

    def __init__(
        self,
        input_dim: int,
        collab_dim: int,
        hidden_dim: int = 96,
        latent_dim: int = 32,
        num_layers: int = 4,
        codebook_size: int = 16,
        commitment_cost: float = 0.25,
        use_sinkhorn: bool = True,
        sinkhorn_eps: float = 0.05,
        sinkhorn_iters: int = 5,
        sinkhorn_last_layer_only: bool = False,
    ) -> None:
        super().__init__(
            input_dim=input_dim, hidden_dim=hidden_dim, latent_dim=latent_dim,
            num_layers=num_layers, codebook_size=codebook_size, commitment_cost=commitment_cost,
            use_sinkhorn=use_sinkhorn, sinkhorn_eps=sinkhorn_eps, sinkhorn_iters=sinkhorn_iters,
            sinkhorn_last_layer_only=sinkhorn_last_layer_only,
        )
        self.collab_dim = max(1, int(collab_dim))
        self.cf_proj = nn.Linear(latent_dim, self.collab_dim)

    def _codebook_diversity_loss(self) -> torch.Tensor:
        div = torch.zeros((), device=self.cf_proj.weight.device)
        for vq in self.quantizers:
            w = F.normalize(vq.embedding.weight, dim=-1)
            gram = w @ w.t()
            k = gram.shape[0]
            if k > 1:
                off_diag = gram - torch.eye(k, device=gram.device)
                div = div + (off_diag.pow(2).sum() / float(k * (k - 1)))
        return div / float(max(1, len(self.quantizers)))

    @torch.no_grad()
    def kmeans_init(self, x: torch.Tensor, seed: int = 42) -> None:
        """Initialize each cosine residual codebook sequentially on unit-normalized residuals."""
        self.eval()
        residual = F.normalize(self.encoder(x), dim=-1)
        for layer_idx, vq in enumerate(self.quantizers):
            r_n = F.normalize(residual, dim=-1)
            vq.init_from_kmeans(r_n, seed=seed + layer_idx)
            w_n = F.normalize(vq.embedding.weight, dim=-1)
            dists = 2.0 - 2.0 * (r_n @ w_n.t())
            idx = vq.sinkhorn_assign(dists) if (vq.use_sinkhorn and dists.shape[0] >= 2) else torch.argmin(dists, dim=1)
            w_sel = w_n[idx]
            proj = (residual * w_sel).sum(dim=-1, keepdim=True) * w_sel
            residual = residual - proj

    @torch.no_grad()
    def reset_dead_codes(self, x: torch.Tensor) -> int:
        was_training = self.training
        self.eval()
        residual = F.normalize(self.encoder(x), dim=-1)
        total_reset = 0
        for vq in self.quantizers:
            r_n = F.normalize(residual, dim=-1)
            w_n = F.normalize(vq.embedding.weight, dim=-1)
            dists = 2.0 - 2.0 * (r_n @ w_n.t())
            idx = vq.sinkhorn_assign(dists) if (vq.use_sinkhorn and dists.shape[0] >= 2) else torch.argmin(dists, dim=1)
            counts = torch.bincount(idx, minlength=vq.codebook_size)
            dead = (counts == 0).nonzero(as_tuple=False).squeeze(-1)
            if dead.numel() > 0:
                rand_idx = torch.randint(0, r_n.shape[0], (dead.numel(),), device=r_n.device)
                vq.embedding.weight.data[dead] = F.normalize(r_n[rand_idx] + torch.randn_like(r_n[rand_idx]) * 1e-2, dim=-1)
                total_reset += int(dead.numel())
                w_n = F.normalize(vq.embedding.weight, dim=-1)
                dists = 2.0 - 2.0 * (r_n @ w_n.t())
                idx = vq.sinkhorn_assign(dists) if (vq.use_sinkhorn and dists.shape[0] >= 2) else torch.argmin(dists, dim=1)
            w_sel = w_n[idx]
            residual = residual - (residual * w_sel).sum(dim=-1, keepdim=True) * w_sel
        if was_training:
            self.train()
        return total_reset

    def forward_letter(
        self,
        x: torch.Tensor,
        cf_target: Optional[torch.Tensor] = None,
        cf_mask: Optional[torch.Tensor] = None,
        lambda_cf: float = 0.20,
        lambda_div: float = 0.05,
        cf_tau: float = 0.20,
    ) -> Dict[str, torch.Tensor]:
        z = F.normalize(self.encoder(x), dim=-1)
        residual = z
        q_sum = torch.zeros_like(z)
        all_indices: List[torch.Tensor] = []
        vq_loss = torch.zeros((), device=x.device)
        for vq in self.quantizers:
            r_n = F.normalize(residual, dim=-1)
            w_n = F.normalize(vq.embedding.weight, dim=-1)
            dists = 2.0 - 2.0 * (r_n @ w_n.t())
            if vq.use_sinkhorn and dists.shape[0] >= 2:
                idx_i = vq.sinkhorn_assign(dists)
            else:
                idx_i = torch.argmin(dists, dim=1)
            w_sel = w_n[idx_i]
            proj = (residual * w_sel).sum(dim=-1, keepdim=True) * w_sel
            vq_loss = vq_loss + F.mse_loss(w_sel, r_n.detach()) + vq.commitment_cost * F.mse_loss(r_n, w_sel.detach())
            q_st = residual + (proj - residual).detach()
            q_sum = q_sum + q_st
            residual = residual - proj.detach()
            all_indices.append(idx_i)

        recon = self.decoder(q_sum)
        recon_loss = F.mse_loss(recon, x)
        div_loss = self._codebook_diversity_loss()
        cf_loss = torch.zeros((), device=x.device)
        if cf_target is not None and cf_mask is not None and float(lambda_cf) > 0.0:
            valid = cf_mask.bool()
            if int(valid.sum().item()) >= 2:
                q_c = F.normalize(self.cf_proj(q_sum[valid]), dim=-1)
                t_c = F.normalize(cf_target[valid], dim=-1)
                logits = (q_c @ t_c.t()) / max(float(cf_tau), 1e-3)
                labels = torch.arange(logits.shape[0], device=x.device)
                cf_loss = F.cross_entropy(logits, labels)

        total_loss = recon_loss + vq_loss + float(lambda_cf) * cf_loss + float(lambda_div) * div_loss
        codes = torch.stack(all_indices, dim=1)
        res_norm = residual.detach().norm(dim=-1)
        return {
            "recon": recon, "codes": codes, "residual_norm": res_norm,
            "loss": total_loss, "recon_loss": recon_loss, "vq_loss": vq_loss,
            "cf_loss": cf_loss, "div_loss": div_loss,
        }


def assign_semantic_ids_randomized_dedup(
    codes: np.ndarray,
    video_types: Sequence[str],
    codebook_size: int,
    residual_norms: Optional[np.ndarray] = None,
    seed: int = 42,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Assign collision-dedup SIDs ordering bucket members by randomized residual norm (not item_id)."""
    num_items, num_layers = codes.shape
    rng = np.random.default_rng(int(seed))
    jitter = rng.uniform(0.0, 1e-4, size=num_items)
    scores = (
        np.asarray(residual_norms, dtype=np.float64) + jitter
        if residual_norms is not None
        else rng.random(num_items)
    )
    order = np.argsort(scores, kind="mergesort").tolist()

    bucket_counts: Dict[Tuple[Any, ...], int] = defaultdict(int)
    max_dedup = 0
    raw_collisions = 0
    item_records: Dict[str, Dict[str, Any]] = {}

    for item_id in order:
        vtype = str(video_types[item_id]).upper()
        type_token = "<AD>" if vtype == "AD" else "<ORG>"
        layer_codes = [int(codes[item_id, l]) for l in range(num_layers)]
        key = (type_token, *layer_codes)
        dedup_idx = bucket_counts[key]
        if dedup_idx > 0:
            raw_collisions += 1
        bucket_counts[key] += 1
        max_dedup = max(max_dedup, dedup_idx)
        item_records[str(item_id)] = {
            "item_id": int(item_id),
            "video_type": "AD" if vtype == "AD" else "NORMAL",
            "type_token": type_token,
            "codes": [*layer_codes, dedup_idx],
        }

    dedup_vocab_size = max_dedup + 1
    offsets = {f"c{l}": CODE_TOKEN_OFFSET + l * codebook_size for l in range(num_layers)}
    dedup_offset = CODE_TOKEN_OFFSET + num_layers * codebook_size
    offsets[f"c{num_layers}"] = dedup_offset
    vocab_size = dedup_offset + dedup_vocab_size
    tokens_per_item = num_layers + 2

    for rec in item_records.values():
        type_id = AD_TOKEN_ID if rec["type_token"] == "<AD>" else ORG_TOKEN_ID
        rec["token_ids"] = [type_id] + [offsets[f"c{l}"] + rec["codes"][l] for l in range(num_layers + 1)]

    layer_util = [round(float(len(np.unique(codes[:, l])) / codebook_size), 6) for l in range(num_layers)]
    sid_payload = {
        "vocab_size": int(vocab_size), "codebook_size": int(codebook_size),
        "num_layers": int(num_layers), "dedup_vocab_size": int(dedup_vocab_size),
        "tokens_per_item": int(tokens_per_item),
        "special_tokens": {
            "PAD": PAD_TOKEN_ID, "BOS": BOS_TOKEN_ID, "EOS": EOS_TOKEN_ID,
            "<ORG>": ORG_TOKEN_ID, "<AD>": AD_TOKEN_ID,
        },
        "offsets": offsets, "items": item_records,
    }
    stats = {
        "num_items": int(num_items), "num_layers": int(num_layers), "codebook_size": int(codebook_size),
        "tokens_per_item": int(tokens_per_item), "layer_utilization": layer_util,
        "mean_codebook_utilization": round(float(np.mean(layer_util)), 6),
        "raw_collision_count": int(raw_collisions),
        "raw_collision_rate": round(float(raw_collisions / max(1, num_items)), 6),
        "max_dedup_index": int(max_dedup), "post_dedup_collision_rate": 0.0,
    }
    return sid_payload, stats


def compute_codebook_cold_warm_diagnostics(
    codes: np.ndarray, cold_item_ids: Sequence[int] | np.ndarray, codebook_size: int
) -> Dict[str, Any]:
    """Compute L1 codeword entropy & top-5 prefix concentration for cold vs warm items."""
    num_items = int(codes.shape[0])
    cold_mask = np.zeros(num_items, dtype=np.bool_)
    c_ids = np.asarray(cold_item_ids, dtype=np.int64)
    if c_ids.size > 0:
        cold_mask[c_ids[(c_ids >= 0) & (c_ids < num_items)]] = True
    warm_mask = ~cold_mask

    def _entropy_and_top5(arr: np.ndarray) -> Tuple[float, float]:
        if arr.size == 0:
            return 0.0, 0.0
        cnt = np.bincount(arr.astype(np.int64), minlength=int(codebook_size)).astype(np.float64)
        p = cnt / max(cnt.sum(), 1.0)
        p_pos = p[p > 0.0]
        ent = float(-np.sum(p_pos * np.log(p_pos)))
        top5 = float(np.sort(p)[::-1][:5].sum())
        return ent, top5

    c_ent, c_top5 = _entropy_and_top5(codes[cold_mask, 0])
    w_ent, w_top5 = _entropy_and_top5(codes[warm_mask, 0])
    return {
        "cold_l1_entropy": round(c_ent, 6),
        "warm_l1_entropy": round(w_ent, 6),
        "cold_to_warm_entropy_ratio": round(c_ent / max(w_ent, 1e-6), 4),
        "cold_top5_l1_share": round(c_top5, 6),
        "warm_top5_l1_share": round(w_top5, 6),
    }


def train_letter_rqvae_pipeline(
    cfg: Dict[str, Any],
    symmetric_features: np.ndarray,
    warm_collab_targets: np.ndarray,
    active_warm_mask: np.ndarray,
    cold_item_ids: Sequence[int] | np.ndarray,
    output_dir: str | Path,
    lambda_cf: float = 0.20,
    lambda_div: float = 0.05,
    cf_tau: float = 0.20,
) -> Dict[str, Any]:
    """Train LETTER-style symmetric contrastive RQ-VAE strictly without cold-interaction leakage."""
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    device = resolve_device(cfg.get("device", "auto"))
    configure_cuda_perf(device)

    rq_dir = Path(output_dir)
    rq_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(cfg["paths"]["data_dir"])
    items_df = pd.read_csv(data_dir / "items.csv")
    video_types = items_df["video_type"].tolist()

    rcfg = cfg["rqvae"]
    num_layers = int(rcfg.get("num_layers", 4))
    codebook_size = int(rcfg.get("codebook_size", 16))
    x_np = np.ascontiguousarray(symmetric_features, dtype=np.float32)
    cf_np = np.ascontiguousarray(warm_collab_targets, dtype=np.float32)
    m_np = np.ascontiguousarray(active_warm_mask, dtype=np.bool_)

    # Guarantee zero collaborative target signal on cold items
    cold_set_idx = np.asarray(cold_item_ids, dtype=np.int64)
    if cold_set_idx.size > 0:
        m_np = m_np.copy()
        m_np[cold_set_idx] = False

    model = LETTERRQVAE(
        input_dim=int(x_np.shape[1]),
        collab_dim=int(cf_np.shape[1]),
        hidden_dim=int(rcfg.get("hidden_dim", 96)),
        latent_dim=int(rcfg.get("latent_dim", 32)),
        num_layers=num_layers,
        codebook_size=codebook_size,
        commitment_cost=float(rcfg.get("commitment_cost", 0.25)),
        use_sinkhorn=True,
        sinkhorn_eps=float(rcfg.get("sinkhorn_eps", 0.05)),
        sinkhorn_iters=int(rcfg.get("sinkhorn_iters", 5)),
        sinkhorn_last_layer_only=False,
    ).to(device)

    x_all = torch.from_numpy(x_np).to(device)
    if bool(rcfg.get("kmeans_init", True)):
        # Init codebooks strictly on warm items to keep cold items out-of-sample
        warm_only = x_all[torch.from_numpy(~np.isin(np.arange(len(x_np)), cold_set_idx)).to(device)]
        model.kmeans_init(warm_only if warm_only.shape[0] >= codebook_size else x_all, seed=seed)

    use_cuda = device.type == "cuda"
    ds = TensorDataset(torch.from_numpy(x_np), torch.from_numpy(cf_np), torch.from_numpy(m_np))
    loader = DataLoader(
        ds, batch_size=int(rcfg.get("batch_size", 128)), shuffle=True,
        **build_dataloader_kwargs(device, num_workers=0),
    )
    opt = build_adamw(model.parameters(), lr=float(rcfg.get("lr", 1e-3)), weight_decay=1e-4, device=device)

    epochs = int(rcfg.get("epochs", 30))
    last_loss, last_recon, last_cf = 0.0, 0.0, 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        tl, tr, tc, nb = 0.0, 0.0, 0.0, 0
        for bx, bcf, bm in loader:
            bx = bx.to(device, non_blocking=use_cuda)
            bcf = bcf.to(device, non_blocking=use_cuda)
            bm = bm.to(device, non_blocking=use_cuda)
            out = model.forward_letter(bx, cf_target=bcf, cf_mask=bm, lambda_cf=lambda_cf, lambda_div=lambda_div, cf_tau=cf_tau)
            opt.zero_grad(set_to_none=True)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tl += float(out["loss"].detach().item())
            tr += float(out["recon_loss"].detach().item())
            tc += float(out["cf_loss"].detach().item())
            nb += 1
        if epoch < epochs and epoch % 5 == 0:
            model.reset_dead_codes(x_all)
        d = max(1, nb)
        last_loss, last_recon, last_cf = tl / d, tr / d, tc / d

    model.eval()
    with torch.no_grad():
        eval_out = model.forward_letter(x_all)
        codes = eval_out["codes"].cpu().numpy()
        res_norms = eval_out["residual_norm"].cpu().numpy()

    sid_payload, stats = assign_semantic_ids_randomized_dedup(
        codes, video_types, codebook_size, residual_norms=res_norms, seed=seed
    )
    cw_diag = compute_codebook_cold_warm_diagnostics(codes, cold_item_ids, codebook_size)
    sid_payload["id_mode"] = "v14_letter_symmetric_sid"
    sid_payload["random_id_ablation"] = False
    stats.update({
        "id_mode": "v14_letter_symmetric_sid",
        "random_id_ablation": False,
        "use_sinkhorn": True,
        "sinkhorn_last_layer_only": False,
        "lambda_cf": float(lambda_cf),
        "lambda_div": float(lambda_div),
        "epochs": int(epochs),
        "final_loss": round(last_loss, 6),
        "final_recon_mse": round(last_recon, 6),
        "final_cf_infonce": round(last_cf, 6),
        "cold_warm_code_diagnostics": cw_diag,
    })
    torch.save(model.state_dict(), rq_dir / "rqvae.pt")
    save_json(sid_payload, rq_dir / "semantic_ids.json")
    save_json(stats, rq_dir / "rqvae_report.json")
    return stats
