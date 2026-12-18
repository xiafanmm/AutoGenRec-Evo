"""Configurable N-Layer Residual Quantized VAE (RQ-VAE) with optional Sinkhorn-Knopp balancing."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import MiniBatchKMeans


class VectorQuantizerLayer(nn.Module):
    """Single residual quantization codebook layer with straight-through estimator."""

    def __init__(
        self,
        codebook_size: int,
        latent_dim: int,
        commitment_cost: float = 0.25,
        use_sinkhorn: bool = False,
        sinkhorn_eps: float = 0.05,
        sinkhorn_iters: int = 3,
    ) -> None:
        super().__init__()
        self.codebook_size = codebook_size
        self.latent_dim = latent_dim
        self.commitment_cost = commitment_cost
        self.use_sinkhorn = bool(use_sinkhorn)
        self.sinkhorn_eps = float(sinkhorn_eps)
        self.sinkhorn_iters = max(1, int(sinkhorn_iters))
        self.embedding = nn.Embedding(codebook_size, latent_dim)
        nn.init.uniform_(self.embedding.weight, -1.0 / codebook_size, 1.0 / codebook_size)

    @torch.no_grad()
    def init_from_kmeans(self, x: torch.Tensor, seed: int = 42) -> None:
        arr = x.detach().cpu().numpy()
        n_samples = arr.shape[0]
        k = min(self.codebook_size, n_samples)
        km = MiniBatchKMeans(n_clusters=k, random_state=seed, n_init="auto", batch_size=min(256, n_samples))
        km.fit(arr)
        centers = km.cluster_centers_.astype(np.float32)
        if k < self.codebook_size:
            extra = arr[np.random.default_rng(seed).choice(n_samples, size=self.codebook_size - k, replace=True)]
            centers = np.concatenate([centers, extra], axis=0)
        self.embedding.weight.data.copy_(torch.from_numpy(centers).to(self.embedding.weight.device))

    @torch.no_grad()
    def sinkhorn_assign(self, dists: torch.Tensor) -> torch.Tensor:
        """Log-domain Sinkhorn-Knopp balanced optimal transport assignment for codebook indices."""
        if dists.shape[0] < 2 or dists.shape[1] < 2:
            return torch.argmin(dists, dim=1)
        d = dists.detach().float()
        # Scale-invariant distance normalization so sinkhorn_eps behaves consistently across residual layers
        d_centered = d - d.min(dim=1, keepdim=True).values
        d_scale = d_centered.std().clamp_min(1e-6)
        eps = max(self.sinkhorn_eps, 1e-4)
        log_p = -(d_centered / d_scale) / eps  # (B, K)
        for _ in range(self.sinkhorn_iters):
            log_p = log_p - torch.logsumexp(log_p, dim=1, keepdim=True)
            log_p = log_p - torch.logsumexp(log_p, dim=0, keepdim=True)
        return torch.argmax(log_p, dim=1)

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # z: (B, D), weight: (K, D)
        w = self.embedding.weight
        dists = (
            z.pow(2).sum(dim=1, keepdim=True)
            - 2.0 * (z @ w.t())
            + w.pow(2).sum(dim=1).unsqueeze(0)
        )
        if self.use_sinkhorn and dists.shape[0] >= 2:
            indices = self.sinkhorn_assign(dists)
        else:
            indices = torch.argmin(dists, dim=1)  # (B,)
        q = self.embedding(indices)  # (B, D)

        codebook_loss = F.mse_loss(q, z.detach())
        commit_loss = F.mse_loss(z, q.detach())
        loss = codebook_loss + self.commitment_cost * commit_loss

        # Straight-through estimator
        q_st = z + (q - z).detach()
        return q_st, indices, loss


class RQVAE(nn.Module):
    """Configurable N-Layer Residual Quantized Variational Autoencoder."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        latent_dim: int = 32,
        num_layers: int = 3,
        codebook_size: int = 16,
        commitment_cost: float = 0.25,
        use_sinkhorn: bool = False,
        sinkhorn_eps: float = 0.05,
        sinkhorn_iters: int = 3,
        num_levels: Optional[int] = None,
        sinkhorn_last_layer_only: bool = True,
    ) -> None:
        super().__init__()
        eff_layers = int(num_levels) if num_levels is not None else int(num_layers)
        if eff_layers < 1:
            raise ValueError(f"num_layers/num_levels must be >= 1, got {eff_layers}")
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.num_layers = eff_layers
        self.num_levels = eff_layers
        self.codebook_size = codebook_size
        self.use_sinkhorn = bool(use_sinkhorn)
        self.sinkhorn_eps = float(sinkhorn_eps)
        self.sinkhorn_iters = max(1, int(sinkhorn_iters))
        self.sinkhorn_last_layer_only = bool(sinkhorn_last_layer_only)

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.quantizers = nn.ModuleList(
            [
                VectorQuantizerLayer(
                    codebook_size,
                    latent_dim,
                    commitment_cost,
                    use_sinkhorn=self.use_sinkhorn
                    and ((layer_idx == eff_layers - 1) if self.sinkhorn_last_layer_only else True),
                    sinkhorn_eps=self.sinkhorn_eps,
                    sinkhorn_iters=self.sinkhorn_iters,
                )
                for layer_idx in range(eff_layers)
            ]
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, input_dim),
        )

    @torch.no_grad()
    def kmeans_init(self, x: torch.Tensor, seed: int = 42) -> None:
        """Initialize each residual codebook sequentially via k-means on current residuals."""
        self.eval()
        residual = self.encoder(x)
        for layer_idx, vq in enumerate(self.quantizers):
            vq.init_from_kmeans(residual, seed=seed + layer_idx)
            q, _, _ = vq(residual)
            residual = residual - q

    @torch.no_grad()
    def reset_dead_codes(self, x: torch.Tensor) -> int:
        """Revive unused codebook entries from active residuals to prevent codebook collapse."""
        was_training = self.training
        self.eval()
        residual = self.encoder(x)
        total_reset = 0
        for vq in self.quantizers:
            q, idx, _ = vq(residual)
            counts = torch.bincount(idx, minlength=vq.codebook_size)
            dead = (counts == 0).nonzero(as_tuple=False).squeeze(-1)
            if dead.numel() > 0:
                rand_idx = torch.randint(0, residual.shape[0], (dead.numel(),), device=residual.device)
                noise = torch.randn(dead.numel(), residual.shape[1], device=residual.device) * 1e-3
                vq.embedding.weight.data[dead] = residual[rand_idx] + noise
                total_reset += int(dead.numel())
                q, _, _ = vq(residual)
            residual = residual - q
        if was_training:
            self.train()
        return total_reset

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        z = self.encoder(x)
        residual = z
        q_sum = torch.zeros_like(z)
        all_indices: List[torch.Tensor] = []
        vq_loss = torch.tensor(0.0, device=x.device)

        for vq in self.quantizers:
            q_i, idx_i, loss_i = vq(residual)
            q_sum = q_sum + q_i
            residual = residual - q_i.detach()
            all_indices.append(idx_i)
            vq_loss = vq_loss + loss_i

        recon = self.decoder(q_sum)
        recon_loss = F.mse_loss(recon, x)
        total_loss = recon_loss + vq_loss
        codes = torch.stack(all_indices, dim=1)  # (B, num_layers)
        return {
            "recon": recon,
            "codes": codes,
            "loss": total_loss,
            "recon_loss": recon_loss,
            "vq_loss": vq_loss,
        }

    @torch.no_grad()
    def encode_codes(self, x: torch.Tensor) -> np.ndarray:
        self.eval()
        out = self.forward(x)
        return out["codes"].cpu().numpy()
