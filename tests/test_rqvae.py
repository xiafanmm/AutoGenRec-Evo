"""Tests for 3-layer RQ-VAE quantization and collision-dedup Semantic ID assignment."""

import numpy as np
import torch

from models.rqvae.model import RQVAE
from models.rqvae.train_rqvae import AD_TOKEN_ID, ORG_TOKEN_ID, assign_semantic_ids


def test_rqvae_forward_and_encode() -> None:
    torch.manual_seed(0)
    x = torch.randn(48, 16)
    model = RQVAE(input_dim=16, hidden_dim=32, latent_dim=16, num_layers=3, codebook_size=8)
    model.kmeans_init(x, seed=0)
    out = model(x)
    assert out["recon"].shape == (48, 16)
    assert out["codes"].shape == (48, 3)
    assert torch.isfinite(out["loss"])

    codes = model.encode_codes(x)
    assert codes.shape == (48, 3)
    assert codes.min() >= 0 and codes.max() < 8


def test_assign_semantic_ids_dedup_and_type_tokens() -> None:
    # Force a collision on items 0 and 1 (both NORMAL with same [1, 2, 3])
    codes = np.array(
        [
            [1, 2, 3],
            [1, 2, 3],
            [1, 2, 3],  # AD with same codes -> different type_token, no collision with NORMAL
            [4, 5, 6],
        ],
        dtype=np.int64,
    )
    vtypes = ["NORMAL", "NORMAL", "AD", "AD"]
    payload, stats = assign_semantic_ids(codes, vtypes, codebook_size=8)

    assert stats["raw_collision_count"] == 1
    assert stats["post_dedup_collision_rate"] == 0.0

    # All token_ids sequences must be strictly unique
    token_seqs = [tuple(rec["token_ids"]) for rec in payload["items"].values()]
    assert len(set(token_seqs)) == 4

    assert payload["items"]["0"]["token_ids"][0] == ORG_TOKEN_ID
    assert payload["items"]["0"]["codes"] == [1, 2, 3, 0]
    assert payload["items"]["1"]["codes"] == [1, 2, 3, 1]
    assert payload["items"]["2"]["token_ids"][0] == AD_TOKEN_ID
    assert payload["items"]["2"]["codes"] == [1, 2, 3, 0]
