"""Tests for SemanticIDTrie and Trie-Constrained Mix-Ranking Beam Search."""

import numpy as np
import torch

from models.genrec.model import GenRecDecoder
from models.genrec.trie import (
    SemanticIDTrie,
    trie_constrained_mix_decode,
    trie_constrained_mix_decode_batch,
)
from models.rqvae.train_rqvae import BOS_TOKEN_ID, assign_semantic_ids


def test_trie_constrained_mix_decode_valid_slate_and_ad_ratio() -> None:
    rng = np.random.default_rng(7)
    num_items = 40
    codes = rng.integers(0, 8, size=(num_items, 3))
    vtypes = ["AD" if i < 8 else "NORMAL" for i in range(num_items)]
    sid_payload, _ = assign_semantic_ids(codes, vtypes, codebook_size=8)

    trie = SemanticIDTrie.from_sid_payload(sid_payload)
    assert trie.item_count == num_items

    model = GenRecDecoder(
        vocab_size=sid_payload["vocab_size"],
        d_model=32,
        n_heads=4,
        n_layers=1,
        d_ff=64,
        max_seq_len=64,
    )
    ctx = [BOS_TOKEN_ID] + sid_payload["items"]["10"]["token_ids"]
    slate = trie_constrained_mix_decode(
        model=model,
        context_tokens=ctx,
        trie=trie,
        top_k=10,
        beam_size=12,
        tokens_per_item=5,
        target_ad_slots=2,
        ad_slot_min=1,
        ad_slot_max=2,
        device=torch.device("cpu"),
    )

    assert len(slate) == 10
    assert len(set(slate)) == 10
    assert all(0 <= iid < num_items for iid in slate)

    ad_flags = [1 if vtypes[iid] == "AD" else 0 for iid in slate]
    ad_ratio = sum(ad_flags) / len(ad_flags)
    assert 0.10 <= ad_ratio <= 0.20

    # Ensure ads are not placed consecutively
    for i in range(len(ad_flags) - 1):
        assert not (ad_flags[i] == 1 and ad_flags[i + 1] == 1)

    # Batch KV-cached decoder must match single-user decoder exactly
    batch_slates = trie_constrained_mix_decode_batch(
        model=model,
        user_contexts={0: ctx, 1: ctx},
        trie=trie,
        top_k=10,
        beam_size=12,
        tokens_per_item=5,
        target_ad_slots=2,
        ad_slot_min=1,
        ad_slot_max=2,
        device=torch.device("cpu"),
    )
    assert batch_slates[0] == slate
    assert batch_slates[1] == slate
