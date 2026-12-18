"""v0.7 Track 1 unit & end-to-end smoke tests: 4-level Sinkhorn RQ-VAE + Enhanced SFT + GRPO + Oracle-3."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from data.preprocess import generate_synthetic_smoke
from eval_locked.train_simulator import train_and_freeze_simulator
from models.genrec.model import GenRecDecoder
from models.genrec.train_sft import train_and_evaluate_sft
from models.genrec.trie import (
    SemanticIDTrie,
    trie_constrained_mix_decode,
    trie_constrained_mix_decode_batch,
)
from models.rqvae.model import RQVAE
from models.rqvae.train_rqvae import (
    AD_TOKEN_ID,
    BOS_TOKEN_ID,
    ORG_TOKEN_ID,
    PAD_TOKEN_ID,
    assign_semantic_ids,
    train_rqvae_pipeline,
)
from posttrain.train_posttrain import run_posttrain
from scripts.diagnose_oracle_upper_bound import diagnose_oracle_upper_bound


def test_rqvae_4level_sinkhorn_forward_backward_and_low_collision() -> None:
    torch.manual_seed(42)
    x = torch.randn(512, 24)
    vtypes = ["AD" if i % 5 == 0 else "NORMAL" for i in range(512)]

    # Baseline 4-level argmax
    torch.manual_seed(42)
    argmax_model = RQVAE(
        input_dim=24, hidden_dim=64, latent_dim=32, num_levels=4, codebook_size=128, use_sinkhorn=False
    )
    argmax_model.kmeans_init(x, seed=42)
    opt_a = torch.optim.AdamW(argmax_model.parameters(), lr=2e-3)
    for ep in range(1, 16):
        out_a = argmax_model(x)
        opt_a.zero_grad()
        out_a["loss"].backward()
        opt_a.step()
        if ep % 5 == 0 and ep < 15:
            argmax_model.reset_dead_codes(x)
    _, argmax_stats = assign_semantic_ids(argmax_model.encode_codes(x), vtypes, codebook_size=128)

    # 4-level Sinkhorn-Knopp balanced RQ-VAE (default: last-layer-only Sinkhorn)
    torch.manual_seed(42)
    model = RQVAE(
        input_dim=24,
        hidden_dim=64,
        latent_dim=32,
        num_levels=4,
        codebook_size=128,
        use_sinkhorn=True,
        sinkhorn_eps=0.05,
        sinkhorn_iters=3,
    )
    model.kmeans_init(x, seed=42)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    for ep in range(1, 16):
        out = model(x)
        assert out["recon"].shape == (512, 24)
        assert out["codes"].shape == (512, 4)
        assert torch.isfinite(out["loss"])
        opt.zero_grad()
        out["loss"].backward()
        assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        opt.step()
        if ep % 5 == 0 and ep < 15:
            model.reset_dead_codes(x)

    codes = model.encode_codes(x)
    assert codes.shape == (512, 4)
    payload, stats = assign_semantic_ids(codes, vtypes, codebook_size=128)
    assert payload["tokens_per_item"] == 6
    assert payload["num_layers"] == 4
    assert stats["post_dedup_collision_rate"] == 0.0
    assert stats["raw_collision_rate"] < 0.01
    assert stats["layer_utilization"][-1] >= 0.95
    assert stats["raw_collision_rate"] <= argmax_stats["raw_collision_rate"]
    assert len({tuple(r["token_ids"]) for r in payload["items"].values()}) == 512


def test_user_features_kv_cache_equivalence_and_weighted_loss() -> None:
    torch.manual_seed(7)
    base_model = GenRecDecoder(vocab_size=40, d_model=32, n_heads=4, n_layers=2, d_ff=64, max_seq_len=64)
    assert "user_proj.weight" not in base_model.state_dict()

    model = GenRecDecoder(
        vocab_size=40, d_model=32, n_heads=4, n_layers=2, d_ff=64, max_seq_len=64, dropout=0.0, user_feat_dim=16
    ).eval()
    seq = torch.randint(3, 40, (4, 18), dtype=torch.long)
    uf = torch.randn(4, 16)

    with torch.no_grad():
        full_logits, _ = model(seq, user_features=uf)
        _, kvs = model.forward_with_cache(seq[:, :12], past_kvs=None, user_features=uf)
        step_logits_list = []
        for t in range(12, 18):
            lg, kvs = model.forward_with_cache(seq[:, t : t + 1], past_kvs=kvs)
            step_logits_list.append(lg)
        cached_tail = torch.cat(step_logits_list, dim=1)

    max_diff = (full_logits[:, 12:, :] - cached_tail).abs().max().item()
    assert max_diff < 1e-5, f"KV-cache mismatch with user_features: {max_diff}"

    model.train()
    tgts = torch.randint(3, 40, (4, 18), dtype=torch.long)
    _, loss_unweighted = model(seq, targets=tgts, user_features=uf)
    weights = torch.tensor([0.5, 1.0, 1.5, 2.5], dtype=torch.float32)
    _, loss_weighted = model(seq, targets=tgts, user_features=uf, sample_weights=weights)
    assert loss_unweighted is not None and loss_weighted is not None
    assert torch.isfinite(loss_weighted)
    assert abs(float(loss_weighted.item()) - float(loss_unweighted.item())) > 1e-6
    loss_weighted.backward()
    assert model.user_proj is not None and model.user_proj.weight.grad is not None


def test_4level_trie_vectorized_decode_equivalence() -> None:
    torch.manual_seed(11)
    rng = np.random.default_rng(11)
    num_items = 96
    codes = rng.integers(0, 8, size=(num_items, 4))
    vtypes = ["AD" if i < 20 else "NORMAL" for i in range(num_items)]
    payload, _ = assign_semantic_ids(codes, vtypes, codebook_size=8)
    assert payload["tokens_per_item"] == 6

    trie = SemanticIDTrie.from_sid_payload(payload)
    model = GenRecDecoder(
        vocab_size=int(payload["vocab_size"]),
        d_model=32,
        n_heads=4,
        n_layers=2,
        d_ff=64,
        max_seq_len=64,
        dropout=0.0,
        pad_token_id=PAD_TOKEN_ID,
        user_feat_dim=8,
    ).eval()

    user_features = rng.normal(size=(8, 8)).astype(np.float32)
    user_contexts = {
        uid: [BOS_TOKEN_ID] + payload["items"][str((uid * 3) % num_items)]["token_ids"]
        for uid in range(8)
    }
    batched = trie_constrained_mix_decode_batch(
        model=model,
        user_contexts=user_contexts,
        trie=trie,
        top_k=10,
        beam_size=12,
        tokens_per_item=6,
        temperature=1.0,
        target_ad_slots=2,
        ad_slot_min=1,
        ad_slot_max=2,
        ad_slot_strategy="fatigue_aware",
        user_features=user_features,
    )
    for uid, ctx in user_contexts.items():
        single = trie_constrained_mix_decode(
            model=model,
            context_tokens=ctx,
            trie=trie,
            top_k=10,
            beam_size=12,
            tokens_per_item=6,
            temperature=1.0,
            target_ad_slots=2,
            ad_slot_min=1,
            ad_slot_max=2,
            ad_slot_strategy="fatigue_aware",
            user_feature=user_features[uid],
        )
        assert batched[uid] == single
        assert len(single) == 10
        assert len(set(single)) == 10


def test_v07_track1_end_to_end_4level_sft_grpo_dpo_oracle_smoke(tmp_path: Path) -> None:
    cfg = {
        "seed": 42,
        "device": "cpu",
        "paths": {
            "data_dir": str(tmp_path / "data"),
            "rqvae_dir": str(tmp_path / "rqvae"),
            "simulator_dir": str(tmp_path / "simulator"),
            "genrec_dir": str(tmp_path / "genrec"),
            "posttrain_dir": str(tmp_path / "posttrain"),
            "runs_dir": str(tmp_path / "runs"),
        },
        "data": {
            "synthetic_smoke": True,
            "num_users": 48,
            "num_items": 80,
            "ad_ratio": 0.20,
            "num_interactions": 1200,
            "num_rand_interactions": 300,
            "item_feature_dim": 24,
            "max_history_len": 48,
        },
        "rqvae": {
            "input_dim": 24,
            "hidden_dim": 32,
            "latent_dim": 16,
            "num_layers": 4,
            "codebook_size": 8,
            "commitment_cost": 0.25,
            "use_sinkhorn": True,
            "sinkhorn_eps": 0.05,
            "sinkhorn_iters": 3,
            "batch_size": 32,
            "epochs": 6,
            "lr": 2e-3,
            "kmeans_init": True,
        },
        "simulator": {
            "hidden_dim": 32,
            "num_experts": 2,
            "dropout": 0.1,
            "batch_size": 64,
            "epochs": 2,
            "lr": 2e-3,
            "fatigue_alpha": 0.15,
            "consecutive_ad_penalty": 0.20,
            "utility_weights": {"watch_time": 1.0, "ecpm": 0.8, "hate_penalty": 4.0},
            "guardrails": {"ad_ratio_min": 0.10, "ad_ratio_max": 0.20, "max_hate_rate_delta": 0.0},
            "bootstrap_samples": 20,
        },
        "genrec": {
            "d_model": 32,
            "n_heads": 4,
            "n_layers": 2,
            "d_ff": 64,
            "dropout": 0.1,
            "max_seq_len": 320,
            "use_user_features": True,
            "user_feat_dim": 16,
            "sft_sampling_mode": "multi_objective",
            "batch_size": 16,
            "epochs": 2,
            "lr": 1e-3,
            "weight_decay": 0.01,
            "top_k": 10,
            "beam_size": 12,
            "temperature": 1.0,
            "window_stride_items": 4,
            "eval_batch_size": 16,
            "target_ad_slots": 2,
            "ad_slot_min": 1,
            "ad_slot_max": 2,
            "ad_slot_strategy": "fatigue_aware",
            "max_eval_users": 16,
        },
        "posttrain": {
            "method": "grpo",
            "sft_ckpt": str(tmp_path / "genrec" / "genrec_sft.pt"),
            "lr": 3e-4,
            "weight_decay": 0.01,
            "epochs": 1,
            "batch_size": 8,
            "grad_accum_steps": 1,
            "rollout_batch_size": 16,
            "logprob_batch_size": 64,
            "grpo_user_batch_size": 8,
            "max_train_users": 12,
            "dpo_beta": 0.1,
            "dpo_candidates_per_user": 3,
            "grpo_credit_mode": "item_level",
            "grpo_group_size": 3,
            "grpo_clip_eps": 0.2,
            "grpo_kl_beta": 0.05,
            "primal_dual_enabled": True,
            "dual_lr": 5.0,
            "dual_max": 20.0,
            "sampling_temperature": 1.15,
        },
    }

    generate_synthetic_smoke(cfg, tmp_path / "data")
    train_and_freeze_simulator(cfg)

    rq_stats = train_rqvae_pipeline(cfg)
    assert rq_stats["num_layers"] == 4
    assert rq_stats["tokens_per_item"] == 6
    assert rq_stats["use_sinkhorn"] is True
    assert rq_stats["post_dedup_collision_rate"] == 0.0

    sft_report = train_and_evaluate_sft(cfg)
    assert sft_report["meta"]["tokens_per_item"] == 6
    assert sft_report["meta"]["user_feat_dim"] == 16
    assert sft_report["meta"]["sft_sampling_mode"] == "multi_objective"
    assert np.isfinite(sft_report["simulated_ab"]["composite_utility"])

    grpo_report = run_posttrain(cfg, method="grpo")
    assert grpo_report["meta"]["posttrain_stats"]["credit_mode"] == "item_level"
    assert np.isfinite(grpo_report["simulated_ab"]["composite_utility"])

    dpo_report = run_posttrain(cfg, method="dpo")
    assert dpo_report["meta"]["posttrain_stats"]["method"] == "dpo"
    assert np.isfinite(dpo_report["simulated_ab"]["composite_utility"])

    oracle_diag = diagnose_oracle_upper_bound(
        cfg=cfg,
        num_users=16,
        grpo_ckpt=tmp_path / "posttrain" / "grpo" / "genrec_grpo.pt",
        beam_pool_size=16,
        batch_size=1024,
    )
    assert oracle_diag["oracle_3_beam_rerank"] is not None
    assert np.isfinite(oracle_diag["oracle_3_beam_rerank"])


def test_b1_clustered_n2048_last_layer_sinkhorn_low_collision() -> None:
    """Regression test for Blocker B1: clustered N=2048 items with last-layer-only Sinkhorn must stay < 1.0%."""
    torch.manual_seed(123)
    rng = np.random.default_rng(123)
    n_items, n_clusters, dim = 2048, 16, 32
    centers = rng.normal(0.0, 2.5, size=(n_clusters, dim)).astype(np.float32)
    cluster_ids = rng.integers(0, n_clusters, size=n_items)
    x_np = centers[cluster_ids] + rng.normal(0.0, 0.35, size=(n_items, dim)).astype(np.float32)
    x = torch.from_numpy(x_np)
    vtypes = ["AD" if i % 6 == 0 else "NORMAL" for i in range(n_items)]

    model = RQVAE(
        input_dim=dim,
        hidden_dim=128,
        latent_dim=64,
        num_levels=4,
        codebook_size=256,
        use_sinkhorn=True,
        sinkhorn_eps=0.05,
        sinkhorn_iters=3,
    )
    # Default must be last-layer-only Sinkhorn
    assert model.sinkhorn_last_layer_only is True
    assert [q.use_sinkhorn for q in model.quantizers] == [False, False, False, True]

    model.kmeans_init(x, seed=123)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for ep in range(1, 11):
        out = model(x)
        opt.zero_grad()
        out["loss"].backward()
        opt.step()
        if ep % 5 == 0:
            model.reset_dead_codes(x)

    codes = model.encode_codes(x)
    _, stats = assign_semantic_ids(codes, vtypes, codebook_size=256)
    assert stats["raw_collision_rate"] < 0.01, f"Clustered N=2048 collision too high: {stats['raw_collision_rate']}"
    assert stats["post_dedup_collision_rate"] == 0.0


def test_w1_w2_history_alignment_and_user_feat_dim_clamp() -> None:
    import pandas as pd
    from models.genrec.train_sft import (
        _build_user_token_histories,
        _build_user_token_histories_with_weights,
        resolve_user_feat_dim,
    )

    uf = np.zeros((4, 12), dtype=np.float32)
    # W2: use_user_features=False must force 0 even when user_feat_dim > 0
    assert resolve_user_feat_dim({"use_user_features": False, "user_feat_dim": 16}, uf) == 0
    # W2: user_feat_dim > uf.shape[1] must clamp to uf.shape[1]
    assert resolve_user_feat_dim({"use_user_features": True, "user_feat_dim": 64}, uf) == 12
    assert resolve_user_feat_dim({"user_feat_dim": 64}, uf) == 12
    assert resolve_user_feat_dim({}, uf) == 0

    # W1: _build_user_token_histories(..., sampling_mode='multi_objective') matches SFT training histories
    df = pd.DataFrame(
        [
            {"user_id": 0, "item_id": 0, "timestamp": 1, "click": 1, "play_time": 10.0, "hate": 0, "is_ad": 0},
            {"user_id": 0, "item_id": 1, "timestamp": 2, "click": 1, "play_time": 2.0, "hate": 1, "is_ad": 0},
            {"user_id": 0, "item_id": 2, "timestamp": 3, "click": 1, "play_time": 5.0, "hate": 1, "is_ad": 1},
        ]
    )
    sid_items = {
        "0": {"token_ids": [ORG_TOKEN_ID, 5, 13, 21, 29, 37]},
        "1": {"token_ids": [ORG_TOKEN_ID, 6, 14, 22, 30, 37]},
        "2": {"token_ids": [AD_TOKEN_ID, 7, 15, 23, 31, 37]},
    }
    h_sft, _ = _build_user_token_histories_with_weights(df, sid_items, max_history_items=10, sampling_mode="multi_objective")
    h_aligned = _build_user_token_histories(df, sid_items, max_history_items=10, sampling_mode="multi_objective")
    assert h_sft == h_aligned
    # Item 1 (hated organic) filtered out; item 0 (non-hate organic) & item 2 (clicked ad) retained
    assert len(h_aligned[0]) == 1 + 2 * 6
