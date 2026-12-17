"""Unit tests for infra throughput optimizations: numerical equivalence & cross-device safety."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from eval_judge_b.blind_judge import DCNv2ResGatedBlindJudge, evaluate_recommendations_blind_judge
from eval_locked.user_simulator import MultiTaskPLEUserSimulator
from models.genrec.model import GenRecDecoder
from models.genrec.train_sft import SIDSequenceDataset
from models.genrec.trie import (
    SemanticIDTrie,
    trie_constrained_mix_decode,
    trie_constrained_mix_decode_batch,
)
from models.rqvae.train_rqvae import AD_TOKEN_ID, BOS_TOKEN_ID, CODE_TOKEN_OFFSET, ORG_TOKEN_ID, PAD_TOKEN_ID
from models.utils import (
    build_adamw,
    build_dataloader_kwargs,
    configure_cuda_perf,
    load_config,
    set_seed,
    supports_fused_adamw,
)
from posttrain.reward import (
    SimulatorRewardScorer,
    compute_item_logprobs_batch,
    compute_multi_user_item_logprobs,
    compute_multi_user_slate_logprobs,
    compute_slate_logprobs_batch,
    sample_candidate_slates_batch,
)


def _make_trie_and_model(num_items: int = 80, codebook: int = 8) -> tuple[SemanticIDTrie, GenRecDecoder, Dict[int, List[int]]]:
    trie = SemanticIDTrie()
    c0_off = CODE_TOKEN_OFFSET
    c1_off = c0_off + codebook
    c2_off = c1_off + codebook
    c3_off = c2_off + codebook
    item_toks: Dict[int, List[int]] = {}
    for iid in range(num_items):
        ttype = AD_TOKEN_ID if (iid % 4 == 0) else ORG_TOKEN_ID
        toks = [
            ttype,
            c0_off + (iid % codebook),
            c1_off + ((iid // codebook) % codebook),
            c2_off + ((iid * 3) % codebook),
            c3_off + (iid // (codebook * codebook)),
        ]
        trie.insert(toks, iid)
        item_toks[iid] = toks
    vocab_size = c3_off + max(4, num_items // (codebook * codebook) + 2)
    set_seed(123)
    model = GenRecDecoder(
        vocab_size=vocab_size,
        d_model=32,
        n_heads=4,
        n_layers=2,
        d_ff=64,
        max_seq_len=64,
        dropout=0.0,
        pad_token_id=PAD_TOKEN_ID,
    ).eval()
    return trie, model, item_toks


def test_cuda_perf_utils_cross_device_compatibility(monkeypatch) -> None:
    cpu_dev = torch.device("cpu")
    info = configure_cuda_perf(cpu_dev)
    assert info["device"] == "cpu"
    assert info["tf32_enabled"] is False
    assert info["cudnn_benchmark"] is False
    assert info["fused_adamw_supported"] is False
    assert supports_fused_adamw(cpu_dev) is False

    # DataLoader kwargs must not pass persistent_workers/prefetch_factor when num_workers=0
    dl_cpu = build_dataloader_kwargs(cpu_dev)
    assert dl_cpu["num_workers"] == 0
    assert dl_cpu["pin_memory"] is False
    assert "persistent_workers" not in dl_cpu
    assert "prefetch_factor" not in dl_cpu

    dl_cuda_mock = build_dataloader_kwargs(torch.device("cuda"), num_workers=4, prefetch_factor=3)
    assert dl_cuda_mock["num_workers"] == 4
    assert dl_cuda_mock["pin_memory"] is True
    assert dl_cuda_mock["persistent_workers"] is True
    assert dl_cuda_mock["prefetch_factor"] == 3

    # build_adamw works transparently on CPU and falls back cleanly if CUDA is unavailable
    layer = torch.nn.Linear(8, 4)
    opt = build_adamw(layer.parameters(), lr=1e-3, weight_decay=0.01, device=cpu_dev)
    assert isinstance(opt, torch.optim.AdamW)

    # Simulate T4 (sm_75) without hardware bf16: configure_cuda_perf still stays safe
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert supports_fused_adamw(torch.device("cuda")) is False


def test_batched_trie_decode_matches_single_user_exact() -> None:
    trie, model, _ = _make_trie_and_model()
    dev = torch.device("cpu")
    # Mixed context lengths to exercise length-bucketing + sub-chunking
    user_contexts = {
        0: [BOS_TOKEN_ID, 5, 13, 21, 29],
        1: [BOS_TOKEN_ID, 6, 14, 22, 29, 7, 15, 23, 30],
        2: [BOS_TOKEN_ID, 8, 16, 24, 30],
        3: [BOS_TOKEN_ID, 9, 17, 25, 29, 10, 18, 26, 30],
        4: [BOS_TOKEN_ID, 5, 14, 23, 29],
    }

    batched = trie_constrained_mix_decode_batch(
        model=model,
        user_contexts=user_contexts,
        trie=trie,
        top_k=10,
        beam_size=12,
        device=dev,
        prefill_batch_size=3,
        max_decode_beams=24,
    )
    for uid, ctx in user_contexts.items():
        single = trie_constrained_mix_decode(
            model=model,
            context_tokens=ctx,
            trie=trie,
            top_k=10,
            beam_size=12,
            device=dev,
        )
        assert batched[uid] == single, f"Mismatch for user {uid}: {batched[uid]} vs {single}"


def test_multi_user_logprobs_and_gradients_match_single_user() -> None:
    trie, model, item_toks = _make_trie_and_model()
    dev = torch.device("cpu")
    model.train()

    ctxs = [
        [BOS_TOKEN_ID, 5, 13, 21, 29],
        [BOS_TOKEN_ID, 6, 14, 22, 29, 7, 15, 23, 30],
        [BOS_TOKEN_ID, 8, 16, 24, 30],
    ]
    slates_toks = [
        [
            item_toks[0] + item_toks[1] + item_toks[2],
            item_toks[3] + item_toks[4] + item_toks[5],
        ],
        [
            item_toks[1] + item_toks[2] + item_toks[3],
            item_toks[4] + item_toks[5] + item_toks[6],
        ],
        [
            item_toks[0] + item_toks[0] + item_toks[2],
            item_toks[2] + item_toks[5] + item_toks[7],
        ],
    ]

    # 1. Slate-level exact match
    multi_slate = compute_multi_user_slate_logprobs(model, ctxs, slates_toks, dev, max_batch_size=3)
    for idx, (ctx, st_list) in enumerate(zip(ctxs, slates_toks)):
        ref = compute_slate_logprobs_batch(model, ctx, st_list, dev)
        assert torch.allclose(multi_slate[idx], ref, atol=1e-5)

    # 2. Item-level exact match + gradient equivalence
    model.zero_grad()
    multi_item = compute_multi_user_item_logprobs(model, ctxs, slates_toks, dev, tokens_per_item=5, max_batch_size=4)
    loss_multi = sum(x.sum() for x in multi_item)
    loss_multi.backward()
    grads_multi = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]

    model.zero_grad()
    refs = [compute_item_logprobs_batch(model, ctx, st_list, dev, tokens_per_item=5) for ctx, st_list in zip(ctxs, slates_toks)]
    for m_lp, r_lp in zip(multi_item, refs):
        assert torch.allclose(m_lp, r_lp, atol=1e-5)
    loss_ref = sum(x.sum() for x in refs)
    loss_ref.backward()
    grads_ref = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]
    for g1, g2 in zip(grads_multi, grads_ref):
        assert torch.allclose(g1, g2, atol=1e-5)


def test_batched_rollout_reward_and_blind_judge_equivalence() -> None:
    trie, model, _ = _make_trie_and_model(num_items=80, codebook=8)
    dev = torch.device("cpu")
    user_contexts = {
        0: [BOS_TOKEN_ID, 5, 13, 21, 29],
        1: [BOS_TOKEN_ID, 6, 14, 22, 29, 7, 15, 23, 30],
        2: [BOS_TOKEN_ID, 8, 16, 24, 30],
    }
    sampled = sample_candidate_slates_batch(
        model=model,
        user_contexts=user_contexts,
        trie=trie,
        num_candidates=3,
        top_k=6,
        device=dev,
        prefill_batch_size=2,
        max_rollout_streams=32,
    )
    assert set(sampled.keys()) == {0, 1, 2}
    for uid, slates in sampled.items():
        assert len(slates) >= 1
        for s in slates:
            assert len(s) == 6
            assert len(set(s)) == 6

    rng = np.random.default_rng(7)
    u_feats = rng.standard_normal((5, 8)).astype(np.float32)
    i_feats = rng.standard_normal((80, 12)).astype(np.float32)
    item_is_ad = np.array([1 if (i % 4 == 0) else 0 for i in range(80)], dtype=np.int64)
    sim = MultiTaskPLEUserSimulator(user_dim=8, item_dim=12, hidden_dim=32, num_experts=2).eval()
    scorer = SimulatorRewardScorer(sim, u_feats, i_feats, item_is_ad, {}, device=dev, sim_batch_size=16)

    uids = [0, 1, 2, 0]
    slates_uniform = [[0, 1, 2, 3, 4, 5], [5, 6, 7, 8, 9, 10], [1, 2, 4, 5, 8, 9], [2, 3, 5, 6, 7, 11]]
    batched_r = scorer.score_slates(uids, slates_uniform)
    single_r = [scorer.score_slates([u], [s])[0] for u, s in zip(uids, slates_uniform)]
    assert np.allclose(batched_r, single_r, atol=1e-5)

    # Empty & variable-length fallback path
    var_r = scorer.score_slates([0, 1, 2], [[], [0, 1, 2], [4, 5, 6, 7]])
    assert var_r[0] == -10.0
    assert np.isfinite(var_r[1]) and np.isfinite(var_r[2])

    # Batched blind judge matches single-user average
    judge = DCNv2ResGatedBlindJudge(user_dim=8, item_dim=12, hidden_dim=32).eval()
    recs = {0: slates_uniform[0], 1: slates_uniform[1], 2: slates_uniform[2]}
    full_res = evaluate_recommendations_blind_judge(judge, recs, u_feats, i_feats, item_is_ad, {}, dev)
    indiv = [
        evaluate_recommendations_blind_judge(judge, {u: s}, u_feats, i_feats, item_is_ad, {}, dev)["blind_utility"]
        for u, s in recs.items()
    ]
    assert abs(full_res["blind_utility"] - float(np.mean(indiv))) < 1e-5


def test_sid_dataset_pretensorized_and_4090_configs_safe() -> None:
    seqs = [[1, 3, 5, 6, 7, 8], [1, 4, 5, 6, 7, 8, 3, 9, 10, 11, 12, 3, 13, 14, 15, 16]]
    ds = SIDSequenceDataset(seqs, max_seq_len=12, tokens_per_item=5, window_stride_items=1, pad_token_id=PAD_TOKEN_ID)
    assert len(ds) >= 2
    inp0, tgt0 = ds[0]
    assert inp0.shape == (11,) and tgt0.shape == (11,)
    assert inp0[:5].tolist() == [1, 3, 5, 6, 7]
    assert inp0[5:].tolist() == [PAD_TOKEN_ID] * 6

    root = Path(__file__).resolve().parents[1]
    for name in ("p0_kuairand_4090.yaml", "p1_kuairand_4090.yaml", "p2_kuairand_4090.yaml"):
        cfg = load_config(root / "configs" / name)
        assert cfg["genrec"]["batch_size"] >= 256
        assert cfg["genrec"]["grad_accum_steps"] == 1
        assert cfg["genrec"]["eval_batch_size"] >= 128
        if "posttrain" in cfg:
            assert cfg["posttrain"]["batch_size"] >= 64
            assert cfg["posttrain"]["rollout_batch_size"] >= 128
            assert cfg["posttrain"]["logprob_batch_size"] >= 128
