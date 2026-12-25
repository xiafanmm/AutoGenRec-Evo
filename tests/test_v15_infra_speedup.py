"""Strict numerical equivalence & infra safety tests for v1.5 Phase 1 (D1 + D2 + D3)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from data.preprocess import generate_synthetic_smoke
from eval_ope.unbiased_ope import (
    compute_paired_ope_comparison,
    compute_real_test_ranking_metrics,
    evaluate_policy_unbiased_ope,
    fit_histgbdt_crossfit_direct_model,
    prepare_ope_eval_context,
)
from eval_ope.v14_guardrails import (
    compute_empirical_propensity_sensitivity,
    compute_permgain,
    compute_position_weighted_ope,
    compute_watch_ratio_and_hate_guardrail,
)
from models.genrec.model import GenRecDecoder
from models.genrec.trie import (
    SemanticIDTrie,
    _select_ad_positions,
    select_ad_positions_batch_fatigue,
    trie_constrained_mix_decode_batch,
)
from models.rqvae.train_rqvae import AD_TOKEN_ID, BOS_TOKEN_ID, ORG_TOKEN_ID, PAD_TOKEN_ID, assign_semantic_ids
from models.utils import amp_autocast_context, build_grad_scaler, get_cuda_amp_dtype, load_config, set_seed
from posttrain.unbiased_direct import extract_policy_candidate_beams
from posttrain.v14_personalized import (
    TrainOnlyInteractionFeaturizer,
    expand_candidate_pool_with_logprobs,
    fused_prefill_decode_and_expand,
    score_conditional_item_logprobs,
)
from posttrain.v15_residual_agen import (
    AGENPlusDistiller,
    ResidualKLLCBReranker,
    _compute_anchor_token_forward_kl,
    run_v15_residual_pareto_sweep,
)


class _NoSplitWrapper(nn.Module):
    """Wraps GenRecDecoder without exposing forward_split_prefix to test legacy KV-copy path."""

    def __init__(self, inner: GenRecDecoder) -> None:
        super().__init__()
        self.inner = inner
        self.max_seq_len = inner.max_seq_len
        self.vocab_size = inner.vocab_size
        self.user_feat_dim = inner.user_feat_dim
        self.use_dual_feedback_tokens = inner.use_dual_feedback_tokens

    def forward(self, *args, **kwargs):
        return self.inner(*args, **kwargs)

    def forward_with_cache(self, *args, **kwargs):
        return self.inner.forward_with_cache(*args, **kwargs)


def _build_sid_and_decoder(num_items: int = 48, codebook: int = 16, seed: int = 42):
    set_seed(seed)
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, codebook, size=(num_items, 4))
    vtypes = ["AD" if i < 6 else "NORMAL" for i in range(num_items)]
    sid_payload, _ = assign_semantic_ids(codes, vtypes, codebook_size=codebook)
    trie = SemanticIDTrie.from_sid_payload(sid_payload)
    model = GenRecDecoder(
        vocab_size=int(sid_payload["vocab_size"]),
        d_model=32, n_heads=4, n_layers=2, d_ff=64, max_seq_len=96,
        dropout=0.0, pad_token_id=PAD_TOKEN_ID, user_feat_dim=8,
        use_pepnet_gate=True, use_dual_feedback_tokens=True,
    )
    return sid_payload, trie, model


def test_t4_fp16_amp_and_grad_scaler_compat(monkeypatch) -> None:
    """Default allow_fp16=False keeps sm_75 FP32; allow_fp16=True unlocks FP16 + enabled GradScaler."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (7, 5))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: True)
    assert get_cuda_amp_dtype() is None
    assert get_cuda_amp_dtype(allow_fp16=True) is torch.float16
    assert build_grad_scaler(torch.device("cpu"), allow_fp16=True).is_enabled() is False
    # Ampere sm_80 prefers native bf16 even when allow_fp16=True
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (8, 0))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=False: not including_emulation)
    assert get_cuda_amp_dtype(allow_fp16=True) is torch.bfloat16
    assert build_grad_scaler(torch.device("cuda"), allow_fp16=True).is_enabled() is False


def test_d3_split_prefix_attention_and_gradients_exact() -> None:
    """Split-Prefix zero-copy attention must match full KV-concat forward logits & gradients (<1e-5)."""
    sid_payload, _, model = _build_sid_and_decoder(num_items=32, codebook=8, seed=7)
    dev = torch.device("cpu")
    model.train()
    b_u, m, l_p, t_q = 3, 5, 13, 5
    prefix = torch.randint(3, model.vocab_size, (b_u, l_p), device=dev)
    cands = torch.randint(3, model.vocab_size, (b_u * m, t_q), device=dev)
    uf = torch.randn(b_u, 8, device=dev)
    fb = torch.randint(0, 3, (b_u, l_p), device=dev)

    # Path A: Split-Prefix (zero KV copy)
    model.zero_grad()
    _, pref_kvs = model.forward_with_cache(prefix, past_kvs=None, user_features=uf, feedback_ids=fb)
    lg_split, _ = model.forward_split_prefix(cands, prefix_kvs=pref_kvs, gen_kvs=None, group_size=m, user_features=uf)
    lg_split.sum().backward()
    grads_split = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]

    # Path B: Reference replicated KV-concat
    model.zero_grad()
    _, pref_kvs_ref = model.forward_with_cache(prefix, past_kvs=None, user_features=uf, feedback_ids=fb)
    rep_kvs = [(k.repeat_interleave(m, dim=0), v.repeat_interleave(m, dim=0)) for k, v in pref_kvs_ref]
    lg_ref, _ = model.forward_with_cache(cands, past_kvs=rep_kvs, user_features=uf.repeat_interleave(m, dim=0))
    lg_ref.sum().backward()
    grads_ref = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]

    assert float(torch.max(torch.abs(lg_split.detach() - lg_ref.detach())).item()) < 1e-5
    for g1, g2 in zip(grads_split, grads_ref):
        assert float(torch.max(torch.abs(g1 - g2)).item()) < 1e-4


def test_d3_trie_chain_collapse_and_fused_prefill_exact(tmp_path: Path) -> None:
    """Trie single-child chain collapse & fused single-prefill must match legacy decode & logprobs (<1e-4)."""
    sid_payload, trie, model = _build_sid_and_decoder(num_items=64, codebook=16, seed=19)
    model.eval()
    legacy_model = _NoSplitWrapper(model).eval()
    dev = torch.device("cpu")
    tpi = int(sid_payload["tokens_per_item"])
    rng = np.random.default_rng(19)
    uf = rng.standard_normal((12, 8)).astype(np.float32)
    u_ctx = {
        u: [BOS_TOKEN_ID] + sid_payload["items"][str((u * 3) % 64)]["token_ids"] * (1 + (u % 3))
        for u in range(10)
    }
    fb_ctx = {u: [0] * len(c) for u, c in u_ctx.items()}

    # 1. Exact parity on decode & beam extraction (both standard and masked-renorm modes)
    for renorm in (False, True):
        fast_b = extract_policy_candidate_beams(
            model, u_ctx, trie, beam_size=24, tokens_per_item=tpi, device=dev,
            prefill_batch_size=4, user_features=uf, user_feedback_contexts=fb_ctx,
            renormalize_masked_log_softmax=renorm,
        )
        old_b = extract_policy_candidate_beams(
            legacy_model, u_ctx, trie, beam_size=24, tokens_per_item=tpi, device=dev,
            prefill_batch_size=4, user_features=uf, user_feedback_contexts=fb_ctx,
            renormalize_masked_log_softmax=renorm,
        )
        for u in u_ctx:
            for br in ("org", "ad"):
                assert [i for i, _ in fast_b[u][br]] == [i for i, _ in old_b[u][br]]
                if fast_b[u][br]:
                    diffs = [abs(a - b) for (_, a), (_, b) in zip(fast_b[u][br], old_b[u][br])]
                    assert max(diffs) < 1e-4

    # 2. Exact parity of fused_prefill_decode_and_expand vs 3-pass separate pipeline
    cfg = load_config("configs/p1_smoke.yaml")
    cfg["data"]["num_users"] = 12
    cfg["data"]["num_items"] = 64
    cfg["data"]["num_interactions"] = 400
    cfg["data"]["num_rand_interactions"] = 300
    data_dir = tmp_path / "d3_data"
    generate_synthetic_smoke(cfg, data_dir)
    train_df = pd.read_csv(data_dir / "train_interactions.csv")
    cal_df = pd.read_csv(data_dir / "rand_cal_interactions.csv")
    items_df = pd.read_csv(data_dir / "items.csv")
    itf = np.load(data_dir / "item_features.npy")
    is_ad = np.array([1 if i < 6 else 0 for i in range(64)], dtype=np.int64)
    inter = TrainOnlyInteractionFeaturizer(12, 64, itf, svd_dim=8, seed=42)
    inter.fit(train_df, items_df=items_df)
    fold_map = {u: u % 3 for u in range(12)}

    f_sft, f_beams, f_oof, f_exp, _ = fused_prefill_decode_and_expand(
        model, u_ctx, trie, sid_payload["items"], cal_df, inter, is_ad,
        sft_beam_size=12, beam_candidates=24, eb_top_org=6, eb_top_ad=3, svd_top_org=8, svd_top_ad=3,
        top_k=10, tokens_per_item=tpi, device=dev, prefill_batch_size=4,
        user_features=uf, user_feedback_contexts=fb_ctx, oof_user_fold_map=fold_map,
    )
    ref_sft = trie_constrained_mix_decode_batch(
        legacy_model, u_ctx, trie, top_k=10, beam_size=12, tokens_per_item=tpi, device=dev,
        prefill_batch_size=4, ad_slot_strategy="fatigue_aware", user_features=uf, user_feedback_contexts=fb_ctx,
    )
    ref_beams = extract_policy_candidate_beams(
        legacy_model, u_ctx, trie, beam_size=24, tokens_per_item=tpi, device=dev,
        prefill_batch_size=4, user_features=uf, user_feedback_contexts=fb_ctx,
    )
    ref_oof, _ = expand_candidate_pool_with_logprobs(
        legacy_model, ref_beams, u_ctx, sid_payload["items"], cal_df, inter, is_ad,
        eb_top_org=6, eb_top_ad=3, svd_top_org=8, svd_top_ad=3, tokens_per_item=tpi, device=dev,
        user_features=uf, user_feedback_contexts=fb_ctx, oof_user_fold_map=fold_map,
    )
    ref_exp, _ = expand_candidate_pool_with_logprobs(
        legacy_model, ref_beams, u_ctx, sid_payload["items"], cal_df, inter, is_ad,
        eb_top_org=6, eb_top_ad=3, svd_top_org=8, svd_top_ad=3, tokens_per_item=tpi, device=dev,
        user_features=uf, user_feedback_contexts=fb_ctx,
    )
    for u in u_ctx:
        assert f_sft[u] == ref_sft[u]
        for pool_a, pool_b in ((f_oof, ref_oof), (f_exp, ref_exp)):
            for br in ("org", "ad"):
                assert [i for i, _ in pool_a[u][br]] == [i for i, _ in pool_b[u][br]]
                if pool_a[u][br]:
                    assert max(abs(x - y) for (_, x), (_, y) in zip(pool_a[u][br], pool_b[u][br])) < 1e-4


def test_d2_ope_context_cache_and_vectorized_pareto_exact(tmp_path: Path) -> None:
    """OPEEvalContext (logged_dm cache) & vectorized Pareto must match scalar/uncached exact (<1e-5)."""
    cfg = load_config("configs/p1_smoke.yaml")
    cfg["seed"] = 31
    cfg["data"]["num_users"] = 60
    cfg["data"]["num_items"] = 80
    cfg["data"]["num_interactions"] = 2000
    cfg["data"]["num_rand_interactions"] = 1800
    data_dir = tmp_path / "d2_data"
    generate_synthetic_smoke(cfg, data_dir)

    train_df = pd.read_csv(data_dir / "train_interactions.csv")
    val_df = pd.read_csv(data_dir / "val_interactions.csv")
    test_df = pd.read_csv(data_dir / "test_interactions.csv")
    cal_df = pd.read_csv(data_dir / "rand_cal_interactions.csv")
    ope_df = pd.read_csv(data_dir / "rand_ope_interactions.csv")
    items_df = pd.read_csv(data_dir / "items.csv")
    uf = np.load(data_dir / "user_features.npy")
    itf = np.load(data_dir / "item_features.npy")
    is_ad = items_df["is_ad"].to_numpy(dtype=np.int64)

    # 1. GEMM fatigue_aware layout matches scalar _select_ad_positions 100%
    rng = np.random.default_rng(7)
    o_sc = rng.normal(size=(50, 8))
    a_sc = rng.normal(size=(50, 2))
    best_idx, layouts = select_ad_positions_batch_fatigue(o_sc, a_sc, top_k=10, n_ads=2)
    for r in range(50):
        scalar = _select_ad_positions(10, 2, "fatigue_aware", o_sc[r].tolist(), a_sc[r].tolist())
        assert set(layouts[int(best_idx[r])]) == scalar

    # 2. OPEEvalContext exact parity + dramatic DM call reduction
    dm_raw = fit_histgbdt_crossfit_direct_model(cal_df, uf, itf, is_ad, top_k=10, n_folds=3, max_iter=20, seed=42)
    dm_calls = {"n": 0}

    class _CountingDM:
        def __call__(self, u, i):
            dm_calls["n"] += 1
            return dm_raw(u, i)

    eval_users = sorted(set(ope_df["user_id"].unique().tolist()))
    recs_a = {u: rng.choice(80, size=10, replace=False).tolist() for u in eval_users}
    recs_b = {u: rng.choice(80, size=10, replace=False).tolist() for u in eval_users}

    dm_counted = _CountingDM()
    ctx = prepare_ope_eval_context(ope_df, eval_users, direct_model=dm_counted, top_k=10)
    assert dm_calls["n"] == 1  # logged_dm computed ONCE

    ev_fast = evaluate_policy_unbiased_ope(recs_a, ope_df, test_df=test_df, direct_model=dm_counted, top_k=10, n_bootstrap=30, seed=42, min_ess=1.0, ope_ctx=ctx)
    pos_fast = compute_position_weighted_ope(recs_a, ope_df, dm_counted, top_k=10, n_bootstrap=30, min_ess=1.0, seed=42, ope_ctx=ctx)
    emp_fast = compute_empirical_propensity_sensitivity(recs_a, ope_df, dm_counted, top_k=10, n_bootstrap=30, min_ess=1.0, seed=42, ope_ctx=ctx)
    pg_fast = compute_permgain(recs_a, ope_df, dm_counted, top_k=10, n_perms=3, n_bootstrap=30, seed=42, ope_ctx=ctx)
    wr_fast = compute_watch_ratio_and_hate_guardrail(recs_a, ope_df, items_df, top_k=10, ope_ctx=ctx)
    pr_fast = compute_paired_ope_comparison(recs_a, recs_b, ope_df, test_df=test_df, direct_model=dm_counted, top_k=10, n_bootstrap=30, min_ess=1.0, seed=42, ope_ctx=ctx)
    calls_cached = dm_calls["n"]

    ev_ref = evaluate_policy_unbiased_ope(recs_a, ope_df, test_df=test_df, direct_model=dm_raw, top_k=10, n_bootstrap=30, seed=42, min_ess=1.0)
    pos_ref = compute_position_weighted_ope(recs_a, ope_df, dm_raw, top_k=10, n_bootstrap=30, min_ess=1.0, seed=42)
    emp_ref = compute_empirical_propensity_sensitivity(recs_a, ope_df, dm_raw, top_k=10, n_bootstrap=30, min_ess=1.0, seed=42)
    pg_ref = compute_permgain(recs_a, ope_df, dm_raw, top_k=10, n_perms=3, n_bootstrap=30, seed=42)
    wr_ref = compute_watch_ratio_and_hate_guardrail(recs_a, ope_df, items_df, top_k=10)
    pr_ref = compute_paired_ope_comparison(recs_a, recs_b, ope_df, test_df=test_df, direct_model=dm_raw, top_k=10, n_bootstrap=30, min_ess=1.0, seed=42)

    assert calls_cached <= 7  # 1 logged_dm + 1 slate_a + 1 pos_a + 3 perms + 1 slate_b (vs 18 uncached!)
    assert abs(ev_fast["item_dr"] - ev_ref["item_dr"]) < 1e-6
    assert abs(ev_fast["item_snips"] - ev_ref["item_snips"]) < 1e-6
    assert abs(pos_fast["pos_dr"] - pos_ref["pos_dr"]) < 1e-6
    assert abs(emp_fast["emp_prop_dr"] - emp_ref["emp_prop_dr"]) < 1e-6
    assert abs(pg_fast["permgain_dr"] - pg_ref["permgain_dr"]) < 1e-6
    assert abs(wr_fast["watch_ratio_snips"] - wr_ref["watch_ratio_snips"]) < 1e-6
    assert abs(pr_fast["delta_item_dr"] - pr_ref["delta_item_dr"]) < 1e-6

    # 3. Vectorized Pareto sweep matches scalar rerank_candidates + uncached OPE/NDCG (<1e-5)
    inter = TrainOnlyInteractionFeaturizer(len(uf), len(items_df), itf, svd_dim=12, seed=42)
    inter.fit(train_df, items_df=items_df)
    rr = ResidualKLLCBReranker(uf, itf, is_ad, inter, n_folds=3, n_boot_per_fold=2, max_iter_stage1=12, max_iter_stage2=10, seed=42)
    rr.fit(cal_df, source_split="rand_cal", n_bootstrap=20)
    org_ids = np.flatnonzero(is_ad == 0).tolist()[:20]
    ad_ids = np.flatnonzero(is_ad == 1).tolist()[:6]
    cands = {u: {"org": [(i, -0.1 * r) for r, i in enumerate(org_ids)], "ad": [(i, -0.1 * r) for r, i in enumerate(ad_ids)]} for u in eval_users[:30]}
    p_fast = run_v15_residual_pareto_sweep(
        rr, cands, cal_df, val_df, gamma_grid=(0.0, 0.5), beta_org_grid=(0.35, 0.7), beta_ad_grid=(0.15, 0.25),
        ad_slot_strategy="fatigue_aware", val_ndcg_floor=0.0, seed=42,
    )
    for row in p_fast["frontier"]:
        recs = rr.rerank_candidates(
            cands, gamma=row["gamma"], beta_org=row["beta_org"], beta_ad=row["beta_ad"],
            ad_slot_strategy="fatigue_aware", oof_mode=True,
        )
        ev = evaluate_policy_unbiased_ope(recs, cal_df, direct_model=None, top_k=10, n_bootstrap=20, seed=42, min_ess=1.0)
        rk = compute_real_test_ranking_metrics(recs, val_df, k=10, n_bootstrap=20, seed=42)
        assert abs(row["cal_oof_snips"] - float(ev["item_snips"])) < 1e-5
        assert abs(row["cal_oof_ips"] - float(ev["item_ips"])) < 1e-5
        assert abs(row["val_ndcg_at_10"] - float(rk["ndcg_at_10"])) < 1e-5


def test_d1_agen_plus_loss_grad_parity_and_ref_precompute() -> None:
    """D1 user-grouped Split-Prefix + precomputed ref_p + reused anchor logits must match legacy loss/grads (<1e-4)."""
    sid_payload, _, base_pol = _build_sid_and_decoder(num_items=36, codebook=8, seed=23)
    ref_pol = copy.deepcopy(base_pol).eval()
    # Perturb policy slightly (preserving padding_idx=0 zeros) so token_forward_kl > 0
    with torch.no_grad():
        for p in base_pol.parameters():
            p.add_(0.05 * torch.randn_like(p))
        if base_pol.feedback_emb is not None:
            base_pol.feedback_emb.weight.data[0].zero_()
        base_pol.token_emb.weight.data[0].zero_()
    tpi = int(sid_payload["tokens_per_item"])
    dev = torch.device("cpu")
    uf = np.random.default_rng(23).standard_normal((6, 8)).astype(np.float32)
    u_ctx = {u: [BOS_TOKEN_ID] + sid_payload["items"][str(6 + u)]["token_ids"] for u in range(4)}
    fb_ctx = {u: [0] * len(c) for u, c in u_ctx.items()}

    # Build 4 users x (ORG 8 cands + AD 6 cands) and compare single full-batch step gradients
    p_fast, p_ref = copy.deepcopy(base_pol).train(), copy.deepcopy(base_pol).train()
    q_org = np.full(8, 1.0 / 8.0, dtype=np.float32)
    q_ad = np.full(6, 1.0 / 6.0, dtype=np.float32)
    org_toks = [list(sid_payload["items"][str(6 + i)]["token_ids"]) for i in range(8)]
    ad_toks = [list(sid_payload["items"][str(i)]["token_ids"]) for i in range(6)]

    # Fast path: single Split-Prefix call per user returning both ORG+AD logprobs & anchor logprobs + precomputed ref_p
    p_fast.zero_grad()
    ctxs = [u_ctx[u] for u in range(4)]
    ufs = [uf[u] for u in range(4)]
    fbs = [fb_ctx[u] for u in range(4)]
    with torch.no_grad():
        _, ref_alps = score_conditional_item_logprobs(
            ref_pol, ctxs, [[org_toks[1], ad_toks[2]] for _ in range(4)], dev, tokens_per_item=tpi,
            user_features_list=ufs, feedback_contexts_list=fbs, anchor_positions=[[0, 1]] * 4, return_anchor_logprobs=True,
        )
    lps_f, pol_alps_f = score_conditional_item_logprobs(
        p_fast, ctxs, [org_toks + ad_toks for _ in range(4)], dev, tokens_per_item=tpi,
        user_features_list=ufs, feedback_contexts_list=fbs, anchor_positions=[[1, 8 + 2]] * 4, return_anchor_logprobs=True,
    )
    loss_f = torch.zeros((), dtype=torch.float32)
    for u in range(4):
        for span, q_np, a_pos, w_b, p_alp, r_alp in (
            ((0, 8), q_org, 1, 1.6, pol_alps_f[u][0], ref_alps[u][0]),
            ((8, 14), q_ad, 2, 0.4, pol_alps_f[u][1], ref_alps[u][1]),
        ):
            lpi = F.log_softmax(lps_f[u][span[0] : span[1]].float(), dim=-1)
            qt = torch.from_numpy(q_np)
            kl_q = torch.sum(qt * (torch.log(qt.clamp_min(1e-8)) - lpi))
            tkl = (torch.exp(r_alp.float()) * (r_alp.float() - p_alp.float())).sum(dim=-1).mean()
            loss_f = loss_f + w_b * (kl_q + 0.12 * tkl + 0.12 * (-lpi[a_pos]))
    loss_f = loss_f / 8.0
    loss_f.backward()
    grads_f = [p.grad.detach().clone() for p in p_fast.parameters() if p.grad is not None]

    # Legacy reference path: non-KV score_conditional_item_logprobs + separate _compute_anchor_token_forward_kl per branch
    p_ref.zero_grad()
    loss_r = torch.zeros((), dtype=torch.float32)
    for u in range(4):
        for c_toks, q_np, a_pos, w_b in ((org_toks, q_org, 1, 1.6), (ad_toks, q_ad, 2, 0.4)):
            lp_u = score_conditional_item_logprobs(
                p_ref, [ctxs[u]], [c_toks], dev, tokens_per_item=tpi,
                user_features_list=[ufs[u]], feedback_contexts_list=[fbs[u]], use_kv_cache=False,
            )[0]
            tkl = _compute_anchor_token_forward_kl(
                p_ref, ref_pol, [ctxs[u]], [c_toks[a_pos]], dev, tokens_per_item=tpi,
                user_features_list=[ufs[u]], feedback_contexts_list=[fbs[u]],
            )[0]
            lpi = F.log_softmax(lp_u.float(), dim=-1)
            qt = torch.from_numpy(q_np)
            kl_q = torch.sum(qt * (torch.log(qt.clamp_min(1e-8)) - lpi))
            loss_r = loss_r + w_b * (kl_q + 0.12 * tkl + 0.12 * (-lpi[a_pos]))
    loss_r = loss_r / 8.0
    loss_r.backward()
    grads_r = [p.grad.detach().clone() for p in p_ref.parameters() if p.grad is not None]

    assert abs(float(loss_f.item()) - float(loss_r.item())) < 1e-4
    for gf, gr in zip(grads_f, grads_r):
        assert float(torch.max(torch.abs(gf - gr)).item()) < 1e-4

    # Verify ref_policy is invoked ONLY ONCE during precompute across 4 epochs (0 per-epoch calls!)
    ref_calls = {"n": 0}
    orig_fwd = ref_pol.forward_with_cache

    def _counted_ref(*args, **kwargs):
        ref_calls["n"] += 1
        return orig_fwd(*args, **kwargs)

    ref_pol.forward_with_cache = _counted_ref  # type: ignore[method-assign]

    class _MockRR:
        def predict_combined_lcb(self, u, i, **_kw):
            return np.sin(u + i).astype(np.float64)

    cands_d = {u: {"org": [(6 + i, -1.0 - 0.05 * i) for i in range(10)], "ad": [(i, -1.0 - 0.05 * i) for i in range(6)]} for u in range(4)}
    dist = AGENPlusDistiller(copy.deepcopy(base_pol), ref_pol, sid_payload["items"], dev, user_features=uf, tokens_per_item=tpi)
    st = dist.distill(_MockRR(), cands_d, u_ctx, user_feedback_contexts=fb_ctx, max_cands_per_branch=8, epochs=4, batch_size=4, distill_batch_size=32, seed=42)
    assert st["epochs_run"] == 4
    assert ref_calls["n"] == 1  # Precomputed ONCE for all 4 epochs!
