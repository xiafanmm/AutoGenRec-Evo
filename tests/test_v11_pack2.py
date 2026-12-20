"""Unit & smoke tests for AutoGenRec-Evo v1.1 Pack 2:
#3 PEPNet Gate NU, #4 Dual-Stream Feedback Tokens, #5 D2Q/D2Co Duration Deconfounding, #6 Anti-Windup PID Dual.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from data.preprocess import generate_synthetic_smoke
from eval_locked.train_simulator import train_and_freeze_simulator
from models.genrec.model import GenRecDecoder
from models.genrec.train_sft import (
    D2QDurationDeconfounder,
    FEEDBACK_NEG,
    FEEDBACK_NEUTRAL,
    FEEDBACK_POS,
    SIDSequenceDataset,
    build_user_feedback_histories,
    train_and_evaluate_sft,
)
from models.genrec.trie import (
    SemanticIDTrie,
    trie_constrained_mix_decode,
    trie_constrained_mix_decode_batch,
)
from models.rqvae.train_rqvae import AD_TOKEN_ID, BOS_TOKEN_ID, ORG_TOKEN_ID, PAD_TOKEN_ID, train_rqvae_pipeline
from models.tts.verifier import FORBIDDEN_VERIFIER_FILES, VerifierTrainer
from models.utils import load_config
from posttrain.grpo import AntiWindupPIDController, _update_dual_multiplier
from posttrain.train_posttrain import run_posttrain


def test_v11_pepnet_gate_identity_init_and_kv_cache_exact_equivalence() -> None:
    """PEPNet Gate NU must warm-start at 1.0, stop-grad user_feat, and match full forward with KV-cache."""
    torch.manual_seed(42)
    model = GenRecDecoder(
        vocab_size=40,
        d_model=32,
        n_heads=4,
        n_layers=2,
        d_ff=64,
        max_seq_len=32,
        dropout=0.0,
        pad_token_id=PAD_TOKEN_ID,
        user_feat_dim=8,
        use_pepnet_gate=True,
        use_dual_feedback_tokens=True,
    )
    assert model.pepnet_gate is not None and model.feedback_emb is not None

    # 1. Warm-start identity check: 2 * sigmoid(0) == 1.0
    uf = torch.randn(3, 8, requires_grad=True)
    g_in, g_out = model.pepnet_gate(uf)
    assert torch.allclose(g_in, torch.ones_like(g_in), atol=1e-6)
    assert torch.allclose(g_out, torch.ones_like(g_out), atol=1e-6)

    # Stop-gradient check on user_features prior input
    (g_in.sum() + g_out.sum()).backward()
    assert uf.grad is None

    # 2. Perturb gate weights to non-identity and verify full forward == incremental KV-cache
    with torch.no_grad():
        for p in model.pepnet_gate.parameters():
            p.normal_(0.0, 0.25)
    model.eval()

    inp = torch.tensor([[BOS_TOKEN_ID, 4, 8, 12, 5, 9, 13], [BOS_TOKEN_ID, 6, 10, 14, 7, 11, 15]], dtype=torch.long)
    fb = torch.tensor([[0, 1, 1, 1, 2, 2, 2], [0, 2, 2, 2, 1, 1, 1]], dtype=torch.long)
    uf_eval = torch.randn(2, 8)

    with torch.no_grad():
        full_logits, _ = model(inp, user_features=uf_eval, feedback_ids=fb)
        # Prefill first 4 tokens, then decode 1 token at a time
        prefill_logits, kvs = model.forward_with_cache(
            inp[:, :4], past_kvs=None, user_features=uf_eval, feedback_ids=fb[:, :4]
        )
        step_logits = [prefill_logits]
        for t in range(4, inp.shape[1]):
            lg, kvs = model.forward_with_cache(
                inp[:, t : t + 1], past_kvs=kvs, user_features=uf_eval, feedback_ids=fb[:, t : t + 1]
            )
            step_logits.append(lg)
        inc_logits = torch.cat(step_logits, dim=1)

    max_diff = float((full_logits - inc_logits).abs().max().item())
    assert max_diff < 1e-5, f"KV-cache mismatch under PEPNet+DualFeedback: {max_diff}"

    # 3. Single-user vs batched Trie decode equivalence under PEPNet + DualFeedback
    trie = SemanticIDTrie()
    for i in range(16):
        trie.insert([ORG_TOKEN_ID, 4 + (i // 4), 10 + (i % 4), 20 + i], i)
    for i in range(16, 20):
        trie.insert([AD_TOKEN_ID, 4, 10 + (i - 16), 20 + i], i)
    ctxs = {0: [BOS_TOKEN_ID, ORG_TOKEN_ID, 4, 10, 20], 1: [BOS_TOKEN_ID, ORG_TOKEN_ID, 5, 11, 25]}
    fb_ctxs = {0: [0, 1, 1, 1, 1], 1: [0, 2, 2, 2, 2]}
    uf_np = uf_eval.numpy()
    batch_recs = trie_constrained_mix_decode_batch(
        model, ctxs, trie, top_k=6, beam_size=8, tokens_per_item=4,
        user_features=uf_np, user_feedback_contexts=fb_ctxs,
    )
    for uid in (0, 1):
        single = trie_constrained_mix_decode(
            model, ctxs[uid], trie, top_k=6, beam_size=8, tokens_per_item=4,
            user_feature=uf_np[uid], feedback_tokens=fb_ctxs[uid],
        )
        assert single == batch_recs[uid]


def test_v11_dual_feedback_zero_test_leakage_and_negative_target_masking() -> None:
    """Dual feedback must keep hate items in context (fb=2) while masking their targets out of CE loss."""
    train_df = pd.DataFrame(
        {
            "user_id": [0, 0, 0, 1, 1],
            "item_id": [1, 2, 3, 2, 4],
            "timestamp": [10, 20, 30, 15, 25],
            "click": [1, 0, 1, 1, 0],
            "hate": [0, 1, 0, 0, 1],
            "is_ad": [0, 0, 0, 0, 1],
            "play_time": [18.0, 1.2, 22.0, 15.0, 0.8],
        }
    )
    sid_items = {
        str(i): {"item_id": i, "token_ids": [ORG_TOKEN_ID, 4 + i, 10 + i, 20 + i]}
        for i in range(1, 5)
    }
    hists, fb_hists, _w, diag = build_user_feedback_histories(
        train_df, sid_items, max_history_items=8, sampling_mode="multi_objective",
        use_dual_feedback_tokens=True,
    )
    assert fb_hists is not None
    assert diag["neg_history_items"] == 2 and diag["pos_history_items"] == 3
    # User 0: [BOS(0), item1(pos=1 x4), item2(neg=2 x4), item3(pos=1 x4)]
    assert fb_hists[0][0] == FEEDBACK_NEUTRAL
    assert fb_hists[0][1:5] == [FEEDBACK_POS] * 4
    assert fb_hists[0][5:9] == [FEEDBACK_NEG] * 4
    assert fb_hists[0][9:13] == [FEEDBACK_POS] * 4

    ds = SIDSequenceDataset(
        [hists[0]], max_seq_len=32, tokens_per_item=4,
        feedback_sequences=[fb_hists[0]], return_aux=True,
    )
    inp, tgt, _uf, _sw, fb = ds[0]
    # Targets corresponding to item2 (positions 4..7 in shifted target) MUST be masked to PAD_TOKEN_ID!
    assert (tgt[4:8] == PAD_TOKEN_ID).all()
    # Targets for positive item1 (0..3) and item3 (8..11) MUST remain active!
    assert (tgt[0:4] != PAD_TOKEN_ID).all()
    assert (tgt[8:12] != PAD_TOKEN_ID).all()
    assert (fb[5:9] == FEEDBACK_NEG).all()


def test_v11_d2q_duration_deconfounder_train_only_strips_length_bias(tmp_path: Path) -> None:
    """D2Q/D2Co fitted strictly on train_df must prefer high-completion short videos over low-completion long ones."""
    rng = np.random.default_rng(123)
    num_items = 40
    durations_ms = np.array([10_000] * 20 + [60_000] * 20, dtype=np.float64)
    rows = []
    for i in range(400):
        iid = int(rng.integers(0, num_items))
        d_s = durations_ms[iid] / 1000.0
        play = float(np.clip(rng.uniform(0.1, 0.95) * d_s, 0.5, d_s))
        rows.append({"user_id": i % 20, "item_id": iid, "timestamp": i, "click": 1, "play_time": play, "hate": 0, "is_ad": 0})
    train_df = pd.DataFrame(rows)

    deconf = D2QDurationDeconfounder(num_buckets=4)
    meta = deconf.fit(train_df, item_durations_ms=durations_ms)
    assert meta["fitted_rows"] == 400 and meta["num_buckets"] >= 2

    # Short video (10s) watched 9.0s (90% completion) vs Long video (60s) watched 12.0s (20% completion)
    scores = deconf.transform(
        item_ids=np.array([0, 25]),
        play_times=np.array([9.0, 12.0]),
        item_durations_ms=durations_ms,
    )
    assert float(scores[0]) > float(scores[1]) + 0.35, f"D2Q failed to strip length bias: {scores}"

    # D2Co autoplay noise clipping caps extreme 500s play_time cleanly
    clipped = deconf.clip_play_d2co(np.array([500.0]), np.array([10.0]))
    assert float(clipped[0]) <= 20.0 + 1e-6

    # VerifierTrainer with use_d2q_deconfound=True must work with ALL test/rand_ope files deleted
    data_dir = tmp_path / "data"
    cfg = {
        "seed": 42,
        "paths": {"data_dir": str(data_dir)},
        "data": {
            "synthetic_smoke": True, "num_users": 36, "num_items": 48, "ad_ratio": 0.20,
            "num_interactions": 720, "num_rand_interactions": 160, "item_feature_dim": 12, "max_history_len": 12,
        },
        "genrec": {"top_k": 10},
        "simulator": {
            "fatigue_alpha": 0.15, "consecutive_ad_penalty": 0.20,
            "utility_weights": {"watch_time": 1.0, "ecpm": 0.8, "hate_penalty": 4.0},
        },
        "tts_verifier": {
            "d_model": 32, "n_heads": 4, "d_ff": 64, "n_layers": 2, "batch_size": 16,
            "use_d2q_deconfound": True,
        },
    }
    generate_synthetic_smoke(cfg, data_dir)
    for fname in FORBIDDEN_VERIFIER_FILES:
        p = data_dir / fname
        if p.exists():
            p.unlink()

    trainer = VerifierTrainer(cfg=cfg, device=torch.device("cpu"))
    _ver, vmeta = trainer.train(
        output_dir=tmp_path / "tts_d2q", epochs=2, teacher_epochs=2,
        slates_per_user=4, max_train_users=16, max_val_users=8,
    )
    assert vmeta["zero_test_leakage"] is True
    assert vmeta["teacher_d2q"]["use_d2q_deconfound"] is True
    assert vmeta["teacher_d2q"]["fitted_rows"] > 0


def test_v11_anti_windup_pid_damping_and_saturation_recovery() -> None:
    """Anti-Windup PID must damp oscillation vs integral-only updates and clamp integrator under saturation."""
    target = 0.02
    # 1. Delayed-inertia closed-loop policy plant (2-step lag): hate_t = max(0, 0.06 - 0.005 * lam_eff)
    pid = AntiWindupPIDController(
        kp=60.0, ki=35.0, kd=45.0, init_lam=0.0, min_lam=0.0, max_lam=20.0,
        integral_min=-0.2, integral_max=0.5,
    )
    lam_pid_hist = [0.0, 0.0]
    lam_plain_hist = [0.0, 0.0]
    h_pid_hist, h_plain_hist = [], []
    for _ in range(50):
        h_p = max(0.0, 0.06 - 0.005 * (0.4 * lam_pid_hist[-1] + 0.6 * lam_pid_hist[-2]))
        h_v = max(0.0, 0.06 - 0.005 * (0.4 * lam_plain_hist[-1] + 0.6 * lam_plain_hist[-2]))
        h_pid_hist.append(h_p)
        h_plain_hist.append(h_v)
        lam_pid_hist.append(pid.update(h_p, target))
        lam_plain_hist.append(_update_dual_multiplier(lam_plain_hist[-1], h_v, target, lr=260.0, max_lam=20.0))

    # PID derivative damping must strictly reduce late-stage boundary oscillation & peak overshoot
    assert float(np.std(h_pid_hist[20:])) < float(np.std(h_plain_hist[20:]))
    assert abs(float(np.mean(h_pid_hist[30:])) - target) < 0.003

    # 2. Prolonged saturation Anti-Windup test: integral stays bounded & recovers immediately on sign reversal
    sat_pid = AntiWindupPIDController(kp=10.0, ki=10.0, kd=2.0, min_lam=0.0, max_lam=10.0, integral_min=-0.5, integral_max=1.5)
    for _ in range(25):
        out = sat_pid.update(batch_hate=1.0, target_hate=0.0)
        assert 0.0 <= out <= 10.0
    assert sat_pid.integral <= 1.5 + 1e-9
    # One negative error step immediately drops output below saturation ceiling
    rec = sat_pid.update(batch_hate=0.0, target_hate=0.2)
    assert rec < 10.0


def test_v11_pack2_configs_and_end_to_end_sft_grpo_smoke(tmp_path: Path) -> None:
    """Verify v1.1 L4-safe configs and run end-to-end SFT(#3/#4/#5) -> GRPO(#6 PID) synthetic smoke."""
    p0_cfg = load_config("configs/p0_kuairand_v11_4090.yaml")
    p1_cfg = load_config("configs/p1_kuairand_v11_4090.yaml")
    for c in (p0_cfg, p1_cfg):
        assert c["genrec"]["use_pepnet_gate"] is True
        assert c["genrec"]["use_dual_feedback_tokens"] is True
        assert c["genrec"]["use_d2q_deconfound"] is True
        assert int(c["genrec"]["batch_size"]) <= 128
    assert p1_cfg["posttrain"]["use_pid_dual"] is True
    assert int(p1_cfg["posttrain"]["grpo_user_batch_size"]) <= 4
    assert p1_cfg["tts_verifier"]["use_d2q_deconfound"] is True

    # End-to-end synthetic smoke with ALL v1.1 Pack 2 features active
    cfg = {
        "seed": 42,
        "device": "cpu",
        "paths": {
            "data_dir": str(tmp_path / "data"),
            "rqvae_dir": str(tmp_path / "rqvae"),
            "simulator_dir": str(tmp_path / "simulator"),
            "genrec_dir": str(tmp_path / "genrec"),
            "posttrain_dir": str(tmp_path / "posttrain"),
        },
        "data": {
            "synthetic_smoke": True, "num_users": 60, "num_items": 80, "ad_ratio": 0.20,
            "num_interactions": 2000, "num_rand_interactions": 400, "item_feature_dim": 16, "max_history_len": 16,
        },
        "rqvae": {
            "input_dim": 16, "hidden_dim": 32, "latent_dim": 16, "num_layers": 3,
            "codebook_size": 8, "commitment_cost": 0.25, "batch_size": 32, "epochs": 5, "lr": 2e-3, "kmeans_init": True,
        },
        "simulator": {
            "hidden_dim": 32, "num_experts": 2, "dropout": 0.1, "batch_size": 64, "epochs": 5, "lr": 3e-3,
            "fatigue_alpha": 0.15, "consecutive_ad_penalty": 0.20,
            "utility_weights": {"watch_time": 1.0, "ecpm": 0.8, "hate_penalty": 4.0},
            "guardrails": {"ad_ratio_min": 0.10, "ad_ratio_max": 0.20, "max_hate_rate_delta": 0.05},
            "bootstrap_samples": 10,
        },
        "genrec": {
            "d_model": 32, "n_heads": 4, "n_layers": 2, "d_ff": 64, "dropout": 0.1,
            "max_seq_len": 96, "use_user_features": True, "user_feat_dim": 8,
            "use_pepnet_gate": True, "use_dual_feedback_tokens": True, "use_d2q_deconfound": True,
            "sft_sampling_mode": "multi_objective", "batch_size": 16, "epochs": 2, "lr": 1e-3,
            "top_k": 10, "beam_size": 12, "temperature": 1.0, "window_stride_items": 4,
            "eval_batch_size": 16, "target_ad_slots": 2, "ad_slot_min": 1, "ad_slot_max": 2,
            "ad_slot_strategy": "fatigue_aware", "max_eval_users": 16,
        },
        "posttrain": {
            "method": "grpo", "lr": 1e-4, "epochs": 1, "grpo_credit_mode": "item_level",
            "grpo_group_size": 4, "grpo_clip_eps": 0.2, "grpo_kl_beta": 0.05,
            "grpo_user_batch_size": 4, "grad_accum_steps": 2, "max_train_users": 12,
            "primal_dual_enabled": True, "use_pid_dual": True,
            "pid_kp": 5.0, "pid_ki": 1.5, "pid_kd": 2.5, "dual_max": 20.0,
        },
    }
    generate_synthetic_smoke(cfg, Path(cfg["paths"]["data_dir"]))
    train_and_freeze_simulator(cfg)
    train_rqvae_pipeline(cfg)
    sft_report = train_and_evaluate_sft(cfg)
    assert sft_report["meta"]["use_pepnet_gate"] is True
    assert sft_report["meta"]["use_dual_feedback_tokens"] is True
    assert sft_report["meta"]["use_d2q_deconfound"] is True
    assert sft_report["guardrails"]["all_passed"] is True

    grpo_report = run_posttrain(
        cfg, method="grpo", baseline_hate_rate=float(sft_report["simulated_ab"]["hate_rate"])
    )
    assert grpo_report["meta"]["posttrain_stats"]["use_pid_dual"] is True
    assert grpo_report["meta"]["posttrain_stats"]["pid_state"] is not None
    assert np.isfinite(grpo_report["simulated_ab"]["composite_utility"])
    assert grpo_report["guardrails"]["ad_ratio_ok"] is True


def test_v11_b1_regression_tts_n1_and_grpo_rollout_exact_alignment() -> None:
    """B1 regression: PEPNet + DualFeedback must align TTS N=1, Trie decode, GRPO rollout, and logprobs (<1e-5)."""
    from models.tts.search import TTSBestOfNDecoder, sample_tts_candidates_batch
    from models.tts.verifier import SlateProcessVerifier
    from posttrain.reward import (
        compute_item_logprobs_batch,
        compute_multi_user_item_logprobs,
        compute_multi_user_slate_logprobs,
        compute_slate_logprobs_batch,
        sample_candidate_slates_batch,
    )

    torch.manual_seed(17)
    num_users, num_items, tokens_per_item = 8, 40, 4
    item_is_ad = np.zeros(num_items, dtype=np.int64)
    item_is_ad[30:] = 1
    trie = SemanticIDTrie()
    for i in range(30):
        trie.insert([ORG_TOKEN_ID, 4 + (i // 6), 10 + (i % 6), 20 + i], i)
    for i in range(30, 40):
        trie.insert([AD_TOKEN_ID, 4 + ((i - 30) // 5), 10 + ((i - 30) % 5), 20 + i], i)

    model = GenRecDecoder(
        vocab_size=64, d_model=32, n_heads=4, n_layers=2, d_ff=64,
        max_seq_len=64, dropout=0.0, pad_token_id=PAD_TOKEN_ID,
        user_feat_dim=8, use_pepnet_gate=True, use_dual_feedback_tokens=True,
    )
    with torch.no_grad():
        for p in model.pepnet_gate.parameters():
            p.normal_(0.0, 0.5)
        model.feedback_emb.weight[1:].normal_(0.0, 0.5)
    model.eval()

    rng = np.random.default_rng(17)
    user_features = rng.normal(0.0, 1.0, size=(num_users, 8)).astype(np.float32)
    item_features = rng.normal(0.0, 1.0, size=(num_items, 6)).astype(np.float32)
    user_contexts = {
        u: [BOS_TOKEN_ID] + list(trie.item_tokens[u]) + list(trie.item_tokens[(u + 5) % 30])
        for u in range(num_users)
    }
    fb_contexts = {
        u: [FEEDBACK_NEUTRAL] + [FEEDBACK_POS] * tokens_per_item + [FEEDBACK_NEG] * tokens_per_item
        for u in range(num_users)
    }

    # 1. Exact slate alignment across trie_batch, sample_tts_candidates(N=1), decode_batch(N=1), decode_dynamic_n(1)
    trie_recs = trie_constrained_mix_decode_batch(
        model, user_contexts, trie, top_k=10, beam_size=12, tokens_per_item=tokens_per_item,
        temperature=1.0, target_ad_slots=2, ad_slot_min=1, ad_slot_max=2,
        ad_slot_strategy="fatigue_aware", user_features=user_features, user_feedback_contexts=fb_contexts,
    )
    tts_cands = sample_tts_candidates_batch(
        model, user_contexts, trie, item_is_ad, num_candidates=1, top_k=10, beam_size=12,
        tokens_per_item=tokens_per_item, target_ad_slots=2, ad_slot_min=1, ad_slot_max=2,
        ad_slot_strategy="fatigue_aware", user_features=user_features,
        include_greedy_anchor=True, user_feedback_contexts=fb_contexts,
    )
    verifier = SlateProcessVerifier(in_dim=8 + 6 + 5, d_model=16, n_heads=2, d_ff=32, n_layers=1).eval()
    decoder = TTSBestOfNDecoder(
        model=model, trie=trie, verifier=verifier, user_features=user_features,
        item_features=item_features, item_is_ad=item_is_ad, tokens_per_item=tokens_per_item,
        top_k=10, beam_size=12, target_ad_slots=2, ad_slot_min=1, ad_slot_max=2,
        ad_slot_strategy="fatigue_aware", device=torch.device("cpu"),
        include_greedy_anchor=True, user_feedback_contexts=fb_contexts,
    )
    dec_n1, _ = decoder.decode_batch(user_contexts, num_candidates=1, seed=42)
    dyn_n1, _ = decoder.decode_dynamic_n(user_contexts, max_candidates=1, seed=42)

    for u in range(num_users):
        assert tts_cands[u][0] == trie_recs[u], f"TTS N=1 anchor drifted on user {u}"
        assert dec_n1[u] == trie_recs[u], f"TTSBestOfNDecoder N=1 drifted on user {u}"
        assert dyn_n1[u] == trie_recs[u], f"decode_dynamic_n(1) drifted on user {u}"

    # 2. GRPO rollout _sample_branch_batched_users vs _decode_branch_batched_users (beam_size=1) + logprob (<1e-5)
    from models.genrec.trie import _decode_branch_batched_users
    from posttrain.reward import _sample_branch_batched_users

    dev = torch.device("cpu")
    b_inp = torch.tensor([user_contexts[u] for u in range(num_users)], dtype=torch.long, device=dev)
    b_fb = torch.tensor([fb_contexts[u] for u in range(num_users)], dtype=torch.long, device=dev)
    b_uf = torch.from_numpy(user_features).to(dev)
    with torch.no_grad():
        _, b_kvs = model.forward_with_cache(b_inp, past_kvs=None, user_features=b_uf, feedback_ids=b_fb)
    for first_tok in (ORG_TOKEN_ID, AD_TOKEN_ID):
        greedy_beam = _decode_branch_batched_users(
            model, b_kvs, trie, first_tok, tokens_per_item, beam_size=1, temperature=1.0,
            device=dev, batch_user_features=b_uf,
        )
        greedy_roll = _sample_branch_batched_users(
            model, b_kvs, trie, first_tok, tokens_per_item, num_candidates=1, items_per_candidate=1,
            temperature=1e-4, device=dev, batch_user_features=b_uf,
        )
        for u in range(num_users):
            assert greedy_roll[u][0][0][0] == greedy_beam[u][0][0]

    ctxs = [user_contexts[u] for u in range(num_users)]
    fbs = [fb_contexts[u] for u in range(num_users)]
    ufs = [user_features[u] for u in range(num_users)]
    sl_toks = [[[t for iid in trie_recs[u] for t in trie.item_tokens[iid]]] for u in range(num_users)]
    with torch.no_grad():
        mu_item = compute_multi_user_item_logprobs(
            model, ctxs, sl_toks, dev, tokens_per_item=tokens_per_item,
            user_features_list=ufs, feedback_contexts_list=fbs,
        )
        mu_slate = compute_multi_user_slate_logprobs(
            model, ctxs, sl_toks, dev, user_features_list=ufs, feedback_contexts_list=fbs,
        )
        mu_item_nofb = compute_multi_user_item_logprobs(
            model, ctxs, sl_toks, dev, tokens_per_item=tokens_per_item, user_features_list=ufs,
        )
        for u in range(num_users):
            ref_item = compute_item_logprobs_batch(
                model, ctxs[u], sl_toks[u], dev, tokens_per_item=tokens_per_item,
                user_feature=ufs[u], feedback_tokens=fbs[u],
            )
            ref_slate = compute_slate_logprobs_batch(
                model, ctxs[u], sl_toks[u], dev, user_feature=ufs[u], feedback_tokens=fbs[u],
            )
            assert float((mu_item[u] - ref_item).abs().max().item()) < 1e-5
            assert float((mu_slate[u] - ref_slate).abs().max().item()) < 1e-5
        assert float(max((a - b).abs().max().item() for a, b in zip(mu_item, mu_item_nofb))) > 1e-2


def test_v11_b2_w1_w2_regression_pid_nan_monotonic_steady_state_and_l4_config() -> None:
    """B2/W1/W2 regression: NaN/Inf immunity, strict boundary monotonicity, steady-state dual_max, L4 config."""
    # 1. NaN / +Inf / -Inf immunity: zero state corruption
    pid = AntiWindupPIDController(kp=6.0, ki=2.0, kd=3.0, init_lam=1.0, min_lam=0.0, max_lam=20.0, integral_min=-1.0, integral_max=10.0)
    lam_before = pid.update(0.05, 0.02)
    snap = dict(pid.state_dict())
    for bad_bh, bad_th in (
        (float("nan"), 0.02),
        (float("inf"), 0.02),
        (float("-inf"), 0.02),
        (0.05, float("nan")),
        (0.05, float("inf")),
    ):
        assert pid.update(bad_bh, bad_th) == pytest.approx(lam_before, abs=1e-12)
        assert pid.state_dict() == snap
    # Next valid step stays clean and finite
    lam_after = pid.update(0.03, 0.02)
    assert np.isfinite(lam_after) and 0.0 <= lam_after <= 20.0

    # 2. Strict monotonicity across UPPER saturation boundary (exact audit repro: init_int=-0.5, prev_e=-0.5)
    prev_lam = -1.0
    for bh in np.linspace(0.0, 4.0, 401):
        c = AntiWindupPIDController(kp=6.0, ki=2.0, kd=3.0, min_lam=0.0, max_lam=20.0, integral_min=-1.0, integral_max=10.0)
        c.integral = -0.5
        c.prev_error = -0.5
        cur = c.update(float(bh), 0.02)
        assert cur >= prev_lam - 1e-12, f"Upper boundary non-monotonicity at bh={bh}: {cur} < {prev_lam}"
        prev_lam = cur

    # 3. Strict monotonicity across LOWER KuaiRand boundary (exact audit repro: target=0.02, init_int=-0.01, prev_e=-0.01)
    prev_lam = -1.0
    for bh in np.linspace(0.0, 0.04, 401):
        c = AntiWindupPIDController(kp=6.0, ki=2.0, kd=3.0, min_lam=0.0, max_lam=20.0, integral_min=-1.0, integral_max=10.0)
        c.integral = -0.01
        c.prev_error = -0.01
        cur = c.update(float(bh), 0.02)
        assert cur >= prev_lam - 1e-12, f"Lower boundary non-monotonicity at bh={bh}: {cur} < {prev_lam}"
        prev_lam = cur

    # 4. W1 & W2: p1_kuairand_v11_4090.yaml steady-state reaches dual_max=20.0 & L4 24GB safe micro-batch
    p1_cfg = load_config("configs/p1_kuairand_v11_4090.yaml")
    pc = p1_cfg["posttrain"]
    assert int(pc["grpo_user_batch_size"]) == 4
    assert int(pc["grad_accum_steps"]) == 4
    assert int(pc["logprob_batch_size"]) <= 64
    assert int(pc["rollout_batch_size"]) <= 64

    cfg_pid = AntiWindupPIDController(
        kp=float(pc["pid_kp"]), ki=float(pc["pid_ki"]), kd=float(pc["pid_kd"]),
        init_lam=0.0, min_lam=0.0, max_lam=float(pc["dual_max"]),
        integral_min=float(pc["pid_integral_min"]), integral_max=float(pc["pid_integral_max"]),
    )
    out_lam = 0.0
    for _ in range(2000):
        out_lam = cfg_pid.update(0.05, 0.0014)
    assert out_lam == pytest.approx(float(pc["dual_max"]), abs=1e-6)
