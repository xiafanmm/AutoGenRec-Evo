"""Unit tests for P1 DPO and GRPO post-training losses, gradients, and trainer steps."""

import numpy as np
import torch

from eval_locked.user_simulator import MultiTaskPLEUserSimulator
from models.genrec.model import GenRecDecoder
from models.genrec.trie import SemanticIDTrie
from models.rqvae.train_rqvae import BOS_TOKEN_ID, assign_semantic_ids
from posttrain.dpo import DPOTrainer, compute_dpo_loss
from posttrain.grpo import GRPOTrainer, compute_grpo_loss
from posttrain.interfaces import PostTrainConfig
from posttrain.reward import (
    SimulatorRewardScorer,
    compute_slate_logprob,
    compute_slate_logprobs_batch,
    sample_candidate_slates,
    slate_to_token_ids,
)


def test_dpo_loss_monotonicity_and_gradients() -> None:
    p_chosen = torch.tensor([-1.0, -1.2], requires_grad=True)
    p_rej = torch.tensor([-2.5, -2.8], requires_grad=True)
    r_chosen = torch.tensor([-1.5, -1.5])
    r_rej = torch.tensor([-1.5, -1.5])

    loss_good, diag_good = compute_dpo_loss(p_chosen, p_rej, r_chosen, r_rej, beta=0.1)
    loss_bad, diag_bad = compute_dpo_loss(p_rej, p_chosen, r_chosen, r_rej, beta=0.1)

    assert loss_good.item() < loss_bad.item()
    assert diag_good["dpo_acc"] == 1.0
    assert diag_bad["dpo_acc"] == 0.0

    loss_good.backward()
    assert p_chosen.grad is not None and torch.isfinite(p_chosen.grad).all()
    assert p_rej.grad is not None and torch.isfinite(p_rej.grad).all()
    # Gradient pushes chosen logp up (negative grad) and rejected logp down (positive grad)
    assert (p_chosen.grad < 0).all()
    assert (p_rej.grad > 0).all()


def test_grpo_loss_kl_nonnegative_and_gradients() -> None:
    new_lps = torch.tensor([-1.0, -1.5, -2.0, -2.5], requires_grad=True)
    old_lps = torch.tensor([-1.1, -1.4, -2.1, -2.4])
    ref_lps = torch.tensor([-1.0, -1.5, -2.0, -2.5])
    rewards = torch.tensor([5.0, 3.0, 1.0, 0.5])

    loss, diag = compute_grpo_loss(new_lps, old_lps, ref_lps, rewards, clip_eps=0.2, kl_beta=0.05)
    assert torch.isfinite(loss)
    assert abs(diag["kl"]) < 1e-6  # KL == 0 when new_logps == ref_logps

    # Perturb new_lps away from ref_lps -> k3 KL strictly > 0
    new_lps2 = torch.tensor([-0.5, -1.2, -2.4, -3.0], requires_grad=True)
    loss2, diag2 = compute_grpo_loss(new_lps2, old_lps, ref_lps, rewards, clip_eps=0.2, kl_beta=0.05)
    assert diag2["kl"] > 0.0

    loss2.backward()
    assert new_lps2.grad is not None and torch.isfinite(new_lps2.grad).all()


def _make_mini_posttrain_env():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    num_items = 32
    codes = rng.integers(0, 8, size=(num_items, 3))
    vtypes = ["AD" if i < 6 else "NORMAL" for i in range(num_items)]
    sid_payload, _ = assign_semantic_ids(codes, vtypes, codebook_size=8)
    trie = SemanticIDTrie.from_sid_payload(sid_payload)

    policy = GenRecDecoder(
        vocab_size=sid_payload["vocab_size"],
        d_model=32,
        n_heads=4,
        n_layers=1,
        d_ff=64,
        max_seq_len=96,
    )
    sim = MultiTaskPLEUserSimulator(user_dim=8, item_dim=12, hidden_dim=32, num_experts=2)
    u_feat = rng.normal(0, 1, size=(6, 8)).astype(np.float32)
    i_feat = rng.normal(0, 1, size=(num_items, 12)).astype(np.float32)
    is_ad = np.array([1 if v == "AD" else 0 for v in vtypes], dtype=np.int64)
    sim_cfg = {
        "fatigue_alpha": 0.15,
        "consecutive_ad_penalty": 0.2,
        "utility_weights": {"watch_time": 1.0, "ecpm": 0.8, "hate_penalty": 4.0},
        "guardrails": {"ad_ratio_min": 0.10, "ad_ratio_max": 0.20},
    }
    scorer = SimulatorRewardScorer(sim, u_feat, i_feat, is_ad, sim_cfg, device=torch.device("cpu"))
    histories = {u: [BOS_TOKEN_ID] + sid_payload["items"][str(u + 6)]["token_ids"] for u in range(4)}
    cfg = {
        "genrec": {"top_k": 10, "target_ad_slots": 2, "ad_slot_min": 1, "ad_slot_max": 2},
        "posttrain": {"max_train_users": 4, "dpo_candidates_per_user": 3, "batch_size": 2, "sampling_temperature": 1.2},
    }
    return policy, scorer, trie, sid_payload["items"], histories, cfg


def test_dpo_and_grpo_trainers_update_weights() -> None:
    policy, scorer, trie, sid_items, histories, cfg = _make_mini_posttrain_env()
    w_before = policy.token_emb.weight.detach().clone()
    dpo_trainer = DPOTrainer(policy, scorer, trie, sid_items, histories, torch.device("cpu"), cfg)
    stats_dpo = dpo_trainer.train(PostTrainConfig(algorithm="dpo", kl_beta=0.1, lr=1e-3, epochs=1))
    assert stats_dpo["pair_count"] > 0
    assert not torch.allclose(w_before, policy.token_emb.weight.detach())

    policy2, scorer2, trie2, sid_items2, histories2, cfg2 = _make_mini_posttrain_env()
    w_before2 = policy2.token_emb.weight.detach().clone()
    grpo_trainer = GRPOTrainer(policy2, scorer2, trie2, sid_items2, histories2, torch.device("cpu"), cfg2)
    stats_grpo = grpo_trainer.train(
        PostTrainConfig(algorithm="grpo", kl_beta=0.05, group_size=3, clip_eps=0.2, lr=1e-3, epochs=1)
    )
    assert stats_grpo["num_groups"] > 0
    assert not torch.allclose(w_before2, policy2.token_emb.weight.detach())


def test_batched_logprobs_and_grad_accum_grpo() -> None:
    policy, scorer, trie, sid_items, histories, cfg = _make_mini_posttrain_env()
    cfg["posttrain"]["grad_accum_steps"] = 2

    ctx = histories[0]
    slates = sample_candidate_slates(
        model=policy,
        context_tokens=ctx,
        trie=trie,
        num_candidates=4,
        top_k=10,
        temperature=1.15,
        device=torch.device("cpu"),
    )
    assert len(slates) == 4
    toks_list = [slate_to_token_ids(s, sid_items) for s in slates]

    with torch.no_grad():
        batched = compute_slate_logprobs_batch(policy, ctx, toks_list, torch.device("cpu"))
        singles = torch.stack(
            [compute_slate_logprob(policy, ctx, st, torch.device("cpu")) for st in toks_list]
        )
    assert torch.allclose(batched, singles, atol=1e-5)

    w_before = policy.token_emb.weight.detach().clone()
    trainer = GRPOTrainer(policy, scorer, trie, sid_items, histories, torch.device("cpu"), cfg)
    stats = trainer.train(
        PostTrainConfig(algorithm="grpo", kl_beta=0.05, group_size=4, clip_eps=0.2, lr=1e-3, epochs=1)
    )
    assert stats["num_groups"] > 0
    assert not torch.allclose(w_before, policy.token_emb.weight.detach())
