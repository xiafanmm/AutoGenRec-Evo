"""One-click GPU/CPU throughput & memory profiler comparing legacy vs optimized AutoGenRec-Evo paths."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from eval_locked.user_simulator import MultiTaskPLEUserSimulator
from models.genrec.model import GenRecDecoder
from models.genrec.trie import (
    SemanticIDTrie,
    trie_constrained_mix_decode,
    trie_constrained_mix_decode_batch,
)
from models.rqvae.train_rqvae import AD_TOKEN_ID, BOS_TOKEN_ID, CODE_TOKEN_OFFSET, ORG_TOKEN_ID, PAD_TOKEN_ID
from models.utils import amp_autocast_context, build_adamw, configure_cuda_perf, resolve_device, set_seed
from posttrain.reward import SimulatorRewardScorer, sample_candidate_slates, sample_candidate_slates_batch


def _host_rss_mb() -> float:
    rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # macOS reports bytes; Linux reports KiB
    return rss / (1024.0 * 1024.0) if platform.system() == "Darwin" else rss / 1024.0


def _query_gpu_util_pct() -> float | None:
    if not torch.cuda.is_available():
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=2.0,
        ).strip()
        vals = [float(line.strip()) for line in out.splitlines() if line.strip()]
        return vals[0] if vals else None
    except Exception:
        return None


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def _reset_peak_vram(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _peak_vram_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
    return 0.0


def _build_synthetic_trie(num_items: int = 256, codebook_size: int = 16) -> tuple[SemanticIDTrie, int]:
    trie = SemanticIDTrie()
    c0_off = CODE_TOKEN_OFFSET
    c1_off = c0_off + codebook_size
    c2_off = c1_off + codebook_size
    c3_off = c2_off + codebook_size
    for iid in range(num_items):
        ttype = AD_TOKEN_ID if (iid % 5 == 0) else ORG_TOKEN_ID
        c0 = iid % codebook_size
        c1 = (iid // codebook_size) % codebook_size
        c2 = (iid * 3) % codebook_size
        c3 = iid // (codebook_size * codebook_size)
        trie.insert([ttype, c0_off + c0, c1_off + c1, c2_off + c2, c3_off + c3], iid)
    vocab_size = c3_off + max(4, num_items // (codebook_size * codebook_size) + 2)
    return trie, vocab_size


def bench_sft(
    model_cfg: Dict[str, int],
    vocab_size: int,
    device: torch.device,
    steps: int,
    batch_size: int,
    grad_accum: int,
    optimized: bool,
) -> Dict[str, Any]:
    set_seed(42)
    if optimized:
        configure_cuda_perf(device)
    model = GenRecDecoder(vocab_size=vocab_size, pad_token_id=PAD_TOKEN_ID, **model_cfg).to(device)
    opt = (
        build_adamw(model.parameters(), lr=3e-4, weight_decay=0.01, device=device)
        if optimized
        else torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    )
    seq_len = model_cfg["max_seq_len"] - 1
    inp = torch.randint(3, vocab_size, (batch_size, seq_len), device=device)
    tgt = torch.randint(3, vocab_size, (batch_size, seq_len), device=device)

    _reset_peak_vram(device)
    _sync(device)
    t0 = time.perf_counter()
    loss_acc = torch.zeros((), dtype=torch.float32, device=device)
    gpu_utils: List[float] = []
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=optimized)
        for _ in range(grad_accum):
            ctx = amp_autocast_context(device) if optimized else torch.amp.autocast("cpu", enabled=False)
            with ctx:
                _, loss = model(inp, tgt)
                (loss / grad_accum).backward()
            if optimized:
                loss_acc += loss.detach().float()
            else:
                _ = float(loss.item())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step == max(1, steps // 2):
            u = _query_gpu_util_pct()
            if u is not None:
                gpu_utils.append(u)
    _sync(device)
    elapsed = max(1e-6, time.perf_counter() - t0)
    total_samples = steps * batch_size * grad_accum
    return {
        "steps_per_sec": round(steps / elapsed, 3),
        "samples_per_sec": round(total_samples / elapsed, 1),
        "peak_vram_mb": round(_peak_vram_mb(device), 1),
        "host_ram_mb": round(_host_rss_mb(), 1),
        "gpu_util_pct": round(float(np.mean(gpu_utils)), 1) if gpu_utils else None,
    }


def bench_trie_decode(
    model: GenRecDecoder,
    trie: SemanticIDTrie,
    user_contexts: Dict[int, List[int]],
    device: torch.device,
    optimized: bool,
) -> Dict[str, Any]:
    _reset_peak_vram(device)
    _sync(device)
    t0 = time.perf_counter()
    if optimized:
        _ = trie_constrained_mix_decode_batch(
            model=model,
            user_contexts=user_contexts,
            trie=trie,
            top_k=10,
            beam_size=16,
            device=device,
            prefill_batch_size=64,
        )
    else:
        for _uid, ctx in user_contexts.items():
            _ = trie_constrained_mix_decode(
                model=model,
                context_tokens=ctx,
                trie=trie,
                top_k=10,
                beam_size=16,
                device=device,
            )
    _sync(device)
    elapsed = max(1e-6, time.perf_counter() - t0)
    return {
        "users_per_sec": round(len(user_contexts) / elapsed, 2),
        "elapsed_sec": round(elapsed, 4),
        "peak_vram_mb": round(_peak_vram_mb(device), 1),
        "host_ram_mb": round(_host_rss_mb(), 1),
        "gpu_util_pct": _query_gpu_util_pct(),
    }


def bench_rollout_and_reward(
    model: GenRecDecoder,
    trie: SemanticIDTrie,
    user_contexts: Dict[int, List[int]],
    num_items: int,
    device: torch.device,
    optimized: bool,
) -> Dict[str, Any]:
    rng = np.random.default_rng(42)
    u_feats = rng.standard_normal((max(user_contexts.keys()) + 1, 16)).astype(np.float32)
    i_feats = rng.standard_normal((num_items, 32)).astype(np.float32)
    item_is_ad = np.array([1 if (i % 5 == 0) else 0 for i in range(num_items)], dtype=np.int64)
    sim = MultiTaskPLEUserSimulator(user_dim=16, item_dim=32, hidden_dim=64, num_experts=2).to(device).eval()
    scorer = SimulatorRewardScorer(sim, u_feats, i_feats, item_is_ad, {}, device=device)

    _reset_peak_vram(device)
    _sync(device)
    t0 = time.perf_counter()
    total_slates = 0
    if optimized:
        slates_by_u = sample_candidate_slates_batch(
            model=model,
            user_contexts=user_contexts,
            trie=trie,
            num_candidates=4,
            top_k=10,
            device=device,
            prefill_batch_size=64,
        )
        flat_u, flat_s = [], []
        for uid, slates in slates_by_u.items():
            flat_u.extend([uid] * len(slates))
            flat_s.extend(slates)
        if flat_s:
            _ = scorer.score_slates(flat_u, flat_s)
        total_slates = len(flat_s)
    else:
        for uid, ctx in user_contexts.items():
            slates = sample_candidate_slates(
                model=model, context_tokens=ctx, trie=trie, num_candidates=4, top_k=10, device=device
            )
            for s in slates:
                _ = scorer.score_slates([uid], [s])
            total_slates += len(slates)
    _sync(device)
    elapsed = max(1e-6, time.perf_counter() - t0)
    return {
        "slates_per_sec": round(total_slates / elapsed, 2),
        "elapsed_sec": round(elapsed, 4),
        "peak_vram_mb": round(_peak_vram_mb(device), 1),
        "host_ram_mb": round(_host_rss_mb(), 1),
        "gpu_util_pct": _query_gpu_util_pct(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile legacy vs optimized GPU/CPU throughput.")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--num-users", type=int, default=32)
    parser.add_argument("--scale", type=str, choices=["smoke", "4090"], default="smoke")
    parser.add_argument("--json-out", type=str, default=None)
    args = parser.parse_args()

    device = resolve_device(args.device)
    if args.scale == "4090":
        model_cfg = dict(d_model=384, n_heads=6, n_layers=8, d_ff=1536, max_seq_len=256, dropout=0.1)
        sft_legacy_bs, sft_legacy_ga = 128, 2
        sft_opt_bs, sft_opt_ga = 384, 1
        num_items, codebook = 1024, 32
    else:
        model_cfg = dict(d_model=64, n_heads=4, n_layers=2, d_ff=128, max_seq_len=64, dropout=0.1)
        sft_legacy_bs, sft_legacy_ga = 16, 2
        sft_opt_bs, sft_opt_ga = 32, 1
        num_items, codebook = 256, 16

    trie, vocab_size = _build_synthetic_trie(num_items=num_items, codebook_size=codebook)
    sft_legacy = bench_sft(model_cfg, vocab_size, device, args.steps, sft_legacy_bs, sft_legacy_ga, optimized=False)
    sft_opt = bench_sft(model_cfg, vocab_size, device, args.steps, sft_opt_bs, sft_opt_ga, optimized=True)

    configure_cuda_perf(device)
    model = GenRecDecoder(vocab_size=vocab_size, pad_token_id=PAD_TOKEN_ID, **model_cfg).to(device).eval()
    ctx_len = min(31, model_cfg["max_seq_len"] - 10)
    user_contexts = {
        uid: [BOS_TOKEN_ID] + [CODE_TOKEN_OFFSET + ((uid + j) % codebook) for j in range(ctx_len - 1)]
        for uid in range(args.num_users)
    }

    dec_legacy = bench_trie_decode(model, trie, user_contexts, device, optimized=False)
    dec_opt = bench_trie_decode(model, trie, user_contexts, device, optimized=True)
    rol_legacy = bench_rollout_and_reward(model, trie, user_contexts, num_items, device, optimized=False)
    rol_opt = bench_rollout_and_reward(model, trie, user_contexts, num_items, device, optimized=True)

    summary = {
        "device": str(device),
        "scale": args.scale,
        "sft": {
            "legacy": sft_legacy,
            "optimized": sft_opt,
            "speedup_x": round(sft_opt["samples_per_sec"] / max(1e-6, sft_legacy["samples_per_sec"]), 2),
        },
        "trie_decode": {
            "legacy": dec_legacy,
            "optimized": dec_opt,
            "speedup_x": round(dec_opt["users_per_sec"] / max(1e-6, dec_legacy["users_per_sec"]), 2),
        },
        "rollout_reward": {
            "legacy": rol_legacy,
            "optimized": rol_opt,
            "speedup_x": round(rol_opt["slates_per_sec"] / max(1e-6, rol_legacy["slates_per_sec"]), 2),
        },
    }
    print(json.dumps(summary, indent=2))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
