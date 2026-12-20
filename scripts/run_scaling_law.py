"""Pillar D CLI: Multi-Scale Scaling Law (Data D x Model N x Codebook C) & Cold-Start Analysis."""

from __future__ import annotations

import argparse
import copy
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from data.preprocess import generate_synthetic_smoke
from eval_locked.metrics import compute_offline_metrics
from eval_locked.train_simulator import load_frozen_simulator, train_and_freeze_simulator
from eval_locked.user_simulator import run_simulated_ab
from eval_shift.shifted_simulator import ShiftedRewardScorer, compute_item_exposure_tiers, compute_tiered_metrics
from models.genrec.model import GenRecDecoder
from models.genrec.train_sft import (
    SIDSequenceDataset,
    _build_user_token_histories_with_weights,
    resolve_user_feat_dim,
)
from models.genrec.trie import SemanticIDTrie, trie_constrained_mix_decode_batch
from models.rqvae.train_rqvae import BOS_TOKEN_ID, PAD_TOKEN_ID, train_rqvae_pipeline
from models.utils import (
    amp_autocast_context,
    build_adamw,
    configure_cuda_perf,
    load_config,
    load_json,
    resolve_device,
    save_json,
    set_seed,
)
from posttrain.reward import SimulatorRewardScorer

ZENODO_KUAIRAND_1K_URL = "https://zenodo.org/records/10439422/files/KuaiRand-1K.tar.gz?download=1"

MODEL_SIZE_SPECS: Dict[str, Dict[str, int]] = {
    "small": {"d_model": 256, "n_heads": 4, "n_layers": 4, "d_ff": 832},
    "base": {"d_model": 384, "n_heads": 6, "n_layers": 8, "d_ff": 1536},
    "large": {"d_model": 512, "n_heads": 8, "n_layers": 11, "d_ff": 1920},
}

SMOKE_MODEL_SIZE_SPECS: Dict[str, Dict[str, int]] = {
    "small": {"d_model": 24, "n_heads": 2, "n_layers": 1, "d_ff": 48},
    "base": {"d_model": 48, "n_heads": 4, "n_layers": 2, "d_ff": 96},
    "large": {"d_model": 80, "n_heads": 4, "n_layers": 3, "d_ff": 160},
}

CODEBOOK_SPECS: Dict[str, Dict[str, Any]] = {
    "3l": {"num_layers": 3, "use_sinkhorn": False},
    "4l_sinkhorn": {"num_layers": 4, "use_sinkhorn": True, "sinkhorn_eps": 0.05, "sinkhorn_iters": 3},
}


def probe_zenodo_kuairand_1k(
    url: str = ZENODO_KUAIRAND_1K_URL,
    timeout: float = 10.0,
    skip_network_probe: bool = False,
    allow_1k_download: bool = False,
) -> Dict[str, Any]:
    """HEAD-probe Zenodo KuaiRand-1K URL; cleanly fall back to KuaiRand-Pure 3x3 matrix."""
    if skip_network_probe:
        return {
            "url": url,
            "probed": False,
            "reachable": False,
            "status_code": None,
            "content_length": None,
            "mode": "kuairand_pure_3x3",
            "reason": "skip_network_probe_enabled",
        }
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "AutoGenRec-Evo/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
            code = int(getattr(resp, "status", 200))
            clen = resp.headers.get("Content-Length")
            reachable = 200 <= code < 400
            mode = "kuairand_1k" if (reachable and allow_1k_download) else "kuairand_pure_3x3"
            return {
                "url": url,
                "probed": True,
                "reachable": reachable,
                "status_code": code,
                "content_length": int(clen) if (clen and clen.isdigit()) else None,
                "mode": mode,
                "reason": "ok_download_enabled" if mode == "kuairand_1k" else "reachable_using_controlled_pure_3x3",
            }
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return {
            "url": url,
            "probed": True,
            "reachable": False,
            "status_code": None,
            "content_length": None,
            "mode": "kuairand_pure_3x3",
            "reason": f"probe_failed_fallback: {type(exc).__name__}",
        }


def build_leakfree_train_subset(
    train_df: pd.DataFrame,
    user_features: np.ndarray,
    item_features: np.ndarray,
    frac: float,
) -> Dict[str, Any]:
    """Deterministic chronological prefix subset + leak-free Z-score & cold/tail stats from train_sub ONLY."""
    f = max(0.01, min(1.0, float(frac)))
    ordered = train_df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    n_rows = max(1, int(round(len(ordered) * f)))
    sub_df = ordered.iloc[:n_rows].copy()

    # Recompute Z-score normalization strictly from active users/items in train_sub (zero 100% leakage)
    u_ids = np.unique(sub_df["user_id"].to_numpy(dtype=np.int64))
    i_ids = np.unique(sub_df["item_id"].to_numpy(dtype=np.int64))
    u_mean = user_features[u_ids].mean(axis=0, keepdims=True)
    u_std = np.maximum(user_features[u_ids].std(axis=0, keepdims=True), 1e-6)
    i_mean = item_features[i_ids].mean(axis=0, keepdims=True)
    i_std = np.maximum(item_features[i_ids].std(axis=0, keepdims=True), 1e-6)
    sub_user_features = ((user_features - u_mean) / u_std).astype(np.float32)
    sub_item_features = ((item_features - i_mean) / i_std).astype(np.float32)

    # Cold-User (Bottom 30% activity in train_sub) and Tail-Item (Bottom 40% exposure in train_sub)
    num_users = int(user_features.shape[0])
    u_counts = np.zeros(num_users, dtype=np.int64)
    vc_u = sub_df["user_id"].value_counts()
    for uid, cnt in vc_u.items():
        idx = int(uid)
        if 0 <= idx < num_users:
            u_counts[idx] = int(cnt)
    u_order = np.lexsort((np.arange(num_users, dtype=np.int64), u_counts))
    n_cold = max(1, int(round(0.30 * num_users)))
    cold_users = set(int(x) for x in u_order[:n_cold].tolist())

    item_tiers, tier_summary = compute_item_exposure_tiers(sub_df, int(item_features.shape[0]))
    return {
        "frac": round(f, 4),
        "num_rows": int(len(sub_df)),
        "train_df": sub_df,
        "sub_user_features": sub_user_features,
        "sub_item_features": sub_item_features,
        "cold_users": cold_users,
        "item_tiers": item_tiers,
        "tier_summary": tier_summary,
        "user_feat_mean_l2": round(float(np.linalg.norm(u_mean)), 6),
        "item_feat_mean_l2": round(float(np.linalg.norm(i_mean)), 6),
    }


def _compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot <= 1e-12:
        return 1.0 if ss_res <= 1e-12 else 0.0
    return round(float(1.0 - ss_res / ss_tot), 6)


def fit_power_law_loss(
    n_vals: Sequence[float], d_vals: Sequence[float], loss_vals: Sequence[float], steps: int = 800
) -> Dict[str, Any]:
    """Fit L(N, D) = L_inf + A / N^alpha + B / D^beta via multi-start PyTorch nonlinear least squares."""
    n_np = np.asarray(n_vals, dtype=np.float64)
    d_np = np.asarray(d_vals, dtype=np.float64)
    y_np = np.asarray(loss_vals, dtype=np.float64)
    if len(y_np) < 2:
        return {"L_inf": float(y_np[0]) if len(y_np) else 0.0, "A": 0.0, "alpha": 0.0, "B": 0.0, "beta": 0.0, "r2": 1.0}

    n_scale = max(float(n_np.min()), 1.0)
    d_scale = max(float(d_np.min()), 1.0)
    y_min = float(y_np.min())
    y_span = max(float(np.ptp(y_np)), 1e-6)
    xn = torch.tensor(n_np / n_scale, dtype=torch.float64)
    xd = torch.tensor(d_np / d_scale, dtype=torch.float64)
    yt = torch.tensor((y_np - y_min) / y_span, dtype=torch.float64)

    best_mse = float("inf")
    best_params: Tuple[float, float, float, float, float] = (y_min, 0.0, 0.3, 0.0, 0.3)
    best_pred = np.full_like(y_np, float(y_np.mean()))

    for init_a, init_b in ((0.2, 0.2), (0.4, 0.3), (0.15, 0.5)):
        l_inf = torch.nn.Parameter(torch.tensor(-0.2, dtype=torch.float64))
        log_a = torch.nn.Parameter(torch.tensor(np.log(0.6), dtype=torch.float64))
        log_b = torch.nn.Parameter(torch.tensor(np.log(0.6), dtype=torch.float64))
        log_alpha = torch.nn.Parameter(torch.tensor(np.log(init_a), dtype=torch.float64))
        log_beta = torch.nn.Parameter(torch.tensor(np.log(init_b), dtype=torch.float64))
        opt = torch.optim.Adam([l_inf, log_a, log_b, log_alpha, log_beta], lr=0.05)

        for _ in range(steps):
            opt.zero_grad()
            a_v = torch.exp(log_a)
            b_v = torch.exp(log_b)
            al = torch.clamp(torch.exp(log_alpha), 0.01, 2.5)
            be = torch.clamp(torch.exp(log_beta), 0.01, 2.5)
            pred = l_inf + a_v * (xn ** (-al)) + b_v * (xd ** (-be))
            loss = torch.mean((pred - yt) ** 2)
            loss.backward()
            opt.step()

        with torch.no_grad():
            a_v = float(torch.exp(log_a).item())
            b_v = float(torch.exp(log_b).item())
            al = float(torch.clamp(torch.exp(log_alpha), 0.01, 2.5).item())
            be = float(torch.clamp(torch.exp(log_beta), 0.01, 2.5).item())
            pred_norm = (l_inf + a_v * (xn ** (-al)) + b_v * (xd ** (-be))).numpy()
            pred_np = y_min + y_span * pred_norm
            mse = float(np.mean((pred_np - y_np) ** 2))
            if mse < best_mse:
                best_mse = mse
                raw_l_inf = y_min + y_span * float(l_inf.item())
                raw_a = y_span * a_v * (n_scale ** al)
                raw_b = y_span * b_v * (d_scale ** be)
                best_params = (raw_l_inf, raw_a, al, raw_b, be)
                best_pred = pred_np

    return {
        "L_inf": round(best_params[0], 6),
        "A": round(best_params[1], 6),
        "alpha": round(best_params[2], 6),
        "B": round(best_params[3], 6),
        "beta": round(best_params[4], 6),
        "r2": _compute_r2(y_np, best_pred),
        "predictions": [round(float(x), 6) for x in best_pred.tolist()],
    }


def fit_power_law_utility(
    n_vals: Sequence[float], d_vals: Sequence[float], util_vals: Sequence[float], steps: int = 800
) -> Dict[str, Any]:
    """Fit U(N, D) = U_max - c_N / N^alpha_u - c_D / D^beta_u via sign-flipped power-law fit."""
    neg_fit = fit_power_law_loss(n_vals, d_vals, [-float(u) for u in util_vals], steps=steps)
    return {
        "U_max": round(-float(neg_fit["L_inf"]), 6),
        "c_n": neg_fit["A"],
        "alpha_u": neg_fit["alpha"],
        "c_d": neg_fit["B"],
        "beta_u": neg_fit["beta"],
        "r2": neg_fit["r2"],
        "predictions": [round(-float(x), 6) for x in neg_fit.get("predictions", [])],
    }


def _resolve_batch_accum(model_size: str, gcfg: Dict[str, Any], device: torch.device, smoke: bool) -> Tuple[int, int]:
    if smoke:
        return int(gcfg.get("batch_size", 16)), 1
    bs = int(gcfg.get("batch_size", 128))
    acc = int(gcfg.get("grad_accum_steps", 1))
    if model_size == "large" and device.type == "cuda":
        total_vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 3)
        if total_vram_gb <= 26.0:
            return min(bs, 64), max(acc, 8)
        return min(bs, 128), max(acc, 4)
    return bs, acc


def _eval_ce_loss(
    model: GenRecDecoder, loader: DataLoader, device: torch.device, use_uf: bool
) -> float:
    model.eval()
    tot, nb = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            inp, tgt = batch[0].to(device), batch[1].to(device)
            uf = batch[2].to(device) if (use_uf and len(batch) >= 3) else None
            with amp_autocast_context(device):
                _, loss = model(inp, targets=tgt, user_features=uf)
            if loss is not None and torch.isfinite(loss):
                tot += float(loss.item())
                nb += 1
    return tot / max(1, nb)


def _train_and_eval_cell(
    cfg: Dict[str, Any],
    sub_bundle: Dict[str, Any],
    model_size: str,
    model_spec: Dict[str, int],
    codebook_name: str,
    sid_payload: Dict[str, Any],
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    rand_df: pd.DataFrame,
    raw_user_features: np.ndarray,
    raw_item_features: np.ndarray,
    item_is_ad: np.ndarray,
    simulator: Any,
    eval_users: Sequence[int],
    device: torch.device,
    smoke: bool,
) -> Dict[str, Any]:
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    gcfg = cfg["genrec"]
    tokens_per_item = int(sid_payload["tokens_per_item"])
    vocab_size = int(sid_payload["vocab_size"])
    trie = SemanticIDTrie.from_sid_payload(sid_payload)
    max_hist = int(cfg["data"].get("max_history_len", 16))
    max_seq = int(gcfg.get("max_seq_len", 128))
    sampling_mode = str(gcfg.get("sft_sampling_mode", "click_only"))

    tr_hist, tr_w = _build_user_token_histories_with_weights(
        sub_bundle["train_df"], sid_payload["items"], max_history_items=max_hist, sampling_mode=sampling_mode
    )
    va_hist, _ = _build_user_token_histories_with_weights(
        val_df, sid_payload["items"], max_history_items=max_hist, sampling_mode="click_only"
    )
    te_hist, _ = _build_user_token_histories_with_weights(
        test_df, sid_payload["items"], max_history_items=max_hist, sampling_mode="click_only"
    )

    sub_uf = sub_bundle["sub_user_features"]
    uf_dim = resolve_user_feat_dim(gcfg, sub_uf)
    use_uf = uf_dim > 0
    tr_uids = sorted(tr_hist.keys())
    va_uids = sorted(va_hist.keys())
    te_uids = sorted(te_hist.keys())

    tr_ds = SIDSequenceDataset(
        [tr_hist[u] for u in tr_uids], max_seq_len=max_seq, tokens_per_item=tokens_per_item,
        window_stride_items=int(gcfg.get("window_stride_items", 2)),
        user_features_list=[sub_uf[u, :uf_dim] for u in tr_uids] if use_uf else None,
        sample_weights=[tr_w[u] for u in tr_uids], return_aux=use_uf,
    )
    va_ds = SIDSequenceDataset(
        [va_hist[u] for u in va_uids], max_seq_len=max_seq, tokens_per_item=tokens_per_item,
        window_stride_items=max(2, int(gcfg.get("window_stride_items", 2))),
        user_features_list=[sub_uf[u, :uf_dim] for u in va_uids] if use_uf else None,
        return_aux=use_uf,
    )
    te_ds = SIDSequenceDataset(
        [te_hist[u] for u in te_uids], max_seq_len=max_seq, tokens_per_item=tokens_per_item,
        window_stride_items=max(2, int(gcfg.get("window_stride_items", 2))),
        user_features_list=[sub_uf[u, :uf_dim] for u in te_uids] if use_uf else None,
        return_aux=use_uf,
    )

    bs, grad_accum = _resolve_batch_accum(model_size, gcfg, device, smoke)
    tr_loader = DataLoader(tr_ds, batch_size=bs, shuffle=True)
    va_loader = DataLoader(va_ds, batch_size=max(bs, 32), shuffle=False)
    te_loader = DataLoader(te_ds, batch_size=max(bs, 32), shuffle=False)

    model = GenRecDecoder(
        vocab_size=vocab_size, d_model=model_spec["d_model"], n_heads=model_spec["n_heads"],
        n_layers=model_spec["n_layers"], d_ff=model_spec["d_ff"], max_seq_len=max_seq,
        dropout=float(gcfg.get("dropout", 0.1)), pad_token_id=PAD_TOKEN_ID, user_feat_dim=uf_dim,
    ).to(device)
    opt = build_adamw(model.parameters(), lr=float(gcfg.get("lr", 1e-3)), weight_decay=0.01, device=device)

    epochs = 2 if smoke else int(gcfg.get("epochs", 5))
    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    for _ in range(max(1, epochs)):
        model.train()
        opt.zero_grad(set_to_none=True)
        for step_i, batch in enumerate(tr_loader, start=1):
            inp, tgt = batch[0].to(device), batch[1].to(device)
            uf = batch[2].to(device) if (use_uf and len(batch) >= 3) else None
            sw = batch[3].to(device) if (use_uf and len(batch) >= 4) else None
            with amp_autocast_context(device):
                _, loss = model(inp, targets=tgt, user_features=uf, sample_weights=sw)
            assert loss is not None
            (loss / grad_accum).backward()
            if step_i % grad_accum == 0 or step_i == len(tr_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
        v_loss = _eval_ce_loss(model, va_loader, device, use_uf) if len(va_ds) > 0 else 0.0
        if v_loss < best_val:
            best_val = v_loss
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    test_ce = _eval_ce_loss(model, te_loader, device, use_uf) if len(te_ds) > 0 else best_val

    top_k = int(gcfg.get("top_k", 10))
    eval_ctxs = {uid: tr_hist.get(uid, [BOS_TOKEN_ID]) for uid in eval_users}
    recs = trie_constrained_mix_decode_batch(
        model=model, user_contexts=eval_ctxs, trie=trie, top_k=top_k,
        beam_size=int(gcfg.get("beam_size", 16)), tokens_per_item=tokens_per_item,
        temperature=float(gcfg.get("temperature", 1.0)), target_ad_slots=int(gcfg.get("target_ad_slots", 2)),
        ad_slot_min=int(gcfg.get("ad_slot_min", 1)), ad_slot_max=int(gcfg.get("ad_slot_max", 2)),
        device=device, prefill_batch_size=int(gcfg.get("eval_batch_size", 32)),
        ad_slot_strategy=str(gcfg.get("ad_slot_strategy", "fatigue_aware")),
        user_features=sub_uf[:, :uf_dim] if use_uf else None,
    )
    off = compute_offline_metrics(recs, test_df=test_df, rand_df=rand_df, k=top_k)
    sim_ab = run_simulated_ab(
        simulator=simulator, recommendations=recs, user_features=raw_user_features,
        item_features=raw_item_features, item_is_ad=item_is_ad, sim_cfg=cfg["simulator"],
        device=device, baseline_hate_rate=None, seed=seed,
    )

    # Cold-User (Bottom 30% train_sub) vs Warm-User + Tail-Item (Bottom 40% train_sub) stratification
    cold_set = sub_bundle["cold_users"]
    cold_recs = {u: sl for u, sl in recs.items() if u in cold_set}
    warm_recs = {u: sl for u, sl in recs.items() if u not in cold_set}
    cold_off = compute_offline_metrics(cold_recs, test_df=test_df, rand_df=None, k=top_k) if cold_recs else {"ndcg_at_10": 0.0}
    warm_off = compute_offline_metrics(warm_recs, test_df=test_df, rand_df=None, k=top_k) if warm_recs else {"ndcg_at_10": 0.0}
    cold_util = (
        run_simulated_ab(
            simulator, cold_recs, raw_user_features, raw_item_features, item_is_ad, cfg["simulator"], device, seed=seed
        )["simulated_ab"]["composite_utility"]
        if cold_recs
        else 0.0
    )
    warm_util = (
        run_simulated_ab(
            simulator, warm_recs, raw_user_features, raw_item_features, item_is_ad, cfg["simulator"], device, seed=seed
        )["simulated_ab"]["composite_utility"]
        if warm_recs
        else 0.0
    )

    uids_s = sorted(recs.keys())
    slates_s = [recs[u] for u in uids_s]
    scorer = ShiftedRewardScorer(
        simulator=simulator, user_features=raw_user_features, item_features=raw_item_features,
        item_is_ad=item_is_ad, sim_cfg=cfg["simulator"], scenario="none",
        reward_weights={**cfg["simulator"].get("utility_weights", {}), "ad_ratio_penalty": 0.0},
        device=device,
    )
    det = scorer.score_slates_detailed(uids_s, slates_s)
    tiered = compute_tiered_metrics(slates_s, det["item_util"], det["eff_play"], det["eff_hate"], sub_bundle["item_tiers"])

    return {
        "data_frac": sub_bundle["frac"],
        "data_rows": sub_bundle["num_rows"],
        "model_size": model_size,
        "num_params": int(model.count_parameters()),
        "codebook": codebook_name,
        "tokens_per_item": tokens_per_item,
        "best_val_ce": round(float(best_val), 6),
        "test_ce_loss": round(float(test_ce), 6),
        "offline": {k: round(float(v), 6) for k, v in off.items()},
        "utility": float(sim_ab["simulated_ab"]["composite_utility"]),
        "watch_time": float(sim_ab["simulated_ab"]["sim_watch_time"]),
        "ecpm": float(sim_ab["simulated_ab"]["sim_ecpm"]),
        "hate_rate": float(sim_ab["simulated_ab"]["hate_rate"]),
        "ad_ratio": float(sim_ab["simulated_ab"]["ad_ratio"]),
        "guardrails_passed": bool(sim_ab["guardrails"]["all_passed"]),
        "cold_user_ndcg10": round(float(cold_off["ndcg_at_10"]), 6),
        "warm_user_ndcg10": round(float(warm_off["ndcg_at_10"]), 6),
        "cold_user_utility": round(float(cold_util), 6),
        "warm_user_utility": round(float(warm_util), 6),
        "tail_cov_at_10": float(tiered["tail_coverage_at_k"]),
        "tail_mean_utility": float(tiered["tail"]["mean_utility"]),
        "sub_stats_fingerprint": {
            "user_feat_mean_l2": sub_bundle["user_feat_mean_l2"],
            "item_feat_mean_l2": sub_bundle["item_feat_mean_l2"],
        },
    }


def _build_default_smoke_cfg(root: Path) -> Dict[str, Any]:
    return {
        "seed": 42,
        "device": "cpu",
        "paths": {
            "data_dir": str(root / "data"),
            "rqvae_dir": str(root / "rqvae"),
            "simulator_dir": str(root / "simulator"),
            "scaling_dir": str(root / "scaling"),
        },
        "data": {
            "synthetic_smoke": True, "num_users": 64, "num_items": 96, "ad_ratio": 0.20,
            "num_interactions": 1800, "num_rand_interactions": 450, "item_feature_dim": 24, "max_history_len": 16,
        },
        "rqvae": {
            "input_dim": 24, "hidden_dim": 32, "latent_dim": 16, "num_layers": 4, "codebook_size": 8,
            "commitment_cost": 0.25, "use_sinkhorn": True, "batch_size": 32, "epochs": 5, "lr": 2e-3, "kmeans_init": True,
        },
        "simulator": {
            "hidden_dim": 32, "num_experts": 2, "dropout": 0.1, "batch_size": 64, "epochs": 3, "lr": 2e-3,
            "fatigue_alpha": 0.15, "consecutive_ad_penalty": 0.20,
            "utility_weights": {"watch_time": 1.0, "ecpm": 0.8, "hate_penalty": 4.0},
            "guardrails": {"ad_ratio_min": 0.10, "ad_ratio_max": 0.20, "max_hate_rate_delta": 0.0},
            "bootstrap_samples": 20,
        },
        "genrec": {
            "max_seq_len": 128, "batch_size": 16, "epochs": 2, "lr": 1e-3, "dropout": 0.1,
            "top_k": 10, "beam_size": 12, "temperature": 1.0, "window_stride_items": 4, "eval_batch_size": 16,
            "target_ad_slots": 2, "ad_slot_min": 1, "ad_slot_max": 2, "ad_slot_strategy": "fatigue_aware",
            "max_eval_users": 24, "use_user_features": True,
        },
    }


def run_scaling_law_benchmark(
    cfg: Dict[str, Any],
    data_fracs: Sequence[float] = (0.10, 0.33, 1.00),
    model_sizes: Sequence[str] = ("small", "base", "large"),
    codebooks: Sequence[str] = ("3l", "4l_sinkhorn"),
    skip_network_probe: bool = False,
    allow_1k_download: bool = False,
    smoke: bool = False,
) -> Dict[str, Any]:
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    device = resolve_device(cfg.get("device", "auto"))
    configure_cuda_perf(device)

    probe_res = probe_zenodo_kuairand_1k(
        skip_network_probe=skip_network_probe, allow_1k_download=allow_1k_download
    )

    data_dir = Path(cfg["paths"]["data_dir"])
    sim_dir = Path(cfg["paths"]["simulator_dir"])
    scaling_dir = Path(cfg["paths"].get("scaling_dir", Path(cfg["paths"]["data_dir"]).parent / "scaling_law"))
    scaling_dir.mkdir(parents=True, exist_ok=True)

    if smoke:
        if not (data_dir / "train_interactions.csv").exists():
            generate_synthetic_smoke(cfg, data_dir)
        if not (sim_dir / "user_simulator.pt").exists():
            train_and_freeze_simulator(cfg)

    train_df = pd.read_csv(data_dir / "train_interactions.csv")
    val_df = pd.read_csv(data_dir / "val_interactions.csv")
    test_df = pd.read_csv(data_dir / "test_interactions.csv")
    rand_ope = data_dir / "rand_ope_interactions.csv"
    rand_df = pd.read_csv(rand_ope) if rand_ope.exists() else pd.read_csv(data_dir / "rand_eval_interactions.csv")
    items_df = pd.read_csv(data_dir / "items.csv")
    user_features = np.load(data_dir / "user_features.npy")
    item_features = np.load(data_dir / "item_features.npy")
    item_is_ad = items_df["is_ad"].to_numpy(dtype=np.int64)
    simulator = load_frozen_simulator(sim_dir / "user_simulator.pt", device=device)

    eval_users = sorted(
        set(test_df["user_id"].unique().tolist()).union(set(rand_df["user_id"].unique().tolist()))
    )[: int(cfg["genrec"].get("max_eval_users", 64))]

    # Train/load requested codebooks (3l & 4l_sinkhorn)
    cb_payloads: Dict[str, Dict[str, Any]] = {}
    cb_stats: Dict[str, Dict[str, Any]] = {}
    for cb in codebooks:
        if cb not in CODEBOOK_SPECS:
            raise ValueError(f"Unsupported codebook={cb!r}; expected one of {tuple(CODEBOOK_SPECS)}")
        cb_dir = scaling_dir / f"rqvae_{cb}"
        sid_p = cb_dir / "semantic_ids.json"
        if not sid_p.exists():
            cb_cfg = copy.deepcopy(cfg)
            cb_cfg["paths"]["rqvae_dir"] = str(cb_dir)
            cb_cfg["rqvae"].update(CODEBOOK_SPECS[cb])
            cb_cfg["rqvae"]["input_dim"] = int(item_features.shape[1])
            stats = train_rqvae_pipeline(cb_cfg)
            cb_stats[cb] = stats
        else:
            st_p = cb_dir / "rqvae_stats.json"
            cb_stats[cb] = load_json(st_p) if st_p.exists() else {}
        cb_payloads[cb] = load_json(sid_p)

    primary_cb = "4l_sinkhorn" if "4l_sinkhorn" in cb_payloads else list(cb_payloads.keys())[0]
    size_table = SMOKE_MODEL_SIZE_SPECS if smoke else MODEL_SIZE_SPECS

    # Precompute leak-free train subsets once per data fraction
    subsets = {
        float(f): build_leakfree_train_subset(train_df, user_features, item_features, float(f))
        for f in data_fracs
    }

    matrix_results: List[Dict[str, Any]] = []
    for f in data_fracs:
        sub_b = subsets[float(f)]
        for ms in model_sizes:
            if ms not in size_table:
                raise ValueError(f"Unknown model size {ms!r}; expected one of {tuple(size_table)}")
            cell = _train_and_eval_cell(
                cfg=cfg, sub_bundle=sub_b, model_size=ms, model_spec=size_table[ms],
                codebook_name=primary_cb, sid_payload=cb_payloads[primary_cb],
                val_df=val_df, test_df=test_df, rand_df=rand_df,
                raw_user_features=user_features, raw_item_features=item_features,
                item_is_ad=item_is_ad, simulator=simulator, eval_users=eval_users,
                device=device, smoke=smoke,
            )
            matrix_results.append(cell)

    # Codebook granularity comparison at max data_frac across all model sizes
    max_f = max(float(f) for f in data_fracs)
    codebook_results: List[Dict[str, Any]] = [r for r in matrix_results if r["data_frac"] == round(max_f, 4)]
    for cb in codebooks:
        if cb == primary_cb:
            continue
        for ms in model_sizes:
            cell = _train_and_eval_cell(
                cfg=cfg, sub_bundle=subsets[max_f], model_size=ms, model_spec=size_table[ms],
                codebook_name=cb, sid_payload=cb_payloads[cb],
                val_df=val_df, test_df=test_df, rand_df=rand_df,
                raw_user_features=user_features, raw_item_features=item_features,
                item_is_ad=item_is_ad, simulator=simulator, eval_users=eval_users,
                device=device, smoke=smoke,
            )
            codebook_results.append(cell)

    n_vals = [float(r["num_params"]) for r in matrix_results]
    d_vals = [float(r["data_rows"]) for r in matrix_results]
    loss_vals = [float(r["test_ce_loss"]) for r in matrix_results]
    util_vals = [float(r["utility"]) for r in matrix_results]
    loss_fit = fit_power_law_loss(n_vals, d_vals, loss_vals)
    util_fit = fit_power_law_utility(n_vals, d_vals, util_vals)

    return {
        "pillar": "D_MultiScale_Scaling_Law",
        "smoke": bool(smoke),
        "zenodo_probe": probe_res,
        "primary_codebook": primary_cb,
        "codebook_stats": cb_stats,
        "data_fracs": [float(f) for f in data_fracs],
        "model_sizes": list(model_sizes),
        "power_law_loss": loss_fit,
        "power_law_utility": util_fit,
        "matrix_results": matrix_results,
        "codebook_comparison": codebook_results,
    }


def format_scaling_markdown(report: Dict[str, Any]) -> str:
    lf = report["power_law_loss"]
    uf = report["power_law_utility"]
    pr = report["zenodo_probe"]
    lines = [
        "# Pillar D — Multi-Scale Scaling Law (D x N x C) Report",
        "",
        f"- **Zenodo Probe**: mode=`{pr['mode']}`, reachable=`{pr['reachable']}`, reason=`{pr['reason']}`",
        f"- **Primary Codebook**: `{report['primary_codebook']}`",
        f"- **Loss Power-Law $L(N,D)$**: `R^2 = {lf['r2']:.4f}` (`L_inf={lf['L_inf']:.4f}, alpha={lf['alpha']:.4f}, beta={lf['beta']:.4f}`)",
        f"- **Utility Power-Law $U(N,D)$**: `R^2 = {uf['r2']:.4f}` (`U_max={uf['U_max']:.4f}, alpha_u={uf['alpha_u']:.4f}, beta_u={uf['beta_u']:.4f}`)",
        "",
        "## Data Fraction (D) x Model Size (N) Scaling Matrix",
        "",
        "| D Frac | D Rows | Model | Params | Codebook | Test CE | Utility | NDCG@10 | Cold NDCG | Cold Util | TailCov@10 |",
        "|---:|---:|:---|---:|:---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["matrix_results"]:
        lines.append(
            f"| {r['data_frac']:.2f} | {r['data_rows']:,} | `{r['model_size']}` | {r['num_params']:,} | "
            f"`{r['codebook']}` | {r['test_ce_loss']:.4f} | {r['utility']:.4f} | {r['offline']['ndcg_at_10']:.4f} | "
            f"{r['cold_user_ndcg10']:.4f} | {r['cold_user_utility']:.4f} | {r['tail_cov_at_10']:.4f} |"
        )
    if report.get("codebook_comparison"):
        lines.extend(
            [
                "",
                "## Codebook Granularity Comparison (3-level vs 4-level Sinkhorn)",
                "",
                "| Codebook | Model | Params | Test CE | Utility | Cold Util | TailCov@10 |",
                "|:---|:---|---:|---:|---:|---:|---:|",
            ]
        )
        for r in report["codebook_comparison"]:
            lines.append(
                f"| `{r['codebook']}` | `{r['model_size']}` | {r['num_params']:,} | {r['test_ce_loss']:.4f} | "
                f"{r['utility']:.4f} | {r['cold_user_utility']:.4f} | {r['tail_cov_at_10']:.4f} |"
            )
    lines.append("")
    return "\n".join(lines)


def _resolve_output_paths(output_arg: str) -> Tuple[Path, Path]:
    p = Path(output_arg)
    if p.suffix == ".json":
        return p, p.with_suffix(".md")
    if p.suffix == ".md":
        return p.with_suffix(".json"), p
    return Path(f"{output_arg}.json"), Path(f"{output_arg}.md")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Pillar D Multi-Scale Scaling Law (D x N x C).")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--data-fracs", type=str, default=None)
    parser.add_argument("--model-sizes", type=str, default=None)
    parser.add_argument("--codebooks", type=str, default="3l,4l_sinkhorn")
    parser.add_argument("--skip-network-probe", action="store_true")
    parser.add_argument("--allow-1k-download", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=str, default="reports/v10_scaling_law")
    args = parser.parse_args()

    default_fracs = "0.25,1.00" if args.smoke else "0.10,0.33,1.00"
    default_sizes = "small,base" if args.smoke else "small,base,large"
    data_fracs = [float(x.strip()) for x in (args.data_fracs or default_fracs).split(",") if x.strip()]
    model_sizes = [x.strip() for x in (args.model_sizes or default_sizes).split(",") if x.strip()]
    codebooks = [x.strip() for x in args.codebooks.split(",") if x.strip()]

    if args.smoke and args.config is None:
        with tempfile.TemporaryDirectory(prefix="v10_scale_smoke_") as tmp:
            cfg = _build_default_smoke_cfg(Path(tmp))
            report = run_scaling_law_benchmark(
                cfg=cfg, data_fracs=data_fracs, model_sizes=model_sizes, codebooks=codebooks,
                skip_network_probe=True if args.smoke else args.skip_network_probe,
                allow_1k_download=args.allow_1k_download, smoke=True,
            )
    else:
        cfg = load_config(args.config or "configs/p0_smoke.yaml")
        report = run_scaling_law_benchmark(
            cfg=cfg, data_fracs=data_fracs, model_sizes=model_sizes, codebooks=codebooks,
            skip_network_probe=args.skip_network_probe, allow_1k_download=args.allow_1k_download,
            smoke=args.smoke,
        )

    json_path, md_path = _resolve_output_paths(args.output)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    save_json(report, json_path)
    md_path.write_text(format_scaling_markdown(report), encoding="utf-8")
    print(
        f"[v10_scaling_law] mode={report['zenodo_probe']['mode']} cells={len(report['matrix_results'])} | "
        f"Loss R^2={report['power_law_loss']['r2']:.4f}, Util R^2={report['power_law_utility']['r2']:.4f} -> {json_path}"
    )


if __name__ == "__main__":
    main()
