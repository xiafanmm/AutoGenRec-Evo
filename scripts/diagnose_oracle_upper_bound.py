"""Step 0: Frozen Simulator Oracle Upper-Bound Diagnosis (zero modification to eval_locked/)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment

from eval_locked.train_simulator import load_frozen_simulator
from eval_locked.user_simulator import MultiTaskPLEUserSimulator, run_simulated_ab
from models.genrec.model import GenRecDecoder
from models.genrec.train_sft import _build_user_token_histories, resolve_user_feat_dim
from models.genrec.trie import SemanticIDTrie, _decode_branch_cached
from models.rqvae.train_rqvae import AD_TOKEN_ID, BOS_TOKEN_ID, ORG_TOKEN_ID, PAD_TOKEN_ID
from models.utils import amp_autocast_context, load_config, load_json, resolve_device, save_json, set_seed

DEFAULT_BASELINE_UTILITY = 28.3981
DEFAULT_CANDIDATE_LAYOUTS: Tuple[Tuple[int, ...], ...] = (
    (3, 6),
    (5, 8),
    (6, 9),
    (7, 9),
    (8,),
)


def _layout_context(layout: Sequence[int], top_k: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return per-slot (is_ad, ads_so_far, ad_density, prev_ad) for a fixed ad layout."""
    ad_set = set(int(p) for p in layout)
    is_ad = np.zeros(top_k, dtype=np.float32)
    ads_so_far = np.zeros(top_k, dtype=np.float32)
    ad_density = np.zeros(top_k, dtype=np.float32)
    prev_ad = np.zeros(top_k, dtype=np.float32)
    cnt, prev = 0, 0
    for pos in range(top_k):
        a = 1 if pos in ad_set else 0
        is_ad[pos] = float(a)
        ads_so_far[pos] = float(cnt)
        ad_density[pos] = float(cnt) / float(max(1, pos))
        prev_ad[pos] = float(prev)
        cnt += a
        prev = a
    return is_ad, ads_so_far, ad_density, prev_ad


@torch.no_grad()
def _screen_catalog_candidates(
    simulator: MultiTaskPLEUserSimulator,
    user_ids: Sequence[int],
    user_features: np.ndarray,
    item_features: np.ndarray,
    item_is_ad: np.ndarray,
    sim_cfg: Dict[str, Any],
    device: torch.device,
    top_org: int = 32,
    top_ad: int = 16,
    batch_size: int = 16384,
) -> Tuple[np.ndarray, np.ndarray]:
    """Single-pass chunked AMP forward over U x I to shortlist top organic/ad candidates per user."""
    simulator.eval()
    u_weights = sim_cfg.get("utility_weights", {})
    w_watch = float(u_weights.get("watch_time", 1.0))
    w_ecpm = float(u_weights.get("ecpm", 0.8))
    w_hate = float(u_weights.get("hate_penalty", 4.0))

    org_ids = np.where(item_is_ad == 0)[0]
    ad_ids = np.where(item_is_ad == 1)[0]
    n_items = len(item_is_ad)
    k_org = min(top_org, len(org_ids))
    k_ad = min(top_ad, len(ad_ids))

    ctx_all = np.zeros((n_items, 4), dtype=np.float32)
    ctx_all[:, 0] = item_is_ad.astype(np.float32)
    ctx_all[:, 1] = 0.5
    item_plus_ctx = np.concatenate([item_features.astype(np.float32), ctx_all], axis=1)
    item_ad_f = item_is_ad.astype(np.float32)

    short_org = np.zeros((len(user_ids), k_org), dtype=np.int64)
    short_ad = np.zeros((len(user_ids), k_ad), dtype=np.int64)

    users_per_chunk = max(1, batch_size // max(1, n_items))
    for u_start in range(0, len(user_ids), users_per_chunk):
        u_chunk = user_ids[u_start : u_start + users_per_chunk]
        u_len = len(u_chunk)
        u_mat = np.repeat(user_features[u_chunk].astype(np.float32), n_items, axis=0)
        i_mat = np.tile(item_plus_ctx, (u_len, 1))
        x_np = np.concatenate([u_mat, i_mat], axis=1)
        ad_np = np.tile(item_ad_f, u_len)

        scores = np.empty(len(x_np), dtype=np.float32)
        for s in range(0, len(x_np), batch_size):
            e = min(s + batch_size, len(x_np))
            x_t = torch.from_numpy(x_np[s:e]).to(device)
            a_t = torch.from_numpy(ad_np[s:e]).to(device)
            with amp_autocast_context(device):
                p = simulator(x_t, a_t)
            play = p["play_time"].float().cpu().numpy()
            click = p["click_prob"].float().cpu().numpy()
            hate = p["hate_prob"].float().cpu().numpy()
            ecpm = p["ecpm_proxy"].float().cpu().numpy()
            scores[s:e] = w_watch * (play / 10.0) + w_ecpm * (ecpm * click * ad_np[s:e]) - w_hate * hate

        scores = scores.reshape(u_len, n_items)
        for local_i in range(u_len):
            row = scores[local_i]
            if k_org > 0:
                o_s = row[org_ids]
                idx = np.argpartition(o_s, -k_org)[-k_org:]
                idx = idx[np.argsort(o_s[idx])[::-1]]
                short_org[u_start + local_i] = org_ids[idx]
            if k_ad > 0:
                a_s = row[ad_ids]
                idx = np.argpartition(a_s, -k_ad)[-k_ad:]
                idx = idx[np.argsort(a_s[idx])[::-1]]
                short_ad[u_start + local_i] = ad_ids[idx]
    return short_org, short_ad


@torch.no_grad()
def _solve_layout_recommendations(
    simulator: MultiTaskPLEUserSimulator,
    user_ids: Sequence[int],
    org_pools: Sequence[Sequence[int]],
    ad_pools: Sequence[Sequence[int]],
    layout: Sequence[int],
    top_k: int,
    user_features: np.ndarray,
    item_features: np.ndarray,
    sim_cfg: Dict[str, Any],
    device: torch.device,
    baseline_hate_rate: Optional[float] = None,
    batch_size: int = 16384,
) -> Tuple[Dict[int, List[int]], bool]:
    """Exact slot-conditioned optimal assignment for a fixed layout with optional hate budget."""
    simulator.eval()
    alpha = float(sim_cfg.get("fatigue_alpha", 0.15))
    consec_pen = float(sim_cfg.get("consecutive_ad_penalty", 0.20))
    uw = sim_cfg.get("utility_weights", {})
    w_watch, w_ecpm, w_hate = (
        float(uw.get("watch_time", 1.0)),
        float(uw.get("ecpm", 0.8)),
        float(uw.get("hate_penalty", 4.0)),
    )
    is_ad_slot, ads_so_far, ad_density, prev_ad = _layout_context(layout, top_k)
    org_slots = [p for p in range(top_k) if is_ad_slot[p] < 0.5]
    ad_slots = [p for p in range(top_k) if is_ad_slot[p] >= 0.5]

    rows_x: List[np.ndarray] = []
    rows_ad: List[float] = []
    meta: List[Tuple[int, int, int]] = []  # (u_idx, slot, pool_idx)

    for u_idx, uid in enumerate(user_ids):
        uf = user_features[uid].astype(np.float32)
        for s_idx, pos in enumerate(org_slots):
            ctx = np.array([0.0, pos / max(1, top_k - 1), ad_density[pos], prev_ad[pos]], dtype=np.float32)
            for p_idx, iid in enumerate(org_pools[u_idx]):
                rows_x.append(np.concatenate([uf, item_features[iid].astype(np.float32), ctx]))
                rows_ad.append(0.0)
                meta.append((u_idx, pos, p_idx))
        for s_idx, pos in enumerate(ad_slots):
            ctx = np.array([1.0, pos / max(1, top_k - 1), ad_density[pos], prev_ad[pos]], dtype=np.float32)
            for p_idx, iid in enumerate(ad_pools[u_idx]):
                rows_x.append(np.concatenate([uf, item_features[iid].astype(np.float32), ctx]))
                rows_ad.append(1.0)
                meta.append((u_idx, pos, p_idx))

    x_np = np.asarray(rows_x, dtype=np.float32)
    ad_np = np.asarray(rows_ad, dtype=np.float32)
    n_rows = len(x_np)
    eff_util = np.empty(n_rows, dtype=np.float32)
    eff_hate = np.empty(n_rows, dtype=np.float32)

    for s in range(0, n_rows, batch_size):
        e = min(s + batch_size, n_rows)
        with amp_autocast_context(device):
            p = simulator(torch.from_numpy(x_np[s:e]).to(device), torch.from_numpy(ad_np[s:e]).to(device))
        play = p["play_time"].float().cpu().numpy()
        click = p["click_prob"].float().cpu().numpy()
        hate = p["hate_prob"].float().cpu().numpy()
        ecpm = p["ecpm_proxy"].float().cpu().numpy()
        pos_arr = np.array([meta[i][1] for i in range(s, e)], dtype=np.int64)
        a_arr = ad_np[s:e]
        consec = ((a_arr > 0.5) & (prev_ad[pos_arr] > 0.5)).astype(np.float32)
        fat = np.exp(-alpha * ads_so_far[pos_arr] - consec_pen * consec)
        ec = np.clip(click * fat, 0.0, 1.0)
        eh = np.clip(hate + 0.08 * ad_density[pos_arr] * a_arr + 0.12 * consec, 0.0, 1.0)
        eff_util[s:e] = w_watch * (play * fat / 10.0) + w_ecpm * (ecpm * ec * a_arr) - w_hate * (eh * (10.0 / top_k))
        eff_hate[s:e] = eh

    # Organize per-user (slot_list, pool_len) matrices
    n_u = len(user_ids)
    org_slot_map = {pos: i for i, pos in enumerate(org_slots)}
    ad_slot_map = {pos: i for i, pos in enumerate(ad_slots)}
    u_org_u = [np.zeros((len(org_slots), len(org_pools[u])), dtype=np.float64) for u in range(n_u)]
    u_org_h = [np.zeros((len(org_slots), len(org_pools[u])), dtype=np.float64) for u in range(n_u)]
    u_ad_u = [np.zeros((len(ad_slots), len(ad_pools[u])), dtype=np.float64) for u in range(n_u)]
    u_ad_h = [np.zeros((len(ad_slots), len(ad_pools[u])), dtype=np.float64) for u in range(n_u)]

    for idx, (u_idx, pos, p_idx) in enumerate(meta):
        if pos in org_slot_map:
            si = org_slot_map[pos]
            u_org_u[u_idx][si, p_idx] = float(eff_util[idx])
            u_org_h[u_idx][si, p_idx] = float(eff_hate[idx])
        else:
            si = ad_slot_map[pos]
            u_ad_u[u_idx][si, p_idx] = float(eff_util[idx])
            u_ad_h[u_idx][si, p_idx] = float(eff_hate[idx])

    def _assign(lam: float) -> Tuple[Dict[int, List[int]], float]:
        recs: Dict[int, List[int]] = {}
        tot_hate = 0.0
        for u_idx, uid in enumerate(user_ids):
            slate = [-1] * top_k
            h_sum = 0.0
            if org_slots and len(org_pools[u_idx]) >= len(org_slots):
                score = u_org_u[u_idx] - lam * u_org_h[u_idx]
                r_ind, c_ind = linear_sum_assignment(-score)
                for r, c in zip(r_ind, c_ind):
                    slate[org_slots[r]] = int(org_pools[u_idx][c])
                    h_sum += float(u_org_h[u_idx][r, c])
            if ad_slots and len(ad_pools[u_idx]) >= len(ad_slots):
                score = u_ad_u[u_idx] - lam * u_ad_h[u_idx]
                r_ind, c_ind = linear_sum_assignment(-score)
                for r, c in zip(r_ind, c_ind):
                    slate[ad_slots[r]] = int(ad_pools[u_idx][c])
                    h_sum += float(u_ad_h[u_idx][r, c])
            recs[int(uid)] = slate
            tot_hate += h_sum / top_k
        return recs, tot_hate / max(1, n_u)

    def _assign_min_hate() -> Tuple[Dict[int, List[int]], float]:
        recs_mh: Dict[int, List[int]] = {}
        tot_hate = 0.0
        for u_idx, uid in enumerate(user_ids):
            slate = [-1] * top_k
            h_sum = 0.0
            if org_slots and len(org_pools[u_idx]) >= len(org_slots):
                r_ind, c_ind = linear_sum_assignment(u_org_h[u_idx])
                for r, c in zip(r_ind, c_ind):
                    slate[org_slots[r]] = int(org_pools[u_idx][c])
                    h_sum += float(u_org_h[u_idx][r, c])
            if ad_slots and len(ad_pools[u_idx]) >= len(ad_slots):
                r_ind, c_ind = linear_sum_assignment(u_ad_h[u_idx])
                for r, c in zip(r_ind, c_ind):
                    slate[ad_slots[r]] = int(ad_pools[u_idx][c])
                    h_sum += float(u_ad_h[u_idx][r, c])
            recs_mh[int(uid)] = slate
            tot_hate += h_sum / top_k
        return recs_mh, tot_hate / max(1, n_u)

    recs, mean_h = _assign(0.0)
    constraint_feasible = True
    if baseline_hate_rate is not None and mean_h > baseline_hate_rate:
        lo, hi, max_hi = 0.0, 200.0, 1e6
        hi_recs, hi_h = _assign(hi)
        while hi_h > baseline_hate_rate and hi < max_hi:
            lo = hi
            hi = min(hi * 2.0, max_hi)
            hi_recs, hi_h = _assign(hi)

        if hi_h <= baseline_hate_rate:
            best_recs = hi_recs
            for _ in range(18):
                mid = 0.5 * (lo + hi)
                cand_recs, cand_h = _assign(mid)
                if cand_h <= baseline_hate_rate:
                    best_recs = cand_recs
                    hi = mid
                else:
                    lo = mid
            recs = best_recs
            constraint_feasible = True
        else:
            # Never fall back to unconstrained lam=0; take minimum-hate assignment and mark infeasible
            min_recs, min_h = _assign_min_hate()
            recs = min_recs if min_h <= hi_h else hi_recs
            constraint_feasible = bool(min(min_h, hi_h) <= baseline_hate_rate)
    return recs, constraint_feasible


@torch.no_grad()
def _extract_beam_pools(
    model: GenRecDecoder,
    user_ids: Sequence[int],
    histories: Mapping[int, List[int]],
    trie: SemanticIDTrie,
    beam_pool_size: int,
    tokens_per_item: int,
    temperature: float,
    device: torch.device,
    user_features: Optional[np.ndarray] = None,
) -> Tuple[List[List[int]], List[List[int]]]:
    """Decode Top-`beam_pool_size` organic and ad candidate pools per user from a GenRec checkpoint."""
    model.eval()
    max_ctx = max(1, model.max_seq_len - tokens_per_item)
    uf_dim = int(getattr(model, "user_feat_dim", 0))
    use_uf = user_features is not None and uf_dim > 0
    org_pools: List[List[int]] = []
    ad_pools: List[List[int]] = []
    for uid in user_ids:
        ctx = histories.get(uid, [BOS_TOKEN_ID])[-max_ctx:]
        ctx_t = torch.tensor([ctx], dtype=torch.long, device=device)
        if use_uf and user_features is not None:
            uf_t = torch.from_numpy(np.asarray(user_features[uid : uid + 1, :uf_dim], dtype=np.float32)).to(device)
            _, ctx_kvs = model.forward_with_cache(ctx_t, past_kvs=None, user_features=uf_t)
        else:
            _, ctx_kvs = model.forward_with_cache(ctx_t, past_kvs=None)
        org_cands = _decode_branch_cached(
            model, ctx_kvs, trie, ORG_TOKEN_ID, tokens_per_item, beam_pool_size, temperature, device
        )
        ad_cands = _decode_branch_cached(
            model, ctx_kvs, trie, AD_TOKEN_ID, tokens_per_item, beam_pool_size, temperature, device
        )
        org_pools.append([iid for iid, _ in org_cands])
        ad_pools.append([iid for iid, _ in ad_cands])
    return org_pools, ad_pools


def decide_recommended_action(
    headroom_total: float,
    headroom_slot: float,
    headroom_policy: float,
    blind_judge_b_spearman_rho: Optional[float] = None,
) -> str:
    """Apply Step 0 Go/No-Go stop-loss and routing gate from docs/v06_iteration_plan.md."""
    if blind_judge_b_spearman_rho is not None and blind_judge_b_spearman_rho < 0.50:
        return "STOP_LOSS_GOODHART"
    if headroom_total < 1.0:
        return "STOP_LOSS_SATURATED"
    if headroom_policy >= 1.5:
        return "RUN_FULL_V06_PIPELINE"
    if headroom_slot >= 0.8 and headroom_policy < 1.0:
        return "PRIORITIZE_SLOT_AND_JUDGE"
    return "PRIORITIZE_SLOT_AND_JUDGE" if headroom_slot >= headroom_policy else "RUN_FULL_V06_PIPELINE"


def format_markdown_report(diag: Dict[str, Any]) -> str:
    """Render Step 0 Oracle upper-bound diagnosis as a concise Markdown report."""
    o3 = f"{diag['oracle_3_beam_rerank']:.4f}" if diag["oracle_3_beam_rerank"] is not None else "N/A"
    rho = f"{diag['blind_judge_b_spearman_rho']:.4f}" if diag["blind_judge_b_spearman_rho"] is not None else "N/A"
    lines = [
        "# v0.6 Step 0: Frozen Simulator Oracle Upper-Bound Diagnosis",
        "",
        f"- **Eval Users**: {diag['num_users']} | **Elapsed**: {diag['elapsed_seconds']:.2f}s",
        f"- **Baseline A3 Utility**: `{diag['baseline_a3_utility']:.4f}`",
        f"- **Oracle-1 (Fixed-Slot {{3,6}})**: `{diag['oracle_1_fixed_slot']:.4f}` (Policy Headroom: `{diag['headroom_policy']:+.4f}`)",
        f"- **Oracle-2 (Joint Slot+Item)**: `{diag['oracle_2_joint_slot']:.4f}` (Best Layout: `{diag['best_ad_layout']}`, Slot Headroom: `{diag['headroom_slot']:+.4f}`)",
        f"- **Oracle-3 (Beam-Pool Rerank)**: `{o3}`",
        f"- **Total Headroom (`Oracle-2 - Baseline`)**: `{diag['headroom_total']:+.4f}`",
        f"- **Blind Judge B Spearman rho**: `{rho}`",
        f"- **Stop-Loss Triggered (`< 1.0` or Goodhart)**: `{diag['stop_loss_triggered']}`",
        f"- **Recommended Action**: `{diag['recommended_action']}`",
        "",
        "## Layout Breakdown",
        "| Ad Layout | Utility | WatchTime | eCPM | HateRate | AdRatio | Guardrails |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for k, v in diag.get("layout_breakdown", {}).items():
        sab = v["simulated_ab"]
        ok = v["guardrails"]["all_passed"]
        lines.append(
            f"| `{k}` | {sab['composite_utility']:.4f} | {sab['sim_watch_time']:.2f} | "
            f"{sab['sim_ecpm']:.4f} | {sab['hate_rate']:.6f} | {sab['ad_ratio']:.3f} | {ok} |"
        )
    return "\n".join(lines) + "\n"


def diagnose_oracle_upper_bound(
    cfg: Dict[str, Any],
    num_users: int = 500,
    baseline_utility: float = DEFAULT_BASELINE_UTILITY,
    baseline_hate_rate: Optional[float] = None,
    grpo_ckpt: Optional[Path] = None,
    beam_pool_size: int = 32,
    batch_size: int = 16384,
    blind_judge_b_spearman_rho: Optional[float] = None,
    candidate_layouts: Sequence[Sequence[int]] = DEFAULT_CANDIDATE_LAYOUTS,
) -> Dict[str, Any]:
    """Run 3-tier Frozen Simulator Oracle diagnosis via eval_locked.run_simulated_ab."""
    t0 = time.perf_counter()
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    device = resolve_device(cfg.get("device", "auto"))

    data_dir = Path(cfg["paths"]["data_dir"])
    sim_dir = Path(cfg["paths"]["simulator_dir"])
    rq_dir = Path(cfg["paths"]["rqvae_dir"])
    gcfg = cfg.get("genrec", {})
    top_k = int(gcfg.get("top_k", 10))

    train_df = pd.read_csv(data_dir / "train_interactions.csv")
    test_df = pd.read_csv(data_dir / "test_interactions.csv")
    rand_path = data_dir / "rand_ope_interactions.csv"
    rand_df = pd.read_csv(rand_path) if rand_path.exists() else pd.read_csv(data_dir / "rand_eval_interactions.csv")
    items_df = pd.read_csv(data_dir / "items.csv")
    user_features = np.load(data_dir / "user_features.npy")
    item_features = np.load(data_dir / "item_features.npy")
    item_is_ad = items_df["is_ad"].to_numpy(dtype=np.int64)

    eval_users = sorted(set(test_df["user_id"].unique().tolist()) | set(rand_df["user_id"].unique().tolist()))
    eval_users = eval_users[: max(1, min(int(num_users), len(eval_users)))]

    simulator = load_frozen_simulator(sim_dir / "user_simulator.pt", device=device)
    short_org, short_ad = _screen_catalog_candidates(
        simulator, eval_users, user_features, item_features, item_is_ad, cfg["simulator"], device, batch_size=batch_size
    )

    layout_breakdown: Dict[str, Any] = {}
    best_layout: List[int] = [3, 6]
    best_u2 = -1e9
    best_feasible = True
    oracle_1 = 0.0

    for layout in candidate_layouts:
        key = ",".join(str(p) for p in layout)
        recs, feasible = _solve_layout_recommendations(
            simulator, eval_users, short_org, short_ad, layout, top_k,
            user_features, item_features, cfg["simulator"], device,
            baseline_hate_rate=baseline_hate_rate, batch_size=batch_size,
        )
        res = run_simulated_ab(
            simulator, recs, user_features, item_features, item_is_ad,
            cfg["simulator"], device, baseline_hate_rate=baseline_hate_rate, seed=seed,
        )
        res["constraint_feasible"] = feasible
        layout_breakdown[key] = res
        util = float(res["simulated_ab"]["composite_utility"])
        if tuple(layout) == (3, 6):
            oracle_1 = util
        if util > best_u2:
            best_u2 = util
            best_layout = [int(p) for p in layout]
            best_feasible = feasible

    if "3,6" not in layout_breakdown:
        oracle_1 = best_u2

    # Oracle-3: Beam-Pool Rerank Oracle on GenRec checkpoint (if present)
    oracle_3: Optional[float] = None
    ckpt = grpo_ckpt
    if ckpt is None:
        cand_grpo = Path(cfg["paths"].get("posttrain_dir", "artifacts/posttrain")) / "grpo" / "genrec_grpo.pt"
        cand_sft = Path(cfg["paths"]["genrec_dir"]) / "genrec_sft.pt"
        ckpt = cand_grpo if cand_grpo.exists() else (cand_sft if cand_sft.exists() else None)
    if ckpt is not None and ckpt.exists() and (rq_dir / "semantic_ids.json").exists():
        sid_payload = load_json(rq_dir / "semantic_ids.json")
        trie = SemanticIDTrie.from_sid_payload(sid_payload)
        histories = _build_user_token_histories(
            train_df,
            sid_payload["items"],
            max_history_items=int(cfg["data"].get("max_history_len", 16)),
            positive_only=True,
            sampling_mode=str(gcfg.get("sft_sampling_mode", "click_only")),
        )
        user_feat_dim = resolve_user_feat_dim(gcfg, user_features)
        model = GenRecDecoder(
            vocab_size=int(sid_payload["vocab_size"]),
            d_model=int(gcfg.get("d_model", 64)),
            n_heads=int(gcfg.get("n_heads", 4)),
            n_layers=int(gcfg.get("n_layers", 2)),
            d_ff=int(gcfg.get("d_ff", 128)),
            max_seq_len=int(gcfg.get("max_seq_len", 128)),
            dropout=float(gcfg.get("dropout", 0.1)),
            pad_token_id=PAD_TOKEN_ID,
            user_feat_dim=user_feat_dim,
        ).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        b_org, b_ad = _extract_beam_pools(
            model, eval_users, histories, trie, int(beam_pool_size),
            int(sid_payload["tokens_per_item"]), float(gcfg.get("temperature", 1.0)), device,
            user_features=user_features[:, :user_feat_dim] if user_feat_dim > 0 else None,
        )
        if all(len(o) >= top_k - len(best_layout) and len(a) >= len(best_layout) for o, a in zip(b_org, b_ad)):
            o3_recs, _o3_feasible = _solve_layout_recommendations(
                simulator, eval_users, b_org, b_ad, best_layout, top_k,
                user_features, item_features, cfg["simulator"], device,
                baseline_hate_rate=baseline_hate_rate, batch_size=batch_size,
            )
            o3_res = run_simulated_ab(
                simulator, o3_recs, user_features, item_features, item_is_ad,
                cfg["simulator"], device, baseline_hate_rate=baseline_hate_rate, seed=seed,
            )
            oracle_3 = round(float(o3_res["simulated_ab"]["composite_utility"]), 6)

    headroom_total = round(best_u2 - float(baseline_utility), 6)
    headroom_slot = round(best_u2 - oracle_1, 6)
    headroom_policy = round(oracle_1 - float(baseline_utility), 6)
    action = decide_recommended_action(headroom_total, headroom_slot, headroom_policy, blind_judge_b_spearman_rho)

    return {
        "baseline_a3_utility": round(float(baseline_utility), 6),
        "oracle_1_fixed_slot": round(float(oracle_1), 6),
        "oracle_2_joint_slot": round(float(best_u2), 6),
        "oracle_3_beam_rerank": oracle_3,
        "best_ad_layout": best_layout,
        "headroom_total": headroom_total,
        "headroom_slot": headroom_slot,
        "headroom_policy": headroom_policy,
        "blind_judge_b_spearman_rho": blind_judge_b_spearman_rho,
        "recommended_action": action,
        "stop_loss_triggered": bool(action.startswith("STOP_LOSS")),
        "constraint_feasible": bool(best_feasible),
        "num_users": len(eval_users),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "layout_breakdown": layout_breakdown,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 0: Frozen Simulator Oracle Upper-Bound Diagnosis.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--num-users", type=int, default=500)
    parser.add_argument("--output", type=str, default="reports/v06_oracle_diagnosis.json")
    parser.add_argument("--markdown-output", type=str, default=None)
    parser.add_argument("--baseline-utility", type=float, default=DEFAULT_BASELINE_UTILITY)
    parser.add_argument("--baseline-hate-rate", type=float, default=None)
    parser.add_argument("--grpo-ckpt", type=str, default=None)
    parser.add_argument("--beam-pool-size", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=16384)
    parser.add_argument("--blind-judge-rho", type=float, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    diag = diagnose_oracle_upper_bound(
        cfg=cfg,
        num_users=args.num_users,
        baseline_utility=args.baseline_utility,
        baseline_hate_rate=args.baseline_hate_rate,
        grpo_ckpt=Path(args.grpo_ckpt) if args.grpo_ckpt else None,
        beam_pool_size=args.beam_pool_size,
        batch_size=args.batch_size,
        blind_judge_b_spearman_rho=args.blind_judge_rho,
    )
    out_path = Path(args.output)
    save_json(diag, out_path)
    md = format_markdown_report(diag)
    if args.markdown_output:
        md_path = Path(args.markdown_output)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
