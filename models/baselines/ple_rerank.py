"""B0 Baseline: Multi-Task PLE discriminative reranker + rule-based non-consecutive ad mix-ranking."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from eval_locked.metrics import build_metrics_report, compute_offline_metrics
from eval_locked.train_simulator import load_frozen_simulator
from eval_locked.user_simulator import run_simulated_ab
from models.utils import (
    amp_autocast_context,
    load_config,
    resolve_device,
    save_json,
    set_seed,
)


class _PLEExpert(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PLERerankModel(nn.Module):
    """Multi-Task PLE predicting P(click), E[play_time], P(hate), and eCPM_proxy."""

    NUM_TASKS = 4

    def __init__(
        self,
        user_dim: int,
        item_dim: int,
        hidden_dim: int = 64,
        num_experts: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        in_dim = user_dim + item_dim + 1  # [user_feat, item_feat, is_ad]
        self.shared_experts = nn.ModuleList(
            [_PLEExpert(in_dim, hidden_dim, dropout) for _ in range(num_experts)]
        )
        self.task_experts = nn.ModuleList(
            [_PLEExpert(in_dim, hidden_dim, dropout) for _ in range(self.NUM_TASKS)]
        )
        self.gates = nn.ModuleList(
            [nn.Linear(in_dim, num_experts + 1) for _ in range(self.NUM_TASKS)]
        )
        self.click_head = nn.Linear(hidden_dim, 1)
        self.play_head = nn.Linear(hidden_dim, 1)
        self.hate_head = nn.Linear(hidden_dim, 1)
        self.ecpm_head = nn.Linear(hidden_dim, 1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, x: torch.Tensor, is_ad: torch.Tensor) -> Dict[str, torch.Tensor]:
        shared = [exp(x) for exp in self.shared_experts]
        reps: List[torch.Tensor] = []
        for t in range(self.NUM_TASKS):
            t_out = self.task_experts[t](x)
            stacked = torch.stack(shared + [t_out], dim=1)
            w = F.softmax(self.gates[t](x), dim=-1).unsqueeze(-1)
            reps.append((stacked * w).sum(dim=1))

        click_logit = self.click_head(reps[0]).squeeze(-1)
        play_time = F.softplus(self.play_head(reps[1]).squeeze(-1))
        hate_logit = self.hate_head(reps[2]).squeeze(-1)
        ecpm = F.softplus(self.ecpm_head(reps[3]).squeeze(-1)) * is_ad.float()
        return {
            "click_logit": click_logit,
            "click_prob": torch.sigmoid(click_logit),
            "play_time": play_time,
            "hate_logit": hate_logit,
            "hate_prob": torch.sigmoid(hate_logit),
            "ecpm_proxy": ecpm,
        }


def rule_mix_rank_slate(
    org_scored: Sequence[Tuple[int, float]],
    ad_scored: Sequence[Tuple[int, float]],
    top_k: int = 10,
    target_ad_slots: int = 2,
    ad_slot_min: int = 1,
    ad_slot_max: int = 2,
) -> List[int]:
    """Rule-based mix-ranking placing ads in non-consecutive slots within [ad_slot_min, ad_slot_max]."""
    org_sorted = sorted(org_scored, key=lambda x: x[1], reverse=True)
    ad_sorted = sorted(ad_scored, key=lambda x: x[1], reverse=True)

    n_ads = min(len(ad_sorted), max(ad_slot_min, min(ad_slot_max, target_ad_slots)))
    n_org = max(0, top_k - n_ads)
    sel_org = [iid for iid, _ in org_sorted[:n_org]]
    sel_ads = [iid for iid, _ in ad_sorted[:n_ads]]

    if not sel_ads:
        return sel_org[:top_k]

    ad_positions = set()
    if n_ads == 1:
        ad_positions.add(min(3, top_k - 1))
    else:
        step = max(2, top_k // (n_ads + 1))
        pos = step
        for _ in range(n_ads):
            while pos in ad_positions or (pos - 1) in ad_positions:
                pos += 1
            if pos < top_k:
                ad_positions.add(pos)
            pos += step

    slate: List[int] = []
    oi, ai = 0, 0
    for slot in range(top_k):
        if slot in ad_positions and ai < len(sel_ads):
            slate.append(sel_ads[ai])
            ai += 1
        elif oi < len(sel_org):
            slate.append(sel_org[oi])
            oi += 1
        elif ai < len(sel_ads):
            slate.append(sel_ads[ai])
            ai += 1
    return slate[:top_k]


def _make_dataset(
    df: pd.DataFrame, user_features: np.ndarray, item_features: np.ndarray
) -> TensorDataset:
    u_ids = df["user_id"].to_numpy(dtype=np.int64)
    i_ids = df["item_id"].to_numpy(dtype=np.int64)
    is_ad = df["is_ad"].to_numpy(dtype=np.float32)
    x = np.concatenate([user_features[u_ids], item_features[i_ids], is_ad[:, None]], axis=1).astype(
        np.float32
    )
    return TensorDataset(
        torch.from_numpy(x),
        torch.from_numpy(is_ad),
        torch.from_numpy(df["click"].to_numpy(dtype=np.float32)),
        torch.from_numpy(df["play_time"].to_numpy(dtype=np.float32)),
        torch.from_numpy(df["hate"].to_numpy(dtype=np.float32)),
        torch.from_numpy(df["ecpm_proxy"].to_numpy(dtype=np.float32)),
    )


def train_and_evaluate_ple_baseline(
    cfg: Dict[str, Any],
    baseline_hate_rate: float | None = None,
    output_dir: Path | None = None,
    eval_users_override: Sequence[int] | None = None,
) -> Dict[str, Any]:
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    device = resolve_device(cfg.get("device", "auto"))

    data_dir = Path(cfg["paths"]["data_dir"])
    sim_dir = Path(cfg["paths"]["simulator_dir"])
    out_dir = Path(output_dir or (Path(cfg["paths"].get("baselines_dir", "artifacts/baselines")) / "b0_ple"))
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(data_dir / "train_interactions.csv")
    test_df = pd.read_csv(data_dir / "test_interactions.csv")
    rand_ope_path = data_dir / "rand_ope_interactions.csv"
    rand_df = (
        pd.read_csv(rand_ope_path)
        if rand_ope_path.exists()
        else pd.read_csv(data_dir / "rand_eval_interactions.csv")
    )
    items_df = pd.read_csv(data_dir / "items.csv")
    user_features = np.load(data_dir / "user_features.npy")
    item_features = np.load(data_dir / "item_features.npy")
    item_is_ad = items_df["is_ad"].to_numpy(dtype=np.int64)

    bcfg = cfg.get("baseline_ple", {})
    use_cuda = device.type == "cuda"
    train_ds = _make_dataset(train_df, user_features, item_features)
    loader = DataLoader(
        train_ds,
        batch_size=int(bcfg.get("batch_size", 128)),
        shuffle=True,
        num_workers=int(bcfg.get("num_workers", 4 if use_cuda else 0)),
        pin_memory=use_cuda,
    )

    model = PLERerankModel(
        user_dim=user_features.shape[1],
        item_dim=item_features.shape[1],
        hidden_dim=int(bcfg.get("hidden_dim", 64)),
        num_experts=int(bcfg.get("num_experts", 2)),
        dropout=float(bcfg.get("dropout", 0.1)),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(bcfg.get("lr", 2e-3)),
        weight_decay=float(bcfg.get("weight_decay", 1e-4)),
    )

    epochs = int(bcfg.get("epochs", 6))
    last_loss = 0.0
    for _ in range(epochs):
        model.train()
        tot_loss, n_b = 0.0, 0
        for x, is_ad, y_click, y_play, y_hate, y_ecpm in loader:
            x = x.to(device, non_blocking=use_cuda)
            is_ad = is_ad.to(device, non_blocking=use_cuda)
            y_click = y_click.to(device, non_blocking=use_cuda)
            y_play = y_play.to(device, non_blocking=use_cuda)
            y_hate = y_hate.to(device, non_blocking=use_cuda)
            y_ecpm = y_ecpm.to(device, non_blocking=use_cuda)

            with amp_autocast_context(device):
                out = model(x, is_ad)
                loss = (
                    F.binary_cross_entropy_with_logits(out["click_logit"], y_click)
                    + 0.1 * F.smooth_l1_loss(out["play_time"], y_play)
                    + 2.0 * F.binary_cross_entropy_with_logits(out["hate_logit"], y_hate)
                    + 0.5 * F.smooth_l1_loss(out["ecpm_proxy"], y_ecpm)
                )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tot_loss += float(loss.item())
            n_b += 1
        last_loss = tot_loss / max(1, n_b)

    torch.save(model.state_dict(), out_dir / "ple_b0.pt")

    # Select candidate pool (top popular + all ads up to candidate_pool_size for 4090 scalability)
    num_items = len(item_is_ad)
    pool_size = min(num_items, int(bcfg.get("candidate_pool_size", 500)))
    if pool_size < num_items:
        pop_order = np.argsort(-items_df["popularity"].to_numpy())
        ad_ids = np.where(item_is_ad == 1)[0]
        cand_set = list(dict.fromkeys(list(ad_ids[: pool_size // 3]) + list(pop_order[:pool_size])))
        cand_items = np.array(cand_set[:pool_size], dtype=np.int64)
    else:
        cand_items = np.arange(num_items, dtype=np.int64)

    if eval_users_override is not None:
        eval_users = sorted({int(u) for u in eval_users_override})
    else:
        eval_users = sorted(
            set(test_df["user_id"].unique().tolist()).union(set(rand_df["user_id"].unique().tolist()))
        )[: int(bcfg.get("max_eval_users", 64))]

    sw = bcfg.get("score_weights", {})
    w_c = float(sw.get("click", 1.0))
    w_p = float(sw.get("play_time", 0.15))
    w_e = float(sw.get("ecpm", 0.6))
    w_h = float(sw.get("hate_penalty", 3.0))

    top_k = int(bcfg.get("top_k", 10))
    target_ads = int(bcfg.get("target_ad_slots", 2))
    ad_min = int(bcfg.get("ad_slot_min", 1))
    ad_max = int(bcfg.get("ad_slot_max", 2))

    cand_item_feats = item_features[cand_items]
    cand_is_ad = item_is_ad[cand_items].astype(np.float32)

    model.eval()
    recommendations: Dict[int, List[int]] = {}
    with torch.no_grad():
        for uid in eval_users:
            u_rep = np.repeat(user_features[uid : uid + 1], len(cand_items), axis=0)
            x_np = np.concatenate([u_rep, cand_item_feats, cand_is_ad[:, None]], axis=1).astype(
                np.float32
            )
            x_t = torch.from_numpy(x_np).to(device)
            ad_t = torch.from_numpy(cand_is_ad).to(device)
            with amp_autocast_context(device):
                out = model(x_t, ad_t)
            scores = (
                w_c * out["click_prob"].float()
                + w_p * out["play_time"].float()
                + w_e * out["ecpm_proxy"].float()
                - w_h * out["hate_prob"].float()
            ).cpu().numpy()

            org_scored = [
                (int(cand_items[i]), float(scores[i]))
                for i in range(len(cand_items))
                if cand_is_ad[i] < 0.5
            ]
            ad_scored = [
                (int(cand_items[i]), float(scores[i]))
                for i in range(len(cand_items))
                if cand_is_ad[i] >= 0.5
            ]
            recommendations[uid] = rule_mix_rank_slate(
                org_scored=org_scored,
                ad_scored=ad_scored,
                top_k=top_k,
                target_ad_slots=target_ads,
                ad_slot_min=ad_min,
                ad_slot_max=ad_max,
            )

    save_json({str(k): v for k, v in recommendations.items()}, out_dir / "recommendations.json")

    offline_metrics = compute_offline_metrics(
        recommendations=recommendations, test_df=test_df, rand_df=rand_df, k=top_k
    )
    simulator = load_frozen_simulator(sim_dir / "user_simulator.pt", device=device)
    sim_ab_result = run_simulated_ab(
        simulator=simulator,
        recommendations=recommendations,
        user_features=user_features,
        item_features=item_features,
        item_is_ad=item_is_ad,
        sim_cfg=cfg["simulator"],
        device=device,
        baseline_hate_rate=baseline_hate_rate,
        seed=seed,
    )

    report = build_metrics_report(
        offline_metrics=offline_metrics,
        sim_ab_result=sim_ab_result,
        num_eval_users=len(recommendations),
        top_k=top_k,
        extra_meta={
            "stage": "baseline_b0_ple",
            "model_params": int(model.count_parameters()),
            "train_loss": round(last_loss, 6),
            "device": str(device),
        },
    )
    save_json(report, out_dir / "metrics.json")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate B0 PLE discriminative mix-rank baseline.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--baseline-hate-rate", type=float, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    report = train_and_evaluate_ple_baseline(
        cfg=cfg,
        baseline_hate_rate=args.baseline_hate_rate,
        output_dir=Path(args.output_dir) if args.output_dir else None,
    )
    off = report["offline"]
    sab = report["simulated_ab"]
    print(
        f"[baseline_b0_ple] Done: NDCG@10={off['ndcg_at_10']:.4f}, HR@10={off['hr_at_10']:.4f}, "
        f"IPS-NDCG@10={off['ips_ndcg_at_10']:.4f} | Utility={sab['composite_utility']:.4f}, "
        f"WatchTime={sab['sim_watch_time']:.2f}, eCPM={sab['sim_ecpm']:.3f}, "
        f"Hate={sab['hate_rate']:.4f}, AdRatio={sab['ad_ratio']:.3f}, "
        f"Guardrails={report['guardrails']['all_passed']}"
    )


if __name__ == "__main__":
    main()
