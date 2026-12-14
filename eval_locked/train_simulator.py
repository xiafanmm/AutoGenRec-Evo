"""Train and freeze the locked Multi-Task PLE User Simulator on train + is_rand=1 logs."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from eval_locked.user_simulator import MultiTaskPLEUserSimulator
from models.utils import load_config, resolve_device, save_json, set_seed


def _build_simulator_tensors(
    df: pd.DataFrame,
    user_features: np.ndarray,
    item_features: np.ndarray,
) -> TensorDataset:
    u_ids = df["user_id"].to_numpy(dtype=np.int64)
    i_ids = df["item_id"].to_numpy(dtype=np.int64)
    is_ad = df["is_ad"].to_numpy(dtype=np.float32)

    # Neutral context during single-interaction calibration
    n = len(df)
    ctx = np.stack(
        [
            is_ad,
            np.full(n, 0.5, dtype=np.float32),
            np.full(n, 0.15, dtype=np.float32),
            np.zeros(n, dtype=np.float32),
        ],
        axis=1,
    )
    x = np.concatenate([user_features[u_ids], item_features[i_ids], ctx], axis=1).astype(
        np.float32
    )
    y_click = df["click"].to_numpy(dtype=np.float32)
    y_play = df["play_time"].to_numpy(dtype=np.float32)
    y_hate = df["hate"].to_numpy(dtype=np.float32)
    y_ecpm = df["ecpm_proxy"].to_numpy(dtype=np.float32)

    return TensorDataset(
        torch.from_numpy(x),
        torch.from_numpy(is_ad),
        torch.from_numpy(y_click),
        torch.from_numpy(y_play),
        torch.from_numpy(y_hate),
        torch.from_numpy(y_ecpm),
    )


def train_and_freeze_simulator(cfg: Dict) -> Dict:
    set_seed(int(cfg.get("seed", 42)))
    device = resolve_device(cfg.get("device", "auto"))

    data_dir = Path(cfg["paths"]["data_dir"])
    sim_dir = Path(cfg["paths"]["simulator_dir"])
    sim_dir.mkdir(parents=True, exist_ok=True)

    user_features = np.load(data_dir / "user_features.npy")
    item_features = np.load(data_dir / "item_features.npy")
    train_df = pd.read_csv(data_dir / "train_interactions.csv")
    rand_cal_df = pd.read_csv(data_dir / "rand_cal_interactions.csv")
    val_df = pd.read_csv(data_dir / "val_interactions.csv")

    # Calibrate strictly on standard train + disjoint rand_cal (never touch rand_ope)
    cal_df = pd.concat([train_df, rand_cal_df], ignore_index=True)

    train_ds = _build_simulator_tensors(cal_df, user_features, item_features)
    val_ds = _build_simulator_tensors(val_df, user_features, item_features)

    scfg = cfg["simulator"]
    batch_size = int(scfg.get("batch_size", 128))
    epochs = int(scfg.get("epochs", 8))
    lr = float(scfg.get("lr", 2e-3))

    use_cuda = device.type == "cuda"
    num_workers = int(scfg.get("num_workers", 4 if use_cuda else 0))
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_cuda,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_cuda,
    )

    model = MultiTaskPLEUserSimulator(
        user_dim=user_features.shape[1],
        item_dim=item_features.shape[1],
        hidden_dim=int(scfg.get("hidden_dim", 64)),
        num_experts=int(scfg.get("num_experts", 2)),
        dropout=float(scfg.get("dropout", 0.1)),
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    last_train_loss = 0.0
    last_val_loss = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0
        for x, is_ad, y_click, y_play, y_hate, y_ecpm in train_loader:
            x = x.to(device)
            is_ad = is_ad.to(device)
            y_click = y_click.to(device)
            y_play = y_play.to(device)
            y_hate = y_hate.to(device)
            y_ecpm = y_ecpm.to(device)

            out = model(x, is_ad)
            loss_click = F.binary_cross_entropy_with_logits(out["click_logit"], y_click)
            loss_play = F.smooth_l1_loss(out["play_time"], y_play)
            loss_hate = F.binary_cross_entropy_with_logits(out["hate_logit"], y_hate)
            loss_ecpm = F.smooth_l1_loss(out["ecpm_proxy"], y_ecpm)
            loss = loss_click + 0.1 * loss_play + 2.0 * loss_hate + 0.5 * loss_ecpm

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            total_loss += float(loss.item())
            n_batches += 1
        last_train_loss = total_loss / max(1, n_batches)

        model.eval()
        val_loss = 0.0
        v_batches = 0
        with torch.no_grad():
            for x, is_ad, y_click, y_play, y_hate, y_ecpm in val_loader:
                x = x.to(device)
                is_ad = is_ad.to(device)
                y_click = y_click.to(device)
                y_play = y_play.to(device)
                y_hate = y_hate.to(device)
                y_ecpm = y_ecpm.to(device)
                out = model(x, is_ad)
                l = (
                    F.binary_cross_entropy_with_logits(out["click_logit"], y_click)
                    + 0.1 * F.smooth_l1_loss(out["play_time"], y_play)
                    + 2.0 * F.binary_cross_entropy_with_logits(out["hate_logit"], y_hate)
                    + 0.5 * F.smooth_l1_loss(out["ecpm_proxy"], y_ecpm)
                )
                val_loss += float(l.item())
                v_batches += 1
        last_val_loss = val_loss / max(1, v_batches)

    ckpt_path = sim_dir / "user_simulator.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "user_dim": int(user_features.shape[1]),
            "item_dim": int(item_features.shape[1]),
            "hidden_dim": int(scfg.get("hidden_dim", 64)),
            "num_experts": int(scfg.get("num_experts", 2)),
            "dropout": float(scfg.get("dropout", 0.1)),
            "frozen": True,
        },
        ckpt_path,
    )

    report = {
        "device": str(device),
        "epochs": epochs,
        "train_loss": round(last_train_loss, 6),
        "val_loss": round(last_val_loss, 6),
        "checkpoint": str(ckpt_path),
        "frozen": True,
    }
    save_json(report, sim_dir / "simulator_report.json")
    return report


def load_frozen_simulator(
    ckpt_path: str | Path, device: torch.device
) -> MultiTaskPLEUserSimulator:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = MultiTaskPLEUserSimulator(
        user_dim=int(ckpt["user_dim"]),
        item_dim=int(ckpt["item_dim"]),
        hidden_dim=int(ckpt["hidden_dim"]),
        num_experts=int(ckpt["num_experts"]),
        dropout=float(ckpt["dropout"]),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and freeze locked User Simulator.")
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    report = train_and_freeze_simulator(cfg)
    print(
        f"[simulator] Frozen simulator saved to {report['checkpoint']} "
        f"(train_loss={report['train_loss']:.4f}, val_loss={report['val_loss']:.4f})"
    )


if __name__ == "__main__":
    main()
