"""Train 3-layer RQ-VAE and export collision-deduplicated Semantic IDs with <ORG>/<AD> tokens."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from models.rqvae.model import RQVAE
from models.utils import (
    build_adamw,
    build_dataloader_kwargs,
    configure_cuda_perf,
    load_config,
    resolve_device,
    save_json,
    set_seed,
)

# Reserved special token IDs for GenRec vocabulary
PAD_TOKEN_ID = 0
BOS_TOKEN_ID = 1
EOS_TOKEN_ID = 2
ORG_TOKEN_ID = 3
AD_TOKEN_ID = 4
CODE_TOKEN_OFFSET = 5


def assign_semantic_ids(
    codes: np.ndarray,
    video_types: List[str],
    codebook_size: int,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Assign collision-dedup [c0, ..., c_{L-1}, dedup] + <ORG>/<AD> token sequences for L-layer RQ-VAE."""
    if codes.ndim != 2 or codes.shape[1] < 1:
        raise ValueError(f"Expected 2D RQ-VAE codes with >= 1 layer, got shape {codes.shape}")
    num_items, num_layers = codes.shape

    bucket_counts: Dict[Tuple[Any, ...], int] = defaultdict(int)
    max_dedup = 0
    raw_collisions = 0

    item_records: Dict[str, Dict[str, Any]] = {}
    for item_id in range(num_items):
        vtype = str(video_types[item_id]).upper()
        type_token = "<AD>" if vtype == "AD" else "<ORG>"

        layer_codes = [int(codes[item_id, l]) for l in range(num_layers)]
        key = (type_token, *layer_codes)
        dedup_idx = bucket_counts[key]
        if dedup_idx > 0:
            raw_collisions += 1
        bucket_counts[key] += 1
        max_dedup = max(max_dedup, dedup_idx)

        item_records[str(item_id)] = {
            "item_id": item_id,
            "video_type": "AD" if vtype == "AD" else "NORMAL",
            "type_token": type_token,
            "codes": [*layer_codes, dedup_idx],
        }

    # Build globally disjoint token IDs for each position:
    # [type_id, t0, ..., t_{L-1}, t_dedup]
    dedup_vocab_size = max_dedup + 1
    offsets: Dict[str, int] = {
        f"c{l}": CODE_TOKEN_OFFSET + l * codebook_size for l in range(num_layers)
    }
    dedup_offset = CODE_TOKEN_OFFSET + num_layers * codebook_size
    offsets[f"c{num_layers}"] = dedup_offset
    vocab_size = dedup_offset + dedup_vocab_size
    tokens_per_item = num_layers + 2

    for rec in item_records.values():
        rec_codes = rec["codes"]
        type_id = AD_TOKEN_ID if rec["type_token"] == "<AD>" else ORG_TOKEN_ID
        rec["token_ids"] = [type_id] + [
            offsets[f"c{l}"] + rec_codes[l] for l in range(num_layers + 1)
        ]

    # Utilization per layer
    layer_utilizations = [
        round(float(len(np.unique(codes[:, l])) / codebook_size), 6) for l in range(num_layers)
    ]
    mean_utilization = round(float(np.mean(layer_utilizations)), 6)
    raw_collision_rate = round(float(raw_collisions / max(1, num_items)), 6)

    sid_payload = {
        "vocab_size": int(vocab_size),
        "codebook_size": int(codebook_size),
        "num_layers": int(num_layers),
        "dedup_vocab_size": int(dedup_vocab_size),
        "tokens_per_item": int(tokens_per_item),
        "special_tokens": {
            "PAD": PAD_TOKEN_ID,
            "BOS": BOS_TOKEN_ID,
            "EOS": EOS_TOKEN_ID,
            "<ORG>": ORG_TOKEN_ID,
            "<AD>": AD_TOKEN_ID,
        },
        "offsets": offsets,
        "items": item_records,
    }
    stats = {
        "num_items": int(num_items),
        "num_layers": int(num_layers),
        "codebook_size": int(codebook_size),
        "tokens_per_item": int(tokens_per_item),
        "layer_utilization": layer_utilizations,
        "mean_codebook_utilization": mean_utilization,
        "raw_collision_count": int(raw_collisions),
        "raw_collision_rate": raw_collision_rate,
        "max_dedup_index": int(max_dedup),
        "post_dedup_collision_rate": 0.0,
    }
    return sid_payload, stats


def generate_random_id_codes(
    num_items: int,
    num_layers: int,
    codebook_size: int,
    seed: int = 42,
) -> np.ndarray:
    """Generate deterministic random L-layer codes preserving exact codebook geometry."""
    rng = np.random.default_rng(int(seed))
    return rng.integers(
        0, max(1, int(codebook_size)), size=(int(num_items), int(num_layers)), dtype=np.int64
    )


def train_rqvae_pipeline(
    cfg: Dict[str, Any],
    random_id_ablation: bool = False,
    output_dir: str | Path | None = None,
) -> Dict[str, Any]:
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    device = resolve_device(cfg.get("device", "auto"))
    configure_cuda_perf(device)

    data_dir = Path(cfg["paths"]["data_dir"])
    rq_dir = Path(output_dir or cfg["paths"]["rqvae_dir"])
    rq_dir.mkdir(parents=True, exist_ok=True)

    items_df = pd.read_csv(data_dir / "items.csv")
    video_types = items_df["video_type"].tolist()

    rcfg = cfg["rqvae"]
    codebook_size = int(rcfg.get("codebook_size", 16))
    num_layers = int(rcfg.get("num_layers", rcfg.get("num_levels", 3)))
    use_random_id = bool(random_id_ablation or rcfg.get("random_id_ablation", False))

    if use_random_id:
        codes = generate_random_id_codes(len(video_types), num_layers, codebook_size, seed=seed)
        sid_payload, stats = assign_semantic_ids(codes, video_types, codebook_size)
        sid_payload["id_mode"] = "random_id_ablation"
        sid_payload["random_id_ablation"] = True
        stats["id_mode"] = "random_id_ablation"
        stats["random_id_ablation"] = True
        stats["device"] = str(device)
        stats["epochs"] = 0
        stats["final_loss"] = 0.0
        stats["final_recon_mse"] = 0.0
        save_json(sid_payload, rq_dir / "semantic_ids.json")
        save_json(stats, rq_dir / "rqvae_report.json")
        return stats

    item_features = np.load(data_dir / "item_features.npy").astype(np.float32)
    use_sinkhorn = bool(rcfg.get("use_sinkhorn", False))
    sinkhorn_eps = float(rcfg.get("sinkhorn_eps", 0.05))
    sinkhorn_iters = int(rcfg.get("sinkhorn_iters", 3))
    sinkhorn_last_layer_only = bool(rcfg.get("sinkhorn_last_layer_only", True))
    model = RQVAE(
        input_dim=item_features.shape[1],
        hidden_dim=int(rcfg.get("hidden_dim", 64)),
        latent_dim=int(rcfg.get("latent_dim", 32)),
        num_layers=num_layers,
        codebook_size=codebook_size,
        commitment_cost=float(rcfg.get("commitment_cost", 0.25)),
        use_sinkhorn=use_sinkhorn,
        sinkhorn_eps=sinkhorn_eps,
        sinkhorn_iters=sinkhorn_iters,
        sinkhorn_last_layer_only=sinkhorn_last_layer_only,
    ).to(device)

    x_all = torch.from_numpy(item_features).to(device)
    if bool(rcfg.get("kmeans_init", True)):
        model.kmeans_init(x_all, seed=seed)

    use_cuda = device.type == "cuda"
    ds = TensorDataset(torch.from_numpy(item_features))
    dl_kwargs = build_dataloader_kwargs(device, num_workers=0)
    loader = DataLoader(ds, batch_size=int(rcfg.get("batch_size", 64)), shuffle=True, **dl_kwargs)
    optimizer = build_adamw(
        model.parameters(),
        lr=float(rcfg.get("lr", 1e-3)),
        weight_decay=1e-4,
        device=device,
    )

    epochs = int(rcfg.get("epochs", 25))
    last_loss = 0.0
    last_recon = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        tot_l = torch.zeros((), dtype=torch.float32, device=device)
        tot_r = torch.zeros((), dtype=torch.float32, device=device)
        n_b = 0
        for (bx,) in loader:
            bx = bx.to(device, non_blocking=use_cuda)
            out = model(bx)
            optimizer.zero_grad(set_to_none=True)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tot_l += out["loss"].detach().float()
            tot_r += out["recon_loss"].detach().float()
            n_b += 1
        if epoch < epochs and epoch % 5 == 0:
            model.reset_dead_codes(x_all)
        denom = max(1, n_b)
        last_loss = float((tot_l / denom).item())
        last_recon = float((tot_r / denom).item())

    codes = model.encode_codes(x_all)
    sid_payload, stats = assign_semantic_ids(codes, video_types, codebook_size)
    sid_payload["id_mode"] = "semantic_rqvae"
    sid_payload["random_id_ablation"] = False
    stats["id_mode"] = "semantic_rqvae"
    stats["random_id_ablation"] = False
    stats["use_sinkhorn"] = use_sinkhorn
    stats["sinkhorn_last_layer_only"] = sinkhorn_last_layer_only
    stats["sinkhorn_eps"] = sinkhorn_eps
    stats["sinkhorn_iters"] = sinkhorn_iters
    stats["device"] = str(device)
    stats["epochs"] = epochs
    stats["final_loss"] = round(last_loss, 6)
    stats["final_recon_mse"] = round(last_recon, 6)

    torch.save(model.state_dict(), rq_dir / "rqvae.pt")
    save_json(sid_payload, rq_dir / "semantic_ids.json")
    save_json(stats, rq_dir / "rqvae_report.json")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 3-layer RQ-VAE and export Semantic IDs.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument(
        "--random-id-ablation",
        action="store_true",
        help="Replace RQ-VAE semantic IDs with deterministic random IDs of identical vocabulary geometry.",
    )
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    stats = train_rqvae_pipeline(
        cfg,
        random_id_ablation=bool(args.random_id_ablation),
        output_dir=args.output_dir,
    )
    print(
        f"[rqvae:{stats['id_mode']}] Done: mean_utilization={stats['mean_codebook_utilization']:.3f}, "
        f"raw_collision_rate={stats['raw_collision_rate']:.3f}, "
        f"recon_mse={stats['final_recon_mse']:.4f}"
    )


if __name__ == "__main__":
    main()
