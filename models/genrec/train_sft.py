"""Train GenRec-SFT (Next-SID Prediction) and evaluate via locked Eval Harness."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from eval_locked.metrics import build_metrics_report, compute_offline_metrics
from eval_locked.train_simulator import load_frozen_simulator
from eval_locked.user_simulator import run_simulated_ab
from models.genrec.model import GenRecDecoder
from models.genrec.trie import SemanticIDTrie, trie_constrained_mix_decode_batch
from models.rqvae.train_rqvae import BOS_TOKEN_ID, PAD_TOKEN_ID
from models.utils import (
    amp_autocast_context,
    build_adamw,
    build_dataloader_kwargs,
    configure_cuda_perf,
    load_config,
    load_json,
    resolve_device,
    save_json,
    set_seed,
)


VALID_SFT_SAMPLING_MODES = ("click_only", "multi_objective")


def resolve_user_feat_dim(gcfg: Dict[str, Any], user_features: np.ndarray) -> int:
    """Resolve user side-feature projection dimension from config flags (0 disables projection)."""
    max_cols = int(user_features.shape[1]) if user_features.ndim >= 2 else 0
    use_flag = gcfg.get("use_user_features")
    if use_flag is False:
        return 0
    explicit = gcfg.get("user_feat_dim")
    if explicit is not None and int(explicit) > 0:
        return min(int(explicit), max_cols)
    if bool(use_flag):
        return max_cols
    return 0


class SIDSequenceDataset(Dataset):
    """Sliding-window Next-SID Prediction dataset from chronological user histories."""

    def __init__(
        self,
        sequences: List[List[int]],
        max_seq_len: int,
        tokens_per_item: int = 5,
        window_stride_items: int = 2,
        pad_token_id: int = PAD_TOKEN_ID,
        user_features_list: Optional[List[np.ndarray]] = None,
        sample_weights: Optional[List[float]] = None,
        return_aux: bool = False,
    ) -> None:
        raw_samples: List[Tuple[List[int], List[int], int]] = []
        stride_toks = max(1, window_stride_items) * tokens_per_item
        for seq_idx, seq in enumerate(sequences):
            if len(seq) < 2:
                continue
            if len(seq) <= max_seq_len:
                raw_samples.append((seq[:-1], seq[1:], seq_idx))
            else:
                # Slide item-aligned windows across full history and always include the tail window
                starts = list(range(0, len(seq) - max_seq_len + 1, stride_toks))
                last_start = len(seq) - max_seq_len
                if not starts or starts[-1] != last_start:
                    starts.append(last_start)
                for st in starts:
                    window = seq[st : st + max_seq_len]
                    raw_samples.append((window[:-1], window[1:], seq_idx))
        self.max_len = max_seq_len - 1
        self.pad_token_id = pad_token_id
        self.return_aux = bool(return_aux)
        n = len(raw_samples)
        self.inputs = torch.full((n, self.max_len), pad_token_id, dtype=torch.long)
        self.targets = torch.full((n, self.max_len), pad_token_id, dtype=torch.long)
        uf_dim = (
            int(user_features_list[0].shape[0])
            if (user_features_list is not None and len(user_features_list) > 0)
            else 0
        )
        self.user_feats = torch.zeros((n, max(1, uf_dim)), dtype=torch.float32)
        self.weights = torch.ones(n, dtype=torch.float32)
        for idx, (inp, tgt, seq_idx) in enumerate(raw_samples):
            length = len(inp)
            self.inputs[idx, :length] = torch.tensor(inp, dtype=torch.long)
            self.targets[idx, :length] = torch.tensor(tgt, dtype=torch.long)
            if user_features_list is not None and uf_dim > 0:
                self.user_feats[idx] = torch.from_numpy(
                    np.asarray(user_features_list[seq_idx], dtype=np.float32)
                )
            if sample_weights is not None:
                self.weights[idx] = float(sample_weights[seq_idx])

    def __len__(self) -> int:
        return int(self.inputs.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        if self.return_aux:
            return self.inputs[idx], self.targets[idx], self.user_feats[idx], self.weights[idx]
        return self.inputs[idx], self.targets[idx]


def _build_user_token_histories(
    df: pd.DataFrame,
    sid_items: Dict[str, Dict[str, Any]],
    max_history_items: int,
    positive_only: bool = True,
    sampling_mode: str = "click_only",
) -> Dict[int, List[int]]:
    if str(sampling_mode).lower() == "multi_objective":
        histories, _ = _build_user_token_histories_with_weights(
            df, sid_items, max_history_items=max_history_items, sampling_mode="multi_objective"
        )
        return histories
    work = df[df["click"] > 0] if positive_only else df
    if len(work) == 0:
        work = df
    work = work.sort_values("timestamp", kind="mergesort")

    histories: Dict[int, List[int]] = {}
    for uid, grp in work.groupby("user_id"):
        item_ids = grp["item_id"].tolist()[-max_history_items:]
        toks = [BOS_TOKEN_ID]
        for iid in item_ids:
            rec = sid_items.get(str(int(iid)))
            if rec is not None:
                toks.extend(rec["token_ids"])
        histories[int(uid)] = toks
    return histories


def _build_user_token_histories_with_weights(
    df: pd.DataFrame,
    sid_items: Dict[str, Dict[str, Any]],
    max_history_items: int,
    sampling_mode: str = "click_only",
) -> Tuple[Dict[int, List[int]], Dict[int, float]]:
    """Build chronological SID token histories and deterministic multi-objective sample weights."""
    mode = str(sampling_mode).lower()
    if mode not in VALID_SFT_SAMPLING_MODES:
        raise ValueError(
            f"Unsupported sft_sampling_mode={sampling_mode!r}; expected one of {VALID_SFT_SAMPLING_MODES}"
        )

    if mode == "click_only":
        histories = _build_user_token_histories(
            df, sid_items, max_history_items=max_history_items, positive_only=True
        )
        return histories, {uid: 1.0 for uid in histories}

    has_hate = "hate" in df.columns
    has_ad = "is_ad" in df.columns
    has_play = "play_time" in df.columns

    click_mask = df["click"] > 0
    if has_hate and has_ad:
        keep_mask = click_mask & ((df["hate"] <= 0) | (df["is_ad"] > 0))
    elif has_hate:
        keep_mask = click_mask & (df["hate"] <= 0)
    else:
        keep_mask = click_mask

    work = df[keep_mask]
    if len(work) == 0:
        work = df[click_mask] if int(click_mask.sum()) > 0 else df
    work = work.sort_values("timestamp", kind="mergesort")

    play_ref = 1.0
    if has_play and len(work) > 0:
        q75 = float(np.quantile(work["play_time"].to_numpy(dtype=np.float32), 0.75))
        play_ref = max(q75, 1e-3)

    histories: Dict[int, List[int]] = {}
    weights: Dict[int, float] = {}
    for uid, grp in work.groupby("user_id"):
        tail = grp.iloc[-max_history_items:]
        toks = [BOS_TOKEN_ID]
        for iid in tail["item_id"].tolist():
            rec = sid_items.get(str(int(iid)))
            if rec is not None:
                toks.extend(rec["token_ids"])
        u_int = int(uid)
        histories[u_int] = toks

        w = 1.0
        if has_play:
            mean_play = float(tail["play_time"].mean())
            w += 0.5 * min(2.0, max(0.0, mean_play / play_ref))
        if has_ad and float((tail["is_ad"] > 0).any()) > 0.0:
            w += 0.15
        if has_hate:
            w -= 0.5 * float(tail["hate"].mean())
        weights[u_int] = float(min(2.5, max(0.5, w)))
    return histories, weights
def train_and_evaluate_sft(
    cfg: Dict[str, Any],
    baseline_hate_rate: float | None = None,
    output_dir: Path | None = None,
) -> Dict[str, Any]:
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    device = resolve_device(cfg.get("device", "auto"))
    configure_cuda_perf(device)

    data_dir = Path(cfg["paths"]["data_dir"])
    rq_dir = Path(cfg["paths"]["rqvae_dir"])
    sim_dir = Path(cfg["paths"]["simulator_dir"])
    out_dir = Path(output_dir or cfg["paths"]["genrec_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    sid_payload = load_json(rq_dir / "semantic_ids.json")
    vocab_size = int(sid_payload["vocab_size"])
    tokens_per_item = int(sid_payload["tokens_per_item"])
    trie = SemanticIDTrie.from_sid_payload(sid_payload)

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

    gcfg = cfg["genrec"]
    max_hist_items = int(cfg["data"].get("max_history_len", 16))
    sampling_mode = str(gcfg.get("sft_sampling_mode", "click_only")).lower()
    user_feat_dim = resolve_user_feat_dim(gcfg, user_features)
    histories, user_weights = _build_user_token_histories_with_weights(
        train_df,
        sid_payload["items"],
        max_history_items=max_hist_items,
        sampling_mode=sampling_mode,
    )

    max_seq_len = int(gcfg.get("max_seq_len", 128))
    hist_uids = list(histories.keys())
    use_aux = user_feat_dim > 0 or sampling_mode == "multi_objective"
    ds = SIDSequenceDataset(
        [histories[uid] for uid in hist_uids],
        max_seq_len=max_seq_len,
        tokens_per_item=tokens_per_item,
        window_stride_items=int(gcfg.get("window_stride_items", 2)),
        user_features_list=[user_features[uid, :user_feat_dim] for uid in hist_uids] if user_feat_dim > 0 else None,
        sample_weights=[user_weights[uid] for uid in hist_uids] if sampling_mode == "multi_objective" else None,
        return_aux=use_aux,
    )
    if len(ds) == 0:
        raise ValueError("No valid training sequences constructed for GenRec-SFT.")

    use_cuda = device.type == "cuda"
    dl_kwargs = build_dataloader_kwargs(
        device=device,
        num_workers=gcfg.get("num_workers"),
        prefetch_factor=int(gcfg.get("prefetch_factor", 2)),
    )
    loader = DataLoader(
        ds,
        batch_size=int(gcfg.get("batch_size", 32)),
        shuffle=True,
        **dl_kwargs,
    )

    model = GenRecDecoder(
        vocab_size=vocab_size,
        d_model=int(gcfg.get("d_model", 64)),
        n_heads=int(gcfg.get("n_heads", 4)),
        n_layers=int(gcfg.get("n_layers", 2)),
        d_ff=int(gcfg.get("d_ff", 128)),
        max_seq_len=max_seq_len,
        dropout=float(gcfg.get("dropout", 0.1)),
        pad_token_id=PAD_TOKEN_ID,
        user_feat_dim=user_feat_dim,
    ).to(device)

    optimizer = build_adamw(
        model.parameters(),
        lr=float(gcfg.get("lr", 1e-3)),
        weight_decay=float(gcfg.get("weight_decay", 0.01)),
        device=device,
    )

    epochs = int(gcfg.get("epochs", 5))
    grad_accum_steps = max(1, int(gcfg.get("grad_accum_steps", 1)))
    last_loss = 0.0
    for _ in range(epochs):
        model.train()
        loss_sum = torch.zeros((), dtype=torch.float32, device=device)
        n_b = 0
        optimizer.zero_grad(set_to_none=True)
        for step_idx, batch in enumerate(loader, start=1):
            if use_aux:
                inp, tgt, uf, sw = batch
                inp = inp.to(device, non_blocking=use_cuda)
                tgt = tgt.to(device, non_blocking=use_cuda)
                uf_arg = uf.to(device, non_blocking=use_cuda) if user_feat_dim > 0 else None
                sw_arg = sw.to(device, non_blocking=use_cuda) if sampling_mode == "multi_objective" else None
            else:
                inp, tgt = batch
                inp = inp.to(device, non_blocking=use_cuda)
                tgt = tgt.to(device, non_blocking=use_cuda)
                uf_arg = None
                sw_arg = None
            with amp_autocast_context(device):
                _, loss = model(inp, tgt, user_features=uf_arg, sample_weights=sw_arg)
                scaled_loss = loss / grad_accum_steps
            scaled_loss.backward()
            if step_idx % grad_accum_steps == 0 or step_idx == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            loss_sum += loss.detach().float()
            n_b += 1
        last_loss = float((loss_sum / max(1, n_b)).item())

    torch.save(model.state_dict(), out_dir / "genrec_sft.pt")

    # Select evaluation users from test & rand splits
    eval_users = sorted(
        set(test_df["user_id"].unique().tolist()).union(set(rand_df["user_id"].unique().tolist()))
    )
    max_eval_users = int(gcfg.get("max_eval_users", 64))
    eval_users = eval_users[:max_eval_users]

    top_k = int(gcfg.get("top_k", 10))
    beam_size = int(gcfg.get("beam_size", 16))
    temperature = float(gcfg.get("temperature", 1.0))
    target_ad_slots = int(gcfg.get("target_ad_slots", 2))
    ad_slot_min = int(gcfg.get("ad_slot_min", 1))
    ad_slot_max = int(gcfg.get("ad_slot_max", 2))

    user_contexts = {uid: histories.get(uid, [BOS_TOKEN_ID]) for uid in eval_users}
    recommendations = trie_constrained_mix_decode_batch(
        model=model,
        user_contexts=user_contexts,
        trie=trie,
        top_k=top_k,
        beam_size=beam_size,
        tokens_per_item=tokens_per_item,
        temperature=temperature,
        target_ad_slots=target_ad_slots,
        ad_slot_min=ad_slot_min,
        ad_slot_max=ad_slot_max,
        device=device,
        prefill_batch_size=int(gcfg.get("eval_batch_size", 64)),
        ad_slot_strategy=str(gcfg.get("ad_slot_strategy", "fixed_interleave")),
        user_features=user_features[:, :user_feat_dim] if user_feat_dim > 0 else None,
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
            "model_params": int(model.count_parameters()),
            "train_sft_loss": round(last_loss, 6),
            "tokens_per_item": int(tokens_per_item),
            "user_feat_dim": int(user_feat_dim),
            "sft_sampling_mode": sampling_mode,
            "device": str(device),
        },
    )
    save_json(report, out_dir / "metrics.json")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train GenRec-SFT and run locked evaluation.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--baseline-hate-rate", type=float, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    report = train_and_evaluate_sft(
        cfg=cfg,
        baseline_hate_rate=args.baseline_hate_rate,
        output_dir=Path(args.output_dir) if args.output_dir else None,
    )
    sab = report["simulated_ab"]
    off = report["offline"]
    print(
        f"[genrec_sft] Done: NDCG@10={off['ndcg_at_10']:.4f}, HR@10={off['hr_at_10']:.4f}, "
        f"IPS-NDCG@10={off['ips_ndcg_at_10']:.4f} | "
        f"Utility={sab['composite_utility']:.4f}, WatchTime={sab['sim_watch_time']:.2f}, "
        f"eCPM={sab['sim_ecpm']:.3f}, Hate={sab['hate_rate']:.4f}, AdRatio={sab['ad_ratio']:.3f}, "
        f"Guardrails={report['guardrails']['all_passed']}"
    )


if __name__ == "__main__":
    main()
