"""v1.5 Track B++: KuaiRec 2.0 Real Chinese Semantic Cold-30% SID Benchmark (Zero OPE Variance).

Freezes KuaiRand-Pure Track B+ and evaluates Text-Semantic 4L Sinkhorn SID vs Random-ID vs
Uniform-Cold vs Text-kNN directly on KuaiRec 2.0's 99.6% fully-observed `small_matrix`:
- Strictly 0 cold-item interaction leakage & 0 `(u,i)` pair overlap with `small_matrix`.
- High-entropy Chinese text embeddings (`BAAI/bge-small-zh-v1.5` or offline char n-gram TF-IDF+SVD).
- v1.4.2 last-layer-only Sinkhorn Euclidean LETTER RQ-VAE with `<5%` pre-SFT collision fast-gate.
- Fair identical `renormalize_masked_log_softmax=True` Trie decoding for both SID & RID, plus
  exact zero-IPS-variance `Cold-30% WatchRatio@10` & graded `NDCG@10` with 3-Seed support.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from torch.utils.data import DataLoader, TensorDataset

from data.kuairec_loader import (
    compare_kuairec_dense_paired,
    discover_kuairec_dir,
    download_kuairec_dataset,
    encode_kuairec_chinese_text_embeddings,
    evaluate_kuairec_dense_oracle,
    generate_synthetic_kuairec_smoke,
    load_kuairec_dataset,
    split_kuairec_cold_items_and_mask,
)
from models.genrec.model import GenRecDecoder
from models.genrec.trie import SemanticIDTrie, trie_constrained_mix_decode_batch
from models.rqvae.letter_rqvae import train_letter_rqvae_pipeline
from models.rqvae.train_rqvae import BOS_TOKEN_ID, PAD_TOKEN_ID, assign_semantic_ids, generate_random_id_codes
from models.utils import (
    amp_autocast_context,
    build_adamw,
    build_dataloader_kwargs,
    configure_cuda_perf,
    load_json,
    resolve_device,
    save_json,
    set_seed,
)


def _build_warm_svd_targets(
    warm_big: pd.DataFrame, num_items: int, warm_mask: np.ndarray, collab_dim: int = 24, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """Build strictly warm-only collaborative SVD targets from positive `warm_big` watches."""
    pos = warm_big[warm_big["watch_ratio"] >= 0.8]
    if len(pos) < 10:
        pos = warm_big
    u_raw = pos["user_id"].to_numpy(dtype=np.int64)
    i_raw = pos["item_id"].to_numpy(dtype=np.int64)
    uniq_u, u_idx = np.unique(u_raw, return_inverse=True)
    n_u = max(1, len(uniq_u))
    if len(i_raw) >= 4 and n_u >= 2:
        mat = sparse.csr_matrix((np.ones(len(i_raw), dtype=np.float32), (i_raw, u_idx)), shape=(num_items, n_u))
        mat.data = np.log1p(mat.data)
        row_cnt = np.asarray(mat.sum(axis=1)).ravel()
        eff_d = min(int(collab_dim), max(2, min(num_items - 1, n_u - 1)))
        svd = TruncatedSVD(n_components=eff_d, random_state=int(seed)).fit_transform(mat).astype(np.float32)
    else:
        row_cnt = np.zeros(num_items, dtype=np.float32)
        svd = np.zeros((num_items, min(int(collab_dim), 4)), dtype=np.float32)
    active_warm = np.asarray(warm_mask, dtype=np.bool_) & (row_cnt > 0)
    norms = np.linalg.norm(svd, axis=1, keepdims=True)
    svd_norm = (svd / np.maximum(norms, 1e-6)).astype(np.float32)
    svd_norm[~active_warm] = 0.0
    return svd_norm, active_warm


def _build_subset_trie(sid_payload: Mapping[str, Any], allowed_ids: Sequence[int] | np.ndarray) -> SemanticIDTrie:
    allowed = {int(x) for x in np.asarray(allowed_ids, dtype=np.int64).tolist()}
    trie = SemanticIDTrie()
    for rec in sid_payload["items"].values():
        iid = int(rec["item_id"])
        if iid in allowed:
            trie.insert(rec["token_ids"], iid)
    return trie


def _build_user_histories_and_sequences(
    warm_big: pd.DataFrame,
    sid_items: Mapping[str, Mapping[str, Any]],
    max_history_items: int = 16,
    max_seq_len: int = 128,
    min_watch_ratio: float = 0.80,
) -> Tuple[Dict[int, List[int]], List[List[int]]]:
    """Build causal user token histories & SFT training windows strictly from `warm_big`."""
    pos = warm_big[warm_big["watch_ratio"] >= float(min_watch_ratio)]
    if len(pos) < 50:
        pos = warm_big
    pos = pos.sort_values("timestamp", kind="mergesort")
    histories: Dict[int, List[int]] = {}
    train_seqs: List[List[int]] = []
    for uid, grp in pos.groupby("user_id", sort=False):
        items = grp["item_id"].to_numpy(dtype=np.int64).tolist()
        toks = [BOS_TOKEN_ID]
        for iid in items[-max_history_items:]:
            rec = sid_items.get(str(int(iid)))
            if rec is not None:
                toks.extend(rec["token_ids"])
        histories[int(uid)] = toks
        if len(items) >= 2:
            seq = [BOS_TOKEN_ID]
            for iid in items[-(max_history_items + 2) :]:
                rec = sid_items.get(str(int(iid)))
                if rec is not None:
                    seq.extend(rec["token_ids"])
            if len(seq) > 2:
                train_seqs.append(seq[: max_seq_len + 1])
    return histories, train_seqs


def _train_kuairec_sft_decoder(
    train_seqs: Sequence[Sequence[int]],
    vocab_size: int,
    device: torch.device,
    d_model: int = 64,
    n_heads: int = 4,
    n_layers: int = 2,
    d_ff: int = 128,
    max_seq_len: int = 128,
    epochs: int = 4,
    batch_size: int = 32,
    lr: float = 1e-3,
    seed: int = 42,
) -> GenRecDecoder:
    """Train GenRecDecoder SFT strictly on masked warm_big positive sequences (zero simulator)."""
    set_seed(seed)
    model = GenRecDecoder(
        vocab_size=int(vocab_size), d_model=int(d_model), n_heads=int(n_heads),
        n_layers=int(n_layers), d_ff=int(d_ff), max_seq_len=int(max_seq_len),
        dropout=0.1, pad_token_id=PAD_TOKEN_ID,
    ).to(device)
    if not train_seqs:
        return model

    max_l = min(int(max_seq_len), max(len(s) - 1 for s in train_seqs))
    inps = np.full((len(train_seqs), max_l), PAD_TOKEN_ID, dtype=np.int64)
    tgts = np.full((len(train_seqs), max_l), PAD_TOKEN_ID, dtype=np.int64)
    for row_i, seq in enumerate(train_seqs):
        l = min(max_l, len(seq) - 1)
        inps[row_i, :l] = seq[:l]
        tgts[row_i, :l] = seq[1 : l + 1]

    ds = TensorDataset(torch.from_numpy(inps), torch.from_numpy(tgts))
    loader = DataLoader(ds, batch_size=int(batch_size), shuffle=True, **build_dataloader_kwargs(device, num_workers=0))
    opt = build_adamw(model.parameters(), lr=float(lr), weight_decay=0.01, device=device)
    use_cuda = device.type == "cuda"
    for _ in range(max(1, int(epochs))):
        model.train()
        for bx, by in loader:
            bx = bx.to(device, non_blocking=use_cuda)
            by = by.to(device, non_blocking=use_cuda)
            opt.zero_grad(set_to_none=True)
            with amp_autocast_context(device):
                _, loss = model(bx, targets=by)
            assert loss is not None
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    model.eval()
    return model


def _build_text_knn_and_uniform_recs(
    eval_users: Sequence[int],
    warm_big: pd.DataFrame,
    text_emb: np.ndarray,
    allowed_items: np.ndarray,
    top_k: int = 10,
    seed: int = 42,
) -> Tuple[Dict[int, List[int]], Dict[int, List[int]]]:
    """Build non-generative `text_knn` (warm-only user text centroid) & `uniform_random` baselines."""
    pos = warm_big[warm_big["watch_ratio"] >= 0.8]
    if len(pos) < 10:
        pos = warm_big
    u_items: Dict[int, List[int]] = pos.groupby("user_id")["item_id"].apply(list).to_dict() if len(pos) > 0 else {}
    global_cent = text_emb.mean(axis=0)
    global_cent = global_cent / max(float(np.linalg.norm(global_cent)), 1e-6)
    sub_emb = text_emb[allowed_items]
    rng = np.random.default_rng(int(seed))
    knn_recs: Dict[int, List[int]] = {}
    unif_recs: Dict[int, List[int]] = {}
    k = min(int(top_k), len(allowed_items))
    for uid in eval_users:
        hist = u_items.get(int(uid), [])
        if hist:
            cent = text_emb[np.asarray(hist, dtype=np.int64)].mean(axis=0)
            cent = cent / max(float(np.linalg.norm(cent)), 1e-6)
        else:
            cent = global_cent
        sc = sub_emb @ cent
        top_idx = np.argsort(-sc, kind="mergesort")[:k]
        knn_recs[int(uid)] = [int(allowed_items[j]) for j in top_idx.tolist()]
        unif_recs[int(uid)] = [int(x) for x in rng.choice(allowed_items, size=k, replace=False).tolist()]
    return knn_recs, unif_recs


def run_kuairec_single_seed(
    big_df: pd.DataFrame,
    small_df: pd.DataFrame,
    caption_df: pd.DataFrame,
    num_items: int,
    out_dir: Path,
    seed: int = 42,
    smoke: bool = False,
    cold_ratio: float = 0.30,
    max_collision_rate: float = 0.05,
    skip_collision_gate: bool = False,
    encoder_mode: str = "auto",
    meta_weight: float = 0.20,
    n_bootstrap: int = 200,
    device: torch.device | None = None,
) -> Dict[str, Any]:
    """Run one seed of KuaiRec 2.0 Cold-30% Text-Semantic 4L Sinkhorn SID vs Random-ID vs Uniform."""
    seed_dir = out_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    dev = device or resolve_device("auto")
    configure_cuda_perf(dev)

    # 1. Strict Cold-30% split + remove ALL cold items & ALL small_matrix (u,i) overlap from big_matrix
    cold_ids, warm_small_ids, warm_big, split_diag = split_kuairec_cold_items_and_mask(
        big_df, small_df, num_items=num_items, cold_ratio=cold_ratio, seed=seed
    )
    warm_mask = np.ones(num_items, dtype=np.bool_)
    warm_mask[cold_ids] = False

    # 2. High-entropy Chinese text embeddings + low-weight static non-interaction metadata (0 interaction touch)
    text_emb, text_diag = encode_kuairec_chinese_text_embeddings(
        caption_df, num_items=num_items, warm_item_mask=warm_mask,
        encoder_mode="tfidf" if smoke else encoder_mode, dim=32 if smoke else 64,
        seed=seed, meta_weight=float(meta_weight),
    )
    warm_svd, active_warm = _build_warm_svd_targets(
        warm_big, num_items=num_items, warm_mask=warm_mask, collab_dim=16 if smoke else 24, seed=seed
    )

    # 3. Train v1.4.2 last-layer-only Sinkhorn Euclidean LETTER RQ-VAE on Chinese text embeddings
    items_dir = seed_dir / "items_meta"
    items_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "item_id": np.arange(num_items, dtype=np.int64),
        "video_type": ["NORMAL"] * num_items,
        "is_ad": np.zeros(num_items, dtype=np.int64),
    }).to_csv(items_dir / "items.csv", index=False)

    cb_size = 64 if smoke else 128
    rq_cfg = {
        "seed": seed, "device": str(dev),
        "paths": {"data_dir": str(items_dir)},
        "rqvae": {
            "num_layers": 4, "codebook_size": cb_size,
            "hidden_dim": 64 if smoke else 128, "latent_dim": 32,
            "commitment_cost": 0.25, "sinkhorn_eps": 0.05, "sinkhorn_iters": 3,
            "batch_size": 32 if smoke else 256, "epochs": 80,
            "lr": 3e-3 if smoke else 2e-3, "kmeans_init": True,
        },
    }
    sid_rq_dir = seed_dir / "text_semantic_4l_sid" / "rqvae"
    rq_stats = train_letter_rqvae_pipeline(
        rq_cfg, symmetric_features=text_emb, warm_collab_targets=warm_svd,
        active_warm_mask=active_warm, cold_item_ids=cold_ids, output_dir=sid_rq_dir,
        lambda_cf=0.02, lambda_div=0.002, cf_tau=0.20,
        sinkhorn_last_layer_only=True, cf_warmup_frac=0.35,
    )
    raw_coll = float(rq_stats["raw_collision_rate"])
    coll_passed = bool(raw_coll < float(max_collision_rate))

    if (not coll_passed) and (not skip_collision_gate):
        return {
            "seed": int(seed), "early_stop_signal": "EARLY_STOPPED_COLLISION_GATE",
            "collision_gate": {"raw_collision_rate": raw_coll, "max_collision_rate": float(max_collision_rate), "passed": False},
            "split_diag": split_diag, "text_embedding_diag": text_diag, "rqvae_stats": rq_stats,
            "subsets": {}, "paired_comparisons": {},
        }

    # 4. Build Random-ID baseline with identical 4L codebook geometry & train SFT on warm_big
    sid_payload = load_json(sid_rq_dir / "semantic_ids.json")
    rid_codes = generate_random_id_codes(num_items, num_layers=4, codebook_size=cb_size, seed=seed)
    rid_payload, rid_stats = assign_semantic_ids(rid_codes, ["NORMAL"] * num_items, codebook_size=cb_size)

    eval_users = sorted(small_df["user_id"].unique().astype(int).tolist())
    if smoke:
        eval_users = eval_users[:48]
    max_seq = 96 if smoke else 128
    arm_models: Dict[str, Dict[str, Any]] = {}
    for arm_name, payload, r_st in (
        ("text_semantic_4l_sid", sid_payload, rq_stats),
        ("random_id_ablation", rid_payload, rid_stats),
    ):
        hist, seqs = _build_user_histories_and_sequences(
            warm_big, payload["items"], max_history_items=12 if smoke else 16, max_seq_len=max_seq
        )
        mdl = _train_kuairec_sft_decoder(
            seqs, vocab_size=int(payload["vocab_size"]), device=dev,
            d_model=48 if smoke else 128, n_heads=4, n_layers=2 if smoke else 4,
            d_ff=96 if smoke else 256, max_seq_len=max_seq,
            epochs=3 if smoke else 10, batch_size=32 if smoke else 64, lr=1e-3, seed=seed,
        )
        arm_models[arm_name] = {"sid": payload, "model": mdl, "hist": hist, "rq": r_st}

    # 5. Fair identical decoding (renorm=True for BOTH SID & RID) + exact dense small_matrix oracle eval
    small_all_ids = np.sort(small_df["item_id"].unique().astype(np.int64))
    subset_defs = [("cold_30", cold_ids), ("warm_70", warm_small_ids), ("full_small", small_all_ids)]
    subsets_res: Dict[str, Any] = {}
    paired_res: Dict[str, Any] = {}
    trie_ablation: Dict[str, Any] = {}

    for sub_name, sub_items in subset_defs:
        recs_sub: Dict[str, Dict[int, List[int]]] = {}
        eval_sub: Dict[str, Any] = {}
        knn_recs, unif_recs = _build_text_knn_and_uniform_recs(
            eval_users, warm_big, text_emb, sub_items, top_k=10, seed=seed
        )
        recs_sub["text_knn"] = knn_recs
        recs_sub["uniform_random"] = unif_recs

        for arm_name, pack in arm_models.items():
            trie = _build_subset_trie(pack["sid"], sub_items)
            u_ctx = {u: pack["hist"].get(u, [BOS_TOKEN_ID]) for u in eval_users}
            recs = trie_constrained_mix_decode_batch(
                model=pack["model"], user_contexts=u_ctx, trie=trie, top_k=10, beam_size=16,
                tokens_per_item=int(pack["sid"]["tokens_per_item"]), temperature=1.0,
                target_ad_slots=0, ad_slot_min=0, ad_slot_max=0, device=dev,
                prefill_batch_size=32, renormalize_masked_log_softmax=True,
            )
            recs_sub[arm_name] = recs
            if sub_name == "cold_30":
                recs_unren = trie_constrained_mix_decode_batch(
                    model=pack["model"], user_contexts=u_ctx, trie=trie, top_k=10, beam_size=16,
                    tokens_per_item=int(pack["sid"]["tokens_per_item"]), temperature=1.0,
                    target_ad_slots=0, ad_slot_min=0, ad_slot_max=0, device=dev,
                    prefill_batch_size=32, renormalize_masked_log_softmax=False,
                )
                trie_ablation[arm_name] = compare_kuairec_dense_paired(
                    recs, recs_unren, small_df, sub_items, top_k=10, n_bootstrap=n_bootstrap, seed=seed
                )

        for arm_name, recs in recs_sub.items():
            ev = evaluate_kuairec_dense_oracle(recs, small_df, sub_items, top_k=10, n_bootstrap=n_bootstrap, seed=seed)
            if arm_name in arm_models:
                ev["renormalize_masked_log_softmax"] = True
                ev["raw_collision_rate"] = float(arm_models[arm_name]["rq"].get("raw_collision_rate", 0.0))
            eval_sub[arm_name] = ev

        subsets_res[sub_name] = eval_sub
        paired_res[sub_name] = {
            "sid_minus_rid": compare_kuairec_dense_paired(
                recs_sub["text_semantic_4l_sid"], recs_sub["random_id_ablation"],
                small_df, sub_items, top_k=10, n_bootstrap=n_bootstrap, seed=seed,
            ),
            "sid_minus_uniform": compare_kuairec_dense_paired(
                recs_sub["text_semantic_4l_sid"], recs_sub["uniform_random"],
                small_df, sub_items, top_k=10, n_bootstrap=n_bootstrap, seed=seed,
            ),
            "sid_minus_text_knn": compare_kuairec_dense_paired(
                recs_sub["text_semantic_4l_sid"], recs_sub["text_knn"],
                small_df, sub_items, top_k=10, n_bootstrap=n_bootstrap, seed=seed,
            ),
        }

    cold_d_wr = float(paired_res["cold_30"]["sid_minus_rid"]["delta_watch_ratio_at_10"])
    sig = "PASSED_COLD_GATE" if (coll_passed and cold_d_wr > 0.0) else (
        "EARLY_STOPPED_COLLISION_GATE" if not coll_passed else "EARLY_STOPPED_COLD_SEED_NEGATIVE"
    )
    return {
        "seed": int(seed), "early_stop_signal": sig,
        "collision_gate": {"raw_collision_rate": raw_coll, "max_collision_rate": float(max_collision_rate), "passed": coll_passed},
        "split_diag": split_diag, "text_embedding_diag": text_diag,
        "rqvae_stats": rq_stats, "trie_renorm_ablation_cold_30": trie_ablation,
        "subsets": subsets_res, "paired_comparisons": paired_res,
    }


def run_v15_kuairec_suite(
    out_dir: Path,
    raw_dir: Optional[str | Path] = None,
    smoke: bool = False,
    seeds: Sequence[int] = (42,),
    cold_ratio: float = 0.30,
    max_collision_rate: float = 0.05,
    skip_collision_gate: bool = False,
    fast_gate_only: bool = False,
    encoder_mode: str = "auto",
    meta_weight: float = 0.20,
    n_bootstrap: int = 200,
    auto_download: bool = False,
    download_url: Optional[str] = None,
) -> Dict[str, Any]:
    """Run KuaiRec 2.0 Cold-30% Text-Semantic SID benchmark across 1..3 seeds with fast-gate early stop."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = resolve_device("auto")
    if smoke:
        data_dir = generate_synthetic_kuairec_smoke(out_dir / "synthetic_kuairec", num_users=64, num_items=180, seed=int(seeds[0]))
    else:
        found = discover_kuairec_dir(raw_dir, require_caption=True)
        if found is None and (auto_download or download_url):
            dest = Path(raw_dir) if raw_dir is not None else Path("data/raw/KuaiRec")
            found = download_kuairec_dataset(dest, url=download_url)
        if found is None:
            raise FileNotFoundError(
                f"KuaiRec 2.0 not found (checked raw_dir={raw_dir} and default paths; requires "
                "small_matrix.csv, big_matrix.csv, and kuairec_caption_category.csv). "
                "Pass --auto-download / --download-url / KUAIREC_DOWNLOAD_URL, or --smoke for synthetic mode."
            )
        data_dir = found

    big_df, small_df, cap_df, ds_meta = load_kuairec_dataset(data_dir, require_captions=True)
    seed_results: List[Dict[str, Any]] = []
    for idx, s in enumerate(seeds):
        res = run_kuairec_single_seed(
            big_df=big_df, small_df=small_df, caption_df=cap_df,
            num_items=int(ds_meta["num_items"]), out_dir=out_dir, seed=int(s),
            smoke=smoke, cold_ratio=cold_ratio, max_collision_rate=max_collision_rate,
            skip_collision_gate=skip_collision_gate, encoder_mode=encoder_mode,
            meta_weight=float(meta_weight), n_bootstrap=n_bootstrap, device=dev,
        )
        seed_results.append(res)
        if fast_gate_only and idx == 0 and res["early_stop_signal"] != "PASSED_COLD_GATE":
            break

    # Aggregate Cold-30% metrics across completed seeds
    valid_seeds = [r for r in seed_results if "cold_30" in r["subsets"]]
    agg: Dict[str, Any] = {}
    if valid_seeds:
        for arm in ("text_semantic_4l_sid", "random_id_ablation", "uniform_random", "text_knn"):
            wrs = [r["subsets"]["cold_30"][arm]["watch_ratio_at_10"] for r in valid_seeds]
            nds = [r["subsets"]["cold_30"][arm]["ndcg_at_10"] for r in valid_seeds]
            agg[arm] = {
                "cold_30_watch_ratio_mean": round(float(np.mean(wrs)), 6),
                "cold_30_watch_ratio_std": round(float(np.std(wrs)), 6),
                "cold_30_ndcg_mean": round(float(np.mean(nds)), 6),
                "cold_30_ndcg_std": round(float(np.std(nds)), 6),
            }
        d_rid = [r["paired_comparisons"]["cold_30"]["sid_minus_rid"]["delta_watch_ratio_at_10"] for r in valid_seeds]
        d_uni = [r["paired_comparisons"]["cold_30"]["sid_minus_uniform"]["delta_watch_ratio_at_10"] for r in valid_seeds]
        agg["delta_sid_minus_rid_watch_mean"] = round(float(np.mean(d_rid)), 6)
        agg["delta_sid_minus_uniform_watch_mean"] = round(float(np.mean(d_uni)), 6)

    # Aggregate overall signal across ALL completed seeds (never just seed_results[-1]!)
    if not seed_results:
        overall_sig = "NO_SEEDS"
    elif any(r["early_stop_signal"] == "EARLY_STOPPED_COLLISION_GATE" for r in seed_results):
        overall_sig = "EARLY_STOPPED_COLLISION_GATE"
    else:
        n_pos = sum(1 for r in seed_results if r["early_stop_signal"] == "PASSED_COLD_GATE")
        mean_d = float(agg.get("delta_sid_minus_rid_watch_mean", 0.0))
        if mean_d > 0.0 and n_pos > len(seed_results) / 2.0:
            overall_sig = "PASSED_COLD_GATE"
        else:
            overall_sig = "EARLY_STOPPED_COLD_SEED_NEGATIVE"
    summary = {
        "version": "v1.5-track-b-kuairec-cold-sid",
        "mode": "smoke" if smoke else "kuairec2",
        "dataset_meta": ds_meta,
        "seeds_requested": [int(s) for s in seeds],
        "seeds_completed": [int(r["seed"]) for r in seed_results],
        "seeds_passed_cold_gate": int(sum(1 for r in seed_results if r["early_stop_signal"] == "PASSED_COLD_GATE")),
        "early_stop_signal": overall_sig,
        "aggregate_cold_30": agg,
        "per_seed": seed_results,
    }
    save_json(summary, out_dir / "v15_kuairec_cold_sid_summary.json")

    lines = [
        "# v1.5 Track B++: KuaiRec 2.0 Cold-30% Text-Semantic SID Report (Zero OPE Variance)",
        "",
        f"- Mode: `{summary['mode']}` | Small Matrix Density: `{ds_meta['small_density']:.4f}` "
        f"(`{ds_meta['small_users']}×{ds_meta['small_items']}`) | Signal: **`{overall_sig}`**",
    ]
    for r in seed_results:
        cg = r["collision_gate"]
        td = r["text_embedding_diag"]
        sd = r["split_diag"]
        lines.append(
            f"- Seed `{r['seed']}`: signal=`{r['early_stop_signal']}`, `raw_collision_rate={cg['raw_collision_rate']:.4f}`, "
            f"`encoder={td['encoder_backend']}`, `unique_emb={td['unique_embedding_ratio']:.4f}` "
            f"(text_only=`{td.get('text_only_unique_ratio', td['unique_embedding_ratio']):.4f}`, meta_fused=`{td.get('static_meta_fused', False)}`), "
            f"`cold_leaked={sd['cold_interactions_leaked']}`, `small_overlap={sd['small_matrix_pair_overlap']}`"
        )
        if "cold_30" in r["subsets"]:
            lines.extend(["", "| Subset | Arm | WatchRatio@10 | Graded NDCG@10 |", "| --- | --- | ---: | ---: |"])
            for sub in ("cold_30", "warm_70", "full_small"):
                for arm in ("text_semantic_4l_sid", "random_id_ablation", "uniform_random", "text_knn"):
                    ev = r["subsets"][sub][arm]
                    lines.append(f"| {sub} | {arm} | {ev['watch_ratio_at_10']:.4f} | {ev['ndcg_at_10']:.4f} |")
    (out_dir / "v15_kuairec_cold_sid_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v1.5 Track B++ KuaiRec 2.0 Cold-30% Text-Semantic SID.")
    parser.add_argument("--raw-dir", type=str, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--seeds", type=str, default="42")
    parser.add_argument("--cold-ratio", type=float, default=0.30)
    parser.add_argument("--max-collision-rate", type=float, default=0.05)
    parser.add_argument("--skip-collision-gate", action="store_true")
    parser.add_argument("--fast-gate-only", action="store_true")
    parser.add_argument("--encoder-mode", type=str, default="auto", choices=("auto", "bge", "tfidf"))
    parser.add_argument("--meta-weight", type=float, default=0.20)
    parser.add_argument("--n-bootstrap", type=int, default=200)
    parser.add_argument("--auto-download", action="store_true")
    parser.add_argument("--download-url", type=str, default=None)
    args = parser.parse_args()

    out_dir = Path(args.output_dir or ("artifacts/v15_kuairec_smoke" if args.smoke else "artifacts/v15_kuairec"))
    seeds = [int(x.strip()) for x in str(args.seeds).split(",") if x.strip()]
    run_v15_kuairec_suite(
        out_dir=out_dir, raw_dir=args.raw_dir, smoke=bool(args.smoke), seeds=seeds,
        cold_ratio=float(args.cold_ratio), max_collision_rate=float(args.max_collision_rate),
        skip_collision_gate=bool(args.skip_collision_gate), fast_gate_only=bool(args.fast_gate_only),
        encoder_mode=str(args.encoder_mode), meta_weight=float(args.meta_weight),
        n_bootstrap=int(args.n_bootstrap), auto_download=bool(args.auto_download), download_url=args.download_url,
    )
    print((out_dir / "v15_kuairec_cold_sid_report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
