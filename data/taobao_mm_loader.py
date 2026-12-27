"""AutoGenRec-Evo v2.2: Taobao-MM (MUSE) <7 GB Streaming Loader & Zero-Leakage Slicer.

Verified first-hand HuggingFace schema (`TaoBao-MM/Taobao-MM`):
- `train/train-shard-000000.parquet`..`000160` & `test/test-shard-000000.parquet`..`000047`:
  - `129_1` (int64): User ID
  - `205` (int64): Target Item ID
  - `206` (int64): Target Item Category
  - `label_0` (list<int8>): One-hot [1, 0]=non-click, [0, 1]=click
  - `150_2_180` (list<int64>): User historical behavior item IDs (up to 1,000)
  - `151_2_180` (list<int64>): User historical behavior item categories (up to 1,000)
- `raw/scl_embedding_int8_p90.parquet` (5.25 GB):
  - `205` (int64): Item ID
  - `205_c` (list<int8>): 128-dim int8 SCL multimodal embedding
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

TAOBAO_MM_REPO_ID = "TaoBao-MM/Taobao-MM"
COL_USER_ID = "129_1"
COL_ITEM_ID = "205"
COL_ITEM_CAT = "206"
COL_LABEL = "label_0"
COL_HIST_ITEMS = "150_2_180"
COL_HIST_CATS = "151_2_180"
COL_SCL_EMB = "205_c"
SCL_EMB_DIM = 128
SCL_PARQUET_RELPATH = "raw/scl_embedding_int8_p90.parquet"

SLICE_WARM = 0
SLICE_LONG_TAIL = 1
SLICE_ZERO_SHOT_COLD = 2
SLICE_NAMES = {
    SLICE_WARM: "warm",
    SLICE_LONG_TAIL: "long_tail",
    SLICE_ZERO_SHOT_COLD: "zero_shot_cold",
}


@dataclass
class TaobaoMMDataset:
    """In-memory compact representation of a Taobao-MM subset (real or smoke)."""

    num_items: int  # compact item IDs are 1..num_items (0 is PAD)
    emb_dim: int
    item_embeddings: np.ndarray  # (num_items + 1, emb_dim) float32, row 0 = zeros
    item_has_scl: np.ndarray  # (num_items + 1,) bool
    train_item_counts: np.ndarray  # (num_items + 1,) int64, train target (205) counts
    train_seen_counts: np.ndarray  # (num_items + 1,) int64, train target + train history counts
    raw_to_compact: Dict[int, int]
    # Train arrays
    train_user_ids: np.ndarray  # (N_tr,) int64
    train_item_ids: np.ndarray  # (N_tr,) int64 in [1..num_items]
    train_hist_items: np.ndarray  # (N_tr, L) int64 in [0..num_items]
    train_labels: np.ndarray  # (N_tr,) float32 in {0.0, 1.0}
    # Test arrays
    test_user_ids: np.ndarray  # (N_te,) int64
    test_item_ids: np.ndarray  # (N_te,) int64 in [1..num_items]
    test_hist_items: np.ndarray  # (N_te, L) int64 in [0..num_items]
    test_labels: np.ndarray  # (N_te,) float32 in {0.0, 1.0}
    test_slices: np.ndarray  # (N_te,) int8 in {0=warm, 1=long_tail, 2=zero_shot_cold}
    metadata: Dict[str, Any]


def parse_click_labels(values: Sequence[Any] | np.ndarray) -> np.ndarray:
    """Convert Taobao-MM `label_0` ([1,0]->0, [0,1]->1) or scalar 0/1 to float32 array.

    Handles float one-hot (e.g. [0.2, 0.8] -> 1.0) and rejects None/NaN/empty/[0,0] cleanly.
    """
    n = len(values)
    out = np.zeros(n, dtype=np.float32)
    for idx, val in enumerate(values):
        if val is None:
            raise ValueError(f"Invalid label at row {idx}: None")
        if isinstance(val, (list, tuple, np.ndarray)):
            if len(val) == 0:
                raise ValueError(f"Invalid empty label list at row {idx}")
            if len(val) >= 2:
                v0, v1 = float(val[0]), float(val[1])
                if np.isnan(v0) or np.isnan(v1) or (v0 == 0.0 and v1 == 0.0):
                    raise ValueError(f"Invalid one-hot label at row {idx}: {val}")
                out[idx] = 1.0 if v1 > v0 else 0.0
            else:
                v0 = float(val[0])
                if np.isnan(v0):
                    raise ValueError(f"Invalid NaN label at row {idx}")
                out[idx] = 1.0 if v0 > 0.5 else 0.0
        else:
            vf = float(val)
            if np.isnan(vf):
                raise ValueError(f"Invalid NaN scalar label at row {idx}")
            out[idx] = 1.0 if vf > 0.5 else 0.0
    return out


def dequantize_and_l2_normalize_int8(arr: np.ndarray) -> np.ndarray:
    """Dequantize int8 SCL embeddings to float32 and L2-normalize each non-zero row."""
    x = np.asarray(arr, dtype=np.float32) / 127.0
    if x.ndim == 1:
        norm = float(np.linalg.norm(x))
        return (x / norm).astype(np.float32) if norm > 1e-6 else np.zeros_like(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    safe = np.where(norms > 1e-6, norms, 1.0)
    out = np.where(norms > 1e-6, x / safe, 0.0)
    return out.astype(np.float32, copy=False)


def download_taobao_mm_subset(
    dest_dir: str | Path,
    num_train_shards: int = 2,
    num_test_shards: int = 1,
    include_scl: bool = True,
    repo_id: str = TAOBAO_MM_REPO_ID,
) -> Dict[str, Any]:
    """Download a <7 GB Taobao-MM subset from HuggingFace (train/test shards + SCL parquet).

    Default disk footprint: 2 train shards (~0.70 GB) + 1 test shard (~0.34 GB)
    + `raw/scl_embedding_int8_p90.parquet` (~5.25 GB) = ~6.29 GB (< 7 GB).
    """
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "huggingface_hub is required for downloading Taobao-MM. "
            "Install with `pip install huggingface_hub pyarrow` or run with `--smoke`."
        ) from exc

    root = Path(dest_dir)
    root.mkdir(parents=True, exist_ok=True)
    train_paths: List[Path] = []
    for i in range(int(num_train_shards)):
        rel = f"train/train-shard-{i:06d}.parquet"
        p = hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=rel, local_dir=str(root))
        train_paths.append(Path(p))

    test_paths: List[Path] = []
    for j in range(int(num_test_shards)):
        rel = f"test/test-shard-{j:06d}.parquet"
        p = hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=rel, local_dir=str(root))
        test_paths.append(Path(p))

    scl_path: Optional[Path] = None
    if include_scl:
        p = hf_hub_download(
            repo_id=repo_id, repo_type="dataset", filename=SCL_PARQUET_RELPATH, local_dir=str(root)
        )
        scl_path = Path(p)

    return {"train_paths": train_paths, "test_paths": test_paths, "scl_path": scl_path}


def filter_scl_embedding_batches(
    batches: Iterable[Tuple[Sequence[int], Sequence[Sequence[int]]]],
    target_raw_item_ids: set[int] | np.ndarray,
    emb_dim: int = SCL_EMB_DIM,
) -> Dict[int, np.ndarray]:
    """Stream-filter `(item_ids, int8_vecs)` batches, keeping only `target_raw_item_ids`.

    Dequantizes int8 vectors and L2-normalizes to float32 in-flight to keep peak RAM < 4 GB.
    """
    wanted = {int(x) for x in target_raw_item_ids}
    if not wanted:
        return {}
    found: Dict[int, np.ndarray] = {}
    for item_ids, emb_rows in batches:
        if len(found) >= len(wanted):
            break
        ids_arr = np.asarray(item_ids, dtype=np.int64)
        keep_idx = [i for i, raw_id in enumerate(ids_arr.tolist()) if raw_id in wanted and raw_id not in found]
        if not keep_idx:
            continue
        raw_vecs = np.asarray([emb_rows[i] for i in keep_idx], dtype=np.int8)
        if raw_vecs.ndim != 2 or raw_vecs.shape[1] != int(emb_dim):
            raise ValueError(f"Expected SCL embedding shape (N, {emb_dim}), got {raw_vecs.shape}")
        normed = dequantize_and_l2_normalize_int8(raw_vecs)
        for local_i, src_i in enumerate(keep_idx):
            found[int(ids_arr[src_i])] = normed[local_i]
    return found


def stream_filter_scl_embeddings(
    scl_parquet_path: str | Path,
    target_raw_item_ids: set[int] | np.ndarray,
    batch_size: int = 65536,
    emb_dim: int = SCL_EMB_DIM,
) -> Dict[int, np.ndarray]:
    """Read `raw/scl_embedding_int8_p90.parquet` in pyarrow chunks with Arrow C++ `pc.is_in` filter."""
    try:
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError(
            "pyarrow is required to stream Taobao-MM parquet files. "
            "Install with `pip install pyarrow` or run with `--smoke`."
        ) from exc

    pf = pq.ParquetFile(str(scl_parquet_path))
    wanted = {int(x) for x in target_raw_item_ids}
    if not wanted:
        return {}
    wanted_pa = pa.array(sorted(wanted), type=pa.int64())

    def _iter_batches() -> Iterable[Tuple[Sequence[int], Sequence[Sequence[int]]]]:
        for rb in pf.iter_batches(batch_size=int(batch_size), columns=[COL_ITEM_ID, COL_SCL_EMB]):
            mask = pc.is_in(rb.column(0), value_set=wanted_pa)
            sub = rb.filter(mask)
            if sub.num_rows > 0:
                yield sub.column(0).to_numpy(zero_copy_only=False), sub.column(1).to_pylist()

    return filter_scl_embedding_batches(_iter_batches(), wanted, emb_dim=emb_dim)


def _safe_hist_tail(seq: Any, max_hist_len: int) -> List[int]:
    """Safely extract up to the last `max_hist_len` integer item IDs, handling None/NaN."""
    if seq is None or isinstance(seq, (float, np.floating)):
        return []
    n = len(seq)
    if n == 0:
        return []
    tail = seq[-max_hist_len:]
    out: List[int] = []
    for x in tail:
        if x is None:
            continue
        if isinstance(x, (float, np.floating)) and np.isnan(x):
            continue
        out.append(int(x))
    return out


def _encode_history_matrix(
    hist_series: Sequence[Any],
    raw_to_compact: Mapping[int, int],
    max_hist_len: int,
) -> np.ndarray:
    """Right-align (most recent `max_hist_len`) item IDs mapped via `raw_to_compact` (0=PAD)."""
    n = len(hist_series)
    L = max(1, int(max_hist_len))
    mat = np.zeros((n, L), dtype=np.int64)
    for row_idx, seq in enumerate(hist_series):
        tail = _safe_hist_tail(seq, L)
        if not tail:
            continue
        mapped = [raw_to_compact.get(rid, 0) for rid in tail]
        mat[row_idx, L - len(mapped) :] = mapped
    return mat


def _label_column_name(df: pd.DataFrame) -> str:
    for cand in (COL_LABEL, "clk", "label"):
        if cand in df.columns:
            return cand
    raise KeyError(f"Expected label column '{COL_LABEL}' (or 'clk'/'label'), got {list(df.columns)}")


def populate_scl_embeddings(
    raw_to_compact: Mapping[int, int],
    scl_emb_map: Optional[Mapping[int, np.ndarray]],
    num_items: int,
    emb_dim: int = SCL_EMB_DIM,
) -> Tuple[np.ndarray, np.ndarray]:
    """Assemble compact float32 L2-normalized SCL embedding table for `raw_to_compact`."""
    item_embeddings = np.zeros((int(num_items) + 1, int(emb_dim)), dtype=np.float32)
    item_has_scl = np.zeros(int(num_items) + 1, dtype=np.bool_)
    if not scl_emb_map:
        return item_embeddings, item_has_scl
    for raw_id, cid in raw_to_compact.items():
        vec = scl_emb_map.get(int(raw_id))
        if vec is not None:
            v = np.asarray(vec, dtype=np.float32)
            if v.shape == (int(emb_dim),):
                norm = float(np.linalg.norm(v))
                if norm > 1e-6:
                    item_embeddings[cid] = v / norm
                    item_has_scl[cid] = True
    return item_embeddings, item_has_scl


def build_taobao_mm_dataset_from_tables(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    scl_emb_map: Optional[Mapping[int, np.ndarray]] = None,
    max_items: int = 200000,
    max_hist_len: int = 50,
    long_tail_max_train_count: int = 2,
    emb_dim: int = SCL_EMB_DIM,
) -> TaobaoMMDataset:
    """Build zero-leakage compact Taobao-MM dataset from train/test DataFrames + SCL map.

    Strict invariance: train vocabulary IDs, train tensors, and `train_item_counts` depend
    ONLY on `train_df` (never on `test_df`), guaranteeing exact 0.0 counterfactual diff.
    """
    tr_label_col = _label_column_name(train_df)
    te_label_col = _label_column_name(test_df)

    # 1. Count item frequencies strictly on train targets (zero test touch)
    tr_raw_items = train_df[COL_ITEM_ID].to_numpy(dtype=np.int64)
    uniq_tr, cnt_tr = np.unique(tr_raw_items, return_counts=True)
    order_tr = np.lexsort((uniq_tr, -cnt_tr))
    train_cap = max(1, int(max_items * 0.85)) if int(max_items) >= 20 else int(max_items)
    kept_tr_raw = uniq_tr[order_tr[:train_cap]]

    train_raw_to_compact: Dict[int, int] = {}
    for raw_id in kept_tr_raw.tolist():
        train_raw_to_compact[int(raw_id)] = len(train_raw_to_compact) + 1

    # Add frequent train-history items within train_cap (still strictly train-only)
    if len(train_raw_to_compact) < train_cap and COL_HIST_ITEMS in train_df.columns:
        hist_counter: Dict[int, int] = {}
        for seq in train_df[COL_HIST_ITEMS]:
            for rid in _safe_hist_tail(seq, int(max_hist_len)):
                if rid not in train_raw_to_compact:
                    hist_counter[rid] = hist_counter.get(rid, 0) + 1
        for rid, _ in sorted(hist_counter.items(), key=lambda kv: (-kv[1], kv[0])):
            if len(train_raw_to_compact) >= train_cap:
                break
            train_raw_to_compact[rid] = len(train_raw_to_compact) + 1

    # Filter train rows to kept train target items
    tr_compact_all = np.array([train_raw_to_compact.get(int(x), 0) for x in tr_raw_items], dtype=np.int64)
    tr_keep = tr_compact_all > 0
    tr_df_f = train_df.loc[tr_keep].reset_index(drop=True)
    train_item_ids = tr_compact_all[tr_keep]
    train_user_ids = tr_df_f[COL_USER_ID].to_numpy(dtype=np.int64)
    train_labels = parse_click_labels(tr_df_f[tr_label_col].tolist())
    train_hist_items = (
        _encode_history_matrix(tr_df_f[COL_HIST_ITEMS].tolist(), train_raw_to_compact, max_hist_len)
        if COL_HIST_ITEMS in tr_df_f.columns
        else np.zeros((len(tr_df_f), max(1, int(max_hist_len))), dtype=np.int64)
    )

    # 2. Append test-only (zero-shot cold) items AFTER train_raw_to_compact
    raw_to_compact = dict(train_raw_to_compact)
    te_raw_items = test_df[COL_ITEM_ID].to_numpy(dtype=np.int64)
    uniq_te, cnt_te = np.unique(te_raw_items, return_counts=True)
    order_te = np.lexsort((uniq_te, -cnt_te))
    for raw_id in uniq_te[order_te].tolist():
        rid = int(raw_id)
        if rid not in raw_to_compact and len(raw_to_compact) < int(max_items):
            raw_to_compact[rid] = len(raw_to_compact) + 1

    num_items = len(raw_to_compact)
    train_item_counts = np.zeros(num_items + 1, dtype=np.int64)
    for raw_id, cnt in zip(uniq_tr.tolist(), cnt_tr.tolist()):
        cid = train_raw_to_compact.get(int(raw_id), 0)
        if cid > 0:
            train_item_counts[cid] = int(cnt)

    # B3: train_seen_counts includes BOTH train targets (205) AND train histories (150_2_180)
    train_seen_counts = train_item_counts.copy()
    if train_hist_items.size > 0:
        nz_hist = train_hist_items[train_hist_items > 0]
        if nz_hist.size > 0:
            hist_cnt = np.bincount(nz_hist, minlength=num_items + 1)
            train_seen_counts += hist_cnt[: num_items + 1]

    # Filter test rows to kept items & label exact Warm / Long-Tail / Zero-Shot Cold slices
    te_compact_all = np.array([raw_to_compact.get(int(x), 0) for x in te_raw_items], dtype=np.int64)
    te_keep = te_compact_all > 0
    te_df_f = test_df.loc[te_keep].reset_index(drop=True)
    test_item_ids = te_compact_all[te_keep]
    test_user_ids = te_df_f[COL_USER_ID].to_numpy(dtype=np.int64)
    test_labels = parse_click_labels(te_df_f[te_label_col].tolist())
    test_hist_items = (
        _encode_history_matrix(te_df_f[COL_HIST_ITEMS].tolist(), raw_to_compact, max_hist_len)
        if COL_HIST_ITEMS in te_df_f.columns
        else np.zeros((len(te_df_f), max(1, int(max_hist_len))), dtype=np.int64)
    )

    te_seen_counts = train_seen_counts[test_item_ids]
    test_slices = np.full(len(test_item_ids), SLICE_WARM, dtype=np.int8)
    test_slices[(te_seen_counts >= 1) & (te_seen_counts <= int(long_tail_max_train_count))] = SLICE_LONG_TAIL
    test_slices[te_seen_counts == 0] = SLICE_ZERO_SHOT_COLD

    # 3. Assemble compact float32 L2-normalized SCL embedding table
    item_embeddings, item_has_scl = populate_scl_embeddings(
        raw_to_compact=raw_to_compact, scl_emb_map=scl_emb_map, num_items=num_items, emb_dim=int(emb_dim)
    )

    slice_counts = {
        SLICE_NAMES[s]: int(np.sum(test_slices == s))
        for s in (SLICE_WARM, SLICE_LONG_TAIL, SLICE_ZERO_SHOT_COLD)
    }
    metadata = {
        "num_items": int(num_items),
        "num_train_vocab_items": int(len(train_raw_to_compact)),
        "num_test_only_cold_items": int(np.sum(train_seen_counts[1:] == 0)),
        "num_train_rows": int(len(train_item_ids)),
        "num_test_rows": int(len(test_item_ids)),
        "max_hist_len": int(max_hist_len),
        "long_tail_max_train_count": int(long_tail_max_train_count),
        "scl_coverage": round(float(item_has_scl[1:].mean()) if num_items > 0 else 0.0, 6),
        "train_ctr": round(float(train_labels.mean()) if len(train_labels) else 0.0, 6),
        "test_ctr": round(float(test_labels.mean()) if len(test_labels) else 0.0, 6),
        "test_slice_counts": slice_counts,
        "zero_test_leakage": True,
    }
    return TaobaoMMDataset(
        num_items=num_items,
        emb_dim=int(emb_dim),
        item_embeddings=item_embeddings,
        item_has_scl=item_has_scl,
        train_item_counts=train_item_counts,
        train_seen_counts=train_seen_counts,
        raw_to_compact=raw_to_compact,
        train_user_ids=train_user_ids,
        train_item_ids=train_item_ids,
        train_hist_items=train_hist_items,
        train_labels=train_labels,
        test_user_ids=test_user_ids,
        test_item_ids=test_item_ids,
        test_hist_items=test_hist_items,
        test_labels=test_labels,
        test_slices=test_slices,
        metadata=metadata,
    )


def _read_parquet_shards(
    paths: Sequence[Path],
    columns: Sequence[str],
    max_rows: Optional[int] = None,
    batch_size: int = 65536,
    max_hist_len: int = 50,
) -> pd.DataFrame:
    """Read Parquet shards incrementally, truncating `150_2_180` to `max_hist_len` inside each batch (B1)."""
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError(
            "pyarrow is required to read Taobao-MM parquet shards. "
            "Install with `pip install pyarrow` or run with `--smoke`."
        ) from exc

    frames: List[pd.DataFrame] = []
    remaining = int(max_rows) if max_rows is not None else None
    L = max(1, int(max_hist_len))
    for path in paths:
        pf = pq.ParquetFile(str(path))
        avail = set(pf.schema_arrow.names)
        use_cols = [c for c in columns if c in avail]
        for rb in pf.iter_batches(batch_size=int(batch_size), columns=use_cols):
            n_rows = rb.num_rows
            if remaining is not None and n_rows > remaining:
                rb = rb.slice(0, remaining)
                n_rows = rb.num_rows
            chunk: Dict[str, Any] = {}
            for col_name in use_cols:
                col = rb.column(rb.schema.get_field_index(col_name))
                if col_name == COL_HIST_ITEMS:
                    chunk[col_name] = [_safe_hist_tail(seq, L) for seq in col.to_pylist()]
                elif col_name in (COL_LABEL, "clk", "label"):
                    chunk[col_name] = parse_click_labels(col.to_pylist())
                else:
                    chunk[col_name] = col.to_numpy(zero_copy_only=False)
            frames.append(pd.DataFrame(chunk))
            if remaining is not None:
                remaining -= n_rows
                if remaining <= 0:
                    return pd.concat(frames, ignore_index=True)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=list(columns))


def load_taobao_mm_dataset(
    data_dir: str | Path,
    num_train_shards: int = 2,
    num_test_shards: int = 1,
    max_items: int = 200000,
    max_hist_len: int = 50,
    max_train_rows: Optional[int] = None,
    max_test_rows: Optional[int] = None,
    long_tail_max_train_count: int = 2,
    scl_batch_size: int = 65536,
    auto_download: bool = False,
) -> TaobaoMMDataset:
    """Load real Taobao-MM shards (<7 GB disk) with in-batch truncation & post-vocab SCL filter (<4 GiB RAM)."""
    root = Path(data_dir)
    train_paths = [root / f"train/train-shard-{i:06d}.parquet" for i in range(int(num_train_shards))]
    test_paths = [root / f"test/test-shard-{j:06d}.parquet" for j in range(int(num_test_shards))]
    scl_path = root / SCL_PARQUET_RELPATH

    missing = [p for p in (*train_paths, *test_paths, scl_path) if not p.exists()]
    if missing:
        if not auto_download:
            raise FileNotFoundError(
                f"Missing Taobao-MM parquet files (e.g. {missing[0]}). "
                "Pass auto_download=True or run with `--smoke`."
            )
        download_taobao_mm_subset(
            root, num_train_shards=num_train_shards, num_test_shards=num_test_shards, include_scl=True
        )

    need_cols = [COL_USER_ID, COL_ITEM_ID, COL_LABEL, COL_HIST_ITEMS]
    train_df = _read_parquet_shards(train_paths, need_cols, max_rows=max_train_rows, max_hist_len=max_hist_len)
    test_df = _read_parquet_shards(test_paths, need_cols, max_rows=max_test_rows, max_hist_len=max_hist_len)

    # B1: Build <=max_items compact vocab FIRST and release raw DataFrames BEFORE streaming SCL
    ds = build_taobao_mm_dataset_from_tables(
        train_df=train_df,
        test_df=test_df,
        scl_emb_map=None,
        max_items=int(max_items),
        max_hist_len=int(max_hist_len),
        long_tail_max_train_count=int(long_tail_max_train_count),
        emb_dim=SCL_EMB_DIM,
    )
    del train_df, test_df

    scl_map = stream_filter_scl_embeddings(
        scl_path, target_raw_item_ids=set(ds.raw_to_compact.keys()),
        batch_size=int(scl_batch_size), emb_dim=SCL_EMB_DIM,
    )
    ds.item_embeddings, ds.item_has_scl = populate_scl_embeddings(
        ds.raw_to_compact, scl_map, num_items=ds.num_items, emb_dim=SCL_EMB_DIM
    )
    ds.metadata["scl_coverage"] = round(float(ds.item_has_scl[1:].mean()) if ds.num_items > 0 else 0.0, 6)
    ds.metadata["source"] = "taobao_mm_real"
    ds.metadata["num_train_shards"] = int(num_train_shards)
    ds.metadata["num_test_shards"] = int(num_test_shards)
    return ds


def generate_synthetic_taobao_mm_smoke(
    num_items: int = 2000,
    num_users: int = 300,
    num_train: int = 6000,
    num_test: int = 2400,
    max_hist_len: int = 24,
    emb_dim: int = SCL_EMB_DIM,
    num_clusters: int = 16,
    seed: int = 42,
) -> TaobaoMMDataset:
    """Zero-network synthetic Taobao-MM generator (2k items, 128-d int8 SCL, 3 test slices)."""
    rng = np.random.default_rng(int(seed))
    n_items = int(num_items)
    n_users = int(num_users)
    d = int(emb_dim)
    k = max(4, int(num_clusters))

    # 1. Generate 3-level hierarchical 128-d multimodal vectors (macro + sub-style + fine attributes)
    centroids = rng.normal(0.0, 1.0, size=(k, d)).astype(np.float32)
    centroids /= np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-6)
    sub_basis = rng.normal(0.0, 1.0, size=(k * 4, d)).astype(np.float32)
    sub_basis /= np.maximum(np.linalg.norm(sub_basis, axis=1, keepdims=True), 1e-6)
    attr_basis = rng.normal(0.0, 1.0, size=(24, d)).astype(np.float32)
    attr_basis /= np.maximum(np.linalg.norm(attr_basis, axis=1, keepdims=True), 1e-6)
    item_clusters = rng.integers(0, k, size=n_items)
    item_subs = item_clusters * 4 + rng.integers(0, 4, size=n_items)
    item_attrs = rng.normal(0.0, 1.0, size=(n_items, 24)).astype(np.float32) @ attr_basis
    item_attrs /= np.maximum(np.linalg.norm(item_attrs, axis=1, keepdims=True), 1e-6)
    raw_vecs = centroids[item_clusters] + 0.45 * sub_basis[item_subs] + 0.45 * item_attrs
    raw_vecs /= np.maximum(np.linalg.norm(raw_vecs, axis=1, keepdims=True), 1e-6)
    int8_vecs = np.clip(np.round(raw_vecs * 127.0), -127, 127).astype(np.int8)
    norm_vecs = dequantize_and_l2_normalize_int8(int8_vecs)

    raw_item_ids = np.arange(100000, 100000 + n_items, dtype=np.int64)
    scl_map = {int(raw_item_ids[i]): norm_vecs[i] for i in range(n_items)}

    # Partition items: 55% warm, 22.5% long-tail (train count 1..2), 22.5% zero-shot cold (count 0)
    n_warm = max(20, int(n_items * 0.55))
    n_tail = max(10, int(n_items * 0.225))
    warm_idx = np.arange(0, n_warm)
    tail_idx = np.arange(n_warm, n_warm + n_tail)
    cold_idx = np.arange(n_warm + n_tail, n_items)

    # 2. User preferences & warm-only historical behavior sequences
    user_cluster = rng.integers(0, k, size=n_users)
    u_noise_scale = 0.20 / np.sqrt(float(d))
    user_pref = centroids[user_cluster] + u_noise_scale * rng.normal(0.0, 1.0, size=(n_users, d)).astype(np.float32)
    user_pref /= np.maximum(np.linalg.norm(user_pref, axis=1, keepdims=True), 1e-6)
    warm_by_cluster = [warm_idx[item_clusters[warm_idx] == c] for c in range(k)]

    user_histories: List[List[int]] = []
    for u in range(n_users):
        c = int(user_cluster[u])
        pool = warm_by_cluster[c] if len(warm_by_cluster[c]) > 0 else warm_idx
        n_pos_h = max(4, int(max_hist_len * 0.75))
        n_rnd_h = max(1, int(max_hist_len) - n_pos_h)
        h_idx = np.concatenate([rng.choice(pool, size=n_pos_h, replace=True), rng.choice(warm_idx, size=n_rnd_h, replace=True)])
        rng.shuffle(h_idx)
        user_histories.append(raw_item_ids[h_idx].tolist())

    def _sample_click(u_idx: int, it_idx: int) -> List[int]:
        sim = float(np.dot(user_pref[u_idx], norm_vecs[it_idx]))
        prob = 1.0 / (1.0 + np.exp(-6.0 * (sim - 0.35)))
        clk = 1 if rng.random() < prob else 0
        return [0, 1] if clk == 1 else [1, 0]

    # 3. Build train rows: exact 1..2 occurrences for tail_idx, >=3 for warm_idx, 0 for cold_idx
    tr_u, tr_i, tr_y, tr_h = [], [], [], []
    for it in tail_idx.tolist():
        cnt = int(rng.integers(1, 3))
        for _ in range(cnt):
            u = int(rng.integers(0, n_users))
            tr_u.append(1000 + u); tr_i.append(int(raw_item_ids[it]))
            tr_y.append(_sample_click(u, it)); tr_h.append(user_histories[u])
    rem_train = max(len(warm_idx) * 3, int(num_train) - len(tr_i))
    warm_draw = np.concatenate([np.repeat(warm_idx, 3), rng.choice(warm_idx, size=max(0, rem_train - len(warm_idx) * 3), replace=True)])
    rng.shuffle(warm_draw)
    for it in warm_draw.tolist():
        u = int(rng.integers(0, n_users))
        tr_u.append(1000 + u); tr_i.append(int(raw_item_ids[it]))
        tr_y.append(_sample_click(u, it)); tr_h.append(user_histories[u])

    # 4. Build test rows evenly across warm / long_tail / zero_shot_cold with per-user candidate lists
    te_u, te_i, te_y, te_h = [], [], [], []
    per_user_per_slice = max(4, int(num_test) // max(1, n_users * 3))
    for u in range(n_users):
        c = int(user_cluster[u])
        for pool in (warm_idx, tail_idx, cold_idx):
            same_c = pool[item_clusters[pool] == c]
            diff_c = pool[item_clusters[pool] != c]
            n_match = max(1, per_user_per_slice // 2)
            n_other = max(1, per_user_per_slice - n_match)
            chosen = np.concatenate([
                rng.choice(same_c if len(same_c) else pool, size=n_match, replace=True),
                rng.choice(diff_c if len(diff_c) else pool, size=n_other, replace=True),
            ])
            rng.shuffle(chosen)
            for it in chosen.tolist():
                te_u.append(1000 + u); te_i.append(int(raw_item_ids[it]))
                te_y.append(_sample_click(u, it)); te_h.append(user_histories[u])

    train_df = pd.DataFrame({COL_USER_ID: tr_u, COL_ITEM_ID: tr_i, COL_LABEL: tr_y, COL_HIST_ITEMS: tr_h})
    test_df = pd.DataFrame({COL_USER_ID: te_u, COL_ITEM_ID: te_i, COL_LABEL: te_y, COL_HIST_ITEMS: te_h})
    ds = build_taobao_mm_dataset_from_tables(
        train_df=train_df, test_df=test_df, scl_emb_map=scl_map,
        max_items=n_items + 10, max_hist_len=max_hist_len, long_tail_max_train_count=2, emb_dim=d,
    )
    ds.metadata["source"] = "taobao_mm_synthetic_smoke"
    return ds
