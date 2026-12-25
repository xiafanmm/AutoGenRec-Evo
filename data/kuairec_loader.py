"""v1.5 Track B++: KuaiRec 2.0 Data Loader, Chinese Semantic Text Embeddings & Dense Oracle Evaluator.

Provides:
1. Auto-discovery / optional download of KuaiRec 2.0 (`small_matrix.csv`, `big_matrix.csv`,
   `kuairec_caption_category.csv`) and a realistic `--smoke` synthetic dense matrix generator.
2. Strict zero-leakage Cold-30% item masking + `(u, i)` pair de-overlapping from `small_matrix`
   (`cold_interactions_leaked == 0`, `small_matrix_pair_overlap == 0`).
3. High-entropy Chinese semantic text embeddings (frozen `BAAI/bge-small-zh-v1.5` when available,
   graceful offline/smoke fallback to char n-gram (1,3) TF-IDF + warm-fitted SVD) with 0 interaction touch.
4. Zero-IPS-variance exact ground-truth evaluation (`WatchRatio@10` & graded `NDCG@10`) directly
   on the 99.6% fully-observed `small_matrix`.
"""

from __future__ import annotations

import math
import os
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

REQUIRED_KUAIREC_FILES = ("small_matrix.csv", "big_matrix.csv", "kuairec_caption_category.csv")

KUAIREC_MIRROR_URLS = (
    "https://zenodo.org/records/12528589/files/KuaiRec%202.0.zip?download=1",
    "https://nas.chongminggao.top:4430/datasets/KuaiRec.zip",
)

KUAIREC_SEARCH_PATHS = (
    Path("data/raw/KuaiRec"),
    Path("data/raw/KuaiRec 2.0/data"),
    Path("data/raw/kuairec"),
    Path("/content/KuaiRec"),
    Path("/content/KuaiRec 2.0/data"),
)

_SMOKE_TOPICS = [
    ("美食烘焙", "甜品蛋糕", ["手工提拉米苏", "芝士舒芙蕾", "低糖全麦面包", "家常红烧肉", "川味麻婆豆腐", "手冲精品咖啡"]),
    ("健身瑜伽", "燃脂塑形", ["清晨核心拉伸", "十分钟马甲线", "哑铃居家上肢", "脊柱舒缓瑜伽", "高强度间歇跑", "肩颈体态矫正"]),
    ("数码评测", "硬件开箱", ["旗舰手机影像", "轻薄本续航测试", "机械键盘轴体", "降噪耳机听感", "掌机帧率对比", "显卡散热拆解"]),
    ("萌宠日常", "猫狗互动", ["布偶猫踩奶", "柯基短腿奔跑", "金毛接飞盘", "英短橘猫偷吃", "柴犬散步日常", "鹦鹉学说方言"]),
    ("旅行摄影", "风景攻略", ["川西雪山日出", "京都古寺红叶", "新疆伊犁草原", "海岛潜水实拍", "冰岛极光延时", "古镇夜景航拍"]),
    ("编程科普", "技术分享", ["深度学习推导", "并发编程实战", "编译器优化原理", "推荐系统架构", "数据库索引剖析", "算法竞赛思路"]),
    ("音乐翻唱", "乐器演奏", ["民谣吉他指弹", "钢琴即兴改编", "古筝国风合奏", "架子鼓节奏教学", "声乐气息训练", "爵士萨克斯独奏"]),
    ("游戏解说", "竞技攻略", ["开放世界速通", "战术射击复盘", "卡牌构筑思路", "格斗连招教学", "模拟经营布局", "独立游戏剧情"]),
    ("影视剪辑", "影评解读", ["科幻电影隐喻", "悬疑片细节梳理", "经典港片配乐", "动画分镜赏析", "纪录片幕后故事", "历史剧服化道"]),
    ("科普知识", "天文物理", ["黑洞吸积盘原理", "量子纠缠直观解释", "深海热泉生态", "古生物化石复原", "气象台风形成", "航天火箭回收"]),
]


def discover_kuairec_dir(
    raw_dir: Optional[str | Path] = None,
    require_caption: bool = True,
) -> Optional[Path]:
    """Auto-discover local KuaiRec 2.0 directory containing required CSV files."""
    req = REQUIRED_KUAIREC_FILES if require_caption else ("small_matrix.csv", "big_matrix.csv")
    candidates: List[Path] = []
    if raw_dir is not None:
        p = Path(raw_dir)
        candidates.extend([p, p / "data", p / "KuaiRec 2.0" / "data"])
    candidates.extend(KUAIREC_SEARCH_PATHS)
    for cand in candidates:
        if all((cand / fname).exists() for fname in req):
            return cand
    return None


def download_kuairec_dataset(
    dest_dir: str | Path,
    url: Optional[str] = None,
    timeout: int = 120,
) -> Path:
    """Download and safely extract KuaiRec 2.0 archive (env/CLI URL or official mirrors)."""
    target = Path(dest_dir)
    target.mkdir(parents=True, exist_ok=True)
    existing = discover_kuairec_dir(target, require_caption=True)
    if existing is not None:
        return existing

    urls: List[str] = []
    if url:
        urls.append(str(url))
    env_url = os.environ.get("KUAIREC_DOWNLOAD_URL", "").strip()
    if env_url and env_url not in urls:
        urls.append(env_url)
    for m_url in KUAIREC_MIRROR_URLS:
        if m_url not in urls:
            urls.append(m_url)

    zip_path = target / "KuaiRec2.zip"
    errors: List[str] = []
    for candidate_url in urls:
        try:
            req = urllib.request.Request(candidate_url, headers={"User-Agent": "AutoGenRec-Evo/1.5"})
            with urllib.request.urlopen(req, timeout=int(timeout)) as resp, open(zip_path, "wb") as fout:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    fout.write(chunk)
            with zipfile.ZipFile(zip_path, "r") as zf:
                want = set(REQUIRED_KUAIREC_FILES)
                extracted = 0
                for info in zf.infolist():
                    base = Path(info.filename).name
                    if base in want and not info.is_dir():
                        out_f = target / base
                        with zf.open(info, "r") as src, open(out_f, "wb") as dst:
                            while True:
                                buf = src.read(1024 * 1024)
                                if not buf:
                                    break
                                dst.write(buf)
                        extracted += 1
            if zip_path.exists():
                zip_path.unlink()
            found = discover_kuairec_dir(target, require_caption=True)
            if found is not None and extracted >= len(REQUIRED_KUAIREC_FILES):
                return found
            errors.append(f"{candidate_url}: archive missing required files {REQUIRED_KUAIREC_FILES}")
        except Exception as exc:
            if zip_path.exists():
                zip_path.unlink()
            errors.append(f"{candidate_url}: {type(exc).__name__}: {exc}")

    raise RuntimeError(
        f"Failed to download KuaiRec 2.0 into {target}. Attempts: {' | '.join(errors)}. "
        "Set KUAIREC_DOWNLOAD_URL or manually download KuaiRec 2.0.zip and place "
        "small_matrix.csv, big_matrix.csv, and kuairec_caption_category.csv in data/raw/KuaiRec/."
    )


def generate_synthetic_kuairec_smoke(
    output_dir: str | Path,
    num_users: int = 80,
    num_items: int = 180,
    seed: int = 42,
) -> Path:
    """Generate a KuaiRec 2.0 schema-compatible dense small_matrix + big_matrix + Chinese captions."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(seed))

    n_topics = len(_SMOKE_TOPICS)
    item_topics = np.arange(num_items, dtype=np.int64) % n_topics
    rng.shuffle(item_topics)

    # Rich, high-entropy Chinese caption/category/topic records (zero duplicate captions!)
    adjs = ["硬核", "治愈", "干货", "实测", "超详细", "零基础", "沉浸式", "独家", "保姆级", "高能"]
    styles = ["第一视角", "慢动作", "一镜到底", "深度解析", "新手必看", "周末vlog", "实验室实拍", "现场直击"]
    cap_rows: List[Dict[str, Any]] = []
    for iid in range(num_items):
        t_idx = int(item_topics[iid])
        cat1, cat2, phrases = _SMOKE_TOPICS[t_idx]
        p1 = phrases[iid % len(phrases)]
        p2 = phrases[(iid // len(phrases) + 1) % len(phrases)]
        adj = adjs[(iid * 7 + t_idx) % len(adjs)]
        sty = styles[(iid * 5 + t_idx) % len(styles)]
        cap_rows.append({
            "video_id": int(iid),
            "manual_cover_text": f"{adj}{p1}#{iid}",
            "caption": f"{adj}{sty}分享{p1}与{p2}技巧第{iid + 1}期，涵盖{cat1}{cat2}要点",
            "topic_tag": f"[{cat1},{cat2},{p1}]",
            "first_level_category_name": cat1,
            "second_level_category_name": cat2,
            "third_level_category_name": p1,
        })
    pd.DataFrame(cap_rows).to_csv(out / "kuairec_caption_category.csv", index=False)

    # Topic-grounded latent user preferences -> realistic correlated watch_ratio matrix
    u_pref = rng.normal(0.0, 1.0, size=(num_users, n_topics))
    i_quality = rng.normal(0.0, 0.35, size=num_items)

    # Dense small_matrix on first ~67% items (99.6% observed), mirroring real KuaiRec 3,327/10,728 structure
    n_small_items = max(30, int(round(num_items * 0.67)))
    s_u, s_i, s_wr, s_ts = [], [], [], []
    base_ts = 1_600_000_000
    for u in range(num_users):
        aff = u_pref[u, item_topics[:n_small_items]] + i_quality[:n_small_items]
        wr = np.clip(0.85 + 0.45 * aff + rng.normal(0.0, 0.15, size=n_small_items), 0.05, 3.5)
        keep = rng.random(n_small_items) < 0.996
        idx_k = np.flatnonzero(keep)
        s_u.append(np.full(len(idx_k), u, dtype=np.int64))
        s_i.append(idx_k.astype(np.int64))
        s_wr.append(np.round(wr[idx_k], 4))
        s_ts.append(base_ts + 500_000 + rng.integers(0, 100_000, size=len(idx_k)))
    small_df = pd.DataFrame({
        "user_id": np.concatenate(s_u), "video_id": np.concatenate(s_i),
        "watch_ratio": np.concatenate(s_wr), "timestamp": np.concatenate(s_ts),
    })
    small_df.to_csv(out / "small_matrix.csv", index=False)

    # Sparse big_matrix training log: small_matrix users interact with big-only items + big-only users cover all items
    b_rows: List[Dict[str, Any]] = []
    n_big_users = num_users * 3
    b_pref = np.vstack([u_pref, rng.normal(0.0, 1.0, size=(n_big_users - num_users, n_topics))])
    big_only_items = np.arange(n_small_items, num_items, dtype=np.int64)
    for u in range(n_big_users):
        pool = big_only_items if u < num_users else np.arange(num_items, dtype=np.int64)
        logits = 1.6 * b_pref[u, item_topics[pool]] + i_quality[pool]
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        n_hist = min(len(pool), int(rng.integers(14, 24)))
        chosen = rng.choice(pool, size=n_hist, replace=False, p=probs)
        ts_seq = base_ts + np.sort(rng.integers(0, 400_000, size=n_hist))
        for it, ts in zip(chosen.tolist(), ts_seq.tolist()):
            aff = float(b_pref[u, item_topics[it]] + i_quality[it])
            wr = float(np.clip(0.85 + 0.45 * aff + rng.normal(0.0, 0.15), 0.05, 3.5))
            b_rows.append({"user_id": int(u), "video_id": int(it), "watch_ratio": round(wr, 4), "timestamp": int(ts)})
    pd.DataFrame(b_rows).to_csv(out / "big_matrix.csv", index=False)
    return out


def load_kuairec_dataset(
    raw_dir: str | Path,
    max_big_rows: Optional[int] = None,
    require_captions: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Load KuaiRec 2.0 CSVs and remap to contiguous user_id / item_id indices."""
    rdir = Path(raw_dir)
    small_path = rdir / "small_matrix.csv"
    big_path = rdir / "big_matrix.csv"
    cap_path = rdir / "kuairec_caption_category.csv"
    if not small_path.exists() or not big_path.exists():
        raise FileNotFoundError(
            f"KuaiRec 2.0 files missing in {rdir} (expected small_matrix.csv & big_matrix.csv). "
            "Download KuaiRec 2.0 or pass --smoke for synthetic dense matrix mode."
        )
    if require_captions and not cap_path.exists():
        raise FileNotFoundError(
            f"KuaiRec 2.0 caption file missing: {cap_path}. "
            "Silent fallback to numeric ID strings is forbidden in non-smoke mode."
        )

    small_raw = pd.read_csv(small_path, usecols=lambda c: c in {"user_id", "video_id", "watch_ratio", "timestamp"})
    big_raw = pd.read_csv(
        big_path, usecols=lambda c: c in {"user_id", "video_id", "watch_ratio", "timestamp"},
        nrows=int(max_big_rows) if max_big_rows is not None else None,
    )
    cap_raw = pd.read_csv(cap_path, engine="python", on_bad_lines="skip") if cap_path.exists() else pd.DataFrame(columns=["video_id"])
    if require_captions and (len(cap_raw) == 0 or "video_id" not in cap_raw.columns):
        raise ValueError(f"KuaiRec 2.0 caption file {cap_path} is empty or missing required column 'video_id'.")

    small_raw["watch_ratio"] = pd.to_numeric(small_raw["watch_ratio"], errors="coerce").fillna(0.0).clip(0.0, 5.0)
    big_raw["watch_ratio"] = pd.to_numeric(big_raw["watch_ratio"], errors="coerce").fillna(0.0).clip(0.0, 5.0)

    all_users = sorted(set(small_raw["user_id"].astype(int).unique()).union(set(big_raw["user_id"].astype(int).unique())))
    all_videos = sorted(
        set(small_raw["video_id"].astype(int).unique())
        .union(set(big_raw["video_id"].astype(int).unique()))
        .union(set(pd.to_numeric(cap_raw["video_id"], errors="coerce").dropna().astype(int).unique()) if "video_id" in cap_raw.columns else set())
    )
    u_map = {u: idx for idx, u in enumerate(all_users)}
    v_map = {v: idx for idx, v in enumerate(all_videos)}

    def _remap(df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame({
            "user_id": df["user_id"].astype(int).map(u_map).astype(np.int64),
            "item_id": df["video_id"].astype(int).map(v_map).astype(np.int64),
            "watch_ratio": df["watch_ratio"].to_numpy(dtype=np.float32),
            "timestamp": pd.to_numeric(df["timestamp"], errors="coerce").fillna(0).astype(np.int64) if "timestamp" in df.columns else np.arange(len(df), dtype=np.int64),
        })
        return out

    small_df = _remap(small_raw)
    big_df = _remap(big_raw)

    if len(cap_raw) > 0 and "video_id" in cap_raw.columns:
        cap_c = cap_raw.copy()
        cap_c["video_id"] = pd.to_numeric(cap_c["video_id"], errors="coerce")
        cap_c = cap_c.dropna(subset=["video_id"]).copy()
        cap_c["video_id"] = cap_c["video_id"].astype(int)
        cap_c = cap_c.drop_duplicates(subset=["video_id"]).set_index("video_id").reindex(all_videos).reset_index()
        cap_c["item_id"] = np.arange(len(all_videos), dtype=np.int64)
    else:
        cap_c = pd.DataFrame({"video_id": all_videos, "item_id": np.arange(len(all_videos), dtype=np.int64)})

    n_su = int(small_df["user_id"].nunique())
    n_si = int(small_df["item_id"].nunique())
    density = float(len(small_df) / max(1, n_su * n_si))
    meta = {
        "raw_dir": str(rdir),
        "num_users": int(len(all_users)),
        "num_items": int(len(all_videos)),
        "small_users": n_su,
        "small_items": n_si,
        "small_rows": int(len(small_df)),
        "small_density": round(density, 6),
        "big_rows": int(len(big_df)),
        "has_caption_file": bool(cap_path.exists()),
    }
    return big_df, small_df, cap_c, meta


def split_kuairec_cold_items_and_mask(
    big_df: pd.DataFrame,
    small_df: pd.DataFrame,
    num_items: int,
    cold_ratio: float = 0.30,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, Dict[str, Any]]:
    """Mask 30% cold items in `small_matrix` AND strip all `(u,i)` pairs overlapping `small_matrix`."""
    rng = np.random.default_rng(int(seed))
    small_items = np.sort(small_df["item_id"].unique().astype(np.int64))
    n_cold = max(1, min(len(small_items) - 1, int(round(len(small_items) * float(cold_ratio)))))
    cold_ids = np.sort(rng.choice(small_items, size=n_cold, replace=False).astype(np.int64))
    cold_set = set(cold_ids.tolist())
    warm_small_ids = np.array([i for i in small_items.tolist() if i not in cold_set], dtype=np.int64)

    # Strictly strip BOTH cold items AND every (user_id, item_id) pair present in small_matrix
    # Vectorized int64 sorted search (avoids 4.68M Python set -> list RAM blowup on full KuaiRec 2.0!)
    n_mult = np.int64(int(num_items) + 1)
    small_keys_sorted = np.unique(
        small_df["user_id"].to_numpy(dtype=np.int64) * n_mult
        + small_df["item_id"].to_numpy(dtype=np.int64)
    )

    def _in_sorted_keys(keys: np.ndarray) -> np.ndarray:
        if len(small_keys_sorted) == 0 or len(keys) == 0:
            return np.zeros(len(keys), dtype=np.bool_)
        pos = np.searchsorted(small_keys_sorted, keys)
        clipped = np.minimum(pos, len(small_keys_sorted) - 1)
        return (pos < len(small_keys_sorted)) & (small_keys_sorted[clipped] == keys)

    big_u = big_df["user_id"].to_numpy(dtype=np.int64)
    big_i = big_df["item_id"].to_numpy(dtype=np.int64)
    big_keys = big_u * n_mult + big_i
    in_cold = np.isin(big_i, cold_ids)
    in_small = _in_sorted_keys(big_keys)
    keep_mask = (~in_cold) & (~in_small)
    warm_big = big_df.loc[keep_mask].sort_values("timestamp", kind="mergesort").reset_index(drop=True)

    wb_i = warm_big["item_id"].to_numpy(dtype=np.int64)
    wb_keys = warm_big["user_id"].to_numpy(dtype=np.int64) * n_mult + wb_i
    cold_leaked = int(np.isin(wb_i, cold_ids).sum()) if len(warm_big) > 0 else 0
    pair_overlap = int(_in_sorted_keys(wb_keys).sum()) if len(warm_big) > 0 else 0
    assert cold_leaked == 0 and pair_overlap == 0, f"KuaiRec leakage: cold={cold_leaked}, overlap={pair_overlap}"

    diag = {
        "cold_ratio": float(cold_ratio),
        "num_small_items": int(len(small_items)),
        "num_cold_items": int(len(cold_ids)),
        "num_warm_small_items": int(len(warm_small_ids)),
        "warm_big_train_rows": int(len(warm_big)),
        "cold_interactions_leaked": int(cold_leaked),
        "small_matrix_pair_overlap": int(pair_overlap),
    }
    return cold_ids, warm_small_ids, warm_big, diag


def _compose_chinese_text_corpus(
    caption_df: pd.DataFrame,
    num_items: int,
    min_valid_coverage: float = 0.50,
) -> Tuple[List[str], float]:
    """Compose real Chinese caption/category texts; strictly forbid silent numeric ID-string fallback."""
    text_cols = [
        c for c in (
            "manual_cover_text", "caption", "topic_tag",
            "first_level_category_name", "second_level_category_name", "third_level_category_name",
        )
        if c in caption_df.columns
    ]
    if not text_cols:
        raise ValueError(
            "caption_df contains none of the required Chinese text/category columns "
            "(manual_cover_text, caption, topic_tag, *_category_name). Refusing numeric ID fallback."
        )
    texts: List[str] = []
    valid_cnt = 0
    for idx in range(int(num_items)):
        if idx >= len(caption_df):
            texts.append("")
            continue
        row = caption_df.iloc[idx]
        parts = []
        for col in text_cols:
            val = row[col]
            if pd.notna(val):
                s = str(val).strip()
                if s and s.lower() not in ("nan", "none", "unknown", "[]"):
                    parts.append(s)
        if parts:
            valid_cnt += 1
            texts.append(" | ".join(parts))
        else:
            texts.append("")
    coverage = float(valid_cnt / max(1, int(num_items)))
    if coverage < float(min_valid_coverage):
        raise ValueError(
            f"Valid Chinese caption coverage too low ({coverage:.4f} < {min_valid_coverage:.2f}); "
            "refusing to silently encode empty/numeric ID placeholders."
        )
    return texts, coverage


def encode_kuairec_chinese_text_embeddings(
    caption_df: pd.DataFrame,
    num_items: int,
    warm_item_mask: Optional[np.ndarray] = None,
    encoder_mode: str = "auto",
    model_name: str = "BAAI/bge-small-zh-v1.5",
    dim: int = 64,
    seed: int = 42,
    min_valid_coverage: float = 0.50,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Build high-entropy Chinese semantic text embeddings with ZERO cold-interaction leakage."""
    texts, valid_cov = _compose_chinese_text_corpus(caption_df, num_items, min_valid_coverage=min_valid_coverage)
    warm_idx = np.flatnonzero(warm_item_mask) if warm_item_mask is not None else np.arange(num_items)
    if warm_idx.size < 2:
        warm_idx = np.arange(num_items)

    used_backend = "tfidf_char_ngram_svd"
    emb: Optional[np.ndarray] = None
    mode = str(encoder_mode).lower()

    if mode in ("auto", "bge"):
        try:
            from sentence_transformers import SentenceTransformer

            st_model = SentenceTransformer(model_name)
            raw_emb = st_model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
            raw_emb = np.asarray(raw_emb, dtype=np.float32)
            if raw_emb.shape[1] > int(dim) and len(warm_idx) >= int(dim) + 1:
                svd = TruncatedSVD(n_components=int(dim), random_state=int(seed))
                svd.fit(raw_emb[warm_idx])
                emb = svd.transform(raw_emb).astype(np.float32)
            else:
                emb = raw_emb
            used_backend = f"sentence_transformer:{model_name}"
        except Exception:
            if mode == "bge":
                raise
            emb = None

    if emb is None:
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=1, max_features=8192, sublinear_tf=True)
        vec.fit([texts[i] for i in warm_idx.tolist()])
        x_tfidf = vec.transform(texts)
        eff_dim = min(int(dim), max(2, min(x_tfidf.shape[1] - 1, len(warm_idx) - 1)))
        if x_tfidf.shape[1] > eff_dim and eff_dim >= 2:
            svd = TruncatedSVD(n_components=eff_dim, random_state=int(seed))
            svd.fit(x_tfidf[warm_idx])
            emb = svd.transform(x_tfidf).astype(np.float32)
        else:
            emb = x_tfidf.toarray().astype(np.float32)

    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb_norm = (emb / np.maximum(norms, 1e-6)).astype(np.float32)
    rounded = np.round(emb_norm, 4)
    n_unique = int(len({row.tobytes() for row in rounded}))
    diag = {
        "encoder_backend": used_backend,
        "embedding_dim": int(emb_norm.shape[1]),
        "num_items": int(num_items),
        "unique_embedding_count": n_unique,
        "unique_embedding_ratio": round(float(n_unique / max(1, num_items)), 6),
        "valid_text_coverage": round(float(valid_cov), 6),
        "interaction_data_touched": False,
    }
    return emb_norm, diag


def _build_small_matrix_lookup(
    small_df: pd.DataFrame, allowed_item_ids: Sequence[int] | np.ndarray
) -> Tuple[Dict[int, Dict[int, float]], Dict[int, float]]:
    allowed_set = {int(x) for x in np.asarray(allowed_item_ids, dtype=np.int64).tolist()}
    sub = small_df[small_df["item_id"].isin(allowed_set)]
    u_map: Dict[int, Dict[int, float]] = {}
    for uid, grp in sub.groupby("user_id"):
        u_map[int(uid)] = dict(zip(grp["item_id"].astype(int).tolist(), grp["watch_ratio"].astype(float).tolist()))
    return u_map, {}


def _graded_dcg(rels: Sequence[float]) -> float:
    return sum(float(r) / math.log2(pos + 2.0) for pos, r in enumerate(rels) if r > 0.0)


def _compute_per_user_dense_metrics(
    recommendations: Mapping[int, Sequence[int]],
    u_watch_map: Mapping[int, Mapping[int, float]],
    top_k: int = 10,
) -> Tuple[List[int], np.ndarray, np.ndarray]:
    k = max(1, int(top_k))
    users: List[int] = []
    wrs: List[float] = []
    ndcgs: List[float] = []
    for uid in sorted(int(u) for u in recommendations.keys()):
        gt = u_watch_map.get(uid)
        if not gt:
            continue
        rec_sl = [int(x) for x in list(recommendations[uid])[:k]]
        if not rec_sl:
            continue
        obs = [float(gt[iid]) for iid in rec_sl if iid in gt]
        wr_val = float(np.mean(obs)) if obs else 0.0
        rels = [float(gt.get(iid, 0.0)) for iid in rec_sl]
        dcg = _graded_dcg(rels)
        top_gt = sorted(gt.values(), reverse=True)[:k]
        idcg = _graded_dcg(top_gt)
        ndcg_val = dcg / idcg if idcg > 1e-12 else 0.0
        users.append(uid)
        wrs.append(wr_val)
        ndcgs.append(ndcg_val)
    return users, np.asarray(wrs, dtype=np.float64), np.asarray(ndcgs, dtype=np.float64)


def _boot_ci(arr: np.ndarray, n_bootstrap: int = 200, seed: int = 42) -> List[float]:
    if arr.size == 0:
        return [0.0, 0.0]
    if arr.size == 1:
        return [round(float(arr[0]), 6), round(float(arr[0]), 6)]
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, arr.size, size=(max(20, int(n_bootstrap)), arr.size))
    lo, hi = np.percentile(arr[idx].mean(axis=1), [2.5, 97.5])
    return [round(float(lo), 6), round(float(hi), 6)]


def evaluate_kuairec_dense_oracle(
    recommendations: Mapping[int, Sequence[int]],
    small_df: pd.DataFrame,
    allowed_item_ids: Sequence[int] | np.ndarray,
    top_k: int = 10,
    n_bootstrap: int = 200,
    seed: int = 42,
) -> Dict[str, Any]:
    """Zero-IPS-variance exact ground-truth evaluation directly on KuaiRec 99.6% `small_matrix`."""
    u_map, _ = _build_small_matrix_lookup(small_df, allowed_item_ids)
    users, wrs, ndcgs = _compute_per_user_dense_metrics(recommendations, u_map, top_k=top_k)
    return {
        "evaluation_mode": "exact_dense_ground_truth_zero_ope_variance",
        "num_eval_users": int(len(users)),
        "top_k": int(top_k),
        "watch_ratio_at_10": round(float(wrs.mean()) if wrs.size > 0 else 0.0, 6),
        "watch_ratio_ci_95": _boot_ci(wrs, n_bootstrap=n_bootstrap, seed=seed),
        "ndcg_at_10": round(float(ndcgs.mean()) if ndcgs.size > 0 else 0.0, 6),
        "ndcg_ci_95": _boot_ci(ndcgs, n_bootstrap=n_bootstrap, seed=seed + 1),
    }


def compare_kuairec_dense_paired(
    recs_a: Mapping[int, Sequence[int]],
    recs_b: Mapping[int, Sequence[int]],
    small_df: pd.DataFrame,
    allowed_item_ids: Sequence[int] | np.ndarray,
    top_k: int = 10,
    n_bootstrap: int = 200,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired user-level Bootstrap 95% CI comparing `recs_a - recs_b` on dense `small_matrix`."""
    u_map, _ = _build_small_matrix_lookup(small_df, allowed_item_ids)
    common = sorted({int(u) for u in recs_a.keys()}.intersection({int(u) for u in recs_b.keys()}))
    ra = {u: recs_a[u] for u in common}
    rb = {u: recs_b[u] for u in common}
    _, wr_a, nd_a = _compute_per_user_dense_metrics(ra, u_map, top_k=top_k)
    _, wr_b, nd_b = _compute_per_user_dense_metrics(rb, u_map, top_k=top_k)
    d_wr = wr_a - wr_b
    d_nd = nd_a - nd_b
    ci_wr = _boot_ci(d_wr, n_bootstrap=n_bootstrap, seed=seed)
    ci_nd = _boot_ci(d_nd, n_bootstrap=n_bootstrap, seed=seed + 1)
    return {
        "num_common_users": int(len(d_wr)),
        "delta_watch_ratio_at_10": round(float(d_wr.mean()) if d_wr.size > 0 else 0.0, 6),
        "delta_watch_ratio_ci_95": ci_wr,
        "sig_watch_gain": bool(ci_wr[0] > 0.0),
        "delta_ndcg_at_10": round(float(d_nd.mean()) if d_nd.size > 0 else 0.0, 6),
        "delta_ndcg_ci_95": ci_nd,
        "sig_ndcg_gain": bool(ci_nd[0] > 0.0),
    }
