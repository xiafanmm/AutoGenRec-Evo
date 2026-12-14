"""Locked offline ranking metrics (NDCG@10, HR@10, IPS-NDCG@10) and schema validator."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

SCHEMA_VERSION = "1.0"
SCHEMA_PATH = Path(__file__).with_name("metrics_schema.json")


def _dcg(relevances: Sequence[float]) -> float:
    return sum(
        (float(rel) / math.log2(idx + 2.0)) for idx, rel in enumerate(relevances) if rel > 0
    )


def compute_offline_metrics(
    recommendations: Mapping[int, Sequence[int]],
    test_df: pd.DataFrame,
    rand_df: pd.DataFrame | None = None,
    k: int = 10,
) -> Dict[str, float]:
    """Compute NDCG@K, HR@K on test_df and IPS-NDCG@K on unbiased rand_df (is_rand=1)."""
    # Build positive ground-truth sets per user from test_df (click == 1)
    pos_test = test_df[test_df["click"] > 0]
    gt_by_user: Dict[int, set[int]] = (
        pos_test.groupby("user_id")["item_id"].apply(set).to_dict()
        if len(pos_test) > 0
        else {}
    )

    ndcg_scores: List[float] = []
    hr_scores: List[float] = []
    for uid, gt_items in gt_by_user.items():
        if uid not in recommendations or not gt_items:
            continue
        rec_list = list(recommendations[uid])[:k]
        rels = [1.0 if item in gt_items else 0.0 for item in rec_list]
        dcg = _dcg(rels)
        idcg = _dcg([1.0] * min(len(gt_items), k))
        ndcg_scores.append(dcg / idcg if idcg > 0 else 0.0)
        hr_scores.append(1.0 if any(r > 0 for r in rels) else 0.0)

    # IPS-NDCG@K on is_rand == 1 unbiased evaluation logs
    ips_scores: List[float] = []
    if rand_df is not None and len(rand_df) > 0:
        pos_rand = rand_df[rand_df["click"] > 0]
        if len(pos_rand) > 0:
            for uid, grp in pos_rand.groupby("user_id"):
                if int(uid) not in recommendations:
                    continue
                rec_list = list(recommendations[int(uid)])[:k]
                # Map item -> inverse propensity weight (clipped for numerical stability)
                item_weights: Dict[int, float] = {}
                for row in grp.itertuples(index=False):
                    prop = max(float(getattr(row, "propensity", 1e-3)), 1e-4)
                    w = min(1.0 / prop, 1000.0)
                    item_weights[int(row.item_id)] = max(item_weights.get(int(row.item_id), 0.0), w)
                rels = [item_weights.get(int(it), 0.0) for it in rec_list]
                ideal_rels = sorted(item_weights.values(), reverse=True)[:k]
                dcg = _dcg(rels)
                idcg = _dcg(ideal_rels)
                ips_scores.append(dcg / idcg if idcg > 0 else 0.0)

    return {
        "ndcg_at_10": float(np.mean(ndcg_scores)) if ndcg_scores else 0.0,
        "hr_at_10": float(np.mean(hr_scores)) if hr_scores else 0.0,
        "ips_ndcg_at_10": float(np.mean(ips_scores)) if ips_scores else 0.0,
    }


def build_metrics_report(
    offline_metrics: Dict[str, float],
    sim_ab_result: Dict[str, Any],
    num_eval_users: int,
    top_k: int = 10,
    extra_meta: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Assemble canonical metrics_schema.json compliant dictionary."""
    meta = {
        "num_eval_users": int(num_eval_users),
        "top_k": int(top_k),
    }
    if extra_meta:
        meta.update(extra_meta)

    report = {
        "schema_version": SCHEMA_VERSION,
        "offline": {
            "ndcg_at_10": round(float(offline_metrics["ndcg_at_10"]), 6),
            "hr_at_10": round(float(offline_metrics["hr_at_10"]), 6),
            "ips_ndcg_at_10": round(float(offline_metrics["ips_ndcg_at_10"]), 6),
        },
        "simulated_ab": sim_ab_result["simulated_ab"],
        "guardrails": sim_ab_result["guardrails"],
        "meta": meta,
    }
    validate_metrics_report(report)
    return report


def validate_metrics_report(report: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Validate report structure against metrics_schema.json required keys and types."""
    errors: List[str] = []
    for key in ("schema_version", "offline", "simulated_ab", "guardrails", "meta"):
        if key not in report:
            errors.append(f"Missing top-level key: {key}")

    if "offline" in report:
        for k in ("ndcg_at_10", "hr_at_10", "ips_ndcg_at_10"):
            if k not in report["offline"] or not isinstance(report["offline"][k], (int, float)):
                errors.append(f"Invalid offline.{k}")

    if "simulated_ab" in report:
        sab = report["simulated_ab"]
        for k in ("composite_utility", "sim_watch_time", "sim_ecpm", "hate_rate", "ad_ratio"):
            if k not in sab or not isinstance(sab[k], (int, float)):
                errors.append(f"Invalid simulated_ab.{k}")
        ci = sab.get("ci_95", {})
        for k in ("composite_utility", "sim_watch_time", "sim_ecpm", "hate_rate", "ad_ratio"):
            if k not in ci or not isinstance(ci[k], list) or len(ci[k]) != 2:
                errors.append(f"Invalid simulated_ab.ci_95.{k}")

    if "guardrails" in report:
        gr = report["guardrails"]
        for k in ("ad_ratio_ok", "hate_rate_ok", "all_passed"):
            if k not in gr or not isinstance(gr[k], bool):
                errors.append(f"Invalid guardrails.{k}")

    if errors:
        raise ValueError("Metrics report schema validation failed: " + "; ".join(errors))
    return True, []
