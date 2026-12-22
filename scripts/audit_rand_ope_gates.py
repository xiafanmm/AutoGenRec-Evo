"""Gate -1 & Gate 0 (0-GPU): Propensity/Support Audit, Global Top-10 Floors & HistGBDT Cross-Fit DM.

Runs purely on CPU (0 GPU) before any v1.3 training:
1. Audits `rand_cal` / `rand_ope` item support coverage, Pearson chi-square uniformity, user exposure
   uniformity, and ESS anomaly z-scores (diagnosing why v1.2 SFT had ESS=582 vs 782).
2. Evaluates non-personalized Global Top-10 static floors (`rand_cal_eb_utility`, `popularity`,
   `watch_time`, `duration`) on `rand_ope` with exact locked AdRatio & non-consecutive ad guardrails.
3. Compares 5-Fold Cross-Fit `HistGBDT` DR Direct Model vs legacy `ridge_linear_independent` DM
   (both fitted strictly on `rand_cal`, zero `rand_ope`/`test` touch) on OOF residual variance and DR CI width.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from data.preprocess import generate_synthetic_smoke
from eval_ope.gate_audit import (
    audit_rand_support_and_propensity,
    build_global_top10_floor_recommendations,
)
from eval_ope.unbiased_ope import (
    evaluate_policy_unbiased_ope,
    fit_histgbdt_crossfit_direct_model,
    fit_independent_direct_model,
    load_rand_ope_readonly,
    select_eval_users,
)
from models.utils import load_config, load_json, save_json, set_seed


def run_gate0_audit(
    data_dir: Path,
    out_dir: Path,
    top_k: int = 10,
    target_ad_slots: int = 2,
    max_eval_users: Optional[int] = None,
    n_bootstrap: int = 200,
    min_ess: float = 20.0,
    n_folds: int = 5,
    max_iter: int = 60,
    seed: int = 42,
    extra_recs_by_arm: Optional[Mapping[str, Mapping[int, Sequence[int]]]] = None,
    utility_weights: Optional[Mapping[str, float]] = None,
) -> Dict[str, Any]:
    """Run complete 0-GPU Gate -1 & Gate 0 audit and save JSON + Markdown reports."""
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)

    items_df = pd.read_csv(data_dir / "items.csv")
    train_df = pd.read_csv(data_dir / "train_interactions.csv")
    test_df = pd.read_csv(data_dir / "test_interactions.csv")
    rand_cal_df = pd.read_csv(data_dir / "rand_cal_interactions.csv")
    rand_ope_df = load_rand_ope_readonly(data_dir)
    user_features = np.load(data_dir / "user_features.npy")
    item_features = np.load(data_dir / "item_features.npy")
    item_is_ad = items_df["is_ad"].to_numpy(dtype=np.int64)
    num_items = int(len(items_df))

    user_pool = sorted(
        set(rand_ope_df["user_id"].unique().tolist()).union(set(test_df["user_id"].unique().tolist()))
    )
    eval_users = select_eval_users(user_pool, max_users=max_eval_users, seed=seed)

    # Fit both independent DR Direct Models strictly on rand_cal (zero rand_ope / test touch)
    dm_ridge = fit_independent_direct_model(
        cal_df=rand_cal_df, user_features=user_features, item_features=item_features,
        item_is_ad=item_is_ad, top_k=top_k, utility_weights=utility_weights, source_split="rand_cal",
    )
    dm_histgbdt = fit_histgbdt_crossfit_direct_model(
        cal_df=rand_cal_df, user_features=user_features, item_features=item_features,
        item_is_ad=item_is_ad, top_k=top_k, utility_weights=utility_weights,
        n_folds=n_folds, max_iter=max_iter, seed=seed, source_split="rand_cal",
    )

    # Build Global Top-10 static floors strictly without touching rand_ope
    floor_modes = ("rand_cal_eb_utility", "popularity", "watch_time", "duration")
    recs_by_arm: Dict[str, Dict[int, List[int]]] = {}
    floor_meta: Dict[str, Any] = {}
    for fm in floor_modes:
        arm_name = f"global_top10_{fm}"
        recs, meta = build_global_top10_floor_recommendations(
            eval_users=eval_users, items_df=items_df, rand_cal_df=rand_cal_df, train_df=train_df,
            mode=fm, top_k=top_k, target_ad_slots=target_ad_slots, utility_weights=utility_weights,
        )
        recs_by_arm[arm_name] = recs
        floor_meta[arm_name] = meta
    if extra_recs_by_arm:
        for arm_name, recs in extra_recs_by_arm.items():
            recs_by_arm[arm_name] = {int(u): [int(x) for x in sl] for u, sl in recs.items()}

    support_audit = audit_rand_support_and_propensity(
        rand_cal_df=rand_cal_df, rand_ope_df=rand_ope_df, num_items=num_items,
        recommendations_by_arm=recs_by_arm, top_k=top_k, utility_weights=utility_weights,
    )

    # Evaluate every static floor + any supplied policy under both Ridge DM and Cross-Fit HistGBDT DM
    floor_eval: Dict[str, Any] = {}
    ridge_ci_widths: List[float] = []
    gbdt_ci_widths: List[float] = []
    for arm_name, recs in recs_by_arm.items():
        res_r = evaluate_policy_unbiased_ope(
            recommendations=recs, rand_ope_df=rand_ope_df, test_df=test_df, direct_model=dm_ridge,
            top_k=top_k, utility_weights=utility_weights, n_bootstrap=n_bootstrap, seed=seed, min_ess=min_ess,
        )
        res_g = evaluate_policy_unbiased_ope(
            recommendations=recs, rand_ope_df=rand_ope_df, test_df=test_df, direct_model=dm_histgbdt,
            top_k=top_k, utility_weights=utility_weights, n_bootstrap=n_bootstrap, seed=seed, min_ess=min_ess,
        )
        r_ci = res_r["item_utility"]["ci_95"]["dr"]
        g_ci = res_g["item_utility"]["ci_95"]["dr"]
        r_w = float(r_ci[1] - r_ci[0])
        g_w = float(g_ci[1] - g_ci[0])
        ridge_ci_widths.append(r_w)
        gbdt_ci_widths.append(g_w)
        floor_eval[arm_name] = {
            "meta": floor_meta.get(arm_name, {}),
            "ess": res_g["ess"],
            "ess_valid": res_g["ess_valid"],
            "item_snips": res_g["item_snips"],
            "item_snips_ci_95": res_g["item_utility"]["ci_95"]["snips"],
            "item_dr_ridge": res_r["item_dr"],
            "item_dr_ridge_ci_95": r_ci,
            "item_dr_histgbdt": res_g["item_dr"],
            "item_dr_histgbdt_ci_95": g_ci,
            "dr_ci_width_ridge": round(r_w, 6),
            "dr_ci_width_histgbdt": round(g_w, 6),
            "real_ndcg_at_10": res_g["real_test"]["ndcg_at_10"],
        }

    mean_r_w = float(np.mean(ridge_ci_widths)) if ridge_ci_widths else 0.0
    mean_g_w = float(np.mean(gbdt_ci_widths)) if gbdt_ci_widths else 0.0
    ci_reduction = (mean_r_w - mean_g_w) / max(mean_r_w, 1e-12)

    summary = {
        "seed": int(seed),
        "num_eval_users": int(len(eval_users)),
        "auto_loaded_recs_arms": [k for k in recs_by_arm.keys() if not k.startswith("global_top10_")],
        "support_audit": support_audit,
        "dm_comparison": {
            "ridge_provenance": dm_ridge.provenance,
            "histgbdt_provenance": dm_histgbdt.provenance,
            "histgbdt_oof": dm_histgbdt.oof_diagnostics,
            "mean_dr_ci_width_ridge": round(mean_r_w, 6),
            "mean_dr_ci_width_histgbdt": round(mean_g_w, 6),
            "ci_width_reduction_ratio": round(float(ci_reduction), 6),
        },
        "floors_and_arms": floor_eval,
    }
    save_json(summary, out_dir / "v13_gate0_audit.json")
    md_lines = [
        "# v1.3 Gate -1 & Gate 0 (0-GPU) Unbiased OPE Audit Report",
        "",
        f"- Eval users: `{len(eval_users)}` | `rand_cal` rows: `{support_audit['num_rand_cal_rows']}` | `rand_ope` rows: `{support_audit['num_rand_ope_rows']}`",
        f"- Support Pool Denominator Check: catalog=`{num_items}`, `rand_ope` positive support `|P|`=`{support_audit['support_pool_size_ope']}` "
        f"(mismatch=`{support_audit['support_denominator_mismatch']}`, nominal `1/N`=`{support_audit['nominal_propensity']:.6g}` vs pool `1/|P|`=`{support_audit['support_pool_propensity']:.6g}`)",
        f"- `rand_cal` positive support: `{support_audit['item_support_cal']['positive_support_items']}/{num_items}` "
        f"(zero-support={support_audit['item_support_cal']['zero_support_items']}, "
        f"chi2_p={support_audit['item_support_cal']['chi2_all_items']['p_value']:.4g})",
        f"- `rand_ope` user exposure mean±std: `{support_audit['user_exposure_ope']['mean_exposures_per_user']:.2f} ± {support_audit['user_exposure_ope']['std_exposures_per_user']:.2f}`",
        f"- Cross-Fit HistGBDT OOF R2: `{dm_histgbdt.oof_diagnostics['oof_utility_r2']:.4f}` | "
        f"Mean DR 95% CI width: Ridge=`{mean_r_w:.4f}` -> HistGBDT=`{mean_g_w:.4f}` (`{ci_reduction:+.1%}`)",
        "",
        "| Arm / Static Floor | ESS | item_snips (95% CI) | item_dr Ridge (95% CI) | item_dr HistGBDT (95% CI) | Zero-Supp Frac | Hit Z (All/Pool) | Dups | Real NDCG@10 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm_name, ev in floor_eval.items():
        aa = support_audit["arm_audits"].get(arm_name, {})
        sn_ci, dr_r, dr_g = ev["item_snips_ci_95"], ev["item_dr_ridge_ci_95"], ev["item_dr_histgbdt_ci_95"]
        md_lines.append(
            f"| {arm_name} | {ev['ess']:.1f} | {ev['item_snips']:.4f} [{sn_ci[0]:.3f}, {sn_ci[1]:.3f}] | "
            f"{ev['item_dr_ridge']:.4f} [{dr_r[0]:.3f}, {dr_r[1]:.3f}] | "
            f"{ev['item_dr_histgbdt']:.4f} [{dr_g[0]:.3f}, {dr_g[1]:.3f}] | "
            f"{aa.get('zero_support_cal_slate_frac', 0.0):.3f} | "
            f"{aa.get('hit_z_score', 0.0):+.2f}/{aa.get('hit_z_score_support_pool', 0.0):+.2f} | "
            f"{aa.get('duplicate_item_slots', 0)} | {ev['real_ndcg_at_10']:.4f} |"
        )
    (out_dir / "v13_gate0_audit.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary


def _discover_default_sft_recs(cfg: Dict[str, Any], data_dir: Path) -> Optional[Dict[str, Dict[int, List[int]]]]:
    """Auto-load saved SFT recommendations.json when --recs-json is omitted for ESS/support auditing."""
    candidates = [
        Path(cfg.get("paths", {}).get("genrec_dir", "")) / "recommendations.json",
        data_dir.parent / "genrec" / "recommendations.json",
    ]
    for cand in candidates:
        if cand.is_file():
            raw = load_json(cand)
            if isinstance(raw, dict) and raw:
                first_v = next(iter(raw.values()))
                if isinstance(first_v, list):
                    return {"sft_saved": {int(u): [int(x) for x in sl] for u, sl in raw.items()}}
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v1.3 Gate -1 & Gate 0 0-GPU OPE Audit.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--recs-json", type=str, default=None, help="Optional JSON mapping arm -> {uid: [items]}.")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--n-bootstrap", type=int, default=200)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--min-ess", type=float, default=20.0)
    args = parser.parse_args()

    cfg_path = args.config or ("configs/p1_smoke.yaml" if args.smoke else "configs/p1_kuairand_v11_4090.yaml")
    cfg = load_config(cfg_path)
    out_dir = Path(args.output_dir or ("artifacts/v13_gate0_smoke" if args.smoke else "artifacts/v13_gate0"))
    data_dir = Path(args.data_dir or (out_dir / "data" if args.smoke else cfg["paths"]["data_dir"]))
    if args.smoke and not (data_dir / "rand_ope_interactions.csv").exists():
        generate_synthetic_smoke(cfg, data_dir)

    extra_recs = load_json(args.recs_json) if args.recs_json else _discover_default_sft_recs(cfg, data_dir)
    max_u = int(cfg["genrec"].get("max_eval_users", 64)) if args.smoke else None
    summary = run_gate0_audit(
        data_dir=data_dir, out_dir=out_dir,
        top_k=int(cfg["genrec"].get("top_k", 10)),
        target_ad_slots=int(cfg["genrec"].get("target_ad_slots", 2)),
        max_eval_users=max_u, n_bootstrap=int(args.n_bootstrap), min_ess=float(args.min_ess),
        n_folds=3 if args.smoke else int(args.n_folds), max_iter=25 if args.smoke else 80,
        seed=int(cfg.get("seed", 42)), extra_recs_by_arm=extra_recs,
        utility_weights=cfg.get("simulator", {}).get("utility_weights"),
    )
    print((out_dir / "v13_gate0_audit.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
