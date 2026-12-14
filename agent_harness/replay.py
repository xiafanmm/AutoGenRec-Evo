"""Deterministic Eval Replay & Trajectory Integrity Verifier for trajectory.jsonl."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

from agent_harness.run_experiment import decide_keep_or_discard
from eval_locked.metrics import validate_metrics_report
from models.utils import load_json


def verify_trajectory(
    trajectory_path: str | Path,
    ad_ratio_bounds: Tuple[float, float] = (0.10, 0.20),
    min_utility_gain: float = 0.0,
) -> Tuple[bool, Dict[str, Any]]:
    """Replay every trajectory.jsonl record and verify metrics schema + decision determinism."""
    p = Path(trajectory_path)
    if not p.exists():
        return False, {"error": f"Trajectory file not found: {p}", "records": 0, "mismatches": []}

    records: List[Dict[str, Any]] = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    mismatches: List[str] = []
    verified_metrics = 0

    for idx, rec in enumerate(records):
        run_id = rec.get("run_id", f"idx_{idx}")
        ev = rec.get("eval_report", {})
        status = ev.get("status")
        recorded_decision = rec.get("decision")

        if status != "COMPLETED":
            if recorded_decision != "DISCARD":
                mismatches.append(f"{run_id}: non-completed status={status} must be DISCARD")
            continue

        if not (ev.get("anchor_verified") and ev.get("local_verified")):
            mismatches.append(f"{run_id}: COMPLETED record missing anchor/local verification flags")

        mpath = ev.get("metrics_path")
        if not mpath or not Path(mpath).exists():
            mismatches.append(f"{run_id}: metrics_path missing ({mpath})")
            continue

        metrics = load_json(mpath)
        try:
            validate_metrics_report(metrics)
            verified_metrics += 1
        except ValueError as exc:
            mismatches.append(f"{run_id}: schema validation failed: {exc}")
            continue

        replayed_decision, replayed_reason = decide_keep_or_discard(
            metrics=metrics,
            baseline_utility=rec.get("baseline_utility"),
            baseline_hate_rate=rec.get("baseline_hate_rate"),
            min_utility_gain=min_utility_gain,
            ad_ratio_bounds=ad_ratio_bounds,
        )
        if replayed_decision != recorded_decision:
            mismatches.append(
                f"{run_id}: decision mismatch (recorded={recorded_decision}, "
                f"replayed={replayed_decision}, reason={replayed_reason})"
            )

    summary = {
        "trajectory_path": str(p),
        "total_records": len(records),
        "verified_metrics_files": verified_metrics,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
        "passed": len(mismatches) == 0 and len(records) > 0,
    }
    return summary["passed"], summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify & replay AutoGenRec-Evo trajectory.jsonl.")
    parser.add_argument("--trajectory", type=str, required=True)
    args = parser.parse_args()

    ok, summary = verify_trajectory(args.trajectory)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
