"""Fast pre-flight validator for raw KuaiRand-Pure CSV directory before RTX 4090 runs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import pandas as pd

REQUIRED_LOG_COL_GROUPS: List[Tuple[str, ...]] = [
    ("user_id",),
    ("video_id",),
    ("time_ms", "timestamp", "date"),
    ("is_click", "click"),
    ("play_time_ms", "play_time"),
    ("is_hate", "hate"),
]

REQUIRED_VIDEO_BASIC_COLS: List[Tuple[str, ...]] = [
    ("video_id",),
    ("video_type",),
    ("video_duration",),
]

LEAKAGE_STAT_PATTERNS = (
    "future_",
    "total_click",
    "click_cnt",
    "play_cnt",
    "like_cnt",
    "hate_cnt",
)


def _read_header(csv_path: Path) -> Tuple[List[str], int]:
    """Read only header + 5 sample rows for sub-second validation on multi-GB CSVs."""
    df = pd.read_csv(csv_path, nrows=5)
    return list(df.columns), len(df)


def _check_col_groups(
    cols: Sequence[str], required_groups: Sequence[Tuple[str, ...]], label: str
) -> List[str]:
    col_set = set(cols)
    errors: List[str] = []
    for grp in required_groups:
        if not any(c in col_set for c in grp):
            errors.append(f"{label}: missing required column (one of {list(grp)})")
    return errors


def validate_kuairand_raw_dir(raw_dir: str | Path) -> Tuple[bool, Dict[str, Any]]:
    """Validate raw KuaiRand-Pure CSV files, columns, and anti-leakage hygiene."""
    root = Path(raw_dir)
    errors: List[str] = []
    warnings: List[str] = []
    checked_files: Dict[str, List[str]] = {}

    if not root.exists() or not root.is_dir():
        return False, {
            "raw_dir": str(root),
            "ok": False,
            "errors": [f"Raw directory does not exist: {root}"],
            "warnings": [],
            "files": {},
        }

    std_files = sorted(root.glob("log_standard*.csv"))
    rand_files = sorted(root.glob("log_random*.csv"))
    video_basic_files = sorted(root.glob("video_features_basic*.csv"))
    video_stat_files = sorted(root.glob("video_features_statistic*.csv"))
    user_files = sorted(root.glob("user_features*.csv"))

    if not std_files:
        errors.append("Missing required standard interaction log: log_standard*.csv")
    if not rand_files:
        errors.append("Missing required random exposure log: log_random*.csv (needed for is_rand=1 OPE/calibration)")
    if not video_basic_files:
        errors.append("Missing required video basic features: video_features_basic*.csv")

    for group_name, files, req_cols in (
        ("log_standard", std_files, REQUIRED_LOG_COL_GROUPS),
        ("log_random", rand_files, REQUIRED_LOG_COL_GROUPS),
        ("video_features_basic", video_basic_files, REQUIRED_VIDEO_BASIC_COLS),
    ):
        checked_files[group_name] = [f.name for f in files]
        for fp in files:
            try:
                cols, sample_rows = _read_header(fp)
            except Exception as exc:
                errors.append(f"{fp.name}: unreadable CSV ({exc})")
                continue
            if sample_rows == 0:
                errors.append(f"{fp.name}: CSV has 0 data rows")
            errors.extend(_check_col_groups(cols, req_cols, fp.name))

            if group_name == "video_features_basic":
                suspicious = [
                    c for c in cols if any(pat in c.lower() for pat in LEAKAGE_STAT_PATTERNS)
                ]
                if suspicious:
                    errors.append(
                        f"{fp.name}: contains potential full-period leakage columns {suspicious}"
                    )

    if video_stat_files:
        warnings.append(
            f"Found full-period stat file(s) {[f.name for f in video_stat_files]} — "
            "data/preprocess.py intentionally ignores them to prevent future leakage."
        )
    if user_files:
        checked_files["user_features"] = [f.name for f in user_files]

    ok = len(errors) == 0
    return ok, {
        "raw_dir": str(root),
        "ok": ok,
        "errors": errors,
        "warnings": warnings,
        "files": checked_files,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-flight validator for raw KuaiRand-Pure CSV directory.")
    parser.add_argument(
        "--raw-dir",
        type=str,
        default="data/raw/KuaiRand-Pure",
        help="Path to raw KuaiRand-Pure CSV directory.",
    )
    args = parser.parse_args()

    ok, report = validate_kuairand_raw_dir(args.raw_dir)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if ok:
        print(f"[validate_kuairand] PASS: {args.raw_dir} is ready for preprocessing.")
        sys.exit(0)
    else:
        print(f"[validate_kuairand] FAIL: {len(report['errors'])} error(s) found.")
        sys.exit(1)


if __name__ == "__main__":
    main()
