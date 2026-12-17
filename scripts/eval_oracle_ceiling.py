"""CLI alias for Step 0 Frozen Simulator Oracle Upper-Bound Diagnosis."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.diagnose_oracle_upper_bound import (
    DEFAULT_BASELINE_UTILITY,
    DEFAULT_CANDIDATE_LAYOUTS,
    decide_recommended_action,
    diagnose_oracle_upper_bound,
    format_markdown_report,
    main,
)

__all__ = [
    "DEFAULT_BASELINE_UTILITY",
    "DEFAULT_CANDIDATE_LAYOUTS",
    "decide_recommended_action",
    "diagnose_oracle_upper_bound",
    "format_markdown_report",
    "main",
]

if __name__ == "__main__":
    main()
