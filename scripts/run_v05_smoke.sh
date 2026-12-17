#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:-configs/p2_smoke.yaml}"
OUT_DIR="artifacts/smoke/v05_ablation"
FIG_DIR="artifacts/smoke/v05_figures"

echo "=== [1/5] Verify eval_locked SHA256 integrity (local + v0.1-p0 Git anchor) ==="
uv run python -m eval_locked.verify_harness --verify
uv run python -c "from agent_harness.roles import verify_external_git_anchor; ok, d = verify_external_git_anchor('v0.1-p0'); assert ok, d; print('[git_anchor] PASS: v0.1-p0 anchor verified')"

echo "=== [2/5] Prepare P0 artifacts (synthetic data + RQ-VAE + frozen Simulator) ==="
uv run python -m data.preprocess --config "${CONFIG}" --synthetic-smoke
uv run python -m models.rqvae.train_rqvae --config "${CONFIG}"
uv run python -m eval_locked.train_simulator --config "${CONFIG}"

echo "=== [3/5] Run v0.5 Mini Smoke (code_edits + 2-seed 42,1024 + fair-round + Blind Judge B) ==="
rm -rf "${OUT_DIR}" "${FIG_DIR}"
uv run python -m scripts.run_p2_ablations \
  --config "${CONFIG}" \
  --stages all \
  --seeds 42,1024 \
  --rounds 3 \
  --with-blind-judge \
  --mock-llm \
  --dry-run-git \
  --output-dir "${OUT_DIR}"

echo "=== [4/5] Export Resume Figures & Case Studies (with Blind Judge B) ==="
uv run python -m scripts.export_resume_report \
  --summary "${OUT_DIR}/ablation_summary.json" \
  --output-dir "${FIG_DIR}"

echo "=== [5/5] Verify v0.5 Deliverables (code_patch_applied, paired_comparisons, blind_judge_b) ==="
uv run python - <<'PY'
import json
from pathlib import Path

out_dir = Path("artifacts/smoke/v05_ablation")
summary = json.loads((out_dir / "ablation_summary.json").read_text(encoding="utf-8"))

assert summary.get("fair_round") is not None, "Missing fair_round"
paired = summary.get("paired_comparisons", {})
assert "a3_vs_a0" in paired and "a3_vs_a2" in paired, f"Missing paired_comparisons: {paired.keys()}"
blind = summary.get("blind_judge_b", {})
assert blind.get("isolated_from_rl") is True, "Blind Judge B must be isolated_from_rl"
assert blind.get("num_systems_evaluated", 0) >= 4, f"Too few systems evaluated by Blind Judge B: {blind}"

# Check at least one real code_patch_applied=True in A3 trajectory
code_patches = 0
for tp in summary.get("trajectories", {}).get("a3", []):
    for line in Path(tp).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            if rec.get("code_patch_applied"):
                code_patches += 1
assert code_patches >= 1, "Expected at least 1 applied code_edit patch in A3 trajectory"

print(f"[v0.5 smoke] fair_round={summary['fair_round']}, code_patches_in_a3={code_patches}")
print(f"[v0.5 smoke] paired A3 vs A0: delta={paired['a3_vs_a0']['paired_delta_mean']:+.4f} (fair={paired['a3_vs_a0']['fair_round_paired_delta_mean']:+.4f})")
print(f"[v0.5 smoke] paired A3 vs A2: delta={paired['a3_vs_a2']['paired_delta_mean']:+.4f} (fair={paired['a3_vs_a2']['fair_round_paired_delta_mean']:+.4f})")
print(f"[v0.5 smoke] Blind Judge B ({blind['arch']}): Spearman rho={blind['spearman_rho']:.4f} over {blind['num_systems_evaluated']} systems")
PY

echo "=== v0.5 smoke pipeline completed successfully ==="
