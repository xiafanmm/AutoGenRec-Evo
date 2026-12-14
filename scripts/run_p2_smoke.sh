#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:-configs/p2_smoke.yaml}"
OUT_DIR="artifacts/smoke/p2_ablation"
FIG_DIR="artifacts/smoke/p2_figures"

echo "=== [1/4] Verify eval_locked SHA256 integrity (local + v0.1-p0 Git anchor) ==="
uv run python -m eval_locked.verify_harness --verify
uv run python -c "from agent_harness.roles import verify_external_git_anchor; ok, d = verify_external_git_anchor('v0.1-p0'); assert ok, d; print('[git_anchor] PASS: v0.1-p0 anchor verified')"

echo "=== [2/4] Prepare P0 artifacts (synthetic data + RQ-VAE + frozen Simulator) ==="
uv run python -m data.preprocess --config "${CONFIG}" --synthetic-smoke
uv run python -m models.rqvae.train_rqvae --config "${CONFIG}"
uv run python -m eval_locked.train_simulator --config "${CONFIG}"

echo "=== [3/4] Run P2 Full Comparison (B0 PLE, B1 SFT, B2 DPO/GRPO) + 4 Agent Ablations (A0~A3) ==="
rm -rf "${OUT_DIR}" "${FIG_DIR}"
uv run python -m scripts.run_p2_ablations \
  --config "${CONFIG}" \
  --stages all \
  --seeds 42 \
  --rounds 3 \
  --mock-llm \
  --dry-run-git \
  --output-dir "${OUT_DIR}"

echo "=== [4/4] Export Resume Figures (3 PNGs) & Case Studies ==="
uv run python -m scripts.export_resume_report \
  --summary "${OUT_DIR}/ablation_summary.json" \
  --output-dir "${FIG_DIR}"

echo "=== P2 smoke pipeline completed successfully ==="
ls -lh "${FIG_DIR}"
