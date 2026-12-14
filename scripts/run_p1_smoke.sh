#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:-configs/p1_smoke.yaml}"
RUNS_DIR="artifacts/smoke/p1_runs"

echo "=== [1/6] Verify eval_locked SHA256 integrity (local + v0.1-p0 Git anchor) ==="
uv run python -m eval_locked.verify_harness --verify
uv run python -c "from agent_harness.roles import verify_external_git_anchor; ok, d = verify_external_git_anchor('v0.1-p0'); assert ok, d; print('[git_anchor] PASS: v0.1-p0 anchor verified')"

echo "=== [2/6] Prepare P0 artifacts (synthetic data + RQ-VAE + frozen Simulator + GenRec-SFT) ==="
uv run python -m data.preprocess --config "${CONFIG}" --synthetic-smoke
uv run python -m models.rqvae.train_rqvae --config "${CONFIG}"
uv run python -m eval_locked.train_simulator --config "${CONFIG}"
uv run python -m models.genrec.train_sft --config "${CONFIG}"

echo "=== [3/6] Run P1 DPO Post-Training Smoke ==="
uv run python -m posttrain.train_posttrain --config "${CONFIG}" --method dpo

echo "=== [4/6] Run P1 GRPO Post-Training Smoke ==="
uv run python -m posttrain.train_posttrain --config "${CONFIG}" --method grpo

echo "=== [5/6] Run 3-Round Multi-Agent Auto Research (--mock-llm, --dry-run-git) ==="
rm -rf "${RUNS_DIR}"
uv run python -m agent_harness.orchestrator \
  --config "${CONFIG}" \
  --rounds 3 \
  --ablation full \
  --mock-llm \
  --dry-run-git \
  --runs-dir "${RUNS_DIR}"

echo "=== [6/6] Deterministic Trajectory Replay Verification ==="
uv run python -m agent_harness.replay --trajectory "${RUNS_DIR}/trajectory.jsonl"

echo "=== P1 smoke pipeline completed successfully ==="
