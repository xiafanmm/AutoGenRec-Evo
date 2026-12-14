#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:-configs/p0_smoke.yaml}"

echo "=== [1/5] Verify eval_locked SHA256 integrity ==="
uv run python -m eval_locked.verify_harness --verify

echo "=== [2/5] Preprocess synthetic smoke dataset ==="
uv run python -m data.preprocess --config "${CONFIG}" --synthetic-smoke

echo "=== [3/5] Train 3-layer RQ-VAE & export Semantic IDs ==="
uv run python -m models.rqvae.train_rqvae --config "${CONFIG}"

echo "=== [4/5] Train & freeze Multi-Task PLE User Simulator ==="
uv run python -m eval_locked.train_simulator --config "${CONFIG}"

echo "=== [5/5] Run 1 guarded outer-loop experiment (dry-run git) ==="
uv run python -m agent_harness.run_experiment \
  --config "${CONFIG}" \
  --dry-run-git \
  --hypothesis "P0 synthetic smoke baseline SFT"

echo "=== P0 smoke pipeline completed successfully ==="
