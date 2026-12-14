# AutoGenRec-Evo (P0 Foundation)

Generative Mix-Ranking Recommendation (`RQ-VAE` + `Decoder-only Transformer` + `Trie-Constrained Beam Search`) coupled with a guarded Auto Research Experiment Harness (`eval_locked/` SHA256 lock + Frozen Multi-Task PLE User Simulator + Git Keep/Revert loop).

Full research proposal: [docs/research_proposal.md](docs/research_proposal.md).

## Directory Layout

- `configs/` — YAML configs (`p0_smoke.yaml` for local CPU/MPS smoke, `p0_kuairand_4090.yaml` for real KuaiRand-Pure on RTX 4090).
- `data/preprocess.py` — Strict chronological 70/15/15 split + `is_rand=1` unbiased eval set for KuaiRand-Pure, plus `--synthetic-smoke` generator.
- `models/rqvae/` — 3-layer RQ-VAE with k-means init, collision-dedup `[c0, c1, c2, c3]`, and `<ORG>`/`<AD>` type tokens.
- `models/genrec/` — Scalable Decoder-only Transformer (`RMSNorm` + `SwiGLU` + Causal SDPA), `SemanticIDTrie`, Trie-Constrained Mix-Ranking Beam Search, and `train_sft.py`.
- `posttrain/` — P1 interface stubs for DPO / GRPO multi-objective post-training.
- `eval_locked/` — Read-only locked evaluation harness (`metrics.py`, `metrics_schema.json`, `user_simulator.py`, `train_simulator.py`, `verify_harness.py`, `manifest.sha256.json`).
- `agent_harness/run_experiment.py` — Outer-loop runner with pre/post SHA256 check, timeout fuse, `trajectory.jsonl` logging, and Keep / `git revert` decision logic.
- `scripts/run_p0_smoke.sh` — End-to-end local smoke script.
- `tests/` — Unit tests for tamper detection, RQ-VAE, Trie decoding, simulator guardrails, and Keep/Revert harness.

## Environment Setup (`uv`)

Python dependencies are managed via `uv` (`pyproject.toml` + `uv.lock`):

```bash
uv sync
```

## Quickstart: Local Synthetic Smoke (1–2 min on Mac CPU/MPS)

P0 foundation smoke:
```bash
bash scripts/run_p0_smoke.sh
```

P1 DPO/GRPO + 3-round Multi-Agent Auto Research smoke (`--mock-llm`):
```bash
bash scripts/run_p1_smoke.sh
```

P2 full comparison (B0 PLE + B1 SFT + B2 DPO/GRPO + A0~A3 ablations + 3 PNG figures + Case Studies):
```bash
bash scripts/run_p2_smoke.sh
```

Run unit tests:

```bash
uv run pytest -v
```

## Running on Real KuaiRand-Pure (1~4×RTX 4090 GPU)

1. Place KuaiRand-Pure CSV files (`log_standard*.csv`, `log_random*.csv`, `video_features_basic*.csv`, optional `user_features*.csv`) under `data/raw/KuaiRand-Pure/`.
2. Sync environment on the GPU machine (device auto-detects `cuda`):
   ```bash
   uv sync
   ```
3. Run P0 baseline + P1 DPO/GRPO + Multi-Agent Auto Research:
   ```bash
   uv run python -m eval_locked.verify_harness --verify
   uv run python -m data.preprocess --config configs/p1_kuairand_4090.yaml
   uv run python -m models.rqvae.train_rqvae --config configs/p1_kuairand_4090.yaml
   uv run python -m eval_locked.train_simulator --config configs/p1_kuairand_4090.yaml
   uv run python -m models.genrec.train_sft --config configs/p1_kuairand_4090.yaml
   uv run python -m posttrain.train_posttrain --config configs/p1_kuairand_4090.yaml --method grpo
   uv run python -m agent_harness.orchestrator --config configs/p1_kuairand_4090.yaml --rounds 20 --num-workers 4 --ablation full
   uv run python -m agent_harness.replay --trajectory artifacts/kuairand_4090/p1_runs/trajectory.jsonl
   ```
