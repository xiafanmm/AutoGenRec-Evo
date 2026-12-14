#!/usr/bin/env bash
# AutoGenRec-Evo RTX 5060 Ti 8GB (Blackwell sm_120) 单卡 0 成本联调/全流程入口
# 自动启用 --profile 8g（CUDA_VISIBLE_DEVICES=0、--min-vram-gb 7.0、configs/*_8g.yaml、断点续跑）
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${SCRIPT_DIR}/run_single_4090_full.sh" --profile 8g "$@"
