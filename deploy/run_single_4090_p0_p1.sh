#!/usr/bin/env bash
# AutoGenRec-Evo 单卡 24G (RTX 4090) P0 + P1 分步安全启动脚本
# 硬约束：单卡优先 (CUDA_VISIBLE_DEVICES=0, --num-workers 1)，总预算上限 200 元 (~185 卡时 @ 1.08 元/卡时)
set -euo pipefail

# 强制单卡与低碎片显存分配
export CUDA_VISIBLE_DEVICES="0"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

# 默认参数（可通过环境变量或 CLI 参数覆盖）
STAGE="${STAGE:-all}" # preflight | p0 | p1_baseline | p1_research | replay | all
P0_CONFIG="${P0_CONFIG:-configs/p0_kuairand_4090.yaml}"
P1_CONFIG="${P1_CONFIG:-configs/p1_kuairand_4090.yaml}"
ROUNDS="${ROUNDS:-20}"
ABLATION="${ABLATION:-full}"
MAX_GPU_HOURS="${MAX_GPU_HOURS:-150.0}" # 预留 ~35h 调试缓冲（上限 185h / 200 元）
MOCK_LLM="${MOCK_LLM:-0}"
PRICE_PER_GPU_HOUR="1.08"

usage() {
  cat <<EOF
用法: bash deploy/run_single_4090_p0_p1.sh [选项]
  --stage <preflight|p0|p1_baseline|p1_research|replay|all>  执行阶段 (默认: all)
  --rounds <N>          P1 Auto Research 迭代轮数 (默认: 20；主探索推荐分批 20->80)
  --ablation <mode>     消融模式: full|no_skill|no_reflection|random (默认: full)
  --max-gpu-hours <H>   单次预算熔断上限，默认 150.0 (硬上限 185.0 / 200 元)
  --mock-llm            使用本地 MockLLMClient（不调用外部 LLM API）
  -h, --help            显示帮助
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage) STAGE="$2"; shift 2 ;;
    --rounds) ROUNDS="$2"; shift 2 ;;
    --ablation) ABLATION="$2"; shift 2 ;;
    --max-gpu-hours) MAX_GPU_HOURS="$2"; shift 2 ;;
    --mock-llm) MOCK_LLM="1"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[ERROR] 未知参数: $1" >&2; usage; exit 1 ;;
  esac
done

TS="$(date -u +%Y%m%dT%H%M%SZ)"
LOG_DIR="${REPO_ROOT}/logs/single_4090_${TS}"
mkdir -p "${LOG_DIR}"
RUN_START_TS="$(date +%s)"

log_cost_banner() {
  local step_name="$1"
  local est_hint="$2"
  local now_ts elapsed
  now_ts="$(date +%s)"
  elapsed=$((now_ts - RUN_START_TS))
  echo ""
  echo "========================================================================"
  echo "[$(date -u +%H:%M:%SZ)] 阶段: ${step_name}"
  echo "  设备锁定: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} | 单卡并发: --num-workers 1"
  echo "  预计耗时/费用: ${est_hint} | 预算熔断线: ${MAX_GPU_HOURS}h (上限 185h / 200 元)"
  awk -v e="${elapsed}" -v p="${PRICE_PER_GPU_HOUR}" \
    'BEGIN { printf "  本脚本累计耗时: %.2f h | 累计预估费用: %.2f 元\n", e/3600.0, (e/3600.0)*p }'
  echo "========================================================================"
}

run_logged() {
  local log_file="$1"
  shift
  echo "[CMD] $*"
  "$@" 2>&1 | tee -a "${LOG_DIR}/${log_file}"
}

step_preflight() {
  log_cost_banner "0. 上卡前环境/显存/数据/eval_locked 预检" "<1 分钟 / ~0.02 元"
  run_logged "00_preflight.log" uv run python deploy/check_gpu_env.py --config "${P1_CONFIG}" --min-vram-gb 22.0
}

step_p0() {
  log_cost_banner "1. P0 数据预处理 + RQ-VAE + Frozen Simulator + GenRec-SFT" "预计 3~6 h / 3.2~6.5 元"
  echo "[WARN] GenRec-SFT 当前配置为纯 FP32 + bs=256（峰值约 17.5~21.5 GB），请留意 nvidia-smi 显存水位。"
  run_logged "01_preprocess.log" uv run python -m data.preprocess --config "${P0_CONFIG}"
  run_logged "02_rqvae.log" uv run python -m models.rqvae.train_rqvae --config "${P0_CONFIG}"
  run_logged "03_simulator.log" uv run python -m eval_locked.train_simulator --config "${P0_CONFIG}"
  run_logged "04_genrec_sft.log" uv run python -m models.genrec.train_sft --config "${P0_CONFIG}"
  run_logged "05_verify_after_p0.log" uv run python -m eval_locked.verify_harness --verify
}

step_p1_baseline() {
  log_cost_banner "2. P1 DPO & GRPO 单跑基线（校准单轮耗时与显存）" "预计 1~2 h / 1.1~2.2 元"
  echo "[WARN] 若 GRPO 单跑耗时 > 12 分钟，请先复核 configs/p1_kuairand_4090.yaml 的 timeout_seconds=720。"
  run_logged "06_p1_dpo.log" uv run python -m posttrain.train_posttrain --config "${P1_CONFIG}" --method dpo
  run_logged "07_p1_grpo.log" uv run python -m posttrain.train_posttrain --config "${P1_CONFIG}" --method grpo
}

step_p1_research() {
  log_cost_banner "3. P1 Multi-Agent Auto Research (${ROUNDS} 轮, ablation=${ABLATION})" "约 0.2~0.4 h/轮"
  local extra_flags=()
  if [[ "${MOCK_LLM}" == "1" ]]; then
    extra_flags+=("--mock-llm")
  fi
  # 严格强制 --num-workers 1，防止单卡下 4 并发导致 OOM 或严重抢卡超时
  run_logged "08_p1_orchestrator_${ABLATION}.log" \
    uv run python -m agent_harness.orchestrator \
      --config "${P1_CONFIG}" \
      --rounds "${ROUNDS}" \
      --ablation "${ABLATION}" \
      --num-workers 1 \
      --max-gpu-hours "${MAX_GPU_HOURS}" \
      "${extra_flags[@]}"
}

step_replay() {
  log_cost_banner "4. 轨迹回放与 eval_locked 最终完整性校验" "<1 分钟 / ~0.02 元"
  local traj="artifacts/kuairand_4090/p1_runs/trajectory.jsonl"
  if [[ -f "${traj}" ]]; then
    run_logged "09_replay.log" uv run python -m agent_harness.replay --trajectory "${traj}"
  else
    echo "[WARN] 未找到轨迹文件 ${traj}，跳过回放。"
  fi
  run_logged "10_verify_final.log" uv run python -m eval_locked.verify_harness --verify
}

case "${STAGE}" in
  preflight)   step_preflight ;;
  p0)          step_preflight; step_p0 ;;
  p1_baseline) step_preflight; step_p1_baseline ;;
  p1_research) step_preflight; step_p1_research ;;
  replay)      step_replay ;;
  all)         step_preflight; step_p0; step_p1_baseline; step_p1_research; step_replay ;;
  *) echo "[ERROR] 无效 --stage: ${STAGE}" >&2; usage; exit 1 ;;
esac

TOTAL_SEC=$(( $(date +%s) - RUN_START_TS ))
awk -v e="${TOTAL_SEC}" -v p="${PRICE_PER_GPU_HOUR}" -v ld="${LOG_DIR}" \
  'BEGIN { printf "\n[DONE] 阶段执行完成 | 总耗时: %.2f h | 预估单卡费用: %.2f 元 | 日志目录: %s\n", e/3600.0, (e/3600.0)*p, ld }'
