#!/usr/bin/env bash
# AutoGenRec-Evo 单卡 24G (RTX 4090) P0 + P1 + P2 全流程断点续跑启动脚本
# 硬约束：CUDA_VISIBLE_DEVICES=0、--num-workers 1、总预算上限 200 元 (~185 卡时 @ 1.08 元/卡时)
set -euo pipefail

export CUDA_VISIBLE_DEVICES="0"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

# 默认参数
PROFILE="${PROFILE:-24g}" # 24g (RTX 4090) | 8g (RTX 5060 Ti 8GB)
STAGE="${STAGE:-all}" # preflight | p0 | p1 | p2 | report | all
P0_CONFIG="${P0_CONFIG:-}"
P1_CONFIG="${P1_CONFIG:-}"
P2_CONFIG="${P2_CONFIG:-}"
MIN_VRAM_GB="${MIN_VRAM_GB:-}"
P1_ROUNDS="${P1_ROUNDS:-60}"
P2_STAGES="${P2_STAGES:-all}"            # 传给 run_p2_ablations.py --stages
P2_SEEDS="${P2_SEEDS:-42,1024,2026}"     # 3-seed 默认配置
P2_ROUNDS="${P2_ROUNDS:-25}"             # 每组消融轮数
WITH_BLIND_JUDGE="${WITH_BLIND_JUDGE:-1}" # 默认开启独立异构盲评裁判 B (DCNv2-CrossNet+ResGLU)
FAIR_ROUND="${FAIR_ROUND:-}"             # 可选：显式指定同预算公平截断轮次（留空默认 min(rounds)）
MAX_GPU_HOURS="${MAX_GPU_HOURS:-150.0}"  # 预留 ~35h 调试缓冲（硬上限 185h / 200 元）
MOCK_LLM="${MOCK_LLM:-0}"
FORCE_RERUN="${FORCE_RERUN:-0}"
RESET_STATE="${RESET_STATE:-0}"
STATE_DIR="${STATE_DIR:-}"
P2_OUT_DIR="${P2_OUT_DIR:-}"
FIGURES_DIR="${FIGURES_DIR:-reports/figures}"
PRICE_PER_GPU_HOUR="${PRICE_PER_GPU_HOUR:-}"

usage() {
  cat <<EOF
用法: bash deploy/run_single_4090_full.sh [选项]
  --profile <24g|8g>     显存档位：24g (RTX 4090, 默认) 或 8g (RTX 5060 Ti 8GB)
  --stage <preflight|p0|p1|p2|report|all>  执行阶段 (默认: all)
  --p1-rounds <N>        P1 Auto Research 主探索轮数 (默认: 60)
  --p2-stages <list>     P2 跑批子集，如 b0,b1,b2_dpo,b2_grpo 或 all (默认: all)
  --p2-seeds <list>      P2 随机种子列表 (默认: 42,1024,2026)
  --p2-rounds <N>        P2 每组 Agent 消融轮数 (默认: 25)
  --with-blind-judge     启用独立异构盲评裁判 B 产出 Spearman rho (默认开启)
  --no-blind-judge       关闭独立盲评裁判 B（仅快速调试时使用）
  --fair-round <N>       透传 --fair-round，显式指定同预算公平截断轮次
  --max-gpu-hours <H>    P1 预算熔断上限 (默认: 150.0，硬上限 185.0 / 200 元)
  --mock-llm             使用 MockLLMClient（不消耗外部 LLM API；否则需设置 OPENAI_API_KEY）
  --force                忽略 .done 标记，强制重跑所选阶段
  --reset-state          清空所有 .done 断点标记后重新执行
  -h, --help             显示帮助
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile) PROFILE="$2"; shift 2 ;;
    --stage) STAGE="$2"; shift 2 ;;
    --p1-rounds) P1_ROUNDS="$2"; shift 2 ;;
    --p2-stages) P2_STAGES="$2"; shift 2 ;;
    --p2-seeds) P2_SEEDS="$2"; shift 2 ;;
    --p2-rounds) P2_ROUNDS="$2"; shift 2 ;;
    --with-blind-judge) WITH_BLIND_JUDGE="1"; shift ;;
    --no-blind-judge) WITH_BLIND_JUDGE="0"; shift ;;
    --fair-round) FAIR_ROUND="$2"; shift 2 ;;
    --max-gpu-hours) MAX_GPU_HOURS="$2"; shift 2 ;;
    --mock-llm) MOCK_LLM="1"; shift ;;
    --force) FORCE_RERUN="1"; shift ;;
    --reset-state) RESET_STATE="1"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[ERROR] 未知参数: $1" >&2; usage; exit 1 ;;
  esac
done

case "${PROFILE}" in
  24g)
    P0_CONFIG="${P0_CONFIG:-configs/p0_kuairand_4090.yaml}"
    P1_CONFIG="${P1_CONFIG:-configs/p1_kuairand_4090.yaml}"
    P2_CONFIG="${P2_CONFIG:-configs/p2_kuairand_4090.yaml}"
    MIN_VRAM_GB="${MIN_VRAM_GB:-22.0}"
    STATE_DIR="${STATE_DIR:-artifacts/kuairand_4090/.run_state}"
    P2_OUT_DIR="${P2_OUT_DIR:-artifacts/kuairand_4090/p2_ablation}"
    P1_TRAJ_PATH="artifacts/kuairand_4090/p1_runs/trajectory.jsonl"
    PRICE_PER_GPU_HOUR="${PRICE_PER_GPU_HOUR:-1.08}"
    ;;
  8g)
    P0_CONFIG="${P0_CONFIG:-configs/p0_kuairand_8g.yaml}"
    P1_CONFIG="${P1_CONFIG:-configs/p1_kuairand_8g.yaml}"
    P2_CONFIG="${P2_CONFIG:-configs/p2_kuairand_8g.yaml}"
    MIN_VRAM_GB="${MIN_VRAM_GB:-7.0}"
    STATE_DIR="${STATE_DIR:-artifacts/kuairand_8g/.run_state}"
    P2_OUT_DIR="${P2_OUT_DIR:-artifacts/kuairand_8g/p2_ablation}"
    P1_TRAJ_PATH="artifacts/kuairand_8g/p1_runs/trajectory.jsonl"
    PRICE_PER_GPU_HOUR="${PRICE_PER_GPU_HOUR:-0.00}"
    ;;
  *)
    echo "[ERROR] 无效 --profile: ${PROFILE}（仅支持 24g 或 8g）" >&2
    exit 1
    ;;
esac

TS="$(date -u +%Y%m%dT%H%M%SZ)"
LOG_DIR="${REPO_ROOT}/logs/single_${PROFILE}_full_${TS}"
mkdir -p "${LOG_DIR}" "${STATE_DIR}"
TIMING_LOG="${LOG_DIR}/stage_timings.log"
RUN_START_TS="$(date +%s)"

if [[ "${RESET_STATE}" == "1" ]]; then
  echo "[STATE] 清空断点标记目录: ${STATE_DIR}"
  rm -f "${STATE_DIR}"/*.done
fi

check_llm_env() {
  if [[ "${MOCK_LLM}" == "1" ]]; then
    echo "[LLM] 当前模式: --mock-llm（本地确定性模拟，不调用外部 API）"
  else
    if [[ -z "${OPENAI_API_KEY:-}" ]]; then
      echo "[ERROR] 未检测到 OPENAI_API_KEY。请先 export OPENAI_API_KEY=... 或添加 --mock-llm 参数。" >&2
      exit 1
    fi
    echo "[LLM] 当前模式: 真实 LLM API (OPENAI_API_KEY 已配置，base_url=${OPENAI_BASE_URL:-default})"
  fi
}

log_banner() {
  local title="$1"
  local est="$2"
  local elapsed=$(( $(date +%s) - RUN_START_TS ))
  echo ""
  echo "========================================================================"
  echo "[$(date -u +%H:%M:%SZ)] ${title}"
  echo "  单卡锁定: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} | --num-workers 1"
  echo "  预计耗时/费用: ${est} | 熔断线: ${MAX_GPU_HOURS}h (预算硬上限 185h / 200 元)"
  awk -v e="${elapsed}" -v p="${PRICE_PER_GPU_HOUR}" \
    'BEGIN { printf "  本轮累计耗时: %.2f h | 累计预估费用: %.2f 元\n", e/3600.0, (e/3600.0)*p }'
  echo "========================================================================"
}

run_logged() {
  local log_file="$1"
  shift
  echo "[CMD] $*"
  "$@" 2>&1 | tee -a "${LOG_DIR}/${log_file}"
}

run_stage_with_checkpoint() {
  local marker_name="$1"
  local title="$2"
  local est="$3"
  local fn_name="$4"
  local done_file="${STATE_DIR}/${marker_name}.done"

  if [[ "${FORCE_RERUN}" != "1" && -f "${done_file}" ]]; then
    echo "[SKIP] 阶段 ${marker_name} 已存在完成标记 (${done_file})，跳过（传 --force 可重跑）。"
    return 0
  fi

  log_banner "${title}" "${est}"
  local st_t0
  st_t0="$(date +%s)"
  "${fn_name}"
  local st_sec=$(( $(date +%s) - st_t0 ))
  local cost_line
  cost_line="$(awk -v s="${st_sec}" -v p="${PRICE_PER_GPU_HOUR}" \
    'BEGIN { printf "%.3f h (%.2f 元)", s/3600.0, (s/3600.0)*p }')"
  echo "${marker_name} | finished=$(date -u +%Y-%m-%dT%H:%M:%SZ) | elapsed=${cost_line}" | tee -a "${TIMING_LOG}" > "${done_file}"
  echo "[DONE] 阶段 ${marker_name} 完成，耗时 ${cost_line}，已写入断点标记 ${done_file}。"
}

do_preflight() {
  run_logged "00_preflight.log" uv run python deploy/check_gpu_env.py --config "${P2_CONFIG}" --min-vram-gb "${MIN_VRAM_GB}"
}

do_p0() {
  run_logged "01_preprocess.log" uv run python -m data.preprocess --config "${P0_CONFIG}"
  run_logged "02_rqvae.log" uv run python -m models.rqvae.train_rqvae --config "${P0_CONFIG}"
  run_logged "03_simulator.log" uv run python -m eval_locked.train_simulator --config "${P0_CONFIG}"
  run_logged "04_genrec_sft.log" uv run python -m models.genrec.train_sft --config "${P0_CONFIG}"
  run_logged "05_verify_p0.log" uv run python -m eval_locked.verify_harness --verify
}

do_p1_baseline() {
  run_logged "06_p1_dpo.log" uv run python -m posttrain.train_posttrain --config "${P1_CONFIG}" --method dpo
  run_logged "07_p1_grpo.log" uv run python -m posttrain.train_posttrain --config "${P1_CONFIG}" --method grpo
}

do_p1_research() {
  check_llm_env
  local extra=()
  if [[ "${MOCK_LLM}" == "1" ]]; then
    extra+=("--mock-llm")
  fi
  run_logged "08_p1_orchestrator.log" \
    uv run python -m agent_harness.orchestrator \
      --config "${P1_CONFIG}" \
      --rounds "${P1_ROUNDS}" \
      --ablation full \
      --num-workers 1 \
      --max-gpu-hours "${MAX_GPU_HOURS}" \
      "${extra[@]}"
  if [[ -f "${P1_TRAJ_PATH}" ]]; then
    run_logged "09_p1_replay.log" uv run python -m agent_harness.replay --trajectory "${P1_TRAJ_PATH}"
  fi
}

do_p2_ablations() {
  check_llm_env
  local extra=("--dry-run-git")
  if [[ "${MOCK_LLM}" == "1" ]]; then
    extra+=("--mock-llm")
  fi
  if [[ "${WITH_BLIND_JUDGE}" == "1" ]]; then
    extra+=("--with-blind-judge")
  fi
  if [[ -n "${FAIR_ROUND}" ]]; then
    extra+=("--fair-round" "${FAIR_ROUND}")
  fi
  run_logged "10_p2_ablations.log" \
    uv run python -m scripts.run_p2_ablations \
      --config "${P2_CONFIG}" \
      --stages "${P2_STAGES}" \
      --seeds "${P2_SEEDS}" \
      --rounds "${P2_ROUNDS}" \
      --output-dir "${P2_OUT_DIR}" \
      "${extra[@]}"
}

do_report() {
  local summary_json="${P2_OUT_DIR}/ablation_summary.json"
  if [[ ! -f "${summary_json}" ]]; then
    echo "[ERROR] 缺少 P2 汇总文件: ${summary_json}，请先运行 --stage p2。" >&2
    exit 1
  fi
  run_logged "11_export_report.log" \
    uv run python -m scripts.export_resume_report \
      --summary "${summary_json}" \
      --output-dir "${FIGURES_DIR}"
  run_logged "12_verify_final.log" uv run python -m eval_locked.verify_harness --verify
}

case "${STAGE}" in
  preflight)
    log_banner "0. 单卡 24G 预检" "<1 分钟 / ~0.02 元"
    do_preflight
    ;;
  p0)
    do_preflight
    run_stage_with_checkpoint "p0" "1. P0 基础流水线 (预处理+RQ-VAE+Simulator+SFT)" "4~6 h / 4.3~6.5 元" do_p0
    ;;
  p1)
    do_preflight
    run_stage_with_checkpoint "p1_baseline" "2. P1 DPO/GRPO 基线校准" "0.5~1.5 h / 0.5~1.6 元" do_p1_baseline
    run_stage_with_checkpoint "p1_research" "3. P1 Auto Research 主探索 (${P1_ROUNDS} 轮)" "6~14 h / 6.5~15.1 元" do_p1_research
    ;;
  p2)
    do_preflight
    run_stage_with_checkpoint "p2_ablations" "4. P2 基准与消融跑批 (stages=${P2_STAGES}, seeds=${P2_SEEDS}, rounds=${P2_ROUNDS}, fair_round=${FAIR_ROUND:-auto}, blind_judge=${WITH_BLIND_JUDGE})" "35~57 h / 38~62 元" do_p2_ablations
    ;;
  report)
    run_stage_with_checkpoint "report" "5. 导出简历图表与 Case Studies + 终验" "<2 分钟 / ~0.04 元" do_report
    ;;
  all)
    do_preflight
    run_stage_with_checkpoint "p0" "1. P0 基础流水线 (预处理+RQ-VAE+Simulator+SFT)" "4~6 h / 4.3~6.5 元" do_p0
    run_stage_with_checkpoint "p1_baseline" "2. P1 DPO/GRPO 基线校准" "0.5~1.5 h / 0.5~1.6 元" do_p1_baseline
    run_stage_with_checkpoint "p1_research" "3. P1 Auto Research 主探索 (${P1_ROUNDS} 轮)" "6~14 h / 6.5~15.1 元" do_p1_research
    run_stage_with_checkpoint "p2_ablations" "4. P2 基准与消融跑批 (stages=${P2_STAGES}, seeds=${P2_SEEDS}, rounds=${P2_ROUNDS}, fair_round=${FAIR_ROUND:-auto}, blind_judge=${WITH_BLIND_JUDGE})" "35~57 h / 38~62 元" do_p2_ablations
    run_stage_with_checkpoint "report" "5. 导出简历图表与 Case Studies + 终验" "<2 分钟 / ~0.04 元" do_report
    ;;
  *)
    echo "[ERROR] 无效 --stage: ${STAGE}" >&2
    usage
    exit 1
    ;;
esac

TOTAL_SEC=$(( $(date +%s) - RUN_START_TS ))
awk -v e="${TOTAL_SEC}" -v p="${PRICE_PER_GPU_HOUR}" -v ld="${LOG_DIR}" \
  'BEGIN {
    hrs = e/3600.0; cost = hrs*p;
    printf "\n[SUMMARY] 本次执行总耗时: %.2f h | 预估单卡费用: %.2f 元 | 日志: %s\n", hrs, cost, ld;
    if (cost > 170.0) printf "[WARN] 累计费用接近 200 元预算上限，请核查各阶段耗时！\n";
  }'
