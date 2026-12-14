#!/usr/bin/env bash
# AutoGenRec-Evo 服务器一键打包与免指纹 SSH 上传脚本
# 关键保障：使用 git bundle (HEAD + --tags) 彻底兼容普通仓库与 Git worktree，
# 保证远端具备完整 .git 与只读锚点 tag (v0.1-p0)，同时零携带 .venv/、artifacts/、__pycache__/。
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

MODE=""
BUNDLE_OUT=""
RSYNC_TARGET=""
SSH_PORT="22"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519_local}"
ANCHOR_TAG="v0.1-p0"
DRY_RUN="0"
CLEANUP_DIR=""
trap '[[ -n "${CLEANUP_DIR}" ]] && rm -rf "${CLEANUP_DIR}"' EXIT

usage() {
  cat <<EOF
用法:
  1) 仅本地校验与模拟演练（不写正式文件、不连远端）:
     bash deploy/pack_for_server.sh --dry-run

  2) 生成干净便携包（含完整 .git 历史与 v0.1-p0 等全部 tags，排除 .venv/artifacts/__pycache__）:
     bash deploy/pack_for_server.sh --bundle [输出路径.bundle]

  3) 免指纹 SSH 一键同步到 GPU 服务器（自动在远端解压/更新为完整 Git 仓库并校验 v0.1-p0）:
     bash deploy/pack_for_server.sh --rsync <user@host:/remote/dir> [port]

可选参数:
  --ssh-key <path>   SSH 私钥路径 (默认: ~/.ssh/id_ed25519_local)
  --dry-run          本地自测：校验 v0.1-p0 锚点、生成并验证临时 bundle 与克隆还原
  -h, --help         显示帮助
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bundle)
      MODE="bundle"
      if [[ $# -ge 2 && "$2" != --* ]]; then
        BUNDLE_OUT="$2"
        shift 2
      else
        shift
      fi
      ;;
    --rsync)
      MODE="rsync"
      if [[ $# -lt 2 ]]; then
        echo "[ERROR] --rsync 需要 <user@host:/remote/dir> 参数" >&2
        exit 1
      fi
      RSYNC_TARGET="$2"
      shift 2
      if [[ $# -ge 1 && "$1" != --* ]]; then
        SSH_PORT="$1"
        shift
      fi
      ;;
    --ssh-key)
      SSH_KEY="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN="1"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[ERROR] 未知参数: $1" >&2
      usage
      exit 1
      ;;
  esac
done

if [[ -z "${MODE}" && "${DRY_RUN}" == "0" ]]; then
  usage
  exit 1
fi

verify_local_anchor() {
  if ! git rev-parse --verify "${ANCHOR_TAG}" >/dev/null 2>&1; then
    echo "[ERROR] 本地缺少只读锚点 tag: ${ANCHOR_TAG}，无法打包上线。" >&2
    exit 1
  fi
  if ! git show "${ANCHOR_TAG}:eval_locked/manifest.sha256.json" >/dev/null 2>&1; then
    echo "[ERROR] 无法读取 ${ANCHOR_TAG}:eval_locked/manifest.sha256.json。" >&2
    exit 1
  fi
  if ! git diff --quiet "${ANCHOR_TAG}" -- eval_locked/; then
    echo "[ERROR] 检测到 eval_locked/ 相对 ${ANCHOR_TAG} 有变动，已阻止打包！" >&2
    exit 1
  fi
  echo "[PASS] 本地 Git 锚点 ${ANCHOR_TAG} 与 eval_locked/ 一致性校验通过。"
}

create_verified_bundle() {
  local out_file="$1"
  mkdir -p "$(dirname "${out_file}")"
  local branch
  branch="$(git rev-parse --abbrev-ref HEAD)"
  git bundle create "${out_file}" HEAD "refs/heads/${branch}" --tags
  git bundle verify "${out_file}" >/dev/null
  local size_h
  size_h="$(du -h "${out_file}" | awk '{print $1}')"
  echo "[PASS] 已生成并校验 Git bundle: ${out_file} (${size_h}, branch=${branch}, tags=$(git tag -l | tr '\n' ' '))"
}

run_dry_run() {
  echo "=== [DRY-RUN] AutoGenRec-Evo 服务器打包本地自测 ==="
  verify_local_anchor

  if [[ -f "${SSH_KEY}" ]]; then
    echo "[PASS] 免指纹 SSH 私钥存在: ${SSH_KEY}"
  else
    echo "[WARN] 未找到默认私钥 ${SSH_KEY}（仅 --rsync 时必需）"
  fi

  CLEANUP_DIR="$(mktemp -d)"

  local tmp_bundle="${CLEANUP_DIR}/autogenrec_evo_dryrun.bundle"
  local tmp_clone="${CLEANUP_DIR}/restored_repo"
  create_verified_bundle "${tmp_bundle}"

  git clone --quiet "${tmp_bundle}" "${tmp_clone}"
  (
    cd "${tmp_clone}"
    git show "${ANCHOR_TAG}:eval_locked/manifest.sha256.json" >/dev/null
    for forbidden in .venv artifacts __pycache__ logs; do
      if [[ -e "${forbidden}" ]]; then
        echo "[ERROR] 还原仓库中意外包含排除目录: ${forbidden}" >&2
        exit 1
      fi
    done
  )
  echo "[PASS] 临时克隆还原校验通过：.git 与 ${ANCHOR_TAG} 锚点完整，且无 .venv/artifacts/__pycache__/logs。"

  if [[ "${MODE}" == "rsync" ]]; then
    local ssh_cmd="ssh -i ${SSH_KEY} -o IdentityAgent=none -o StrictHostKeyChecking=accept-new -p ${SSH_PORT}"
    echo "[DRY-RUN] 将执行的同步命令预览："
    echo "  rsync -avz -e \"${ssh_cmd}\" <bundle> ${RSYNC_TARGET%/}/.autogenrec_deploy.bundle"
    echo "  ${ssh_cmd} <user@host> \"clone/fetch bundle into <remote_dir> & verify ${ANCHOR_TAG}\""
  fi
  echo "=== [DRY-RUN] 全部自测项通过 ==="
}

if [[ "${DRY_RUN}" == "1" ]]; then
  run_dry_run
  exit 0
fi

verify_local_anchor
TS="$(date -u +%Y%m%dT%H%M%SZ)"

if [[ "${MODE}" == "bundle" ]]; then
  if [[ -z "${BUNDLE_OUT}" ]]; then
    BUNDLE_OUT="${REPO_ROOT}/dist/autogenrec_evo_${TS}.bundle"
  fi
  create_verified_bundle "${BUNDLE_OUT}"
  cat <<EOF

[下一步：在 GPU 服务器解包部署]
  1) 上传 bundle 到服务器，例如:
     scp -i ${SSH_KEY} -o IdentityAgent=none -P <PORT> ${BUNDLE_OUT} <user@host>:~/
  2) 服务器上还原完整 Git 仓库（自动保留 .git 与 ${ANCHOR_TAG}）:
     git clone ~/$(basename "${BUNDLE_OUT}") ~/AutoGenRec-Evo && cd ~/AutoGenRec-Evo
     git tag -l && uv sync
  3) 启动单卡 24G 全流程:
     bash deploy/run_single_4090_full.sh --stage all
EOF
  exit 0
fi

if [[ "${MODE}" == "rsync" ]]; then
  if [[ ! -f "${SSH_KEY}" ]]; then
    echo "[ERROR] 未找到 SSH 私钥: ${SSH_KEY}" >&2
    exit 1
  fi
  if [[ "${RSYNC_TARGET}" != *:* ]]; then
    echo "[ERROR] --rsync 目标格式应为 <user@host:/remote/dir>，当前为: ${RSYNC_TARGET}" >&2
    exit 1
  fi

  REMOTE_HOST="${RSYNC_TARGET%%:*}"
  REMOTE_DIR="${RSYNC_TARGET#*:}"
  BRANCH="$(git rev-parse --abbrev-ref HEAD)"
  SSH_OPTS=(-i "${SSH_KEY}" -o IdentityAgent=none -o StrictHostKeyChecking=accept-new -p "${SSH_PORT}")

  CLEANUP_DIR="$(mktemp -d)"
  TMP_BUNDLE="${CLEANUP_DIR}/autogenrec_evo_${TS}.bundle"
  create_verified_bundle "${TMP_BUNDLE}"

  echo "[SYNC] 上传 bundle 至 ${REMOTE_HOST}:${REMOTE_DIR} (port=${SSH_PORT}, key=${SSH_KEY}) ..."
  ssh "${SSH_OPTS[@]}" "${REMOTE_HOST}" "mkdir -p '${REMOTE_DIR}'"
  rsync -avz -e "ssh -i ${SSH_KEY} -o IdentityAgent=none -o StrictHostKeyChecking=accept-new -p ${SSH_PORT}" \
    "${TMP_BUNDLE}" "${REMOTE_HOST}:${REMOTE_DIR%/}/.autogenrec_deploy.bundle"

  echo "[SYNC] 在远端展开/同步 Git 仓库与 tags (${ANCHOR_TAG}) ..."
  ssh "${SSH_OPTS[@]}" "${REMOTE_HOST}" bash -s -- "${REMOTE_DIR}" "${BRANCH}" "${ANCHOR_TAG}" <<'REMOTE_EOF'
set -euo pipefail
RDIR="$1"
BRANCH="$2"
ANCHOR_TAG="$3"
BUNDLE="${RDIR%/}/.autogenrec_deploy.bundle"

if [[ -d "${RDIR}/.git" ]]; then
  cd "${RDIR}"
  git fetch --force --tags "${BUNDLE}" "refs/heads/${BRANCH}:refs/remotes/deploy/${BRANCH}"
  git checkout -B "${BRANCH}" "refs/remotes/deploy/${BRANCH}"
else
  TMP_CLONE="${RDIR%/}.tmp_clone_$$"
  rm -rf "${TMP_CLONE}"
  git clone "${BUNDLE}" "${TMP_CLONE}"
  # 保留远端可能已放入的 data/raw 等目录
  shopt -s dotglob nullglob
  for item in "${TMP_CLONE}"/*; do
    base="$(basename "${item}")"
    if [[ "${base}" == "data" && -d "${RDIR}/data/raw" ]]; then
      cp -rn "${item}/"* "${RDIR}/data/" 2>/dev/null || true
    else
      rm -rf "${RDIR}/${base}"
      mv "${item}" "${RDIR}/${base}"
    fi
  done
  rm -rf "${TMP_CLONE}"
  cd "${RDIR}"
fi
rm -f "${BUNDLE}"
git show "${ANCHOR_TAG}:eval_locked/manifest.sha256.json" >/dev/null
echo "[REMOTE PASS] 远端仓库已就绪: $(pwd) | HEAD=$(git rev-parse --short HEAD) | anchor=${ANCHOR_TAG} OK"
REMOTE_EOF
fi
