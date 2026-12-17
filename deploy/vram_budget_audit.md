# AutoGenRec-Evo 单卡 24G（RTX 4090）显存安全线与 200 元预算核对报告

> 审计基线：commit `29b36a5`（`configs/p0_kuairand_4090.yaml`、`configs/p1_kuairand_4090.yaml`、`models/genrec/`、`posttrain/{dpo,grpo,reward}.py`、`agent_harness/orchestrator.py`）。
> 硬件与预算约束：默认 **1×RTX 4090（24 GB 显存，可用约 22.5 GB）**；计价 **1.08 元/卡时**，总上限 **200 元（185.18 卡时）**。

## 1. 单卡 24G 分阶段峰值显存核算（按当前纯 FP32 代码实测架构）

| 阶段 | 模型参数量 | 模型+Ref+AdamW | 批次/采样与激活峰值（FP32） | CUDA/碎片开销 | 预计峰值显存 | 24G 安全结论 |
| :--- | ---: | ---: | :--- | ---: | ---: | :--- |
| **RQ-VAE** (`bs=512`) | 0.23M | ~4 MB | < 5 MB（含全量 7.5K item 特征 1 MB） | ~0.6 GB | **0.7–1.0 GB** | 安全 |
| **User Simulator** (`bs=1024`) | 0.67M | ~11 MB | ~25 MB（4 共享+4 任务 PLE 专家） | ~0.9 GB | **1.0–1.5 GB** | 安全 |
| **GenRec-SFT** (`bs=256, T=255`) | 19.29M | 0.31 GB | **15.2–18.4 GB**（SwiGLU 9.2G + Attn/SDPA 6–9G） | ~2.0 GB | **17.5–21.5 GB** | **高风险（近 OOM）** |
| **DPO 后训练** (`bs=32`, 6 cands) | 19.29M×2 | 0.39 GB（含冻结 Ref） | **3.8–4.6 GB**（`2×32=64` 静态计算图同时留存） | ~1.2 GB | **5.5–6.5 GB** | 单进程安全；4 并发 OOM |
| **GRPO 后训练** (`G=8`, 逐用户) | 19.29M×2 | 0.39 GB（含冻结 Ref） | **0.5–0.6 GB**（`B_eff=8` 图；采样与 Ref 均 `no_grad`） | ~1.0 GB | **2.0–2.5 GB** | 显存安全（有超时风险） |
| **单轮 Auto Research** (`workers=1`) | 同 DPO/GRPO | 0.39 GB | 同单次 DPO/GRPO + 评测 prefill (`bs=64`, ~1.2 GB) | ~1.2 GB | **2.5–6.5 GB** | 单进程安全 |

*注：GenRecDecoder 参数精确为 `19,288,320`（`vocab≈805, d=384, L=8, H=6, d_ff=1536`，embedding 与 `lm_head` 共享权重）；冻结 `ref_policy`（77 MB）与 `simulator`（3 MB）均已正确设置 `requires_grad_(False)`，且采样、Ref log-prob 与仿真打分均包裹 `torch.no_grad()`，无梯度泄漏。*

## 2. 必须关注的显存与运行隐患（共 4 项）

1. **[高危·OOM] `p1_kuairand_4090.yaml` 默认 `harness.num_workers: 4` 与单卡冲突**：
   `orchestrator.py` 按 `gpu_id = b % n_cuda` 调度。单卡（`n_cuda=1`）若不覆盖 `--num-workers 1`，将并发启动 4 个 `posttrain` 子进程争抢 GPU 0；若同时命中 DPO（`4 × 6.5 GB ≈ 26 GB`）会**直接 OOM**，且 4 路抢卡导致全部超时。**对策**：`deploy/run_single_4090_p0_p1.sh` 已强制 `CUDA_VISIBLE_DEVICES=0` 与 `--num-workers 1`。
2. **[高危·近 OOM] `models/genrec/train_sft.py` 纯 FP32 + `batch_size=256` 激活逼近红线**：
   全链路训练均**未启用 `bf16` autocast 与梯度累积**。FP32 下 SDPA 无法走 FlashAttention-2，叠加 SwiGLU 3 份中间张量（`256×255×1536×4B×3×8L = 9.18 GiB`），峰值达 **17.5–21.5 GB**。**建议算法侧后续修复**：开启 `torch.amp.autocast('cuda', dtype=torch.bfloat16)` 或将 `batch_size` 降至 `128`（配合 2 步梯度累积），峰值可压至 **9–11 GB**；上线前已通过 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 降低碎片风险。
3. **[高危·超时熔断] `posttrain/grpo.py` 单轮耗时可能超过 `timeout_seconds: 720`**：
   `sample_candidate_slates` 与 `compute_slate_logprob` 均为 `B=1` Python 串行循环，且 GRPO 忽略 `batch_size` 逐用户更新。`max_train_users=2000 × G=8 × 4 epochs` 约需 **~83 万次单步前向**，预计单轮耗时 **18–25 分钟**，极易触发 12 分钟超时熔断。**建议**：上卡后先跑 1 轮实测耗时，若超 10 分钟则请算法侧批处理采样或下调 `max_train_users` / 上调 `timeout_seconds`。
4. **[中危·Agent 越界改参] Brainstorm 调大 `batch_size` 风险**：
   `dpo.py` 在循环内累加 `2 × batch_size` 份计算图后再 `backward()`，若 Agent 将 `posttrain.batch_size` 改至 `>= 128`，显存将超 20 GB；建议后续在 `CodingAgent` 白名单校验中对 `batch_size <= 64`、`grpo_group_size <= 16` 加硬上限。

## 3. 全单卡 24G 稳妥预算方案（200 元 / 185 卡时上限）

| 阶段 | 执行内容（单卡 `CUDA_VISIBLE_DEVICES=0`, `--num-workers 1`） | 预计卡时 | 预计费用（元） | 预计墙钟时长 |
| :--- | :--- | ---: | ---: | ---: |
| **1. P0 基础流水线** | 预处理 + RQ-VAE + Frozen Simulator + GenRec-SFT + 评测校验 | 6.0 h | 6.48 | ~6 h |
| **2. P1 后训练基线** | DPO 基线 + GRPO 基线单跑与单轮耗时校准（含 2 组初测） | 4.0 h | 4.32 | ~4 h |
| **3. P1 Auto Research 主探索** | `ablation=full` 80 轮自主迭代（保守按 0.5h/轮封顶；正常 ~0.2h/轮） | 40.0 h | 43.20 | 16–40 h |
| **4. 消融与 3-seed 复现** | `random` / `no_reflection` / `no_skill` 各 30 轮（90 轮）+ 3-seed | 45.0 h | 48.60 | 22–45 h |
| **5. 调试与容错缓冲** | 环境联调、超时/OOM 重试、Trajectory Replay 终验（预留 19% 预算） | 35.0 h | 37.80 | 视调试而定 |
| **全单卡合计** | **默认执行方案（启动脚本硬熔断 `--max-gpu-hours 150` 留足安全垫）** | **130.0 h** | **140.40** | **~2.5–4.5 天** |
| **预算余量** | 距 200 元（185.18 卡时）硬上限剩余缓冲 | **+55.2 h** | **+59.60** | — |

## 4. 可选多卡加速对比表（仅建议、不默认启用，须所有者批准）

| 方案 | 适用场景 | 显存必要性 | 预计总卡时 / 费用 | 墙钟时长 | 收益与代价评估 |
| :--- | :--- | :--- | ---: | ---: | :--- |
| **1×4090（默认推荐）** | 全流程 P0 + P1 + 消融 | **完全够用**（19.3M 模型） | 130 h / 140.4 元 | ~2.5–4.5 天 | 零并发碎片风险；每轮顺序更新 Memory/Skill，样本效率最高 |
| **2×4090（可选加速）** | 压缩主探索/消融墙钟 | 非必需 | ~138 h / 149.0 元 | ~1.5–2.5 天 | 提速 ~1.8×；存在批内木桶等待（+6% 损耗）及同批未共享反思 |
| **4×4090（可选冲刺）** | 24–36h 极限交付 | 非必需 | ~148 h / 159.8 元 | ~0.8–1.4 天 | 提速 ~3.2×；批内 4 路同源假设降低前期 Reflection 收益（+14% 损耗） |

**明确结论**：**不需要为显存开启多卡**。当前 19.3M 模型全程可在单卡 24G RTX 4090 稳妥跑完且预算仅占 ~70%（140.4 / 200 元）。**强烈建议默认全程单卡 24G 执行**；仅在项目所有者明确要求将墙钟时间压至 36 小时内时，再审批开启 2×/4×4090 并发（且必须保证 `num_workers <= GPU 数`）。

---

## 5. commit `35631d6` 复核结论：**READY**

已完成 `xiafan/算法实现`（`35631d6`）合入 `xiafan/线上` 后的逐项复核，全部高危项已闭环，满足单卡 24G 安全上线标准：

| 复核项 | 落位验证（`35631d6`） | 修正后单卡 24G 评估 | 状态 |
| :--- | :--- | :--- | :--- |
| **O1 默认单卡与超时** | `p1_kuairand_4090.yaml` 已改 `num_workers: 1`、`timeout_seconds: 1200` | 消除单卡 4 并发 OOM 隐患；与 `deploy/run_single_4090_p0_p1.sh` 完全对齐 | **PASS** |
| **O2 bf16 + 梯度累积** | `models/utils.py` 新增 `amp_autocast_context`（CUDA `bf16`）；SFT 改为 `bs=128, grad_accum=2`；DPO/GRPO 均接入 `bf16` + `grad_accum=2` | GenRec-SFT 峰值由 17.5–21.5 GB 降至 **~5.5–7.0 GB**；DPO 降至 **~3.0–4.0 GB**（余量 >15 GB） | **PASS** |
| **O3 批量 GRPO Rollout** | `posttrain/reward.py` 实现 `_sample_branch_batched_from_trie`（4 步批量 KV-cache 解码）与 `compute_slate_logprobs_batch` | 单用户前向由 ~416 次降至 9 次批量调用；GRPO 峰值 **~2.5–3.5 GB**，单轮耗时压至 ~3–6 分钟（远低于 1200s 熔断） | **PASS** |
| **部署脚本与安全校验** | `deploy/check_gpu_env.py` 与 `deploy/run_single_4090_p0_p1.sh` 语法及配置键全兼容；`eval_locked` SHA256 与 P1 13 项单测全通过 | 可直接上卡执行 `bash deploy/run_single_4090_p0_p1.sh` | **PASS** |

**最终放行状态**：**READY（准予单卡 24G RTX 4090 上线执行）**。

---

## 6. P2（commit `d8f3ec9`）单卡 24G 显存与 200 元总预算终审

### 6.1 P2 新增模块显存与全量（P0 + P1 + P2 3-seed）总预算核算

| 阶段 | 配置与执行规模（单卡 4090, `bf16`, `num_workers=1`） | 峰值显存 | 预计卡时（常规 / 保守） | 预计费用（常规 / 保守） |
| :--- | :--- | ---: | ---: | ---: |
| **P0 基础流水线** | Preprocess + RQ-VAE + Simulator + GenRec-SFT (`bs=128×2`) | **5.5–7.0 GB** | 4.5 h / 6.0 h | 4.86 / 6.48 元 |
| **P1 主探索** | DPO/GRPO 基线 + `full` 主探索 60–80 轮（批量 rollout） | **2.5–4.0 GB** | 8.0 h / 14.0 h | 8.64 / 15.12 元 |
| **P2 模型基线（3-seed）** | `b0` PLE (`0.67M, bs=1024`) + `b1` SFT + `b2_dpo` + `b2_grpo` × 3 seeds | **1.0–7.0 GB** | 5.3 h / 6.5 h | 5.72 / 7.02 元 |
| **P2 四消融（3-seed×25r）** | `a0/a1/a2/a3` × 3 seeds × 25 轮 = **300 轮**（常规 6m/轮，保守 10m/轮） | **2.5–4.0 GB** | 30.0 h / 51.0 h | 32.40 / 55.08 元 |
| **P2 简历图表导出** | `scripts/export_resume_report.py`（3 张 PNG + Case Studies，纯 CPU） | **0 GB** | < 0.05 h | ~0.05 元 |
| **调试与容错缓冲** | 联调、重试、Replay 终验 | — | 30.0 h / 35.0 h | 32.40 / 37.80 元 |
| **全量总计** | **P0 + P1 + P2 全量 3-seed + 缓冲（硬上限 185.18 h / 200 元）** | **≤ 7.0 GB** | **77.8 h / 112.5 h** | **84.02 / 121.50 元** |

*预算守门提示*：
- 按 O3 优化后常规/保守耗时（6–10 分钟/轮），**默认 3-seed × 25 轮全量跑批严格落在 200 元以内（占 42%–61%，余量 78–116 元）**，无需削减默认配置。
- 若实测单轮超过 **15 分钟**，建议改用 `b0~b2` 3-seed + `a0~a2` 单 seed（`42`）+ `a3` 3-seed（降至 150 轮，省 50% 卡时），同时注意 `run_p2_ablations.py` 每个 seed 会重置单实例 `gpu_hours_used`，须以 `deploy/run_single_4090_full.sh` 的全局累计时长为准。

### 6.2 服务器一键打包上传与启动 3 步速查

```bash
# 1) 本地免指纹上传（使用 git bundle 兼容 worktree，自动保留 .git 与 v0.1-p0 标签，排除 .venv/artifacts/__pycache__）
bash deploy/pack_for_server.sh --rsync <user@host>:/root/AutoGenRec-Evo <PORT>
# （或离线打包: bash deploy/pack_for_server.sh --bundle）

# 2) 服务器端同步依赖并放置 KuaiRand-Pure 原始 CSV 至 data/raw/KuaiRand-Pure/
cd /root/AutoGenRec-Evo && uv sync && uv run python deploy/check_gpu_env.py

# 3) 启动单卡 24G 全流程（支持 .done 断点续跑；真实 LLM 需 export OPENAI_API_KEY=...，否则加 --mock-llm）
export OPENAI_API_KEY="<your_key>"
bash deploy/run_single_4090_full.sh --stage all
```

**P2 最终签核状态**：**READY（单卡 24G 显存峰值 ≤ 7.0 GB，全量 3-seed 预算 84–122 元 < 200 元上限，`eval_locked/` 零改动，准予上传服务器执行）**。

---

## 7. RTX 5060 Ti 8GB（Blackwell `sm_120`）单卡适配指南

> 适用场景：自有 **RTX 5060 Ti 8GB** 本机 0 算力成本跑通真实 KuaiRand-Pure 联调与 P0/P1 验证，再按需在 8G 挂机跑完或切 4090 跑最终 3-seed。

### 7.1 8GB 专用配置（`configs/p{0,1,2}_kuairand_8g.yaml`）峰值显存核算

| 阶段 | 8G 关键调整（相对 4090 配置） | 等效超参 | 预计峰值显存 | 8G 安全结论 |
| :--- | :--- | :--- | ---: | :--- |
| **RQ-VAE / Simulator / B0 PLE** | 保持 `bs=512 / 1024`（`bf16`） | 不变 | **0.7–1.5 GB** | 安全（余量 >5 GB） |
| **GenRec-SFT** | `batch_size: 64`, `grad_accum_steps: 4`, `eval_batch_size: 32`, `bf16` | 等效 `bs=256` | **3.3–4.1 GB** | 安全（≤ 4.5 GB） |
| **DPO 后训练** | `batch_size: 16`, `grad_accum_steps: 4`, `bf16`, `num_workers: 1` | 等效 `bs=64` | **2.4–3.0 GB** | 安全（≤ 4.5 GB） |
| **GRPO 后训练 / Auto Research** | `grpo_group_size: 8`, `grad_accum_steps: 4`, `timeout_seconds: 2400` | 等效 `G=8` | **2.2–2.8 GB** | 安全（≤ 4.5 GB） |

### 7.2 Blackwell `sm_120` PyTorch `cu128` 安装（Windows / Linux `uv`）

RTX 50 系列（compute capability `12.0` / `sm_120`）须使用 **CUDA 12.8+ 编译版 PyTorch**，否则触发 `no kernel image is available`（`deploy/check_gpu_env.py` 已内置 `sm_120` + CUDA matmul 自检）：

```bash
# Linux / WSL2 / Windows PowerShell（项目根目录，先 uv sync 再覆盖 cu128 PyTorch）
uv sync
uv pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu128
uv run python deploy/check_gpu_env.py --config configs/p2_kuairand_8g.yaml --min-vram-gb 7.0
```

### 7.3 「5060 Ti 联调 + 4090 跑终版」混合流程

1. **阶段 A（本机 5060 Ti 8GB，0 元）**：放入 `data/raw/KuaiRand-Pure/` 后运行 P0 + P1 小轮联调，确认真实数据预处理、RQ-VAE 碰撞率、Simulator 标定与 GRPO 收敛无误：
   ```bash
   bash deploy/run_single_8g_5060ti.sh --stage p0
   export OPENAI_API_KEY="<your_key>" # 联调也可传 --mock-llm
   bash deploy/run_single_8g_5060ti.sh --stage p1 --p1-rounds 10
   ```
2. **阶段 B（可选 8G 挂机或切 4090 冲刺终版）**：
   - 若时间充裕，可继续本机 0 元跑 `bash deploy/run_single_8g_5060ti.sh --stage p2`（`.done` 自动续跑）；
   - 若需快速出 3-seed 全量消融（~1–2 天），用 `bash deploy/pack_for_server.sh --rsync <user@host>:/root/AutoGenRec-Evo <PORT>` 上传代码并切 1×RTX 4090 执行 `bash deploy/run_single_4090_full.sh --stage all`（总费用预计 84–122 元 < 200 元上限）。

---

## 8. v0.5 升级显存/耗时终审（READY）

> 审计基线：合入 `xiafan/算法实现` commit `9c8d087`（Code-Level Patch `posttrain/evolvable_strategy.py` + 独立异构盲评裁判 B `eval_judge_b/blind_judge.py` + 同预算 `fair_round` 与多 Seed 配对统计）；校验 `git diff v0.1-p0 -- eval_locked/` 为空。

### 8.1 v0.5 新增模块显存核算（单卡 8G / 24G）

| 新增/升级模块 | 架构与运行机制 | 参数量 / 权重 | 独立峰值显存 | 是否与主训峰值叠加 | 8G (5060 Ti) / 24G (4090) 总峰值 |
| :--- | :--- | ---: | ---: | :---: | :--- |
| **Blind Judge B (`eval_judge_b/blind_judge.py`)** | `DCNv2-CrossNet(3L, r=16) + ResGLU(2B, d=256)`，仅用 `train+rand_cal` 15 epochs (`bs=1024`) 训练后 `@torch.no_grad()` 逐用户盲评 | **~0.50M** (~2.0 MB FP32, ~8 MB 含 AdamW) | **0.8–1.2 GB**（低于 0.67M PLE Simulator） | **否**（P2 所有阶段结束后顺序执行） | **8G: ≤ 5.3 GB** (≤ 5.5 GB 安全线) / **24G: ≤ 7.0 GB** |
| **Code-Level Patch (`posttrain/evolvable_strategy.py`)** | `transform_advantages(G=8)` 与标量 `schedule_kl_beta`；AST 安全扫描 + `py_compile` + 接口冒烟均在 CPU 完成 | **0 参数** | **~0 MB** (`G=8` 张量 < 1 KB) | 无新增显存 | 不改变 GRPO 峰值（8G 实测 **4.31 GiB**，24G **2.5–3.5 GB**） |
| **`fair_round` 与多 Seed 配对统计** | `scripts/run_p2_ablations.py` 纯 CPU NumPy/JSON 后处理 | **0 参数** | **0 GB** | 否 | 零 GPU 显存开销 |

*注：8G 端实测参考（见 `reports/win_5060ti_kuairand_results.md` 与 `reports/win_5060ti_real_llm_results.md`）：RTX 5060 Ti 8GB 含 Windows 桌面常驻 (~1.0–1.6 GB) 时，P0 SFT 峰值 `5,456 MiB` (~5.33 GiB)，真实 LLM A0~A3 全程峰值 `4,413 MiB` (~4.31 GiB)，均稳控在 **≤ 5.5 GB** 以内；单卡 4090 全链路峰值稳控在 **≤ 7.0 GB**。*

### 8.2 v0.5 2-Seed 等轮次（12 轮 × 4 消融 = 96 轮）预计耗时与费用

| 算力平台 | 单轮实测/预估耗时 | 4 消融 × 2-seed × 12 轮 (96 轮) | B0/B1/B2 (2-seed) | Blind Judge B + `code_edits` 额外开销 | 合计预计耗时 | 预估算力费用 |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: |
| **RTX 5060 Ti 8GB**（本机实测 `11.6 min/轮`） | ~11.6 min/轮 | **~18.6 h** (16–20 h) | ~1.5 h（复用已有底座可省） | Blind Judge **~2–4 min** + `code_edits` **< 1 min** | **~16–20 h**（仅 A0~A3）/ **~18–22 h**（全量 `all`） | **0.00 元** |
| **RTX 4090 24GB**（`1.08 元/卡时`） | ~6.5–10 min/轮 | **10.4–16.0 h** | ~3.5 h | Blind Judge **~1–2 min** + `code_edits` **< 1 min** | **~14–20 h**（全量 `all`） | **15.1–21.6 元**（仅占 200 元预算 ~8–11%） |

### 8.3 启动脚本接入与 Windows 5060 Ti 回家一键实跑 v0.5（2 行命令）

- `deploy/run_single_4090_full.sh` 与 `deploy/run_single_8g_5060ti.sh` 已接入 `--with-blind-judge`（**默认开启**，可传 `--no-blind-judge` 关闭）与 `--fair-round <N>` 透传支持，每次实跑自动产出独立异构盲评 Spearman $\rho$ 与同预算配对统计。
- **Windows RTX 5060 Ti 回家后一键同步 + 实跑 v0.5（Git Bash，保留本机 `torch+cu128` 环境，2 行命令）**：

```bash
git pull
UV_NO_SYNC=1 OPENAI_API_KEY="<your_key>" bash deploy/run_single_8g_5060ti.sh --stage p2 --p2-stages all --p2-seeds 42,1024 --p2-rounds 12 --fair-round 12 --with-blind-judge
```

> *提示：若使用 Gemini OpenAI 兼容端点，在第二行命令前追加 `OPENAI_BASE_URL="https://generativelanguage.googleapis.com/v1beta/openai"` 即可；若复用已有 B0/B1/B2 仅重跑四消融，将 `--p2-stages all` 改为 `--p2-stages a0,a1,a2,a3`（预计 ~16–20 h，0 元）。*

**v0.5 最终签核状态**：**READY（单卡 8G 峰值 ≤ 5.5 GB、单卡 24G 峰值 ≤ 7.0 GB；Blind Judge B 与 `code_edits` 额外显存/耗时几乎可忽略；2-seed × 12 轮全量在 5060 Ti 约 18–22 h / 0 元、在 4090 约 14–20 h / 15–22 元；`eval_locked/` 零改动，准予实跑）**。




