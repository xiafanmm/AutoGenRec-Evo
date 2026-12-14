# AutoGenRec-Evo 次日验收报告（`v0.3-p3-ready`）

- **主干状态**：`master` 已合入 P0 + P1 + P2 + P3 全部签核分支（`xiafan/调查员` `dd68d48`、`xiafan/算法测评` `0a5b75e`、`xiafan/线上` `d553315`），随时可上传单卡 RTX 4090（24G）运行真实 KuaiRand-Pure 全量实验。
- **质量门禁**：`uv run pytest -v` **31 / 31 PASSED**；`git diff v0.1-p0 -- eval_locked/` **为空（零改动）**；`bash deploy/pack_for_server.sh --dry-run` **通过**。

## 一、总体结论与 `master` 版本里程碑

| 里程碑 Tag | 关键交付与签核内容 | 质量与防篡改状态 |
| :--- | :--- | :--- |
| **`v0.1-p0`** | 数据防穿越预处理、RQ-VAE（5-token SID）、Frozen PLE User Simulator、GenRec-SFT（KV-cache 批量解码）、只读 `eval_locked/` 与 SHA256 校验基线 | P0 复验 **PASS**（13/13 pytest），锁定 `eval_locked/` 外部 Git 锚点 |
| **`v0.2-p1`** | DPO / GRPO 后训练、四角色 Auto Research 闭环（Brainstorm/Coding/Eval/Reflection）、双层配置注入防御、bf16 + 梯度累积 + 批量 GRPO rollout | P1 复验 **PASS**（26/26 pytest），单卡 24G 显存审计 **READY** |
| **`v0.3-p3-ready`** | B0（PLE + 规则混排）、四消融（A0~A3）与多 seed 统计、简历图表/Case Study 导出、P3 变长曲线/断点续跑/原始 CSV 校验加固、一键免指纹上传与断点全量启动脚本、简历与面试指南 | P2+P3 复验 **PASS**（31/31 pytest），`eval_locked/` 相对 `v0.1-p0` **零改动** |

## 二、本地 Smoke 实测与四路验收结果速览

> 注：下表指标均来自本地 **synthetic smoke 基准**（macOS `mps`, `seed=42`, `rounds=3`, `--mock-llm`，`reports/p2_eval_report.md` 实测），用于验证全链路正确性与相对趋势；真实 KuaiRand-Pure 万级库数据需在 RTX 4090 上实跑产出。

| 模型 / 阶段 | NDCG@10 | HR@10 | IPS-NDCG@10 | Composite Utility | WatchTime | eCPM | Hate Rate | Ad Ratio | Guardrails |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B0 (PLE + 规则混排)** | `0.0829` | `0.3175` | `0.0257` | `22.0224` | `207.50` | `3.423` | `0.0367` | `0.200` | PASS |
| **B1 (GenRec-SFT)** | `0.0643` | `0.2540` | `0.0224` | `12.4894` | `131.77` | `1.935` | `0.0559` | `0.200` | PASS |
| **B2-DPO (GenRec-DPO)** | `0.0737` | `0.2698` | `0.0251` | `14.1451` | `128.69` | `3.368` | `0.0355` | `0.200` | PASS |
| **B2-GRPO (GenRec-GRPO)** | `0.0966` | `0.3016` | `0.0278` | `17.5273` | `154.04` | `4.051` | `0.0279` | `0.200` | PASS |
| **Ours (A3 AutoGenRec-Evo)** | **`0.1044`** | **`0.3810`** | **`0.0332`** | `16.7428` | `145.18` | **`4.136`** | **`0.0271`** | `0.200` | PASS |

- **四路签核结论**：
  1. **算法实现（`3d3c233`）**：P0~P2 全栈与 P3 加固（ragged multi-seed forward-fill、`target_reach_rate`/resume 保护、`data/validate_kuairand.py`）全部就位。
  2. **算法测评（`0a5b75e`）**：P0/P1/P2/P3 全阶段 **PASS**，31/31 单测全过，3 张 300-DPI 图表与 `case_studies.md` 经核验 100% 源自真实轨迹（注：synthetic smoke 下 B0 因与 Simulator 同构且全库 240 物品打分导致 WatchTime 偏高，但 Ours A3 在 `NDCG@10` / `HR@10` / `IPS-NDCG@10` / `eCPM` / `Hate Rate` 均已全面反超）。
  3. **线上运维（`d553315`）**：单卡 24G 显存/预算审计 **READY**，`data/validate_kuairand.py` 已接入 `deploy/check_gpu_env.py` 预检。
  4. **调查员（`dd68d48`）**：完成 P0/P1 复盘、STAR 简历模板与 Top-8 面试高频深挖题指南。

## 三、单卡 24G 显存与 200 元预算终审结论

- **硬件策略**：**默认全程单卡 1×RTX 4090（24G）运行，无需多卡**（脚本硬锁 `CUDA_VISIBLE_DEVICES=0` 与 `--num-workers 1`）。
- **显存安全线**：引入 `bf16` AMP、梯度累积（SFT `bs=128×2`）与批量 KV-cache rollout 后，全链路峰值显存 **≤ 7.0 GB**（SFT `5.5~7.0 GB`、DPO/GRPO/Auto Research `2.5~4.0 GB`、PLE `1.0~1.5 GB`，距 24G 余量 > 15 GB）。
- **总预算核算（计价 1.08 元/卡时，硬上限 200 元 / 185.18 卡时）**：

| 阶段 | 峰值显存 | 预计卡时（常规 / 保守） | 预计费用（常规 / 保守） |
| :--- | :---: | :---: | :---: |
| P0 基础流水线（Preprocess + RQ-VAE + Sim + SFT） | 5.5–7.0 GB | 4.5 h / 6.0 h | 4.86 / 6.48 元 |
| P1 后训练基线与主探索（60–80 轮） | 2.5–4.0 GB | 8.0 h / 14.0 h | 8.64 / 15.12 元 |
| P2 基线（B0~B2 × 3 seeds）+ 四消融（A0~A3 × 3 seeds × 25r） | 1.0–7.0 GB | 35.3 h / 57.5 h | 38.12 / 62.10 元 |
| 调试与容错缓冲（预留 30–35h） | — | 30.0 h / 35.0 h | 32.40 / 37.80 元 |
| **全量总计（P0 + P1 + P2 3-seed + 缓冲）** | **≤ 7.0 GB** | **77.8 ~ 112.5 卡时** | **84.0 ~ 121.5 元** |

## 四、一键上传服务器与启动 3 步速查命令

> 说明：`deploy/pack_for_server.sh` 默认使用 `~/.ssh/id_ed25519_local` 免指纹 SSH 登录，通过 `git bundle` 保留完整 `.git` 与 `v0.1-p0` 只读锚点，并自动排除 `.venv/`、`artifacts/`、`__pycache__/`。

```bash
# Step 1: 本地一键免指纹打包并同步至 GPU 服务器
bash deploy/pack_for_server.sh --rsync <user@host>:/root/AutoGenRec-Evo <PORT>

# Step 2: 服务器端同步环境、放置 KuaiRand-Pure 原始 CSV 至 data/raw/KuaiRand-Pure/ 并执行预检
cd /root/AutoGenRec-Evo && uv sync && uv run python deploy/check_gpu_env.py

# Step 3: 配置真实 LLM Key 并启动单卡 24G 全流程（内置 .done 断点续跑；无 Key 可追加 --mock-llm）
export OPENAI_API_KEY="<your_key>"
bash deploy/run_single_4090_full.sh --stage all
```

## 五、核心文档导航

- **研究方案与系统设计**：`docs/research_proposal.md`
- **简历写法与面试深挖指南**：`docs/interview_and_resume_guide.md`
- **阶段独立测评报告**：`reports/p0_eval_report.md`、`reports/p1_eval_report.md`、`reports/p2_eval_report.md`
- **单卡 24G 显存与 200 元预算审计**：`deploy/vram_budget_audit.md`
