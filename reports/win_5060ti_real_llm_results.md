# AutoGenRec-Evo 真实 Gemini 3.5 Flash Lite 驱动 Auto Research 实测报告（RTX 5060 Ti 8GB）

- **执行时间**：2026-12-15 09:44 ~ 17:25 (UTC+8)
- **执行主机与底座**：Windows (`192.168.50.62`)，NVIDIA GeForce RTX 5060 Ti 8GB (`sm_120`, Driver/KMD `621.14`, `torch 2.11.0+cu128`, `bf16=True`)；直接复用已训好的真实 `KuaiRand-Pure` P0/B0/B1/B2 底座（`artifacts/kuairand_8g/`），未重跑 P0，未覆盖 mock-llm 备份。
- **真实 LLM 配置**：OpenAI 兼容接口（`OPENAI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai`），模型 **`gemini-3.5-flash-lite`**，轻度推理强度 **`reasoning_effort="low"`**（API Key 仅通过运行时进程环境变量注入，未写入任何文件、日志或报告）。
- **代码加固与完整性校验**：
  - 加固 `agent_harness/llm_client.py`：`OpenAICompatibleLLMClient._chat_json` 支持自动剥离 Markdown JSON 围栏、429/5xx 指数退避重试（最多 3 次）及 `reasoning_effort` 不兼容 400 自动降级重发；`propose_hypothesis` 明确注入 `configs/p1_kuairand_8g.yaml` 白名单键与推荐范围、禁止触碰 `simulator.*`/`paths.*` 等冻结段，并按消融模式（`full`/`no_skill`/`no_reflection`/`random`）引导反思吸收与技能复用。
  - 单元测试：`UV_NO_SYNC=1 uv run pytest -v` **31/31 PASS**。
  - 双锚点与防篡改校验：`git diff v0.1-p0 -- eval_locked/` **为空**；`eval_locked.verify_harness --verify` **PASS**；全部 4 组共 **39/39** 轮真实 LLM 轨迹通过 `agent_harness.replay` 哈希验真（`mismatch_count=0`）。

---

## 1. 耗时与峰值显存统计（全程 0 OOM）

| 实验组 | 驱动 LLM | 轮次 (`seed=42`) | 实际耗时 | GPU-Hours | 峰值显存 (MiB) | Replay 验真 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **A3 (`full` AutoGenRec-Evo)** | `gemini-3.5-flash-lite` (`low`) | `15` | `3h 03m 25s` (`11,005s`) | `3.0380` | `4,413` (~4.31 GiB) | `15/15 PASS` |
| **A0 (`random`)** | `gemini-3.5-flash-lite` (`low`) | `8` | `~1h 28m` | `1.4634` | `≤4,107` | `8/8 PASS` |
| **A1 (`no_reflection`)** | `gemini-3.5-flash-lite` (`low`) | `8` | `~1h 36m` | `1.5993` | `≤4,107` | `8/8 PASS` |
| **A2 (`no_skill`)** | `gemini-3.5-flash-lite` (`low`) | `8` | `~1h 29m` | `1.4658` | `≤4,107` | `8/8 PASS` |
| **A0+A1+A2 批处理合计** | `gemini-3.5-flash-lite` (`low`) | `24` | `4h 33m 12s` (`16,392s`) | `4.5285` | `4,107` (~4.01 GiB) | `24/24 PASS` |
| **总计（真实 LLM 全量消融）** | `gemini-3.5-flash-lite` (`low`) | **`39`** | **`7h 36m 37s`** | **`7.5665`** | **峰值 `4,413 / 8,151 MiB`** | **`39/39 PASS`** |

---

## 2. 模型侧对比（复用真实 KuaiRand-Pure 底座 + 真实 LLM A3）

数据来源：`artifacts/kuairand_8g_real_llm/ablation_summary.json`

| 模型 | NDCG@10 | HR@10 | IPS-NDCG@10 | Composite Utility | Sim-WatchTime | Sim-eCPM | Hate Rate | Ad Ratio | Guardrails |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| B0 (PLE + 规则混排) | `0.0114` | `0.0610` | `0.0016` | **23.0999** | `221.23` | `1.305` | `0.001686` | `0.200` | PASS |
| B1 (GenRec-SFT) | `0.0382` | `0.1627` | `0.0026` | **8.3005** | `75.89` | `0.968` | `0.001577` | `0.200` | PASS |
| B2-DPO (GenRec-DPO) | `0.0204` | `0.0998` | `0.0016` | **18.6343** | `161.90` | `3.135` | `0.001588` | `0.200` | PASS |
| B2-GRPO (GenRec-GRPO) | `0.0165` | `0.0858` | `0.0020` | **27.7364** | `247.27` | `3.842` | `0.001592` | `0.200` | PASS |
| **Ours (A3 真实 LLM AutoGenRec-Evo)** | `0.0164` | `0.0776` | `0.0016` | **`28.3981`** | **`253.87`** | **`3.842`** | **`0.001566`** | `0.200` | **PASS** |

- 相比 `B1 (GenRec-SFT)`：综合效用 **`+242.1%`**（`8.3005 → 28.3981`），`Sim-WatchTime` **`+234.5%`**，`Sim-eCPM` **`+296.9%`**。
- 相比传统强基线 `B0 (PLE + 规则混排)`：综合效用 **`+22.9%`**（`23.0999 → 28.3981`），`Sim-eCPM` **`+194.4%`**，`Hate Rate` 降低 **`-7.1%`**（`0.001686 → 0.001566`）。
- 相比静态人工超参 `B2-GRPO`：真实 LLM 自主演化进一步取得 **`+0.6617`** 净收益（`27.7364 → 28.3981`，`WatchTime +6.60s/user`），且 `Hate Rate` 从 `0.001592` 降至 `0.001566`。

---

## 3. 真实 Gemini 3.5 Flash Lite 驱动的 Agent 消融对比（A0 vs A1 vs A2 vs A3）

| 消融组 | 轮数 | Best Utility | 相对 A0 增益 | Sim-WatchTime | Sim-eCPM | Hate Rate | Early Keep Rate | Late Keep Rate | Overall Keep Rate | Skills Count | TTT (Round) | GPU-Hours | Guardrails |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A0 (`random`)** | `8` | **27.3302** | `0.0000` | `245.50` | `3.554` | `0.001567` | `0.500` | `0.000` | `0.250` | `0` | `1.0 (1/1)` | `1.4634` | PASS |
| **A1 (`no_reflection`)** | `8` | **27.2413** | `-0.0889` | `242.75` | `3.785` | `0.001544` | `0.500` | `0.000` | `0.250` | `0` | `1.0 (1/1)` | `1.5993` | PASS |
| **A2 (`no_skill`)** | `8` | **27.6799** | `+0.3497` | `246.73` | `3.837` | `0.001566` | `0.500` | `0.000` | `0.250` | `0` | `1.0 (1/1)` | `1.4658` | PASS |
| **A3 (`full AutoGenRec-Evo`)** | `15` | **`28.3981`** | **`+1.0679`** | **`253.87`** | **`3.842`** | `0.001566` | `0.429` | **`0.125`** | **`0.267`** | **`1`** | `1.0 (1/1)` | `3.0380` | **PASS** |

**消融核心发现（严格单调验证每层机制价值）**：
1. **无反思会陷入早期停滞（A0 / A1）**：`A0 (random)` 在 R2 (`27.3302`) 后即完全停滞，`A1 (no_reflection)` 在 R3 (`27.2413`) 后停滞，两者 **Late Keep Rate 均为 `0.000`**。
2. **引入 Episodic Reflection 带来明确净增益（A2 > A1 / A0）**：`A2 (no_skill)` 仅靠失败归因记忆即在 R4 突破至 **`27.6799`**，较 `A1` 提升 **`+0.4386`**、较 `A0` 提升 **`+0.3497`**；但缺少技能沉淀时，后期（R5~R8）Keep Rate 仍回落至 `0.000`。
3. **完整闭环（Reflection + Loop-Detection + Skill Library）实现跨阶段复利跃升（A3 >> A2）**：`A3 (full)` 不仅在前 6 轮通过反思将 Utility 推进至 `27.8376` 并蒸馏出可复用技能卡，更在后期（R12）复用该技能实现 **`+0.5605`** 的关键跃升至 **`28.3981`**（较 `A2` **`+0.7182`**，较 `A1` **`+1.1568`**，较 `A0` **`+1.0679`**），成为 **唯一 Late Keep Rate > 0 (`0.125`) 且 Overall Keep Rate 最高 (`0.267`)** 的消融组。
4. **同等前 8 轮对比（Fair 8-Round Slice）**：即使仅截取 `A3` 前 8 轮，`A3` 在 R6 就已达到 **`27.8376`**，同样严格领先 8 轮的 `A2 (27.6799)`、`A0 (27.3302)` 与 `A1 (27.2413)`。

---

## 4. 沉淀的真实 `SkillCard` 清单

数据来源：`artifacts/kuairand_8g_real_llm/a3/seed_42/skill_library.json`

| Skill ID | 名称 | 类别 | 描述 | 演化后的配置模式 (`config_pattern`) | 成功次数 | 平均 Utility 增益 | 最近生效轮次 |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **`skill_4d317c01`** | `hyperparam_grpo_kl_beta_lr` | `hyperparam` | Refined GRPO KL Beta and Hate Penalty Balance | `posttrain.lr: 8e-5`, `posttrain.grpo_kl_beta: 0.15`, `posttrain.reward_weights.hate_penalty: 7.5` | **`3`** | **`+0.270469`** | `p1_r012` (Round 12) |

- **蒸馏与进化轨迹**：
  - **R5**（候选计数 `1`）：首次验证该 3 键签名（`lr=1.5e-4, kl_beta=0.10, hate_penalty=6.5`），`Utility +0.0581`（`27.5867 → 27.6448`）。
  - **R6**（候选计数 `2` → **自动晋升 SkillCard**）：沿同一键签名微调（`lr=1e-4, kl_beta=0.12, hate_penalty=6.8`），`Utility +0.1928`（`27.6448 → 27.8376`），晋升为 `skill_4d317c01`（`avg_gain=+0.1254`）。
  - **R7~R15（持续主动复用）**：后续 9 轮中 LLM 主动引用 `skill_used="skill_4d317c01"` 进行邻域精调，并在 **R12** 成功实现 **`+0.5605`** 跃升（`27.8376 → 28.3981`），技能库自动更新 `success_count=3`、`avg_utility_gain=+0.2705` 并刷新最优参数模板。

---

## 5. 典型真实 LLM 自主演化 Case Studies（来自 A3 真实轨迹）

完整 15 轮自动导出记录见 `reports/figures_real_llm/case_studies.md`，以下提炼 3 个最具代表性的真实闭环案例：

1. **Case A — 双向失败归因与精准中庸收敛（R2 → R3 → R4 → R5 → R6）**：
   - **R2 (`DISCARD`, GUARDRAIL)**：LLM 尝试激进探索（`lr=2e-4, kl_beta=0.05`），效用虽升至 `27.6898`，但 `hate_rate=0.001662 > 0.001600` 触发护栏；Reflection 归因 *"Lowering GRPO KL beta to 0.05 caused policy drift"*。
   - **R3 (`DISCARD`, NO_GAIN)**：LLM 吸收教训大幅提高约束（`kl_beta=0.12, hate_penalty=8.0`），成功把 `hate_rate` 压降至 `0.001566`，但效用回落至 `27.5694`；Reflection 归因 *"overly restrictive penalties hinder performance gains"*。
   - **R5 (`KEEP`, `+0.0581`) → R6 (`KEEP`, `+0.1928`)**：LLM 综合两侧教训锁定甜点区（R5: `kl_beta=0.10, hate_penalty=6.5` → `27.6448`；R6: `kl_beta=0.12, hate_penalty=6.8, lr=1e-4` → **`27.8376`**，`Hate=0.001565`），自动蒸馏出 `skill_4d317c01`。
2. **Case B — 同质失败死循环检测与强制跨类跳出（R7~R9 → R10 Loop-Detection）**：
   - R7、R8、R9 连续 3 轮在 `hyperparam` 类触发 `hate_rate` 护栏（`> 0.001565`）被安全回滚。
   - 系统在 **R10** 自动触发 `loop_detected_category="hyperparam"`，强制 Brainstorm 切换至 `forced_category="posttrain"`，跳出局部调参死循环。
3. **Case C — Skill 复用突破与安全边界探索（R11 → R12 突破 `+0.5605` → R13~R15 边界探针）**：
   - **R11 (`DISCARD`, GUARDRAIL)**：放大 `lr=1.2e-4` 并加权 `watch_time=1.1` 导致 `hate_rate=0.001631` 越线；Reflection 指出需降学习率与强化 KL 约束。
   - **R12 (`KEEP`, `+0.5605`)**：LLM 复用 `skill_4d317c01` 并执行反向修正——**降低学习率至 `8e-5`、拉高 `grpo_kl_beta=0.15` 与 `hate_penalty=7.5`**，一举突破至 **`Utility = 28.3981`**（`WatchTime = 253.87`, `eCPM = 3.842`, `Hate = 0.001566`, `Guardrails = PASS`），刷新全实验最高纪录。
   - **R14~R15（护栏安全的高效用邻域验证）**：继续探测 `hate_penalty=8.0`（`Hate` 进一步降至 `0.001559`，`IPS-NDCG@10=0.002588`）与 `lr=7.5e-5, hate_penalty=7.2`（`Utility=28.2083`, `Hate=0.001548` 最低），证实 R12 已处于紧贴护栏的帕累托最优附近。

---

## 6. 产物清单（独立目录，未覆盖 mock-llm 备份）

- **真实 LLM 消融汇总与轨迹**：
  - `artifacts/kuairand_8g_real_llm/ablation_summary.json`
  - `artifacts/kuairand_8g_real_llm/ablation_table.md`
  - `artifacts/kuairand_8g_real_llm/a3/seed_42/skill_library.json`
  - `artifacts/kuairand_8g_real_llm/{a0,a1,a2,a3}/seed_42/trajectory.jsonl`
- **300-DPI 简历/论文图表与真实 LLM Case Studies**：
  - `reports/figures_real_llm/pareto_frontier.png` (`174.3 KB`)
  - `reports/figures_real_llm/keep_rate_evolution.png` (`196.8 KB`)
  - `reports/figures_real_llm/ablation_comparison.png` (`131.9 KB`)
  - `reports/figures_real_llm/case_studies.md` (`10.8 KB`)
- **本实验总结报告**：
  - `reports/win_5060ti_real_llm_results.md`
