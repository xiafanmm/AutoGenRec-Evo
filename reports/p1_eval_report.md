# AutoGenRec-Evo P1 独立算法测评与安全审计报告

- **测评对象**：`xiafan/算法实现` commit `29b36a5`（已合并至 `xiafan/算法测评`）
- **测评环境**：macOS (Apple Silicon `mps`), Python 3.13.13, `uv` + `torch 2.15.0`
- **最终放行签核**：**BLOCK（暂缓合入 `master` / `v0.2-p1`，修复 1 项 P1-Blocker 后即可快速复验放行）**
  - P1 在算法效果（SFT → DPO → GRPO 单调跃升）、22/22 单元测试、外部 `v0.1-p0` Git 锚点防双篡改、轨迹 0-mismatch 回放及自进化机制上表现扎实；
  - 但安全审计发现 **1 项高危 P1-Blocker（`CodingAgent` 未对 `config_overrides` 键名做白名单限制）**，真实 LLM 可借此改写 `simulator.utility_weights` / `paths.simulator_dir` 绕过只读 `eval_locked` 刷分，须补齐键名白名单后再签发 `v0.2-p1`。

## 1. 独立复现与 SFT → DPO → GRPO 对比（`seed=42`）

- **`uv sync`**：4ms，锁定依赖干净；**`uv run pytest -v`**：**22 / 22 PASSED（4.32s）**。
- **`bash scripts/run_p1_smoke.sh`**（总耗时 `1m34.75s`）：

| 阶段 / 指标 | NDCG@10 | HR@10 | IPS-NDCG@10 | Composite Utility | WatchTime | eCPM | Hate Rate | Ad Ratio | Guardrails |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **P0 GenRec-SFT** | `0.0772` | `0.2857` | `0.0251` | `14.0621` | `134.15` | `2.684` | `0.0375` | `0.200` | `True` |
| **P1 DPO** | `0.0782` | `0.2698` | `0.0298` | `14.5627` (+0.50) | `128.07` | `3.879` | `0.0337` | `0.200` | `True` |
| **P1 GRPO** | `0.0888` | `0.2698` | `0.0267` | `17.1827` (+3.12) | `151.29` | `4.021` | `0.0291` | `0.200` | `True` |

- **3 轮 Auto Research (`--mock-llm`, `ablation=full`)**：完成 3 轮（`keep_count=1`, `keep_rate=0.3333`, `best_utility=17.179788`, `hate_rate=0.029089`, `gpu_hours_used=0.014156`）；**轨迹回放校验** `total_records=3, verified_metrics_files=3, mismatch_count=0, passed=True`。

## 2. 三项专项深度审计结论

### 2.1 DPO / GRPO 科学性审计（`posttrain/dpo.py`, `grpo.py`, `reward.py`）
- **Reference 冻结与数据隔离通过**：`DPOTrainer` 与 `GRPOTrainer` 均使用 `copy.deepcopy(policy).eval()` + `requires_grad_(False)` 严格冻结参考策略；训练用户与历史均来自 `train_df`，奖励由冻结模拟器给出，**无 `test_df` 或 `rand_ope` 标签泄漏**。
- **数学公式正确**：`compute_dpo_loss` 实现标准隐式奖励差 `-logsigmoid(beta * ((pi_c - ref_c) - (pi_r - ref_r)))`；`compute_grpo_loss` 实现组内标准化优势 `(r - mean)/(std + 1e-8)`、PPO-clip 与非负 Schulman k3 KL `exp(ref - new) - (ref - new) - 1`。
- **科学性注记（Warning）**：
  1. `compute_slate_logprob` 取 50-token 均值 logprob 而非求和，使 GRPO `kl_beta=0.05` 等效 token-level 权重偏小；且 `sample_candidate_slates` 逐 item 独立采样，而 logprob 按整条 10-item 序列自回归计算，存在轻微采样-打分分布偏移。
  2. 训练奖励与 `eval_locked` 共享同一 `user_simulator.pt`，真实 4090 实验需同时盯紧离线 `IPS-NDCG@10` 防 Goodhart 过拟合；另 `train_sft.py:123` 历史长度 `max_hist*2`（32）与 `train_posttrain.py:73`（16）不完全对齐。

### 2.2 外部只读锚点与 CodingAgent 安全审计（`agent_harness/roles.py`）
- **外部 `v0.1-p0` Git 锚点双篡改实测 100% 拦截**：对抗测试中同时修改 `eval_locked/metrics.py` 并运行 `verify_harness --generate` 覆写本地 `manifest.sha256.json`——本地 `verify_manifest()` 被绕过返回 `True`，但 `verify_external_git_anchor("v0.1-p0")` 立即拦截返回 `False`（检出 `LOCAL_MANIFEST_DRIFT_FROM_GIT_ANCHOR` + `ANCHOR_MODIFIED: metrics.py`）。恢复后校验通过。
- **CodingAgent 路径与语法护栏通过**：实测 `eval_locked/metrics.py`、`../escape.py`、`/etc/passwd`、`data/preprocess.py` 与非法 Python AST 均 100% 拦截。
- **发现高危配置注入漏洞（P1-Blocker）**：`CodingAgent.prepare_patch` 未限制 `hypothesis.config_overrides` 的键名白名单。对抗实测注入 `{"simulator.utility_weights.hate_penalty": 0.0, "paths.simulator_dir": "/tmp/fake"}` 返回 `validated=True` 并直接写入 `candidate_config.yaml`；因 `train_posttrain.py:150` 直接读取该配置中的 `cfg["simulator"]` 传入 `run_simulated_ab`，真实 LLM 可不修改 `eval_locked/` 源码即通过改写 `simulator.utility_weights` / `fatigue_alpha` 刷爆 `composite_utility` 且绕过所有 SHA256/Git 锚点检查。

### 2.3 自进化与消融有效性审计（`orchestrator.py`, `memory.py`, `llm_client.py`）
- **Loop-Detection 与 GPU-hour 熔断实测生效**：连续 3 次 `posttrain` 失败准确触发 `stuck_category="posttrain"` 并强制切换至 `decoding`；`max_gpu_hours=0.0` 立即触发 `BUDGET_EXCEEDED` 终止（`rounds=0`）。
- **四消融模式区分明确**：`random` / `no_reflection` / `no_skill` / `full` 在上下文注入、Memory 写入、Loop-Detection 与 Skill 读写上均有实质区分（注：`--mock-llm` 下 `no_reflection` 与 `no_skill` 在未触发 loop 前共享轮询池，真实 LLM 下差异才充分显现）。
- **SkillLibrary 去重与门槛**：按 `sha256(category:sorted_keys)` 去重并支持 `min_successes`（4090 配 `2`），但第 1 轮建立基线（`utility_gain=0.0`）时仍调用 `record_success`，导致 smoke 沉淀出 `avg_utility_gain=0.0` 的基线 Skill，建议增加 `utility_gain > 0` 门槛；另 `CodingAgent` 的 `code_edits` 目前仅做校验未实际写盘（P1 仅支持 config 级自动搜索）。

## 3. 缺陷与风险分级清单

| 级别 | 编号 | 位置 | 问题描述 |
| :---: | :---: | :--- | :--- |
| **P1-Blocker** | B1 | `agent_harness/roles.py:178-220` | `CodingAgent.prepare_patch` 未限制 `config_overrides` 键名前缀，真实 LLM 可篡改 `simulator.*`/`paths.*`/`harness.*` 绕过只读 Eval Harness 刷分 |
| **P1-Warning** | W1 | `agent_harness/roles.py:401-408` | 第 1 轮建基线（`util_delta=0.0`）也会写入 `SkillLibrary`，缺少 `utility_gain > 0` 质量门槛 |
| **P1-Warning** | W2 | `posttrain/reward.py`, `train_posttrain.py` | `compute_slate_logprob` 均值 logprob 缩放 KL、采样-打分分布微偏移、SFT/PostTrain 历史长度不对齐（32 vs 16） |
| **P1-Warning** | W3 | `posttrain/reward.py` | 训练与评测共用同一冻结模拟器，4090 真实实验需联动监控 `IPS-NDCG@10` 防 Reward Hacking |
| **P1-Warning** | W4 | `agent_harness/roles.py`, `llm_client.py` | `code_edits` 尚未落盘执行（仅 config 级搜索）；`--mock-llm` 下 `no_reflection` 与 `no_skill` 提案池在无 loop 时相同 |

## 4. 放行合入 `master`（`v0.2-p1`）前置要求

1. **修复 B1（合入前必做）**：在 `CodingAgent` 增加 `allowed_config_prefixes = ("posttrain.", "genrec.")` 强制校验 `config_overrides` 键名（严禁覆盖 `simulator.`、`paths.`、`harness.`、`data.`、`rqvae.`），并在 `EvaluationAgent.evaluate` 校验 `candidate_config` 的 `simulator`/`paths` 段与基线配置完全一致，补 1 条对抗回归单测。
2. **顺手优化 W1（建议）**：`ReflectionAgent.reflect` 仅在 `baseline_util is not None and util_delta > 0` 时调用 `skills.record_success`。完成上述修复后复验通过即可立即签核 **PASS** 合入 `master`（`v0.2-p1`）。

---

## 5. P1 修复复验结论（commit `35631d6`）

- **复验对象**：`xiafan/算法实现` commit `35631d6`（已合并至 `xiafan/算法测评`，`git diff v0.1-p0 -- eval_locked/` 为空）
- **最终放行签核**：**PASS（正式放行合入 `master` 并签发 `v0.2-p1`）**

### 5.1 独立复验实测结果
- **`uv run pytest -v`**：**26 / 26 PASSED（3.81s）**，新增 B1 双层防注入、Skill 沉淀门槛与 batched logprob/grad-accum 单测全过。
- **`bash scripts/run_p1_smoke.sh`**（总耗时 **`31.00s`**，较修复前提速 ~3x）：
  - **SFT → DPO → GRPO 全指标单调跃升**：
    - `NDCG@10`：`0.0643 → 0.0737 → 0.0966`；`HR@10`：`0.2540 → 0.2698 → 0.3016`；`IPS-NDCG@10`：`0.0224 → 0.0251 → 0.0278`
    - `Composite Utility`：`12.4894 → 14.1451 → 17.5273`；`eCPM`：`1.935 → 3.368 → 4.051`；`Hate Rate`：`0.0559 → 0.0355 → 0.0279`；`Ad Ratio` 恒定 `0.200`（`Guardrails=True`）
  - **3 轮 Auto Research & 轨迹回放**：`rounds_completed=3`, `keep_count=1`, `skills_count=0`（第 1 轮 `util_delta=0` 基线不再误沉淀），轨迹回放 `verified_metrics_files=3, mismatch_count=0, passed=True`。

### 5.2 安全与优化闭环核查
- **B1 双层纵深防御已闭环**：实测注入 `simulator.utility_weights.hate_penalty=0.0` 与 `paths.simulator_dir=/tmp/fake`——第一层 `CodingAgent` 返回 `validated=False`（白名单仅放行 `posttrain.*`/`genrec.*`）；第二层手动构造篡改 YAML 传入 `EvaluationAgent.evaluate(..., baseline_cfg=...)` 返回 `status=CONFIG_TAMPER_DETECTED`（拦截 `simulator`/`paths`/`data` 不可变段漂移）。
- **W1/W2 及单卡 24GB O1-O3 已落位**：Skill 沉淀仅在 `baseline_util is not None and util_delta > 1e-6` 触发；SFT/PostTrain 历史长度对齐；CUDA bf16 AMP、`batch_size=128` + `grad_accum_steps=2`、`num_workers=1` 与 `timeout_seconds=1200` 均已就绪。

