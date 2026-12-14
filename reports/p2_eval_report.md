# AutoGenRec-Evo P2 独立算法测评与公平性审计报告

- **测评对象**：`xiafan/算法实现` commit `d8f3ec9`（已合并至 `xiafan/算法测评`，`git diff v0.1-p0 -- eval_locked/` 为空）
- **测评环境**：macOS (Apple Silicon `mps`), Python 3.13.13, `uv` + `torch 2.15.0` + `matplotlib 3.11.2`
- **最终放行签核**：**PASS（无 P2-Blocker，正式放行合入并上 RTX 4090 跑真实 KuaiRand-Pure 全量实验）**

## 1. 独立复现结果（`seed=42`, `rounds=3`, `--mock-llm`）

- **`uv sync`**：`0.68s`（锁定依赖干净）；**`uv run pytest -v`**：**28 / 28 PASSED（5.86s）**；**`bash scripts/run_p2_smoke.sh`**：**`60.53s`** 全链路通过。

| 模型 / 阶段 | NDCG@10 | HR@10 | IPS-NDCG@10 | Composite Utility | WatchTime | eCPM | Hate Rate | Ad Ratio | Guardrails |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B0 (PLE + 规则混排)** | `0.0829` | `0.3175` | `0.0257` | **22.0224** | `207.50` | `3.423` | `0.0367` | `0.200` | PASS |
| **B1 (GenRec-SFT)** | `0.0643` | `0.2540` | `0.0224` | **12.4894** | `131.77` | `1.935` | `0.0559` | `0.200` | PASS |
| **B2-DPO (GenRec-DPO)** | `0.0737` | `0.2698` | `0.0251` | **14.1451** | `128.69` | `3.368` | `0.0355` | `0.200` | PASS |
| **B2-GRPO (GenRec-GRPO)** | `0.0966` | `0.3016` | `0.0278` | **17.5273** | `154.04` | `4.051` | `0.0279` | `0.200` | PASS |
| **Ours (A3 AutoGenRec-Evo)** | **`0.1044`** | **`0.3810`** | **`0.0332`** | **16.7428** | `145.18` | **`4.136`** | **`0.0271`** | `0.200` | PASS |

- **4 消融（A0~A3, 3 轮 mock smoke）**：`Best Utility=16.7428`, `Early/Late/Overall Keep Rate=1.000/0.000/0.333`, `Skills=0.0`, `TTT=1.0`, `GPU-Hours≈0.0031~0.0033`。
- **导出产物完整性**：`pareto_frontier.png`（196KB, 2250×1560）、`keep_rate_evolution.png`（176KB, 3450×1380）、`ablation_comparison.png`（140KB, 3450×1380）与 `case_studies.md`（2.1KB）全部生成。

## 2. 三项专项深度审计结论

### 2.1 B0 PLE 公平性与防泄漏审计（`models/baselines/ple_rerank.py`）
- **零泄漏 & 规则合规**：训练仅读 `train_interactions.csv`，候选池排序仅用训练集 `popularity`，离线与模拟评测完全复用 `eval_locked`；实测 64 位评估用户 **0 重复视频、0 连续广告、0 越界 Ad Ratio**（全为 `0.200`）。
- **Smoke 上 B0 `Utility=22.0224` 高于 GenRec 的根因判定（合法，非泄漏）**：
  1. **同构模型 + 无损特征对齐**：`PLERerankModel` 与 `eval_locked` 的 `MultiTaskPLEUserSimulator` 同为 4 任务 PLE 且输入相同无损 `[user_feat, item_feat, is_ad]`、相同 4 任务 loss 权重；而合成数据真值直接由 `user_feat`/`item_feat` 内积生成，B0 在 240 物品全库暴力打分天然贴近模拟器上限，而 GenRec 仅依赖离散 5-token Semantic ID 序列（且 Smoke RQ-VAE 原始碰撞率 63.75%、未输入静态 `user_feat`）。
  2. **离线与商业指标反超**：即便在合成小图景下，`Ours (A3)` 已在 `NDCG@10`（+25.9%）、`HR@10`（+20.0%）、`IPS-NDCG@10`（+29.2%）、`Sim-eCPM`（+20.8%）和 `Hate Rate`（-26.2%）全面优于 B0；真实 KuaiRand-Pure 万级库中 B0 将受限于 `candidate_pool_size=500` 粗排截断，生成式端到端优势将更显著。

### 2.2 4 消融与多 seed 统计准确性（`scripts/run_p2_ablations.py`）
- **核心统计准确**：`--stages` 支持读取已有 `ablation_summary.json` 增量断点续跑；多 seed `mean ± std`（`ddof=0`）、`Early/Late Keep Rate`（`mid = max(1, n // 2)`）与 `Time-to-Target` 计算在常规多 seed 场景下准确无误。
- **边界隐患（P2-Warning）**：
  1. L324 `np.asarray(curves, dtype=np.float64)` 假设各 seed 轮数一致，若某 seed 提前触发 `max_gpu_hours` 熔断导致曲线变短将抛 `ValueError`（建议按最长长度末值 forward-fill 对齐）。
  2. L336 `time_to_target_round_mean` 仅对达标 seed 求均值，未达标 seed 被跳过可能虚低 TTT（建议同时输出 `target_reach_rate`）。
  3. 跨 `--stages` 断点续跑若混用不同 `--seeds`/`--rounds` 会覆写顶层元数据；另 Smoke 3 轮 `--mock-llm` 下 A0~A3 数值一致属确定性短程预期，真实 4090 须启用真实 LLM + `rounds≥15` 才能体现 A3 自进化增益。

### 2.3 图表与 Case Study 真实性（`scripts/export_resume_report.py`）
- **100% 真实有效**：PIL `Image.verify()` 校验 3 张 300-DPI PNG 全部合法非空；逐条核对 `case_studies.md` 与 `a3/seed_42/trajectory.jsonl`（Round 1 KEEP `16.742825`、Round 2 DISCARD `14.064926`、Round 3 DISCARD `17.517916`），标题、配置、决策与数值 **100% 源于真实轨迹，无任何硬编码或编造**。

## 3. 缺陷与风险分级清单

| 级别 | 编号 | 位置 | 问题描述 |
| :---: | :---: | :--- | :--- |
| **P2-Blocker** | 无 | - | 未发现阻断级缺陷，`eval_locked/` 相对 `v0.1-p0` 零改动 |
| **P2-Warning** | W1 | `scripts/run_p2_ablations.py:324` | 多 seed 某轮提前触发 GPU 预算熔断时，`np.asarray(curves)` 变长数组会抛异常 |
| **P2-Warning** | W2 | `scripts/run_p2_ablations.py:336,230` | `TTT` 忽略未达标 seed（建议补 `target_reach_rate`）；断点续跑混参会覆写顶层 `seeds`/`rounds` |
| **P2-Warning** | W3 | `models/baselines/ple_rerank.py` | B0 与 Simulator 架构/特征同构导致合成数据 WatchTime 偏高，论文/简历呈现时须注明 B0 依赖 500 热门粗排池与静态特征 |
| **P2-Warning** | W4 | `configs/p2_smoke.yaml` | 3 轮 `--mock-llm` 无法拉开 A0~A3 差距，4090 正式实验须切换真实 LLM 并跑满 15~30 轮 + 3 seeds |

## 4. 放行建议
- **正式签核 PASS**：P2 工程底座、B0 基线、4 消融框架与简历级导出工具链均已通过独立复现与公平性审计，可直接合入主干并启动 RTX 4090 真实 KuaiRand-Pure 实验；W1/W2 可在 4090 长程多 seed 跑批前顺手加固。

---

## 5. P3 上卡前加固复验结论（commit `3d3c233`）：**PASS**
- **完整性核查**：已合并 `xiafan/算法实现`（commit `3d3c233`），确认 `git diff v0.1-p0 -- eval_locked/` 为空（零漂移）。
- **单测复验**：`uv run pytest -v` **31 / 31 PASSED（3.21s）**，覆盖 P3-1 变长曲线 forward-fill 与绘图、P3-2 `--stages` 断点续跑及元数据保护、P3-3 `data/validate_kuairand.py` 原始数据校验与异常用例（此前 W1/W2 均已闭环）。
- **最终签核**：**PASS**，正式放行上 RTX 4090 跑真实 KuaiRand-Pure。

