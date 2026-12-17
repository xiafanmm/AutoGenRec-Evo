# AutoGenRec-Evo v0.6 高杠杆迭代路线图与天花板诊断方案

> 锚定基线：`master` @ `v0.5.2-colab-t4-fix`（`54c8649`）｜ 评测红线：`eval_locked/` 相对 `v0.1-p0` **零改动**
> 算力红线：Colab 总上限 **100.0 CU**（严守「本地 CPU 单测 → T4 冒烟 → L4/A100 正式跑」防浪费铁律）
> 核心原则：**先测天花板、只做机制/结构级高杠杆升级、拒绝微小超参内卷、触顶即用硬数据果断止损**。

---

## 1. 现状瓶颈与可计算的天花板诊断（Oracle Upper Bound）

### 1.1 真实 KuaiRand-Pure 基线阶梯（v0.4, `num_eval_users=2,000`, `Ad Ratio=0.200`）
- 模型阶梯：`B1 SFT (8.3005)` → `B2-DPO (18.6343)` → `B0 PLE (23.0999)` → `B2-GRPO (27.7364)` → `A3 Real-LLM 15r (28.3981)`。
- 关键信号：从静态 `B2-GRPO` 到 15 轮真实 LLM `A3` 仅再增 **`+0.6617`**（`WatchTime +6.60s`, `eCPM 3.842` 完全持平, `Hate 0.001592 → 0.001566`），且 R13~R15 紧贴护栏震荡。**投入 L4 算力前，必须先定量回答：`28.40` 距离冻结仿真器理论上限究竟还有多少真实空间？**

### 1.2 三大核心结构性短板（含 v0.5 审计遗留 W1~W3）
1. **Slate 级粗粒度信用分配 + Train/Eval 分布与疲劳错配（第一算法杠杆）**：
   - **梯度互伤**：`posttrain/reward.py:168`（`compute_slate_logprobs_batch`）将 10 物品 × 5 token 的 log-prob 压成单一标量均值，`posttrain/grpo.py:33-42` 用整条 slate 的单一组优势更新所有物品，浪费了 `SimulatorRewardScorer` 已算出的逐槽位 `(eff_play, eff_ecpm, eff_hate)` 信号，导致高收益自然内容与高厌恶广告梯度互相污染。
   - **Train/Eval 条件分布错位**：GRPO 训练算自回归序列概率 $P(i_1,\dots,i_{10}\mid u)$，而推理期 `models/genrec/trie.py` 对每个候选物品独立计算 $P(i_j\mid u)$ 后按 `_interleave_mix_slate` 硬编码插入广告位 `{3, 6}`。
   - **硬编码广告位放大疲劳损耗**：由 `eval_locked/user_simulator.py:187` 疲劳系数 $f_t=\exp(-0.15\cdot \text{ads\_so\_far}_t - 0.20\cdot \text{consec}_t)$ 可知，广告前置在 `{3, 6}` 使槽位 `4~5` 永久损失 `14%`、槽位 `7~9` 永久损失 `26%` 观看时长，同时 `ad_density` 推高后置广告厌恶率。
2. **静态标量惩罚 vs 硬阈值护栏冲突（导致 >50% 轮次无效回滚）**：
   - v0.4 真实 A3 轨迹中 R2/R7/R8/R9/R11 均因 `hate_rate` 越线 `3e-5 ~ 9e-5` 被 `DISCARD`，LLM 被迫浪费近半数轮次手动二分 `hate_penalty`（`6.5→6.8→7.5→8.0`）与 `kl_beta`。`GRPOTrainer` 训练期对 `baseline_hate_rate` 完全盲视，缺少在线拉格朗日对偶约束。
3. **Code-Level 演化空间偏窄 + v0.5 真实数据空白与审计遗留（W1~W3）**：
   - `posttrain/evolvable_strategy.py` 仅暴露 `transform_advantages` 与 `schedule_kl_beta`，无法介入逐物品优势加权、对偶乘子更新或槽位编排；且 v0.5 的异构 **Blind Judge B (`DCNv2-CrossNet+ResGLU`)** 尚未在真实 KuaiRand-Pure 上运行，无法排除 `28.40` 存在 PLE Goodhart 过拟合。

| 审计编号 | 精确位置 | 现存缺陷 | v0.6 闭环修复与回归验证 |
| :---: | :--- | :--- | :--- |
| **W1** | `agent_harness/roles.py:43-67` | 导入黑名单可被 `import posix`/`_io`/`linecache` 绕过 | 改为严格白名单 `ALLOWED_IMPORT_ROOTS = {"__future__", "math", "torch", "typing"}` + 红队单测 100% 拦截 |
| **W2** | `scripts/run_p2_ablations.py:37,54,131` | `ddof=0` 低估小样本方差；全轮失败填 `0.0` 拉偏均值 | `n>=2` 改 `ddof=1`；无护栏通过解记 `None` 并 masked 聚合 |
| **W3** | `scripts/run_p2_ablations.py:565-579` | Blind Judge B 评测 `final-best` 而非 `fair_round-best` | 同步导出 `fair_round-best` 推荐路径，Blind Judge B 双口径输出 Spearman $\rho$ |

### 1.3 Step 0：30 秒 Frozen Simulator Oracle 上界诊断脚本（必跑前置门禁）
新增只读脚本 `scripts/diagnose_oracle_upper_bound.py`（**零修改 `eval_locked/`**，复用已训 `artifacts/kuairand_8g/` 底座）：
- **执行入口**：`uv run python scripts/diagnose_oracle_upper_bound.py --config configs/p2_kuairand_8g.yaml --num-users 500 --output reports/v06_oracle_diagnosis.json`（T4/L4 上 `500×7,583=3.79M` 行分块 AMP 前向耗时 **15~25 秒**；全量 `2,000` 用户约 45 秒）。
- **三级嵌套上界（均经 `eval_locked.user_simulator.run_simulated_ab` 严格评分）**：
  1. **`Oracle-1 (Fixed-Slot {3,6} Item Oracle)`**：锁定现有 `_interleave_mix_slate` 的 `{3, 6}` 广告位，全库贪心选取最优 8 自然 + 2 广告（满足 `hate_rate <= baseline`）→ **量化纯选品/策略学习理论空间**。
  2. **`Oracle-2 (Joint Slot+Item Oracle)`**：枚举代表性非连续 1~2 广告位布局（`{3,6}`, `{5,8}`, `{6,9}`, `{7,9}`, `{8}`）并联合最优填槽 → **量化打破硬编码槽位编排的增量天花板**。
  3. **`Oracle-3 (Beam-Pool Rerank Oracle)`**：仅在当前 `genrec_grpo.pt` 实际解码出的 Top-32 候选池内做最优 10-item 组合 → **剥离“模型探索不足”与“解码/混排损失”**。
- **同步基线盲评**：在 Step 0 同步对 v0.4 已有 `B0/B1/B2-DPO/B2-GRPO/A3` 推荐列表跑一次真实 KuaiRand-Pure **Blind Judge B**（~10 min），拿到真实 Spearman $\rho_0$ 基线。
- **Step 0 硬止损与路由门禁（自动写入 `reports/v06_oracle_diagnosis.json`）**：
  - JSON 必备字段：`baseline_a3_utility` (`28.3981`)、`oracle_1_fixed_slot`、`oracle_2_joint_slot`、`oracle_3_beam_rerank`、`best_ad_layout`、`headroom_total` (`oracle_2 - 28.40`)、`headroom_slot` (`oracle_2 - oracle_1`)、`headroom_policy` (`oracle_1 - 28.40`)、`blind_judge_b_spearman_rho`、`recommended_action`。

| 诊断分支 | 判定条件 | 推荐动作 (`recommended_action`) | 预期总耗 (CU) |
| :--- | :--- | :--- | :---: |
| **触顶止损** | `headroom_total < 1.0` | `STOP_LOSS_SATURATED`：跳过 Iter-1/2，仅修 W1~W3 + Blind Judge B 输出天花板实证报告 | **< 4.0** |
| **槽位主导** | `headroom_slot >= 0.8` 且 `headroom_policy < 1.0` | `PRIORITIZE_SLOT_AND_JUDGE`：Iter-1 聚焦疲劳感知槽位编排，跳过复杂梯度探索 | **~15.0** |
| **策略主导** | `headroom_policy >= 1.5` | `RUN_FULL_V06_PIPELINE`：全量执行 Iter-1 → Iter-2 → Iter-3（3-Seed 终验） | **~52.6** |
| **过拟合警报** | `blind_judge_b_spearman_rho < 0.50` | `STOP_LOSS_GOODHART`：暂停追高主仿真器，优先校准 KL 约束与 Judge 一致性 | **< 6.0** |

---

## 2. 三轮高杠杆迭代设计（按 ROI 排序）

### Iter-1（最高 ROI）：Item-Level Credit Assignment GRPO + Train/Eval 对齐 + 疲劳感知槽位编排
- **出发点与假设**：
  - 痛点：50-token 均值 log-prob 抹平逐物品贡献；训练自回归与推理独立解码错位；硬编码 `{3,6}` 引发后段 14%~26% 疲劳衰减。
  - 假设：将 GRPO 升级为**逐物品独立条件概率 $\log P(i_{g,k}\mid u)$ + 逐槽位边际优势 $A_{g,k}$**，同时将 `_interleave_mix_slate` 升级为**疲劳感知非连续编排**（依据 `Oracle-2` 选定最优后置非连续位如 `{7,9}`），可同步提升主仿真器与 Blind Judge B 效用。
- **机制级改动与核心接口**：
  - `posttrain/reward.py`：
    - 新增 `score_slates_per_item()` 返回 `(G, K)` 逐槽位 `(item_util, item_hate, is_ad)`；
    - 新增 `compute_item_logprobs_batch()` 对每个物品独立 conditioned on `user_ctx` 计算 $\frac{1}{5}\sum_{t=1}^5 \log P(s_{k,t}\mid u, s_{k,<t})$，严格对齐推理分布。
  - `posttrain/grpo.py`：`compute_grpo_loss` 支持 `credit_mode="item_level"`，对 $(G, K)$ 逐槽位组内标准化优势并计算 Item-level PPO-clip + Schulman k3 KL。
  - `models/genrec/trie.py`：`_interleave_mix_slate` 新增可配置 `ad_slot_strategy`（`fixed_interleave` | `late_nonconsec` | `fatigue_aware`），加入 `genrec.ad_slot_strategy` 白名单键。
- **本地 / T4 冒烟验收**：
  - 本地 `uv run pytest -v` 全绿（新增 `(G, K)` 梯度有限/无 NaN 单测与槽位策略单测）；
  - T4 200-user KuaiRand 子集上 `GRPO-v2` 相对旧 `GRPO` Utility $\ge +0.30$，单轮耗时增幅 $\le 15\%$。
- **L4 正式实验 Keep 门槛**：真实 KuaiRand-Pure 2,000 用户上，静态 `B2-GRPO-v2` 相对 `B2-GRPO (27.74)` 提升 **$\ge +0.80$**（即 $\ge 28.54$，直接超越 v0.4 15 轮 A3），Guardrails PASS，且 **Blind Judge B Utility 同步正增长**。
- **止损条件**：若 L4 相对 `B2-GRPO (27.74)` 增益 $< +0.30$，或 Blind Judge B 出现负向背离（Goodhart 信号），立即回滚并记录踩坑归因，停止继续打磨单步策略梯度变体。

### Iter-2（次高 ROI）：Primal-Dual 拉格朗日护栏约束 + 扩展 Code-Level 演化面 + W1 白名单闭环
- **出发点与假设**：
  - 痛点：v0.4 A3 超半数轮次因 `hate_rate` 轻微越线回滚；`evolvable_strategy.py` 杠杆不足且存在 W1 AST 黑名单逃逸风险。
  - 假设：在 GRPO 训练环引入**在线拉格朗日对偶乘子** $\lambda_h \leftarrow \text{clip}\big(\lambda_h + \eta_\lambda(\bar{h}_{\text{batch}} - h_{\text{target}}), 0, \lambda_{\max}\big)$，并将对偶更新与逐物品加权开放为 `evolvable_strategy.py` 的可演化钩子，可在压低护栏违约率的同时释放 Code-Level Agent 的结构级收益。
- **机制级改动与核心接口**：
  - `posttrain/evolvable_strategy.py` & `posttrain/grpo.py`：新增 `update_hate_multiplier(lam, batch_hate, target_hate)` 与 `weight_item_advantages(item_adv, item_hates, is_ad)`；`GRPOTrainer` 接入 `target_hate_rate` 执行在线对偶更新，动态压制高厌恶物品梯度。
  - `agent_harness/roles.py`：落地 **W1 严格白名单**（`ALLOWED_IMPORT_ROOTS`），并升级子进程接口冒烟校验新增函数签名与有限性。
  - `agent_harness/llm_client.py`：更新 `WHITELIST_TUNING_GUIDE`，暴露新 `code_edits` 钩子与 `genrec.ad_slot_strategy` 键。
- **本地 / T4 冒烟验收**：
  - 红队单测 100% 拦截 `import posix`/`_io`/`linecache` 与 NaN/Inf/错误 shape 返回；
  - T4 200-user 3 轮 A3 冒烟中 `code_patch_applied >= 1` 且护栏违约率低于无对偶基线。
- **L4 正式实验 Keep 门槛**：真实 KuaiRand-Pure `A3 (8~10r)` 相对 Iter-1 静态基线再获 **$\ge +0.50$** 净增益（或相对 v0.4 `28.40` 累计 **$\ge +1.20$**），护栏违约率 $\le 25\%$（v0.4 > 40%），至少 1 次 `code_patch_applied` 进入 `KEEP`。
- **止损条件**：若前 6 轮连续 `0 KEEP` 或全部 `code_patch` 相对 Iter-1 静态基线增益 $< +0.20$，判定 Agent 搜索已逼近有效天花板，立即早停并保留最强静态策略进入 Iter-3 严谨验证。

### Iter-3（统计显著性与抗 Goodhart 终验）：完整 3-Seed 同预算 4 消融 + Blind Judge B 对齐（W2/W3 修复）
- **出发点与假设**：
  - 痛点：v0.4 仅单 Seed（`seed=42`）且轮次不等（A3=15r vs A0~A2=8r），缺乏多 Seed 显著性与真实数据 Blind Judge B 证据；存在 W2 与 W3 统计口径瑕疵。
  - 假设：依托 100 CU 预算上限，修复 W2/W3 后在统一 **`fair_round=8` × 3 Seeds (`42, 1024, 2026`) × 全 4 组 (`A0/A1/A2/A3`)** 下完成真实 LLM 消融与异构 Blind Judge B 双口径盲评，可建立无懈可击的统计显著性与抗过拟合结论。
- **机制级改动与核心接口**：
  - `scripts/run_p2_ablations.py`：落地 **W2**（`ddof=1` + 无解记 `None`）与 **W3**（导出 `fair_round-best` 推荐路径，Blind Judge B 同时输出 `fair_round-best` 与 `final-best` Spearman $\rho$ 及配对均值/标准差）。
- **本地 / T4 冒烟验收**：`bash scripts/run_v05_smoke.sh` 2-seed 全绿 + W2/W3 专项单测通过。
- **L4/A100 验收门槛**：3-seed `fair_round=8` 配对差值 `A3 - A0 > 0` 且 `A3 - A2 > 0`（3/3 seed 一致或 $\bar{\Delta} > 1.5 s$）；Blind Judge B 跨系统 **Spearman $\rho \ge 0.70$**，最终赢家在 Judge B 上严格优于 `B0 PLE`、`B2-DPO` 与 `B2-GRPO`。
- **止损条件**：若前 2 个 seed 完成时 Blind Judge B $\rho < 0.50$ 或 `A3` 在 Judge B 上劣于静态 `B2-GRPO-v2`（证实 Goodhart 过拟合），立即停止第 3 seed，封存数据并输出 Goodhart 诊断与校准结论。

---

## 3. 算力预算与风控表（总上限 100.0 CU，规划 52.60 CU）

> 费率基准：本地 CPU/MPS `0 CU` ｜ Colab T4 `1.40 CU/hr` ｜ Colab L4 `2.73 CU/hr` ｜ Colab A100 ~`11.5 CU/hr`（仅作 Iter-3 加急备选）。
> 实测换算：复用已同步 `artifacts/kuairand_8g/` P0 底座不重跑；L4 24GB 开 `eval_batch_size=128` 后，真实 KuaiRand-Pure 2,000u 单轮约 `10 min ≈ 0.167h ≈ 0.456 CU/round`。

| 阶段 | 执行内容与核心产物 | 本地 CPU/MPS | T4 (`1.40 CU/hr`) | L4 (`2.73 CU/hr`) | 阶段小计 (CU) | 风控 / 止损触发动作 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Step 0** | 30s Oracle 上界诊断 + v0.4 真实数据 Blind Judge B 基准 | 0.1h | — | 0.4h (`1.09`) | **1.09** | $\Delta_{\text{oracle}} < 1.0$ 直接止损收口（全晚 <4 CU） |
| **Iter-1** | Item-Level GRPO + Train/Eval 对齐 + 槽位消融（4 组） | 0.3h | 0.5h (`0.70`) | 0.9h (`2.46`) | **3.16** | L4 增益 `<+0.30` 或 Judge B 背离即回滚 |
| **Iter-2** | Primal-Dual 护栏 + 扩展 Code-Level + W1 + L4 `A3 (8r)` | 0.3h | 0.5h (`0.70`) | 1.5h (`4.10`) | **4.80** | 6 轮 `0 KEEP` 或增益 `<+0.20` 提前进 Iter-3 |
| **Iter-3** | W2/W3 + 完整 3-Seed × `fair_round=8` (`A0~A3`, 复用 `A3 s42` 8r，净增 88r) + Judge B | 0.2h | 0.3h (`0.42`) | 15.0h (`40.95`) | **41.37** | 2-seed 若 Judge B $\rho < 0.50$ 停跑第 3 seed（省 ~14 CU） |
| **复验缓冲** | 补跑失败 seed / 300-DPI 图表重绘 / 全量 `replay` 验真 | 0.1h | — | 0.8h (`2.18`) | **2.18** | `max_gpu_hours` 硬熔断 + 必要时切 A100 加速 |
| **合计** | **完整 3-Seed 论文级闭环（预留 ~47.4 CU 安全余量，远低于 100 CU 上限）** | **1.0h (0 CU)** | **1.3h (`1.82`)** | **18.6h (`50.78`)** | **52.60 CU** | 每轮结束强制登记 `records/iteration_ledger.md` |

---

## 4. 每轮强制门禁与回收规范
1. **防篡改双校验**：每轮合并前必跑 `git diff v0.1-p0 -- eval_locked/`（必须为空）+ `uv run python -m eval_locked.verify_harness --verify`（PASS）。
2. **闭环回收铁律**：每轮无论 `KEEP`、`DISCARD` 或触发止损，均须按「出发点 → 假设 → 机制改动 → 主仿真器 + Blind Judge B 指标 → CU 消耗 → 踩坑/止损结论」格式回写 `records/iteration_ledger.md`，并通过 `agent_harness.replay` 验真（`mismatch_count=0`）。
3. **跨角色分工交接**：`算法实现` 按本方案顺序落地 Step 0 → Iter-1 → Iter-2 → Iter-3 代码；`算法测评` 负责本地单测、W1 红队复验与 Blind Judge B 独立核验；`线上` 负责 T4 冒烟与 L4 正式跑批并严格执行表内熔断阈值。
4. **今夜执行 DAG（严格串行门禁，前置不通过则不进入下阶段）**：
   - `Step 0`（30s Oracle + v0.4 Blind Judge B 基准）→ 产出 `reports/v06_oracle_diagnosis.json` → **Go/No-Go 门禁**；
   - `Iter-1`（Item-Level GRPO + Train/Eval 对齐 + 疲劳感知槽位）→ T4 冒烟 PASS → L4 静态 `B2-GRPO-v2 >= 28.54` 且 Judge B 正增；
   - `Iter-2`（Primal-Dual 护栏 + 扩展 Code-Level + W1 白名单）→ 红队单测 100% 拦截 → L4 `A3 (8~10r)` 净增 `>= +0.50` 且违约率 `<= 25%`；
   - `Iter-3`（W2/W3 修复 + 3-Seed × `fair_round=8` 全 4 消融 + Blind Judge B 双口径终验）→ 导出终版报告与图表，提交合并前全量 `replay` 验真。

### 5. 今夜交付产物清单
- 诊断报告：`scripts/diagnose_oracle_upper_bound.py`、`reports/v06_oracle_diagnosis.json`
- 算法与安全升级：`posttrain/reward.py`、`posttrain/grpo.py`、`posttrain/evolvable_strategy.py`、`models/genrec/trie.py`、`agent_harness/roles.py`、`scripts/run_p2_ablations.py`
- 最终实测与账本：`reports/v06_eval_report.md`、`records/iteration_ledger.md`、`artifacts/kuairand_v06/`（含 3-seed 轨迹与 Blind Judge B 盲评汇总）
