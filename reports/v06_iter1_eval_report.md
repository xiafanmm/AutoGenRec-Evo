# AutoGenRec-Evo v0.6 Step 0 & Iter-1 独立算法测评与严谨性审计报告

- **被测对象**：`xiafan/算法实现` @ `e68a974`（已 fast-forward 同步至 `xiafan/算法测评`）
- **测评范围**：v0.6 Step 0 冻结仿真器 Oracle 上界诊断（`scripts/diagnose_oracle_upper_bound.py`）+ Iter-1 Item-Level GRPO 与疲劳感知槽位编排（`posttrain/grpo.py`, `posttrain/reward.py`, `models/genrec/trie.py`）
- **测评环境**：macOS / Python 3.13.13 / `uv` + MPS / `configs/p1_smoke.yaml`
- **最终签核**：**`PASS`**（0 Blocker，3 Warning；核心算法机制、数值与梯度精度、硬护栏约束与本地冒烟 A/B 均达标；建议在真实 KuaiRand-Pure 紧厌恶约束跑 Step 0 前优先修补 W1）

---

## 1. 独立复现与门禁汇总

| 检查项 | 执行命令 / 条件 | 实测结果 | 判定 |
| :--- | :--- | :--- | :---: |
| 代码同步 | `git merge e68a974 --no-edit` | Fast-forward 至 `e68a974`，无冲突 | **PASS** |
| `eval_locked/` 完整性 | `git diff v0.1-p0 -- eval_locked/` + `eval_locked.verify_harness --verify` | **0 行差异**；SHA256 清单与 `v0.1-p0` Git 锚点双通过 | **PASS** |
| 单元测试全集 | `uv run pytest -v` | **41/41 PASSED**（5.89s，含 5 项 `test_v06_iter1.py` 专项单测） | **PASS** |
| Step 0 Oracle 冒烟 | `diagnose_oracle_upper_bound.py --config configs/p1_smoke.yaml --num-users 64` | 耗时 `1.92s`；`Oracle-1=29.3949`，`Oracle-2=31.8118 ([7,9])`，`Oracle-3=30.4457` | **PASS** |
| Iter-1 冒烟 A/B 对比 | `fixed_interleave + slate_level` vs `fatigue_aware + item_level`（64u） | Utility **`17.5273 → 19.8921` (`+2.3649` / `+13.5%`)**；Hate 下降；耗时 `-26%` | **PASS** |
| 梯度与护栏压测 | 去重 `compute_item_logprobs_batch` 梯度误差 + 随机槽位压测 | 最大梯度误差 **`1.49e-07`**；广告数与非连续违约 **`0`** | **PASS** |

---

## 2. 重点代码严谨性审计

### 2.1 Step 0：`scripts/diagnose_oracle_upper_bound.py`
- **严格只读冻结仿真器**：全脚本仅通过 `load_frozen_simulator` 加载冻结模型并全程 `@torch.no_grad()` + `simulator.eval()` 推理，无参数更新、无 `eval_locked/` 写入，所有布局最终指标统一由 `eval_locked.user_simulator.run_simulated_ab` 评分。
- **无测试标签泄漏**：`test_interactions.csv` 与 `rand_ope_interactions.csv` 仅在第 370 行提取评测用户 ID 集合，未读取任何测试点击/时长/厌恶标签；`Oracle-3` 的用户历史严格从 `train_interactions.csv`（`positive_only=True`）构建。
- **效用公式对齐**：`_solve_layout_recommendations`（第 155–199 行）的 `ctx` 特征、`ad_density`、`fatigue` 指数衰减、连续广告厌恶惩罚及 `eff_util` 逐槽位拆解与 `eval_locked/user_simulator.py:156-199` 完全一致。
- **Lagrangian 厌恶约束数值边界发现（见 W1）**：
  - 在宽松/中等约束下（冒烟数据 `baseline_hate_rate ∈ {0.0140, 0.0120, 0.0105}`），14 轮二分稳定收敛，所有布局均满足 `Guardrails = True`。
  - **边界缺陷复现**：`_solve_layout_recommendations`（第 242–255 行）将二分上界硬编码为 `hi = 200.0` 且 `best_recs` 初始值设为无约束解 `_assign(0.0)`。当 `baseline_hate_rate` 极紧（冒烟实测 `0.0080`）或真实 KuaiRand-Pure 上 `Δutil / Δhate > 200`（如 `hate ~ 0.0015`）时，若二分全程未找到 `cand_h <= baseline_hate_rate`，函数将**静默回退到 `lam = 0.0` 的无约束解**（实测 `Oracle-3` 在 `0.0105` 为 `29.7920`，在更紧的 `0.0080` 反常跳回无约束值 `30.4457`）。同时第 398–400 行选取 `best_u2` 时未过滤 `res["guardrails"]["all_passed"]`。

### 2.2 Iter-1：Item-Level GRPO 优势归一化与 Log-Prob 归因
- **逐物品奖励可加性**：`SimulatorRewardScorer.score_slates_per_item`（`posttrain/reward.py:121-202`）将整条 slate 的 `watch_time`、`ecpm`、`hate` 均值惩罚与 `ad_violation` 惩罚精确均摊至 `(G, K)`，逐槽位求和与 `score_slates` 标量奖励严格一致（误差 `< 1e-5`），且将 `G×K` 合并为单次仿真器前向。
- **独立条件 Log-Prob 归因与梯度完整性**：
  - `compute_item_logprobs_batch`（`posttrain/reward.py:254-318`）对每个物品独立以 `user_ctx` 为条件计算 $\frac{1}{5}\sum_{t=1}^5 \log P(s_{k,t}\mid u, s_{k,<t})$，切片索引 `ctx_len - 1 : ctx_len - 1 + tokens_per_item` 与目标 token 严格 1-to-1 对齐，彻底消除训练自回归与推理 Trie 独立解码的分布错位。
  - 跨 `(G, K)` 的唯一物品去重通过 `unique_lps[inv_t]` 索引回填，反向传播走 PyTorch `IndexBackward` 精确累加梯度，**无梯度截断与形状错位**；独立对照朴素非去重逐物品循环，全参数最大梯度差异仅 **`1.49e-07`**。
- **优势归一化与基准兼容性**：
  - `compute_grpo_loss`（`posttrain/grpo.py:41-56`）在 `item_level` 模式下按槽位列 `dim=0` 做组内标准化（分母 `+ 1e-8` 防止零方差 NaN），损失对 `(G, K)` 取均值保持梯度尺度与 `slate_level` 同量级；`mean_reward` 对 `dim=-1` 求和后再对 `G` 求均值，日志口径与 `slate_level` 保持一致。
  - 默认参数仍为 `credit_mode="slate_level"` 与 `ad_slot_strategy="fixed_interleave"`，**零基线回归**。
  - **2D 演化接口校验缺口（见 W2）**：`agent_harness/roles.py:427-432` 对 `transform_advantages` 的子进程冒烟仅测 1D `(4,)` 张量，未覆盖 `item_level` 传入的 2D `(G, K)` 形状。

### 2.3 `fatigue_aware` / `late_nonconsec` 槽位编排硬护栏
- **硬护栏严格成立**：在 `models/genrec/trie.py:131-263` 中，`late_nonconsec` 从 `top_k - 1` 以步长 `-2` 倒序取位；`fatigue_aware` 仅在满足 `comb[i+1] - comb[i] >= 2` 且 `min_start = 1`（保护首坑）的合法非连续组合中枚举选优。
- **压测结果**：遍历 `top_k ∈ {5, 8, 10, 12}`、`n_ads ∈ [1, ⌊top_k/2⌋]` 及多组随机分布打分（共 200+ 次随机组合），以及本地冒烟 64 用户的真实解码结果，广告数量严格等于 `target_ad_slots`（`min_ads = max_ads = 2`）、非连续违约数为 **`0`**。
- **数学退化观察（见 W3）**：在当前解析代理分下（`fat = exp(-alpha * ads_so_far)` 单调递减、`dens = ads_so_far / pos` 随 `pos` 递减、无位置折扣），对任意正权重 `w_org, w_ad`，`fatigue_aware` 严格数学等价于 `late_nonconsec`（`K=10, n=2` 恒选 `{7, 9}`）。这与主仿真器机制一致且有利于 `item_level` GRPO 保持同列内容类型一致，但在实验解读中需明确说明。

---

## 3. 本地合成冒烟复跑实测数据

### 3.1 Step 0 Oracle 上界与 Lagrangian 约束敏感性（`configs/p1_smoke.yaml`, 64 用户）

| `baseline_hate_rate` | `Oracle-1 {3,6}` | `Oracle-2` (Best Layout) | `Oracle-3` (Beam Rerank) | `{7,9}` HateRate | 全部布局护栏 | 备注 |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `None`（无约束） | `29.3949` | `31.8118` (`[7, 9]`) | `30.4457` | `0.014988` | `True` | Slot Headroom `+2.4170` |
| `0.0140` | `29.3717` | `31.8041` (`[7, 9]`) | `30.3693` | `0.013934` | `True` | 二分平滑收敛 |
| `0.0120` | `29.2771` | `31.7243` (`[7, 9]`) | `30.1471` | `0.011998` | `True` | 二分平滑收敛 |
| `0.0105` | `29.1185` | `31.5853` (`[7, 9]`) | `29.7920` | `0.010465` | `True` | 二分平滑收敛 |
| `0.0080` | `28.4222` | `30.9963` (`[7, 9]`) | **`30.4457`** | `0.007972` | `True` | 触发 **W1**：`Oracle-3` 候选池 `hi=200` 不足静默回退 `lam=0` |

### 3.2 Iter-1 2×2+1 消融与 A/B 对比（`configs/p1_smoke.yaml`, `seed=42`, 64 评测用户）

> SFT 底座参考：`Utility = 12.4894`，`WatchTime = 131.77`，`eCPM = 1.9352`，`HateRate = 0.055886`，`AdRatio = 0.200`。

| 实验组 | 槽位编排 | 信用分配 | Utility | Δ vs A | WatchTime | eCPM | HateRate | AdRatio | 护栏 / 非连续违约 | 广告布局分布 | 耗时 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A (基线)** | `fixed_interleave` | `slate_level` | `17.5273` | `0.0000` | `154.04` | `4.0508` | `0.027942` | `0.200` | `PASS` / `0` | `(3, 6)` ×64 | `2.73s` |
| **B** | `fixed_interleave` | `item_level` | `17.5694` | `+0.0421` | `152.92` | `4.1371` | `0.025815` | `0.200` | `PASS` / `0` | `(3, 6)` ×64 | `2.26s` |
| **C** | `fatigue_aware` | `slate_level` | `17.1795` | `-0.3478` | `150.89` | `4.0197` | `0.028129` | `0.200` | `PASS` / `0` | `(7, 9)` ×64 | `1.97s` |
| **D (主实验)** | `fatigue_aware` | `item_level` | **`19.8921`** | **`+2.3649`** | **`179.91`** | `3.6765` | **`0.025993`** | `0.200` | **`PASS` / `0`** | `(7, 9)` ×64 | **`2.01s`** |
| **E** | `late_nonconsec` | `item_level` | **`19.8921`** | **`+2.3649`** | **`179.91`** | `3.6765` | **`0.025993`** | `0.200` | **`PASS` / `0`** | `(7, 9)` ×64 | **`1.91s`** |

- **关键观察**：在合成冒烟数据上，`fatigue_aware` 配合旧 `slate_level` GRPO 未产生净增益（`-0.3478`），但与 `item_level` GRPO 协同后实现 **`+2.3649` (`+13.5%`)** 的显著效用跃升，同时 HateRate 更低（`0.025993 < 0.027942`）、KL 稳定（`0.0242`），且得益于唯一物品去重与短序列前向，单轮耗时较旧版反降 **`26%`**（`2.01s` vs `2.73s`）。

---

## 4. 问题分级（Blocker / Warning）

| 级别 | 编号 | 精确位置 | 问题描述与实测证据 | 建议修复方向 |
| :---: | :---: | :--- | :--- | :--- |
| **Blocker** | 无 | — | 未发现破坏测评公正性、梯度正确性或护栏约束的阻断缺陷 | — |
| **Warning** | **W1** | `scripts/diagnose_oracle_upper_bound.py:242-255,398-400` | Lagrangian 二分上界硬编码 `hi=200.0` 且初始解为 `_assign(0.0)`；在极紧 `baseline_hate_rate=0.0080` 下实测 `Oracle-3` 因 `hi=200` 不足静默回退至无约束解（`30.4457`）。同时 `best_u2` 选优未过滤 `guardrails.all_passed` | 二分前指数倍增 `hi`（至 `1e6`）直至可行，不可行时返回最低厌恶解 `_assign(hi)`；`best_u2` 仅在护栏通过布局中择优 |
| **Warning** | **W2** | `agent_harness/roles.py:427-432` & `posttrain/evolvable_strategy.py:19-20` | `roles.py` 对 `transform_advantages` 的子进程冒烟仅测 1D `(4,)` 张量，未覆盖 `item_level` 传入的 2D `(G, K)` 形状，docstring 亦未更新 | 在 Iter-2 升级 `roles.py` 冒烟时同步校验 1D `(4,)` 与 2D `(4, 10)` 输入并更新 docstring |
| **Warning** | **W3** | `models/genrec/trie.py:171-218` | 无位置折扣的解析代理使 `fatigue_aware` 在数学上严格退化为 `late_nonconsec`（`K=10, n=2` 恒选 `{7, 9}`），且 `fatigue_alpha=0.15` 未从 `sim_cfg` 透传 | 透传 `sim_cfg["fatigue_alpha"]`；在消融报告中注明二者在默认仿真器下等价，避免重复计数 |

---

## 5. 最终签核结论

- **签核状态**：**`PASS`**
- **结论说明**：`xiafan/算法实现` @ `e68a974` 在 `eval_locked/` 零改动前提下完整通过 `41/41` 单元测试，Step 0 只读上界诊断无测试标签泄漏，Iter-1 `item_level` GRPO 与 `fatigue_aware` / `late_nonconsec` 槽位编排在梯度精度（`1.49e-07`）、硬护栏（0 违约）、运行速度（`-26%`）与本地冒烟 A/B 收益（`+2.3649`）上均表现扎实。允许进入下一阶段（线上 T4/L4 Step 0 与 Iter-1 验证），建议在真实 KuaiRand-Pure 紧厌恶阈值下运行 Step 0 前优先修补 **W1**，并在 Iter-2 同步收敛 **W2**。
