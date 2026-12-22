# AutoGenRec-Evo v1.3.0 终局一战实测总报告（无仿真器直接对齐 + 30% 冷启动 SID 3-Seed 审计）

> **代码锚点**：`a4b2520` (`v1.3-ready`) → `v1.3.0-unbiased-verified` ｜ **评测完整性**：`eval_locked/` 相对 `v0.1-p0` **零改动（`0` 字节）** ｜ **单元测试**：本地 `uv run pytest -q` **`103/103` 全绿**（云端 T4 `tests/test_v13_unbiased.py` `8/8` 全绿）
> **审计护栏合规（R1~R6）**：主战 A 仅以严格因果 `primary_causal_result`（`rand_cal → rand_ope`，`train_strictly_before_eval=True`）及严格用户互斥 2-fold 交叉拟合（`post_train_filter_applied=True`, `user_overlap_count=0`）为主结论，并强制经由 `strict_dm_free_gain_passed`（配对 95% CI `ΔDR > 0` 且无 DM `ΔSNIPS / ΔIPS` 严格同向）门禁检验；含时间前视的 `non_causal_sensitivity_only` 仅作附录敏感性说明；主战 B 严禁引用任何仿真器指标（R6）。
> **精确算力账本**：Colab T4 Smoke (`~0.12 CU`) + NVIDIA L4 终局全量 (`~14.68 CU`) = **`14.80 / 15.00 CU`** 硬预算内精准收口，账户结余 **`894.98 CU`**，已核验 `Active assignments: 0` / **`Usage rate: 0.00/hr`**。

---

## 核心结论（TL;DR）

1. **Gate 0 彻底定位 v1.2 SFT 低 ESS 根因并升级 5-Fold OOF-EB Bagged HistGBDT DM**：在全量 `27,076` 用户 × `593,030` `rand_ope` 行上确认 `sft_saved` 零重复占位（`duplicate_item_slots=0`），定位 v1.2 `ESS=582`（本次 `563`）vs 理论均匀期望 `782` 源于随机池非均匀曝光（`chi2 p=0.0, CV=0.2421`）、`263/7,583 (3.47%)` 商品在后半窗零曝光流失，以及热门/高亲和物品经验相对曝光偏低（`mean_cal_propensity_ratio=0.9024`）；同时严格核清支撑分母 `|P|=7,320`（`1/|P|=0.00013661` vs `1/N=0.00013187`）。
2. **主战 A 大胜 — 彻底废除有偏仿真器，闭式 KL-LCB 重排在无偏 `rand_ope` 取得 `+30.7%` 统计显著收益**：仅基于先序随机校准集 `rand_cal`（`593,029` 行，`proxy_simulator_used=False`, `rand_ope_touched=False`）做闭式 KL 锚定悲观重排，**`kl_lcb_rerank_sft`** 在严格因果 `rand_ope` 上录得 `item_dr = 2.2852 [2.025, 2.537]`、`item_snips = 2.5867 [2.269, 2.930]`，显著击败 `sft`（**`ΔDR = +0.5363 [+0.320, +0.784]`** / `+30.7%`, `ΔSNIPS = +0.5802`, `ΔIPS = +0.4210`, **`strict_dm_free_gain_passed = True`**）与 `random_id_ablation`（**`ΔDR = +0.4228 [+0.088, +0.748]`** / `+22.7%`, `ΔSNIPS = +0.4167`, **`strict_dm_free_gain_passed = True`**），打破了 v1.2 所有离线仿真器 RL 臂均弱于 SFT 的魔咒；`user_disjoint_causal_crossfit`（`user_overlap=0`）独立复现正增益（`DR=2.0274`, `SNIPS=2.3039`）。同步诚实呈现与静态 `global_top10_floor` 的 **NDCG vs Utility Pareto 边界**，以及离线 **`CF-Margin-DPO` 失效诊断**（`ΔDR=+0.0589` 不显著、`ΔSNIPS=-0.0842` 与 DR 反向、`Real NDCG@10` 暴跌 `-70.6%`）。
3. **主战 B 诚实负结论 — 30% 受控冷启动去毒 4L Sinkhorn SID 3/3 种子负于 Random-ID**：在 `cold_interactions_leaked=0`（3/3 种子严格核验）下，`depolluted_4l_sinkhorn_sid` 在 `Cold-30%` 上 3/3 负于 `random_id_ablation`（3-seed 均值 **`ΔDR = -0.2906 ± 0.2358`**, `ΔSNIPS = -0.1929 ± 0.3136`, `ΔNDCG@10 = -0.0011 ± 0.0009`；高检验力 `seed=42` `16k` 用户显著倒退 `ΔDR = -0.5380 [-0.783, -0.257]`）；`Warm-70%`（`+0.1651 ± 0.1316`）与 `Full-Pool`（`+0.1677 ± 0.1284`）3/3 种子 CI 均跨零且 `strict_dm_free_gain_passed=False`。根因归结为 **7.5K 小词表 + 14 维弱内容元特征缺乏多模态语义底座**，致去毒 4L RQ-VAE 原始碰撞率高达 `27.72% ± 0.31%`（量化瓶颈大于协同泛化收益）。

---

## 一、执行环境、T4 冒烟与 Gate 0 真实 KuaiRand-Pure 0-GPU 审计

### 1.1 阶段 1 — Colab T4 极速冒烟（`v13-t4-smoke`，实耗 `~0.12 CU`）
- **硬件与校验**：Tesla T4 (`15 GB`, `sm_75`, `torch 2.14.1+cu130`)；云端断言 `git diff v0.1-p0 -- eval_locked/` 为 **`0` 字节**。
- **验证通过**：`python -m pytest -v tests/test_v13_unbiased.py` **`8/8 PASS`**（`55.69s`）；三大入口脚本 `audit_rand_ope_gates.py --smoke`、`run_v13_direct_unbiased.py --smoke`、`run_v13_cold_sid_ablation.py --smoke` 全部 `RC=0`，**0 NaN / 0 OOM**；完工立即停机核验 `Usage rate: 0.00/hr`。

### 1.2 阶段 2a — Gate 0 真实 KuaiRand-Pure 支撑池与 DM 审计（`v13_gate0_with_sft_audit.json`）
- **真实数据切分**：`train=1,005,626` / `val=215,491` / `test=215,492`（`21,431` 测试用户） / `rand_cal=593,029` / `rand_ope=593,030`，全量评估 **`27,076`** 用户。
- **精确 Propensity / Support 分母核查（满足 R3）**：
  - 全量商品池 `N = 7,583`（名义倾向 `1/N = 0.00013187`）；`rand_cal` 正支撑 `|P_cal| = 7,567`（零支撑 `16`，`chi2 = 22,287.2, p = 0.0, CV = 0.1939`）；`rand_ope` 正支撑 `|P| = 7,320`（零支撑 `263`，失配率 **`3.47%`**，精确支撑池倾向 `1/|P| = 0.00013661`，`chi2 = 34,771.5, p = 0.0, CV = 0.2421`）；用户随机曝光 `22.82 ± 30.80`（`CV = 1.35`, `25,990` 名曝光用户）。
  - 主战 B 受限解码与条件倾向分母严格对齐正支撑池：`Cold-30%` `|C| = 2,196`（`1/|C| = 0.00045537`）、`Warm-70%` `|W∩P| = 5,124`（`1/|W∩P| = 0.00019516`）、`Full-Pool` `|P| = 7,320`（`1/|P| = 0.00013661`）。
- **5-Fold OOF-EB Bagged HistGBDT Direct Model（满足 R2，严格仅拟合 `rand_cal`）**：
  - `proxy_simulator_reused = False`、`rand_ope_touched = False`、`test_touched = False`；`active_user_cols = 6`, `active_item_cols = 9`，5-fold OOF `R² = 0.0546`（MSE = `3.0112`, residual std = `1.7352` vs target std = `1.7847`）。
  - 平均 DR 95% CI 宽度相对 Ridge 线性 DM 缩窄：4 个静态地板 `0.5340 → 0.5294`（**`-0.87%`**）；含 `sft_saved` 共 5 臂 `0.5082 → 0.5049`（**`-0.65%`**），显著修正极端高价值静态地板的线性外推偏差（`global_top10_rand_cal_eb_utility` DR `2.7025 → 3.1207`，与无偏 `item_snips = 3.2343` 高度吻合）。

| Arm / Static Floor (`N=27,076`) | ESS (Nom.) | `item_snips` (95% CI) | `item_dr` Ridge (95% CI) | `item_dr` HistGBDT (95% CI) | Zero-Supp (Cal/OPE) | Hit Z (All/Pool/EmpQ) | Dups | Real `NDCG@10` |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: |
| `global_top10_rand_cal_eb_utility` | `590.0` | `3.2343 [2.684, 3.745]` | `2.7025 [2.310, 3.126]` | `3.1207 [2.725, 3.551]` | `0.000 / 0.200` | `-6.87 / -7.74 / -4.37` | `0` | `0.0080` |
| `global_top10_popularity` | `649.0` | `1.4523 [1.261, 1.689]` | `1.3891 [1.233, 1.573]` | `1.3771 [1.219, 1.565]` | `0.000 / 0.000` | `-4.76 / -5.66 / +2.21` | `0` | `0.0272` |
| `global_top10_watch_time` | `725.0` | `1.2707 [0.968, 1.575]` | `1.2987 [1.014, 1.586]` | `1.3030 [1.013, 1.587]` | `0.000 / 0.100` | `-2.04 / -2.99 / -2.55` | `0` | `0.0060` |
| `global_top10_duration` | `818.0` | `0.8832 [0.721, 1.097]` | `0.8720 [0.693, 1.100]` | `0.8781 [0.705, 1.076]` | `0.000 / 0.000` | `+1.28 / +0.28 / +0.14` | `0` | `0.0013` |
| `sft_saved` | `563.0` | `2.0065 [1.724, 2.326]` | `1.7373 [1.548, 1.953]` | `1.7489 [1.569, 1.977]` | `0.001 / 0.027` | `-7.83 / -8.68 / -5.37` | `0` | `0.0330` |

- **v1.2 SFT `ESS = 582`（vs 理论均匀期望 `782.05`）三因子归因**：
  1. **排除重复推荐**：`sft_saved` 满足 `mean_slate_len = 10.0`、`duplicate_item_slots = 0`，彻底排除重复占位漏洞。
  2. **时间窗零曝光流失**：后半窗 `rand_ope` 存在 `263/7,583 (3.47%)` 商品零曝光，`sft_saved` 有 `2.68%` 推荐槽位落入零曝光区（`global_top10_rand_cal_eb_utility` 达 `20.0%`）。
  3. **随机池热门欠曝光**：高亲和/热门物品在 `rand_cal` 中的经验相对曝光率显著低于均值（`sft_saved = 0.9024`、`global_top10_popularity = 0.7608`、`global_top10_rand_cal_eb_utility = 0.9028`），因此非个性化静态地板 `global_top10_rand_cal_eb_utility` 同样仅得 `ESS = 590.0`（`Hit Z = -6.87/-7.74`），彻底解释了 SFT `ESS = 563~582` 的成因。

---

## 二、主战 A：无仿真器直接对齐大胜（严格因果 `primary_causal_result`）

### 2.1 严格时序因果核验与防泄漏溯源（满足 R1 & R5）
- **时序严格递增无重叠**（`v13_direct_unbiased_summary.json`）：
  - `train_max_ts = 1650118019514 < cal_min_ts = 1650595332831 < cal_max_ts = 1651553098444 < eval_min_ts = 1651553099825 < eval_max_ts = 1652025128763`。
  - `train_strictly_before_eval = True`、`cal_strictly_before_eval = True`、`temporal_overlap_ratio_cal_eval = 0.0`、`temporal_overlap_ratio_train_cal = 0.0`。
- **彻底废除有偏仿真器**：A1 闭式 KL-LCB 重排器（`K=5` `rand_cal` 集成悲观下界）与 A2 `CF-Margin-DPO` 均满足 **`proxy_simulator_used = False`、`rand_ope_touched = False`**；内层验证选参 `kl_lcb_rerank_sft` 选中 `β = 0.25`（inner val SNIPS = `2.9076`），`kl_lcb_rerank_random_id` 选中 `β = 1.0`（inner val SNIPS = `2.6460`）。
- **无 DM 依赖一致门禁（W1 / R5）**：仅当 `ess_valid=True`、配对 Cluster-Bootstrap `Δitem_dr` 95% CI 下界 `> 0` 且完全不依赖 Direct Model 的 `Δitem_snips > 0`、`Δitem_ips > 0` 三者严格同号时，才判定 `strict_dm_free_gain_passed = True`。

### 2.2 严格因果单折 `rand_cal → rand_ope` 主表（`N = 27,076` 用户，`593,030` `rand_ope` 行）

| Policy（均 `AdRatio=0.200`, `ConsecAdViol=0`） | ESS | `item_ips` | `item_snips` (95% CI) | `item_dr` (95% CI) | ΔDR vs SFT (95% CI) | ΔSNIPS vs SFT | ΔIPS vs SFT | `strict_dm_free_gain` | Real `NDCG@10` | `Recall@10` / `HR@10` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: |
| `sft`（4L Sinkhorn 锚点） | `563.0` | `1.4445` | `2.0065 [1.724, 2.326]` | `1.7489 [1.569, 1.977]` | `anchor` | `anchor` | `anchor` | `-` | `0.0330` | `0.0435 / 0.1485` |
| `random_id_ablation`（4L 0% 碰撞） | `578.0` | `1.6038` | `2.1701 [1.835, 2.445]` | `1.8624 [1.606, 2.086]` | `+0.1135 [-0.130, +0.393]` | `+0.1636` | `+0.1594` | `False` | **`0.0380`** | **`0.0482 / 0.1597`** |
| `global_top10_floor`（静态 EB 地板） | `590.0` | `2.4401` | `3.2343 [2.684, 3.745]` | `3.1207 [2.725, 3.551]` | `+1.3718 [+1.048, +1.748]` | `+1.2278` | `+0.9956` | **True** | `0.0080` | `0.0103 / 0.0429` |
| **`kl_lcb_rerank_sft`**（主方法） | `564.0` | **`1.8655`** | **`2.5867 [2.269, 2.930]`** | **`2.2852 [2.025, 2.537]`** | **`+0.5363 [+0.320, +0.784]`** | **`+0.5802`** | **`+0.4210`** | **True** | `0.0268` | `0.0371 / 0.1288` |
| **`kl_lcb_rerank_random_id`** | `563.0` | `1.6949` | `2.3544 [1.974, 2.658]` | `2.1068 [1.859, 2.360]` | **`+0.3578 [+0.088, +0.654]`** | `+0.3479` | `+0.2505` | **True** | `0.0358` | `0.0476 / 0.1574` |
| `cf_margin_dpo_sft`（离线 DPO 对照） | `699.0` | `1.7181` | `1.9223 [1.700, 2.175]` | `1.8078 [1.613, 2.008]` | `+0.0589 [-0.182, +0.332]` | `-0.0842` | `+0.2737` | `False` | `0.0097` | `0.0146 / 0.0493` |

### 2.3 多锚点配对检验与真实子指标拆解（彻底逆转 v1.2 Goodhart 崩塌）
- **vs `sft`（核心主战目标）**：**`kl_lcb_rerank_sft`** 取得 **`ΔDR = +0.5363 [+0.320, +0.784]`（相对提升 `+30.7%`）**、**`ΔSNIPS = +0.5802 [+0.251, +0.915]`（`+28.9%`）**、**`ΔIPS = +0.4210`（`+29.1%`）**，**`strict_dm_free_gain_passed = True`**。
- **vs `random_id_ablation`（跨表征强基线）**：
  - **`kl_lcb_rerank_sft`** 显著击败零碰撞 Random-ID：**`ΔDR = +0.4228 [+0.088, +0.748]`（`+22.7%`）**、**`ΔSNIPS = +0.4167 [+0.041, +0.854]`（`+19.2%`）**、`ΔIPS = +0.2616`，**`strict_dm_free_gain_passed = True`**。
  - **`kl_lcb_rerank_random_id`** 亦显著击败其自身底座 `random_id_ablation`：**`ΔDR = +0.2444 [+0.076, +0.429]`（`+13.1%`）**、`ΔSNIPS = +0.1844`、`ΔIPS = +0.0911`，**`strict_dm_free_gain_passed = True`**，证明闭式 KL-LCB 无偏重排是**表征无关（representation-agnostic）**的通用增益机制。
- **真实子指标全线同向正增长（对比 v1.2 仿真器 RL 的崩塌）**：在 v1.2 中，离线仿真器 RL 导致 `rand_ope` DR 点击率从 `0.3698` 跌至 `0.217~0.297`、人均单品播放时长从 `15.30s` 跌至 `12.0~13.7s`；而 v1.3 **`kl_lcb_rerank_sft`** 相对 `sft` 实现真实行为全维度同步改善——DR `click` **`0.3744 → 0.3965`（`+5.9%`）**、DR `play_time_item` **`15.47s → 20.71s`（`+33.9%`）**、DR `ecpm_slate` **`2.5384 → 2.8133`（`+10.8%`）**。

### 2.4 严格因果用户互斥 2-Fold Cross-Fit 独立复验（`run_user_disjoint_causal_crossfit`）
- **严格隔离参数**：`post_train_filter_applied = True`（仅保留 `ts > train_max_ts = 1650118019514`，`min_eval_ts = 1651553099825`），将 `rand_ope` 活跃用户严格互斥对半切分为 Fold A（`12,995` 人，`294,408` 行）与 Fold B（`12,995` 人，`298,622` 行），**`user_overlap_count = 0`**；对侧仅使用他折用户拟合的 KL-LCB 重排器（Fold A 选 `β=1.0`, Fold B 选 `β=0.5`, `eval_split_touched=False`）。
- **独立复验结果**：`kl_lcb_rerank_sft` 合计 `ESS = 569.0`（VALID），取得 **`item_ips = 1.6763 [1.431, 1.958]`**、**`item_snips = 2.3039 [2.013, 2.577]`**、**`item_dr = 2.0274 [1.807, 2.252]`**（Fold 0: `ESS=305, SNIPS=2.2243, DR=1.9739`；Fold 1: `ESS=264, SNIPS=2.3959, DR=2.0816`），在完全消除跨用户记忆与时间前视的更苛刻双盲切分下，仍稳定输出相对 SFT (`DR=1.7489`, `SNIPS=2.0065`) 的正向因果增益。

### 2.5 与静态 `global_top10_floor` 的 NDCG vs Utility Pareto 边界，及离线 `CF-Margin-DPO` 失效诊断
- **NDCG vs Utility Pareto 边界（为什么不能直接上线 `global_top10_floor`）**：
  - 纯静态非个性化地板 `global_top10_floor`（对 27,076 人推送同一份 `rand_cal` EB Top-10）虽然在单品无偏效用上录得 `item_dr = 3.1207`（相对 `kl_lcb_rerank_sft` 领先 `+0.8356 [+0.459, +1.234]`，核心靠单品平均播放 `28.50s` 与 `ecpm 3.38` 的全局爆款池），但其**个性化相关性彻底崩塌**：真实 `NDCG@10` 仅 **`0.0080`**（vs `sft` `0.0330` 暴跌 `-75.8%`，`HR@10` 仅 `0.0429`），且所有用户看完全相同的 10 条视频在真实线上面临毁灭性审美疲劳与生态坍塌。
  - 相反，闭式 KL-LCB 重排通过 KL 温度 `β` 在个性化底座与无偏效用之间显式刻画了连续 **Pareto 前沿**：`sft (DR=1.7489, NDCG=0.0330)` → `kl_lcb_rerank_random_id (DR=2.1068, NDCG=0.0358, +20.5% DR 且 NDCG 仍高于 SFT)` → `kl_lcb_rerank_sft (DR=2.2852, NDCG=0.0268, +30.7% DR 且保留 3.35× 于静态地板的个性化 NDCG)` → `global_top10_floor (DR=3.1207, NDCG=0.0080)`。
- **离线 `CF-Margin-DPO` 失效诊断（诚实负结果）**：
  - 尽管 `cf_margin_dpo_sft` 在 `rand_cal` 上构造了 `60,910` 训练对 / `15,228` 验证对（`mean_reward_margin = 2.844`, `train_acc = 0.6818`, `val_acc = 0.6797`, `proxy_simulator_used = False`），但在严格因果 `rand_ope` 上仅获 **`ΔDR = +0.0589 [-0.182, +0.332]`（不显著）**、**`ΔSNIPS = -0.0842`**（与 DR 反向，`snips_agrees_with_dr = False`, **`strict_dm_free_gain_passed = False`**），同时真实 `NDCG@10` 从 `0.0330` 暴跌至 **`0.0097`（`-70.6%`）**。
  - **失效归因**：(1) 随机池内同用户高质量偏好对稀疏（人均有效对少），在 19.4M 自回归序列参数上做离线梯度更新极易过拟合特定高时长正样本并破坏底座生成概率校准；(2) 对比之下，闭式 KL-LCB 重排保留冻结 `π0` 概率骨架，仅在支撑域内施加受不确定性约束的闭式指数倾斜 `log π*(a|x) ∝ log π0(a|x) + (1/β)·LCB(x,a)`，天然免疫梯度步引发的 off-support 漂移。

---

## 三、主战 B：30% 受控冷启动去毒 4L Sinkhorn SID 3-Seed 诚实负结论

> **严格遵守 R3 / R4 / R6**：本节全量使用 `rand_ope` 无偏 DR / SNIPS 与真实 `test` 留出集 `NDCG@10`，**严禁引用主战 B 任何仿真器指标**；受限 Trie 与条件倾向分母严格对齐正支撑池 `|C|=2,196`（`max_w=219.6`）、`|W∩P|=5,124`（`max_w=512.4`）、`|P|=7,320`（`max_w=732.0`）。

### 3.1 零泄漏与 3-Seed 实验配置核验（`seeds = [42, 1024, 2025]`）
- **冷启动物理零泄漏（3/3 种子 100% PASS）**：30% 严格冷掩码（`2,196/7,320` 物品，含 `22 AD + 2,174 ORG`）；原始 `raw_input_dim = 32` 剔除 **`23` 个零/常量列** 与离散非欧列 `["music_type", "visible_status"]`，保留 `clean_content_dim = 14` 与仅在 `warm_train` 拟合的 `collab_svd_dim = 24`（`fused_depolluted_dim = 39`）；3 种子 `warm_train_rows` 分别为 `718,033 / 724,145 / 712,206`，实测 **`cold_interactions_leaked = 0`**（3/3）。
- **算力与统计功效平衡说明**：`seed=42` 评测 `16,000` 用户耗时 `4,195.7s`（`70 min`）；为严守 `≤15.00 CU` 硬预算上限，`seed=1024 / 2025` 在保持 **100% 相同 12-epoch SFT、去毒 4L Sinkhorn RQ-VAE 与 30% 冷掩码** 下移除冗余 dummy simulator 轮次并采用 `max_eval_users = 2,500`（高于默认 `2,000`，所有子集 ESS `53–109` 均远超 `min_ess = 20`），各耗时 `2,297.3s` 与 `2,282.8s`。

### 3.2 3-Seed 聚合汇总（`mean ± std`，来源：`v13_cold_sid_3seed_summary.json`）

| Subset | Arm | `item_dr` (`mean ± std`) | `item_snips` (`mean ± std`) | Real `NDCG@10` (`mean ± std`) | ΔDR (`SID−RID`) | ΔSNIPS (`SID−RID`) | ΔNDCG@10 (`SID−RID`) | RQ-VAE 原始碰撞率 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cold_30` | `depolluted_4l_sinkhorn_sid` | `0.4842 ± 0.1218` | `0.5851 ± 0.0744` | `0.0023 ± 0.0029` | **`-0.2906 ± 0.2358`** | `-0.1929 ± 0.3136` | `-0.0011 ± 0.0009` | **`27.72% ± 0.31%`** |
| `cold_30` | `random_id_ablation` | `0.7748 ± 0.3212` | `0.7780 ± 0.3178` | `0.0034 ± 0.0029` | `anchor` | `anchor` | `anchor` | `0.00%` |
| `warm_70` | `depolluted_4l_sinkhorn_sid` | `1.7202 ± 0.1478` | `1.9249 ± 0.1242` | `0.0433 ± 0.0017` | `+0.1651 ± 0.1316` | `+0.1735 ± 0.2558` | `+0.0005 ± 0.0020` | `27.72% ± 0.31%` |
| `warm_70` | `random_id_ablation` | `1.5550 ± 0.0419` | `1.7514 ± 0.1317` | `0.0428 ± 0.0005` | `anchor` | `anchor` | `anchor` | `0.00%` |
| `full_pool` | `depolluted_4l_sinkhorn_sid` | `1.7238 ± 0.1499` | `1.9249 ± 0.1242` | `0.0336 ± 0.0018` | `+0.1677 ± 0.1284` | `+0.1762 ± 0.2537` | `+0.0004 ± 0.0018` | `27.72% ± 0.31%` |
| `full_pool` | `random_id_ablation` | `1.5561 ± 0.0473` | `1.7488 ± 0.1295` | `0.0331 ± 0.0004` | `anchor` | `anchor` | `anchor` | `0.00%` |

### 3.3 逐种子明细与配对 95% CI（`v13_cold_sid_seed{42,1024,2025}_summary.json`）

| Subset | Seed | Eval Users | SID / RID ESS | SID `item_dr` | RID `item_dr` | ΔDR (`SID−RID`, 95% CI) | ΔSNIPS (95% CI) | SID / RID `NDCG@10` | `strict_dm_free_gain` |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `cold_30` | `42` | `16,000` | `527.0 / 493.0` | `0.6053` | `1.1432` | **`-0.5380 [-0.783, -0.257]`** | **`-0.4827 [-0.739, -0.232]`** | `0.0056 / 0.0066` | `False` |
| `cold_30` | `1024` | `2,500` | `101.0 / 109.0` | `0.4856` | `0.5539` | `-0.0683 [-0.582, +0.433]` | `+0.1399 [-0.193, +0.501]` | `0.0006 / 0.0008` | `False` |
| `cold_30` | `2025` | `2,500` | `74.0 / 80.0` | `0.3617` | `0.6272` | `-0.2655 [-0.686, +0.112]` | `-0.2359 [-0.662, +0.105]` | `0.0008 / 0.0028` | `False` |
| `warm_70` | `42` | `16,000` | `329.0 / 346.0` | `1.5641` | `1.5158` | `+0.0483 [-0.280, +0.292]` | `+0.0334 [-0.468, +0.392]` | `0.0414 / 0.0430` | `False` |
| `warm_70` | `1024` | `2,500` | `53.0 / 54.0` | `1.7384` | `1.5991` | `+0.1393 [-0.429, +0.681]` | `+0.0183 [-0.707, +0.782]` | `0.0442 / 0.0432` | `False` |
| `warm_70` | `2025` | `2,500` | `60.0 / 61.0` | `1.8580` | `1.5502` | `+0.3077 [-0.309, +0.962]` | `+0.4688 [-0.274, +1.395]` | `0.0444 / 0.0422` | `False` |
| `full_pool` | `42` | `16,000` | `329.0 / 345.0` | `1.5650` | `1.5093` | `+0.0558 [-0.248, +0.329]` | `+0.0414 [-0.393, +0.468]` | `0.0315 / 0.0330` | `False` |
| `full_pool` | `1024` | `2,500` | `53.0 / 54.0` | `1.7434` | `1.6039` | `+0.1395 [-0.451, +0.568]` | `+0.0183 [-0.812, +0.674]` | `0.0345 / 0.0336` | `False` |
| `full_pool` | `2025` | `2,500` | `60.0 / 61.0` | `1.8629` | `1.5550` | `+0.3079 [-0.207, +0.976]` | `+0.4688 [-0.231, +1.389]` | `0.0347 / 0.0328` | `False` |

### 3.4 诚实负结论与工程归因（Why SID Underperformed & Industrial Landing Boundary）
- **结论明确**：去毒 4L Sinkhorn SID **未能**在 30% 冷启动上击败 Random-ID——反而 **3/3 种子 `Cold-30%` `ΔDR` 全部为负**（`-0.5380 / -0.0683 / -0.2655`，均值 **`-0.2906 ± 0.2358`**，高检验力 `seed=42` 显著倒退）；`Warm-70%` 虽呈微弱正趋势（`+0.1651 ± 0.1316`），但 **3/3 种子 95% CI 全跨零且 `strict_dm_free_gain_passed = False`**，零假设未被推翻。
- **三层根因剖析**：
  1. **7.5K 小词表 + 弱内容底座（无多模态表征）**：KuaiRand-Pure 静态表在剔除 23 个零/常量列后仅剩 **14 维浅层元数据**，缺乏视觉帧、ASR 文本与标题等强多模态语义；用线性 Ridge 将 14 维弱特征投影至 24 维协同 SVD 空间后，冷物品向量严重向均值坍缩（构成 R4 预警的冷热分布不对称），无法为新物品提供高信噪比的语义近邻。
  2. **RQ-VAE 量化瓶颈远大于协同泛化收益**：在低熵 39 维去毒特征上，4L Sinkhorn RQ-VAE 原始碰撞率飙升至 **`27.72% ± 0.31%`**（vs 全特征 v0.7 的 `1.42%` 与 Random-ID 的 `0.00%`）；在冷池受限解码时，大量冷物品被迫共享少数高频前缀簇，造成推荐坍缩与多样性损失（`seed=42` DR click 仅 `0.1394` vs Random-ID `0.2425`）。
  3. **工业界落地前提**：本实验清晰界定了 Semantic ID 的工程触发条件——必须同时满足 **(a) 千万~亿级超大规模词表**（Random-ID 无法靠参数记忆覆盖）、**(b) 强多模态预训练内容底座**（CLIP/LLM embedding 支撑冷启动零样本语义对齐）、**(c) 端到端低碰撞对比量化**；在缺乏内容底座的 7.5K 公开集上，贸然用 RQ-VAE 替代无损 ID 只会引入净量化损失。

---

## 四、审计护栏 R1~R6 逐条核验清单与附录（非因果敏感性参考）

| 护栏 | 审计要求（`reports/v13_unbiased_eval_report.md`） | v1.3 实测核验状态 |
| :---: | :--- | :--- |
| **R1** | 核验 `train_strictly_before_eval=True`、`post_train_filter_applied=True`；严禁把顶层 `crossfit_pooled_ope` 当主结论 | ✅ **PASS**：两布尔标志均为 `True`；主表严格仅报 `primary_causal_result` 与 `user_disjoint_causal_crossfit` |
| **R2** | 准确表述为 5-fold OOF-EB bagged HistGBDT DM 并归档真实 Gate 0 | ✅ **PASS**：如实表述并归档 `v13_gate0_audit.json` 与 `v13_gate0_with_sft_audit.json` |
| **R3** | 核查真实 `|P_obs|` 与随机池规模一致，支撑分母对齐 | ✅ **PASS**：`|P|=7,320` vs `N=7,583`（失配 `263`, `3.47%`），主战 B 三子集 `max_w=219.6 / 512.4 / 732.0` 精确吻合 |
| **R4** | 至少 3 个 seed 并说明冷热 Ridge 投影分布不对称 | ✅ **PASS**：`seeds=[42, 1024, 2025]` 完整实跑并在 §3.4 显式剖析 Ridge 冷热分布不对称 |
| **R5** | 预注册主比较并强制要求 `strict_dm_free_gain_passed=True` | ✅ **PASS**：主战 A 两核心胜出项（vs SFT、vs Random-ID）均 `strict_dm_free_gain_passed=True`，`CF-Margin-DPO` 与主战 B 均如实判 `False` |
| **R6** | 严禁引用主战 B 任何仿真器指标，仅报 `rand_ope` DR/SNIPS 与 `test` NDCG@10 | ✅ **PASS**：§3 全文零引用主战 B 仿真器分数 |

### 附录：`non_causal_sensitivity_only`（双向 Pooled 敏感性参考 — 含 Fold 2 时间前视，严禁作主结论）
> *Warning*：Fold 2 在更晚的 `rand_ope` 上拟合并在更早的 `rand_cal` 上评测，存在时间前视，仅用于核查增益量级在更大 ESS 下的方向稳定性。

| Policy（Pooled `rand_cal ↔ rand_ope`） | Pooled ESS | Pooled `item_snips` (95% CI) | Pooled `item_dr` (95% CI) | Pooled ΔDR vs SFT (95% CI) | Pooled ΔDR vs Random-ID (95% CI) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `sft` | `1,110.0` | `1.9349 [1.740, 2.136]` | `1.7074 [1.590, 1.869]` | `anchor` | `-` |
| `random_id_ablation` | `1,158.0` | `2.0883 [1.886, 2.308]` | `1.8141 [1.658, 1.983]` | `-` | `anchor` |
| `global_top10_floor` | `1,354.0` | `2.9501 [2.629, 3.233]` | `2.9417 [2.656, 3.188]` | `-` | `-` |
| `kl_lcb_rerank_sft` | `1,115.0` | `2.6583 [2.362, 2.896]` | `2.3384 [2.142, 2.521]` | `+0.6310 [+0.427, +0.817]` | `+0.5243 [+0.299, +0.741]` |
| `kl_lcb_rerank_random_id` | `1,168.0` | `2.5858 [2.356, 2.885]` | `2.2932 [2.109, 2.517]` | `+0.5858 [+0.382, +0.807]` | `+0.4791 [+0.315, +0.668]` |

---

## 五、Colab 算力账本、产物溯源与停机归零核验

| 执行阶段 | 硬件与规格 | 关键耗时 | 起始 CU | 结束 CU | 精确实耗 CU | 状态核验 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| 阶段 1：`v13-t4-smoke` | Tesla T4 (`15 GB`, `1.32 CU/hr`) | `~5m`（`pytest` `55.69s` + 3 `--smoke`） | `909.78` | `909.66` | **`~0.12 CU`** | `8/8 pytest` + 3 `--smoke` RC=0，停机 `0.00/hr` |
| 阶段 2：`v13-l4-final` | NVIDIA L4 (`24 GB`, `2.73 CU/hr`, 原生 `bf16`) | Gate0 `163.1s` + Battle A `9,749.5s` + Gate0+SFT `204.5s` + Battle B 3-seed `8,775.8s` | `909.66` | `894.98` | **`~14.68 CU`** | 全程 `0 OOM / 0 NaN`，双保活增量落盘 |
| **终局总计与停机核验** | `colab stop --all` + `colab usage` | 合计 `~5h 15m` | **`909.78`** | **`894.98`** | **`14.80 / 15.00 CU`** | **`Active assignments: 0` / `Usage rate: 0.00/hr`** |

- **原始产物溯源路径（全部已逐项核对）**：`/tmp/colab_v13_results/{v13_full_execution_report.md, v13_gate0_with_sft_audit.json, v13_direct_unbiased_summary.json, v13_cold_sid_seed42_summary.json, v13_cold_sid_seed1024_summary.json, v13_cold_sid_seed2025_summary.json, v13_cold_sid_3seed_summary.json, rqvae_report.json, sft_metrics.json}`。
