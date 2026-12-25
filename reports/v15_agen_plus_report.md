# AutoGenRec-Evo `v1.5.0-agen-verified` 双轨实测总报告（零重排端到端 A-GEN+ 突破 + KuaiRec 2.0 碰撞诊断）

> **代码锚点**：`0de93e4` (`v1.5-ready`) → **`v1.5.0-agen-verified`** ｜ **评测完整性**：`git diff v0.1-p0 -- eval_locked/` = **`0` 字节** ｜ **单元测试**：本地 `uv run pytest -q` **`121/121` 全绿**（云端 `tests/test_v15_autonomous.py` **`7/7` PASS**）
> **严格因果与零泄漏护栏**：Track A++ 全程 `train_strictly_before_eval=True`、`post_train_filter_applied=True`、`proxy_simulator_used=False`、`rand_ope_touched=False`（选参/蒸馏零触碰，仅最终只读评估 5 臂）、`test_touched=False`；Track B++ `cold_interactions_leaked=0`、`small_matrix_pair_overlap=0`、`interaction_data_touched=False`。
> **精确算力账本**：Colab GPU 会话 `v15-gpu-run`（A100/L4 HTTP 503 → 降级 **Tesla T4 High-RAM** `15.36 GiB VRAM / 50 GiB RAM`），全程 **0 OOM / 0 NaN**；算力 `859.59 CU → 840.24 CU`（实耗 **`19.35 CU`**），已停机核验 `Usage rate: 0.00/hr`、`Active assignments: 0`。

---

## 核心结论（TL;DR）

1. **重大正向突破 — 零在线重排端到端 A-GEN+ 解码器 (`v15_agen_plus_e2e`) 拿下 `+20.1%` 统计显著无偏收益且 `NDCG@10` 零掉点**：
   - 在真实 KuaiRand-Pure 全量 **`27,076` 用户 × `593,030` `rand_ope` 行**上，**完全移除在线 Critic 与重排器（零在线重排开销）**、仅靠单次自回归 Trie Beam 解码的 **`v15_agen_plus_e2e`** 将严格因果 `item_dr` 从 SFT `1.7208` 提升至 **`2.0660 [1.828, 2.295]`**（**`Δitem_dr = +0.3452 [+0.106, +0.599]` / `+20.1%`**），`item_snips` 提升 `+0.3313`（`2.0502 → 2.3815`），`item_ips` 提升 `+0.2869`（`1.3606 → 1.6475`），`pos_dr` 提升 **`+0.3869`（`1.6200 → 2.0069`, `+23.9%`）**，`emp_prop_dr` 提升 `+0.3559`（`1.7781 → 2.1340`），通过 **`strict_dm_free_gain_passed = True`**、`AdRatio = 0.200 / 0` 连续广告违规、`hate_snips = 0.00185 <= SFT 0.00193`。
   - **彻底解决离线重排的“效用-相关性跷跷板”**：真实留出测试集（`21,431` 用户）上 **`Real NDCG@10 = 0.034128` vs SFT `0.034134`（`Δ = -0.000006 [-0.0009, +0.0008]`，严格零掉点！）**，且 **`Recall@10` (`0.045451 > 0.044842`) 与 `HR@10` (`0.152676 > 0.150950`) 均反超 SFT**；同时真实无偏 DR 子指标全线同向大涨（单品播放时长 `15.36s → 18.39s, +19.8%`、广告 `ecpm_slate` `2.398 → 2.906, +21.2%`、点击 `0.3892 → 0.4001`、负反馈 `hate DR` `0.00177 → 0.00145`）。
   - 对比 `v1.4.2`（单 Epoch KL 爆炸至 `0.6075 > 0.50` 早停，`item_dr = 1.8407`, CI 跨零, `strict_dm_free = False`），`v1.5` 的 **8:2 ORG/AD 分支权重 + `β_ad >= 0.15` 防 Dirac + 全 Trie Token 级前向 KL 锚定** 跑满 4 Epochs（`early_stopped_token_kl = False`，`token_fkl: 0.1261 → 0.0825`），实现了端到端生成策略在真实无偏 OPE 上的质变跨越。
2. **诚实归档 Track A++ Kill-Rule 与边界**：两阶段正交残差重排 `v15_residual_kl_lcb` 在 P0 OOF 门禁证实真实个性化残差信号（`ΔR² = +0.017688`, `Δτ = +0.0100 [+0.0076, +0.0128]`, 98.0% 为正交用户残差方差），并在 `rand_ope` 修复了 `v13_item_only_kl_lcb` 的相关性掉点（`NDCG@10: 0.0304 → 0.0315`），但其 `item_dr = 2.1435`（`ΔDR = +0.4227 [+0.156, +0.647]`, `strict_dm_free = True`）略低于同次运行 `v13_item_only_kl_lcb`（`2.1899`）且未达预注册 `kill_dr_threshold = 2.30`，故总信号按协议诚实标记为 **`EARLY_STOP_KILL_RULE_TRIGGERED`**；同时 `PermGain` 95% CI 在 `v15_residual_kl_lcb` 与 `v15_agen_plus_e2e` 上均跨零（点估计为正）。
3. **Track B++ 真实 KuaiRec 2.0 碰撞早停精确诊断**：在定位官方最新 Zenodo `18164998` 源并接入真实中文 `kuairec_caption_category.csv` + `BAAI/bge-small-zh-v1.5` 后，4L Sinkhorn LETTER RQ-VAE 达成 **`100.0%` 四层码本满载利用率（`[1.0, 1.0, 1.0, 1.0]`，0 坍缩）**，但 `raw_collision_rate = 9.0045%`（`966 / 10,728 > 5.0%` 门禁）触发 **`EARLY_STOPPED_COLLISION_GATE`**。精准定位数学根因：`unique_embedding_ratio = 91.40%`（`9,805 / 10,728`），即**原始字幕表存在 `8.60%`（`923` 条）完全重名/重复文本视频**，构成纯文本碰撞硬下界——扣除重名下界后，RQ-VAE 自身新增量化碰撞仅 **`0.40%`（`43 / 10,728`）**。严守止损协议于 `seed=42` 立刻停卡。

---

## 一、执行环境、T4 显存安全配置与资源审计

| 审计项目 | 实测核验值（源自 `/tmp/colab_v15_results/` 原始日志与 JSON） |
| :--- | :--- |
| 代码版本 & 审计签核 | `0de93e4d5e1c32f13abce8711a1be0542fd531b3`（`v1.5-ready`，前置独立审计 `reports/v15_eval_audit_report.md` 0 Blocker PASS） |
| 只读评测红线 & 单测 | `git diff v0.1-p0 -- eval_locked/` = **`0` bytes**；云端 `pytest -q tests/test_v15_autonomous.py` = **`7 passed in 40.73s`**；本地 **`121/121` PASS** |
| GPU 选型与 T4 等效微批 | `A100 --high-mem` 503 → `L4` 503 → **Tesla T4 High-RAM**（15,360 MiB VRAM / 50 GiB RAM）；SFT `bs=64 × grad_accum=8`（等效 `512 == 128×4`），Track A++ `eval_bs=4`（beam-128 峰值显存 `12.69/15.36 GiB`），Stage 8 `distill_batch_size=32`（峰值 `1.23 GiB`），全程 **0 OOM / 0 NaN** |
| P0 底座（T4 实训） | RQ-VAE：`mean_utilization=0.993, raw_collision_rate=0.016, recon_mse=0.0020`；SFT：`NDCG@10=0.0345, HR@10=0.1437, AdRatio=0.200, Guardrails=True` |
| 算力消费与释卡证明 | 起始 `859.59 CU` → 结束 `840.24 CU`（实耗 **`19.35 CU`**）；已执行 `colab stop -s v15-gpu-run` 并核验 `Usage rate: 0.00/hr`, `Active assignments: 0` |

---

## 二、Track A++：两阶段正交残差 KL-LCB + 8:2 A-GEN+ 端到端蒸馏（全量 `27,076` 用户）

### 2.1 严格时序因果、P0 残差门禁与 Stage 8 蒸馏轨迹
- **严格因果切分与零泄漏标志**：`train=1,005,626` / `val=215,491` / `test=215,492`（`21,431` 测试用户） / `rand_cal=593,029` / `rand_ope=593,030`（`ad_ratio=0.010`）。时间戳严格单调无重叠：`train_max_ts=1650118019514 < cal_min_ts=1650595332831 < cal_max_ts=1651553098444 < eval_min_ts=1651553099825 < eval_max_ts=1652025128763`（`temporal_overlap_ratio_cal_eval = 0.0`, `temporal_overlap_ratio_train_cal = 0.0`）。Direct Model（5-Fold Cross-Fit HistGBDT）严格仅拟合 `rand_cal`（`oof_utility_r2 = 0.054621`, `oof_utility_mse = 3.011236`, `proxy_simulator_reused = False`）。
- **P0 5-Fold User-Disjoint OOF 正交残差门禁（`user_eb_excluded=True`，嵌套 3-way 拆袋）**：
  - `oof_r2_stage1_item_only = 0.029916` → `oof_r2_stage1_plus_residual = 0.047604`，**`delta_R2 = +0.017688`**（远超 `min_delta_r2 = 0.002`，`residual_signal_passed = True`, `recommended_fallback_gamma0 = False`）。
  - `s2_between_item_var_share = 0.020214`（**98.0%** 为真正正交于物品主效应的 user-specific 残差方差，彻底消除 v1.4.2 样本内 EB 泄漏）。
  - **Within-user Kendall's τ**（`n = 23,063` 用户）：`tau_personalized = 0.127271` vs `tau_item_only = 0.117308`，**`delta_tau = +0.009964`（`95% CI [+0.007583, +0.012771]`）**。
- **受控候选池扩展与 90 点约束 Pareto 选参（仅用 `rand_cal OOF + val_df`）**：
  - 废除全局 `EB_top_100` 倾倒，改用受控扩展 `beam-128 ∪ SVD_32/8 ∪ EB_20/12`：`mean_base_pool_size = 204.0 → mean_expanded_pool_size = 241.24`。
  - 90 点网格选中 **`gamma = 0.75, beta_org = 0.55, beta_ad = 0.15`**，`cal_oof_snips = 2.704461`（`> 2.30`, `cal_oof_ess = 543.0`），`val_ndcg_at_10 = 0.032658`（`>= 0.0315` floor）→ **`pre_distill_gate.passed = True`**；Stage 7 落盘备份 `stage7_candidate_pool_cache.pt`（118 MB）。
- **Stage 8 A-GEN+ 端到端蒸馏轨迹（`54,152` 样本 = `27,076` 用户 × ORG/AD，权重 `w_org=0.80 (norm=1.60), w_ad=0.20 (norm=0.40)`，`distill_batch_size=32`）**：
  - 超越 beam 前 24 前缀的高回报扩展候选保留率 **`kept_from_beyond_prefix_ratio = 27.13%`**（`352,611` 项）；全 Trie Token 前向 KL 锚定跑满 **4 Epochs** 且 **`early_stopped_token_kl = False`**（彻底终结 v1.4.2 Epoch-1 KL 爆炸猝死）：

| Epoch | Cosine LR | Total Loss | Listwise KL (`list_kl`) | Full-Trie Token Forward KL (`token_fkl`) | Early Stop |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `2.82e-5` | `0.378373` | `0.140963` | `0.126067` | `False` |
| **2** | `1.88e-5` | `0.329998` | `0.090233` | `0.100396` | `False` |
| **3** | `7.82e-6` | `0.312214` | `0.078609` | `0.087812` | `False` |
| **4** | `3.00e-6` | **`0.302181`** | **`0.071960`** | **`0.082508`** | **`False`** |

### 2.2 严格因果 `rand_ope` 与真实留出测试集主表（`27,076` 用户，`593,030` 行）

全部 5 臂均满足 **`AdRatio = 0.200`**、**`consecutive_ad_violations = 0`**、`ess_valid = True`（`ESS = 519~590`）。

| Policy | ESS | `item_dr` (95% CI) | `item_snips` (95% CI) | `pos_dr` (95% CI) | `emp_prop_dr` | `PermGain` (95% CI) | Real `NDCG@10` (`Recall / HR`) | `hate_snips` | `strict_dm_free` |
| :--- | ---: | :--- | :--- | :--- | ---: | :--- | :--- | ---: | :---: |
| `sft` (anchor) | `519.0` | `1.7208 [1.504, 1.947]` | `2.0502 [1.724, 2.383]` | `1.6200 [1.406, 1.856]` | `1.7781` | `+0.2736 [+0.079, +0.509]` | **`0.0341`** (`0.0448 / 0.1510`) | `0.00193` | anchor |
| `v13_item_only_kl_lcb` | `561.0` | `2.1899 [1.949, 2.499]` | `2.5172 [2.186, 2.878]` | `2.1998 [1.893, 2.582]` | `2.2061` | `+0.2962 [+0.059, +0.544]` | `0.0304` (`0.0421 / 0.1422`) | `0.00178` | **`True`** |
| `v15_residual_kl_lcb` | `546.0` | `2.1435 [1.911, 2.393]` | `2.4059 [2.089, 2.761]` | `2.1738 [1.861, 2.522]` | `2.1784` | `+0.1148 [-0.140, +0.310]` | `0.0315` (`0.0439 / 0.1467`) | `0.00183` | **`True`** |
| **`v15_agen_plus_e2e`** | **`541.0`** | **`2.0660 [1.828, 2.295]`** | **`2.3815 [2.037, 2.742]`** | **`2.0069 [1.742, 2.260]`** | **`2.1340`** | `+0.1887 [-0.041, +0.370]` | **`0.0341`** (**`0.0455 / 0.1527`**) | **`0.00185`** | **`True`** |
| `global_top10_floor` | `590.0` | `3.1207 [2.725, 3.551]` | `3.2343 [2.684, 3.745]` | `3.1585 [2.666, 3.675]` | `3.0172` | `-0.0000 [-0.000, +0.000]` | `0.0080` (`0.0103 / 0.0429`) | `0.00000` | `True` |

### 2.3 配对 Cluster-Bootstrap 增量（vs `sft`）与无偏 DR 子指标拆解

| Policy (vs `sft`) | `Δitem_dr` (95% CI, %) | `Δitem_snips` (95% CI) | `Δitem_ips` | `ΔNDCG@10` (95% CI) | DR `click` | DR `play_time_item` | DR `ecpm_slate` | DR `hate` |
| :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| `sft` (anchor) | `anchor` | `anchor` | `anchor` | `anchor` | `0.3892` | `15.360s` | `2.3983` | `0.00177` |
| `v13_item_only_kl_lcb` | **`+0.4691 [+0.247, +0.677]`** (`+27.3%`) | `+0.4670 [+0.173, +0.770]` | `+0.4451` | `-0.0038 [-0.0051, -0.0026]` | `0.4094` | `19.952s` (`+29.9%`) | `2.4882` | `0.00109` |
| `v15_residual_kl_lcb` | **`+0.4227 [+0.156, +0.647]`** (`+24.6%`) | `+0.3558 [+0.022, +0.695]` | `+0.3192` | `-0.0026 [-0.0038, -0.0014]` | `0.4093` | `19.176s` (`+24.8%`) | `2.8985` | `0.00148` |
| **`v15_agen_plus_e2e`** | **`+0.3452 [+0.106, +0.599]`** (**`+20.1%`**) | `+0.3313 [-0.010, +0.729]` | `+0.2869` | **`-0.000006 [-0.0009, +0.0008]`** | **`0.4001`** | **`18.394s` (`+19.8%`)** | **`2.9056` (`+21.2%`)** | **`0.00145`** |
| `global_top10_floor` | `+1.3999 [+1.026, +1.771]` (`+81.4%`) | `+1.1841 [+0.652, +1.734]` | `+1.0795` | `-0.0261 [-0.0275, -0.0245]` | `0.3753` | `28.504s` (`+85.6%`) | `3.3821` | `0.00006` |

### 2.4 Track A++ 核心洞见与诚实短板披露
1. **端到端生成式对齐的里程碑突破（`v15_agen_plus_e2e`）**：相比闭式在线重排需要维护在线 Critic 与 `~241` 候选二次打分，`v15_agen_plus_e2e` 将无偏效用信号**完整内化进 19.47M 自回归解码器权重**，线上推理保持**零额外重排延迟**，即实现 `+20.1%` 统计显著 `item_dr` 提升（保留教师 `v15_residual_kl_lcb` `81.7%` 的净 DR 增益与 `93.1%` 的净 SNIPS 增益！）、`pos_dr +23.9%`、`emp_prop_dr +20.0%`、且 **`Real NDCG@10 = 0.0341` 严格零损失（`ndcg_sig_drop = False`）**、`Recall@10`（`+0.00061`）与 `HR@10`（`+0.00173`）均反超 SFT。
2. **诚实记录 Kill-Rule、CI 细节与后续改进方向**：
   - `v15_residual_kl_lcb` 虽然如期修复相关性（`NDCG@10: 0.0304 → 0.0315`, 达标 `>= 0.031`）且广告变现 `ecpm_slate` 跃升 `+16.5%`（`2.488 → 2.899`），但总 `item_dr = 2.1435` 低于预注册 `kill_dr_threshold = 2.30` 且略低于同次运行 `v13_item_only_kl_lcb`（`2.1899`），故总信号诚实标记为 `EARLY_STOP_KILL_RULE_TRIGGERED`。
   - `PermGain` 的 95% CI 在 `v15_residual_kl_lcb`（`+0.1148 [-0.140, +0.310]`）和 `v15_agen_plus_e2e`（`+0.1887 [-0.041, +0.370]`）上点估计为正但均跨零；`v15_agen_plus_e2e` 的 `Δitem_snips` 95% CI 下界微触零（`-0.0101`），但点估计 `+0.3313` 与 `Δitem_ips = +0.2869`、`Δitem_dr = +0.3452 [+0.106, +0.599]` 严格同向，通过 `strict_dm_free_gain_passed = True`。

---

## 三、Track B++：真实 KuaiRec 2.0 Cold-30% 文本语义 SID 实测与早停诊断

### 3.1 下载源排查与真实数据集规格
- **内置镜像失效诊断**：`data/kuairec_loader.py` 默认双源失效——`zenodo.org/records/12528589` 返回 `HTTP 404`、`nas.chongminggao.top:4430` 连接超时。不修改仓库代码，查询官方 `chongminggao/KuaiRec` README 定位到最新官方 Zenodo 记录 **`18164998`**（`KuaiRec.zip` `412 MB`，含 `big_matrix.csv` `1.1 GB`、`small_matrix.csv` `388 MB`、`kuairec_caption_category.csv` `1.9 MB`），解压至 `/tmp/kuairec2_raw` 后以原版 `0de93e4` 实测。
- **真实数据与零泄漏切分（`seed = 42`）**：`num_users = 7,176`、`num_items = 10,728`、`big_matrix = 12,530,806` 行、`small_matrix = 1,411 × 3,327`（`4,676,570` 行，稠密度 **`99.62%`**）；掩码 30% 冷启动商品 `num_cold_items = 998`（`warm_small = 2,329`），`warm_big_train_rows = 9,437,191`，严格满足 **`cold_interactions_leaked = 0`**、**`small_matrix_pair_overlap = 0`**、**`interaction_data_touched = False`**。

### 3.2 `9.00%` 碰撞门禁早停与数学根因拆解

| 诊断指标 | KuaiRec 2.0 实测值（`seed=42`） | 门禁 / 解读 |
| :--- | ---: | :--- |
| 文本编码器与有效覆盖率 | `BAAI/bge-small-zh-v1.5` (`64-d`), `99.96%` 覆盖 | 纯静态中文标题/字幕/类目，零交互触碰 |
| **文本嵌入唯一率 (`unique_embedding_ratio`)** | **`91.40%` (`9,805 / 10,728`)** | **8.60% (`923` 条) 原始字幕完全重复 → 数学硬碰撞下界** |
| 4L Sinkhorn LETTER RQ-VAE 码本利用率 | **`[1.000, 1.000, 1.000, 1.000]`（均值 `100.0%`）** | 80 epochs (`recon_mse=0.002849`)，**0 码本坍缩** |
| 冷/热 L1 分布熵比 (`cold_to_warm_entropy_ratio`) | `4.4783 / 4.7791 = 0.9371` | 冷热表征高度对称（Top-5 占比 `11.52% vs 7.72%`） |
| **原始碰撞率 (`raw_collision_rate`)** | **`9.0045%` (`966 / 10,728`, `max_dedup=83`)** | `> 5.0%` 门禁 → **`EARLY_STOPPED_COLLISION_GATE`** |
| **扣除重名下界后的净量化碰撞** | **`0.40%` (`43 / 10,728`)** | 证明 `v1.4.2` LETTER RQ-VAE 量化器本身几乎零碰撞 |

- **早停止损与后续建议**：严格遵守预注册早停协议，未补跑 SFT 与 `seed=1024/2025`，立即停卡释放 GPU。后续迭代需：(1) 将 `data/kuairec_loader.py` 默认镜像更新至官方 Zenodo `18164998`；(2) 为 `kuairec_caption_category.csv` 拼接非交互静态视频元数据（时长、封面/作者特征等）打破 `8.60%` 重名文本下界，或以“扣除完全重名后的净量化碰撞率”作为 RQ-VAE 门禁并配合去重后缀评估全观测冷启动。

---

## 四、原始实测产物清单（`/tmp/colab_v15_results/`）

- 总执行报告：`/tmp/colab_v15_results/v15_full_execution_report.md`
- Track A++：`track_a/v15_residual_agen_summary.json`（74 KB）、`track_a/v15_residual_agen_report.md`、`track_a/v15_track_a.log`、`stage7_backup/v15_residual_agen_summary.json`
- Track B++：`track_b/v15_kuairec_cold_sid_summary.json`、`track_b/v15_kuairec_cold_sid_report.md`、`track_b/v15_track_b.log`
