# AutoGenRec-Evo v1.5 决策委员会独立备忘录（Gemini 4 Neon High）

> **基线锚点**：`v1.4.2-ready` (`0d0d37c`) ｜ `git diff v0.1-p0 -- eval_locked/` = **`0` 字节** ｜ **盲审立场**：独立直读 `/tmp/colab_v142_results/` 全量原始 JSON/日志与 `0d0d37c` 源码推导。
> **全周期硬门禁（强制继承）**：(1) `eval_locked/` 零改动；(2) KuaiRand-Pure 主结论仅认严格因果 `rand_cal → rand_ope`（`27,076` 用户，`rand_ope_touched=False, test_touched=False`），须同时通过 `strict_dm_free_gain_passed=True`、`pos_dr` 同向、`PermGain` 95% CI `>0`、`AdRatio==0.200`、`ConsecAdViol==0`、`hate_dr <= 1.25×SFT`；(3) KuaiRec 2.0 仅作 Track B 冷启动独立双基准，严禁与 OPE 混叙。

---

## 一、v1.4.2 原始数据与源码级根因剖析

### 1.1 Track A+：`v14_personalized_kl_lcb` (`2.0569`) 为何双输 `v13_item_only` (`2.3637`)？
**结论：是“粗网格选点崖降 + 扩池污染 + 样本内 EB 泄漏/失配”三重叠加，非个性化信号为假（P0/P1 OOF `ΔR²=+0.0092, Δτ=+0.0091` 证实信号真实）。**
1. **网格断崖与 Val→Test 漂移（选点保守）**：120 点 Pareto 表显示 `β_org=0.50` 可达 `cal_oof_snips=2.6410, val_ndcg=0.0321`，仅差硬阈值 `0.033` **`0.0009`** 而 0/24 不可行；因 `(0.50, 1.00)` 无网格点被迫跳至 `β_org=1.00`（`cal_oof_snips=2.3258`，崖降 **`-0.3152`**），且 `val_ndcg=0.0375` 经时间漂移（`-17.3%`）落至 `test_ndcg=0.0310` 仍触发 Kill Rule。
2. **无门控 `EB_top_100` 扩池污染**：`v13_item_only` 仅重排 `base_beams=204`（`β=0.50`）即获 `item_dr=2.3637, item_snips=2.6775, test_ndcg=0.0303, PermGain=+0.4664`；而 `v14` 扩池至 `338.26`（向全量用户注入 100 个全局 `EB_top_org`）后，即使同在 `β_org=0.50` 也仅得 `cal_oof_snips=2.6410, val_ndcg=0.0318`（推算 `test_ndcg≈0.026`），且 `PermGain` 跌至 `+0.2971`——全局爆款在 `β_org≤0.5` 时碾压 `log π_0`，毁掉个性化。
3. **Critic 样本内 EB 泄漏与 `oof_mode` 分布撕裂（校准缺陷）**：对比 `unbiased_direct.py:194`（`v13` 严格 50/50 拆袋防过拟合），`v14_personalized.py:322-343` 在**同一 `tr_idx`** 上算 `item_eb/user_eb/w_bi` 并拟合 `HistGBDT`，导致树贪婪分裂到样本内泄漏的 `user_eb`（对组内排序恒等抵消！），OOF $R^2$ 压低至 `0.0348`（基准 `0.0256`）；且 `oof_mode=True`（`user_eb=全局均值`）与 `oof_mode=False`（4 折含用户均值、1 折为全局均值，`lines 424-436`）导致 `std_u` 失真。
4. **`λ_rel·click_hat_rand` 反向副作用 vs `β_ad` 实证红利**：Pareto 表中 `β_org=0.50` 时 `λ_rel: 0→1.5` 令 `val_ndcg` 反降（`0.0317→0.0312`），因随机曝光 `click_hat` 偏点击诱饵而非有机相关；但解耦 **`β_ad ∈ {0.05, 0.15}`** 跨全部 `β_org` 稳定带来 **`+0.08~0.10` SNIPS 零 NDCG 成本红利**（`ecpm_DR: 0.2704 vs v13 0.2535`）。

### 1.2 Stage 8 A-GEN 蒸馏：为何 Epoch 1 即被 KL 早停（`1.8407 / NDCG 0.0328`）？
1. **Teacher 上限过低**：蒸馏对象是弱臂 `v14` (`DR=2.0569`, `ΔDR=+0.339`) 而非 `v13` (`2.3637`)；即使保留 `36%` DR / `73%` SNIPS 增益（`ΔDR=+0.123, ΔSNIPS=+0.224`），也低于 `rand_ope` 检验力 `MDE≈0.23`。
2. **AD 分支劫持 KL 预算**：`54,152` 样本中 50% 为 AD 分支，而 `β_ad=0.05` (`1/β=20`) 令 `q_ad` 逼近 Dirac 尖峰；叠加 `rho_kl=0.15` 过小，AD 分支瞬间打爆 `kl_to_pi0=0.6075 > 0.50`（证据：`ecpm_DR` 飙升 `0.219→0.306`，`play_time_DR` 仅微涨 `15.50→16.08`，`hate_DR` 升 `1.75×` 至 `0.00307`）。
3. **优化步数与支撑域失配**：`bs=16` 令 1 Epoch 执行 **`3,385` 次恒定 `lr=5e-5` 更新**（无 warmup/cosine）；`v14_personalized.py:1207` 仅在 24 候选子集算反向 KL（无全词表 Trie Token-KL 锚定），导致推理阶段全 Trie Beam 校准漂移。

### 1.3 Track B+ `50.93%` 碰撞悬案：数学根因与数据集裁决
- **信息论根因查清（非 RQ-VAE 超参问题）**：`v14_cold_features.py` 已穷尽 `video_features_basic_pure.csv` 全部合法静态列，但 `v14_cold_sid_rootcause_summary.json` 揭示 `author_id` 有 `4,494/5,015` 唯一热组、`music_id` 有 `4,794/5,015` 唯一热组——约 **80–92% 热品为单视频作者/音乐**！在 `v14_cold_features.py:143` 留一法（`c_eff = c - 1 = 0`）与冷品缺失（`81.97%`/`94.54%` 回退全局均值）下，**超过 80% 物品的创作者/音乐先验退化为同一常数**，有效信息仅剩 46 个离散 `tag` + 少数分辨率（`720×1280` 等）+ `upload/music_type` + 量化时长。
- **为何 `99.02%` 码本利用率 + `0.000766` MSE 仍 `50.93%` 碰撞**：v1.4 废除热品 SVD 输入实现对称流形后，7,583 物品在 41D 空间坍缩为约 **3,721 个可分元数据单元格**（`max_dedup=39`，即最多 40 视频共享几乎相同特征向量），碰撞较 v1.3（热品有 24D SVD，`27.72%` 碰撞）翻倍至 `50.93%`。确定性编码器 + L0–L2 `argmin` + 行对称 L3 Sinkhorn（`x_i≈x_j ⇒ d_i≈d_j ⇒ argmax log_p_i == argmax log_p_j`）在数学上**不可能**拆开相同输入（加随机噪声强拆本质是伪装 Random-ID）。`content_gbdt_cold=1.1870` 仅说明粗桶有效用差异，不代表 7.5K 级细粒度 SID 可辨识。
- **硬裁决**：**立即停止在 KuaiRand-Pure 上修补 Track B+**；**直接转向 KuaiRec 2.0**（真实中文 `caption/topic_tag/三级类目` + `small_matrix` 1,411×3,327 `99.6%` 全观测零 OPE 方差），彻底解耦 Track A（KuaiRand 无偏因果 OPE）与 Track B（KuaiRec 真实语义冷启动 SID）。

---

## 二、v1.5 最高收益决策方案（按 ROI 排序）

### Priority #1（ROI #1，KuaiRand-Pure）：正交残差个性化 KL-LCB（`Item-EB + Residual u×i`）
**目标**：在严守 `AdRatio=0.200`、`ConsecAdViol=0` 下冲击 **`item_dr >= 2.50+`** 且 **`Real NDCG@10 >= 0.032`**，并保证绝对非劣于 `v13` (`2.3637`)。
- **精确数学设计**：
  1. **诚实二阶段正交残差分解（彻底剔除 `user_eb` 泄漏）**：
     - 阶段 1（物品主效应）：严格 50/50 拆袋 / 嵌套 OOF 估计物品闭式经验贝叶斯均值 $\hat{\mu}_{\text{EB}}(i)$ 与解析方差 $\hat{\sigma}_{\text{EB}}(i)=s_i/\sqrt{n_i+m_0}$。
     - 阶段 2（组内零均值 $u\times i$ 残差）：对去中心化目标 $\tilde{r}_{u,i}=r_{u,i}-\hat{\mu}_{\text{EB}}(i)-\bar{r}_u^{\text{tr}}$，**仅用纯 $u\times i$ 特征**（`train_df` 64D PPMI-SVD 点积、冻结 SFT 末步隐向量 $\langle h_u, v_i\rangle$、`log π_0(i|u)` 与 beam 排名、`u×author/u×tag` train EB）在 user-disjoint 5-Fold 上拟合 Ridge-Bilinear + 浅层 HistGBDT 残差 $\hat{\delta}_{\text{res}}(u,i)$ 及其折间标准差 $\hat{\sigma}_{\text{res}}(u,i)$，引入**嵌套收缩门控 $\gamma \in \{0, 0.25, 0.5, 1.0\}$**（$\gamma=0$ 严格退化为无泄漏 `v13` 主干）：
       $$\hat{A}_{\text{LCB}}^{\text{v1.5}}(u,i) = \big(\hat{\mu}_{\text{EB}}(i)-\alpha_1\hat{\sigma}_{\text{EB}}(i)\big) + \gamma\big(\hat{\delta}_{\text{res}}(u,i)-\alpha_2\hat{\sigma}_{\text{res}}(u,i)\big) - \lambda_h \hat{h}(i)$$
  2. **熵门控自适应温度 $\beta_{\text{org}}(u)$ + 独立 $\beta_{\text{ad}}$ + 受控候选池**：
     - 废除全局 `EB_top_100` 倾倒与 `λ_rel·click_hat_rand`；候选池改为 $\mathcal{C}_u^{\text{v1.5}}=\text{Beam}_{256}(\pi_0)\cup\text{SVD}_{32}(u)\cup\text{EB}_{20}^{\text{gated}}$（对池外项加 OOD 惩罚 $-\kappa\max(0,\tau-\log\pi_0)$）。
     - 按 SFT 束分布归一化熵 $\tilde{H}_u\in[0,1]$ 自适应放权：$\beta_{\text{org}}(u)=\beta_{\text{org}}\cdot\exp\big(\eta_H(1-\tilde{H}_u)\big)$（高置信用户保 `NDCG`，高熵弱历史用户收割 `DR`）；网格加密 $\beta_{\text{org}}\in\{0.35,0.45,0.55,0.65,0.75,0.90\}$，$\beta_{\text{ad}}\in\{0.05,0.10,0.15\}$；相对约束 `val_ndcg(π) >= 0.92 × val_ndcg(sft)`（对冲 `val→test` 时间漂移）。
- **早停门禁**：(a) **0-GPU P0 残差门**：user-disjoint OOF 残差 $\Delta R^2_{\text{res}}<0.003$ 或 $\gamma^*=0$ → 锁定 $\gamma=0$（退化为 `Honest-EB + 熵门控 + 解耦 β_ad` 精调版）；(b) **Pareto 止损**：`rand_cal` OOF 在 `val_ndcg >= 0.92×SFT` 约束下 `cal_oof_snips < 2.65` → 降调预期并仅保留最优单臂入 `rand_ope`。预估成功率：`DR≥2.50 & NDCG≥0.032` ~50%。

### Priority #2（ROI #2，KuaiRand-Pure）：A-GEN+ 零在线重排开销端到端生成解码器
**目标**：不依赖任何在线 Critic/重排，单次 Trie Beam 解码直接以 `strict_dm_free=True` 击败 SFT（`item_dr >= 2.15~2.30`，`ΔDR >= +0.43`，`NDCG@10 >= 0.0320`，`hate_dr <= 0.0022`）。
- **精确数学设计**：
  1. **强 Teacher + 8:2 分支均衡目标**：以 Priority #1 最优臂（`DR >= 2.45+`，兜底 `v13_beam256 >= 2.36+`）为 teacher，强制 **`β_ad_distill >= 0.20`**（消除 AD Dirac 尖峰）并按槽位配比加权 `w_org=0.8, w_ad=0.2`。
  2. **全 Trie Token 级前向 KL 锚定 + 对偶 KL 调度**：
     $$\mathcal{L}_{\text{A-GEN+}} = \sum_{b\in\{\text{org,ad}\}} w_b \Big[\mathrm{KL}\big(q_u^{(b)}\,\|\,\pi_\theta^{(b)}|_{\mathcal{C}_u^{(b)}}\big) + \rho_b(t)\sum_{l=1}^{L}\mathrm{KL}\big(\pi_0(\cdot|h_u,t_{<l})\,\|\,\pi_\theta(\cdot|h_u,t_{<l})\big)\Big] + \mu\,\mathcal{L}_{\text{SFT-tok}}$$
     全词表 token 前向 KL 锚住整棵 Trie；优化改为 `eff_bs=128`（~420 steps/ep）、`lr=2e-5`（10% warmup + cosine，3 epochs），每 `0.25 epoch` 在 `(rand_cal_val SNIPS, val_df NDCG)` 监控并用对偶更新控 `KL_org ∈ [0.15, 0.35], KL_ad <= 0.55`。
- **早停门禁**：任一 `0.25 epoch` 检出 `val_ndcg < 0.90×SFT` 或 `KL_org > 0.45` 回滚至前最优 checkpoint；若全量蒸馏 `cal_val_snips < 2.30`（`ΔSNIPS < +0.33`）→ 停止多轮蒸馏，保留离线重排为主方案。预估成功率：`strict_dm_free=True` ~70%。

### Priority #3（ROI #3，转战 KuaiRec 2.0）：真中文多模态 Cold-30% LETTER-SID 终局验证
**目标**：在零 OPE 方差、真实高熵中文语义上完成 `LETTER-SID` vs `TIGER-SID` vs `Random-ID` vs `Text-kNN` 的决定性冷启动裁决。
- **严格零泄漏协议**：(1) 冻结中文文本编码器（`bge-small-zh-v1.5` 或 `bge-m3`）编码 `kuairec_caption_category.csv`（`caption + cover_text + topic_tag + 三级类目`，0 交互接触）；(2) 分层掩掉 30% 冷物品（3 Seeds `[42,1024,2025]`），训练仅用 `big_matrix \ (small_matrix ∪ cold_items)`，断言 `cold_interactions_leaked == 0` 且 `(u,i)` 与 `small_matrix` 零重叠；(3) 在 `small_matrix` (`1,411×3,327`, 99.6% 观测) 直接计算真实 `watch_ratio@10` 与分级 `NDCG@10`（配对用户级 Bootstrap 95% CI），同时对比 `Trie renorm=True/False`。
- **早停门禁**：(a) **0-GPU 特征与碰撞闸门（2 分钟）**：若文本向量唯一率 `< 95%` 或 4L LETTER RQ-VAE `raw_collision_rate >= 3.0%` → 停机查特征；(b) **Seed-42 先行门**：若 `LETTER-SID` 在冷池上点估计低于 `Text-kNN` 或 `Random-ID` → 停跑剩余 2 Seeds，如实归档负结论。预估成功率：显著胜 `Random-ID` ~80%，胜 `Text-kNN` ~40%。

---

## 三、v1.5 执行路线与触碰预算（严格 DAG）

| 顺序 | 任务模块 | 核心产物 / 改动范围 | 算力与耗时 | 关键放行 / 止损线 |
| :---: | :--- | :--- | :---: | :--- |
| **1** | **A+ 残差个性化**（P0→Pareto→`rand_ope`） | `posttrain/v15_residual_lcb.py`（复用 `stage7` 缓存加速） | ~1.5h / ~3.5 CU | 最多 3 臂进 `rand_ope`；目标 `DR>=2.50, NDCG>=0.032` |
| **2** | **A-GEN+ 端到端蒸馏**（依赖 #1 最优 Teacher） | `posttrain/v15_agen_distill.py`（全 Trie Token-KL + 8:2 分支） | ~1.5h / ~3.5 CU | 1 臂进 `rand_ope`；目标 `DR>=2.15, strict_dm_free=True, NDCG>=0.032` |
| **3** | **Track B 迁 KuaiRec 2.0**（独立冷启动基准） | `data/kuairec_cold.py` + `scripts/run_v15_kuairec_cold_sid.py` | ~2–3h / ~6 CU | 碰撞 `<3%` 放行 SFT；Seed-42 赢 `RID & Text-kNN` 再扩 3 Seeds |

> **总计 `rand_ope` 触碰上限**：KuaiRand-Pure 本轮预注册 `<= 4` 臂（`v15_residual_lcb`、`v15_eb_entropy_ablation`、`v15_agen_e2e` + 锚点 `sft/v13`），严控多重比较并保留 `eval_locked/` 零改动。
