# AutoGenRec-Evo：TikTok「Agentic Rec × Auto Research」简历与面试指南（v1.3 终局严谨版）

> **叙事基调（Staff 级科研闭环口径）**：绝不把“同源模拟器刷高分”包装成算法突破。本项目最具杀伤力的完整故事线是 **「主动证伪（v1.2 揭露仿真器 Goodhart 代理过优化，`ρ = -0.3167`）→ 彻底废除有偏仿真器（v1.3 转向 59.3 万行真实均匀随机池直接对齐）→ 闭式 KL-LCB 重排拿下严格因果 `+30.7%` 统计显著无偏大胜（同时击败 SFT 与 Random-ID，经无 DM 一致性门禁与用户互斥 2-Fold 双重护栏复验）→ 诚实呈现离线 `CF-Margin-DPO` 失效与 30% 冷启动 SID 3-Seed 负结论，并给出工业落地边界」**。

---

## 一、核心科研发现与工程实证复盘（100% 原始 JSON 核验，`eval_locked/` 零改动，`103/103 pytest`）

### 1.1 终局第一卖点：`v1.2 → v1.3` 从证伪 Goodhart 到无仿真器闭式 KL-LCB 无偏大胜（`27,076` 全量用户 × `593,030` `rand_ope` 行）
1. **第一幕 — 发现问题（v1.2 强证实 Goodhart 代理过优化）**：在 KuaiRand-Pure 稀缺的均匀随机曝光子集 `rand_ope`（`593,030` 行）上构建只读独立 `eval_ope/`，实测全 9 臂 Proxy vs 无偏 DR/SNIPS Spearman = **`-0.3167`**、Proxy vs Real `NDCG@10` = **`-0.3833`**；单模拟器无约束 GRPO 将代理效用推高 `3.33×`（`9.97 → 33.21`），却让真实无偏 `item_snips` 显著暴跌 **`-0.3742 [-0.700, -0.095]`**、真实 `NDCG@10` 崩跌 **`-60.9%`**；即便引入 K=5 悲观集成 `lcb_beta1.0`（相对同集成均值显著提升 **`ΔDR +0.1434 [+0.003, +0.286]`**）与等预算 35 布局 `learned_dynamic_slot`（**`ΔDR +0.2417 [+0.020, +0.499]`**），所有离线仿真器 RL 臂的绝对无偏效用（`1.24~1.59`）仍全部弱于纯 `sft`（`1.6965`）。
2. **第二幕 — 彻底废除有偏仿真器，闭式 KL-LCB 重排拿下 `+30.7%` 显著无偏收益（v1.3 主战 A 大胜）**：先经 Gate 0 0-GPU 审计定位 v1.2 SFT 低 ESS（`582` vs 均匀期望 `782`）源于随机池非均匀曝光、`3.47%` 后半窗零曝光流失与热门欠曝光（`duplicate_item_slots=0`），并升级 **5-Fold OOF-EB Bagged HistGBDT DM**；随后彻底移除仿真器（`proxy_simulator_used=False`, `rand_ope_touched=False`），仅用先序无偏校准池 `rand_cal`（`593,029` 行，`train_strictly_before_eval=True`, 时间重叠 `0.0`）拟合 K=5 悲观效用下界并求解 KL 约束闭式解 `log π*(a|x) ∝ log π0(a|x) + (1/β)·LCB(x,a)`：
   - **严格因果单折（`primary_causal_result`）双杀强基线**：**`kl_lcb_rerank_sft`** 录得 `item_dr = 2.2852 [2.025, 2.537]`、`item_snips = 2.5867 [2.269, 2.930]`，显著击败 **`sft`**（**`ΔDR = +0.5363 [+0.320, +0.784]` / `+30.7%`**, `ΔSNIPS = +0.5802`, `ΔIPS = +0.4210`, **`strict_dm_free_gain_passed = True`**）与零碰撞 **`random_id_ablation`**（**`ΔDR = +0.4228 [+0.088, +0.748]` / `+22.7%`**, `ΔSNIPS = +0.4167`, **`strict_dm_free_gain_passed = True`**）；且真实子指标全线同向正增长（DR `click` `0.3744→0.3965`、DR `play_time_item` **`15.47s→20.71s (+33.9%)`**、DR `ecpm` `2.54→2.81`）。叠加到 Random-ID 底座（`kl_lcb_rerank_random_id`）同样显著超越双基线（`ΔDR +0.3578` vs SFT / `+0.2444` vs RID, `strict_dm_free=True`），证明机制表征无关。
   - **严格因果用户互斥 2-Fold Cross-Fit 独立复验**：仅在 `ts > train_max_ts` 的 `rand_ope` 上将用户严格互斥对半切分（`12,995` vs `12,995`, **`user_overlap_count = 0`**），`kl_lcb_rerank_sft` 稳定复现正增益（`ESS=569`, `item_dr = 2.0274 [1.807, 2.252]`, `item_snips = 2.3039 [2.013, 2.577]`）。
   - **NDCG vs Utility Pareto 前沿与 `CF-Margin-DPO` 诚实诊断**：静态非个性化地板 `global_top10_floor` 虽具 `DR=3.1207`，但个性化 `NDCG@10` 崩塌至 `0.0080`（`-75.8%`）；KL-LCB 重排通过 `β` 在 `sft (1.75, 0.0330)`、`kl_lcb_random_id (2.11, 0.0358)`、`kl_lcb_sft (2.29, 0.0268)` 间形成可控个性化 Pareto 边界。而离线梯度对齐 `cf_margin_dpo_sft`（`60,910` 随机偏好对, `val_acc=0.680`）在无偏 `rand_ope` 上不显著（`ΔDR=+0.0589 [-0.182, +0.332]`）、`ΔSNIPS=-0.0842` 与 DR 反向（`strict_dm_free=False`）且 `NDCG@10` 跌至 `0.0097`（`-70.6%`），凸显了稀疏随机对下离线梯度漂移风险与闭式锚定解的稳健性优势。
3. **第三幕 — 30% 冷启动 SID 3-Seed 诚实负结论与工业落地边界（v1.3 主战 B）**：构建物理零泄漏 30% 冷掩码（`2,196/7,320` 物品，`cold_interactions_leaked = 0` 3/3 核验）与去毒 4L Sinkhorn SID（剔除 23 个零/常量列，仅保留 14 维静态内容 + 24 维 warm SVD/Ridge 对齐）。3-Seed（`[42, 1024, 2025]`）实测显示：**`Cold-30%` 3/3 种子负于零碰撞 Random-ID**（`ΔDR = -0.2906 ± 0.2358`, `ΔNDCG = -0.0011 ± 0.0009`；`seed=42` `16k` 用户显著倒退 `ΔDR = -0.5380 [-0.783, -0.257]`）；`Warm-70%`（`+0.1651 ± 0.1316`）3/3 CI 跨零不显著。**精准归因**：在 7.5K 小词表 + 14 维弱内容元特征下缺乏多模态语义底座，去毒 4L RQ-VAE 原始碰撞率高达 **`27.72% ± 0.31%`**，量化瓶颈大于协同泛化收益，明确了工业界 Semantic ID 必须建立在「千万~亿级词表 + 强多模态预训练底座 + 低碰撞语义对齐」三大前提之上。

### 1.2 第二卖点：生产级防泄漏 / 跨模型审计 / GPU Infra 工程底座（硬核可复现）
- **六层零作弊 Harness**：外部 `v0.1-p0` Git 锚点 + SHA256 只读 `eval_locked/`（全程 `0` 字节改动）+ 双层 `config_overrides` 白名单 + 加固 AST 安全沙箱（**9/9 红队逃逸拦截**）+ 反事实测试标签反转零泄漏（`0.000e+00`）+ 跨模型审计闭环（Claude Opus / Gemini Carbon 独立探针 P1–P7 全绿、严格时序因果与 DM-free 门禁、`0` 密钥泄漏、**`103/103 pytest` 全绿**）。
- **GPU Infra 与算力 ROI 纪律**：全链路 GPU 向量化 Trie 解码 + 批量 Rollout/Reward + Padding-free LogProb + TF32/fused AdamW + 等价微批/分块反传，将 NVIDIA L4 平均 GPU 利用率从 `13%~35%` 推升至 **`65.2%~96.9%`（峰值 `100%`）**；全周期（v0.4 8G 5060 Ti 实测 `4.4~7.8 GB` 0 费 + Colab L4 v0.6 `13.65` / v0.7 `40.71` / v1.0 `10.27` / v1.1 `6.50` / v1.2 `18.64` / v1.3 终局 **`14.80/15.00 CU`**，账户结余 **`894.98 CU`**，`0.00/hr`）全程 **0 OOM**。
- **可站住的离线优化与缩放规律**：v0.6 `item_level + fatigue_aware` 3-Seed 配对相对 `slate_level` 代理效用 `+1.70 ± 0.57`（`3/3` 全胜）；v1.0 Pillar D 12 模型 SFT **Loss 幂律 $R^2 = 0.9872$**、冷启动 `NDCG@10 +231%`（同时发现纯 SFT Loss 与 Proxy 效用解耦）。

### 1.3 主动降级为「工程 / 显存 / 延迟附注」的历史项（严禁夸大为算法主涨幅）
按 Claude Opus 5.5 审计结论，以下历史数字在简历与面试中**只作为工程/显存/延迟验证或优化器验证附注，绝不宣称为真实推荐算法涨幅**：
- **`v1.1` 四臂工业界 Trick（`seed=42`, `2,000` 用户）**：Pack 2（`+0.1644`）与 Arm D（`+0.033`）属单 seed 噪声区间（同期 3-seed std `= 0.438`）；**真正可讲的工程收益**是 `bs=128×4` 将 SFT 峰值显存压降 **`-48.0%`**（`17.88 → 9.30 GB`）、D2Q+COPR Verifier `best_val_loss -4.7%`；而分群 PCOC `1.000±0.0006` 属同集比例缩放恒等式、v1.1 PID 约束未激活（`final_hate_lambda=0.0`，直到 v1.2 `learned_dynamic_slot` 才真正激活至 `9.7144`）。
- **`v1.1` `Dynamic-N` 延迟 `-20.1%`（`130.04` vs `162.78 ms/u`）**：实测早停率 **`0.0%`**（`avg_N=32.00`，因头部集中导致 `tail_count=0 < min_tail_quota`），该 `-20.1%` 提速源于分阶段 KV-cache 复用与批调度代码路径优化，**非早停算法收益**。
- **同源模拟器高分与 Blind Judge B `ρ=1.0`**：v0.6~v1.1 的代理高分（`32.07`、`32.47 > Oracle-1`）、Blind Judge B（与 simulator 共享 `train+rand_cal` 与效用公式，仅防单 checkpoint 对抗权重、不防世界模型偏差）、Pillar C 5-Turn `LTV +52.84%`（含手写广告衰减与去重杠杆，`Heuristic_Ad_Decay` 已覆盖 ~50% 增益）及 Track 2 真 Gemini `1/64` 次 4-Hook KEEP，均应如实定位为 **受控模拟器优化能力与 Harness 闭环验证**，并顺势引出 v1.2 无偏 `rand_ope` OPE 的证伪与升级。

---

## 二、简历 STAR 写法模板（中英双版，v1.3 终局严谨口径）

### 中文版（投递字节跳动 / TikTok 搜广推算法实习）
**AutoGenRec-Evo v1.3：面向短视频与广告混排的无仿真器直接对齐、无偏 OPE 评测与自进化科研系统**
- **Situation & Task**：针对短视频推荐+广告混排中离线仿真器后训练极易发生 **Goodhart 代理过优化**（proxy 暴涨但真实随机曝光收益崩跌）、离线偏好梯度易发生 off-support 漂移、小目录冷启动 Semantic ID 边界不清及 Auto-Research 易作弊等核心痛点，在真实 **KuaiRand-Pure**（7,583 视频/广告、含 `is_rand=1` `59.3` 万行 `rand_cal` + `59.3` 万行 `rand_ope` 均匀随机日志）上构建「防泄漏生成式混排内环 + 严格因果无偏直接对齐 + 跨模型审计演化外环」平台。
- **Action**：
  1. **发现并定量证伪 Goodhart（v1.2），进而彻底废除有偏仿真器（v1.3）**：在只读 `eval_ope/` 上建成 item 级 IPS / SNIPS / **5-Fold OOF-EB Bagged HistGBDT DR**（严格仅拟合先序 `rand_cal`）、支撑池精确分母 `|P|` 审计、同用户聚类配对 Bootstrap 95% CI 与无 DM 一致性门禁 `strict_dm_free_gain_passed`；先用全量 `27,076` 用户揭露所有离线仿真器 RL 臂均弱于 SFT，随后彻底废除仿真器，直接基于先序 `rand_cal` 设计 **闭式 KL-LCB 悲观重排**（`log π* ∝ log π0 + (1/β)·LCB`，严格满足 `train_strictly_before_eval=True`）并增设 `user_disjoint_causal_crossfit`（`user_overlap=0`）与无仿真器 `CF-Margin-DPO` 对照。
  2. **30% 冷启动物理零泄漏 SID 3-Seed 证伪消融与等预算动态槽位**：实现物理剔除 30% 冷物品交互的去毒 4L Sinkhorn SID 管线（`cold_interactions_leaked=0`），与零碰撞 Random-ID 做 3-Seed（`[42, 1024, 2025]`）正支撑对齐评测；落地严格等广告预算（`AdRatio=0.200`, 0 连出）36 布局动态广告槽位与激活态 Anti-Windup PID。
  3. **六层零作弊 Harness 与 GPU Infra 极限优化**：落地 `v0.1-p0` 外部 Git 锚点 + SHA256 只读 `eval_locked/` + **9/9 逃逸拦截 AST 沙箱** + 反事实零泄漏（`0.000e+00`）+ 跨模型审计探针 P1–P7 全绿（**`103/103 pytest`**）；重构 GPU 向量化 Trie 解码、Padding-free LogProb、分阶段 KV-cache 与等价微批，将 L4 GPU 利用率从 `13%~35%` 提至 **`65%~96.9%`（峰值 `100%`）**，SFT 显存 **`-48%`**、分阶段推理延迟 **`-20.1%`**，全程 **0 OOM**（v1.3 终局精准收口 `14.80/15.00 CU`）。
- **Result**（真实 KuaiRand-Pure L4 `27,076` 全量用户实测，`eval_locked/` 零改动，严守 R1~R6 因果护栏）：
  - **破局 Goodhart 并拿下严格因果 `+30.7%` 显著无偏大胜**：先证伪 v1.2 单模拟器 GRPO Goodhart（Proxy `3.33×` 但无偏 `item_snips -0.3742`、真实 `NDCG@10 -60.9%`，9 臂 `ρ=-0.3167`）；v1.3 废除仿真器后，闭式 **`kl_lcb_rerank_sft`** 在严格因果 `rand_ope` 上显著击败 `sft`（**`ΔDR = +0.5363 [+0.320, +0.784]` / `+30.7%`**, `ΔSNIPS = +0.5802`, **`strict_dm_free_gain_passed = True`**，真实 DR `play_time +33.9%`、`click +5.9%`）与 `random_id_ablation`（**`ΔDR = +0.4228 [+0.088, +0.748]` / `+22.7%`**），`user_disjoint` 2-fold 独立复现一致（`DR=2.0274`）；同步刻画与静态地板（`DR=3.12, NDCG=0.0080`）的 **NDCG vs Utility Pareto 前沿**，并诚实诊断离线 `CF-Margin-DPO` 失效（`ΔDR=+0.0589` 不显著、`ΔSNIPS=-0.0842` 反向、`NDCG -70.6%`）。
  - **诚实呈现 3-Seed 冷启动 SID 负结论并界定工业落地边界**：30% 受控冷启动上，去毒 4L Sinkhorn SID **3/3 种子负于零碰撞 Random-ID**（`ΔDR = -0.2906 ± 0.2358`；`seed=42` `16k` 用户显著倒退 `-0.5380 [-0.783, -0.257]`），`Warm-70%` 不显著；精准归因于 7.5K 小词表+14 维弱内容特征缺乏多模态底座导致量化碰撞高达 `27.72%`，为工业界落地多模态 Semantic ID 提供可证伪标尺。

### English Version (TikTok — Agentic Rec × Auto Research Intern)
**AutoGenRec-Evo v1.3: Simulator-Free Unbiased Direct Alignment, Anti-Goodhart OPE & Autonomous Research Platform**
- **S/T**: Tackled Goodhart proxy over-optimization in simulator-trained generative mixed-ranking, off-support drift in offline preference fine-tuning, unverified cold-start Semantic-ID boundaries, and evaluation leakage on real **KuaiRand-Pure** (7,583 videos with 593K `rand_cal` + 593K `rand_ope` uniform-random `is_rand=1` logs).
- **Action**:
  1. **Falsified Goodhart (v1.2), Eliminated Biased Simulators & Built Causal Direct Alignment (v1.3)**: Built read-only `eval_ope/` with IPS, SNIPS, **5-Fold OOF-EB Bagged HistGBDT DR** (`rand_cal`-only), exact support-pool `|P|` auditing, paired Cluster-Bootstrap 95% CIs, and a DM-free consistency gate (`strict_dm_free_gain_passed`). After proving all offline simulator-RL arms trailed SFT, abolished the simulator and deployed **closed-form KL-LCB pessimistic reranking** (`log π* ∝ log π0 + (1/β)·LCB`, `train_strictly_before_eval=True`), audited via **user-disjoint 2-fold causal cross-fit** (`user_overlap=0`) and benchmarked against simulator-free `CF-Margin-DPO`.
  2. **Zero-Leakage 30% Cold-Start SID 3-Seed Falsification & Equal-Budget Dynamic Slots**: Built a zero-leakage (`cold_interactions_leaked=0`) depolluted 4L Sinkhorn SID pipeline vs. 0%-collision Random-ID across 3 seeds (`[42, 1024, 2025]`) with exact support denominators (`|C|`, `|W∩P|`, `|P|`), plus equal-budget (`AdRatio=0.200`, 0 consecutive ads) 36-layout dynamic slot decoding with active Anti-Windup PID.
  3. **Zero-Leakage Harness & GPU Infra Optimization**: Enforced `v0.1-p0` Git anchor, SHA256 read-only `eval_locked/`, **9/9 escape-blocking AST sandbox**, counterfactual zero-leakage (`0.000e+00`), and cross-model probes P1–P7 (**`103/103 pytest`**). GPU-vectorized Trie decoding, padding-free log-prob, staged KV-cache batching, and micro-batching boosted L4 utilization from **13%–35% to 65%–96.9% (100% peak)**, cutting SFT peak VRAM by **-48%** and staged latency by **-20.1%** (0 OOM; v1.3 completed in `14.80/15.00 CU`).
- **Result** (Real KuaiRand-Pure L4, `N=27,076`, strict causal R1–R6 compliance, 0 edits to `eval_locked/`):
  - **Overturned Goodhart with `+30.7%` Causal Unbiased Gain**: After quantifying v1.2 simulator Goodhart (Spearman `ρ=-0.3167`, single-sim GRPO `item_snips -0.3742`, `NDCG@10 -60.9%`), simulator-free **`kl_lcb_rerank_sft`** significantly beat both `sft` (**`ΔDR = +0.5363 [+0.320, +0.784]` / `+30.7%`**, `ΔSNIPS = +0.5802`, **`strict_dm_free_gain_passed = True`**, DR `play_time +33.9%`, `click +5.9%`) and `random_id_ablation` (**`ΔDR = +0.4228 [+0.088, +0.748]` / `+22.7%`**), corroborated by user-disjoint 2-fold cross-fit (`DR=2.0274`). Mapped the **NDCG vs. Utility Pareto frontier** against the non-personalized static floor (`DR=3.12, NDCG=0.0080`) and honestly diagnosed offline `CF-Margin-DPO` failure (`ΔDR=+0.0589` NS, `ΔSNIPS=-0.0842`, `NDCG -70.6%`).
  - **Honest 3-Seed Cold-Start SID Negative Result**: On 30% held-out cold items, depolluted 4L Sinkhorn SID lost to 0%-collision Random-ID on **3/3 seeds** (`ΔDR = -0.2906 ± 0.2358`; `seed=42` `16k` users `-0.5380 [-0.783, -0.257]`) with non-significant Warm-70% (`+0.1651 ± 0.1316`), pinpointing 27.72% quantization collision under a 7.5K catalog with 14-D weak metadata lacking multimodal semantics.

---

## 三、Staff 级面试高频灵魂拷问与诚实反杀 Q&A（TOP 10）

1. **Q1（终局核心反杀）：v1.2 里你们所有离线仿真器 RL 臂在无偏 `rand_ope` 上都打不过 SFT，v1.3 是怎么逆转局势拿下 `+30.7%` 无偏大胜的？为什么闭式 KL-LCB 重排赢了，而离线 `CF-Margin-DPO` 却失败了？**
   - **反杀答法**：这正是本项目最具含金量的“发现问题 → 根治问题”完整闭环：
     1. **先抓根因（v1.2 Goodhart 诊断）**：离线 PLE 仿真器仅在历史曝光支持域校准，且无约束 RL 步步偏离支持域（`grpo_kl=0.37~0.43`），导致真实 `rand_ope` DR 点击从 `0.3698` 跌至 `0.217~0.297`、人均单品播放从 `15.30s` 跌至 `12.0~13.7s`。靠给有偏仿真器加 LCB 惩罚只能“止血”，无法“超越 SFT”。
     2. **彻底废除有偏仿真器（v1.3 闭式 KL-LCB 直接对齐）**：我们直接利用先序均匀随机校准集 `rand_cal`（`593,029` 行，`proxy_simulator_used=False`）拟合 K=5 悲观效用下界，并求 KL 正则目标的**闭式最优策略** `log π*(a|x) ∝ log π0(a|x) + (1/β)·LCB(x,a)`，在保留 `π0` 支撑骨架与 ORG/AD 硬护栏的前提下做显式重排。结果在严格因果 `rand_ope` 上击败 `sft` **`ΔDR = +0.5363 [+0.320, +0.784]`（`+30.7%`）**、击败 `random_id_ablation` **`ΔDR = +0.4228 [+0.088, +0.748]`（`+22.7%`）**，且 DR `click`（`0.3744→0.3965`）、`play_time_item`（`15.47s→20.71s`, `+33.9%`）与 `ecpm` 全线同向增长，`strict_dm_free_gain_passed=True`，并在 `user_disjoint` 2-fold 交叉拟合（`user_overlap=0`）中独立复现（`DR=2.0274`）。
     3. **为什么离线 `CF-Margin-DPO` 失败**：尽管在 `rand_cal` 上构造了 `60,910` 个因果偏好对（`val_acc=0.680`），但在无偏 `rand_ope` 上 `ΔDR=+0.0589 [-0.182, +0.332]` 不显著、`ΔSNIPS=-0.0842` 与 DR 反向且 `NDCG@10` 崩跌 `-70.6%`（`0.0330→0.0097`）。原因是稀疏随机偏好对上对 19.4M 自回归参数做多步梯度更新会破坏未见动作的概率校准、产生 off-support 漂移；而**闭式 KL-LCB 重排在冻结 `π0` 概率骨架上做闭式指数倾斜，天然免疫梯度漂移**。

2. **Q2（高频追问）：静态非个性化地板 `global_top10_floor` 在无偏 `rand_ope` 上拿了 `DR = 3.1207`，比你们的 `kl_lcb_rerank_sft (2.2852)` 还高 `+0.8356`，那为什么不直接全站推固定 Top-10？**
   - **反杀答法**：主动亮出 **NDCG vs Utility Pareto 前沿**与线上生态红线：
     1. **单品随机池的静态爆款红利 vs 个性化崩塌**：`rand_ope` 衡量的是单品独立曝光效用，因此全站统一推全局高时长/高 eCPM 的 10 条爆款（`play_dr=28.50s`）必然占据无偏单品效用极点，但其真实留出个性化相关性 **`Real NDCG@10` 暴跌 `-75.8%` 至 `0.0080`**（`HR@10=0.0429`）。在线上连续多刷场景中，全站同质化推荐会立刻触发毁灭性审美疲劳与创作者生态坍塌。
     2. **可控 Pareto 前沿的工程价值**：闭式 KL-LCB 通过超参 `β` 给出连续可调的商业化-个性化权衡曲线——`sft (DR=1.75, NDCG=0.0330)` → `kl_lcb_rerank_random_id (DR=2.11, NDCG=0.0358, +20.5% DR 且 NDCG 高于 SFT)` → `kl_lcb_rerank_sft (DR=2.29, NDCG=0.0268, +30.7% DR 且保留 3.35× 于静态地板的个性化 NDCG)`。工业界上线时正是通过 `β` 精确卡在业务护栏允许的最优 Pareto 运营点上。

3. **Q3（核心反杀）：v1.2 Random-ID 赢了全量 SFT 后，v1.3 主战 B 专门做了 30% 受控冷启动（0 泄漏、3-Seed），为什么去毒 4L Sinkhorn SID 还是 3/3 输给了 Random-ID（`ΔDR = -0.2906 ± 0.2358`）？**
   - **反杀答法**：绝不护短，直接给出**数据实证 + 三层工程归因 + 工业界落地前提**：
     1. **实验足够严谨、无法甩锅给泄漏**：3 个随机种子（`42/1024/2025`）物理剔除 `2,196/7,320` 冷物品的全部训练交互（`cold_interactions_leaked=0`），并将受限解码与条件倾向分母严格对齐正支撑池（`|C|=2,196`, `max_w=219.6`）。结果 `Cold-30%` 3/3 种子 `ΔDR` 全负（`seed=42` `16k` 用户高检验力下显著倒退 `-0.5380 [-0.783, -0.257]`），`Warm-70%`（`+0.1651 ± 0.1316`）3/3 CI 全跨零。
     2. **精准工程归因**：(a) **7.5K 小词表 + 弱内容底座**：KuaiRand-Pure 静态特征剔除 23 个零/常量列后仅剩 **14 维浅层元数据**，完全缺乏视觉/ASR/标题等多模态语义；用线性 Ridge 将 14 维弱特征投影至 24 维协同 SVD 空间后，冷物品向量严重向均值坍缩（冷热分布不对称）；(b) **RQ-VAE 量化瓶颈大于泛化收益**：去毒 39 维低熵特征导致 4L Sinkhorn RQ-VAE 原始碰撞率飙升至 **`27.72% ± 0.31%`**（vs Random-ID `0.00%`），冷池解码时策略坍缩至少量高碰撞前缀簇（DR click 仅 `0.139` vs Random-ID `0.242`）。
     3. **工业界落地前提**：Semantic ID 产生净收益的充要条件是 **「千万~亿级超大规模词表（ID 表征不可无损记忆）+ 强多模态预训练底座（CLIP/LLM embedding 支撑冷启动零样本近邻）+ 端到端低碰撞对比量化」**。主动在 7.5K 公开集证伪并划清边界，比强行调参造正结果更有科研说服力。

4. **Q4：你们 v1.3 怎么防范 `rand_cal` 共用导致的“策略与 DR 评估器噪声耦合”以及“双向交叉拟合时间穿越”？**
   - **答**：这正是我们在跨模型审计（Claude Opus 初审检出 B1 + Gemini Carbon 复验 PASS）中重点闭合的两道因果红线：
     1. **严防时间穿越（B1 闭合）**：显式校验 `train_max_ts < cal_min_ts < cal_max_ts < eval_min_ts`（重叠率 `0.0`），将含 Fold 2 时间前视的双向 pooled 结果彻底降级至附录 `non_causal_sensitivity_only`；主结论只认单折因果 `primary_causal_result` 与严格剔除 `ts <= train_max_ts`、用户完全互斥（`12,995` vs `12,995`, `user_overlap_count=0`）的 `user_disjoint_causal_crossfit`。
     2. **严防 DM 噪声共振（W1 闭合）**：由于策略和 5-Fold OOF-EB Bagged HistGBDT DM 都拟合在 `rand_cal` 上，我们引入强制性无 DM 门禁 **`strict_dm_free_gain_passed`**——要求 `ess_valid=True`、配对 Cluster-Bootstrap `ΔDR` 95% CI 下界 `> 0`，且完全不依赖任何 Direct Model 的 `ΔSNIPS > 0`、`ΔIPS > 0` 三者严格同号。例如 `CF-Margin-DPO` 尽管 `ΔDR=+0.0589`，但 `ΔSNIPS=-0.0842` 反向，被门禁精准拦下。

5. **Q5：你们之前不是做过异构 `Blind Judge B` 且跑出 `ρ = 1.0000` 吗？为什么还会有 Goodhart？Gate 0 又怎么解释 SFT `ESS = 563~582` 低于均匀期望 `782`？**
   - **答**：(1) `Blind Judge B` (`DCNv2-CrossNet+ResGLU`) 虽然架构异构，但与主模拟器共享同一份有偏训练数据与效用公式，因此只防“单权重对抗样本”、**防不住整个世界模型的系统性偏差**——这正是我们转向物理隔离 `rand_ope` 并最终废除仿真器的动因；(2) Gate 0 审计彻底排除了重复物品 bug（`duplicate_item_slots=0`），定位低 ESS 源于三点：`rand_ope` 存在 `263/7,583 (3.47%)` 商品零曝光流失（`sft` 落入 `2.68%`）、随机曝光非均匀（`chi2 p=0, CV=0.2421`）以及热门/高亲和物品经验相对曝光偏低（`mean_cal_propensity_ratio=0.9024`），连静态爆款地板 `global_top10_floor` 的 ESS 也同样仅 `590`。

6. **Q6：`learned_dynamic_slot` 学出 35 种布局并拿了所有 RL 臂最高 `item_dr (1.5907)`，能证明动态广告槽位显著提升了真实收益吗？**
   - **答**：**不能过度外推，必须严守审计 W-C 边界**。我们的可加性 OPE 估计器（`item_ips/item_snips/item_dr`）基于单品独立曝光假设，**看不到广告在 slate 内的相对位置外部性**。因此 `learned_dynamic_slot` 的真实可宣称结论严格拆为两半：(1) **架构与约束达成**：在严格等广告预算（`AdRatio=0.200`、0 连出广告）下，模型基于隐状态 log-odds 在 `27,076` 用户上学出了 **35/36 种非连续布局**（熵 `1.65 nats`），且 Anti-Windup PID 真实激活（`lam=9.7144`）；(2) **OPE 增益归因**：其相对 `ensemble_mean_beta0` 的 **`Δitem_dr = +0.2417 [+0.020, +0.499]`** 源于 `slate_level` GRPO 配合更低 KL（`0.1471`）选出的更优物料集合；至于“不同版位本身带来的上下文外部性”，必须通过线上小流量 A/B 实测。

7. **Q7：Claude Opus 5.5 指出你们 v1.1 四臂是单 seed 噪声、PCOC 是同集恒等式、Dynamic-N 早停率 0% 却省 20.1% 延迟，你怎么看？**
   - **答**：全部坦诚认领，并清晰区分**算法结论**与**工程收益**：
     1. v1.1 四臂确为 `seed=42` 单种子，`+0.1644 / +0.033` 落在 3-seed `std=0.438` 噪声内，已降级为工程验证，不再作算法主卖点；
     2. `PCOC = 1.000±0.0006` 是在同验证集拟合与评估的比例缩放恒等式，正确做法应是 `rand_cal` 拟合、留出分片测 post-PCOC；
     3. `Dynamic-N` 在真实数据上早停率为 `0%`（头部集中令 `tail_count=0 < min_tail_quota`），**`-20.1%` 延迟**来自 `decode_dynamic_n` 的分阶段 prefill/批调度实现优于原基线，属于**工程路径提速而非早停算法提速**；而 `bs=128×4` 带来的 **SFT 显存 `-48%`**（`17.88→9.30 GB`）与 D2Q+COPR Verifier `val_loss -4.7%` 则是扎实可复现的工程收益。

8. **Q8：早期效用公式里 hate 权重只有 `<0.15%`，且 `Oracle-1` 与 Multi-Turn MDP `+52.8%` 也有手写杠杆，如何客观评价这些模块？**
   - **答**：逐一坦诚拆解：(1) `util = watch/10 + 0.8*ecpm - 40*hate` 中 hate 占比不足 `0.15%`，因此早期 hate 下降主要是副产物，正确形态是**受约束 RL（Constraint-Active PID/Lagrangian）**——我们在 v1.2 `learned_dynamic_slot` 中首次观察到 PID 真实激活（`final_hate_lambda = 9.7144`）；(2) 早期“单 seed `32.47 > Oracle-1 (32.32)`”因约束集不同（`Oracle-1` 锁 `{3,6}`，GRPO 用 `[7,9]`），真正证明的是广告版位布局存在巨大 headroom（`Oracle-2 = 36.67`），直接催生了 v1.2 `learned_dynamic_slot`；(3) Pillar C Multi-Turn MDP 的 `+52.8%` LTV 中，`Heuristic_Ad_Decay` 已覆盖约 50% 增益（靠降广告密度+跨轮去重），后续应把静态用户响应升级为从真实留出会话学习的序列 hazard 模型后再测净增益。

9. **Q9：Auto-Research 允许 LLM Agent 改配置甚至改 Python 代码时，怎么防作弊、防越权和防数据泄漏？**
   - **答**：构建**六层纵深防御 Harness**（全仓 **`103/103 pytest`** 守护）：(1) 外部 `v0.1-p0` Git 锚点 + SHA256 只读 `eval_locked/`（全程 `0` 字节改动）；(2) 双层 `config_overrides` 白名单防止篡改效用权重/路径；(3) 加固 AST 沙箱将代码写入锁死在 `posttrain/evolvable_strategy.py`，限制裸导入仅 `{"math", "torch"}`、封禁 `_` 前缀/栈帧/IO 属性，**9/9 红队逃逸载荷 100% 拦截**；(4) 预处理与去毒冷启动管线物理隔离 `rand_cal`/`rand_ope` 与冷物品交互（`cold_interactions_leaked=0`），反事实测试标签反转压测最大差异 **`0.000e+00`**；(5) 跨模型审计探针 P1–P7 强制核验时序因果、用户互斥与 DM-free 一致性门禁；(6) 全链路 API 密钥自动 `[REDACTED]`（0 泄漏）。

10. **Q10：GPU Infra 怎么把 L4 利用率从 `13%` 提到 `96.9%`？如果把这套 v1.3 经验搬到 TikTok 线上混排，你最优先落地哪两件事？**
    - **答**：Infra 侧靠**消除逐用户 CUDA 同步 + 显存精准算账**：向量化批量 Trie 解码、批量 Rollout/Reward、Padding-free LogProb、TF32/fused AdamW、`bs=128×4` 等价微批（SFT 显存 `-48%` 至 `9.30 GB`）及分阶段 KV-cache 复用（延迟 `-20.1%`），实现 L4 峰值 **`100%` 利用率、全程 0 OOM**，并严守算力预算纪律（v1.3 终局精准控在 **`14.80/15.00 CU`**，结余 `894.98 CU` 并核验 `0.00/hr`）。若落地 TikTok 线上混排，基于 v1.2→v1.3 的完整实证我会最优先推进两件事：(1) **线上 MAR 随机小流量直接驱动的闭式 KL-LCB 重排 / 保守策略更新**：绕开有偏离线仿真器与脆弱的稀疏离线 DPO 梯度，用受 KL 温度 `β` 控制的悲观下界在 NDCG-Utility Pareto 前沿上稳健提效，并用 DM-free SNIPS/IPS 门禁与线上 A/B 闭环校准；(2) **千万~亿级多模态 Semantic ID + 动态广告版位编排**：只有在具备 CLIP/LLM 多模态强语义底座与海量冷启动视频时才用 Semantic ID 替代哈希 ID，同时把 RL 算力聚焦在广告动态槽位与序列外部性建模上。
