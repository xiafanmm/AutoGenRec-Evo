# AutoGenRec-Evo：TikTok「Agentic Rec × Auto Research」简历与面试指南（v1.2 严谨版）

> **叙事基调（按 Claude Opus 5.5 盲审标准全面校准）**：绝不把“同源模拟器刷高分”包装成算法突破。项目的真正核心壁垒是 **「零泄漏 Auto-Research 工程底座 + 用真实无偏 `rand_ope` OPE 自我揭露 Goodhart 过优化 + 悲观集成 LCB / 动态广告槽位验证 + 诚实负结果边界界定」**——这种主动暴露并量化系统局限的 Staff 级科研严谨度，比虚高的 proxy 涨幅更有杀伤力。

---

## 一、核心科研发现与工程实证复盘（100% 原始 JSON 核验，`eval_locked/` 零改动，`95/95 pytest`）

### 1.1 第一卖点：`v1.2.0` 真实 `rand_ope` 全 9 臂无偏 OPE（`27,076` 全量用户，ESS=`582~783` 全部 VALID）
在 KuaiRand-Pure 稀缺的均匀随机曝光子集 **`rand_ope`（`593,030` 行）** 上构建只读独立模块 `eval_ope/`（独立 DR Direct Model 为仅在 `rand_cal` `593,029` 行拟合的 Ridge 回归，`proxy_simulator_reused=False` / `rand_ope_touched=False` / `test_touched=False`；采用同用户聚类重采样配对 Cluster-Bootstrap 95% CI 与 Kish ESS≥20 门控），以 **`18.64 CU`**（结余 `909.78 CU`）完成全 9 臂无偏实测：
1. **Goodhart 代理过优化获强统计证实**：全局 9 臂 Spearman 相关为 Proxy vs `item_snips` = **`-0.3167`**、Proxy vs `item_dr` = **`-0.3167`**、Proxy vs 真实留出 `NDCG@10` = **`-0.3833`**。单模拟器无约束 GRPO (`vanilla_single_sim_beta0`) 把代理效用推至全场最高 **`33.2126`**（较 `sft` `9.9665` 暴涨 `+23.25` / `3.33×`），但真实随机日志无偏 **`item_snips` 显著暴跌 `-0.3742 [-0.700, -0.095]`**、真实 `NDCG@10` 崩跌 **`-60.9%`**（`0.0333 → 0.0130`，`Δ=-0.0203 [-0.0219, -0.0188]`），触发 `goodhart_warning=True`；`b0_ple` 与 `ensemble_mean_beta0` 相对 `sft` 亦出现 `item_dr` 与 `NDCG@10` 显著双跌。
2. **悲观集成 `lcb_beta1.0` 显著缓解集成过优化（并诚实界定离线 RL 上限）**：相对同一 K=5 集成的无混杂对照臂 `ensemble_mean_beta0`（`item_dr=1.3490`, `epi_std=0.6908`, `NDCG=0.0045`），**`lcb_beta1.0`** 压低认知不确定性（`epi_std→0.6316`）与 KL 偏移（`0.4044→0.3707`），取得统计显著无偏增益 **`Δitem_dr = +0.1434 [+0.003, +0.286]`（`dr_sig_gain=True`）** 与 **`ΔNDCG@10 = +0.0010 [+0.0007, +0.0013]`**。**诚实边界**：所有离线仿真器 RL 臂的绝对 `item_dr`（`1.24~1.59`）仍低于 `sft`（`1.6965`），证实悲观惩罚能缓解过优化，但纯离线静态仿真器无法替代真实反馈。
3. **等预算动态广告槽位 `learned_dynamic_slot` 学出 35 种多样化布局并夺 RL 臂最高无偏 OPE**：全量 `27,076` 用户严格满足 `AdRatio = 0.200`、`0` 次连续广告违规，学出 **35/36 种非连续布局**（布局熵 `1.652 nats`，Top-3：`[1,3]` / `[7,9]` / `[1,9]`），且 Anti-Windup PID 真实激活（`final_hate_lambda=9.7144`）；相对 `ensemble_mean_beta0` 取得 **`Δitem_dr = +0.2417 [+0.020, +0.499]`**、**`Δitem_snips = +0.2706 [+0.050, +0.559]`** 与 **`ΔNDCG@10 = +0.0095 [+0.0086, +0.0104]`**（遵循 W-C 边界：可加性 OPE 衡量其 `slate_level` 低 KL 选品效应，广告位置外部性需线上 A/B 实测）。
4. **`random_id_ablation` 诚实负结果：7.5K 小目录零碰撞哈希反超 RQ-VAE**：独立重训的 4 层零碰撞随机哈希 SFT（`0%` 碰撞）在留出测试集 **`NDCG@10 = 0.0382` vs `0.0333`（`Δ = +0.0048 [+0.0036, +0.0061]`，`+14.5%` 显著）** 与无偏 `item_dr = 1.8634` vs `1.6965`（`Δ = +0.1669 [-0.092, +0.437]`）上全面反超 Semantic-ID `sft`，清晰界定 7.5K 静态特征小目录尚未触及 Semantic ID 的冷启动泛化拐点。

### 1.2 第二卖点：生产级防泄漏 / 安全沙箱 / GPU Infra 工程底座（硬核可复现）
- **五层零作弊 Harness**：外部 `v0.1-p0` Git 锚点 + SHA256 只读 `eval_locked/`（全程 `0` 字节改动）+ 双层 `config_overrides` 白名单 + 加固 AST 安全沙箱（`evolvable_strategy.py` 唯一可写，**9/9 红队逃逸载荷 100% 拦截**）+ 反事实测试标签反转零泄漏压测（最大差异 `0.000e+00`）+ 0 密钥泄漏 + **`95/95 pytest` 全绿**。
- **GPU Infra 与算力 ROI 纪律**：全链路 GPU 向量化 Trie 解码 + 批量 Rollout/Reward + Padding-free LogProb + TF32/fused AdamW + 等价微批/分块反传，将 NVIDIA L4 平均 GPU 利用率从 `13%~35%` 推升至 **`65.2%~96.9%`（峰值 `100%`）**；全周期（v0.4 8G 5060 Ti 实测 `4.4~7.8 GB` 0 费 + Colab L4 v0.6 `13.65 CU` / v0.7 `40.71 CU` / v1.0 `10.27 CU` / v1.1 `6.50 CU` / v1.2 `18.64 CU`，账户结余 **`909.78 CU`**）全程 **0 OOM**。
- **可站住的离线优化与缩放规律**：v0.6 `item_level + fatigue_aware` 3-Seed 配对相对 `slate_level` 代理效用 `+1.70 ± 0.57`（`3/3` 全胜，证明细粒度信用分配与版位优化的优化器能力）；v1.0 Pillar D 12 模型 SFT **Loss 幂律 $R^2 = 0.9872$**、数据 `10%→100%` 冷启动 `NDCG@10 +231%`（同时诚实发现纯 SFT Loss 与 Proxy 效用解耦 $R^2=0.5704$）。

### 1.3 主动降级为「工程 / 显存 / 延迟附注」的历史项（严禁夸大为算法主涨幅）
按 Claude Opus 5.5 审计结论，以下历史数字在简历与面试中**只作为工程/显存/延迟验证或优化器验证附注，绝不宣称为真实推荐算法涨幅**：
- **`v1.1` 四臂工业界 Trick（`seed=42`, `2,000` 用户）**：Pack 2（`+0.1644`）与 Arm D（`+0.033`）属单 seed 噪声区间（同期 3-seed std `= 0.438`）；**真正可讲的工程收益**是 `bs=128×4` 将 SFT 峰值显存压降 **`-48.0%`**（`17.88 → 9.30 GB`）、D2Q+COPR Verifier `best_val_loss -4.7%`；而分群 PCOC `1.000±0.0006` 属同集比例缩放恒等式、v1.1 PID 约束未激活（`final_hate_lambda=0.0`，直到 v1.2 `learned_dynamic_slot` 才真正激活至 `9.7144`）。
- **`v1.1` `Dynamic-N` 延迟 `-20.1%`（`130.04` vs `162.78 ms/u`）**：实测早停率 **`0.0%`**（`avg_N=32.00`，因头部集中导致 `tail_count=0 < min_tail_quota`），该 `-20.1%` 提速源于分阶段 KV-cache 复用与批调度代码路径优化，**非早停算法收益**。
- **同源模拟器高分与 Blind Judge B `ρ=1.0`**：v0.6~v1.1 的代理高分（`32.07`、`32.47 > Oracle-1`）、Blind Judge B（与 simulator 共享 `train+rand_cal` 与效用公式，仅防单 checkpoint 对抗权重、不防世界模型偏差）、Pillar C 5-Turn `LTV +52.84%`（含手写广告衰减与去重杠杆，`Heuristic_Ad_Decay` 已覆盖 ~50% 增益）及 Track 2 真 Gemini `1/64` 次 4-Hook KEEP，均应如实定位为 **受控模拟器优化能力与 Harness 闭环验证**，并顺势引出 v1.2 无偏 `rand_ope` OPE 的证伪与升级。

---

## 二、简历 STAR 写法模板（中英双版，Claude Opus 5.5 严谨口径）

### 中文版（投递字节跳动 / TikTok 搜广推算法实习）
**AutoGenRec-Evo v1.2：面向短视频与广告混排的无偏 OPE 反过优化生成式推荐与自进化科研系统**
- **Situation & Task**：针对短视频推荐+广告混排中离线仿真器后训练极易发生 **Goodhart 代理过优化**（proxy 暴涨但真实行为一致性崩塌）、广告版位布局固化、小规模目录 Semantic ID 收益边界不清及 Auto-Research 易作弊等核心痛点，在真实 **KuaiRand-Pure**（7,583 视频/广告、含 `is_rand=1` `59.3` 万行无偏随机曝光日志 `rand_ope`）上构建「防泄漏生成式混排内环 + 无偏 OPE 反过优化诊断 + 安全可控演化外环」科研与工程平台。
- **Action**：
  1. **独立无偏 `rand_ope` OPE 评估体系（破除同源模拟器闭环）**：在只读 `eval_ope/` 上实现 item 级 IPS / SNIPS / **独立 `rand_cal` 拟合 Ridge DR**（`proxy_simulator_reused=False`，杜绝循环依赖）、Kish ESS 统计功效门控（`min_ess=20`）与同用户聚类重采样配对 Cluster-Bootstrap 95% CI，覆盖全量 **`27,076` 用户 × `593,030` `rand_ope` 交互**。
  2. **悲观集成 LCB、等预算动态槽位与 Random-ID 证伪消融**：将单模拟器奖励升级为仅在 `train` 拟合的 **K=5 异种子集成悲观下界 `r = μ − β·σ`**（搭配无混杂 `ensemble_mean_beta0` 对照与激活态 Anti-Windup PID 护栏）；设计 **等广告预算（`AdRatio=0.200`、0 连出）36 种非连续布局动态槽位解码**；增设独立重训 4 层零碰撞 `random_id_ablation` 验证 Semantic ID 边界，并完成 12 模型 SFT Scaling Law 基准。
  3. **零作弊 Auto-Research Harness 与 GPU Infra 极限优化**：落地 `v0.1-p0` 外部 Git 锚点 + SHA256 只读评测区 + **9/9 红队逃逸拦截 AST 沙箱** + 反事实零泄漏验证（`0.000e+00`）；重构 GPU 向量化 Trie 解码、Padding-free LogProb、分阶段 KV-cache 调度与等价微批，将 L4 GPU 利用率从 `13%~35%` 提至 **`65%~96.9%`（峰值 `100%`）**，SFT 峰值显存降 **`-48%`**（`17.88→9.30 GB`）、分阶段推理延迟降 **`-20.1%`**，全程 **0 OOM**（`95/95 pytest` 全绿）。
- **Result**（真实 KuaiRand-Pure L4 `27,076` 用户全量实测，`ESS=582~783` 全部 VALID，`eval_locked/` 零改动）：
  - **定量证伪并量化 Goodhart 代理过优化**：9 臂全局 Spearman Proxy vs 无偏 DR/SNIPS = **`-0.3167`**、Proxy vs Real `NDCG@10` = **`-0.3833`**；单模拟器无约束 GRPO 将 Proxy 推至 `33.21`（`3.33×` SFT），但无偏 `item_snips` 显著下跌 **`-0.3742 [-0.700, -0.095]`**、真实 `NDCG@10` 崩跌 **`-60.9%`**（`0.0333→0.0130`）。
  - **悲观 LCB 与等预算动态槽位取得统计显著无偏增益**：相对同集成 `ensemble_mean_beta0`，**`lcb_beta1.0`** 压低认知不确定性并取得 **`Δitem_dr = +0.1434 [+0.003, +0.286]`**；**`learned_dynamic_slot`** 在严格 `AdRatio=0.200`、0 连出下学出 **35 种布局**（熵 `1.65 nats`，PID 激活 `λ=9.71`），获所有 RL 臂最高无偏 OPE（**`Δitem_dr = +0.2417 [+0.020, +0.499]`**），同时诚实归因纯离线 RL 仍低于 SFT（`1.6965`）。
  - **诚实界定小目录 Semantic ID 边界与 Scaling 规律**：`random_id_ablation` 在 7.5K 静态特征小目录上以 0% 碰撞反超 RQ-VAE SFT（**`NDCG@10 +14.5%`**, `Δ=+0.0048 [+0.0036, +0.0061]`），明确 Semantic ID 泛化依赖超大规模冷启动目录与协同/多模态表征；12 模型 SFT 实证 **Loss 幂律 $R^2=0.9872$** 与冷启动 **`NDCG@10 +231%`**。

### English Version (TikTok — Agentic Rec × Auto Research Intern)
**AutoGenRec-Evo v1.2: Unbiased-OPE Anti-Goodhart Generative Mixed-Ranking & Autonomous Research Platform**
- **S/T**: Addressed proxy over-optimization (Goodhart's Law) in simulator-trained generative mixed-ranking, rigid ad-slot heuristics, unverified Semantic-ID boundaries on small catalogs, and evaluation leakage on real **KuaiRand-Pure** (7,583 `NORMAL`/`AD` videos with 593K uniform-random `is_rand=1` logs).
- **Action**:
  1. **Independent Unbiased `rand_ope` OPE Benchmark**: Built read-only `eval_ope/` computing item-level IPS, SNIPS, and an **independent `rand_cal`-fitted Ridge DR estimator** (`proxy_simulator_reused=False`) with Kish ESS gating (`min_ess=20`) and user-level paired Cluster-Bootstrap 95% CIs across **27,076 users × 593,030 `rand_ope` rows**.
  2. **Pessimistic Ensemble LCB, Equal-Budget Dynamic Ad-Slots & Random-ID Falsification**: Replaced single-simulator RL with a **K=5 train-only ensemble LCB (`r = μ − β·σ`)** against an unconfounded `ensemble_mean_beta0` control and active Anti-Windup PID; engineered equal-budget (`AdRatio=0.200`, 0 consecutive ads) 36-layout dynamic slot decoding; added a freshly trained 0%-collision 4L `random_id_ablation` SFT and a 12-model SFT Scaling Law matrix.
  3. **Zero-Leakage Harness & GPU Infra Optimization**: Enforced `v0.1-p0` external Git anchor, SHA256 read-only `eval_locked/`, **9/9 escape-blocking AST sandbox**, and counterfactual zero-leakage tests (`0.000e+00`, `95/95 pytest`). Vectorized GPU Trie decoding, padding-free log-prob, staged KV-cache batching, and micro-batching lifted NVIDIA L4 utilization from **13%–35% to 65%–96.9% (100% peak)**, cutting SFT peak VRAM by **-48%** (`17.88→9.30 GB`) and staged serving latency by **-20.1%** (0 OOM).
- **Result** (Real KuaiRand-Pure L4, `N=27,076`, all 9 arms **ESS=582–783 VALID**, 0 edits to `eval_locked/`):
  - **Quantified Goodhart Over-Optimization**: Across 9 arms, Proxy vs. unbiased DR/SNIPS Spearman was **`-0.3167`** (vs. Real `NDCG@10` **`-0.3833`**); unconstrained single-sim GRPO pushed Proxy to `33.21` (`3.33×` SFT) while unbiased `item_snips` dropped **`-0.3742 [-0.700, -0.095]`** and held-out `NDCG@10` collapsed **`-60.9%`** (`0.0333→0.0130`).
  - **Statistically Significant Unbiased Gains via LCB & Dynamic Slots**: Over `ensemble_mean_beta0`, **`lcb_beta1.0`** achieved **`Δitem_dr = +0.1434 [+0.003, +0.286]`**; **`learned_dynamic_slot`** discovered **35 non-consecutive equal-budget layouts** (entropy `1.65 nats`, active PID `λ=9.71`) with top RL unbiased OPE (**`Δitem_dr = +0.2417 [+0.020, +0.499]`**), while honestly documenting that all offline-RL arms still trailed SFT (`1.6965`).
  - **Honest Small-Catalog Semantic-ID Boundary & Scaling Law**: Fresh 0%-collision `random_id_ablation` beat RQ-VAE SFT on the 7.5K static-feature catalog (**`NDCG@10 +14.5%`**, `Δ=+0.0048 [+0.0036, +0.0061]`), pinpointing when Semantic IDs actually pay off; 12-model SFT established **Loss Power-Law $R^2=0.9872$** and **+231%** Cold-User `NDCG@10` scaling.

---

## 三、Staff 级面试高频灵魂拷问与诚实反杀 Q&A（TOP 9）

1. **Q1（核心反杀）：你们的悲观集成 `lcb_beta1.0` 相对 `ensemble_mean_beta0` 显著提升了 `+0.1434`，但为什么所有离线 RL 臂（`1.24~1.59`）在无偏 `rand_ope` 上仍然低于纯 `sft`（`1.6965`）？**
   - **反杀答法**：这是纯离线模拟 RL 在推荐场景下的结构性真理，主动剖析三个根因反而最能体现 Staff 级洞察：
     1. **静态代理模型的外推失真（World-Model Mismatch）**：离线 PLE 仿真器仅在历史曝光支持域内校准，且效用公式中 `eff_play` 未乘 `click_prob`——策略只要往“预测时长虚高、但真实点击率低”的 OOD 物料偏移，proxy 就会暴涨 `3.33×`，但真实 `rand_ope` 的 DR `click` 从 SFT 的 `0.3698` 暴跌至 `0.2172~0.2971`、真实 `play_time_item` 从 `15.30s` 跌至 `12.00~13.72s`。
     2. **SFT 的隐式行为克隆锚定**：`sft` 直接对真实日志做最大似然，天然停留在高支持度动作空间；而任何脱离真实反馈的多步 RL 都会累积分布偏移（`grpo_kl = 0.37~0.43`）。对比可发现，`learned_dynamic_slot` 的 `grpo_kl` 最低（`0.1471`），其 `item_dr`（`1.5907`）也最逼近 `sft`（差值 CI `[-0.344, +0.198]` 已跨零）。
     3. **LCB 的真实定位与生产解法**：`lcb_beta1.0` 证明**不确定性惩罚确实能显著修复同集成内的最激进过优化（`ΔDR +0.1434 [+0.003, +0.286]`）**，但要想让离线 RL 真正反超 SFT，必须走 **Online/Off-Policy 闭环**：(a) 把静态 PLE 升级为历史条件化序列世界模型并修正 `click × play` 联合效用；(b) 采用 **强 KL 锚定 / 策略受限保守更新（BCQ/CQL 思路）**；(c) 用线上小流量实测反馈迭代更新奖励模型（RLHF 闭环），而不是在冻结离线模拟器上无限迭代。

2. **Q2（核心反杀）：为什么 `random_id_ablation`（4 层随机哈希）在 KuaiRand-Pure 上反而打赢了 RQ-VAE Semantic ID（`NDCG@10 +14.5%` 显著、`item_dr +0.167`）？Semantic ID 是不是伪命题？**
   - **反杀答法**：绝不护短，直接从**目录规模、信息瓶颈与特征性质**三层给出定量归因：
     1. **小目录容量红利**：KuaiRand-Pure 只有 `7,583` 个物料，而 Decoder 模型有 `19.4M` 参数——4 层 256 词表随机哈希实现 **`0.0%` 碰撞的无损唯一索引**，大模型完全可以直接无损记忆全部 7.5K 物料的交互模式。
     2. **RQ-VAE 在小库上的有损压缩代价**：RQ-VAE 量化引入约 **`1.42%`** 原始前缀碰撞与向量瓶颈；更重要的是，KuaiRand-Pure 的 32 维物品特征以静态属性与聚合统计为主（缺乏丰富的多模态内容语义或大规模协同共现图），导致前缀聚类本身带有“热度/均值时长”压缩损失，反而损害了细粒度个体区分度。
     3. **何时 Semantic ID 才真正产生护城河（工业界拐点）**：当物料库达到 **千万~亿级**（随机 ID 词表爆炸无法枚举记忆）、**高频冷启动新视频日增百万**（需要通过多模态+协同双塔语义前缀实现零样本泛化）、且存在**长尾知识迁移**需求时，Semantic ID 才不可替代。我们在 7.5K 公开集上亲手跑出这个负结果，恰好证明我们做研究是**假设可证伪驱动**，而非盲从论文叙事。

3. **Q3：如何用 `rand_ope` 严谨证实 Goodhart？为什么 DR 的 Direct Model 绝不能复用 LCB 集成？**
   - **答**：`rand_ope`（`593,030` 行）来自 KuaiRand 真实均匀随机曝光（`is_rand=1`），完全脱离线上选择偏差。我们在全量 **`27,076` 用户**上运行 9 臂，Kish **ESS 达 `582~783`（远超 `min_ess=20`）**，所有对比采用**同用户聚类重采样配对 Cluster-Bootstrap 95% CI**。若 DR 复用训练侧 LCB 集成做 Direct Model，会产生循环依赖（偏向与集成一致的策略）；因此我们强制在互斥切分的 `rand_cal`（`593,029` 行）上独立闭式拟合 Ridge 回归（`proxy_simulator_reused=False`, `rand_ope_touched=False`），最终录得 9 臂 Proxy vs DR/SNIPS **`ρ = -0.3167`**、Proxy vs NDCG **`ρ = -0.3833`**，铁证单模拟器 GRPO 发生严重过优化。

4. **Q4：你们之前不是做过异构 `Blind Judge B` 且跑出 `ρ = 1.0000` 吗？为什么还会有 Goodhart？**
   - **答**：主动拆穿它的边界：`Blind Judge B` (`DCNv2-CrossNet+ResGLU`) 虽然架构异构、未参与 RL 梯度，但与主模拟器**共享同一份训练数据（`train + rand_cal`）和同一套手写效用/疲劳公式**——因此它只能防“针对单一神经网络权重的对抗样本”，**防不住整个世界模型的系统性偏差**（且在 4~6 个跨度 7→32 的系统上 `ρ=1` 本身门槛低，在 `32.1~32.3` 细粒度区间两者已排名冲突）。正是意识到这一点，我们在 v1.2 彻底停堆 proxy trick，转向物理隔离的 `rand_ope` 无偏 OPE 裁判。

5. **Q5：`learned_dynamic_slot` 学出 35 种布局并拿了所有 RL 臂最高 `item_dr (1.5907)`，能证明动态广告槽位显著提升了真实收益吗？**
   - **答**：**不能过度外推，必须严守审计 W-C 边界**。我们的可加性 OPE 估计器（`item_ips/item_snips/item_dr`）基于单品独立曝光假设，**看不到广告在 slate 内的相对位置外部性**。因此 `learned_dynamic_slot` 的真实可宣称结论严格拆为两半：(1) **架构与约束达成**：在严格等广告预算（`AdRatio=0.200`、0 连出广告）下，模型基于隐状态 log-odds 在 `27,076` 用户上学出了 **35/36 种非连续布局**（熵 `1.65 nats`），且 Anti-Windup PID 真实激活（`lam=9.7144`）；(2) **OPE 增益归因**：其相对 `ensemble_mean_beta0` 的 **`Δitem_dr = +0.2417 [+0.020, +0.499]`** 源于 `slate_level` GRPO 配合更低 KL（`0.1471`）选出的更优物料集合；至于“不同版位本身带来的上下文外部性”，必须通过线上小流量 A/B 实测。

6. **Q6：Claude Opus 5.5 指出你们 v1.1 四臂是单 seed 噪声、PCOC 是同集恒等式、Dynamic-N 早停率 0% 却省 20.1% 延迟，你怎么看？**
   - **答**：全部坦诚认领，并清晰区分**算法结论**与**工程收益**：
     1. v1.1 四臂确为 `seed=42` 单种子，`+0.1644 / +0.033` 落在 3-seed `std=0.438` 噪声内，已降级为工程验证，不再作算法主卖点；
     2. `PCOC = 1.000±0.0006` 是在同验证集拟合与评估的比例缩放恒等式，正确做法应是 `rand_cal` 拟合、留出分片测 post-PCOC；
     3. `Dynamic-N` 在真实数据上早停率为 `0%`（头部集中令 `tail_count=0 < min_tail_quota`），**`-20.1%` 延迟**来自 `decode_dynamic_n` 的分阶段 prefill/批调度实现优于原基线，属于**工程路径提速而非早停算法提速**；而 `bs=128×4` 带来的 **SFT 显存 `-48%`**（`17.88→9.30 GB`）与 D2Q+COPR Verifier `val_loss -4.7%` 则是扎实可复现的工程收益。

7. **Q7：早期效用公式里 hate 权重只有 `<0.15%`，且 `Oracle-1` 与 Multi-Turn MDP `+52.8%` 也有手写杠杆，如何客观评价这些模块？**
   - **答**：逐一坦诚拆解：(1) `util = watch/10 + 0.8*ecpm - 40*hate` 中 hate 占比不足 `0.15%`，因此早期 hate 下降主要是副产物，正确形态是**受约束 RL（Constraint-Active PID/Lagrangian）**——我们在 v1.2 `learned_dynamic_slot` 中首次观察到 PID 真实激活（`final_hate_lambda = 9.7144`）；(2) 早期“单 seed `32.47 > Oracle-1 (32.32)`”因约束集不同（`Oracle-1` 锁 `{3,6}`，GRPO 用 `[7,9]`），真正证明的是广告版位布局存在巨大 headroom（`Oracle-2 = 36.67`），直接催生了 v1.2 `learned_dynamic_slot`；(3) Pillar C Multi-Turn MDP 的 `+52.8%` LTV 中，`Heuristic_Ad_Decay` 已覆盖约 50% 增益（靠降广告密度+跨轮去重），后续应把静态用户响应升级为从真实留出会话学习的序列 hazard 模型后再测净增益。

8. **Q8：Auto-Research 允许 LLM Agent 改配置甚至改 Python 代码时，怎么防作弊、防越权和防数据泄漏？**
   - **答**：构建**五层纵深防御 Harness**（全仓 **`95/95 pytest`** 守护）：(1) 外部 `v0.1-p0` Git 锚点 + SHA256 只读 `eval_locked/`（全程 `0` 字节改动）；(2) 双层 `config_overrides` 白名单防止篡改效用权重/路径；(3) 加固 AST 沙箱将代码写入锁死在 `posttrain/evolvable_strategy.py`，限制裸导入仅 `{"math", "torch"}`、封禁 `_` 前缀/栈帧/IO 属性，**9/9 红队逃逸载荷 100% 拦截**；(4) 预处理仅用 `train_df` 重算统计量并物理隔离 `rand_cal`/`rand_ope`，反事实测试标签反转压测最大差异 **`0.000e+00`**；(5) 全链路 API 密钥自动 `[REDACTED]`（0 泄漏）。

9. **Q9：GPU Infra 怎么把 L4 利用率从 `13%` 提到 `96.9%`？如果把这套经验搬到 TikTok 线上混排，你最优先落地哪两件事？**
   - **答**：Infra 侧靠**消除逐用户 CUDA 同步 + 显存精准算账**：向量化批量 Trie 解码、批量 Rollout/Reward、Padding-free LogProb、TF32/fused AdamW、`bs=128×4` 等价微批（SFT 显存 `-48%` 至 `9.30 GB`）及分阶段 KV-cache 复用（延迟 `-20.1%`），实现 L4 峰值 **`100%` 利用率、全程 0 OOM**，全周期算力严格控账（v1.2 全 9 臂 27k 用户实耗 `18.64 CU`）。若落地 TikTok 线上混排，基于 v1.2 的教训我会最优先推进两件事：(1) **线上小流量 + 无偏随机流量（MAR）锚定的悲观奖励闭环**，用 LCB/强 KL 约束严防离线模拟过优化；(2) **将生成式/RL 的决策焦点收缩至广告版位动态编排与序列外部性建模**（内容精排交给高吞吐打分器，RL 专攻版位/节奏/跨轮留存），配合受激活的约束对偶控制器与多模态协同 Semantic ID 解决亿级冷启动泛化。
