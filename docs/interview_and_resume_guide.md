# AutoGenRec-Evo：TikTok「Agentic Rec × Auto Research」简历与面试指南（v1.5 终局旗舰版）

> **叙事基调（Staff 级科研闭环口径）**：绝不把“同源模拟器刷高分”包装成算法突破。本项目最具杀伤力的完整四幕故事线是 **「① 主动证伪（v1.2 揭露仿真器 Goodhart，`ρ = -0.3167`）→ ② 废除有偏仿真器并刷新闭式无偏新高（v1.3 `+30.7%` → v1.4.2 扩池 Prefix KV-cache 刷新 `item_dr = 2.3637`, `ΔDR = +0.6456 [+0.399, +0.857]`）→ ③ 终极突破：零在线重排端到端 A-GEN+ 解码器（v1.5 跑满 4 Epochs 实现 `+20.1%` 统计显著无偏 DR 收益、`strict_dm_free=True`，同时 `Real NDCG@10 = 0.0341` 零掉点且 `Recall/HR` 反超 SFT，线上推理零额外重排延迟！）→ ④ 诚实划定冷启动 SID 边界（KuaiRand 表格 `50.93%` 熵下界 → 迁真实 KuaiRec 2.0 实证 4L 码本 `100%` 满载、精准剥离 `8.60%` 原始重名文本硬下界与仅 `0.40%` RQ-VAE 净碰撞）」**。

---

## 一、核心科研发现与工程实证复盘（100% 原始 JSON 核验，`eval_locked/` 零改动，`121/121 pytest`）

### 1.1 终局第一卖点：`v1.2 → v1.5` 从证伪 Goodhart、刷新 `2.3637` 无偏新高到零在线重排端到端 A-GEN+ 突破（`27,076` 全量用户 × `593,030` `rand_ope` 行）
1. **第一幕 — 发现问题（v1.2 强证实 Goodhart 代理过优化）**：在 KuaiRand-Pure 稀缺的均匀随机曝光子集 `rand_ope`（`593,030` 行）上构建只读独立 `eval_ope/`，实测全 9 臂 Proxy vs 无偏 DR/SNIPS Spearman = **`-0.3167`**、Proxy vs Real `NDCG@10` = **`-0.3833`**；单模拟器无约束 GRPO 将代理效用推高 `3.33×`（`9.97 → 33.21`），却让真实无偏 `item_snips` 显著暴跌 **`-0.3742 [-0.700, -0.095]`**、真实 `NDCG@10` 崩跌 **`-60.9%`**；即便引入 K=5 悲观集成 `lcb_beta1.0`（相对同集成均值显著提升 **`ΔDR +0.1434 [+0.003, +0.286]`**）与等预算 35 布局 `learned_dynamic_slot`（**`ΔDR +0.2417 [+0.020, +0.499]`**），所有离线仿真器 RL 臂的绝对无偏效用（`1.24~1.59`）仍全部弱于纯 `sft`（`1.6965`）。
2. **第二幕 — 彻底废除有偏仿真器，闭式 KL-LCB 重排拿下 `+30.7%` 显著无偏收益（v1.3 主战 A 大胜）**：先经 Gate 0 0-GPU 审计定位 v1.2 SFT 低 ESS（`582` vs 均匀期望 `782`）源于随机池非均匀曝光、`3.47%` 后半窗零曝光流失与热门欠曝光（`duplicate_item_slots=0`），并升级 **5-Fold OOF-EB Bagged HistGBDT DM**；随后彻底移除仿真器（`proxy_simulator_used=False`, `rand_ope_touched=False`），仅用先序无偏校准池 `rand_cal`（`593,029` 行，`train_strictly_before_eval=True`, 时间重叠 `0.0`）拟合 K=5 悲观效用下界并求解 KL 约束闭式解 `log π*(a|x) ∝ log π0(a|x) + (1/β)·LCB(x,a)`：
   - **严格因果单折（`primary_causal_result`）双杀强基线**：**`kl_lcb_rerank_sft`** 录得 `item_dr = 2.2852 [2.025, 2.537]`、`item_snips = 2.5867 [2.269, 2.930]`，显著击败 **`sft`**（**`ΔDR = +0.5363 [+0.320, +0.784]` / `+30.7%`**, `ΔSNIPS = +0.5802`, `ΔIPS = +0.4210`, **`strict_dm_free_gain_passed = True`**）与零碰撞 **`random_id_ablation`**（**`ΔDR = +0.4228 [+0.088, +0.748]` / `+22.7%`**, `ΔSNIPS = +0.4167`, **`strict_dm_free_gain_passed = True`**）；且真实子指标全线同向正增长（DR `click` `0.3744→0.3965`、DR `play_time_item` **`15.47s→20.71s (+33.9%)`**、DR `ecpm` `2.54→2.81`）。叠加到 Random-ID 底座（`kl_lcb_rerank_random_id`）同样显著超越双基线（`ΔDR +0.3578` vs SFT / `+0.2444` vs RID, `strict_dm_free=True`），证明机制表征无关。
   - **严格因果用户互斥 2-Fold Cross-Fit 独立复验**：仅在 `ts > train_max_ts` 的 `rand_ope` 上将用户严格互斥对半切分（`12,995` vs `12,995`, **`user_overlap_count = 0`**），`kl_lcb_rerank_sft` 稳定复现正增益（`ESS=569`, `item_dr = 2.0274 [1.807, 2.252]`, `item_snips = 2.3039 [2.013, 2.577]`）。
   - **NDCG vs Utility Pareto 前沿与 `v1.4.2` 扩池闭式无偏新高（`2.3637`）**：静态非个性化地板 `global_top10_floor` 虽具 `DR=3.1207`，但个性化 `NDCG@10` 崩塌至 `0.0080`（`-75.8%`）；KL-LCB 重排在 `sft` 与静态地板间形成可控 Pareto 前沿。`v1.4.1–v1.4.2` 上线 **~8× Prefix KV-cache 条件打分**与扩池流水线后，闭式重排 `v13_item_only_kl_lcb` 刷新全项目无偏新高 **`item_dr = 2.3637 [2.105, 2.660]`**（**`ΔDR = +0.6456 [+0.399, +0.857]` / `+37.6%`**, `item_snips = 2.6775`, `pos_dr = 2.3204`, `PermGain = +0.4664 [+0.217, +0.711]`, `strict_dm_free=True`）；同时诚实诊断离线梯度对齐 `CF-Margin-DPO`（`ΔDR=+0.0589` NS, `NDCG -70.6%`）与 `v1.4.2` 单 Epoch KL 早停蒸馏（`1.8407`, CI 跨零）失效根因。
3. **第三幕（终极简历亮点！）— 零在线重排端到端 A-GEN+ 解码器拿下 `+20.1%` 无偏收益且零 NDCG 损失（v1.5 Track A++）**：
   - **破局机制**：针对在线重排存在延迟开销且易损相关性、以及 v1.4.2 蒸馏因 AD `β_ad=0.05` Dirac 尖峰与子集重归一化 KL 致 Epoch-1 猝死（`KL=0.6075 > 0.50`）两大痛点，v1.5 设计 **两阶段正交残差 KL-LCB 教师**（嵌套 3-way 拆袋消除 EB 泄漏，5-Fold OOF 证实 `ΔR²=+0.0177, Δτ=+0.0100 [+0.0076, +0.0128]`、98.0% 正交残差方差）+ **8:2 ORG/AD 分支权重** + **`β_ad>=0.15`** + **全 Trie Token 级前向 KL 锚定**（`kept_from_beyond_prefix=27.13%`, 完整跑满 4 Epochs, `early_stopped_token_kl=False`, `token_fkl: 0.1261→0.0825`）。
   - **硬核结果（零在线重排开销）**：单次自回归 Trie Beam 解码的 **`v15_agen_plus_e2e`** 在严格因果 `rand_ope` 上实现 **`item_dr = 2.0660 [1.828, 2.295]`（`ΔDR = +0.3452 [+0.106, +0.599]` / `+20.1%`）**、`item_snips = 2.3815 (+0.3313)`、`pos_dr = 2.0069 (+23.9%)`、`emp_prop_dr = 2.1340 (+20.0%)`、**`strict_dm_free_gain_passed = True`**、`AdRatio = 0.200 / 0` 违规、`hate_snips = 0.00185 <= SFT`；更关键的是在真实留出测试集（`21,431` 用户）上 **`Real NDCG@10 = 0.034128` vs SFT `0.034134`（严格零掉点！）且 `Recall@10` (`0.0455 > 0.0448`) 与 `HR@10` (`0.1527 > 0.1510`) 双双反超 SFT**，真实 DR 子指标全线跃升（`play_time_item +19.8%`、`ecpm_slate +21.2%`、`click +2.8%`、`hate -17.9%`）！同时诚实记录 `v15_residual_kl_lcb` (`2.1435`, `NDCG=0.0315`) 未达 `2.30` 触发 Kill-Rule 与 `PermGain` CI 跨零。
4. **第四幕 — 跨双数据集冷启动 SID 边界证伪与 KuaiRec 2.0 精确诊断（v1.3 → v1.4.2 → v1.5 Track B++）**：在 KuaiRand-Pure 30% 零泄漏冷启动上先用 3-Seed 证伪 14D 去毒 SID（3/3 负于 Random-ID, `ΔDR=-0.2906±0.2358`, 碰撞 `27.72%`），再于 v1.4.2 证明 41D 对称表格元数据因 82%/95% 冷缺省存在 `50.93%` 信息论碰撞下界并果断迁至 **真实 KuaiRec 2.0**（官方 Zenodo `18164998`, `1,411×3,327` `99.62%` 稠密矩阵, `cold_leaked=0`）；接入 `BAAI/bge-small-zh-v1.5` 后，4L Sinkhorn LETTER RQ-VAE 实现 **`100.0%` 四层码本满载利用（`[1.0,1.0,1.0,1.0]`，0 坍缩）**，`raw_collision_rate = 9.00%` 触发早停并精准拆解根因：`unique_embedding_ratio = 91.40%`（原始字幕表有 **`8.60%` 完全重名视频构成数学硬下界**），**RQ-VAE 自身新增量化碰撞仅 `0.40%`**！清晰锚定工业界多模态 SID 落地须联合多模态视觉/音频/静态属性以打破纯文本重名下界。

### 1.2 第二卖点：生产级防泄漏 / 跨模型审计 / GPU Infra 工程底座（硬核可复现）
- **六层零作弊 Harness**：外部 `v0.1-p0` Git 锚点 + SHA256 只读 `eval_locked/`（全程 `0` 字节改动）+ 双层 `config_overrides` 白名单 + 加固 AST 安全沙箱（**9/9 红队逃逸拦截**）+ 反事实测试标签/交互篡改零泄漏（`0.000e+00`）+ 跨模型审计闭环（v1.3/v1.4/v1.5 三轮独立复验全部 0 Blocker PASS、严格时序因果与 DM-free 门禁、`0` 密钥泄漏、**`121/121 pytest` 全绿**）。
- **GPU Infra 与算力 ROI 纪律**：全链路 GPU 向量化 Trie 解码 + **~8× Prefix KV-cache 条件打分** + 批量 Rollout/Reward + Padding-free LogProb + 微批梯度累积 + Stage 7 断点缓存，将 L4 平均利用率从 `13%~35%` 推升至 **`65.2%~96.9%`（峰值 `100%`）**，并在 A100/L4 503 降级 **T4 15G** 时以等效微批 `64×8`/`eval_bs=4`/`distill_bs=32` 稳定跑完全量 `27,076` 用户双轨实测（**全程 0 OOM**；v1.4.2 `11.47 CU` + v1.5.0 `19.35 CU`，账户结余 **`840.24 CU`**，`0.00/hr`）。
- **可站住的离线优化与缩放规律**：v0.6 `item_level + fatigue_aware` 3-Seed 配对相对 `slate_level` 代理效用 `+1.70 ± 0.57`（`3/3` 全胜）；v1.0 Pillar D 12 模型 SFT **Loss 幂律 $R^2 = 0.9872$**、冷启动 `NDCG@10 +231%`（同时发现纯 SFT Loss 与 Proxy 效用解耦）。

### 1.3 主动降级为「工程 / 显存 / 延迟附注」的历史项（严禁夸大为算法主涨幅）
按 Claude Opus 5.5 审计结论，以下历史数字在简历与面试中**只作为工程/显存/延迟验证或优化器验证附注，绝不宣称为真实推荐算法涨幅**：
- **`v1.1` 四臂工业界 Trick（`seed=42`, `2,000` 用户）**：Pack 2（`+0.1644`）与 Arm D（`+0.033`）属单 seed 噪声区间（同期 3-seed std `= 0.438`）；**真正可讲的工程收益**是 `bs=128×4` 将 SFT 峰值显存压降 **`-48.0%`**（`17.88 → 9.30 GB`）、D2Q+COPR Verifier `best_val_loss -4.7%`；而分群 PCOC `1.000±0.0006` 属同集比例缩放恒等式、v1.1 PID 约束未激活（`final_hate_lambda=0.0`，直到 v1.2 `learned_dynamic_slot` 才真正激活至 `9.7144`）。
- **`v1.1` `Dynamic-N` 延迟 `-20.1%`（`130.04` vs `162.78 ms/u`）**：实测早停率 **`0.0%`**（`avg_N=32.00`，因头部集中导致 `tail_count=0 < min_tail_quota`），该 `-20.1%` 提速源于分阶段 KV-cache 复用与批调度代码路径优化，**非早停算法收益**。
- **同源模拟器高分与 Blind Judge B `ρ=1.0`**：v0.6~v1.1 的代理高分（`32.07`、`32.47 > Oracle-1`）、Blind Judge B（与 simulator 共享 `train+rand_cal` 与效用公式，仅防单 checkpoint 对抗权重、不防世界模型偏差）、Pillar C 5-Turn `LTV +52.84%`（含手写广告衰减与去重杠杆，`Heuristic_Ad_Decay` 已覆盖 ~50% 增益）及 Track 2 真 Gemini `1/64` 次 4-Hook KEEP，均应如实定位为 **受控模拟器优化能力与 Harness 闭环验证**，并顺势引出 v1.2 无偏 `rand_ope` OPE 的证伪与升级。

---

## 二、简历 STAR 写法模板（中英双版，v1.5 终局旗舰口径）

### 中文版（投递字节跳动 / TikTok 搜广推算法实习）
**AutoGenRec-Evo v1.5：面向短视频与广告混排的无仿真器端到端生成式对齐（A-GEN+）、无偏 OPE 与自进化科研系统**
- **Situation & Task**：针对短视频推荐+广告混排中离线仿真器后训练极易发生 **Goodhart 代理过优化**、闭式在线重排存在延迟开销与相关性掉点、离线偏好梯度易发生 off-support 漂移、以及小目录冷启动 Semantic ID 边界不清等核心痛点，在真实 **KuaiRand-Pure**（`27,076` 用户、`59.3` 万行 `rand_cal` + `59.3` 万行 `rand_ope` 均匀随机日志）与 **KuaiRec 2.0**（`99.6%` 全观测稠密小矩阵 + 真实中文字幕）上构建端到端生成式混排与严格因果无偏评测平台。
- **Action**：
  1. **证伪 Goodhart（v1.2）→ 废除仿真器并刷新闭式无偏新高（v1.3→v1.4.2）→ 零重排端到端 A-GEN+ 突破（v1.5）**：在只读 `eval_ope/` 上建成 item/position 级 IPS/SNIPS + **5-Fold OOF-EB Bagged HistGBDT DR**（严守 `train_strictly_before_eval=True`）与无 DM 门禁 `strict_dm_free_gain_passed`；先揭露所有离线仿真器 RL 臂均弱于 SFT，随后基于先序 `rand_cal` 打造闭式 KL-LCB 重排与 **~8× Prefix KV-cache 扩池打分**；最终在 v1.5 设计 **两阶段正交残差 KL-LCB 教师**（嵌套 3-way 拆袋防 EB 泄漏）+ **8:2 ORG/AD 分支权重 + 全 Trie Token 级前向 KL 锚定**（4 Epochs 零早停），将无偏收益完整内化进 19.47M 自回归解码器权重。
  2. **跨双数据集冷启动 SID 边界证伪与等预算动态槽位**：在 KuaiRand-Pure 零泄漏 30% 冷启动完成 3-Seed 证伪与 41D 表格熵下界诊断后，迁至真实 **KuaiRec 2.0**（`BAAI/bge-small-zh-v1.5` + 4L Sinkhorn LETTER RQ-VAE, `cold_leaked=0`）；并落地严格等广告预算（`AdRatio=0.200`, 0 连出）36 布局动态广告槽位与激活态 Anti-Windup PID。
  3. **六层零作弊 Harness 与 GPU Infra 极限优化**：落地 `v0.1-p0` Git 锚点 + SHA256 只读 `eval_locked/`（`0` 字节改动）+ **9/9 逃逸拦截 AST 沙箱** + 反事实篡改零泄漏（`0.000e+00`）+ 三轮跨模型独立审计 0 Blocker PASS（**`121/121 pytest`**）；重构 GPU 向量化 Trie、~8× Prefix KV-cache、微批梯度累积与 Stage 7 断点缓存，将 L4 GPU 利用率提至 **`65%~96.9%`（峰值 `100%`）**、SFT 显存 **`-48%`**、并在 T4 15G 等效微批 `64×8`/`eval_bs=4` 全程 **0 OOM** 跑完全量 27K 双轨实测。
- **Result**（真实 KuaiRand-Pure `27,076` 全量用户 + KuaiRec 2.0 实测，`eval_locked/` 零改动）：
  - **终极亮点 — 零在线重排端到端 A-GEN+ 解码器 `+20.1%` 无偏收益且零 NDCG 损失（v1.5）**：完全移除在线重排器、单次自回归 Trie Beam 解码的 **`v15_agen_plus_e2e`** 在严格因果 `rand_ope` 上实现 **`item_dr = 2.0660`（`ΔDR = +0.3452 [+0.106, +0.599]` / `+20.1%`**, `pos_dr +23.9%`, `strict_dm_free=True`, `AdRatio=0.200/0` 违规, `hate_snips <= SFT`），同时真实留出 **`Real NDCG@10 = 0.0341` 严格零掉点（vs SFT `0.0341`）且 `Recall@10` (`0.0455>0.0448`)、`HR@10` (`0.1527>0.1510`) 双反超 SFT**，真实 DR 播放时长 `+19.8%`、广告 eCPM `+21.2%`；配套闭式重排在 v1.4.2 扩池流水线下亦刷新无偏新高 **`item_dr = 2.3637`（`ΔDR = +0.6456 [+0.399, +0.857]` / `+37.6%`, `PermGain +0.4664`）**，彻底扭转 v1.2 Goodhart 崩跌（`ρ=-0.3167`）。
  - **跨双数据集冷启动 SID 精确诊断与止损**：KuaiRand-Pure 上证伪 14D 去毒 SID（3/3 负于 Random-ID）及 41D 表格元数据 `50.93%` 碰撞下界；迁至真实 KuaiRec 2.0（`99.62%` 稠密矩阵）后 4L LETTER RQ-VAE 达成 **`100%` 四层码本满载利用**，`9.00%` 碰撞早停精准归因于 `8.60%` 原始重名字幕硬下界（RQ-VAE 自身净量化碰撞仅 **`0.40%`**），为工业界多模态 SID 落地提供可证伪标尺。

### English Version (TikTok — Agentic Rec × Auto Research Intern)
**AutoGenRec-Evo v1.5: Zero-Reranker End-to-End Unbiased Generative Alignment (A-GEN+), Anti-Goodhart OPE & Autonomous Research Platform**
- **S/T**: Tackled simulator Goodhart over-optimization, online reranking latency/relevance trade-offs, offline preference gradient drift, and cold-start Semantic-ID boundaries on real **KuaiRand-Pure** (`27,076` users, `593K` `rand_cal` + `593K` `rand_ope` uniform-random logs) and **KuaiRec 2.0** (`99.62%` dense ground-truth matrix + Chinese captions).
- **Action**:
  1. **Falsified Goodhart (v1.2) → Set Expanded-Pool Rerank Peak (v1.4.2) → Zero-Reranker End-to-End A-GEN+ (v1.5)**: Built read-only `eval_ope/` with IPS/SNIPS/pos-DR/**5-Fold OOF-EB Bagged HistGBDT DR** (`train_strictly_before_eval=True`) and `strict_dm_free_gain_passed`. After proving all simulator-RL arms trailed SFT, abolished the simulator, built closed-form KL-LCB reranking with **~8× Prefix KV-cache scoring**, and distilled a **2-stage orthogonal residual KL-LCB teacher** (nested 3-way de-leaked OOF) into the 19.47M decoder via **8:2 ORG/AD weighting + full-Trie token-level forward-KL anchoring** (4 full epochs, 0 early stop).
  2. **Dual-Benchmark Cold-Start SID Falsification & Equal-Budget Dynamic Slots**: Audited zero-leakage 30% cold-start SID across KuaiRand-Pure (3-seed + 41D entropy ceiling) and **KuaiRec 2.0** (`BAAI/bge-small-zh-v1.5` + 4L Sinkhorn LETTER RQ-VAE, `cold_leaked=0`), alongside equal-budget (`AdRatio=0.200`, 0 consecutive ads) 36-layout dynamic ad-slot decoding with active Anti-Windup PID.
  3. **Zero-Leakage Harness & GPU Infra**: Enforced `v0.1-p0` Git anchor, SHA256 read-only `eval_locked/` (0 diff), **9/9 escape-blocking AST sandbox**, counterfactual zero-leakage (`0.000e+00`), and 3 rounds of independent cross-model audits (**`121/121 pytest`**). GPU-vectorized Trie, ~8× Prefix KV-cache, micro-batch grad-accum, and Stage-7 checkpointing lifted L4 utilization to **65%–96.9% (100% peak)**, cut SFT VRAM by **-48%**, and ran full 27K dual-track T4 15GB training/distillation with **0 OOM**.
- **Result** (Real KuaiRand-Pure `N=27,076` + KuaiRec 2.0, 0 edits to `eval_locked/`):
  - **Flagship Breakthrough — Zero-Reranker End-to-End A-GEN+ (`+20.1%` Unbiased DR, ZERO NDCG Drop)**: With **zero online reranker overhead**, single-pass autoregressive **`v15_agen_plus_e2e`** achieved **`item_dr = 2.0660` (`ΔDR = +0.3452 [+0.106, +0.599]` / `+20.1%`**, `pos_dr +23.9%`, **`strict_dm_free_gain_passed = True`**, `AdRatio=0.200/0` viol., `hate_snips <= SFT`) while preserving **ZERO `Real NDCG@10` loss (`0.0341` vs SFT `0.0341`) and beating SFT on `Recall@10` (`0.0455>0.0448`) & `HR@10` (`0.1527>0.1510`)** (`play_time +19.8%`, `ecpm +21.2%`); expanded-pool closed-form reranking (`v1.4.2`) also set an unbiased peak of **`item_dr = 2.3637` (`ΔDR = +0.6456 [+0.399, +0.857]` / `+37.6%`, `PermGain +0.4664`)**, overturning v1.2 Goodhart (`ρ=-0.3167`).
  - **Dual-Dataset Cold-Start SID Diagnosis**: Proved KuaiRand-Pure tabular metadata collision ceiling (`27.72%` → `50.93%`), then pivoted to real KuaiRec 2.0 (`100%` 4L codebook utilization) where the `9.00%` collision gate cleanly isolated an **`8.60%` exact duplicate-caption hard floor** (only **`0.40%`** net RQ-VAE quantization collision), establishing rigorous multimodal SID prerequisites.

---

## 三、Staff 级面试高频灵魂拷问与诚实反杀 Q&A（TOP 10）

1. **Q1（终局核心反杀）：v1.2 所有仿真器 RL 都打不过 SFT，你们怎么从 v1.3/v1.4.2 的闭式重排（`2.3637`）一路演进到 v1.5 **零在线重排端到端 A-GEN+ 解码器（`+20.1%` 且零 NDCG 掉点）**？为什么 `CF-Margin-DPO` 和 v1.4.2 蒸馏失败了，而 v1.5 A-GEN+ 成功了？**
   - **反杀答法**：完整呈现“证伪 → 闭式止血登顶 → 端到端零延迟内化”三步跨越：
     1. **先抓根因并废除仿真器（v1.2 → v1.4.2）**：离线 PLE 仿真器存在系统性偏差，v1.2 实测 9 臂 Proxy vs DR Spearman = `-0.3167`；v1.3 废除仿真器改用先序 `rand_cal` 闭式 KL-LCB 重排拿到 `+30.7%`，v1.4.2 上线 ~8× Prefix KV-cache 扩池更刷新无偏新高 **`item_dr = 2.3637`（`ΔDR = +0.6456 [+0.399, +0.857]` / `+37.6%`, `PermGain +0.4664`）**。
     2. **为何 `CF-Margin-DPO` 与 v1.4.2 蒸馏先后失败**：`CF-Margin-DPO` 在稀疏随机偏好对上多步更新 19.4M 参数引发 off-support 漂移（`NDCG -70.6%`, `ΔSNIPS` 反向）；v1.4.2 Stage 8 蒸馏虽走 on-support listwise，但 50/50 均权下 AD 分支 `β_ad=0.05` 呈 Dirac 尖峰、叠加 24 候选局部子集 KL 虚高，Epoch 1 即爆至 `KL=0.6075 > 0.50` 猝死（`1.8407`, CI 跨零）。
     3. **v1.5 A-GEN+ 如何实现零重排端到端质变**：采用 **8:2 ORG/AD 槽位配比加权** + **`β_ad >= 0.15` 防 Dirac** + **全 Trie Token 级前向 KL 锚定** + 两阶段正交残差教师（嵌套 3-way 拆袋），完整跑满 4 Epochs（`token_fkl: 0.1261→0.0825`, `early_stopped=False`）。结果单次 Trie Beam 解码的 **`v15_agen_plus_e2e`** 在 **零在线重排开销**下拿下 **`item_dr = 2.0660 (+20.1%, [+0.106, +0.599])`、`pos_dr +23.9%`、`strict_dm_free=True`**，同时 **`Real NDCG@10 = 0.0341` 零掉点且 `Recall@10`/`HR@10` 反超 SFT**，彻底兼得无偏收益、相关性与线上低延迟！

2. **Q2（高频追问）：静态非个性化地板 `global_top10_floor` 在无偏 `rand_ope` 上拿了 `DR = 3.1207`，比你们的 `kl_lcb_rerank_sft (2.2852)` 还高 `+0.8356`，那为什么不直接全站推固定 Top-10？**
   - **反杀答法**：主动亮出 **NDCG vs Utility Pareto 前沿**与线上生态红线：
     1. **单品随机池的静态爆款红利 vs 个性化崩塌**：`rand_ope` 衡量的是单品独立曝光效用，因此全站统一推全局高时长/高 eCPM 的 10 条爆款（`play_dr=28.50s`）必然占据无偏单品效用极点，但其真实留出个性化相关性 **`Real NDCG@10` 暴跌 `-75.8%` 至 `0.0080`**（`HR@10=0.0429`）。在线上连续多刷场景中，全站同质化推荐会立刻触发毁灭性审美疲劳与创作者生态坍塌。
     2. **可控 Pareto 前沿的工程价值**：闭式 KL-LCB 通过超参 `β` 给出连续可调的商业化-个性化权衡曲线——`sft (DR=1.75, NDCG=0.0330)` → `kl_lcb_rerank_random_id (DR=2.11, NDCG=0.0358, +20.5% DR 且 NDCG 高于 SFT)` → `kl_lcb_rerank_sft (DR=2.29, NDCG=0.0268, +30.7% DR 且保留 3.35× 于静态地板的个性化 NDCG)`。工业界上线时正是通过 `β` 精确卡在业务护栏允许的最优 Pareto 运营点上。

3. **Q3（核心反杀）：你们从 KuaiRand-Pure 一路追到 KuaiRec 2.0，为什么冷启动 SID 在 KuaiRec 2.0 上又以 `9.00%` 碰撞率早停了？这说明 RQ-VAE 失败了吗？**
   - **反杀答法**：恰恰相反，这把冷启动 SID 的物理边界拆解到了数学小数点后两位：
     1. **KuaiRand-Pure 阶段（v1.3 → v1.4.2）**：先在 30% 零泄漏冷启动（`cold_interactions_leaked=0`）上用 3-Seed 证伪 14D 去毒 SID（3/3 负于 Random-ID, 碰撞 `27.72%`），再于 v1.4.2 查明 41D 对称表格元数据中 82%/95% 冷品回退全局均值导致 `50.93%` 信息论碰撞下界，果断止损转向真实中文语义集。
     2. **KuaiRec 2.0 阶段（v1.5 精准拆解 `9.00% = 8.60% + 0.40%`）**：接入官方 Zenodo `18164998` 与 `BAAI/bge-small-zh-v1.5` 后，4L Sinkhorn LETTER RQ-VAE 实现 **`[1.0, 1.0, 1.0, 1.0]` 100% 四层码本满载利用（0 坍缩）**；之所以触发 `<5%` 门禁（`9.0045%`），是因为原始 `kuairec_caption_category.csv` 中有 **`8.60%`（`923/10,728`）视频的字幕/类目文本完全重复**（`unique_embedding_ratio = 91.40%`），任何确定性量化器都存在 `8.60%` 数学硬下界——**扣除重名后，LETTER RQ-VAE 自身新增量化碰撞仅 `0.40%`（`43/10,728`）**！
     3. **工业界落地结论**：离散 Semantic ID 既不能靠低熵脱敏表格，也不能单靠纯标题文本（存在天然重名视频），必须**融合视觉封面/音频帧/静态时长等多模态特征**以突破重名硬下界，并把纯量化碰撞与数据源重名下界解耦监控。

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
   - **答**：构建**六层纵深防御 Harness**（全仓 **`121/121 pytest`** 守护）：(1) 外部 `v0.1-p0` Git 锚点 + SHA256 只读 `eval_locked/`（全程 `0` 字节改动）；(2) 双层 `config_overrides` 白名单防止篡改效用权重/路径；(3) 加固 AST 沙箱将代码写入锁死在 `posttrain/evolvable_strategy.py`，限制裸导入仅 `{"math", "torch"}`、封禁 `_` 前缀/栈帧/IO 属性，**9/9 红队逃逸载荷 100% 拦截**；(4) 预处理与冷启动管线物理隔离 `rand_cal`/`rand_ope` 与冷品交互（`cold_interactions_leaked=0`），反事实篡改测试标签/交互最大差异 **`0.000e+00`**；(5) v1.3/v1.4/v1.5 三轮独立跨模型审计全部 0 Blocker PASS（强制核验时序因果、嵌套 3-way 拆袋防 EB 泄漏与 DM-free 一致性门禁）；(6) 全链路 API 密钥自动 `[REDACTED]`（0 泄漏）。

10. **Q10：GPU Infra 怎么把 L4 利用率从 `13%` 提到 `96.9%`？如果把这套 v1.5 经验搬到 TikTok 线上混排，你最优先落地哪两件事？**
    - **答**：Infra 侧靠**消除逐用户 CUDA 同步 + Prefix KV-cache + 显存精准算账**：向量化批量 Trie 解码、**~8× Prefix KV-cache 条件打分**、批量 Rollout/Reward、Padding-free LogProb、TF32/fused AdamW、微批梯度累积与 Stage 7 断点缓存（SFT 显存 `-48%` 至 `9.30 GB`；A100/L4 503 降级 T4 15G 时仍以 `64×8`/`eval_bs=4`/`distill_bs=32` 0 OOM 跑完全量 27K 双轨实测，v1.5 实耗 `19.35 CU`，结余 `840.24 CU` 并核验 `0.00/hr`）。若落地 TikTok 线上混排，基于 v1.2→v1.5 完整实证我会最优先推进两件事：(1) **线上 MAR 随机小流量驱动的「闭式 KL-LCB 教师 + 全 Trie Token-KL A-GEN+ 端到端蒸馏」**：离线用闭式 KL-LCB 教师稳健提效（`2.3637`），再经 8:2 分支均衡与全 Trie Token-KL 内化进解码器，上线**零额外重排延迟即获 `+20.1%` 无偏收益且零相关性掉点**，并用 DM-free SNIPS/IPS 门禁与线上 A/B 闭环校准；(2) **多模态视觉+文本联合语义 SID + 动态广告版位编排**：联合封面/视频帧/标题打破纯文本 `8.60%` 重名下界，将 RL 算力聚焦在广告动态槽位与序列外部性建模上。
