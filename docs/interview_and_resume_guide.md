# AutoGenRec-Evo：TikTok「Agentic Rec × Auto Research」简历与面试指南（v2.0 双基准终局旗舰版）

> **叙事基调（Staff 级科研闭环口径）**：绝不把“同源模拟器刷高分”包装成算法突破。本项目最具杀伤力的双基准终极故事线是 **「① 主动证伪（v1.2 揭露仿真器 Goodhart，`ρ = -0.3167`）→ ② 废除有偏仿真器并刷新闭式无偏新高（v1.3 `+30.7%` → v1.4.2 `item_dr = 2.3637`）→ ③ 零在线重排端到端双重突破（v1.5 19.47M A-GEN+ `+20.1%` DR 且 `NDCG@10=0.0341` 零掉点 → **v2.0 4.31M 全库 Soft-AWR 单次前向飙升 `+31.2%` DR (`2.3117`) 且 `DR/SNIPS` 双 95% CI 首次严格 `> 0`**，同步诚实记录 4.31M 容量差 NDCG/hate 边界）→ ④ 双基准冷启动 SID 边界反杀（KuaiRand 诚实负结论 → KuaiRec 2.0 `unique_emb=1.0000` / 碰撞 `0.65%–0.75%` / 3-Seed Cold-30% 击败 Random-ID `+34.0% WR / +39.3% NDCG` 与 Text-kNN `+12.4% / +10.7%`）→ ⑤ 硬核 CUDA Infra（`v1.5.2` 真卡 T4 实证 `34.15×` AMP、`151.38×` GEMM、`37.11×` 显存直降，0 NaN / 0 OOM）」**。

---

## 一、核心科研发现与工程实证复盘（100% 原始 JSON 核验，`eval_locked/` 零改动，`135/135 pytest`）

### 1.1 终局第一卖点：`v1.2 → v2.0` 从证伪 Goodhart 到零在线重排端到端 `+20.1% → +31.2%` 双重突破（`27,076` 全量用户 × `593,030` `rand_ope` 行）
1. **第一幕 — 发现问题（v1.2 强证实 Goodhart 代理过优化）**：在 KuaiRand-Pure 稀缺的均匀随机曝光子集 `rand_ope`（`593,030` 行）上构建只读独立 `eval_ope/`，实测全 9 臂 Proxy vs 无偏 DR/SNIPS Spearman = **`-0.3167`**、Proxy vs Real `NDCG@10` = **`-0.3833`**；单模拟器无约束 GRPO 将代理效用推高 `3.33×`（`9.97 → 33.21`），却让真实无偏 `item_snips` 显著暴跌 **`-0.3742 [-0.700, -0.095]`**、真实 `NDCG@10` 崩跌 **`-60.9%`**；即便引入 K=5 悲观集成 `lcb_beta1.0`（相对同集成均值显著提升 **`ΔDR +0.1434 [+0.003, +0.286]`**）与等预算 35 布局 `learned_dynamic_slot`（**`ΔDR +0.2417 [+0.020, +0.499]`**），所有离线仿真器 RL 臂的绝对无偏效用（`1.24~1.59`）仍全部弱于纯 `sft`（`1.6965`）。
2. **第二幕 — 彻底废除有偏仿真器，闭式 KL-LCB 重排拿下 `+30.7%` 显著无偏收益（v1.3 主战 A 大胜）**：先经 Gate 0 0-GPU 审计定位 v1.2 SFT 低 ESS（`582` vs 均匀期望 `782`）源于随机池非均匀曝光、`3.47%` 后半窗零曝光流失与热门欠曝光（`duplicate_item_slots=0`），并升级 **5-Fold OOF-EB Bagged HistGBDT DM**；随后彻底移除仿真器（`proxy_simulator_used=False`, `rand_ope_touched=False`），仅用先序无偏校准池 `rand_cal`（`593,029` 行，`train_strictly_before_eval=True`, 时间重叠 `0.0`）拟合 K=5 悲观效用下界并求解 KL 约束闭式解 `log π*(a|x) ∝ log π0(a|x) + (1/β)·LCB(x,a)`：
   - **严格因果单折（`primary_causal_result`）双杀强基线**：**`kl_lcb_rerank_sft`** 录得 `item_dr = 2.2852 [2.025, 2.537]`、`item_snips = 2.5867 [2.269, 2.930]`，显著击败 **`sft`**（**`ΔDR = +0.5363 [+0.320, +0.784]` / `+30.7%`**, `ΔSNIPS = +0.5802`, `ΔIPS = +0.4210`, **`strict_dm_free_gain_passed = True`**）与零碰撞 **`random_id_ablation`**（**`ΔDR = +0.4228 [+0.088, +0.748]` / `+22.7%`**, `ΔSNIPS = +0.4167`, **`strict_dm_free_gain_passed = True`**）；且真实子指标全线同向正增长（DR `click` `0.3744→0.3965`、DR `play_time_item` **`15.47s→20.71s (+33.9%)`**、DR `ecpm` `2.54→2.81`）。叠加到 Random-ID 底座（`kl_lcb_rerank_random_id`）同样显著超越双基线（`ΔDR +0.3578` vs SFT / `+0.2444` vs RID, `strict_dm_free=True`），证明机制表征无关。
   - **严格因果用户互斥 2-Fold Cross-Fit 独立复验**：仅在 `ts > train_max_ts` 的 `rand_ope` 上将用户严格互斥对半切分（`12,995` vs `12,995`, **`user_overlap_count = 0`**），`kl_lcb_rerank_sft` 稳定复现正增益（`ESS=569`, `item_dr = 2.0274 [1.807, 2.252]`, `item_snips = 2.3039 [2.013, 2.577]`）。
   - **NDCG vs Utility Pareto 前沿与 `v1.4.2` 扩池闭式无偏新高（`2.3637`）**：静态非个性化地板 `global_top10_floor` 虽具 `DR=3.1207`，但个性化 `NDCG@10` 崩塌至 `0.0080`（`-75.8%`）；KL-LCB 重排在 `sft` 与静态地板间形成可控 Pareto 前沿。`v1.4.1–v1.4.2` 上线 **~8× Prefix KV-cache 条件打分**与扩池流水线后，闭式重排 `v13_item_only_kl_lcb` 刷新全项目无偏新高 **`item_dr = 2.3637 [2.105, 2.660]`**（**`ΔDR = +0.6456 [+0.399, +0.857]` / `+37.6%`**, `item_snips = 2.6775`, `pos_dr = 2.3204`, `PermGain = +0.4664 [+0.217, +0.711]`, `strict_dm_free=True`）；同时诚实诊断离线梯度对齐 `CF-Margin-DPO`（`ΔDR=+0.0589` NS, `NDCG -70.6%`）与 `v1.4.2` 单 Epoch KL 早停蒸馏（`1.8407`, CI 跨零）失效根因。
3. **第三幕（终极简历亮点！）— 零在线重排端到端双重突破：v1.5 A-GEN+ 零掉点 `+20.1%` → v2.0 全库 Soft-AWR `+31.2%` 且 `DR/SNIPS` 双 CI `> 0`**：
   - **v1.5 A-GEN+（`19.47M`，零掉点无偏标杆）**：以两阶段正交残差教师 + **8:2 ORG/AD 分支权重 + 全 Trie Token 级前向 KL 锚定**跑满 4 Epochs（`early_stopped=False`），单次 Trie Beam 解码拿下 **`item_dr = 2.0660 (+20.1%, [+0.106, +0.599])`、`pos_dr +23.9%`、`strict_dm_free=True`**，同时 **`Real NDCG@10 = 0.0341` 严格零掉点且 `Recall@10` (`0.0455>0.0448`)、`HR@10` (`0.1527>0.1510`) 双反超 SFT**、`hate_snips <= SFT`。
   - **v2.0 全库 Soft-AWR（`4.31M` 轻量单次前向，端到端效用新纪录 `+31.2%`）**：基于 P0 因果滚动去偏 SFT（`strict_lt_violations=0`）+ P1 Hybrid Dense-SID 混合头（相对 P0 全线正向且 **`PermGain=+0.3180 [+0.090, +0.519]` 登顶全 5 臂**）+ P2 全库 Soft-AWR/DR 对齐（神经残差 Critic 5-Fold OOF `ΔR²=+0.01694`, `98.7%` 正交用户方差, `Δτ=+0.0120`），**完全无在线重排**即实现 **`item_dr = 2.3117 [2.070, 2.601]`（`ΔDR = +0.5496 [+0.234, +0.893]` / `+31.2%`）**、**`item_snips = 2.5600`（`+25.4%`, 无模型 SNIPS 95% CI `[+0.105, +0.942]` 首次严格 `> 0`！）**、`pos_dr = 2.2463 (+32.8%)`、`strict_dm_free = True`，DR 播放时长 `+29.2%`、广告 eCPM **`+50.1%`**。
   - **诚实边界披露（Staff 级审慎）**：v2.0 当前 `4.31M`（3L `d=256`, 6 ep）容量仅为 19.46M 基线（8L `d=384`, 12 ep）的 `22.1%`，测试集 `NDCG@10`（`0.0312` vs `0.0359`，虽在 v2.0 内部 `0.0282→0.0301→0.0312` 单调递增）偏低且触发 Pareto 退化至 `gamma=0.0`，伴随 `PermGain` 回落至 `+0.1388`、`hate_snips` 偏高（`0.00333 vs 0.00188`）；`v2.1` 对齐 19M/12ep 底座并加 `hate` 约束即可同时解锁 `gamma > 0` 个性化与无损相关性。
4. **第四幕（双基准闭环王牌！）— KuaiRand-Pure 诚实负结论边界诊断 → 转战 KuaiRec 2.0 3-Seed Cold-30% 全面击败 Random-ID 与 Text-kNN（v1.3 → v1.5.1）**：
   - **先证伪低熵表格边界（v1.3 → v1.5.0）**：在 KuaiRand-Pure 30% 零泄漏冷启动上先用 3-Seed 诚实证伪脱敏 14D SID（3/3 负于 Random-ID, `ΔDR=-0.2906±0.2358`, 碰撞 `27.72%`），再于 v1.4.2 证明 41D 对称表格元数据存在 `50.93%` 信息论碰撞下界并果断转战真实 **KuaiRec 2.0**（官方 Zenodo `18164998`, `1,411×3,327` **`99.62%` 全观测稠密矩阵**，零 OPE 方差）；v1.5.0 首次实测即精准剥离纯中文文本 `8.60%` 原始重名硬下界（RQ-VAE 净碰撞仅 `0.40%`）。
   - **融合静态元数据打破碰撞下界、3-Seed 全面胜出（v1.5.1）**：在冻结 `BAAI/bge-small-zh-v1.5`（`text_cosine_share=96.15%`）上融合 12 列零交互静态物品元数据（`meta_weight=0.20`, `interaction_data_touched=False`），将 `unique_emb` 从 `0.9140` 推至 **`1.0000`（`10,728/10,728`）**，4L Sinkhorn LETTER RQ-VAE 3/3 保持 **`100%` 四层码本满载利用**，原始碰撞率骤降 `12.8×` 至 **`0.65%–0.75%`**（`cold_leaked=0`, `small_overlap=0`, 双臂对称启用 `Trie renorm=True`）。在 `seeds=[42, 1024, 2025]`（`N=1,411` 用户，仅耗 `~0.40 CU`）上，**`text_semantic_4l_sid` 实现 3/3 全显著横扫**：
     - **Cold-30%（`998` 严格零样本冷品）**：`WatchRatio@10 = 1.1332 ± 0.0750`、`Graded NDCG@10 = 0.3178 ± 0.0141`，**3/3 显著击败 `random_id_ablation`（`+0.2876 / +34.0% WR`、`+0.0896 / +39.3% NDCG`）**、**强语义近邻 `text_knn`（`+0.1248 / +12.4% WR`、`+0.0307 / +10.7% NDCG`）** 与 `uniform_random`（`+29.1% / +32.7%`）；
     - **Warm-70%（`2,329` 热品）与 Full Small (`3,327`)**：同样 3/3 显著全胜 `random_id_ablation`（Warm `+32.3% WR / +38.3% NDCG`）与 `text_knn`（Warm `+21.5% / +18.2%`），完整实证了「高熵多模态语义 + 低碰撞层级码本 + 序列协同泛化」产生冷启动净收益的充要条件！

### 1.2 第二卖点：生产级防泄漏 / 跨模型审计 / 真卡 CUDA `34×–151×` GPU Infra 工程底座（硬核可复现）
- **六层零作弊 Harness**：外部 `v0.1-p0` Git 锚点 + SHA256 只读 `eval_locked/`（全程 `0` 字节改动）+ 双层 `config_overrides` 白名单 + 加固 AST 安全沙箱（**9/9 红队逃逸拦截**）+ 反事实测试标签/交互篡改零泄漏（`0.000e+00`）+ 四轮独立跨模型审计全部 0 Blocker PASS（v1.3/v1.4/v1.5/v2.0，`0` 密钥泄漏、**`135/135 pytest` 全绿**）。
- **真卡 CUDA `34×–151×` 无损加速与算力 ROI 纪律（`v1.5.2-infra-fast` + `v2.0`）**：在 Tesla T4 (`sm_75`) 真卡实测激活原生 FP16 Tensor Core + `GradScaler` + `forward_split_prefix` + GEMM 向量化布局：**D1 A-GEN+ AMP 加速 `34.15×`**（`30.17s→0.883s`）、**D2 GEMM `fatigue_aware` 加速 `151.38×`**（`0.4526s→0.0030s`）、**D3 `forward_split_prefix` 峰值显存直降 `37.11×`**（`4,508.7→121.5 MB`, `max_diff=0.00194`）、融合 Prefill+Beam-128 **`7.34×`**（`4.91×` 省显存）、v2.0 流式分块压降 CPU RAM **`~50×`**（`43.6→0.723 GiB`）；全量 27K 5 臂实测仅耗 `51m 20s` / **`4.69 CU`**（`0 NaN / 0 OOM`，账户结余 **`832.90 CU`**, `0.00/hr`）。
- **可站住的离线优化与缩放规律**：v0.6 `item_level + fatigue_aware` 3-Seed 配对相对 `slate_level` 代理效用 `+1.70 ± 0.57`（`3/3` 全胜）；v1.0 Pillar D 12 模型 SFT **Loss 幂律 $R^2 = 0.9872$**、冷启动 `NDCG@10 +231%`（同时发现纯 SFT Loss 与 Proxy 效用解耦）。

### 1.3 主动降级为「工程 / 显存 / 延迟附注」的历史项（严禁夸大为算法主涨幅）
按 Claude Opus 5.5 审计结论，以下历史数字在简历与面试中**只作为工程/显存/延迟验证或优化器验证附注，绝不宣称为真实推荐算法涨幅**：
- **`v1.1` 四臂工业界 Trick（`seed=42`, `2,000` 用户）**：Pack 2（`+0.1644`）与 Arm D（`+0.033`）属单 seed 噪声区间（同期 3-seed std `= 0.438`）；**真正可讲的工程收益**是 `bs=128×4` 将 SFT 峰值显存压降 **`-48.0%`**（`17.88 → 9.30 GB`）、D2Q+COPR Verifier `best_val_loss -4.7%`；而分群 PCOC `1.000±0.0006` 属同集比例缩放恒等式、v1.1 PID 约束未激活（`final_hate_lambda=0.0`，直到 v1.2 `learned_dynamic_slot` 才真正激活至 `9.7144`）。
- **`v1.1` `Dynamic-N` 延迟 `-20.1%`（`130.04` vs `162.78 ms/u`）**：实测早停率 **`0.0%`**（`avg_N=32.00`，因头部集中导致 `tail_count=0 < min_tail_quota`），该 `-20.1%` 提速源于分阶段 KV-cache 复用与批调度代码路径优化，**非早停算法收益**。
- **同源模拟器高分与 Blind Judge B `ρ=1.0`**：v0.6~v1.1 的代理高分（`32.07`、`32.47 > Oracle-1`）、Blind Judge B（与 simulator 共享 `train+rand_cal` 与效用公式，仅防单 checkpoint 对抗权重、不防世界模型偏差）、Pillar C 5-Turn `LTV +52.84%`（含手写广告衰减与去重杠杆，`Heuristic_Ad_Decay` 已覆盖 ~50% 增益）及 Track 2 真 Gemini `1/64` 次 4-Hook KEEP，均应如实定位为 **受控模拟器优化能力与 Harness 闭环验证**，并顺势引出 v1.2 无偏 `rand_ope` OPE 的证伪与升级。

---

## 二、简历 STAR 写法模板（中英双版，v2.0 双基准终局旗舰口径）

### 中文版（投递字节跳动 / TikTok 搜广推算法实习）
**AutoGenRec-Evo v2.0：面向短视频与广告混排的无仿真器端到端对齐、双基准冷启动语义 ID 与 `34×–151×` CUDA 推理系统**
- **Situation & Task**：针对短视频推荐+广告混排中离线仿真器 **Goodhart 代理过优化**、在线重排延迟与相关性折损、冷启动 Semantic ID 边界不清及长上下文生成式推理显存爆炸等痛点，在真实 **KuaiRand-Pure**（`27,076` 用户、`59.3` 万行 `rand_cal` + `59.3` 万行 `rand_ope` 均匀随机日志）与 **KuaiRec 2.0**（`99.62%` 全观测稠密矩阵 + 真实中文字幕）上构建全链路平台。
- **Action**：
  1. **证伪 Goodhart（v1.2）→ 闭式无偏新高（v1.4.2）→ 零重排端到端双重突破（v1.5 A-GEN+ → v2.0 全库 Soft-AWR）**：在只读 `eval_ope/` 建成 IPS/SNIPS/pos-DR + **5-Fold OOF-EB HistGBDT DR** 与 `strict_dm_free_gain_passed` 门禁；废除有偏仿真器后，先以 8:2 全 Trie Token-KL A-GEN+ 内化无偏收益（v1.5），再于 v2.0 构建 **P0 因果滚动去偏 SFT (`strict_lt_violations=0`) + P1 Hybrid Dense-SID 混合头 + P2 全库 Soft-AWR/DR 单次前向对齐**。
  2. **双基准冷启动 SID 边界证伪与 KuaiRec 2.0 融合破局（v1.3→v1.5.1）**：证伪 KuaiRand-Pure 低熵表格碰撞下界（`27.7%→50.9%`）后转战 **KuaiRec 2.0**，融合冻结 `BAAI/bge-small-zh-v1.5` 与 12 列零交互静态物品元数据（`meta_weight=0.20`, `interaction_data_touched=False`）驱动 4L Sinkhorn LETTER RQ-VAE，在 `99.62%` 全观测矩阵上完成 3-Seed（`42/1024/2025`）零 OPE 方差评测。
  3. **真卡 CUDA `34×–151×` 无损加速与六层零作弊 Harness**：落地 `v1.5.2` Phase 1 无损优化（T4 FP16 AMP + `GradScaler`、`forward_split_prefix`、融合 Prefill+Beam-128、GEMM 布局与流式分块）；以 `v0.1-p0` Git 锚点 + 只读 `eval_locked/`（`0` 改动）+ 9/9 逃逸拦截 AST 沙箱 + 四轮跨模型独立审计 0 Blocker PASS（**`135/135 pytest`**）严守零泄漏。
- **Result**（KuaiRand-Pure `27,076` 全量用户 + KuaiRec 2.0 3-Seed + Tesla T4 真卡实测，`eval_locked/` 零改动）：
  - **王牌成果 1 — 零在线重排端到端 `+20.1% → +31.2%` 无偏突破（KuaiRand-Pure）**：v1.5 `19.47M` A-GEN+ 零在线重排实现 **`+20.1%` 无偏 DR (`2.0660`) 且 `Real NDCG@10=0.0341` 严格零掉点**、`Recall/HR` 反超 SFT；v2.0 `4.31M` 单次前向全库 Soft-AWR 进一步将零重排端到端推升至 **`item_dr = 2.3117`（`ΔDR +0.5496 [+0.234, +0.893]` / `+31.2%`）、`item_snips = 2.5600`（`+25.4%`, 双 95% CI 首次严格 `>0`）、`pos_dr +32.8%`、`strict_dm_free=True`**（播放时长 `+29.2%`、eCPM `+50.1%`），并诚实归因 4.31M 容量差导致的 NDCG/hate 边界；配套闭式重排在 v1.4.2 亦达 `2.3637 (+37.6%)`。
  - **王牌成果 2 — KuaiRec 2.0 3-Seed Cold-30% 全面胜出 & 真卡 CUDA `34×–151×` 工程硬核**：KuaiRec 2.0 嵌入唯一率达 **`1.0000`**、碰撞压至 **`0.65%–0.75%`**（`cold_leaked=0`, `small_overlap=0`），**Cold-30%** 3/3 显著击败 **Random-ID (`+34.0% WR / +39.3% NDCG`)** 与 **Text-kNN (`+12.4% / +10.7%`)**；真卡 Tesla T4 实测 **`34.15×` A-GEN+ AMP 提速、`151.38×` GEMM 提速、`37.11×` 显存直降（`4,508.7→121.5 MB`）、`7.34×` 融合 Beam-128**（`0 NaN / 0 OOM`，v2.0 全量 27K 仅 `4.69 CU`）。

### English Version (TikTok — Agentic Rec × Auto Research Intern)
**AutoGenRec-Evo v2.0: Zero-Reranker End-to-End Unbiased Generative Alignment, Dual-Benchmark Cold-Start SID & `34×–151×` CUDA Inference System**
- **S/T**: Tackled simulator Goodhart over-optimization, online reranking latency/relevance trade-offs, cold-start Semantic-ID boundaries, and generative decoding VRAM bottlenecks on real **KuaiRand-Pure** (`27,076` users, `593K` `rand_cal` + `593K` `rand_ope`) and **KuaiRec 2.0** (`99.62%` dense matrix + Chinese captions).
- **Action**:
  1. **Falsified Goodhart (v1.2) → Zero-Reranker End-to-End Breakthroughs (v1.5 A-GEN+ → v2.0 Full-Catalog Soft-AWR)**: Built read-only `eval_ope/` (IPS/SNIPS/pos-DR/5-Fold HistGBDT DR + `strict_dm_free_gain_passed`). Abolished biased simulators; distilled unbiased utility via 8:2 full-Trie Token-KL A-GEN+ (v1.5), then built v2.0 **causal rolling debiased SFT (`strict_lt_violations=0`) + Hybrid Dense-SID head + full-catalog single-pass Soft-AWR/DR alignment**.
  2. **Dual-Benchmark Cold-Start SID Turnaround (v1.3→v1.5.1)**: Falsified KuaiRand-Pure tabular SID (`27.7%→50.9%` collision), pivoted to **KuaiRec 2.0**, and fused frozen `BAAI/bge-small-zh-v1.5` with 12 zero-interaction static attributes (`meta_weight=0.20`, `cold_leaked=0`) into 4L Sinkhorn LETTER RQ-VAE across 3 seeds (`42/1024/2025`).
  3. **Real-GPU `34×–151×` CUDA Speedups & Zero-Leakage Harness**: Shipped `v1.5.2` lossless T4 FP16 AMP + `GradScaler`, `forward_split_prefix`, fused Prefill+Beam-128, GEMM layout, and streaming chunked Pareto (`43.6→0.723 GiB` RAM); enforced `v0.1-p0` Git anchor, read-only `eval_locked/` (0 diff), 9/9 AST sandbox, and 4 cross-model audits (**`135/135 pytest`**).
- **Result** (Real KuaiRand-Pure `N=27,076` + KuaiRec 2.0 3-Seed + Tesla T4 CUDA, 0 edits to `eval_locked/`):
  - **Flagship 1 — Zero-Reranker End-to-End `+20.1% → +31.2%` Unbiased DR**: v1.5 `19.47M` A-GEN+ achieved **`+20.1%` DR (`2.0660`) with ZERO `Real NDCG@10` drop (`0.0341`)** and beat SFT on `Recall/HR`; v2.0 `4.31M` single-pass Soft-AWR surged to **`item_dr = 2.3117` (`+31.2%`, `[+0.234, +0.893]`), `item_snips = 2.5600` (`+25.4%`, first zero-rerank arm with BOTH DR & SNIPS 95% CIs > 0), `strict_dm_free=True`** (`play_time +29.2%`, `ecpm +50.1%`), honestly documenting the 4.31M vs 19.46M capacity NDCG/hate boundary.
  - **Flagship 2 — KuaiRec 2.0 3-Seed Cold-30% Sweep & `34×–151×` CUDA Infra**: Achieved `unique_emb=1.0000` and `0.65%–0.75%` collision (`100%` codebook utilization), beating **Random-ID (`+34.0% WR / +39.3% NDCG`, 3/3 sig)** and **Text-kNN (`+12.4% / +10.7%`, 3/3 sig)** on Cold-30%. Real Tesla T4 CUDA benchmarks verified **`34.15×` A-GEN+ AMP speedup, `151.38×` GEMM speedup, `37.11×` VRAM cut (`4,508.7→121.5 MB`), and `7.34×` fused Beam-128** (`0 NaN / 0 OOM`, full 27K v2.0 in `4.69 CU`).

---

## 三、Staff 级面试高频灵魂拷问与诚实反杀 Q&A（TOP 10）

1. **Q1（终局核心反杀）：v1.2 所有仿真器 RL 都打不过 SFT，你们怎么从闭式重排（`2.3637`）一路演进到 v1.5 零重排 A-GEN+（`+20.1%` 且零 NDCG 掉点）再到 v2.0 全库 Soft-AWR（`+31.2%`, `2.3117`）？为什么 v2.0 `NDCG` 略低基线？**
   - **反杀答法**：完整呈现“证伪 → 闭式登顶 → 双范式零重排端到端突破 → 诚实容量归因”四步：
     1. **证伪与闭式登顶（v1.2 → v1.4.2）**：v1.2 实证 9 臂 Proxy vs DR `ρ=-0.3167` 后废除仿真器，v1.3→v1.4.2 用先序 `rand_cal` 闭式 KL-LCB 刷新无偏新高 **`item_dr = 2.3637`（`+37.6%`, `PermGain +0.4664`）**，同时诊断离线 `CF-Margin-DPO` 与 v1.4.2 Ep1 KL 爆炸（`0.6075>0.50`）失效根因。
     2. **双范式零重排端到端突破（v1.5 → v2.0）**：v1.5 19.47M `v15_agen_plus_e2e` 靠 8:2 权重 + 全 Trie Token-KL 跑满 4 Ep，拿下 **`+20.1%` 无偏 DR (`2.0660`) 且 `Real NDCG@10=0.0341` 零掉点**；v2.0 进一步用 4.31M `P0+P1+P2` 单次前向全库 Soft-AWR 将零重排端到端推上 **`item_dr = 2.3117 (+31.2%)`、`item_snips = 2.5600 (+25.4%, DR/SNIPS 双 CI 首次严格 >0)`、`strict_dm_free=True`**（播放时长 `+29.2%`、eCPM `+50.1%`）。
     3. **诚实归因 v2.0 容量边界**：v2.0 当前 `4.31M` (3L `d=256`, 6 ep) 参数量仅 19.46M 基线（8L `d=384`, 12 ep）的 `22.1%`，导致测试 `NDCG@10`（`0.0312` vs `0.0359`，但内部逐阶段递增 `0.0282→0.0301→0.0312`）偏低并使 Pareto 退化至 `gamma=0.0`（`PermGain` 回落、`hate_snips` 抬升）；对齐 19M/12ep 底座即可激活已过 OOF 门禁（`ΔR²=+0.0169, Δτ=+0.0120`）的 `gamma>0` 神经残差！

2. **Q2（高频追问）：静态非个性化地板 `global_top10_floor` 在无偏 `rand_ope` 上拿了 `DR = 3.1207`，比你们的 `kl_lcb_rerank_sft (2.2852)` 还高 `+0.8356`，那为什么不直接全站推固定 Top-10？**
   - **反杀答法**：主动亮出 **NDCG vs Utility Pareto 前沿**与线上生态红线：
     1. **单品随机池的静态爆款红利 vs 个性化崩塌**：`rand_ope` 衡量的是单品独立曝光效用，因此全站统一推全局高时长/高 eCPM 的 10 条爆款（`play_dr=28.50s`）必然占据无偏单品效用极点，但其真实留出个性化相关性 **`Real NDCG@10` 暴跌 `-75.8%` 至 `0.0080`**（`HR@10=0.0429`）。在线上连续多刷场景中，全站同质化推荐会立刻触发毁灭性审美疲劳与创作者生态坍塌。
     2. **可控 Pareto 前沿的工程价值**：闭式 KL-LCB 通过超参 `β` 给出连续可调的商业化-个性化权衡曲线——`sft (DR=1.75, NDCG=0.0330)` → `kl_lcb_rerank_random_id (DR=2.11, NDCG=0.0358, +20.5% DR 且 NDCG 高于 SFT)` → `kl_lcb_rerank_sft (DR=2.29, NDCG=0.0268, +30.7% DR 且保留 3.35× 于静态地板的个性化 NDCG)`。工业界上线时正是通过 `β` 精确卡在业务护栏允许的最优 Pareto 运营点上。

3. **Q3（核心反杀 — 双基准冷启动 SID 完胜闭环）：为什么 Semantic ID 在 KuaiRand-Pure 冷启动输给 Random-ID，转战 KuaiRec 2.0 却 3-Seed 全面击败 Random-ID（`+34.0% WR / +39.3% NDCG`）和 Text-kNN（`+12.4% / +10.7%`）？**
   - **反杀答法**：用「边界诊断 → 数学拆解 → 精准修复 → 3-Seed 实证」四步讲透 Semantic ID 的真实生效条件：
     1. **KuaiRand-Pure 诚实证伪低熵边界（v1.3 → v1.4.2）**：KuaiRand-Pure 全脱敏、无标题/视觉特征，30% 零泄漏冷启动（`cold_leaked=0`）14D 去毒 SID 碰撞高达 `27.72%`、3/3 负于 Random-ID；v1.4.2 补齐 41D 对称表格后仍因 82%/95% 冷品作者/音乐缺省导致 `50.93%` 信息论碰撞下界。我们果断止损，不做无效调参。
     2. **KuaiRec 2.0 拆解 `9.00% = 8.60% + 0.40%` 并一击破局（v1.5.0 → v1.5.1）**：迁至真实中文字幕 + `99.62%` 全观测稠密矩阵的 KuaiRec 2.0 后，v1.5.0 发现纯 `bge-small-zh-v1.5` 嵌入唯一率仅 `91.40%`（原始字幕有 `8.60%` 重名视频，RQ-VAE 净碰撞仅 `0.40%`）。v1.5.1 融合 12 列零交互静态物品属性（`meta_weight=0.20`, `text_cosine_share=96.15%`, `interaction_data_touched=False`），立刻把 **`unique_emb` 推至 `1.0000`**、4L 碰撞率从 `9.00%` 骤降 `12.8×` 至 **`0.65%–0.75%`**（4L 码本 `100%` 满载）。
     3. **零 OPE 方差 3-Seed 全面胜出（且赢过强语义基线 Text-kNN）**：在 `99.62%` 全观测 `small_matrix`（`N=1,411` 用户, `cold_leaked=0`, `small_overlap=0`, 对称 `Trie renorm=True`）上，`text_semantic_4l_sid` 在 **Cold-30%**（`1.1332±0.0750` WR / `0.3178±0.0141` NDCG）**3/3 显著击败 Random-ID（`+34.0% WR / +39.3% NDCG`）与共享同款中文向量的 Text-kNN（`+12.4% / +10.7%`）**，并在 **Warm-70%** 同步 3/3 全胜（`+32.3% / +38.3%` vs RID），证明了自回归层级语义树不仅能做零样本语义泛化，更能学出超越纯向量近邻的高阶序列协同偏好！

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
   - **答**：构建**六层纵深防御 Harness**（全仓 **`135/135 pytest`** 守护）：(1) 外部 `v0.1-p0` Git 锚点 + SHA256 只读 `eval_locked/`（全程 `0` 字节改动）；(2) 双层 `config_overrides` 白名单防止篡改效用权重/路径；(3) 加固 AST 沙箱将代码写入锁死在 `posttrain/evolvable_strategy.py`，限制裸导入仅 `{"math", "torch"}`、封禁 `_` 前缀/栈帧/IO 属性，**9/9 红队逃逸载荷 100% 拦截**；(4) 预处理、冷启动与滚动上下文管线物理隔离 `rand_cal`/`rand_ope` 与未来事件（`strict_lt_violations=0`, `cold_interactions_leaked=0`, `small_matrix_pair_overlap=0`），反事实篡改测试标签/交互最大差异 **`0.000e+00`**；(5) v1.3/v1.4/v1.5/v2.0 四轮独立跨模型审计全部 0 Blocker PASS（强制核验毫秒时间戳、时序因果、嵌套 3-way 拆袋与 DM-free 门禁）；(6) 全链路 API 密钥自动 `[REDACTED]`（0 泄漏）。

10. **Q10：GPU Infra 怎么把训练推理提速 `34×–151×`、显存压降 `37×`？如果把这套 v2.0 双基准经验搬到 TikTok 线上混排，你最优先落地哪两件事？**
    - **答**：Infra 侧靠**消除逐用户同步 + Split-Prefix KV 复用 + CUDA FP16 Tensor Core + 流式分块**：`v1.5.2-infra-fast` 在 Tesla T4 (`sm_75`) 真卡实证 **D1 A-GEN+ AMP `34.15×`**（`30.17s→0.883s`）、**D2 GEMM `fatigue_aware` `151.38×`**（`0.4526s→0.0030s`）、**D3 `forward_split_prefix` 峰值显存直降 `37.11×`**（`4,508.7→121.5 MB`, `max_diff=0.00194`）、融合 Prefill+Beam-128 **`7.34×`**（`4.91×` 省显存），叠加 v2.0 流式分块压 CPU RAM **`~50×`**（`43.6→0.723 GiB`），使全量 27K 5 臂仅耗 `51m 20s` / **`4.69 CU`**（`0 NaN / 0 OOM`，结余 `832.90 CU`, `0.00/hr`）。若落地 TikTok 线上混排，最优先推进：(1) **线上 MAR 随机小流量驱动的零重排端到端对齐（全 Trie Token-KL A-GEN+ / 全库 Soft-AWR）**：零额外线上重排延迟即获 `+20.1%`（零 NDCG 掉点）至 `+31.2%`（DR/SNIPS 双 CI `>0`）无偏收益；(2) **多模态语义+静态属性联合 SID + 动态广告版位编排**：打破重名下界（`unique_emb=1.0000`, 碰撞 `0.65%–0.75%`）在冷启动全面击败 Random-ID (`+34% WR / +39.3% NDCG`) 与 Text-kNN (`+12.4% / +10.7%`)，再叠加广告动态槽位与序列外部性优化。
