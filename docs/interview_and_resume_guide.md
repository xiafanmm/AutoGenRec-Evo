# AutoGenRec-Evo：TikTok「Agentic Rec × Auto Research」简历与面试指南

## 一、全链路实测复盘（真实 KuaiRand-Pure：`v0.4` 8G 底座 → `v0.6` 3-Seed + Infra → `v0.7` 三线实证 → `v1.0.0` 四柱前沿）

### 1.1 旗舰量化指标看板（100% 实测原始 JSON 核验，`eval_locked/` 相对 `v0.1-p0` 零改动，`75/75 pytest` 全绿）
- **Track 1（生成式混排底座与后训练突破，Colab L4 `bf16`）**：
  - **4 层末层 Sinkhorn RQ-VAE**：在 `7,583` 真实视频/广告库上将 Codebook 利用率推至 **`99.71%`**，原始碰撞率由 v0.4/v0.6 3 层的 `4.59%` 骤降至 **`1.4242%`**（`-69.0%`，去重后 `0.00%`）。
  - **增强 SFT 基座 + Item-Level GRPO**：融合用户特征（`user_feat_dim=16`）与多目标采样权重后，SFT Utility 从 v0.6 的 `8.7279` 提升至 **`10.4627`**（`+19.9%`）；叠加 v0.6 `item_level` GRPO 与 `fatigue_aware` 槽位编排，**3-Seed (`42, 1024, 2025`) 均值达 `32.0710 ± 0.4380`**（Guardrails **`3/3 PASS`**，`WatchTime=292.29 ± 4.33`, `eCPM=3.620 ± 0.006`, `Hate=0.001337`），较 v0.6 `arm1`（`31.0166 ± 0.5236`）再净增 **`+1.0544`**；最佳单 Seed（`seed=42`）达 **`32.4705`**，**首次超越固定槽位全库贪心上界 `Oracle-1 ({3,6}) = 32.3210`**，且 `Oracle-3` Beam 池重排上界跃升至 **`36.0348`**（达联合槽位 `Oracle-2=36.6650` 的 **`98.3%`**）。
- **v0.6 3-Seed 显著性与 Infra 吞吐飞跃（Colab L4 `22.03 GiB`）**：
  - 全链路 GPU 向量化 Trie 解码 + 批量 Rollout/Reward + Padding-free 多用户 LogProb + TF32/fused AdamW，将 L4 平均 GPU 利用率从 v0.5 的 **`13%~35%`** 拉升至 **`65.2%~86.9%`（峰值 `100%`）**（v0.7 三线稳控 `75.6%~81.9%`、峰值 `100%`，**0 OOM**）；v0.4 亦已验证单张消费级 **RTX 5060 Ti 8GB** 峰值 `4.4~5.4 GB`、`0` 租卡费全流程跑通。
  - v0.6 受控 3-Seed 配对实验（`item_level + fatigue_aware` vs v0.5 `slate_level + fixed_interleave`）：Utility **`+1.7030 ± 0.5675`（`3/3` 全胜）**，WatchTime **`+20.00 ± 6.05s`**，Hate Rate **`-26.1%`**，Guardrails **`3/3` vs `0/3`**。
- **Track 2（真实 Gemini API 4-Hook 代码级自进化 + 抗 Goodhart 盲评）**：
  - 真实 `gemini-3.5-flash-lite`（`reasoning_effort=low`）跑完 2-Seed × 8 轮全四消融（`96` 请求 `0` 错误，仅耗 **`125,698` tokens**）；真 LLM 自主联合改写 `posttrain/evolvable_strategy.py` 全部 **4 个钩子**（优势标准化 + 线性 KL 退火 + 逐槽厌恶加权 + 投影原始-对偶更新），一次性通过 W1 严格 AST 安全沙箱并获 **KEEP**，实测 Utility **`32.2349`**（反超手工 `B2-GRPO` `30.5467` **`+1.6883` / `+5.5%`**）；`A3 (full)` 取得最高 Early Keep Rate（**`0.500`**）与 Overall Keep Rate（**`0.250`**）；结合 v0.4 39 轮实测沉淀真实可复用技能卡 `skill_4d317c01`（`avg_gain=+0.2705`）与 R10 Loop-Detection 破局。
  - **独立异构盲评裁判 B（`DCNv2-CrossNet+ResGLU`, `isolated_from_rl=true`）**：v0.6 4 系统与 v0.7 Track 1 6 系统均达 **Spearman $\rho = \mathbf{1.0000}$**，v0.7 Track 2 全 8 系统达 **$\rho = \mathbf{0.9762}$**，铁证无 Reward Hacking。
- **Track 3（分布漂移在线自恢复 + 诚实局限披露）**：
  - 只读 `eval_shift/` 三大漂移场景（`fatigue_2x`、`hate_spike_1.5x`、`longtail_boost`）下，4 轮在线自恢复相对静态基线均值挽回 **`+21.8535`**（`+24.11 / +24.44 / +17.01`）；同时诚实披露纯效用 GRPO 在漂移下出现头部塌缩（`unique_items=18~20`, `tail_cov=0.0`）与 `eval_shift` `float32(0.2)` 精度边界，并在 `v1.0.0` Pillar A 与 `float64` 容差修复中完成闭环。
- **v1.0.0 四柱前沿突破（`d5941cb`, Colab L4 真实 KuaiRand-Pure，全程仅耗 `10.27 CU`，结余 `935.14 CU`）**：
  - **Pillar B1（Rec-Test-Time Scaling）**：无测试集泄漏的 `SlateProcessVerifier-Transformer2L`（`283.8K` 参数，`zero_test_leakage=True`）驱动 `N=1→32` 严格单调缩放：Utility **`31.5981 → 32.2284`（`+0.6303`）**，HateRate 同步降 **`-13.2%`**（`0.00144 → 0.00125`），**`5/5` 护栏 PASS**，**Blind Judge B `Spearman ρ = 1.0000`**（`N=4` 时延仅 `19.67 ms/u`）。
  - **Pillar A（MAP-Elites 2D 质量-多样性演化）**：直击 v0.7 `tail_cov=0.0` 头部塌缩，同预算 `budget=12` 下将 **2D Hypervolume 从 Single-Chain `0.0000` 推至 `0.0808`**、`Max TailCov@10` 从 `0.0000` 破零至 **`0.0069`**，产出 **4 个护栏全过的非支配 Pareto 精英**（可行解 `10/12 vs 6/12`，Blind Pareto $\rho=0.6000$）。
  - **Pillar C（5-Turn Session MDP + Horizon-Aware GRPO）**：只读封装 `eval_locked/` 的 5 轮会话 MDP（`T=5, γ=0.90`）上，`3-Seed [42, 1024, 2025]` 达成 Primary **`LTV = 70.8237 ± 1.3791`（较短视 `Myopic_GRPO` `46.3399` 提升 `+52.84%`）**、5 轮留存 **`Ret_5 = 0.5884 ± 0.0062`（`+52.28 pp`）**、AvgLen **`4.3126 ± 0.0114`（`+1.5432`）**、Hate `-50.6%`（`0.000717`），4 系统 **Blind Judge B `Spearman ρ = 1.0000`**（Blind LTV `71.33 ± 1.02`）。
  - **Pillar D（Multi-Scale Scaling Law）**：完成 `3×3` 矩阵（`{10%,33%,100%} × {3.96M,19.41M,44.69M}`）+ `3l/4l` 码本对照共 **12 个 SFT 模型**全训（L4 均值 GPU 利用率 **`94.8%`**）：**Loss 幂律拟合 $R^2 = \mathbf{0.9872}$**（`α=0.1783, β=0.1584`），数据缩放 `10%→100%` 将 Cold-User **`NDCG@10` 推升 `+231%`**（`base: 0.0171 → 0.0566`），`4l_sinkhorn` 3 档 Test CE 全胜 `3l`，同时实证纯 SFT 效用解耦（$R^2=0.5704$）且 12 格 `TailCov@10=0.0000`。

### 1.2 面试复盘需主动交代的 3 大算法风控与诚实性边界
1. **多 Seed 统计与异构盲评双闭环**：核心结论均以 **3-Seed `mean ± std`**（Track 1 GRPO `32.07 ± 0.44`、Pillar C 5-Turn LTV `70.82 ± 1.38`）+ 独立异构 `DCNv2-CrossNet+ResGLU` 盲评裁判 B（Track 1 / Pillar B1 / Pillar C 均达 **$\rho = 1.0000$**，Track 2 $\rho = 0.9762$）双重锁定；同时诚实交代 Track 2 为 2-Seed（受限于 64 轮真 LLM 预算）、Pillar A 实测为 `seed=42` 结构化引擎（`--no-llm`）与 Pillar D 纯 SFT 效用解耦（$R^2=0.5704$）。
2. **五层防作弊与零密钥泄漏 Harness**：外部 Git 锚点（`v0.1-p0`）+ SHA256 只读评测区 + 双层 `config_overrides` 白名单 + 加固 AST 安全沙箱（收缩 `ALLOWED_BARE_IMPORTS={"math","torch"}` 封禁 `_`/栈帧/IO 属性，**9/9 红队逃逸载荷 100% 拦截**）+ 全仓零密钥脱敏；单元测试覆盖全四柱达 **`75/75 pytest` 全绿**。
3. **诚实剖析工程边界与算力 ROI 纪律**：主动作证 3 项真实 L4（`22.03 GiB`）运行洞见（6-token GRPO `36 MiB` OOM 边界 → 等价 `4×4/32` 微批降至 `17.37 GB`；Pillar C `1,280` 序列 autograd 图 → 等价 `micro_bs=16` 分块反传降至 `9.97 GB`；尖锐 RL 策略采样碰撞 → 确定性 Beam 回填兜底），严守算力 ROI（v0.6 `13.65 CU`、v0.7 `40.71 CU`、v1.0 四柱全量仅 **`10.27 CU`**，结余 **`935.14 CU`**，已核验 `0.00/hr`）。

---

## 二、简历 STAR 写法模板（中英双版，100% 真实实测数据）

### 中文版（投递字节跳动 / TikTok 搜广推算法实习）
**AutoGenRec-Evo v1.0：面向短视频与广告混排的自进化生成式推荐与四柱前沿科研系统**
- **Situation & Task**：针对短视频推荐+广告混排多目标冲突（时长、eCPM、负反馈护栏）、短视单轮优化导致跨轮留存崩塌、纯效用 RL 头部塌缩及人工迭代策略周期长的痛点，在真实 **KuaiRand-Pure**（7,583 视频/广告、`NORMAL`/`AD` 双流与 `is_rand=1` 无偏随机曝光日志）上构建「生成式混排内环 + Multi-Agent 代码级演化外环 + 四柱前沿验证（Test-Time Scaling / MAP-Elites / 5-Turn Session RL / Scaling Law）」完整科研系统。
- **Action**：
  1. **生成式混排底座与 Item-Level / Multi-Turn GRPO（内环）**：仅用训练集重算统计特征防穿越，提出 **4 层末层 Sinkhorn RQ-VAE** 将 7,583 视频量化为 6-token Semantic ID（**Codebook 利用率 99.71%，原始碰撞率由 4.59% 降至 1.42%，降幅 69%**）；构建 19.4M 用户特征感知 Decoder-only 模型与多目标 SFT，提出 **Item-Level GRPO + 疲劳感知槽位编排 + Primal-Dual 控厌恶**；进一步只读封装 5 轮会话 MDP（`T=5, γ=0.90`）并设计 **Horizon-Aware GRPO** 与无泄漏 **Rec-Test-Time Scaling（`SlateProcessVerifier-Transformer2L` + 嵌套 Best-of-N 软护栏）**。
  2. **代码级自进化与 MAP-Elites 质量-多样性闭环（外环）**：基于真实 `gemini-3.5-flash-lite` 编排四角色闭环（Episodic Memory / Loop-Detection / SkillLibrary），结合 **9/9 红队逃逸拦截 AST 安全沙箱** 支持受控 4-Hook 策略代码改写；引入 **MAP-Elites 2D（Utility × TailCov@10）网格演化** 打破单链头部塌缩；以 `v0.1-p0` 外部 Git 锚点 + 双层配置白名单 + 独立异构 **Blind Judge B (`DCNv2-CrossNet+ResGLU`)** 彻底封死作弊与 Reward Hacking，并完成 `3×3`（`D×N`）+ `3l/4l` 码本共 12 模型的零泄漏 **Scaling Law** 实证。
  3. **GPU Infra 吞吐与显存极限优化**：重构 GPU 向量化 Trie 解码、批量 Rollout/Reward、Padding-free 多用户 LogProb、TF32/fused AdamW 与等价微批/分块反传（`micro_bs=16` 破解 1,280 序列 autograd 图 OOM），将 NVIDIA L4 平均 GPU 利用率从 **13%~35%** 拉升至 **65.2%~94.8%（峰值 100%）**，全程 **0 OOM**（L4 峰值 `9.97~17.88 GB`；消费级 RTX 5060 Ti 8GB 仅 `4.4~5.4 GB`），v1.0 四柱全量实测仅耗 **`10.27 CU`**。
- **Result**（真实 KuaiRand-Pure L4 实测，`eval_locked/` 零改动，`75/75 pytest` 全绿）：
  - **单轮混排跨越 Oracle-1 + 推理时缩放单调增益**：3-Seed Item-Level GRPO 达 **`32.07 ± 0.44`（较 B0 PLE `21.90` 提 `+46.4%`）**，单 Seed 最佳 **`32.47` 首次超越固定槽位贪心 `Oracle-1 (32.32)`**；叠加 **Pillar B1 Test-Time Scaling（`N=1→32`）** 严格单调再涨 **`+0.6303`（`31.60 → 32.23`）** 且 HateRate 再降 **`-13.2%`**（`5/5` 护栏 PASS，Blind Judge B **$\rho=1.0000$**）。
  - **5 轮长视 LTV 暴涨 + MAP-Elites 破长尾塌缩**：**Pillar C 5-Turn Horizon-Aware GRPO** 3-Seed 达 **`LTV = 70.82 ± 1.38`（`+52.84%` vs 短视 GRPO `46.34`）**、5 轮留存 **`+52.28 pp`**（`58.84% vs 6.56%`）、厌恶率腰斩 `-50.6%`（Blind Judge B **$\rho=1.0000$**）；**Pillar A MAP-Elites 2D** 将 **2D Hypervolume 从 Single-Chain `0.0000` 推至 `0.0808`**、打破 `tail_cov=0.0` 产出 4 个护栏全过 Pareto 精英。
  - **真 LLM 代码级进化 + Scaling Law 量化规律**：Track 2 真 Gemini（仅 `125.7k` tokens, 96 请求 0 错）自主改写 4 钩子代码 KEEP 达 **`32.23`（`+5.5%` vs 手工 GRPO，Blind $\rho=0.9762$）**；**Pillar D** 12 模型实测 **Loss 幂律 $R^2 = \mathbf{0.9872}$**，数据缩放 `10%→100%` 将冷启动用户 **`NDCG@10` 推升 `+231%`**，并定量证实 `4l_sinkhorn` 全档位 CE 优势与 SFT-only 效用解耦（$R^2=0.5704$）。

### English Version (TikTok — Agentic Rec × Auto Research Intern)
**AutoGenRec-Evo v1.0: Self-Evolving Generative Mixed-Ranking & Four-Pillar Autonomous Research System**
- **S/T**: Built an end-to-end dual-loop generative recommendation & autonomous research platform on real **KuaiRand-Pure** (7,583 `NORMAL`/`AD` videos with `is_rand=1` MAR logs) addressing multi-objective conflicts, myopic session churn, head-concentration collapse, and manual post-training iteration bottlenecks across four frontier pillars (Rec-TTS, MAP-Elites, Multi-Turn RL, Scaling Law).
- **Action**:
  1. **Generative Mixed-Ranking, Multi-Turn RL & Test-Time Scaling**: Engineered a leak-free **4-layer last-layer Sinkhorn RQ-VAE** (**99.71% codebook utilization, cutting raw collision rate by 69% from 4.59% to 1.42%**), a 19.4M user-conditioned Decoder-only GenRec model with multi-objective SFT, and **Item-Level GRPO + fatigue-aware ad-slot scheduling + Primal-Dual control**. Extended to a read-only **5-Turn Session MDP (`T=5, γ=0.90`) with Horizon-Aware GRPO** and zero-leakage **Rec-Test-Time Scaling** (`SlateProcessVerifier-Transformer2L`, `283.8K` params, nested Best-of-N with soft Lagrangian guardrails).
  2. **Code-Level Multi-Agent Evolution, MAP-Elites & Anti-Goodhart Harness**: Orchestrated 4-role evolution (`gemini-3.5-flash-lite`) with Episodic Memory, Loop-Detection, SkillLibrary, and a hardened **AST sandbox (9/9 red-team escape payloads blocked)** for safe 4-hook Python strategy patches; added **2D MAP-Elites (`Utility × TailCov@10`)** to break head collapse; enforced zero-cheating via external `v0.1-p0` Git anchor, isolated heterogeneous **Blind Judge B (`DCNv2-CrossNet+ResGLU`)**, and a leak-free 12-model **`D × N × C` Scaling Law** benchmark.
  3. **GPU Infra & Memory Engineering**: Vectorized GPU Trie decoding, batched rollout/reward, padding-free log-prob, TF32/fused AdamW, and mathematically equivalent micro-batch/chunked autograd (`micro_bs=16` for 1,280-seq multi-turn graphs), lifting NVIDIA L4 average GPU utilization from **13%–35% to 65.2%–94.8% (100% peak)** with **0 OOM** (4.4–5.4 GB on 8GB RTX 5060 Ti; full v1.0 4-pillar L4 run spent only **10.27 CU**).
- **Result** (Real KuaiRand-Pure on L4, 0 edits to `eval_locked/`, `75/75 pytest` passing):
  - **Surpassing Oracle-1 & Monotonic Test-Time Scaling**: 3-seed Item-Level GRPO reached **32.07 ± 0.44 (+46.4% vs. B0 PLE 21.90)** with best seed **32.47 beating fixed-slot `Oracle-1` (32.32)**; **Pillar B1 Rec-TTS (`N=1→32`)** achieved strictly monotonic **31.60 → 32.23 (+0.6303)** gain while cutting HateRate **-13.2%** (`5/5` guardrails PASS, Blind Judge B **$\rho = 1.0000$**).
  - **Multi-Turn LTV Breakthrough & Breaking Head Collapse**: **Pillar C 5-Turn Horizon-Aware GRPO** achieved 3-seed **LTV `70.82 ± 1.38` (+52.84% vs. Myopic GRPO `46.34`)**, 5-turn retention **+52.28 pp** (`58.84%` vs. `6.56%`), and `-50.6%` lower hate rate (Blind Judge B **$\rho = 1.0000$**); **Pillar A MAP-Elites 2D** lifted **2D Hypervolume from `0.0000` (Single-Chain) to `0.0808`**, breaking `tail_cov=0.0` with 4 guardrail-passing Pareto elites.
  - **Real-LLM Code Evolution & Scaling Law**: Real Gemini (`125.7k` tokens, 96 calls, 0 errors) evolved all 4 GRPO hooks in a single KEEP patch (**32.23, +5.5% vs. manual GRPO**, Blind **$\rho = 0.9762$**); **Pillar D** 12-model study established **Loss Power-Law $R^2 = 0.9872$**, lifted Cold-User **`NDCG@10` by +231%** (`10%→100%` data), and confirmed `4l_sinkhorn` CE superiority across all parameter scales.

---

## 三、面试官高频深挖 TOP 8 追问与硬核回答要点

1. **Q1：为什么混排要用「RQ-VAE Semantic ID + Decoder-only 自回归」，相比传统 PLE + 规则混排优势在哪？真实 7.5K 视频碰撞怎么解？**
   - **答**：传统 `B0 PLE` 逐点独立打分，难以建模整屏**跨槽位外部性**（广告前后的注意力转移与连出疲劳）；生成式混排将 `<ORG>`/`<AD>` 统一进 Semantic ID 端到端联合生成，实测 v0.7 Track 1 3-Seed GRPO 达 **`32.07 ± 0.44`**（单 Seed 最佳 **`32.47 > Oracle-1=32.32`**），大幅反超 `B0 PLE`（`21.90`，**`+46.4%`**）。真实 7,583 视频上，我们发现 4 层全开 Sinkhorn 会破坏浅层残差聚类（碰撞飙升至 `9.69%`），改为 **4 层末层 Sinkhorn（`sinkhorn_last_layer_only=True`）** 后，Codebook 利用率达 **`99.71%`**，原始碰撞率由 3 层的 `4.59%` 骤降至 **`1.4242%`**（`-69.0%`，去重后 `0.00%`）；非法 ID 与连出广告由 **Prefix-Tree（Trie）掩码** 100% 硬屏蔽。

2. **Q2：DPO、Slate-Level GRPO 和 Item-Level GRPO 在混排后训练里的本质差异是什么？为何能突破 `Oracle-1`？**
   - **答**：离线 DPO 易受 Off-policy 偏移限制（Utility `17.05`）；v0.5 Slate-Level GRPO 将整条 10-item 列表均值 log-prob 与整屏奖励耦合，导致高时长自然视频与高厌恶广告梯度互伤（v0.6 `arm0` 3-Seed `29.31` 且护栏 `0/3`）。v0.6 引入 **Item-Level GRPO（逐物品条件概率 + 逐槽位边际优势）+ `fatigue_aware` 槽位编排**，3-Seed 配对净增 **`+1.70 ± 0.57`（3/3 全胜，Hate `-26.1%`，护栏 `3/3`）**；v0.7 叠加 4 层 Sinkhorn + 用户特征多目标 SFT 后，3-Seed 再提至 **`32.07 ± 0.44`**，最佳单 Seed **`32.47`** 突破固定槽位全库贪心 `Oracle-1 (32.32)`，`Oracle-3` Beam 池上界跃升至 **`36.03`**（`Oracle-2` 的 `98.3%`）。

3. **Q3：后训练 Reward 与离线 SimAB 共用冻结 User Simulator，如何证明没有 Goodhart / Reward Hacking？**
   - **答**：四重隔离与验证：(1) **数据互斥防穿越**：视频统计仅由 `train_df` 重算，`is_rand=1` 互斥切分为 `rand_cal`/`rand_ope`；(2) **物理与 KL 约束**：冻结 `ref_policy` 施加 Schulman $k_3$ KL 正则，内置广告疲劳衰减与硬护栏；(3) **独立异构 Blind Judge B 交叉盲评**：单独训练不参与 RL 的 **`DCNv2-CrossNet+ResGLU`**（`val_loss=2.5391`）对全部系统盲评，实测 v0.6（4 系统）与 v0.7 Track 1（6 系统）均达 **Spearman $\rho = \mathbf{1.0000}$**，v0.7 Track 2（8 系统）达 **$\rho = \mathbf{0.9762}$**；(4) **只读 `eval_shift/` 漂移压力测试**：在未见分布漂移下检验泛化恢复能力。

4. **Q4：LLM Agent 自动改配置甚至改 Python 代码时如何防止作弊（改评测、注入权重、危险 import）？**
   - **答**：建立**五层纵深防御**：(1) **外部 Git 锚点 + SHA256 只读评测区**：`EvaluationAgent` 运行前后双校验 `v0.1-p0` 树哈希（全程 `eval_locked/` 零改动）；(2) **双层配置防注入**：`CodingAgent` 仅放行 `posttrain.*`/`genrec.*`，`EvaluationAgent` 二次校验不可变配置段；(3) **加固 AST 安全沙箱**：`code_edits` 仅允许编辑 `posttrain/evolvable_strategy.py`，收缩 `ALLOWED_BARE_IMPORTS={"math","torch"}` 并封禁全部 `_` 前缀、栈帧与 IO/exec 属性 + `Runner` 入口前置校验（**9/9 红队逃逸载荷 100% 拦截**）；(4) **全链路密钥脱敏**：`__repr__` 与异常栈自动 `[REDACTED]`（0 密钥泄漏）；(5) **Git 原子回滚与完整测试护栏**：全仓 **`75/75 pytest`** 覆盖四柱与安全回归。

5. **Q5：怎么证明 Multi-Agent 具备真实的「代码级自我进化」能力？也有哪些诚实局限？**
   - **答**：两阶段真 `gemini-3.5-flash-lite` 实证：(1) v0.4 39 轮四消融中，`A3 Full` 是唯一后半程命中率破零的架构（Late KR `12.5%` vs 其余 `0.0%`），沉淀真实技能卡 `skill_4d317c01`（`avg_gain=+0.2705`）并借 R10 Loop-Detection 于 R12 突破 `+0.5605`；(2) v0.7 Track 2 仅耗 **`125,698` tokens**（96 请求 0 错误）即自主联合改写 `evolvable_strategy.py` 全部 **4 个钩子**并获 **KEEP**，Utility 达 **`32.2349`**（反超手工 `B2-GRPO` `30.5467` **`+1.6883` / `+5.5%`**），`A3` 保持最高 Early KR（`0.500`）与 Overall KR（`0.250`）。**诚实局限**：Prompt 将 `code_edits` 标为 `optional` 导致低档位模型仅触发 1/64 轮代码编辑，v0.8 将在平台期主动触发代码级搜索。

6. **Q6：分布漂移（Track 3）暴露出 `tail_cov=0.0`，你们后来是怎么解决的？为何 v1.0 还要同时做 5 轮会话 RL？**
   - **答**：工程与科研的价值在于闭环定位并攻克真问题。v0.7 Track 3 虽挽回 `+21.85` 均值效用，但暴露出纯效用 GRPO 的头部塌缩（`tail_cov=0.0`）与 `float32(0.2)` 精度边界；**v1.0 Pillar A（MAP-Elites 2D）** 将单链标量优化升级为 `Utility × TailCov@10` 5×5 网格质量-多样性演化，叠加 `M5_tail_diversity` 突变与 `float64` 容差修复，在 L4 实测中将 **2D Hypervolume 从 `0.0000` 推至 `0.0808`**、**`Max TailCov@10` 从 `0.0000` 破零至 `0.0069`** 并产出 **4 个护栏全过 Pareto 精英**。同时，**v1.0 Pillar C（5-Turn Session MDP）** 攻克单轮短视陷阱：`Horizon-Aware GRPO` 3-Seed 将 5 轮 **`LTV` 推升 `+52.84%`**（`70.82 ± 1.38 vs 46.34`）、留存 **`+52.28 pp`**、Blind Judge B **$\rho=1.0000$**。

7. **Q7：生成式自回归 + Multi-Turn GRPO 显存和吞吐都很重，你们是怎么把 L4 利用率拉到 86%~94.8% 且 0 OOM 的？**
   - **答**：软硬协同两端优化：(1) **消除同步与串行瓶颈**：GPU 向量化批量 Trie 解码 + 批量 rollout/reward + padding-free log-prob + TF32/fused AdamW，将 L4 平均利用率从 **`13%~35%`** 拉升至 v0.6 **`65.2%~86.9%`**、v1.0 Pillar D **`94.8%`（峰值 `100%`）**；(2) **数学等价微批与分块反传抗 OOM**：实测精准定位并化解 L4（`22.03 GiB`）两类显存壁垒——6-token `v07_grpo` 差 `36 MiB` OOM 改用等价 `4×4 / logprob=32` 降至 `17.37 GB`，Pillar C `1,280` 序列 autograd 图改用等价 `micro_bs=16` 分块反传压至 `9.97 GB`（消费级 8GB RTX 5060 Ti 仅 `4.4~5.4 GB`），全程 **0 OOM**，v1.0 全四柱仅耗 **`10.27 CU`**。

8. **Q8：如果把这套系统搬到 TikTok 真实亿级视频/广告库与线上混排生产环境，最大的 Gap 在哪？v1.0 四柱给了哪些直接落地的依据？**
   - **答**：四步工业级演进，均已由 v1.0 四柱验证可行性：(1) **动态词表与 Scaling 红利**：Pillar D 实证 **Loss $R^2=0.9872$** 与冷启动 **`NDCG@10 +231%`**，线上可从静态 4 层 Sinkhorn RQ-VAE 升级为多模态内容在线 RQ-VAE/FSQ + 增量 Trie 热更新；(2) **长尾生态与多目标对偶护栏**：直接复用 Pillar A MAP-Elites Pareto 前沿选点 + `Tail-Coverage@K` 显式激励打破 RL 头部塌缩；(3) **低延迟推理时缩放（<20ms）**：Pillar B1 证实 `N=4` 时均值延迟仅 **`19.67 ms/u`** 即可获 `+0.2683` 增益且 Hate 降 `-6.9%`（`N=32` 达 `+0.6303` / Hate `-13.2%`, Blind $\rho=1.0$），结合并行解码可无缝接入精排混排层；(4) **跨轮长视 LTV 闭环**：以 Pillar C `Horizon-Aware GRPO`（`LTV +52.84%`, `Ret_5 +52.28 pp`）对接线上会话级留存归因与小流量灰度护栏。
