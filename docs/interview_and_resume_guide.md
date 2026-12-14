# AutoGenRec-Evo：TikTok「Agentic Rec × Auto Research」简历与面试指南

## 一、P0+P1 现状复盘与 4090 上卡 3 大必盯算法风险

### 1.1 P0+P1 已兑现硬核工程与算法亮点（Commit `65f8c95` / `v0.2-p1`）
- **零泄漏数据与无偏评测**：废除全周期统计表，仅用 `train_df` 重算视频统计特征并 fit Z-score；将随机曝光日志（`is_rand=1`）严格按时间互斥切分为模拟器校准集 `rand_cal` 与离线无偏评估集 `rand_ope`（IPS-NDCG@10），根除未来信息穿越。
- **纵深防篡改与防刷分 Harness**：`eval_locked/` 同时绑定本地 SHA256 与外部只读 Git 标签锚点（`v0.1-p0`）防双篡改；叠加 `CodingAgent` 配置键白名单（仅放行 `posttrain.*`/`genrec.*`）与 `EvaluationAgent` 不可变段（`simulator`/`paths`/`data`）漂移复核，双层封堵 `config_overrides` 注入刷分。
- **单卡 24G 极致显存与吞吐优化**：19.29M Decoder 引入 CUDA `bf16` AMP + 梯度累积（`bs=128, accum=2`），SFT 峰值显存从 **17.5–21.5GB 压至 5.5–7.0GB**；GRPO 实现 Trie 约束下 4 步批量 KV-cache 采样与批量 log-prob 计算，单用户前向从 ~416 次降至 9 次（峰值 **2.5–3.5GB**，Smoke 全链路提速 ~3×），单卡 130h（约 140.4 元）即可跑完全部实验。

### 1.2 上 RTX 4090 跑真实 KuaiRand-Pure 必盯的 3 个算法风险与预案
1. **同源模拟器 Goodhart 过拟合（Reward Hacking）**：训练奖励与 SimAB 评测共用冻结 `MultiTaskPLEUserSimulator`，GRPO 后期可能钻模拟器偏置空子（Sim-Utility 涨但真实偏好跌）。**预案**：联合盯紧独立 `rand_ope` 上的 `IPS-NDCG@10` 与 `NDCG@10`；一旦 Sim-Utility 涨而 `IPS-NDCG@10` 连续两轮下跌，立即在搜索空间抬高 `kl_beta` 下限（如 $\ge 0.08$）或启用 `rand_ope` 早停校验。
2. **真实 7.5K 视频分布下 RQ-VAE 语义坍缩与高碰撞**：Smoke 合成集 3 层原始碰撞率达 63.7%（靠第 4 位 `c3` 去重兜底）；真实长尾特征若碰撞过高，Prefix-Tree 第 4 层将退化为无语义随机 ID。**预案**：上卡首步核查 `mean_utilization > 85%` 且 `raw_collision_rate < 15%`（`max_dedup_index <= 4`）；若超标，调大 commitment weight、启用 K-means 质心初始化与死码重置（Dead-code Revival）。
3. **均值 Log-Prob 缩放与逐槽独立采样偏移**：`compute_slate_logprobs_batch` 对 50 tokens 取均值使等效 KL 约束偏弱，且候选列表逐 item 采样与整列自回归打分存在微偏移，加上 Agent 可能探索过大 `batch_size`/`grpo_group_size` 触发 DPO/GRPO 显存抖动。**预案**：监控 policy-ref KL 曲线（防策略坍缩为单一高 eCPM 模板），并在 `CodingAgent` 限制 `posttrain.batch_size <= 64`、`grpo_group_size <= 16`。

---

## 二、简历 STAR 写法模板（中英双版，严禁编造未跑数据）

### 中文版（投递字节跳动 / TikTok 搜广推算法实习）
**AutoGenRec-Evo：面向短视频与广告混排的自进化生成式推荐与 Multi-Agent Auto Research 系统**
- **Situation & Task**：针对短视频推荐+广告混排多目标冲突（时长、eCPM、负反馈护栏）及人工调优 SFT/RL 后训练周期长的痛点，在 KuaiRand-Pure（含 `NORMAL`/`AD` 双流与 `is_rand=1` 无偏随机曝光日志）上构建「生成式混排 + Multi-Agent 自主科研」双闭环系统。
- **Action**：
  1. **生成式混排基座与后训练（内环）**：设计 3 层 RQ-VAE + 去重码将 7.5K 视频/广告量化为带 `<ORG>`/`<AD>` 类型前缀的 Semantic ID；构建 19.3M Decoder-only 模型与 Trie 约束混排解码（0 非法 ID、严格控制广告占比与防连出）；打通 SFT → DPO / GRPO 多目标对齐，并通过 KV-cache 批量 Rollout 与 `bf16` 梯度累积将单卡 24G 峰值显存从 21.5GB 压至 7GB 以内、GRPO 单用户前向减少 97.8%。
  2. **Multi-Agent Auto Research 与安全 Harness（外环）**：编排 Brainstorm / Coding / Evaluation / Reflection 四角色闭环，结合 Episodic Memory、Loop-Detection 强制换向与结构化 Skill 沉淀实现自我进化；构建外部 Git 锚点（`v0.1-p0`）+ SHA256 只读评测区 + 双层配置白名单校验，100% 拦截评测篡改与配置注入 Reward Hacking，支持全链路确定性回放。
- **Result**：
  - **模型与业务收益**：相比传统多目标判别式基线（PLE）与 GenRec-SFT，自动演进后的 GRPO 混排模型在离线 `NDCG@10` 提升 `[待 4090 实测填入]%`、无偏 `IPS-NDCG@10` 提升 `[待 4090 实测填入]%`；仿真 AB 综合效用（Composite Utility）提升 `[待 4090 实测填入]%`（WatchTime `+[待填]%`、Sim-eCPM `+[待填]%`），且负反馈率（Hate Rate）严格不劣化（`[待填]%`）。
  - **Agent 提效与进化收益**：在 `[待填]` GPU-hours 预算内自主完成 `[待填]` 轮实验，完整自进化架构相比 Random / No-Reflection / No-Skill 消融基线，后程实验有效命中率（Keep Rate）从 `[待填]%` 提升至 `[待填]%`，达成同等效用目标节省 `[待填]%` 卡时，评测防篡改拦截率与轨迹复现率均达 **100%**。

### English Version (TikTok — Agentic Rec × Auto Research Intern)
**AutoGenRec-Evo: Self-Evolving Generative Mixed-Ranking & Multi-Agent Auto-Research System**
- **S/T**: Built a dual-loop autonomous research framework on KuaiRand-Pure (`NORMAL`/`AD` mixed feed with `is_rand=1` unbiased MAR logs) to automate architecture/post-training iteration for multi-objective generative recommendation under strict ad-load and negative-feedback guardrails.
- **Action**:
  1. **Generative Mixed-Ranking & Post-Training**: Tokenized 7.5K organic/ad videos via 3-layer RQ-VAE Semantic IDs with `<ORG>`/`<AD>` control prefixes; trained a 19.3M Decoder-only recommender with Trie-constrained beam/sampling decode; aligned multi-objective rewards (WatchTime, eCPM, Hate penalty) via SFT + DPO/GRPO, cutting single-24G GPU peak VRAM from 21.5GB to <7.0GB (`bf16` + grad accumulation) and GRPO per-user forward calls from ~416 to 9 via batched KV-cache rollouts.
  2. **Multi-Agent Harness & Self-Evolution**: Orchestrated Brainstorm, Coding, Evaluation, and Reflection agents with Episodic Memory, 3-strike Loop-Detection, and reusable Skill distillation; hardened the runtime against reward hacking via external Git-tag anchor (`v0.1-p0`) + SHA256 locked evaluation, dual-layer config-override whitelisting, hard business guardrails, and deterministic `0-mismatch` trajectory replay.
- **Result**: Boosted offline `NDCG@10` by `[TBD on 4090]%`, unbiased `IPS-NDCG@10` by `[TBD]%`, and Simulated-AB Composite Utility by `[TBD]%` (WatchTime `+[TBD]%`, eCPM `+[TBD]%`, zero Hate-Rate degradation) over PLE/SFT baselines; improved late-stage experiment Keep Rate from `[TBD]%` to `[TBD]%` vs. No-Reflection/No-Skill ablations while cutting GPU-hours-to-target by `[TBD]%` within a `<$[TBD]` single-4090 budget.

---

## 三、面试官高频深挖 TOP 8 追问与硬核回答要点

1. **Q1：为什么混排要用「RQ-VAE Semantic ID + Decoder-only 自回归」，相比传统 PLE + 规则混排优势在哪？碰撞与非法 ID 怎么解决？**
   - **答**：传统判别式打分逐点独立预估，难以建模整屏序列上下文的**跨槽位外部性**（如广告前后的注意力转移与连出疲劳）；生成式混排把 `<ORG>`/`<AD>` 统一进 5-token Semantic ID `[type, c0, c1, c2, c3]`，在列表级联合生成与后训练。碰撞靠 3 层残差量化 + 第 4 位 `c3` 确定性去重兜底（监控利用率 $>85\%$ 防坍缩）；非法 ID、重复视频及连续广告通过 **Prefix-Tree（Trie）状态机掩码 + 槽位混排约束** 在解码期 100% 硬屏蔽。

2. **Q2：DPO 和 GRPO 在推荐混排后训练里的本质差异是什么？为什么你们实测 GRPO 优于 DPO？**
   - **答**：混排奖励（总时长 + eCPM - 负反馈惩罚 - 广告占比越界）定义在**整条 10-item 列表（Slate）**上。静态离线 DPO 仅靠固定对（Chosen/Rejected）做隐式边界拉大，容易偏离当前策略高概率分布（Off-policy shift）；GRPO 对同一用户在线采样 $G=8$ 条合法混排列表，用组内标准化优势 $(r-\mu)/\sigma$ 替代高方差 Critic 网络，配合非负 Schulman $k_3$ KL 惩罚锚定 SFT 参考策略，能在线探索更优的「有机吸睛 + 软着陆插广」组合（Smoke 实测 Utility `12.49 → 14.15 (DPO) → 17.53 (GRPO)` 且 Hate Rate 同步下降）。

3. **Q3：后训练 Reward 与离线 SimAB 都用了冻结 User Simulator，怎么防止和证明没发生同源模拟器 Reward Hacking？**
   - **答**：这是 RL4Rec 最核心的 Goodhart 陷阱。我们做了三层隔离与交叉验证：(1) **数据互斥**：时间序列严格切分且统计特征仅由 `train_df` 计算，`is_rand=1` 随机日志拆为互斥的 `rand_cal`（校准模拟器）与 `rand_ope`（绝不参与任何训练/校准）；(2) **算法正则**：冻结深拷贝 `ref_policy` 施加 KL 惩罚，叠加广告疲劳指数衰减与业务硬护栏（`ad_ratio ∈ [0.10, 0.20]`、`hate_rate` 零劣化容忍）；(3) **双轨验收**：必须同时汇报真实离线日志 `NDCG@10` 与无偏 `rand_ope` 上的 `IPS-NDCG@10` 一致正向增长，才算有效对齐。

4. **Q4：LLM Agent 自动跑实验非常容易偷懒或作弊（改评测代码、注入评测权重、删负反馈惩罚），你的 Harness 怎么从工程上彻底封死？**
   - **答**：我们经历了真实红蓝对抗审计并建立了**四层纵深防御**：(1) **路径与 AST 沙箱**：`CodingAgent` 拦截路径穿越、非白名单目录与非法语法；(2) **防双篡改外部锚点**：若 Agent 同时改 `eval_locked/` 并重签本地 `manifest.sha256.json`，`EvaluationAgent` 会直接比对外部不可变 Git Tag（`v0.1-p0`）树哈希，立刻触发 `TAMPER_DETECTED`；(3) **双层配置防注入**：审计曾发现 LLM 可通过 `config_overrides` 篡改 `simulator.utility_weights.hate_penalty=0` 绕过文件锁刷分，我们随即在 `CodingAgent` 锁死仅允许 `posttrain.*`/`genrec.*` 前缀，并在 `EvaluationAgent` 二次校验不可变配置段零漂移；(4) **Git 原子回滚**：追踪 `best_commit`，任何护栏违背或退化直接 `git reset --hard <best_commit>`。

5. **Q5：怎么向面试官证明你的 Multi-Agent 是「真自我进化（Self-Evolving）」，而不是套壳 LLM 随机瞎猜碰运气？**
   - **答**：用**严格同预算的 4 组消融（`Random` vs `No-Reflection` vs `No-Skill` vs `Full`）+ 过程指标**说话：(1) **架构机制**：`ReflectionAgent` 对失败做归因写入 `EpisodicMemory`（分层压缩防上下文腐烂），连续 3 次同类失败触发 `Loop-Detection` 强制跨维度换向；仅当 `util_delta > 1e-6` 且跨实验验证达阈值才按参数签名去重沉淀进 `SkillLibrary`；(2) **定量证据**：看后半程（如后 20 轮 vs 前 20 轮）的 **Keep Rate 爬升斜率**，以及达到同等 Utility 节省的 **Time/GPU-hours-to-Target**。

6. **Q6：为什么在做 P0/P1 审计时连「第 7 位小数舍入」和「全周期统计特征」都要当成 P0-Blocker 拦下来？**
   - **答**：Auto Research 是数十轮无人值守自动决策系统，微小评测噪声会被外环放大成错误进化方向：(1) 初始代码直接拼接 KuaiRand 全周期视频统计表会导致未来点击率穿越，模型学会无脑推“未来爆款”；(2) 初始 `best_state.json` 存 6 位舍入 `hate_rate`，次轮拿未舍入浮点比较 `1e-12` 容差，导致完全相同的模型有 ~50% 概率被误判违背负反馈护栏而丢弃。我们通过独立测评抓出并闭环了这些隐患，保证了 `seed=42` 下 6 位小数确定性复现与 `0-mismatch` 轨迹回放。

7. **Q7：单卡 24G RTX 4090 跑生成式自回归 + GRPO 采样很容易 OOM 或超时，你们具体做了哪些底层显存与吞吐优化？**
   - **答**：两刀切中要害：(1) **显存削峰**：初始 FP32 + `bs=256` 下 SwiGLU 8 层中间激活占 ~9.2GB、总峰值达 21.5GB 逼近红线；接入 CUDA `bf16` AMP（激活 FlashAttention/SDPA 快速路径）并改为 `bs=128 + grad_accum=2`，SFT 峰值骤降至 **5.5–7.0GB**，DPO 降至 **3.0–4.0GB**；(2) **GRPO 吞吐加速**：将原本串行逐分支 Trie 采样与逐条 log-prob 重构为**上下文共享 Prefill + 4 步批量 KV-cache Trie 采样 + `G` 路并行单次前向打分**，单用户前向调用从 ~416 次压至 9 次，GRPO 显存仅 **2.5–3.5GB**，单轮耗时压至 3~6 分钟，使单卡 140 元预算即可跑完 80 轮主探索 + 90 轮消融。

8. **Q8：如果把这套系统搬到 TikTok 真实亿级商品/视频库与线上混排生产环境，最大的 Gap 在哪？你会怎么演进？**
   - **答**：主动点出三点工业级演进：(1) **动态词表与冷启动**：亿级双流每天大量新视频/新广告入库，静态 RQ-VAE 需升级为**多模态内容编码器驱动的在线 RQ-VAE / FSQ + 增量 Trie 更新**，解决新广告冷启动；(2) **在线延迟与架构**：线上混排 RT 预算通常 `<15~20ms`，可借鉴 OneRec-V2 思路做轻量化 Context 编码、Speculative Decoding 或蒸馏到小步长 Session 生成器；(3) **仿真到线上的闭环（Sim-to-Real）**：从离线静态 PLE 模拟器升级为融合线上小流量 Interleaving / Shadow AB 数据的持续校准世界模型，并在 Agent 代码级进化（目前 P1 以安全 Config 搜索为主，P2/后续开放受控 AST 代码级算子修改）中引入影子流量灰度护栏。
