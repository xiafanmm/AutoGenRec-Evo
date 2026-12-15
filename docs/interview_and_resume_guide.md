# AutoGenRec-Evo：TikTok「Agentic Rec × Auto Research」简历与面试指南

## 一、全链路实测复盘（真实 KuaiRand-Pure × RTX 5060 Ti 8GB × 真 LLM 39 轮消融）

### 1.1 真实实验环境与核心实测看板（1-seed `seed=42` | `gemini-3.5-flash-lite (reasoning_effort=low)`）
- **零成本单卡 8G 跑通与防篡改终验**：在本地 Windows **RTX 5060 Ti 8GB** 上以 **0 元租卡费、0 OOM** 跑完真实 KuaiRand-Pure（7,551 视频/广告）全流程 + 39 轮真 LLM 四消融；峰值显存仅 **5.4 GB（P0） / 4.4 GB（A3）**，`39/39` 轨迹回放 PASS，`eval_locked/` 相对 `v0.1-p0` **零改动**。
- **真实 7,551 视频 RQ-VAE 与模拟器质量**：3 层 RQ-VAE Codebook 利用率达 **99.2%**、原始碰撞率仅 **4.59%**（重建 MSE `0.001223`，彻底摆脱合成小数据的碰撞瓶颈）；冻结多任务 PLE User Simulator `val_loss=2.5477`。
- **模型主线跃升（全部 Guardrails PASS）**：`B1 GenRec-SFT` Utility **8.3005**（`NDCG@10=0.0382`, `eCPM=0.968`）→ `B2-DPO` **18.6343**（`+124.5%`）→ `B2-GRPO` **27.7364**（`+234.2%`）；传统多目标精排+规则混排 `B0 PLE` Utility 为 **23.0999**；外环自动演进最优 **Ours `A3 (AutoGenRec-Evo)`** 达 **28.3981**（**+242.1% vs B1 SFT**，**+22.9% vs B0 PLE**，较 B2-GRPO 再提 **+0.6617**；`WatchTime=253.87`, `eCPM=3.842`, `Hate=0.001566`）。
- **真 LLM 四消融与自我进化实证（共 39 轮）**：
  - `A0 (random, 8r)`：Best Utility **27.3302** | Late Keep Rate **0.000** | Skills **0**
  - `A1 (no_reflection, 8r)`：Best Utility **27.2413** | Late Keep Rate **0.000** | Skills **0**
  - `A2 (no_skill, 8r)`：Best Utility **27.6799** | Late Keep Rate **0.000** | Skills **0**
  - `A3 (full, 15r)`：Best Utility **28.3981** | **Late Keep Rate 0.125（唯一 >0）**, Overall Keep Rate **0.267** | 自动沉淀真实技能卡 **`skill_4d317c01`**（`success_count=3`, `avg_gain=+0.2705`），并在 **R10 触发 Loop-Detection** 强制跨类切换搜索方向，于 **R12 单轮突破 +0.5605**。

### 1.2 面试复盘需主动交代的实验边界与 3 大算法风控设计
1. **单 Seed 诚实性声明与多 Seed 扩展**：当前实测严格标注为 **1-seed (`seed=42`)** 在 RTX 5060 Ti 8GB + `gemini-3.5-flash-lite (low)` 下的真实跑批结果；工程上已内置多 seed `mean±std`、变长曲线 forward-fill 与断点续跑脚本，随时可扩展 3-seed 显著性检验。
2. **同源模拟器 Goodhart 防护**：训练奖励与 SimAB 共用冻结 `MultiTaskPLEUserSimulator`，通过互斥切分 `rand_cal`/`rand_ope`、冻结深拷贝 `ref_policy` 的非负 Schulman $k_3$ KL 正则及负反馈/广告占比硬护栏，确保 A3 提升至 `28.3981` 时 `Hate` 压低至 `0.001566`。
3. **双层防配置注入与 8G 显存护栏**：`CodingAgent` 白名单仅开放 `posttrain.*`/`genrec.*` 且 `EvaluationAgent` 二次校验不可变配置段零漂移；配合 `bf16` AMP、梯度累积与批量 KV-cache GRPO，将原本单卡 21.5GB 峰值压进 8GB 消费级显卡（实测峰值 4.4~5.4GB）。

---

## 二、简历 STAR 写法模板（中英双版，100% 真实实测数据）

### 中文版（投递字节跳动 / TikTok 搜广推算法实习）
**AutoGenRec-Evo：面向短视频与广告混排的自进化生成式推荐与 Multi-Agent Auto Research 系统**
- **Situation & Task**：针对短视频推荐+广告混排多目标冲突（时长、eCPM、负反馈护栏）及人工调优 SFT/RL 后训练周期长的痛点，在真实 **KuaiRand-Pure**（7,551 视频/广告、`NORMAL`/`AD` 双流与 `is_rand=1` 无偏随机曝光日志）上构建「生成式混排 + Multi-Agent 自主科研」双闭环系统。
- **Action**：
  1. **生成式混排基座与后训练（内环）**：仅用训练集重算统计特征防穿越，设计 3 层 RQ-VAE + 去重码将 7,551 视频量化为带 `<ORG>`/`<AD>` 前缀的 Semantic ID（**Codebook 利用率 99.2%、原始碰撞率 4.59%、重建 MSE 0.001223**）；构建 19.3M Decoder-only 模型与 Trie 约束混排解码，打通 SFT → DPO / GRPO 多目标对齐，并通过 KV-cache 批量 Rollout 与 `bf16` 梯度累积将峰值显存从 21.5GB 压至 **5.4GB（P0）/ 4.4GB（A3）**，在单张 **RTX 5060 Ti 8GB** 上实现 **0 OOM、0 元租卡成本**全流程训练。
  2. **Multi-Agent Auto Research 与安全 Harness（外环）**：基于 `gemini-3.5-flash-lite` 编排 Brainstorm / Coding / Evaluation / Reflection 四角色闭环，结合 Episodic Memory、3 次同质失败 Loop-Detection 强制换向与 SkillLibrary 去重沉淀实现自进化；构建外部 Git 锚点（`v0.1-p0`）+ SHA256 只读评测区 + 双层 `config_overrides` 白名单校验，100% 拦截评测篡改与配置注入刷分。
- **Result**（真实 KuaiRand-Pure，`seed=42` 实测）：
  - **混排业务收益**：全部通过广告占比与负反馈硬护栏；仿真 AB 综合效用（Composite Utility）从 `GenRec-SFT` 的 **8.3005**（`NDCG@10=0.0382`, `eCPM=0.968`）经 DPO（**18.6343, +124.5%**）、GRPO（**27.7364, +234.2%**）进一步由 AutoGenRec-Evo（A3）演进至 **28.3981**（较 SFT **+242.1%**，较传统多任务判别式基线 `PLE` **23.0999** 提升 **+22.9%**；`WatchTime=253.87`, `Sim-eCPM=3.842`, `Hate Rate=0.001566`）。
  - **Agent 自进化与可靠性**：完成 **39 轮**真 LLM 四消融实验（`A0 Random` 27.3302 / `A1 No-Reflection` 27.2413 / `A2 No-Skill` 27.6799 vs `A3 Full` **28.3981**）；`A3` 是唯一后半程有效命中率破零的架构（**Late Keep Rate 12.5%** vs 其余三组 **0.0%**，Overall Keep Rate **26.7%**），自主沉淀高复用技能 `skill_4d317c01`（3 次命中、平均增益 `+0.2705`），并在第 10 轮触发死循环检测换向后于第 12 轮单轮跃升 `+0.5605`；**39/39 轨迹回放 100% 零偏差通过**。

### English Version (TikTok — Agentic Rec × Auto Research Intern)
**AutoGenRec-Evo: Self-Evolving Generative Mixed-Ranking & Multi-Agent Auto-Research System**
- **S/T**: Built a dual-loop autonomous research system on real **KuaiRand-Pure** (7,551 `NORMAL`/`AD` videos with `is_rand=1` unbiased MAR logs) to automate post-training optimization for multi-objective generative mixed-ranking under strict ad-load and negative-feedback guardrails.
- **Action**:
  1. **Generative Mixed-Ranking & Post-Training**: Tokenized 7,551 videos via leak-free 3-layer RQ-VAE Semantic IDs with `<ORG>`/`<AD>` prefixes (**99.2% codebook utilization, 4.59% raw collision rate, 0.001223 recon MSE**); trained a 19.3M Decoder-only model with Trie-constrained mixed decoding and SFT → DPO/GRPO alignment; reduced peak VRAM from 21.5GB to **5.4GB (P0) / 4.4GB (A3)** via `bf16` grad accumulation and batched KV-cache GRPO rollouts, running end-to-end on a single **8GB RTX 5060 Ti** with **0 OOM and $0 cloud rental cost**.
  2. **Multi-Agent Harness & Self-Evolution**: Orchestrated Brainstorm, Coding, Evaluation, and Reflection agents (`gemini-3.5-flash-lite`, `reasoning_effort=low`) with Episodic Memory, 3-strike Loop-Detection, and reusable Skill distillation; enforced anti-reward-hacking via external Git anchor (`v0.1-p0`) + SHA256 locked evaluation and dual-layer config-override whitelisting.
- **Result** (Real KuaiRand-Pure, 1-seed `seed=42`, all guardrails passed): Improved Simulated-AB Composite Utility from **8.3005** (`GenRec-SFT`, `NDCG@10=0.0382`, `eCPM=0.968`) → **18.6343** (`DPO`, **+124.5%**) → **27.7364** (`GRPO`, **+234.2%**) → **28.3981** (`Ours A3`, **+242.1%** vs. SFT, **+22.9%** vs. `B0 PLE` **23.0999**; `WatchTime=253.87`, `eCPM=3.842`, `Hate=0.001566`). Across **39 real-LLM ablation rounds**, `A3` outperformed `Random` (27.3302), `No-Reflection` (27.2413), and `No-Skill` (27.6799), achieving the only non-zero **Late Keep Rate (12.5% vs. 0.0%; Overall 26.7%)**, distilling verified skill `skill_4d317c01` (`success_count=3`, `avg_gain=+0.2705`), escaping a local plateau via R10 Loop-Detection for a `+0.5605` breakthrough at R12, with **39/39 deterministic replay PASS**.

---

## 三、面试官高频深挖 TOP 8 追问与硬核回答要点

1. **Q1：为什么混排要用「RQ-VAE Semantic ID + Decoder-only 自回归」，相比传统 PLE + 规则混排优势在哪？真实 7.5K 视频碰撞与非法 ID 表现如何？**
   - **答**：传统 `B0 PLE` 受限于热门粗排截断且逐点独立打分，难以建模整屏**跨槽位外部性**（广告前后的注意力转移与连出疲劳）；生成式混排将 `<ORG>`/`<AD>` 统一进 5-token SID `[type, c0, c1, c2, c3]` 端到端联合生成，真实 KuaiRand-Pure 实测 `Ours A3` Utility **28.3981** 显著反超 `B0 PLE`（**23.0999, +22.9%**）。真实 7,551 视频上 3 层 RQ-VAE **Codebook 利用率达 99.2%、原始碰撞率仅 4.59%、重建 MSE 0.001223**（第 4 位 `c3` 确定性去重兜底）；非法 ID、重复视频及连出广告由 **Prefix-Tree（Trie）状态机掩码** 100% 硬屏蔽。

2. **Q2：DPO 和 GRPO 在推荐混排后训练里的本质差异是什么？真实数据上为什么 GRPO 远超 DPO？**
   - **答**：混排奖励（总时长 + eCPM - 负反馈惩罚 - 广告占比越界）定义在**整条 10-item 列表（Slate）**上。离线 DPO 仅在静态偏好对上拉大隐式边界，易产生 Off-policy 偏移；GRPO 对同一用户在线采样 $G=8$ 条合法混排列表，用组内标准化优势 $(r-\mu)/\sigma$ 替代 Critic 网络，配合非负 Schulman $k_3$ KL 锚定 SFT 参考策略。真实 KuaiRand-Pure 实测 Utility 从 `SFT 8.3005` → `DPO 18.6343 (+124.5%)` → `GRPO 27.7364 (+234.2%)`，经外环进化达 **28.3981 (+242.1%)**，`eCPM` 从 `0.968` 跃升至 `3.842` 且 `Hate` 压至 `0.001566`。

3. **Q3：后训练 Reward 与离线 SimAB 都用了冻结 User Simulator，怎么防止同源模拟器 Reward Hacking？**
   - **答**：三层隔离与正则：(1) **数据互斥防穿越**：视频统计特征仅由 `train_df` 重算，`is_rand=1` 随机曝光日志按时间互斥切分为 `rand_cal`（校准模拟器，`val_loss=2.5477`）与独立无偏 `rand_ope`；(2) **KL 与疲劳物理约束**：深拷贝冻结 `ref_policy` 施加 KL 惩罚，模拟器内置广告密度与连出指数疲劳衰减；(3) **硬护栏一票否决**：`ad_ratio ∈ [0.10, 0.20]` 与 `hate_rate` 零劣化硬约束，违背即直接 `DISCARD` 回滚。

4. **Q4：LLM Agent 自动跑实验很容易偷懒或作弊（改评测代码、注入评测权重），你的 Harness 怎么从工程上彻底封死？**
   - **答**：历经红蓝对抗审计建立**四层纵深防御**：(1) **路径与 AST 沙箱**：`CodingAgent` 拦截路径穿越、非白名单文件与非法语法；(2) **防双篡改外部锚点**：即便同时改 `eval_locked/` 与本地 `manifest.sha256.json`，`EvaluationAgent` 也会比对外部只读 Git Tag（`v0.1-p0`）树哈希拦截（真实 39 轮跑批后 `eval_locked` 相对 `v0.1-p0` 零改动）；(3) **双层配置防注入**：封堵通过 `config_overrides` 改写 `simulator.utility_weights` 的漏洞，`CodingAgent` 仅放行 `posttrain.*`/`genrec.*`，`EvaluationAgent` 二次校验不可变段零漂移；(4) **Git 原子回滚与确定性回放**：追踪 `best_commit` 自动 `git reset --hard`，39/39 轮轨迹回放 100% 零偏差通过。

5. **Q5：怎么证明你的 Multi-Agent 是「真自我进化（Self-Evolving）」，而不是真 LLM 随机瞎猜碰运气？**
   - **答**：用**真实 `gemini-3.5-flash-lite` 39 轮四消融硬证据**说话：`A0 Random`（27.3302）、`A1 No-Reflection`（27.2413）、`A2 No-Skill`（27.6799）在后半程全部陷入停滞（**Late Keep Rate 均为 0.000**，`Skills=0`）；唯独 `A3 Full` 冲上 **28.3981**（**Late Keep Rate 0.125，Overall 0.267**）。核心归功于两大机制实测生效：一是沉淀出跨轮复用的真实技能卡 **`skill_4d317c01`**（3 次成功、平均增益 `+0.2705`）；二是在 **R10 连续受阻时触发 Loop-Detection** 强制跨类别切换探索方向，直接在 **R12 单轮突破 +0.5605** 跳出局部最优。

6. **Q6：为什么在前期审计时连「第 7 位小数舍入」和「全周期统计特征」都要当成 Blocker 拦下来？当前实验有什么统计局限？**
   - **答**：多轮自动进化会放大一切评测漏洞：拼接 KuaiRand 全周期视频统计表会导致未来爆款穿越；而 `best_state.json` 6 位舍入与未舍入 `hate_rate` 做 `1e-12` 比较曾导致同分布 ~50% 概率误杀回滚。根除这些噪声后才有了真实 39 轮 0-mismatch 闭环。同时我们在面试中**如实交代边界**：当前真实 GPU 结果为 `seed=42` 单 seed 验证（受限于快速迭代周期），但框架已完成 3-seed `mean±std`、变长曲线对齐与断点续跑开发（31/31 单测通过），随时可补齐多随机种子显著性检验。

7. **Q7：生成式自回归 + GRPO 采样通常很吃显存，你们是怎么在单张 8GB 消费级显卡（RTX 5060 Ti）上 0 元跑通全流程的？**
   - **答**：两项底层优化把 21.5GB 峰值硬生生压进 8GB：(1) **显存削峰**：开启 CUDA `bf16` AMP（激活 SDPA 高效内核）+ 梯度累积 + 8G 适配批大小，全流程峰值显存仅 **5.4 GB（P0） / 4.4 GB（A3）**，全程 **0 OOM**；(2) **批量 KV-cache GRPO**：将串行逐分支 Trie 采样与打分重构为**上下文共享 Prefill + 4 步批量 KV-cache Trie 采样 + `G` 路并行单次前向 log-prob**，单用户前向从 ~416 次骤降至 9 次，使本地单张 8G 显卡 **0 元租卡费**即可高效跑完真实 7.5K 视频与 39 轮真 LLM 消融。

8. **Q8：如果把这套系统搬到 TikTok 真实亿级视频/广告库与线上混排生产环境，最大的 Gap 在哪？你会怎么演进？**
   - **答**：三步工业级演进：(1) **动态词表与新广冷启动**：从静态特征 RQ-VAE 升级为**多模态内容编码器驱动的在线 RQ-VAE/FSQ + 增量 Trie 热更新**；(2) **在线低延迟推理（<15~20ms）**：借鉴 OneRec-V2 轻量化 Context 编码，结合 Speculative Decoding 或多槽位并行解码压缩混排 RT；(3) **Sim-to-Real 与代码级进化**：将静态 PLE 模拟器升级为融合线上 Shadow AB / Interleaving 反馈的持续校准世界模型，并将外环从受控 Config 搜索平滑扩展至带灰度流量护栏的受控 AST 算子/Loss 代码级自动进化。
