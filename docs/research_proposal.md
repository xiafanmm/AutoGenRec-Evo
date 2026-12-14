# TikTok「Agentic Rec × Auto Research」对口项目方案：AutoGenRec-Evo

> **项目定位**：面向搜广推混排场景的「生成式推荐 + Multi-Agent 自主科研（Auto Research）」双闭环自进化系统。在 **200 元（约 185 个 RTX 4090 GPU-hours，按 1.08 元/卡时计）** 预算内，以公开短视频+广告数据 **KuaiRand-Pure** 完整跑通，产出可直接写入简历的离线 + 仿真 AB 收益与研发提效指标。

---

## 一、主推方案与备选方案对比

| 维度 | **主推：AutoGenRec-Evo**（生成式混排 + 双闭环 Multi-Agent Auto Research） | 备选 A：Multi-Agent 传统精排/混排 AutoML（MMoE/PLE + 超参搜） | 备选 B：纯 LLM 文本推理推荐 Agent + Prompt 自优化 |
| :--- | :--- | :--- | :--- |
| **核心范式** | RQ-VAE Semantic ID + Decoder-only 生成式混排 + SFT/DPO/GRPO 后训练；Multi-Agent 自动改代码/搜参/调后训练并进化 Harness 记忆与 Skill | 传统多目标判别式模型（MMoE/PLE/DLRM），Agent 仅搜索网络宽度、Loss 权重、学习率 | 用 LLM 直接读文本做推荐排序，Agent 自动迭代 Prompt/Few-shot |
| **JD 贴合度** | **★★★★★**（同时命中生成式推荐、SFT/RL 后训练、混排、Multi-Agent Auto Research、Harness/Memory/Skill 进化） | ★★★☆☆（缺生成式推荐与 SFT/RL 后训练，易被当成传统 AutoML/NAS） | ★★☆☆☆（偏对话/文本推荐，脱离搜广推工业特征、多目标混排与训练代码自动迭代） |
| **简历区分度** | **极高**：结合 OneRec/TIGER 生成式推荐范式与 Karpathy `autoresearch` 工程护栏，兼具算法深度与 Agent Infra 亮点 | 中：同类传统精排搜参项目较多，创新壁垒弱 | 低：在线延迟不可落地，面试易被追问吞吐与多目标对齐问题 |
| **185 卡时稳妥度** | **高**：KuaiRand-Pure 词表约 7.5K 视频，20M~40M Decoder 单次实验仅 8~15 分钟，4 卡并行可跑 80+ 轮有效迭代 | 高：判别式模型更快，但实验故事单薄 | 中：推理 API 费用高且难以复现稳定增益 |
| **核心风险与对策** | 风险：Agent 改代码崩溃或 Reward Hacking。对策：只读评测 Harness + Git 沙箱回滚 + 静态安全检查 | 风险：收益天花板低，难以体现「提出假设-实现-验证-学习」深度 | 风险：与真实搜广推广告混排脱节 |

**选择 AutoGenRec-Evo 的理由**：(1) 精准踩中 2025–2026 工业界最核心趋势（OneRec/TIGER 生成式推荐 + GRPO/DPO 后训练 + Agentic Auto Research）；(2) 在 185 卡时内可稳定支撑「基座训练 + 4 卡并行 60~80 轮 Auto Research 迭代 + 完整消融」；(3) 能同时讲清**业务指标增益**与**Agent 自主研发效率/进化能力**两条简历主线。

---

## 二、主推方案核心架构：双闭环自进化系统

```mermaid
flowchart LR
  subgraph Outer["外环：Multi-Agent Auto Research & Harness 进化"]
    B["Brainstorm Agent\n(读业务目标+历史记忆->提假设)"] --> C["Coding Agent\n(Git分支改代码/配置+单测)"]
    C --> E["Evaluation Agent\n(调用锁定Harness->离线+仿真AB)"]
    E --> R["Reflection Agent\n(归因失败/收益->沉淀Memory&Skill)"]
    R -->|更新策略与技能库| B
  end
  subgraph Inner["内环：生成式推荐与多目标后训练"]
    T["RQ-VAE 量化\n(Video+Ad -> Semantic ID)"] --> SFT["Decoder-only SFT\n(自回归生成混排序列)"]
    SFT --> RL["DPO / GRPO 后训练\n(Click+WatchTime+AdRev-Hate)"]
  end
  C -->|修改结构/超参/Reward/后训练| Inner
  Inner -->|输出指标与轨迹| E
```

### 2.1 内环：生成式推荐与多目标混排后训练
1. **Semantic ID 词表（RQ-VAE）**：融合 KuaiRand-Pure 视频基础特征、统计特征、内容标签与 `video_type`（`NORMAL` vs `AD`）构造稠密向量，经 3 层 RQ-VAE（每层 codebook=256，总编码空间 $256^3$，附带碰撞去重码）生成离散 Semantic ID `[c0, c1, c2, c3]`，并显式注入 `<ORG>` / `<AD>` 类型控制 token。
2. **Decoder-only 自回归混排基座**：轻量 Transformer Decoder（基线约 25M 参数，6~8 层，d_model=384），输入用户历史交互序列 + 场景上下文，采用 Prefix-Tree 约束解码（Trie-Constrained Beam Search）自回归生成 Top-K 混排列表（如 K=10，含自然视频与广告插槽）。
3. **SFT + DPO / GRPO 多目标后训练**：
   - **SFT 阶段**：在高质量正向交互序列上做 Next-SID Prediction。
   - **偏好/强化对齐阶段**：支持 **DPO**（基于离线 Reward Model 构造 Chosen/Rejected 混排列表对）与 **GRPO**（对同一用户上下文采样 $G=8$ 条候选混排列表，按复合业务奖励做组内相对优势归一化，无需 Critic 网络）。
4. **Agent 可搜索空间（白名单受控修改）**：
   - **模型结构**：Attention 变体（RoPE/GQA/SwiGLU）、MoE 层配置、Prefix-Tree 温度与长度惩罚、Ad-slot 位置偏置模块。
   - **训练超参**：学习率调度、Weight Decay、Batch Size、KL 惩罚系数 $\beta$、GRPO Group Size 与 Clip 范围。
   - **后训练策略**：SFT→DPO vs SFT→GRPO 切换、复合 Reward 权重（点击、长播时长、广告收入、负反馈 `hate` 惩罚）、难负样本采样比例。

### 2.2 外环：Multi-Agent Auto Research 与 Harness 进化
1. **四角色协作编排**：
   - **Brainstorm Agent**：读取当前最优指标、失败归因库（Failure Memory）与已沉淀 Skill，提出结构化假设（`Hypothesis Card`：动机、改动点、预期指标变化、风险）。
   - **Coding Agent**：在独立 `git worktree` 中修改白名单训练/模型文件，执行语法检查与 2-step smoke test 后提交实验任务。
   - **Evaluation Agent**：在**只读锁定的 Eval Harness** 上执行离线指标 + 仿真 AB 评测，记录吞吐、显存、loss 曲线与多目标帕累托前沿；超过单次时间预算（如 12 分钟）自动截断。
   - **Reflection Agent**：对比假设与实测指标，将有效改进合并进主分支（Keep），无效或违规实验自动 `git revert`（Discard）；提炼可复用经验写入 **Episodic Memory**，并将高频验证有效的改动模式封装为 **Skill**（如 `grpo_kl_annealing`、`ad_density_penalty_tuning`）。
2. **Harness 安全与防作弊护栏（生产安全平衡）**：
   - **只读锁定评测区**：`eval/`、`simulator/`、验证集与测试集切分脚本设为只读（权限锁定 + SHA256 校验），Coding Agent 无权修改，彻底杜绝 Reward Hacking 与数据泄漏。
   - **确定性回放（Eval Replay）**：每次实验落盘 `git commit + config.yaml + seed + metrics.json + trajectory.jsonl`，支持一键回放任意历史决策链。
   - **防死循环与成本熔断**：连续 3 轮同质失败触发 Loop-Detection 强制切换探索方向；全局 GPU-hour 计数器达预算阈值自动降级或暂停。

---

## 三、TikTok JD 关键词一一映射表

| TikTok JD 核心要求 | AutoGenRec-Evo 对应模块与可验证产物 |
| :--- | :--- |
| **推荐与广告业务场景（混排/多目标）** | KuaiRand-Pure 原生包含 `NORMAL`/`AD` 双流与 12 维反馈，模型显式做有机视频与广告混排，联合优化 CTR、WatchTime、Ad Revenue 与负反馈（Hate）护栏 |
| **离线 + 仿真 AB 指标验证** | 离线指标（NDCG@10、HR@10、AUC）+ 基于随机曝光日志（`is_rand=1`）标定的无偏用户仿真器（Simulated AB：留存/总时长/eCPM/负反馈率） |
| **自主提出假设（结构/超参/SFT/RL）** | Brainstorm Agent 在结构、超参、DPO/GRPO 后训练策略三层空间内生成带理由的 `Hypothesis Card` |
| **自动改代码 → 发起实验 → 读指标 → 复盘** | Coding → GPU 队列调度 → 只读 Eval Harness → Reflection 自动 Keep/Revert，完整 Git 历史与实验账本可追溯 |
| **Agent Harness / Runtime（上下文/长程/记忆/Skill）** | 分层上下文压缩（只注入 Top-K 历史实验摘要）、Episodic Memory + 失败案例库、动态沉淀可复用 Skill 库、时间/费用熔断与沙箱护栏 |
| **评测与回放 / 探索性与生产安全平衡** | SHA256 锁定 Eval Harness + `trajectory.jsonl` 全链路回放 + 广告负反馈/合规硬约束（超阈值直接拒绝上线） |
| **Multi-Agent 协作** | Brainstorm / Coding / Evaluation / Reflection 四角色解耦协作 + 4 卡并行分支探索 |
| **从「能执行」走向「自我修正、自我进化」** | 消融证明：引入 Reflection + Memory/Skill 后，后期实验有效命中率（Keep Rate）提升、收敛所需 GPU-hours 显著下降 |

---

## 四、数据集选型与仿真 AB 评测设计

### 4.1 数据集选型：KuaiRand-Pure（首选）
- **规模与字段**：27,285 用户、7,551 候选视频、~143.7 万条标准交互日志 + ~118.6 万条**均匀随机曝光日志（`is_rand=1`）**；自带 `video_type`（`NORMAL` / `AD`）与 12 维真实工业反馈（`click`、`like`、`long_view`、`play_time`、`hate`、`follow`、`comment` 等）。
- **为何优于 KuaiRec / Amazon / MovieLens**：(1) 原生含广告类型字段与负反馈 `hate`，直接支撑「推荐+广告混排」与护栏约束；(2) 随机曝光日志 `is_rand=1` 是构建**无偏离线评测（OPE）与仿真 AB 环境**的黄金标准；(3) 7.5K 词表大小完美匹配 185 卡时预算，单次训练快、迭代轮次足。

### 4.2 预处理与仿真 AB 评测（User Simulator）
1. **数据切分（严格防时间穿越）**：按时间戳切分 Train（前 70% 标准日志）、Val（中间 15%）、Test（后 15%）；`is_rand=1` 随机日志独立用于校准无偏 Reward Model 与最终无偏测试集。
2. **离线仿真 AB 环境（Simulated AB Harness）**：
   - 在 `is_rand=1` 与历史日志上训练一个冻结的 **Multi-Task User Simulator**（轻量 PLE/DCN 模型，预测给定用户历史与曝光列表下每个位置的 $P(\text{click})$、$\mathbb{E}[\text{play\_time}]$、$P(\text{hate})$ 及广告点击收益 `eCPM_proxy`），并引入**广告密度疲劳衰减项**（连续或高密度插入广告会显著抬升 `hate` 概率与退出率）。
   - **在线仿真 Rollout**：输入测试用户状态，生成式推荐模型输出 Top-10 混排列表 → User Simulator 逐槽位反馈点击、时长、广告收入与负反馈 → 统计**总有效时长（WatchTime）、广告模拟收入（Sim-eCPM）、负反馈率（Hate Rate）与综合业务效用（Composite Utility）**，并以双侧 Bootstrap 检验计算 95% 置信区间，模拟真实 AB 放量决策。

---

## 五、算力与费用规划（预算上限 200 元 / 185 个 4090 卡时）

> 计价基准：RTX 4090 **1.08 元/卡时**，总上限 **200 元（185.18 卡时）**。支持 4 卡并行加速外环多分支 Auto Research 探索（缩短墙钟时间至 2~3 天）。

| 阶段 | 任务内容 | 预计配置 | 预计卡时 | 预计费用（元） | 占比 |
| :--- | :--- | :--- | ---: | ---: | ---: |
| **1. 数据与仿真器** | 特征工程 + RQ-VAE 词表训练（含碰撞调优）+ 冻结 User Simulator 训练与校准 | 1×4090 | 10 h | 10.80 | 5.4% |
| **2. 基座与 Baseline** | SASRec/PLE 判别式基线 + GenRec-SFT 基座 + 人工调优 DPO/GRPO 基线 | 2×4090 | 22 h | 23.76 | 11.9% |
| **3. Auto Research 主探索** | 4 卡并行运行 80 轮自主迭代（每轮 10~12 分钟训练+评测，含结构/超参/后训练搜索） | 4×4090 | 64 h | 69.12 | 34.6% |
| **4. 核心消融与复现** | 3 组 Agent 消融（无 Reflection / 无 Skill 记忆 / 单 Agent 随机搜，各 25~30 轮）+ 最佳模型 3-seed 复现 | 4×4090 | 44 h | 47.52 | 23.8% |
| **5. 调试与容错缓冲** | 环境搭建、代码联调、OOM/超时重试、最终回放复验（占总预算 ~24%） | 1~2×4090 | 45 h | 48.60 | 24.3% |
| **合计** | **全流程端到端交付（含完整消融与缓冲）** | **1~4×4090** | **185 h** | **199.80** | **100.0%** |

*注：LLM API 调用费（Brainstorm/Coding/Reflection）单独走低成本 API 或本地/轻量模型，通过上下文摘要压缩控制单轮 token 消耗，不影响 GPU 预算。*

---

## 六、核心实验设计与简历量化指标

### 6.1 对比 Baseline 与消融矩阵（供「算法实现」与「算法测评」对齐）
1. **模型侧（证明生成式混排 + 后训练有效）**：
   - `B0`：传统多目标判别式基线（PLE + 规则混排插槽）。
   - `B1`：GenRec-SFT（RQ-VAE + Decoder-only 自回归生成，无后训练）。
   - `B2`：GenRec-Human-RL（人工经验调参的 SFT + DPO/GRPO 混排基线）。
   - `Ours`：AutoGenRec-Evo 自动搜索迭代出的最优模型与后训练配置。
2. **Agent 侧消融（证明「自我修正与自我进化」而非盲目堆算力）**：
   - `A0 (Random / Grid)`：无 Agent 语义推理，同等 GPU 预算随机搜参。
   - `A1 (No-Reflection)`：仅 Brainstorm + Coding + Eval，不做失败归因与 Keep/Revert 记忆更新。
   - `A2 (No-Skill)`：有 Reflection 日志，但不做结构化 Skill 沉淀与复用。
   - `A3 (Full AutoGenRec-Evo)`：完整四角色协作 + Episodic Memory + Skill 进化 + 安全护栏。

### 6.2 简历可直接呈现的量化指标口径
- **离线推荐指标**：`NDCG@10`、`HR@10`、无偏随机集（`is_rand=1`）`IPS-NDCG@10`。
- **仿真 AB 业务指标**：综合业务效用（`Composite Utility`）、人均有效播放时长（`Sim-WatchTime`）、广告模拟收入（`Sim-eCPM`），以及硬护栏指标（`Hate Rate` 涨幅 $\le 0\%$、广告占比约束在 $[10\%, 20\%]$）。
- **Agent 研发效率与进化指标**：
  - **Keep Rate（有效实验命中率）**：对比前 20 轮 vs 后 20 轮（验证 Skill/Memory 带来后程命中率提升）。
  - **Time-to-Target**：达到同等业务效用相比人工调优 / 随机搜索节省的 GPU-hours 与人工介入次数。
  - **Safety & Replay**：Eval Harness 篡改/违规拦截率 100%、历史最优解 100% 一键复现。

---

## 七、MVP 分阶段路线图与「算法实现」启动清单

### 7.1 分阶段路线图（P0 → P1 → P2）
- **P0（最小闭环跑通，约 35 卡时）**：完成 KuaiRand-Pure 预处理、RQ-VAE Semantic ID 生成、冻结 User Simulator 标定、GenRec-SFT 基座与只读 `eval_harness.py`；跑通单卡 5 轮基础 Auto Research（改配置→训练→评测→Git Keep/Revert）。
- **P1（多目标后训练 + 四角色协作，约 80 卡时）**：接入 DPO/GRPO 混排后训练与白名单代码修改空间；上线 Brainstorm/Coding/Evaluation/Reflection 四角色、Episodic Memory、Skill 库与 4 卡并行队列，完成 60~80 轮主探索。
- **P2（消融、回放与简历产出，约 70 卡时含缓冲）**：补齐 `B0~B2` 与 `A0~A2` 消融对比、3-seed 复现、轨迹回放报告与可视化（帕累托前沿图、Keep Rate 进化曲线、典型 Agent 自我修正 Case Study）。

### 7.2 交给「算法实现」启动的第一步清单
1. **初始化工程目录与只读隔离**：创建 `data/`、`models/rqvae/`、`models/genrec/`、`posttrain/`、`agent_harness/`，并将 `eval_locked/`（离线指标 + User Simulator + 切分校验）配置为独立只读模块及 SHA256 校验脚本。
2. **下载并预处理 KuaiRand-Pure**：生成按时间切分的序列化交互文件（保留 `video_type`、`play_time`、`click`、`hate` 等核心列）及 `is_rand=1` 无偏评测集。
3. **打通 P0 最小基线**：先跑通 3 层 RQ-VAE 词表（校验 codebook 利用率 $>85\%$、碰撞率 $<5\%$）与冻结 User Simulator，输出第一版 `metrics_schema.json` 供后续 Eval Agent 统一解析。
4. **实现 1 轮最小 Harness 闭环**：编写 `run_experiment.py`（支持时间熔断、自动记录 `git commit + config + metrics.json`、失败自动 `git revert`），为外环 Multi-Agent 接入打好底座。
