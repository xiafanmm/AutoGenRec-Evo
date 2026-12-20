# 工业界推荐系统实战 Trick 调研与 AutoGenRec-Evo v1.0 落地借鉴清单

> **调研来源**：[`jhljx/RecSys-Industrial-Book`](https://github.com/jhljx/RecSys-Industrial-Book)（全书 25 章、260 张工业概念卡与 3 份线上排障案例，临时浅克隆研读后已彻底清理）
> **对标基线**：`AutoGenRec-Evo v1.0.0-frontier-verified`（KuaiRand-Pure 实测：`v0.7 GRPO = 31.60`、`Rec-TTS N=32 = 32.23`、`MAP-Elites Max TailCov@10 = 0.0069 / HV = 0.0808`、`5-Turn Horizon GRPO LTV = 70.82 (+52.84%)`、`Scaling Law Loss R² = 0.9872`）
> **硬红线**：所有落地建议均严守 `eval_locked/` 零改动（`git diff v0.1-p0 -- eval_locked/` 恒为空）与单卡 L4/4090 显存预算约束。

### 调研覆盖全景图（7 大专题 × 原书章节映射）

| 调研专题 | 原书核心章节与概念卡 | v1.0.0 对齐度 | 优先补齐方向 |
| :--- | :--- | :---: | :--- |
| 生成式推荐 / Semantic ID | `ch09` (`rq-vae`, `semantic-id`, `DIGER/ETEGRec/UniSID`) | 高 | 坚持两阶段冻结码本 + 补版本契约 (`#8`) |
| 多目标融合 / 分数校准 | `ch06/08/21/23/25` (`score-calibration`, `UMRE`, `D2Q/D2Co`) | 中 | 分群 PCOC 校准 + 值序融合 (`#2`)、时长去偏 (`#5`) |
| 负反馈 / 混排 / 广告生态 | `ch07/08/20` (`mixed-ranking`, `load-pid`, `positive-negative-seq`) | 中高 | 显式负反馈序列 token (`#4`)、Anti-Windup PID (`#6`) |
| 长尾冷启动与多样性 | `ch02/07/19/24` (`MMR/DPP/SSD`, `POSO`, `PEPNet`, `user-group-bias`) | 偏低 | 解码期 Prefix-MMR+配额 (`#1`)、Gate NU (`#3`) |
| 特征工程与训练/推理 Trick | `ch11/15/17/22/24` (`PFD`, `LHUC`, `COPR`, `overload-control`) | 中 | Dynamic-N 预算早停 + COPR 排序对齐 (`#7`) |
| 在线强化学习 / 多轮留存 | `ch16/28` (`rl-recsys`, `safe-exploration`, Session MDP) | 高 | 会话广告负载 PID 软调 (`#6`) 配合硬配额兜底 |
| 系统工程与离在线一致性 | `ch02/03/16/17`, `cases/` (`point-in-time-join`, `version-consistency`) | 中高 | 原子化 Release Manifest 强校验 (`#8`) |

---

## 一、我们已对齐的工业界最佳实践（面试直接对标背书）

`AutoGenRec-Evo v1.0.0` 已原生对齐原书多条核心工业主线，面试时可直接按章节对标背书：

| 工业界最佳实践（原书出处） | 工业痛点与核心原则 | `AutoGenRec-Evo v1.0.0` 已落地实现与实测背书 |
| :--- | :--- | :--- |
| **语义 ID 离散化与合法解码** (`ch09 §9.3–9.5`) | 码本坍缩、ID 碰撞与生成非法 ID 导致不可服务 | `models/rqvae/model.py` 实现 4L 末层 Sinkhorn RQ-VAE（利用率 **`99.71%`**、原始碰撞 **`1.42%`**）；`models/genrec/trie.py` GPU 向量化 Trie 掩码实现 100% 合法解码 |
| **渐进共享多目标网络 PLE** (`ch12 §12.4.2`, `ch21`) | 多任务共享底层发生跷跷板/负迁移 | `eval_locked/user_simulator.py` 与 `models/baselines/ple_rerank.py` 采用 PLE 共享+专属专家同时建模 `click/play/hate/ecpm` |
| **列表级重排与混排价值评估** (`ch07 §7.4`, `ch08 §8.4–8.5`) | 单点最高分之和不等于列表最优，需显式建模位置与广告疲劳 | `models/tts/verifier.py` 独立训练 2L Transformer `SlateProcessVerifier`，驱动 Best-of-N (`N=1→32`) 严格单调增效 **`+0.6303`** 且厌恶降 **`-13.2%`** |
| **Point-in-time 防穿越与曝光纠偏** (`ch16 §16.1`, `ch19 §19.2/19.8`) | 未来统计量泄露、级联曝光偏差导致离线虚高 | `data/preprocess.py` 严格按时间戳 70/15/15 切分 + 仅用 `train` 拟合 Z-score/物品统计；`is_rand=1` 无偏流量严格切分为 `rand_cal` 与 `rand_ope` |
| **反 Goodhart 评估与不可变契约** (`ch03 §3.1–3.3`, `ch17 §17.6`) | 单一离线指标失真、评测口径漂移 | `eval_locked/verify_harness.py` SHA256 锁死评测与 5/5 护栏；`eval_judge_b/` 异构 `DCNv2+ResGLU` 盲审验证跨柱秩相关 **`ρ = 1.0000`** |
| **受限动作空间多轮 Session RL** (`ch28 §28.4/28.6/28.9`) | 短视单页优化透支用户留存；无约束 RL 动作空间爆炸 | `eval_multiturn/horizon_grpo.py` 将动作解耦为安全广告配额 `{0,1,2}` + 会话状态适配器，3-Seed 实现 5 轮 **LTV `+52.84%`**、**`Ret_5 +52.28 pp`** |
| **供给生态与质量-多样性探索** (`ch02 §2.5`, `ch28 §28.7`) | 消费侧单目标挤压长尾供给，导致马太效应 | `agent_harness/map_elites.py` 通过 2D 精英网格 + `M5_tail_diversity` 打破 `TailCov@10 = 0.0` 塌缩，产出 4 个护栏全过 Pareto 精英 |

### 面试高频对标话术（结合原书“工程检查点”）
- **为什么采用“两阶段冻结 Sinkhorn RQ-VAE + Trie”而非一阶段端到端可微 ID？** 对标 `ch09 §9.6`：一阶段方案在更新物品编码时会破坏历史序列与物品反查映射，工业落地首要保证词表与索引版本稳定；我们用 4L 末层 Sinkhorn 已实现 `99.71%` 利用率与 `1.42%` 原始碰撞，把复杂性留给收益更高的后训练与推理缩放。
- **为什么在单页 GRPO 之外必须引入 5-Turn Session MDP？** 对标 `ch28 §28.4/28.8`：只有存在明确状态转移（跨页广告疲劳 `F_t` 与厌恶记忆 `D_t`）和延迟回报（中途流失 `p_exit`）时 RL 才有本质增量；我们通过受限配额动作 `{0,1,2}` 控住方差，实现 LTV `+52.84%` 且异构盲审 `ρ = 1.0000`。
- **如何证明离线提升不是 Goodhart 过拟合或数据穿越？** 对标 `ch03 §3.1`、`ch16 §16.1`、`ch19 §19.2`：严格时间切分 + `train`-only 统计量 + `rand_cal`/`rand_ope` 隔离 + `eval_locked/` SHA256 不可变锁 + 异构 `DCNv2+ResGLU` Blind Judge B 复核。
- **单页 SFT 效用 (`10.49`) 远低于 B0 PLE (`21.89`) 是否说明生成式不如传统精排？** 对标 `ch09 §9.4`：原书明确指出“Next-Token 交叉熵优化的是历史曝光分布，而非多目标业务效用”；我们的 Pillar D 实测（Loss `R²=0.9872` vs Util `R²=0.5704`）定量复现了该工业现象，并证明必须靠 GRPO 后训练与列表 Verifier 补齐业务对齐。

---

## 二、尚未引入但高 ROI 的 Top 8 工业界 Trick（按 `预期收益 / 落地复杂度` 排序）

针对 `v1.0.0` 实测暴露的四大具体短板——**① `TailCov@10` 仍偏低（SFT `0.0000` / MAP-Elites 仅 `0.0069`）**、**② Rec-TTS `N=32` (`32.23`) 距 `Oracle-3` (`36.03`) 仍有 `~3.8` 分天花板且延迟达 `157.2 ms/u`**、**③ 冷启动用户效用落后（`8.5~9.1`）与时长/负反馈信号粗糙**、**④ 多码本与模型资产缺少原子版本防错配**——提炼以下 Top 8 高 ROI Trick：

### 1. 解码期轻量 Prefix-MMR 多样性打散 + 长尾候选配额（ROI: ★★★★★）
- **出处**：`ch07 §7.5`（MMR/DPP/SSD 多样性打散）、`ch06 §6.5`（精排流量调控与配额）
- **工业痛点与原理**：纯似然 SFT 与效用驱动 RL 天然坍缩到头部高置信物品；工业界不在单点相关性模型里硬塞复杂惩罚，而是在列表生成/重排阶段通过 MMR（相关性与已选集合冗余度的线性权衡）及供给侧长尾配额解耦多样性与相关性。
- **具体改动**：在 `models/tts/search.py`（`score_and_select_best_slate` 及 `_sample_tts_branch_batched_users`）中，直接复用 RQ-VAE 语义 ID 前两层 `(c0, c1)` 前缀重合度或 item latent 余弦相似度作为零额外推理开销的冗余矩阵，叠加 `−γ_mmr · max_sim` 与每页至少 1~2 个 `tier==2`（长尾）候选的软配额；并在 `models/genrec/trie.py` 暴露长尾分支前缀权重接口。
- **预期解决的 v1.0 问题**：**零重训 19.4M 主干**，直接将 `TailCov@10` 从 MAP-Elites 的 `0.0069`（SFT `0.0000`）拉升至 **`0.05+`** 达成原定验收目标，同时控制相关性损失 `< 0.5`。

### 2. 跨业务/分群分数校准（PCOC）+ 值序混合融合（ROI: ★★★★★）
- **出处**：`ch08 §8.2`（分数校准与 PCOC 检查）、`ch25 §25.2.3 & §25.6.2`（值序混合融合 / UMRE 单调变换）
- **工业痛点与原理**：广告 `eCPM`、自然观看时长与厌恶概率量纲异构且随策略迭代发生分布漂移，直接相加会导致某目标主导排序；工业混排先按 `(业务类型 × 活跃分群)` 做单调校准（Platt/Isotonic）并校验 `PCOC ≈ 1.0`，再结合请求内 Rank 次序增强抗尺度漂移鲁棒性。
- **具体改动**：在 `models/tts/verifier.py` 中，为点级教师与 `SlateProcessVerifier` 输出增加基于 `val_interactions.csv` 拟合的分群单调校准层（`ORG/AD × Head/Tail`）与候选集内 Rank 特征输入；同步校验校准曲线避免过拟合 `val`。
- **预期解决的 v1.0 问题**：直接修复 `SlateProcessVerifier` 排序误差导致的 Rec-TTS 天花板瓶颈，推动 `N=16/32` 效用从 **`32.23` 向 `33.5~34.5+`** 逼近（收窄与 `Oracle-3 36.03` 的落差）。

### 3. POSO / PEPNet 轻量先验门控（Gate NU）抗冷启动淹没（ROI: ★★★★☆）
- **出处**：`ch24 §24.1 & §24.3`（POSO 冷启动模块 / PEPNet Gate NU）、`ch19 §19.3`（用户群体偏差）
- **工业痛点与原理**：活跃用户贡献绝大多数训练样本，导致冷启动用户/新物品的弱先验特征在共享层被梯度淹没；工业界不复制整网，而是用极轻量的 `Gate NU = 2 · sigmoid(MLP(先验分桶))` 对共享 Embedding 与隐藏激活做逐通道缩放，且对门控输入施加 `stop_gradient` 防止破坏主干表征。
- **具体改动**：在 `models/genrec/model.py`（`GenRecDecoder` 输入投影与末层 RMSNorm 前）新增 `< 0.5%` 参数量的 `ColdStartGateNU`，输入严格限定为推理期可得特征（历史截断长度分桶 + 静态 `user_feat`），并在 `scripts/run_scaling_law.py` 中按冷/热用户分群验收。
- **预期解决的 v1.0 问题**：定向拉升 Pillar D 暴露的冷启动效用洼地（`Cold Util 8.5~9.1`），并缓解高活跃用户主导 SFT 梯度引发的分群校准偏差。

### 4. 正负反馈双轨序列 Token 编码（显式引入厌恶/短播排斥）（ROI: ★★★★☆）
- **出处**：`ch20 §20.1.5`（正负反馈序列分离）、`ch20 §20.1`（行为反馈对比目标）
- **工业痛点与原理**：仅用正反馈构造序列会让模型对「用户明确点踩/秒划」的品类视而不见；工业界将正反馈（长播/互动）与负反馈（主动厌恶/极短播）通过不同行为前缀标识或独立编码接入序列，使模型同时学到“吸引”与“排斥”边界。
- **具体改动**：在 `models/rqvae/train_rqvae.py` 词表中新增 `<POS>`、`<NEG_HATE>`、`<SHORT_SKIP>` 行为前缀 token；修改 `models/genrec/train_sft.py` 的 `_build_user_token_histories_with_weights`，不再直接丢弃 `hate > 0` 交互，而是保留其作为条件上下文（`targets` 掩码仅在正反馈物品位置计算 Next-SID CE 损失，避免生成负反馈物品）。
- **预期解决的 v1.0 问题**：降低 SFT/GRPO 对用户排斥品类的误推率，进一步压缩 `HateRate`（单页 `< 0.0011`）并提升 5-Turn 会话留存 `Ret_5`。

### 5. D2Q / D2Co 物理时长分桶去偏与异常噪声清洗（ROI: ★★★★☆）
- **出处**：`ch23 §23.4.1 & §23.4.3`（D2Q 时长偏差解耦 / D2Co 有偏噪声时长信号）、`ch19 §19.6`（Duration 偏差）
- **工业痛点与原理**：原始 `play_time` 强依赖于视频物理长度 `video_duration`（长视频天然秒数高），且混杂偶发中断短播与自动播放挂机噪声；工业界按物理时长分桶计算桶内相对播放分位数（D2Q），并区分高完播短视频与噪声长播（D2Co），还原真实兴趣强度。
- **具体改动**：仅修改训练侧 `models/genrec/train_sft.py`（`multi_objective` 样本权重由全局 `q75(play_time)` 改为按 `video_duration` 分位点桶内归一化的完播-时长复合权重，并截断极短误触与超时挂机噪声）及 `models/tts/verifier.py`（点级教师增加物理时长分桶去偏目标）；严禁触碰 `eval_locked/`。
- **预期解决的 v1.0 问题**：消除 SFT/Verifier 对长视频的隐式偏置，提升短中视频的推荐排序精度与跨时长分群的 Utility 增益。

### 6. 窗口化防积分饱和 PID 护栏与流量调控（Load + Anti-Windup PID）（ROI: ★★★★☆）
- **出处**：`ch08 §8.6.2`（混排 Load 与 PID 流量调控）、`ch06 §6.5`（软加权 vs 硬规则分工）
- **工业痛点与原理**：静态拉格朗日步长或纯比例更新（P-only）在分布漂移下易产生稳态残差或控制震荡；工业混排通过滑动窗口统计目标负载偏差 `e_t`，采用带积分限幅（Anti-Windup）与输出裁剪的 PID 控制器平滑调节乘子，且始终保留固定策略兜底。
- **具体改动**：在 `posttrain/evolvable_strategy.py` 中将 `update_hate_multiplier`（及可选 `tail_lambda` 调控器）升级为带状态窗口与积分限幅的离散 PID 更新；在 `eval_multiturn/horizon_grpo.py` 中对多轮广告负载 `ad_ratio` 偏差引入温和 PID 软引导，同时保留 `feasible_quota_mask` 硬边界兜底。
- **预期解决的 v1.0 问题**：降低 `eval_shift/` 分布漂移下的护栏波动与过调损失，使 MAP-Elites 可行解比例与多轮会话留存-变现曲线更平稳。

### 7. 预算感知动态早停（Dynamic-N TTS）+ COPR ΔUtility 分块排序对齐（ROI: ★★★☆☆）
- **出处**：`ch17 §17.1`（超时预算、过载控制与降级兜底）、`ch22 §22.1.3`（COPR 分块采样与 ΔNDCG 排序对齐）
- **工业痛点与原理**：线上 P99 延迟由尾请求决定，对所有请求无差别拉满推理算力极不经济；同时，上游候选筛选与下游重排对齐时，全列表等权 pairwise 损失会被大量易分样本稀释，应按 `ΔUtility/ΔNDCG` 聚焦于影响 Top-K 胜负的关键候选对。
- **具体改动**：
  1. 在 `models/tts/search.py` 实现两级自适应解码：所有用户先跑 `N=4`（实测均值仅 `19.67 ms/u`），若 Top-1 与 Top-2 的 Verifier 得分间隔大于阈值且 `hate_risk < τ_safe` 则直接早停返回；仅对高不确定性或高厌恶风险用户追加采样至 `N=16/32`，超预算时无缝降级 `N=1` Beam；
  2. 在 `models/tts/verifier.py` 的 pairwise 排序损失中引入 `|U_obs,i − U_obs,j|` 分块权重（借鉴 COPR），增强 Top-K 边界分辨力。
- **预期解决的 v1.0 问题**：将 Rec-TTS 均摊推理延迟从 `157.2 ms/u`（P95 `169.1 ms/u`）压降至 **`< 35 ms/u`**，同时保留 `> 90%` 的 `N=32` 效用增量。

### 8. 原子化 Release Manifest 版本契约（Codebook + Trie + Model + Scaler）（ROI: ★★★☆☆）
- **出处**：`ch17 §17.6`（模型与数据版本一致性）、`ch09 §9.2/9.7`（语义 ID 版本与增量更新）、`cases/embedding-version-mismatch.md`
- **工业痛点与原理**：工业界最隐蔽的线上事故是“静默错配”——模型权重已更新但语义 ID 码本、特征 Z-score 缩放器或索引仍命中旧版本，程序不报错但效果雪崩。原书强调必须以原子 `release_manifest.json` 绑定全部兼容产物，加载前强校验不兼容即拒绝启动。
- **具体改动**：在 `models/utils.py` 新增 `build_release_manifest()` 与 `verify_release_manifest()`；在 `models/rqvae/train_rqvae.py`、`models/genrec/train_sft.py`、`posttrain/train_posttrain.py` 与 `models/tts/verifier.py` 保存/加载 checkpoint 时强制写入并核对 `data_sha256`、`codebook_sha256`、`vocab_size`、`scaler_sha256` 与 `tokens_per_item`。
- **预期解决的 v1.0 问题**：彻底消除 Pillar D（`3l` vs `4l_sinkhorn`）及多波次 L4/4090 复用 checkpoint 时的跨码本静默错配风险，并直接呼应 v1.0.1 工程加固目标。

### Top 8 落地优先级速查矩阵

| 排序 | Trick 名称 | 原书出处 | 核心改动文件 | 靶向解决的 v1.0.0 短板 | 预估改动量 |
|---:|:---|:---|:---|:---|:---|
| **1** | 解码期 Prefix-MMR + 长尾配额 | `ch07 §7.5`, `ch06 §6.5` | `models/tts/search.py`, `models/genrec/trie.py` | `TailCov@10` (`0.0069 → 0.05+`) | 小（~80 行，零重训） |
| **2** | 分群 PCOC 校准 + 值序混合融合 | `ch08 §8.2`, `ch25 §25.2/25.6` | `models/tts/verifier.py` | TTS `Util` 破顶（逼近 `Oracle-3`） | 小（~100 行） |
| **3** | POSO/PEPNet Gate NU 冷启门控 | `ch24 §24.1/24.3`, `ch19 §19.3` | `models/genrec/model.py`, `scripts/run_scaling_law.py` | `Cold Util` 洼地与群体偏差 | 中（~90 行 + 重训 SFT） |
| **4** | 正负反馈双轨序列 Token 编码 | `ch20 §20.1.5` | `models/rqvae/train_rqvae.py`, `models/genrec/train_sft.py` | `HateRate` 压降与排斥建模 | 中（~120 行 + 重训 SFT） |
| **5** | D2Q/D2Co 物理时长分桶去偏 | `ch23 §23.4.1/23.4.3` | `models/genrec/train_sft.py`, `models/tts/verifier.py` | 长视频时长偏差与标签噪声 | 小（~80 行） |
| **6** | 防积分饱和 PID 护栏与负载调控 | `ch08 §8.6.2` | `posttrain/evolvable_strategy.py`, `eval_multiturn/horizon_grpo.py` | `eval_shift` 漂移稳态与抑震 | 小（~70 行） |
| **7** | Dynamic-N 早停 + COPR 排序对齐 | `ch17 §17.1`, `ch22 §22.1.3` | `models/tts/search.py`, `models/tts/verifier.py` | TTS 延迟 `157ms → <35ms/u` | 中（~110 行） |
| **8** | 原子化 Release Manifest 契约 | `ch17 §17.6`, `cases/` | `models/utils.py`, `train_rqvae/sft/posttrain` | 多码本/模型静默版本错配 | 小（~90 行） |

---

## 三、明确不建议盲目照搬的工业 Trick（防过度工程）

对照原书的“选型前提与停止条件”，以下 5 类高复杂度工业 Trick 在当前 **`AutoGenRec-Evo`（7.5K 物品、27K 用户、单卡 L4/4090、生成式混排范式）** 下投入产出比极低，明确不建议盲目引入：

1. **一阶段端到端可微语义 ID 联合训练（DIGER / ETEGRec / UniSID）**（`ch09 §9.6`）
   - **拒绝理由**：原书明确警告“物品编码动态变化会破坏历史行为 Token 与反查映射兼容性，且离散近似梯度方差大”。当前冻结的 `4l_sinkhorn` RQ-VAE 利用率已达 `99.71%`、碰撞仅 `1.42%`，强上端到端交替优化会让 SFT/GRPO/Verifier/MAP-Elites 失去稳定词表锚点，性价比远低于做好两阶段解码与对齐。
2. **十亿级超长序列两阶段检索/哈希体系（SIM / TWIN v2 / SDIM / ETA）**（`ch20 §20.4–20.5`）
   - **拒绝理由**：这类架构旨在把数万长度终身行为压缩到百级候选以保住线上 P99；而 `AutoGenRec-Evo` 的序列长度 `max_seq_len=320`（~50 物品）在 L4 原生 SDPA `bf16` 下全注意力开销仅毫秒级，硬套 GSU/ESU 两阶段检索只会徒增检索截断偏差与代码复杂度。
3. **多任务梯度投影优化器（PCGrad / MGDA / CAGrad）与重型多场景架构（M2M / AESM² / HiNet）**（`ch21 §21.4–21.5`）
   - **拒绝理由**：当前核心策略是自回归生成模型（SFT 单一 Token CE + GRPO 组合优势），多目标冲突已在 Reward / Verifier / Primal-Dual 层面解耦；PCGrad 需对每任务分别反传保存梯度，会让已紧贴 `17.9 GiB` 显存线的 L4 训练显存与步耗时成倍恶化，且 KuaiRand-Pure 仅单场景无须复杂场景塔。
4. **全链路流式生产基建与分布式参数服务器（Kafka + Flink Watermark + Redis 拼接 + TensorRT-LLM 混部）**（`ch16 §16.2/16.8`, `ch17 §17.6`）
   - **拒绝理由**：面向千万 QPS 线上集群的高可用基建，照搬到科研/单机闭环仓库只会严重破坏可复现性与迭代速度；只需抽取其**设计不变量**（Point-in-time 时间语义、Release Manifest 版本契约、超时降级逻辑），切忌重构成重型微服务。
5. **全矩阵动态参数生成（APG）与重型生成式时长分布流匹配（FlowTime）**（`ch24 §24.2`, `ch23 §23.5`）
   - **拒绝理由**：APG 若未实现分解式前向与共享矩阵预计算会直接拖垮推理 P99；FlowTime 等完整分布建模仅在下游消费不确定性风险时才有增量价值。在当前阶段，用 **Trick #3（轻量 Gate NU）+ Trick #5（D2Q 分桶去偏）** 即可用 1/10 复杂度收割 80% 核心红利。

---

## 四、推荐执行路线、验收门槛与止损红线（`v1.0.1` → `v1.1`）

### 4.1 分波落地顺序
1. **零重训快赢包（`v1.0.1`, ~1 天）**：优先落地 **Trick #1（Prefix-MMR + 长尾配额）+ Trick #2（分群 PCOC 校准）+ Trick #7（Dynamic-N 早停）+ Trick #8（Release Manifest）**，不重训 19.4M 主干即可同步攻克 `TailCov@10` 偏低、TTS 效用天花板、推理延迟过高与多码本防错配四大问题。
2. **表示与序列升级包（`v1.1`, ~2 天）**：合入 **Trick #3（Gate NU 冷启门控）+ Trick #4（正负反馈双轨 Token）+ Trick #5（D2Q 时长去偏）+ Trick #6（Anti-Windup PID）**，重训单版 SFT/GRPO 基座，冲击冷启动效用、厌恶率压降与分布漂移鲁棒性的联合新 SOTA。

### 4.2 统一工程验收与止损协议（对标原书“最小消融”铁律）

| 波次 | 最小消融对照 | 核心定量验收门槛（真实 KuaiRand-Pure） | 失败止损 / 回退条件 |
| :--- | :--- | :--- | :--- |
| **`v1.0.1` 快赢包** | 固定同一 `v0.7 GRPO` ckpt，逐项开关 `#1/#2/#7` | `TailCov@10 ≥ 0.05`（`Util` 降幅 `< 0.5`）；TTS `Util ≥ 33.5`；均摊延迟 `< 35 ms/u`；`Blind ρ ≥ 0.95` | 任一单 Trick 使 `Blind Judge B` 出现负增益或护栏挂单即回退该开关 |
| **`v1.1` 升级包** | 同算力同数据对比 `v1.0 Base (19.41M)` | `Cold Util` 净增 `≥ +0.6`；单页 `HateRate < 0.0011`；`eval_shift` 漂移恢复后护栏 `5/5 PASS` | 显存超过 L4 `18.5 GiB` 红线或 `Cold` 提升导致热用户掉点 `> 1%` 则裁剪门控维度 |

### 4.3 全流程不可变工程守则（呼应 `ch16` / `ch17` / `v1.0.1`）
- **评测不可变**：任何 Trick 仅允许改动 `models/`、`posttrain/`、`eval_multiturn/` 或 `agent_harness/`，每次提交前必过 `git diff v0.1-p0 -- eval_locked/` 为空、`verify_harness --verify` PASS 及全量 `pytest -q`（`75/75+`）全绿。
- **显存与数值护栏**：延续 v1.0 实测 L4 经验（`grpo_user_batch_size=4, grad_accum_steps=4`, `HorizonAwareGRPO` `micro_bs=16` 分块梯度累积与采样缺额 Beam 兜底），严控单卡峰值显存 `< 18 GiB`、0 NaN / 0 OOM。
- **防泄漏静态扫描**：`POSO/PEPNet` 门控条件、`D2Q` 物理时长桶边界与 `PCOC` 校准器必须严格仅由 `train`/`val`/`rand_cal` 拟合，推理期零接触 `test`/`rand_ope` 与未来累计统计量。
- **先基线再复杂化**：每项 Trick 均须在同候选集、同延迟预算下与简单规则基线（如纯随机打散、静态线性加权）做同口径对照，无稳定跨种子与盲审增量即坚决下线，杜绝论文式堆叠。

