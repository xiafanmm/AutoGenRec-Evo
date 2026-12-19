# AutoGenRec-Evo：TikTok「Agentic Rec × Auto Research」简历与面试指南

## 一、全链路实测复盘（真实 KuaiRand-Pure：`v0.4` 8G 底座 → `v0.6` 3-Seed + Infra 提速 → `v0.7` L4 三线旗舰实证）

### 1.1 旗舰量化指标看板（100% 实测原始 JSON 核验，`eval_locked/` 相对 `v0.1-p0` 零改动，`63/63 pytest` 全绿）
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
  - 只读 `eval_shift/` 三大漂移场景（`fatigue_2x`、`hate_spike_1.5x`、`longtail_boost`）下，4 轮在线自恢复相对静态基线均值挽回 **`+21.8535`**（`+24.11 / +24.44 / +17.01`）；同时诚实披露纯效用 GRPO 在漂移下出现头部塌缩（`unique_items=18~20`, `tail_cov=0.0`）与 `eval_shift` `float32(0.2)` 精度边界，为 v0.8 长尾配额与覆盖率对偶约束指明方向。

### 1.2 面试复盘需主动交代的 3 大算法风控与诚实性边界
1. **多 Seed 统计与异构盲评双闭环**：已从 v0.4 单 Seed 升级至 v0.6/v0.7 **3-Seed `mean ± std (ddof=1)`**（Track 1 `32.0710 ± 0.4380`）+ 独立异构 `DCNv2-CrossNet+ResGLU` 盲评裁判 B（$\rho = 0.9762 \sim 1.0000$），同时诚实交代 Track 2 为 2-Seed（受限于 64 轮真 LLM 算力预算）且 `code_edits` 因 Prompt 标为 `optional` 仅触发 1/64 轮。
2. **四层防作弊与零密钥泄漏 Harness**：外部 Git 锚点（`v0.1-p0`）+ SHA256 只读评测区 + `CodingAgent`/`EvaluationAgent` 双层 `config_overrides` 白名单 + W1 严格导入白名单 AST 沙箱（8/8 红队载荷 100% 拦截）+ 全仓与异常栈密钥自动脱敏（0 密钥泄漏）；在线发现并永久修复 `run_p2_ablations.py` 临时配置路径触发白名单误拒的上游 bug（`63/63 pytest`）。
3. **诚实剖析长尾塌缩与科学止损意识**：主动坦承 Track 3 纯效用演化导致 `tail_cov=0.0`（头部 Top-20 均值时长为长尾 10+ 倍，线性加权难撬动，需显式覆盖率对偶约束），并展示算力 ROI 管理（v0.6 在 `98.1%` Oracle-1 处以 `13.65 CU` 止损，v0.7 三线总耗 `40.71 CU`、结余 `945.64 CU`）。

---

## 二、简历 STAR 写法模板（中英双版，100% 真实实测数据）

### 中文版（投递字节跳动 / TikTok 搜广推算法实习）
**AutoGenRec-Evo：面向短视频与广告混排的自进化生成式推荐与 Multi-Agent Auto Research 系统**
- **Situation & Task**：针对短视频推荐+广告混排多目标冲突（时长、eCPM、负反馈护栏）、传统精排难以建模跨槽位外部性及人工迭代后训练策略周期长的痛点，在真实 **KuaiRand-Pure**（7,583 视频/广告、`NORMAL`/`AD` 双流与 `is_rand=1` 无偏随机曝光日志）上构建「生成式混排内环 + Multi-Agent 代码级自主科研外环」双闭环系统。
- **Action**：
  1. **生成式混排基座与 Item-Level GRPO（内环）**：仅用训练集重算统计特征防穿越，提出 **4 层末层 Sinkhorn RQ-VAE** 将 7,583 视频量化为 6-token Semantic ID（**Codebook 利用率 99.71%，原始碰撞率由 4.59% 降至 1.42%，降幅 69%**）；构建 19.4M 用户特征感知 Decoder-only 模型与多目标加权 SFT，提出 **Item-Level GRPO（逐物品条件概率 + 逐槽位边际优势）+ 疲劳感知槽位编排 + Primal-Dual 对偶控厌恶**，并引入三级只读 Oracle 天花板诊断。
  2. **Infra 吞吐与显存极致优化**：重构 GPU 向量化 Trie 解码、批量 Rollout/Reward、Padding-free 多用户 LogProb 及 TF32/fused AdamW，将 Colab L4 平均 GPU 利用率从 **13%~35%** 飙升至 **65.2%~86.9%（峰值 100%）**；通过 `bf16` 与等价微批累积将 21.5GB 峰值显存压至 L4 **15.5~16.6 GB**（消费级 **RTX 5060 Ti 8GB** 仅 **4.4~5.4 GB**），全程 **0 OOM**。
  3. **代码级 Multi-Agent Harness 与防作弊闭环（外环）**：基于真实 `gemini-3.5-flash-lite` 编排 Brainstorm / Coding / Evaluation / Reflection 四角色闭环，结合 Episodic Memory、Loop-Detection 与 SkillLibrary，通过 W1 严格导入白名单 AST 沙箱支持受控 4-Hook 策略代码自动改写与原子回滚；以 `v0.1-p0` 外部 Git 锚点 + 双层配置白名单 + 独立异构 **Blind Judge B (`DCNv2-CrossNet+ResGLU`)** 封死评测篡改与 Goodhart 刷分，并构建只读 `eval_shift/` 三场景分布漂移自恢复基准。
- **Result**（真实 KuaiRand-Pure L4 实测，`eval_locked/` 零改动，`63/63 pytest` 全绿）：
  - **混排效果跨越理论单槽位上界**：增强 SFT Utility 由 `8.73` 提至 **`10.46` (+19.9%)**；v0.6 3-Seed 受控 A/B 相对基线净增 **`+1.70 ± 0.57`（3/3 全胜，Hate -26.1%，护栏 3/3 vs 0/3）**；v0.7 Track 1 **3-Seed GRPO 达 `32.07 ± 0.44`（较 v0.6 再提 `+1.05`，较 B0 PLE `21.90` 提 `+46.4%`）**，最佳单 Seed **`32.47` 首次超越固定槽位全库贪心 `Oracle-1 (32.32)`**，`Oracle-3` Beam 重排上界跃至 **`36.03`**（`Oracle-2` 的 `98.3%`）；异构 Blind Judge B **Spearman $\rho = 1.0000$**。
  - **真 LLM 代码级自进化与漂移恢复**：Track 2 仅耗 **`125.7k` tokens**（96 请求 0 错误）即自主生成并 KEEP 联合改写 4 个 GRPO 钩子的策略代码，Utility 达 **`32.23`**（反超手工 `B2-GRPO` `30.55` **`+1.69` / `+5.5%`**），8 系统盲评 **$\rho = 0.9762$**；Track 3 三大分布漂移场景均值挽回 **`+21.85`** 效用，并定量揭示纯效用 RL 的头部塌缩边界（`tail_cov=0.0`）以指导长尾对偶约束演进。

### English Version (TikTok — Agentic Rec × Auto Research Intern)
**AutoGenRec-Evo: Self-Evolving Generative Mixed-Ranking & Code-Level Multi-Agent Auto-Research System**
- **S/T**: Built a dual-loop autonomous research system on real **KuaiRand-Pure** (7,583 `NORMAL`/`AD` videos with `is_rand=1` MAR logs) to co-optimize watch-time, eCPM, and negative-feedback guardrails in generative mixed-ranking while automating post-training algorithm discovery.
- **Action**:
  1. **Generative Mixed-Ranking & Item-Level GRPO**: Designed a leak-free **4-layer last-layer Sinkhorn RQ-VAE** (**99.71% codebook utilization, cutting raw collision rate by 69% from 4.59% to 1.42%**), a 19.4M user-feature-conditioned Decoder-only GenRec model with multi-objective SFT, and **Item-Level GRPO + fatigue-aware ad-slot scheduling + Primal-Dual hate control**, backed by 3-tier read-only Oracle ceiling diagnostics.
  2. **GPU Infra & Memory Optimization**: Engineered vectorized GPU Trie decoding, batched rollout/reward scoring, padding-free multi-user log-prob evaluation, and TF32/fused AdamW, boosting NVIDIA L4 average GPU utilization from **13%–35% to 65.2%–86.9% (100% peak)** with **0 OOM** (15.5–16.6 GB on L4; 4.4–5.4 GB on consumer 8GB RTX 5060 Ti).
  3. **Code-Level Multi-Agent Harness & Anti-Goodhart Verification**: Orchestrated 4-role autonomous evolution (`gemini-3.5-flash-lite`) with Episodic Memory, Loop-Detection, SkillLibrary, and a W1 strict-import AST sandbox enabling safe 4-hook Python strategy patches (`posttrain/evolvable_strategy.py`); prevented reward hacking via external `v0.1-p0` Git anchor, dual-layer config whitelisting, an isolated heterogeneous **Blind Judge B (`DCNv2-CrossNet+ResGLU`)**, and a read-only `eval_shift/` 3-scenario distribution-shift recovery benchmark.
- **Result** (Real KuaiRand-Pure on L4, 0 edits to `eval_locked/`, `63/63 pytest` passing):
  - **Surpassing Oracle-1 & Multi-Seed Rigor**: Boosted SFT utility to **10.46 (+19.9% vs. v0.6)**; v0.6 3-seed paired A/B gained **+1.70 ± 0.57 (3/3 wins, -26.1% hate rate, 3/3 vs. 0/3 guardrails)**; v0.7 Track 1 reached **32.07 ± 0.44 (3-seed, +46.4% vs. B0 PLE 21.90)** with best seed **32.47 beating fixed-slot `Oracle-1` (32.32)** and `Oracle-3` beam-rerank ceiling jumping to **36.03 (98.3% of `Oracle-2`)**; Blind Judge B achieved **Spearman $\rho = 1.0000$**.
  - **Real-LLM Code Evolution & Shift Recovery**: In Track 2, real Gemini (`125.7k` total tokens, 96 calls, 0 errors) evolved all 4 GRPO strategy hooks in a single AST-verified KEEP patch achieving **32.23 (+1.69 / +5.5% over manual `B2-GRPO` 30.55)** with 8-system Blind Judge B **$\rho = 0.9762$**; in Track 3, online 4-round recovery achieved **+21.85 mean post-shift utility gain** across 3 shift scenarios while transparently diagnosing head-concentration (`tail_cov=0.0`) for explicit tail-quota dual control.

---

## 三、面试官高频深挖 TOP 8 追问与硬核回答要点

1. **Q1：为什么混排要用「RQ-VAE Semantic ID + Decoder-only 自回归」，相比传统 PLE + 规则混排优势在哪？真实 7.5K 视频碰撞怎么解？**
   - **答**：传统 `B0 PLE` 逐点独立打分，难以建模整屏**跨槽位外部性**（广告前后的注意力转移与连出疲劳）；生成式混排将 `<ORG>`/`<AD>` 统一进 Semantic ID 端到端联合生成，实测 v0.7 Track 1 3-Seed GRPO 达 **`32.07 ± 0.44`**（单 Seed 最佳 **`32.47 > Oracle-1=32.32`**），大幅反超 `B0 PLE`（`21.90`，**`+46.4%`**）。真实 7,583 视频上，我们发现 4 层全开 Sinkhorn 会破坏浅层残差聚类（碰撞飙升至 `9.69%`），改为 **4 层末层 Sinkhorn（`sinkhorn_last_layer_only=True`）** 后，Codebook 利用率达 **`99.71%`**，原始碰撞率由 3 层的 `4.59%` 骤降至 **`1.4242%`**（`-69.0%`，去重后 `0.00%`）；非法 ID 与连出广告由 **Prefix-Tree（Trie）掩码** 100% 硬屏蔽。

2. **Q2：DPO、Slate-Level GRPO 和 Item-Level GRPO 在混排后训练里的本质差异是什么？为何能突破 `Oracle-1`？**
   - **答**：离线 DPO 易受 Off-policy 偏移限制（Utility `17.05`）；v0.5 Slate-Level GRPO 将整条 10-item 列表均值 log-prob 与整屏奖励耦合，导致高时长自然视频与高厌恶广告梯度互伤（v0.6 `arm0` 3-Seed `29.31` 且护栏 `0/3`）。v0.6 引入 **Item-Level GRPO（逐物品条件概率 + 逐槽位边际优势）+ `fatigue_aware` 槽位编排**，3-Seed 配对净增 **`+1.70 ± 0.57`（3/3 全胜，Hate `-26.1%`，护栏 `3/3`）**；v0.7 叠加 4 层 Sinkhorn + 用户特征多目标 SFT 后，3-Seed 再提至 **`32.07 ± 0.44`**，最佳单 Seed **`32.47`** 突破固定槽位全库贪心 `Oracle-1 (32.32)`，`Oracle-3` Beam 池上界跃升至 **`36.03`**（`Oracle-2` 的 `98.3%`）。

3. **Q3：后训练 Reward 与离线 SimAB 共用冻结 User Simulator，如何证明没有 Goodhart / Reward Hacking？**
   - **答**：四重隔离与验证：(1) **数据互斥防穿越**：视频统计仅由 `train_df` 重算，`is_rand=1` 互斥切分为 `rand_cal`/`rand_ope`；(2) **物理与 KL 约束**：冻结 `ref_policy` 施加 Schulman $k_3$ KL 正则，内置广告疲劳衰减与硬护栏；(3) **独立异构 Blind Judge B 交叉盲评**：单独训练不参与 RL 的 **`DCNv2-CrossNet+ResGLU`**（`val_loss=2.5391`）对全部系统盲评，实测 v0.6（4 系统）与 v0.7 Track 1（6 系统）均达 **Spearman $\rho = \mathbf{1.0000}$**，v0.7 Track 2（8 系统）达 **$\rho = \mathbf{0.9762}$**；(4) **只读 `eval_shift/` 漂移压力测试**：在未见分布漂移下检验泛化恢复能力。

4. **Q4：LLM Agent 自动改配置甚至改 Python 代码时如何防止作弊（改评测、注入权重、危险 import）？**
   - **答**：建立**五层纵深防御**：(1) **外部 Git 锚点 + SHA256 只读评测区**：`EvaluationAgent` 运行前后双校验 `v0.1-p0` 树哈希（全程 `eval_locked/` 零改动）；(2) **双层配置防注入**：`CodingAgent` 仅放行 `posttrain.*`/`genrec.*`，`EvaluationAgent` 二次校验不可变配置段；(3) **W1 严格导入白名单 AST 沙箱**：`code_edits` 仅允许编辑 `posttrain/evolvable_strategy.py` 且仅放行 `__future__/math/torch/typing` + `py_compile` + 隔离进程 2D 接口冒烟（8/8 红队载荷 100% 拦截）；(4) **全链路密钥脱敏**：`__repr__` 与异常栈自动 `[REDACTED]`（0 密钥泄漏）；(5) **Git 原子回滚与上游自愈**：Track 2 实测抓出 `run_p2_ablations.py` 临时路径误触白名单 bug 并永久修复归档（`63/63 pytest` 全绿）。

5. **Q5：怎么证明 Multi-Agent 具备真实的「代码级自我进化」能力？也有哪些诚实局限？**
   - **答**：两阶段真 `gemini-3.5-flash-lite` 实证：(1) v0.4 39 轮四消融中，`A3 Full` 是唯一后半程命中率破零的架构（Late KR `12.5%` vs 其余 `0.0%`），沉淀真实技能卡 `skill_4d317c01`（`avg_gain=+0.2705`）并借 R10 Loop-Detection 于 R12 突破 `+0.5605`；(2) v0.7 Track 2 仅耗 **`125,698` tokens**（96 请求 0 错误）即自主联合改写 `evolvable_strategy.py` 全部 **4 个钩子**并获 **KEEP**，Utility 达 **`32.2349`**（反超手工 `B2-GRPO` `30.5467` **`+1.6883` / `+5.5%`**），`A3` 保持最高 Early KR（`0.500`）与 Overall KR（`0.250`）。**诚实局限**：Prompt 将 `code_edits` 标为 `optional` 导致低档位模型仅触发 1/64 轮代码编辑，v0.8 将在平台期主动触发代码级搜索。

6. **Q6：分布漂移（Track 3）实测均值挽回 `+21.85`，为什么你还要主动暴露 `tail_cov=0.0` 和护栏未恢复的缺点？**
   - **答**：工程与科研的价值在于定位真实瓶颈而非粉饰均值。在 `eval_shift/` 三场景（`fatigue_2x`、`hate_spike_1.5x`、`longtail_boost`）下，AutoGenRec-Evo 在线 4 轮虽把 Utility 拉升 `+24.11 / +24.44 / +17.01`（均值 **`+21.85`**），但 Head/Mid/Tail 分层监控立即暴露出**纯效用 GRPO 的头部塌缩**（收敛至 Top-18~20 头部视频，`tail_cov=0.0`，因头部均值时长 `~32s` 约为长尾 `~2.5s` 的 10+ 倍，单纯 `1.6×` 线性加权无法扭转），同时精准查出 `eval_shift` 中 `float32(0.2)=0.20000000298 > 0.2+1e-9` 的精度缺陷。这直接给出 v0.8 演进解：**显式长尾曝光配额 / 覆盖率对偶约束 + `float64` 容差**。

7. **Q7：生成式自回归 + Item-Level GRPO 显存和吞吐都很重，你们是怎么把 L4 利用率从 13%~35% 拉到 86%~100% 且 0 OOM 的？**
   - **答**：软硬协同两端优化：(1) **消除同步与串行瓶颈**：将逐用户 Trie 解码（16,000 次 CUDA 同步）重写为 GPU 向量化批量 Trie 解码，叠加批量 rollout/reward、padding-free 多用户 log-prob 与 TF32 + fused AdamW，L4 GPU 利用率从 **`13%~35%`** 跃升至 **`65.2%~86.9%`（峰值 `100%`）**（v0.7 三线稳在 `75.6%~81.9%`）；(2) **数学等价微批抗 OOM**：在 L4（22.03 GiB）遭遇 `item_level` GRPO 差 26 MiB OOM 后，通过等价微批累积（`8×2 / 128` 与 6-token `4×4 / 32`）将峰值显存稳控在 **`15.5~16.6 GB`**（消费级 **RTX 5060 Ti 8GB** 仅 `4.4~5.4 GB`），全程 **0 OOM**。

8. **Q8：如果把这套系统搬到 TikTok 真实亿级视频/广告库与线上混排生产环境，最大的 Gap 在哪？你会怎么演进？**
   - **答**：四步工业级演进：(1) **动态词表与冷启动**：从静态特征 4 层 Sinkhorn RQ-VAE 升级为**多模态内容编码器驱动的在线 RQ-VAE/FSQ + 增量 Trie 热更新**；(2) **长尾生态与多目标对偶护栏**：引入 Track 3 诊断出的 **Tail-Coverage@K 对偶配额与熵下界**，防止 RL 头部塌缩；(3) **低延迟推理（<15~20ms）**：结合 OneRec-V2 轻量化 Context 编码与 Speculative / 多槽位并行解码压缩 RT；(4) **Sim-to-Real 持续进化**：以线上 Shadow AB / Interleaving 持续校准世界模型，并将受控 4-Hook AST 代码级进化接入带小流量灰度护栏的自动实验平台。
