# Claude Opus 独立盲审：AutoGenRec-Evo v1.1.0（HEAD `4148bd9`）

> 立场：不继承此前叙事，只认代码与原始数字。结论先行：**工程纪律（防泄漏、只读评测、AST 沙箱、算力账本）是真硬核；但“模型/算法突破”的大部分数字是在同一个手写世界模型里对自己的奖励函数做 argmax，经不起 Staff 级深挖。** 下面每条都有行号证据。

## 0. 一句话诊断

整个项目的根问题只有一个：**训练奖励 = 评测指标 = 盲评裁判，三者是同一份数据、同一个效用公式、同一组疲劳规则**。在这个闭环里，GRPO、TTS、Pack 1/2、Code Evolution 的所有“提升”都只能证明“更会优化这个 simulator”，不能证明“更会推荐”。

## 1. 去滤镜体检：真硬核 vs 经不起深挖

### 1.1 真硬核（面试可以理直气壮讲）
- **评测隔离工程**：`v0.1-p0` 外部锚点 + SHA256 + AST 白名单（`posttrain/evolvable_strategy.py` 唯一可写），9/9 红队载荷拦截。这是多数 Auto-Research demo 根本没做的。
- **防穿越数据切分**：item 统计只由 `train_df` 重算（`data/preprocess.py:90`、`:384-387`），`rand_ope` 物理隔离（`eval_locked/train_simulator.py:71`）。
- **Infra**：GPU 向量化 Trie 解码、padding-free logprob，利用率 13%→80%+ 是可复现的真功夫。
- **诚实披露习惯**：1/64 代码编辑、`avg_N=32` 不早停、TailCov=0 都写进了报告，这在面试中是加分项。

### 1.2 硬伤（按致命程度排序）
1. **效用 ≈ 预测播放时长之和，hate 项在数值上不存在。**
   `eval_locked/user_simulator.py:199`：`util = 1.0*(watch/10) + 0.8*ecpm - 4.0*(hate*10)`。
   代入 Arm D：`29.6 + 2.7 - 0.048`。
   hate 对效用的贡献 **<0.15%**，所以“HateRate 0.00120 全场最低”“Cold 群 -13.7%”在目标函数里几乎无权重，是副产物而非被优化的结果。
   更糟：`:189` 中 `eff_play = base_play * fatigue` **不乘 click_prob**——不点也计时长，策略只需挑 `softplus` 预测时长最大的 item。
2. **GRPO 在逼近一个可以闭式求解的 argmax。**
   `posttrain/reward.py:11` 直接 import 评测用的 `MultiTaskPLEUserSimulator`；
   `scripts/diagnose_oracle_upper_bound.py:145` 的 Oracle-1 是“固定版位下精确最优分配”= 32.32。
   3-seed GRPO 32.07 = Oracle-1 的 **99.2%**。
   一个 19M 参数解码器 + 后训练，干的是一行 `topk(sim.play_time)` 就能干的事。
   “单 seed 32.47 超越 Oracle-1”只说明 GRPO 换了广告版位（`fatigue_aware`），比较的约束集不同，Oracle-1 根本不是上界；
   真上界 Oracle-2=36.67，剩余 headroom 全在**广告版位布局**，而不是生成式建模。
3. **RL 后真实行为一致性腰斩。**
   v11 表：SFT `NDCG@10=0.0391` → GRPO `0.0181`（-54%），而 sim-utility 从 10.4 → 32.1（×3.1），WatchTime 97→293s。
   代理指标×3、真实留出日志对齐度÷2，这就是教科书级的 proxy over-optimization 信号，报告却没讨论。
4. **Blind Judge B 不是独立裁判，是同源双胞胎。**
   `eval_judge_b/blind_judge.py:226-231` 训练数据 = `train + rand_cal`（与 simulator `train_simulator.py:72` 完全相同）；
   `:287-291` 损失权重相同；
   `:469-491` 疲劳/效用公式逐字复制。
   val_loss 2.5391 vs 2.5447 几乎重合。
   ρ=1.0 在 4~6 个系统（且分数从 7 跨到 32）上是平凡结论（n=4 时 ρ=1 的随机概率就有 1/24）。
   **真正需要盲评分辨的是 32.11~32.29 这个区间，而在那里两者已经打架**：Arm C GRPO primary 32.2817 > Arm D Std N=32 32.2467，blind 却是 31.2136 < 31.5502。
5. **v1.1 “四臂全面登顶”是单 seed 噪声。**
   全部 `seed=42`；
   而 v0.7 同管线 3-seed std = **0.438**。
   Pack 2 的 +0.1644、Arm D vs Arm A Std N=32 的 +0.033，都在 0.4σ 以内。
   `run_simulated_ab` 已经算了 `ci_95`（`user_simulator.py:237-243`），报告一次都没引用。
6. **PCOC “校准至 1.000±0.0006” 是同集拟合同集评估的恒等式。**
   `models/tts/verifier.py:173-226`：`fit()` 在 `va` 上算 scale，再在同一 `va` 上算 `post_pcoc`；
   比例缩放后 PCOC=1 是数学必然，不是能力。
7. **“Dynamic-N 省 20.1% 延迟” 与 Dynamic-N 无关。**
   同一份报告承认 `stage_exit_counts={32:2000}`、早停率 0%。
   计算量完全相同还快 20%，只能来自 `decode_dynamic_n`（`models/tts/search.py:1013+`）与基线 `decode_batch`（`:808-895`）走了不同的 prefill/批调度代码路径。
   这是**基线实现没对齐**，不能写成算法收益。
8. **Pack 2 归因被混杂。**
   SFT 显存 -48% 来自 `bs=128×4` 微批，与 PEPNet/DualFeedback 无关；
   DualFeedback `neg=360 / pos=431,037`，负反馈 token 占 0.08%，几乎不可能学到东西；
   Anti-Windup PID `final_hate_lambda=0.0`、`mean_rollout_hate` 始终低于目标——**约束从未激活，“7,998 步零振荡”是因为控制器没在控制**。
9. **Multi-Turn MDP 的 +52.8% LTV 主要来自两个手写杠杆。**
   `eval_multiturn/session_mdp.py:26-35`：`exit_fatigue_w=0.55` 作用于累计广告数，`exit_hate_w=18` 乘 ~0.001 的 hate 等于 0.02 可忽略；
   `:179` 重复曝光 ×0.3。
   Horizon GRPO 的 AdRatio 正好压到护栏下限 0.100（Myopic 0.200）。
   启发式 `Heuristic_Ad_Decay` 已拿到 58.84，覆盖了 Myopic→Horizon 增益的 **50%**；
   剩余大头是“跨轮不重复”，而 Myopic 本身就是头部塌缩策略。
   更根本：`:181` 的 simulator 输入只有静态 user feat + item feat，**用户“兴趣漂移”只改策略输入、不改环境响应**——这不是 session MDP，是“广告计数器 + 去重”的 bandit。
10. **Track 2 代码自进化的证据强度 ≈ 1 个样本。**
   v07 报告 `:84`：64 轮只出现 1 次 code_edit；
   对比对象 `B2-GRPO 30.55` 是弱配置基线，而同期 config-only 的 A1/A2 已达 31.99/32.10（`:91`），code_edit 相对它们 +0.14~0.25，又在 0.44 的 seed std 内。
   且 KEEP 是在 64 次带噪评估里取最大值——典型 winner's curse。
11. **长尾塌缩是被奖励函数“设计出来”的，不是可被 MAP-Elites 修复的 bug。**
   效用对有机 item 是逐槽可加的（只有广告有上下文项），无任何饱和/多样性项；
   而 tokenizer 输入包含 `[log_exp, ctr, mean_play, hate_rate]`（`data/preprocess.py:90,384`）——Semantic ID 前缀本身就编码了“热度+时长”，头部 item 共享高分前缀，Trie 解码天然向头部聚集。
   TailCov 0.0003 / 0.0069 是数值噪声级别，不应写进简历。

## 2. 与 Gemini 视角的本质分歧（若从零重做，我最不同意的 3 个根本决定）

**分歧 A：把“奖励模型”当“世界”。**
当前路线默认 simulator 是 ground truth，然后在上面堆 RL/TTS/Pack。
我认为 simulator 只能当**带不确定性的代理**，评测必须锚在真实日志上。
KuaiRand 最稀缺的资产是 `is_rand=1` 的均匀随机曝光（`rand_ope` 59 万行），它可以直接做**无偏 IPS/DR 离线评估**——而全仓库只把它当“不许碰的禁区”，从未用来评估任何策略。
这是最大的资源错配。

**分歧 B：用生成式解码器去解一个“可加 + 版位”问题。**
在 `user_simulator.py:187-199` 的世界里，有机 item 之间没有外部性，最优解 = 每用户按预测时长 topk + 广告版位 DP（Oracle-2 已经给出 36.67）。
生成式 slate 建模的价值在于**槽间外部性与序列依赖**，而这个环境恰好把它们全删了。
因此“生成式混排”的叙事在当前评测下不可证伪——任何打分器 + DP 都能打平或超过它。

**分歧 C：用 Semantic ID 编码统计量。**
RQ-VAE 的输入是热度/CTR/平均时长统计（`preprocess.py:384`），Codebook 利用率 99.7%、碰撞率 1.4% 只说明重建好，不说明 ID 前缀承载了**可泛化的语义**。
tokenizer 的价值应由“同前缀 item 的用户行为共现”和“冷启动 item 的零样本可推荐性”来衡量，现在一个都没测。

## 3. 重头戏：差异化模型迭代方向（每条附可证伪假设 + 具体改动）

### 方向 1｜评测闭环：从“自评自卷”换成 **OPE 锚定 + 悲观奖励**（最高优先级，不做这个后面全白做）
- **假设 H1（可证伪）**：在 `rand_ope` 上用 slate-IPS/伪逆（PI）估计器评估，GRPO 策略相对 SFT 的真实增益**显著小于** simulator 报告的 ×3.1，甚至为负（NDCG -54% 已经是预警）。
- **改动**：新增 `eval_ope/`（只读，独立于 `eval_locked/`）：对 slate 做 item 级 PI 估计 + DR（以 simulator 为 direct model），输出带 bootstrap CI 的 OPE utility；
   所有 arm 以 OPE 为第一指标、sim 为第二指标、两者背离即报警。
- **训练侧**：奖励改为 **K=5 异种子/异数据子集 simulator ensemble 的 LCB**：`r = mean - κ·std`（MOPO/悲观 RL 思路）。高不确定性 = simulator 没见过的区域 = 正在被 hack 的区域。
- **成功判据**：OPE utility 与 sim utility 的 Spearman 在 ≥10 个策略上 >0.7，且 GRPO 在 OPE 上显著优于 SFT（CI 不重叠）。若做不到，诚实结论就是“当前 RL 收益不可迁移”。

### 方向 2｜世界模型：从静态 PLE 升级为 **历史条件化的序列用户模型**，让 Multi-Turn 真正有意义
- **假设 H2**：真实 KuaiRand 会话中，用户对第 t 屏的反应显著依赖前 t-1 屏内容（品类饱和、时长疲劳），且这种依赖在随机曝光子集上可识别。若 H2 不成立，Multi-Turn LTV 叙事应整体下线。
- **改动**：simulator 输入加入 session 内历史（已曝光 item 的 SID 嵌入 + 品类计数 + 累计时长），用 `rand_cal` 训练、在 `rand_ope` 留出会话上测**下一屏行为对数似然**；
   `exit` 由手写 logistic（`session_mdp.py:216-222`）改为从真实会话终止事件学到的 hazard model。
- **成功判据**：序列模型在留出会话的 NLL 显著优于静态 PLE；在新世界下 Horizon GRPO 相对 “Myopic + 去重 + AdRatio=0.10” 这个**强启发式基线**仍有增益（这才是 Pillar C 应有的对照，现在缺失）。

### 方向 3｜Tokenizer：**协同 + 内容双塔 SID**，并用随机 ID 消融证伪
- **假设 H3**：当前统计量 SID 相对“随机分配的 4 层 ID”在 GRPO 后效用上**无显著差异**（因为 GRPO 只需记住 head 的 ID）。
- **改动**：(a) 加随机 ID 对照臂；
   (b) RQ-VAE 输入改为 item2vec/共现嵌入 ⊕ 内容特征（标签、作者 embedding、时长），**移除 ctr/mean_play 等目标泄漏型统计**，避免前缀=热度；
   (c) 新指标：冷启动 item（训练期曝光 <5）在 OPE 下的命中率、同前缀 item 行为相似度。
- **成功判据**：SID vs 随机 ID 在冷启动命中上显著拉开；否则 Semantic ID 不应作为简历卖点。

### 方向 4｜混排建模：把生成式模型从“选内容”降级为“选版位策略”，长尾改为约束而非奖励项
- 内容排序交给打分器 + 截断；生成式/RL 只学**广告版位布局与密度**（Oracle-2 − Oracle-1 = 4.35 的真实 headroom 全在这里），这是混排真正的序列决策问题，且动作空间小、可解释、易上线。
- 长尾：放弃 MAP-Elites 在错误目标上找 Pareto，改为**曝光公平约束**（每屏 tail 配额 / 生态位预算，用 PID 或拉格朗日对偶在约束激活状态下控制），并在 OPE 上测“长尾曝光的真实留存代价”。这才让 Anti-Windup PID 有活可干。

### 我认为应当停止的方向
- 继续堆 Pack 3/4 工业 trick：在 seed std=0.44 的噪声里测 +0.03~0.16 的增益，信息量≈0。
- 继续加大 TTS N：Arm D 上 N=32（32.2467）**低于** N=1（32.2803），verifier（蒸馏自第三个代理 `verifier.py:901-904`）已经与主指标错位。
- Code Evolution 扩轮次：在评估器本身不可信时，自动搜索只会更快地过拟合评估器。

## 4. TikTok 面试官最可能问倒你的 5 个灵魂拷问（及诚实反杀骨架）

1. **“你的 RL 奖励和评测是同一个 simulator，32.07 证明了什么？”** → 承认：证明的是“优化器能逼近 Oracle-1 的 99%”，不证明推荐变好；
   主动亮出 NDCG -54% 的背离，并给出 OPE + 悲观 ensemble 的修正方案。
   **主动暴露比被问出来强十倍。
   **
2. **“Blind Judge 同数据同公式，ρ=1 有什么意义？”** → 承认它只防“针对单模型权重的对抗样本”，不防“世界模型偏差”；指出在细粒度区间两者已排名冲突；说明真正独立的裁判应是 `rand_ope` 上的 IPS。
3. **“hate 在效用里权重只有 0.15%，你凭什么说压降厌恶是你的贡献？”** → 承认是副产物；说明正确做法是把 hate 作为**硬约束**（受约束 RL）并报告约束激活时的效用-厌恶 Pareto 前沿。
4. **“v1.1 四臂都是单 seed，+0.16 在 std 0.44 里，你怎么下结论？”** → 承认不显著；给出配对 bootstrap（同用户同 seed 的 per-user 差值）+ ≥3 seed 的检验计划；强调 v0.6 的 +1.70±0.57（3/3）才是能站住的结论。
5. **“Dynamic-N 早停率 0% 却省 20% 延迟，钱从哪来？”** → 直接说：来自代码路径差异而非算法，基线需对齐重测；这类回答体现的工程诚实度，远比一个虚高数字更打动 Staff 面试官。

## 5. 最高杠杆的 1~2 个反共识下一步

1. **（唯一必做）冻结所有新功能，花一周做 OPE 闭环（方向 1）。**
   把 v0.6~v1.1 的全部策略在 `rand_ope` 上用 PI/DR 重新排名。
   无论结果是“GRPO 真实有效”还是“全部是 simulator hacking”，都会是整个项目最有说服力的一页——后者甚至更好，因为“我发现并量化了自己系统的 Goodhart 程度”是 Staff 级洞察。
2. **（二选一）把 RL 的作用域收缩到广告版位布局（方向 4）**，在序列化世界模型（方向 2）上验证。这是唯一一个“生成式/RL 天然优于打分+规则”的子问题，也最贴近 TikTok 混排的真实生产形态。

**封板意见**：工程与简历层面可以封板，但**算法结论层面不应封板**——当前的 v1.1 数字不宜作为简历主卖点（建议降级为“工程验证”），主卖点改为“零泄漏 Auto-Research Harness + 自我发现的 proxy over-optimization 诊断”。

---
**证据索引（便于复核）**：效用公式 `eval_locked/user_simulator.py:187-199`；奖励同源 `posttrain/reward.py:11`；裁判同源 `eval_judge_b/blind_judge.py:226-231,469-491`；
MDP 手写退出 `eval_multiturn/session_mdp.py:26-35,179,216-223`；PCOC 同集评估 `models/tts/verifier.py:173-226`；延迟基线 `models/tts/search.py:808-895` vs `:1013+`；
SID 输入统计量 `data/preprocess.py:90,384-387`；Oracle 定义 `scripts/diagnose_oracle_upper_bound.py:145`；四臂数字 `reports/v11_industrial_report.md` §2.1。
