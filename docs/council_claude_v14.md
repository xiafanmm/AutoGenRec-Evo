# v1.4 决策委员会 · Claude Opus 5.5 High 独立备忘录（锚点 `40d7b73` / `v1.3.0-unbiased-verified`）

> 已核验：分支已重置到 `40d7b73`；`git diff 40d7b73 -- eval_locked/` 和 `git diff v1.2.0-ope-verified 40d7b73 -- eval_locked/` 均为 0 字节。
> 本文只依据源码与 `v13_final_battle_report.md` 的原始数字推导。预算不设上限，所以每个方向都写明了**早停止损判据**，确定没有收益就停。

## 0. 先读懂 v1.3 的三个隐含事实（它们决定了 ROI 排序）
1. **2.6 不是调 β 能到的，要移动整条前沿**。在 NDCG=0.033 处，现有凸包只有约 `2.21`：
   - `kl_lcb_rerank_random_id` 是 `(DR 2.107, NDCG 0.0358)`，`global_top10_floor` 是 `(3.121, 0.0080)`。
   - 两者线性混合时，NDCG≥0.033 要求 floor 槽位占比 ≤10%，此时 DR≈2.21。
   - 即使只替换尾部 2 个槽位（钻位置盲的空子），DR 也只有约 2.31。
   - 所以 2.6 需要前沿抬高约 +0.39，大约是 1 个 MDE（v1.3 推算 MDE≈0.38）。
2. **A 的“个性化”目前几乎是空的**。`UnbiasedKLLCBReranker._featurize` 只用了 6 个活跃用户列、9 个物品列、`item_eb` 和 `user_eb`（用户偏置），**没有任何 u×i 交互特征**；DM 的 OOF R² 只有 `0.0546`。
   - 结果是 A(u,i) 退化成“物品级效用 + 用户偏置”，β 越小越接近静态 floor，NDCG 随之下滑。
   - `π0` 只给了 beam-64 的支撑：floor 里的高效用物品大多不在候选集内，重排器选不到它们。
   - 内层 β 网格的下界 0.25 被选中，说明选择碰到了网格边界。
   - 内层选参用的是 75/25 时间切分，验证集 ESS 约 140，所以两折选出的 β 不一样（0.25/0.5/1.0）。
3. **B 的失败更像“冷物品被投影塌缩到均值”，不只是词表小**。
   - `preprocess.py` 白名单**显式排除了 `author_id / music_id / upload_dt`**，而这些恰恰是短视频冷启动最强的先验。
   - 冷物品的 collab 向量 = 14 维弱内容 × Ridge(W)，热物品用的是真实 SVD 向量。两者分布不对称，导致冷码字熵很低，碰撞率达 27.7%。
   - Random-ID 的冷物品码在训练中从未出现过，它在冷池上大概率≈**均匀随机**。v1.3 一直没有报告 `uniform_random_cold` 基线，所以“SID 输给 RID”的真实含义可能是“SID 比随机还差”，即解码塌缩到了劣质前缀簇。

## 1. 横切护栏 G0（所有方向共用，先做，0-GPU，约半天）
- **G0.1 选参只在 rand_cal 上做**：改用 user-disjoint 5-fold 池化 OOF（ESS≈560，替换掉 ESS≈140 的 75/25 内层切分）。critic 每折只用另外 4/5 用户拟合；rand_ope 只做最终确认。
- **G0.2 rand_ope 触碰台账**：每个版本最多 4 个预注册臂进入 rand_ope；主结论做 Holm 校正；台账写入 summary JSON（`rand_ope_touch_count`）。
- **G0.3 无偏个性化指标 PermGain**：`PermGain(π) = DR(π) − DR(π∘σ)`，σ 是用户间的随机错位置换（同一批行配对 bootstrap，再对 20 个 σ 取平均）。
  - 静态 floor 的 PermGain 恒为 0。
  - test 上的 NDCG 来自生产曝光日志，部分在度量“模仿生产曝光”，PermGain 补上**无偏的效用个性化**证据。
- **G0.4 位置 canary**：新增 `pos_dr`，令 `π(i|u) ∝ 1/log2(pos+1)` 并归一化，与均匀 `item_dr` 并列为共同主指标。
  - 另跑一个“前 8 位放 rid-rerank、后 2 位放 floor”的 canary 臂，它**禁止**作为结论。
  - 若某臂只在均匀 DR 上赢、在 `pos_dr` 上不赢，判为位置钻空子（Goodhart）。
- **G0.5 倾向分敏感性**：用 rand_ope 按天统计的曝光频次估计 `p̂(i|day)`（只用动作，不用结果，因此不泄漏），与名义的 `1/N` 并列报告。v1.3 已测得曝光 CV=0.24、热门物品相对曝光 0.90。任何结论在两种倾向分下必须同向。

## 2. 方向一（ROI #1）A+：全支撑、个性化、带约束的 KL-LCB（以 CPU 为主，GPU 只负责打分）
**假设 H1**：前沿上不去，原因是**候选支撑太窄**加上 **A 没有 u×i 信号**，而不是重排框架本身。补齐这两点后，前沿可以在 NDCG≥0.033 的约束下抬到 DR≥2.45。
**设计**：
- 候选集 `C_u = beam512(SID) ∪ beam512(RID) ∪ EB-top200(rand_cal)`。不在 beam 内的物品用 teacher-forcing 计算 `log π0(i|u)`（按 trie 分层批量打分）。
- 个性化 critic 只新增**严格来自 train（ts ≤ train_max_ts）**的 u×i 特征：
  - u×author 和 u×tag 的 EB 亲和度（点击率与时长）；
  - ALS 隐式 MF 点积；
  - `log π0` 及其在 beam 内的名次；
  - 用户活跃度与 item_eb 的交叉。
  标签仍是 rand_cal 的效用；集成 K=8，用 LCB = mean − α·std。
- 约束目标：`max_S Σ_{i∈S} LCB(u,i) + (1/β)·Σ log π0(i|u)`，s.t. `val NDCG@10 ≥ 0.034`（留 0.001 余量）。
  - 再加一个按用户的门控 `λ_u = g(活跃度, 历史长度)`：弱历史用户多给全局高效用物品，强历史用户多给个性化物品。
  - 搜索网格：β ∈ {0.05, 0.1, 0.25, 0.5, 1}，α ∈ {0, 0.5, 1}。在 G0.1 的 OOF 上选使 rand_cal SNIPS 最大、且 val NDCG 达标的点，**test 只在最终确认时看一次**。
**防泄漏 / 防过优化**：
- 交互特征只用 train；critic 只用 rand_cal；NDCG 约束只看 val。
- 最多 3 个预注册臂进入 rand_ope：`A+full`、`A+no_ui`（消融）、`A+no_expand`（消融）。
- 每个臂都必须满足 `strict_dm_free_gain_passed`、`pos_dr` 同向，并且 PermGain 的 CI 下界 > 0。
**阶段与早停**：
- **P0 信号闸门（0-GPU，1–2h）**：在 rand_cal user-disjoint OOF 上比较 `+ui` 与 `item-only`。若 ΔR² < 0.002 **且**用户内 Kendall-τ 增益的 95% CI 跨零 → 砍掉个性化分支，只保留扩支撑和约束。
- **P1 支撑天花板（GPU 约 2h）**：若 `C_u` 从 beam64 扩到全集后，OOF SNIPS（NDCG 达标点）提升 < +0.10 → 停止扩支撑，方向三同时取消。
- **P2 rand_ope 确认**：
  - 成功：DR ≥ 2.45、`ΔDR vs sft` 的 CI 下界 > 0、test NDCG ≥ 0.033，并且相对 `kl_lcb_rerank_sft` 的 NDCG 提升显著，DR 非劣（ΔDR 的 CI 下界 > −0.10）。
  - 冲刺线：DR ≥ 2.6。
  - **止损**：若 NDCG ≥ 0.033 约束下最好的臂 DR < 2.30（即没有超出现有凸包）→ 封板，结论写成“rand 信号的个性化容量见顶”。
- 先验成功率：DR≥2.45 约 40%；DR≥2.6 约 20%。

## 3. 方向二（ROI #2）B 破局：先诊断，再换到有真实文本且全观测的数据
**判断**：在 KuaiRand-Pure 上直接堆 LETTER 或扩码本，大概率仍然输。根因要用 0-GPU 实验二分。KuaiRand-1K/27K 没有文本，而且随机日志规模与 Pure 基本相同，**解决不了评测功效**，因此降级。
**P0 根因二分（Pure，0-GPU，约 2h，3 个 seed 复用 v1.3 冷掩码）**：在冷池上比较以下基线：
- `uniform_random_cold`（= 冷池 rand_ope 的 SNIPS 均值）；
- `content_gbdt_cold`：在热物品的 rand_cal 效用上拟合，用内容特征预测冷物品；
- `author_prior_cold`：同作者热物品 EB 的收缩均值；
- `author_knn`：冷物品向量 := 同作者热物品 SVD 向量的均值，再与用户历史均值做 kNN；
- 另报告冷/热 L1 码字熵、冷物品落入 top-5 前缀的占比。
判读：
- 若所有内容或作者信号 ≤ uniform + 0.05 → **特征是根因**，Pure 上无法打出 SID 冷启动正收益，直接进入 P1。
- 若 `author_knn` 显著高于 uniform 而 SID < uniform → **量化或解码机制是根因**。在 Pure 上做 author-anchored 码（作者均值替代 Ridge 投影），并采用“前缀由 SFT 解码、末级在冷物品内按 content-LCB 路由”的方式。成功线：3/3 个 seed 都满足 ΔDR(SID−RID) > 0，且 seed42（16k 用户）的 CI 下界 > 0。
**P1 KuaiRec 2.0 主战场（推荐）**：
- 数据：`kuairec_caption_category.csv` 提供 caption、cover_text、topic_tag 和三级类目，冻结的中文文本编码器（如 bge-m3 / Qwen3-Embedding）不接触任何交互数据。
- 训练：在 big matrix 上训练，分层掩掉 30% 冷物品，并**逐 (u,i) 剔除与 small matrix 重叠的交互**。
- 评估：在 **small matrix（1,411×3,327，约 99.6% 全观测）** 上用真实 `watch_ratio` 直接计算 top-10 效用和分级 NDCG，**不依赖 IPS，没有 ESS 瓶颈**。
- 对比臂：RID、text-kNN（非生成式强基线）、TIGER-SID（文本 RQ-VAE）、LETTER-SID（RQ-VAE + 协同对比对齐 + 码字多样性损失，冷热两侧用同一个对称编码器）、SID+RID 混合 token；每个臂跑 3 个冷切分 seed。
- **成功**：LETTER-SID 在冷池上同时胜过 text-kNN 和 RID，3/3 个 seed 都满足用户级配对 bootstrap 的 CI 下界 > 0，且热池非劣（Δ ≥ −2%）。
- **早停**：
  - seed1 跑完后，若最好的 SID 臂在冷池上的点估计低于 text-kNN → 停止 SID 机制研究，归档“内容 kNN 已足够”的负结论。
  - 若 RQ-VAE 的冷物品碰撞率 > 10% 且码字熵 < 热物品的 70% → 先修量化，再上解码器。
- **P2（只在 P1 为正时做）**：用 Amazon-2023（Beauty/Toys）对齐 TIGER/LETTER 文献的冷启动设定，检验结论能否外推。
- 先验成功率：P1 正收益约 35%；Pure 上做 author-anchored 后转正约 15%。

## 4. 方向三（ROI #3，以方向一 P1 为正作为前提）A-GEN：把 rand_cal 闭式最优策略蒸馏进生成器
**为什么不直接做列表级 IPS-PG**：每个用户约 22 条随机曝光，命中权重约 758，梯度信噪比极低。v1.3 的 CF-Margin-DPO 用 60,910 个稀疏偏好对，结果 NDCG 掉了 70.6%，已经证明稀疏信号的梯度法会破坏 π0 的校准。
**设计**：
- 用**稠密的 critic 目标**做 advantage-weighted 蒸馏：`q_u(i) ∝ π0(i|u)·exp(LCB(u,i)/β)`，定义在 `C_u` 上。
- 损失：`L = Σ_u KL(q_u ‖ π_θ|C_u) + μ·NLL_train(SFT 回放) + ρ·KL(π_θ‖π0)`；学习率取 SFT 的 1/10。
- 可选 DR 修正：在命中行上加 `w·(r − r̂)` 残差项。
- 推理时先用 π_θ 跑 beam，再做一次 KL-LCB 重排；KL 锚定 **π0 而不是 π_k**，防止迭代过程中 critic 误差累积。
**早停（逐 epoch 监控）**：
- val NDCG < 0.031，或 KL(π_θ‖π0) > 0.5 nats/item → 立即停。
- 连续 2 个 epoch 的 OOF SNIPS 提升都 < +0.05 → 停。
- 3 个 epoch 后若 `π_θ + rerank` ≤ `π0 + rerank`（OOF 口径）→ 砍掉整个方向。
**成功**：在 rand_ope 上相对方向一的最优臂 ΔDR ≥ 0（非劣），NDCG 提升 ≥ +0.002，同时候选集从 1,224 缩到 beam-128（证明生成器本身变好）。

## 5. 执行顺序与预算
`G0（0.5 天）→ A+ P0/P1 与 B P0 并行（0-GPU 加约 2 GPU·h）→ A+ P2 / B P1（KuaiRec 约 30–60 GPU·h）→ 方向三（约 10 GPU·h，有前提）`。
- 每个阶段结束都写一行 `ledger`：配置、OOF 指标、是否触发早停。
- rand_ope 和 test 只在阶段 P2 各看一次。
- 硬约束：`eval_locked/` 零改动；任何结论都必须同时满足 `strict_dm_free_gain_passed`、`pos_dr` 同向、在名义与经验两种倾向分下同向。
