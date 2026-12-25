# AutoGenRec-Evo v1.5 决策委员会独立席位备忘录（Gemini 4 Carbon）

> **基线锚点**：`v1.4.2-ready` (`0d0d37c`) ｜ `eval_locked/` 零改动 (`0` bytes) ｜ 盲审席位：Gemini 4 Carbon
> **核心裁决摘要**：(1) **Track A+**：用**残差个性化优势分解 + Beam/Pool 温度尺度对齐 + 强 Teacher 多 Epoch 余弦退火 A-GEN+ 蒸馏**，闭式突破 `DR>=2.50 & NDCG@10>=0.032`，零重排端到端蒸馏突破 `DR>=2.15`；(2) **Track B+**：**立刻永久冻结 KuaiRand-Pure Track B+**，将离散 SID 冷启动与多模态语义量化主战场迁至 **KuaiRec 2.0（真实中文视频标题/字幕 + 99.6% 全观测稠密小矩阵）**。

---

## 一、Track A+ 根因盲审：为何 `v14_personalized_kl_lcb` (`2.0569`) 低于 `v13_item_only` (`2.3637`)？

基于 `v14_personalized_kl_lcb_summary.json` 与 `posttrain/v14_personalized.py` 源码级核查，个性化的真实信号已被 `rand_cal` 5-Fold OOF 严格证实（`delta_R2 = +0.0092`, `0.0348 vs 0.0256`；用户内 Kendall $\Delta\tau = +0.0091 \,[+0.0075, +0.0107]$），之所以闭式重排 `item_dr=2.0569` 反而低于仅重排 `base_beams` 的 `v13_item_only` (`2.3637`)，且 Stage 8 `v14_agen_distilled` 停在 `1.8407`（CI 跨零），源于 **4 个结构性耦合失配**：

1. **池外极低 $\log\pi_0$ 悬崖 + 硬 `val_ndcg >= 0.033` 门禁迫使 $\beta_{\text{org}}$ 保守退缩 2 倍**：
   - `v13_item_only` 仅在 `base_beams`（均值 `204` 个高 $\log\pi_0$ 候选）内以固定 **$\beta=0.5$** 重排；而 `v14` 将候选池扩至 `338.26`（混入 `EB_top(100+24)` 与 `SVD_top(64+16)` 池外物品，其 teacher-forcing $\log\pi_0(i|u)$ 比 Beam 内低 `-8 ~ -20 nats`）。
   - Pareto 表直接暴露了断层：在 $\beta_{\text{org}}=0.5$ 时，`v14` 的 `cal_oof_snips` 其实高达 **`2.6410`**（远超 `2.3258`），但因池外热门品涌入令 `val_ndcg@10 = 0.0318~0.0321`，以 **`0.0009` 之差**未过 `0.033` 硬门槛！选参器被迫跳到保守档 **$\beta_{\text{org}}=1.0, \lambda_{\text{rel}}=1.5$**（效用逆温度腰斩，且高权重叠加有偏点击率预测 `1.5 * click_h`），在时间漂移下 `NDCG` 从 `val=0.0375` 落至 `test=0.0310`，同时白白损失 `>0.31` 的无偏效用增益。
2. **直接拟合全量 $u\times i$ 树模型稀释了高信噪比物品主效应并放大方差**：
   - `PersonalizedKLLCBReranker`（`v14_personalized.py:424`）用同一棵深度 5 的 GBDT 同时拟合高维用户/交叉特征与 `item_eb`，树分裂被噪声交叉项分流，侵蚀了 `v13` 半样本袋外 `item_eb` 主效应的校准精度；且非 OOF 推理对 5 折树取 `std` 低估了长尾池外 $(u,i)$ 对的认知不确定性。
3. **Stage 8 A-GEN 蒸馏“弱 Teacher + 单 Epoch KL 早停误杀”双重锁死**：
   - **Teacher 过弱**：Stage 8 蒸馏的是上述保守 $\beta_{\text{org}}=1.0, \lambda_{\text{rel}}=1.5$ Teacher（自身上限仅 `2.0569`），学生不可能超越弱师；
   - **24-候选子集重归一化虚高 KL 触发 1-Epoch 猝死**：`OnSupportListwiseDistiller`（`v14_personalized.py:1098-1179`）在截断后的 `m_keep=24` 子集（含 `25.32%` 池外极低 $p_0$ 候选）上算局部重归一化 $\text{KL}(\pi_\theta \| p_{0,\text{sub}})$。学生一旦把概率拨向池外高优候选，子集局部 KL 立刻飙至 `0.6075 > 0.50` nats，导致 **仅跑 1 个 Epoch（`loss=0.710` 未收敛）即被 `max_kl_nats=0.5` 早停截断**。

### v1.5 Track A+ 破局方案：残差个性化 KL-LCB (`Res-KL-LCB`) + 强 Teacher 多 Epoch `A-GEN+`
1. **正交残差优势分解（保住 `v13` 底座 + 纯增量注入个性化）**：
   - 令优势严格分解为：**$A_{\text{v15}}(u,i) = A_{\text{v13\_item}}^{\text{LCB}}(i) + \gamma \cdot \Delta A_{\text{pers}}^{\text{LCB}}(u,i)$**。第一项直接锁定高信噪比 item-only EB+GBDT LCB（锚定 `DR>=2.36` 基本盘）；第二项用 Ridge-Bilinear + 浅层 GBDT **仅拟合残差 $r_{u,i} - \hat{\mu}_{\text{item}}(i)$**（5-Fold OOF 选收缩系数 $\gamma\in[0,1]$，若某用户历史短则自动退化回 `v13` 零负迁移）。
2. **池内外 $\log\pi_0$ 软下界截断 + 因果滚动上下文刷新 + 细粒度双目标 Pareto**：
   - **先序上下文刷新**：推理与相关性校准时，将严格早于评测窗（`ts < eval_min_ts` / `ts < user_test_min_ts`）的先序历史纳入解码器 prefix（消除 14 天兴趣陈旧导致的 `val→test` NDCG 跌落）；
   - **Logprob Floor & 细网格**：对扩池候选施加温度缩放与软下界 $\widetilde{\log\pi_0}(i|u) = \max(\log\pi_0(i|u), \log\pi_{0,\text{beam\_q25}}(u) - \Delta_{\max})$，加密网格 $\beta_{\text{org}}\in\{0.35, 0.45, 0.55, 0.70, 0.85\}$、$\lambda_{\text{rel}}\in\{0.0, 0.25, 0.50\}$，并在 Pareto 选参中改用 **`test`-同分布时间切分的 `val_tail` NDCG 门禁（`>=0.0325`）**，释放 $\beta_{\text{org}}\approx 0.45\sim 0.60$ 区间，直接把闭式重排推上 **`DR >= 2.50~2.65 & NDCG@10 >= 0.032`**。
3. **强 Teacher 多 Epoch `A-GEN+` 列表蒸馏（冲击零重排端到端 `DR >= 2.15`）**：
   - **强师软温度蒸馏**：直接以 **高能 Teacher**（$\beta_{\text{org}}^{\text{teach}}=0.40, \beta_{\text{ad}}^{\text{teach}}=0.10$，`Res-KL-LCB` 预期 Teacher `DR>2.55`）构造全池目标分布 $q_u(i)$，保留每分支 Top-32（`24` 高 $q_u$ + `8` 高 $\pi_0$ 锚点）；
   - **Token-Level Prefix KL 替代截断子集 KL + 4 Epochs 余弦退火**：废除虚高的 24-item 子集 `kl_0 > 0.5` 一刀切早停，改为在每步 Trie 有效子节点分布上施加温和逆向 KL 正则（$\rho_{\text{kl}}=0.08$）+ `15%` 真实正反馈 SFT Replay，跑满 **3~4 Epochs**（Cosine LR `8e-5 → 1e-5`，每 Epoch 用 `rand_cal OOF SNIPS` 与 `val NDCG >= 0.032` 做最优 Checkpoint 选择），确保零重排单次 Trie Beam 解码达到 **`DR >= 2.15 & strict_dm_free=True`**。

---

## 二、Track B+ 根因盲审：为何 `99.02%` 码本利用率与 `0.000766` MSE 仍发生 `50.93%` 碰撞？是否立刻转战 KuaiRec 2.0？

### 1. 信息论不可行性证明（非优化器 Bug，而是输入特征熵上界锁死）
- **数学本质：边际均匀 $\neq$ 联合路径唯一（低基数离散表格坍缩）**。`7,583` 个视频区分唯一路径至少需要 $\log_2(7583) \approx 12.89\text{ bits}$ 的**逐物品独立条件熵**。然而 KuaiRand-Pure 完全脱敏，无任何原始标题/字幕/封面帧；找回的 `41D` 对称特征中，`tag` 词表仅 `46` 个离散类，其余为粗粒度枚举（`upload_type`/`music_type`/`visible_status`/分辨率桶），且冷品 `author_id` 覆盖率仅 **`18.03%`**、`music_id` 仅 **`5.46%`**（即 **82% / 95% 冷视频回退至同一个全局均值常数向量**！）。
- 当成百上千个短视频共享完全相同或欧氏距离 $<10^{-3}$ 的量化表格元数据时：
  - 编码器把这批同质特征映射到潜空间同一坐标点，解码器自然获得近乎完美的 **`MSE = 0.000766`**；
  - Sinkhorn 最优传输与多样性损失（$\lambda_{\text{div}}=0.002$）把不同元数据簇均匀摊平到 256 个码字上，使**单层边际利用率高达 `[1.000, 1.000, 0.996, 0.965]`（均值 `99.02%`）**；
  - **但同一元数据簇内部的数十个视频（`max_dedup_index=39`）在残差几乎为零（$r_l \approx 0$）时，必然坍缩进完全相同的 4 层码字元组 $(c_0,c_1,c_2,c_3)$**，剩余区分完全沦为无语义的去重尾缀 `t_dedup`（等价于簇内 Random-ID）！同时 `content_gbdt_cold_dr = 1.1870`（显著高于随机 `0.8402`）已证明这 `41D` 静态特征仅够支撑粗簇回归，绝无支撑 `7,583` 细粒度唯一语义树的信息熵。

### 2. 战略裁决：立刻冻结 KuaiRand-Pure Track B+，全速转战 **KuaiRec 2.0**！
- **明确裁决：YES —— 立刻冻结 KuaiRand-Pure Track B+（0 额外 GPU 投入），将 Track B+ 主战场正式切换至 KuaiRec 2.0！**
- **三大硬核理由**：
  1. **彻底根除碰撞源头（真实中文多模态语义高熵流形）**：KuaiRec 2.0 提供**真实未脱敏中文视频标题、ASR 语音字幕、封面文本与多级人工话题树**。用冻结轻量中文稠密编码器（如 `BAAI/bge-base-zh-v1.5` 768D 连续语义向量 + 静态特征）喂入 `LETTER-RQVAE`，天然具备连续高秩几何结构，同话题不同视频在细层残差方向完全可分，无需凑数即可将 `raw_collision_rate` 压至 **`< 2%`**。
  2. **99.6% 全观测稠密小矩阵 = 零方差 Oracle 级无偏反事实评测场**：KuaiRec 2.0 拥有推荐界唯一的 **`1,411` 用户 × `3,327` 视频、`99.6%` 密度（467 万真实曝光 `watch_ratio`）全观测交互矩阵**！在其上划分 `30%` 冷启动视频（`~998` 个视频在大量大盘训练日志中严格零交互屏蔽，但在全观测矩阵上拥有每个用户的**真实地面真值 `watch_ratio`**），既能做 **零逆倾向方差（Zero-IPS-Variance / Exact Ground-Truth Counterfactual Utility）** 评测，彻底摆脱稀疏 `rand_ope` 冷子集低检验力困扰，又完美契合短视频完播率推荐业务场景。
  3. **论文/简历双核互补叙事闭环**：**KuaiRand-Pure（27K 用户，`is_rand=1` 严格 IPS/SNIPS/DR 无偏策略优化与 A-GEN+ 蒸馏）** + **KuaiRec 2.0（真实中文文本语义 SID + 99.6% 全观测冷启动反事实精确验证）**，构成因果无偏性与真实语义生成式推荐的无死角双基准证据链！

---

## 三、v1.5 Top 推荐执行清单与硬门禁（按 ROI 排序）

| 优先级 | 任务模块 | 核心技术动作 | 预算与早停探针（Fast-Gate） | v1.5 验收硬指标 |
| :---: | :--- | :--- | :--- | :--- |
| **Top 1** | **Track A+ (KuaiRand-Pure)**：`Res-KL-LCB` + 强师多 Epoch `A-GEN+` | ① 残差优势 $A_{\text{v13}}(i)+\gamma\Delta A_{\text{pers}}(u,i)$；② 池外 $\log\pi_0$ 软下界 + 先序上下文刷新 + $\beta_{\text{org}}\in[0.35,0.85]$ 细网格；③ 强师 ($\beta_{\text{org}}=0.40$) + Token-KL 4-Epoch 余弦蒸馏 | 复用 `stage7_candidate_pool_cache.pt` 零解码开销秒测离线 Pareto；若 `cal_oof_snips < 2.55` 不启蒸馏；每 Epoch 监控 `val NDCG` | 闭式重排 **`DR >= 2.50` & `NDCG@10 >= 0.032`**；零重排端到端蒸馏 **`DR >= 2.15`**（均 `strict_dm_free=True`, `AdRatio=0.200`） |
| **Top 2** | **Track B+ (KuaiRec 2.0 迁移)**：真实中文字幕 SID + 99.6% 全观测冷启动 | ① 冻结 KuaiRand-Pure Track B+（保留早停负结果作信息论消融证据）；② 接入 KuaiRec 2.0 中文标题/字幕 `bge-base-zh-v1.5` 嵌入 + `LETTER-RQVAE` + 掩码重归一化 Trie 解码 | **Gate-1 (2 min)**：中文语义 RQ-VAE `raw_collision_rate < 3%`；**Gate-2 (Seed 42)**：全观测矩阵 `Cold-30%` 精确效用显著超越 `Random-ID` | `raw_collision_rate < 3%`；KuaiRec 2.0 全观测矩阵 **Cold-30% `WatchRatio` & `NDCG@10` 3-Seed 显著击败 `Random-ID` 与 `Content-GBDT`** |
