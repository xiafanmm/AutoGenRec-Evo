# AutoGenRec-Evo 模型能力跨越式突破：第一性原理诊断与演进方案

> **代码基线**：`master` @ `v1.5.1-kuairec-ready` (`28d8993`) ｜ **红线约束**：零源码改动、严禁触碰 `eval_locked/`（`git diff v0.1-p0 -- eval_locked/` = 0B）、不增硬件预算（单卡 T4 15GB / L4 24GB）、不牺牲功能与可维护性。  
> **核心靶点**：同步突破 **严格因果无偏效用（`item_dr` / `item_snips` / `pos_dr`, `strict_dm_free=True`）× 个性化相关性（`Real NDCG@10` / `PermGain CI>0`）× 零在线重排端到端质量 × 冷启动泛化**。

---

## 一、摸清现状：一手实测基线与源码级死锁诊断

### 1.1 真实 KuaiRand-Pure（27,076 用户，`rand_ope=593,030`）实测基线（全组 `AdRatio=0.200 / 0` 连出违规）

| 策略（来源：`v15_full_execution_report.md` / `v15_agen_plus_report.md` / `v13_final_battle_report.md`） | 在线重排 | `item_dr` | `item_snips` | `pos_dr` | `PermGain` (95% CI) | Real `NDCG@10` | `watch_ratio_snips` | `strict_dm_free` |
| :--- | :---: | ---: | ---: | ---: | :--- | ---: | ---: | :---: |
| `sft`（4L RQ-VAE 19.47M，v1.5） | **零重排 E2E** | `1.7208` | `2.0502` | `1.6200` | `+0.2736 [+0.079,+0.509]` | `0.0341` | `0.3129` | anchor |
| `random_id_ablation`（4L 0% 碰撞，v1.3） | **零重排 E2E** | `1.8624` | `2.1701` | — | — | **`0.0380`** | — | `False` |
| `v15_agen_plus_e2e`（8:2 Token-KL 蒸馏） | **零重排 E2E** | `2.0660` | `2.3815` | `2.0069` | `+0.1887 [-0.041,+0.370]` | `0.0341` | `0.2196` | **`True`** |
| `v15_residual_kl_lcb`（Kill-Rule） | 闭式重排(241) | `2.1435` | `2.4059` | `2.1738` | `+0.1148 [-0.140,+0.310]` | `0.0315` | `0.1985` | **`True`** |
| `v13_item_only`（v1.4.2 扩池 / v1.5 同run） | 闭式重排(204) | `2.3637` / `2.1899` | `2.6775` / `2.5172` | `2.3204` / `2.1998` | `+0.4664` / `+0.2962` | `0.0303` / `0.0304` | `—` / `0.1919` | **`True`** |
| `global_top10_floor`（非个性化爆款地板） | 静态 Top-10 | `3.1207` | `3.2343` | `3.1585` | `0.0000` | `0.0080` | `0.1216` | `True` |

### 1.2 从源码挖出的 5 个根因级天花板（逐条对应文件/行号与实测证据）
1. **16.6–22.1 天上下文时间盲窗 + 交互与时间信号饥饿**：`v15_residual_agen_summary.json` 实测 `train_max_ts` 早于 `rand_cal` **5.52 天**、早于 `rand_ope` **16.61–22.07 天**；但 `scripts/run_v15_residual_agen.py:185,195` 与 `models/genrec/train_sft.py:612` 推理仅用冻结在 Day 8 的 `train_df` 历史，`val_df`（21.5 万）与先序 `rand_cal`（59.3 万）全被丢弃。叠加 `train_sft.py:366-372` 丢弃全部 `click==0` 跳过曝光、`model.py:164,172` 无 `Δt`/新近度/时长分桶编码、`train_sft.py:439` + `model.py:327` 仅用**用户级标量权重**而非逐物品效用权重，直接锁死 `NDCG@10 ~0.034`。
2. **负价值 Tokenizer（9 维退化标量量化）+ 抛弃码本几何 + 束剪枝失真**：`data/preprocess.py:29,384,392` 的 `item_features.npy`（32D）有 21 维零填充、仅 9 维非常量标量（无协同 SVD、无 `tag/author/music`），`models/rqvae/train_rqvae.py:175` 对其量化把不同兴趣但同分辨率/时长的视频强聚同一前缀，实测比随机码倒退 **`-13%` NDCG（`0.0330 vs 0.0380`）与 `-8%` DR（`1.7208 vs 1.8624`）**。`model.py:181,193` 又丢弃 RQ-VAE 码本向量用随机高斯初始化；`trie.py:171,214` 在 Track A 关闭掩码重归一化导致分支因子偏差；`trie.py:876,905` 并非真正自回归生成 Slate，而是用 5 步 `beam-24/128` 近似单步 Top-K 打分，白丢 `27.13%` 束外高价值候选（`kept_from_beyond_prefix_ratio`）。
3. **四阶段传话筒 + 8 维残差 Critic 盲于序列隐状态 + `-4.0` 全局下界毁掉 `PermGain`**：`v15_residual_agen.py:142` 的 Stage-2 残差仅用 8 维手工标量、完全丢弃 19.47M Transformer 隐状态 `h_u ∈ R^384`（`residual_target_r2=0.0181`）；`v15_residual_agen.py:502-503` 对全局 `EB_top_20` 强抬 `lp0 = max(lp0, q25-4.0)`，抹平 `-10~-14 nats` 个性化惩罚，致 `v15_residual_kl_lcb` 的 `PermGain` 暴跌 `-61%`（`+0.2962 → +0.1148`，CI 跨零）；`v15_residual_agen.py:866-870` 仅在截断 24 候选上算平移不变 `log_softmax` 且 `sft_nll` 钉死低效用 SFT Top-1，致 `pos_dr (2.0069) < item_dr (2.0660)`。
4. **原始时长混淆（Duration Confounding）**：`eval_ope/unbiased_ope.py:85` 按原始 `play_time/10` 计效用，`global_top10_floor` 靠推超长视频将 `play_dr` 拉至 `28.5s` 但 `watch_ratio_snips` 暴跌至 `0.1216`（vs SFT `0.3129`）；个性化的真正红利区间在于同时实现高 `watch_ratio` 与高 `play_time`。
5. **待补采的缺失基线数据与采集命令（严禁编造数字，落地前先补齐三组一手锚点）**：
   - **(M1) 时间窗因果覆盖率与零重训上下文衰减**：采集 `val_df`/`rand_cal` 相对 `test_df`/`rand_ope` 的用户活跃覆盖率、`ts` 间隔分布，以及冻结 SFT 切换 `train` vs 因果 `train∪val` 上下文的 `NDCG@10` 增量。命令：
     - `python -c "import pandas as pd; tr,va,te,rc,ro=[pd.read_csv(f'data/processed/kuairand_pure/{n}_interactions.csv') for n in ('train','val','test','rand_cal','rand_ope')]; print({k:(int(d.timestamp.min()),int(d.timestamp.max()),int(d.user_id.nunique())) for k,d in zip(('tr','va','te','rc','ro'),(tr,va,te,rc,ro))})"`
   - **(M2) 7.5K 全目录连续打分上界（量化 6-token SID + 束剪枝损失）**：采集 `train_df` 拟合轻量双塔 / SASRec-Dense 全目录精确 softmax 的 `Real NDCG@10`、`HR@10` 与 `rand_ope item_dr`。命令：
     - `python scripts/audit_rand_ope_gates.py --config configs/p1_kuairand_v11_4090.yaml`（并复用同口径 `eval_ope/unbiased_ope.py` 评估全目录 Dense 基线）。
   - **(M3) KuaiRec 2.0 `v1.5.1`（`9cbf1fc`）静态融合冷启动基线**：`v1.5.0` 纯文本因 8.60% 重名触发 9.00% 碰撞早停（净碰撞 0.40%），需采集 `v1.5.1` 融合后 `unique_embedding_ratio`、`raw_collision_rate` 与 `Cold-30% WatchRatio@10 / NDCG@10`。命令：
     - `python scripts/run_v15_kuairec_cold_sid.py --raw-dir /tmp/kuairec2_raw --seeds 42 --encoder-mode auto --output-dir /tmp/kuairec_v151_probe`

---

## 二、跳出原框架：范式级跃升与「可消灭的无效工作」

| 应当直接消灭/降级的旧工作 | 为什么从第一性原理上没有必要执行？ | 新范式替代方案 |
| :--- | :--- | :--- |
| **对 9 维脱敏标量跑 RQ-VAE 量化** | 无协同/无语义几何，量化后比 Random-ID 净亏 `-13%` NDCG 与 `-8%` DR | KuaiRand 切换 **CF-Anchored LETTER-SID**；解码升级 **连续-离散混合头** |
| **用 5 步 Beam-128 近似单步 Top-K 打分** | `trie.py:876-905` 未做 item 间自回归，却耗 T4 `12.69 GiB` / 数小时并丢 `27%` 束外高优项 | 单次前向输出 **混合全目录/语义锚定 Logits**（`<1ms`，零束剪枝、零碰撞损） |
| **4 阶段传话筒（Beam-128 → 8 维 GBDT → `-4.0` floor → 24 项截断蒸馏）** | 8 维 GBDT 盲于序列 `h_u`，全局 EB 地板毁 `PermGain`，24 项 `log_softmax` 漏概率质量且浪费 7h 算力 | **Backbone 隐状态神经残差 Critic + 全目录/均匀 `rand_cal` 直接 DR-AWR 端到端对齐** |
| **用户级标量权重 + 仅保留 `click==1` SFT** | 同一用户 0.5s 误点与 60s 完播同权，且抛弃 60% 曝光跳过负反馈与全部 `rand_cal` 无偏信号 | **逐物品 D2Q/效用加权 + 曝光去偏（Log-Q）+ 跳过负对比 + 严格因果滚动上下文** |

---

## 三、按性价比排序的 5 大第一性原理模型跃升方向

### 方向 1（P0 · 最高性价比）：严格因果滚动上下文 + 时间衰减 + 逐物品效用/去偏 SFT
- **现状与证据**：`run_v15_residual_agen.py:185,195` 在评估 `rand_ope`（滞后 16.6–22.1 天）与 `test_df` 时冻结 `train_df` 上下文；`train_sft.py:366-372,439` 丢弃所有 `click==0` 跳过样本并仅施加用户级标量权重；`model.py:164,172` 无 `Δt`/新近度/时长分桶输入。实测仅 `val→test` 3–5 天漂移即造成 `-17.3%` `NDCG` 衰减（v1.4.2 `0.0375→0.0310`）。
- **第一性原理方案**：推翻「冻结 `train_df` 点击序列 + 位置整型编码 + 用户级权重」假设：
  1. **严格因果滚动前缀**：评 `test_df` 用 `ts < test_min_ts` 的 `train∪val`；评 `rand_ope` 用 `ts < eval_min_ts` 的 `train∪val∪rand_cal`（硬断言 `ctx_max_ts < target_min_ts`，零未来泄漏），将盲窗从 `16.6–22.1d` 压至 `0–5d`。
  2. **时间与四态反馈编码**：在 `GenRecDecoder` 输入融合对数时间间隔 `bucket(log Δt)`、距今衰减与 4 态反馈（`SKIP / SHORT_CLICK / LONG_PLAY / HATE`）+ D2Q 分位桶嵌入；修正 `SIDSequenceDataset`（`train_sft.py:178`）对齐物品边界。
  3. **逐物品效用加权 + Log-Q 曝光去偏 + 跳过负对比**：按每步目标物品 $(u,i_t)$ 赋予 token 级权重 $w_{u,t}=\text{clip}(1+\alpha_p\text{D2Q}+\alpha_e\text{eCPM}-\alpha_h\text{hate})$，训练 logit 加流行度先验修正 $-\tau_{\text{pop}}\log\hat{p}_{\text{train}}(i)$ 去曝光偏置，并对同窗 `click==0` 跳过项施加轻量 unlikelihood/对比斥力。
- **收益与风险边界**：**实测推算**：仅消除 5–16 天滞后可追回 `val→test` `-17%` 衰减中的大半（`NDCG +0.004~0.007`）；**估算**：叠加逐物品效用+跳过对比+时间编码，零重排 SFT 底座可跃升至 **`NDCG@10 = 0.042~0.050`（+23%~47%），`item_dr = 1.95~2.15`**，且显著放大 `PermGain`。**防泄漏/防 Goodhart**：逐用户硬断言 `ctx_max_ts < eval_min_ts`；Log-Q 仅用 `train_df` 频次；`eval_locked/` 零触碰。
- **独立验证与早停判据**：① 0-训练验证：将现有 v1.5 SFT 推理上下文切为因果 `train∪val` 测 `val/test` 敏感性（`<3min`）；② 完整新 SFT 在 `val_df` + `rand_cal OOF` 消融；**早停**：若 `val_ndcg < SFT + 0.003` 或 `cal_snips < SFT + 0.10` 即停查特征噪声。

### 方向 2（P1 · 架构级破壁）：CF-语义锚定 Tokenizer + 连续-离散统一混合解码头
- **现状与证据**：`data/preprocess.py:384,392` + `train_rqvae.py:175` 仅量化 9 维标量，致 RQ-VAE SFT 全面输给 `random_id_ablation`（`0.0341 vs 0.0380` NDCG，`-13%`）；`model.py:181,193` 随机初始化 `token_emb` 丢弃码本几何；`trie.py:171,214` 默认关闭 `renormalize_masked_log_softmax`；单次 Top-K 强走 5 步 `beam-24` 丢失 `27.13%` 束外高优候选且占满 T4 `12.69 GiB`。
- **第一性原理方案**：推翻「弱标量独立量化 + 丢弃码本几何 + 纯 5 步束搜索近似单步打分」假设：
  1. **协同-语义锚定量化**：KuaiRand 将 `train_df` PPMI-SVD + 恢复的 `tag/author/music` + 静态元数据输入 **LETTER-RQ-VAE**（使 L0/L1 聚类真实协同兴趣邻域，而非分辨率）；KuaiRec 2.0 沿用 `v1.5.1` 中文 `bge` + 静态特征融合。
  2. **码本几何初始化 + 连续-离散双通路混合头**：`GenRecDecoder` 用 RQ-VAE 码本中心投影初始化 `token_emb` 并保留连续语义残差分支；输出侧提供**共享全目录连续-语义混合打分头** $s_\theta(u,i)=\langle z_u, W_{\text{id}} e_i^{\text{sid}} + W_{\text{sem}} e_i^{\text{sem}}\rangle$（7.5K–100K 目录单次矩阵乘 `<1ms`，零束剪枝、零碰撞损、且冷物品通过 $e_i^{\text{sem}}$ + 锚定码本前缀天然零样本泛化！）；离散 SID 分支全链路开启 **Trie 掩码训练 CE 与解码重归一化**。
- **收益与风险边界**：**实测推算**：仅消除当前 RQ-VAE 相对 `random_id_ablation` 的负迁移即保底 **`+0.004~0.005` NDCG、`+0.12~0.14` DR**；**估算**：混合全目录头消灭 27% 束剪枝与碰撞损，叠加方向 1 可将底座 `NDCG@10` 推至 **`0.048~0.058`**，同时推理耗时/显存降 **`5×–10×`**（T4 峰值 `12.69 → <4 GiB`）；KuaiRec 2.0 `Cold-30%` 借连续语义中心实现细层零样本泛化。**防泄漏**：warm CF 严格仅用 `train_df`/`warm_big`；冷物品 `e_i^{\text{cf}} \equiv 0` 仅走对称语义支路（`cold_interactions_leaked=0`）。
- **独立验证与早停判据**：KuaiRand 先验门禁 `raw_collision < 2%` 且纯 SFT 必须在 `val_df` 严格击败 `random_id_ablation`（`val_ndcg > RID`）；KuaiRec 2.0 先过 `seed=42` 碰撞 `<5%` 门禁再验 `Cold-30% WatchRatio@10` 显著胜 `Random-ID & Text-kNN`。

### 方向 3（P2 · 无偏效用主引擎）：Backbone 神经残差 Critic + 全目录直接 DR-AWR 端到端无偏对齐
- **现状与证据**：`v15_residual_agen.py:142` 的 8 维 GBDT 残差仅得 `residual_r2=0.0181`；`v15_residual_agen.py:502-503` 的 `-4.0` 下界把全局 `EB_top_20` 灌进每个用户，致 `PermGain` 跌 `-61%`；`v15_residual_agen.py:866-870` 截断 24 候选蒸馏丢失 `18.3%` 教师 DR 增益且钉死 SFT Top-1；而 59.3 万行**均匀随机无偏 `rand_cal`** 从未直接驱动神经网络策略梯度！
- **第一性原理方案**：推翻「离线 Beam-128 → 8 维 GBDT → 24 项截断蒸馏」传话筒范式：
  1. **Backbone 隐状态正交神经残差 Critic**：直接在方向 1+2 的 19.47M Transformer 序列隐状态 `h_u` 上挂轻量双线性/MLP 残差头 $\hat{Q}_\phi(h_u,i)=\hat{\mu}_{\text{EB}}(i) + f_\phi(\text{sg}(h_u), e_i) - \mathbb{E}_u[f_\phi]$，在 `rand_cal` 上做 5-Fold User-Disjoint OOF + 3-Bootstrap 悲观 LCB（严格排除 `user_eb`、零折内 EB 泄漏），把真实序列意图注入无偏效用估计。
  2. **全目录无偏 DR + Soft-AWR 直接端到端优化（零在线重排）**：利用 `rand_cal` 均匀采样恒定倾向 $p_0=1/|\mathcal{P}|$ 的数学性质，结合全目录 LCB 优势 $\tilde{A}_{\text{LCB}}(u,i)$，在**完整目录/全 Trie 分布**上直接优化端到端策略 $\pi_\theta(i|h_u)$：
     $$\mathcal{L}_{\text{E2E}}(\theta)=\sum_{b\in\{\text{org,ad}\}} w_b\Big[\mathrm{KL}\big(q_{\text{full}}^{(b)}(u)\,\|\,\pi_\theta^{(b)}(\cdot|h_u)\big)+\rho_b\,\mathrm{KL}_{\text{full}}\big(\pi_0^{(b)}\,\|\,\pi_\theta^{(b)}\big)\Big]+\lambda_{\text{awr}}\mathcal{L}_{\text{rand\_cal-AWR}}+\mu\mathcal{L}_{\text{pos-replay}}$$
     彻底废除全局 `EB_top` `-4.0` 截断地板与 24 项子集 `log_softmax` 泄漏，并对优势加入 `watch_ratio` 软护栏防超长视频 Goodhart。
- **收益与风险边界**：**实测推算**：v1.5 弱 8 维教师（`2.14`）经有损 24 项蒸馏仍保留 `81.7%` 净 DR 增益（`2.066`）；**估算**：升级 Backbone 神经残差（释放 `h_u` 个性化信号）+ 全目录无损 DR-AWR 直接训练，零在线重排端到端有望冲击 **`item_dr = 2.55~2.85+`（`+48%~65%` vs SFT）、`item_snips >= 2.85`、`PermGain >= +0.35 (CI_low > 0)`、`Real NDCG@10 >= 0.044+`**，全线 `strict_dm_free=True`。**防 Goodhart/防泄漏**：所有 Critic/选参/训练严格止步 `rand_cal`（`rand_ope_touched=False, test_touched=False`）；强制 `watch_ratio_snips >= 0.25`、`hate_snips <= SFT`、`AdRatio == 0.200`。
- **独立验证与早停判据**：P0 OOF 门禁：Backbone 神经残差 Critic 在 `rand_cal` 5-Fold User-Disjoint OOF 必须达成 **`delta_R2 >= +0.030`**（显著超越 v1.5 `+0.0177`）且 **`delta_tau >= +0.015`**，否则降级排查特征；E2E 策略须在 `(cal_oof_snips >= 2.75, val_ndcg >= SFT)` 过闸后才允许单次只读评估 `rand_ope`。

### 方向 4（P3 · 列表级对齐与位置校准）：Multi-Interest 多意图查询 + DCG 感知 Plackett-Luce 端到端 Slate 解码
- **现状与证据**：`v15_residual_agen_summary.json` 显示 `sft` (`pos_dr 1.6200 < item_dr 1.7208`) 与 `v15_agen_plus_e2e` (`2.0069 < 2.0660`) 均存在“高价值项沉底”问题——主因 `v15_residual_agen.py:869` 钉死低效用 SFT Top-1 且损失位置盲；`trie.py:876-905` 由单一向量 `h_u` 独立出 Top-10，易在同兴趣簇内堆叠近重复视频，拖累 `Recall@10` 与 `pos_dr`。
- **第一性原理方案**：推翻「单意图向量 + 位置盲均匀列表 KL」假设：在 Decoder 顶层增加 $M=4$ 轻量 **Multi-Interest Query Heads**（`<0.5%` 参数量），训练端改用 **DCG 位置加权 Plackett-Luce / ListNet 无偏效用损失**（让高个人效用×高相关项优先占据 Rank 1–3，取消 `sft_anchor_pos` 单点硬钉死），推理端对 $M$ 路意图分数做零参数 **DPP / 语义去冗余贪心 Slate 组装**（`<0.3ms`，仍为零在线重排器）并保留硬 `AdRatio=0.200 / 0` 连出约束。
- **收益与风险边界**：**估算**：反转 `pos_dr < item_dr` 倒挂，**`pos_dr +0.10~0.20`**（使 `pos_dr >= item_dr`），**`Recall@10` 与 `NDCG@10` 再增 `+5%~12%`**，`watch_ratio_snips` 稳于 `>= 0.27`。**防 Goodhart**：保持 `AdRatio=0.200 / 0` 连出硬约束与 `pos_dr`/`emp_prop_dr` 双重审计。
- **独立验证与早停判据**：在方向 3 底座上做单因素消融（Single-Head vs Multi-Interest + Plackett-Luce）；**早停**：若 `cal_oof pos_dr - item_dr <= 0` 或 `val_recall@10` 增益 `< +0.002`，则撤回多头以保简洁。

### 方向 5（P4 · 算力杠杆与冷启动闭环）：主链路去冗余瘦身 + KuaiRec 2.0 `v1.5.1` 真实多模态冷启动终验
- **现状与证据**：`v15_track_a.log` 耗 T4 **~7h / 19.35 CU**，绝大部分花在 `beam-128` 离线抽取、241 候选重打分与 24 项微批蒸馏；KuaiRec 2.0 `v1.5.1` (`9cbf1fc`) 已补齐 Zenodo `18164998` 与零泄漏静态融合，尚缺真实 GPU 实测。
- **第一性原理方案**：在方向 2+3 跑通后，将离线 `beam-128` + `stage7` 缓存 + 8 维 GBDT 降级为只读对照组，主链路直接走 **“滚动因果 SFT → Backbone 神经残差 → 全目录 DR-AWR E2E”**，单次实验耗时压降至 **`<1.5h / <4 CU`（5× 算力杠杆）**，将节省算力投入 3-Seed 置信区间复验与 KuaiRec 2.0 `Cold-30%` 混合语义-码本解码终局验证。
- **收益与风险边界**：同 T4/L4 预算下迭代吞吐提升 `5×`，并补齐跨数据集冷启动零样本泛化闭环；若 KuaiRec 2.0 `v1.5.1` 静态融合后净碰撞仍 `>= 5%`，按 `unique_embedding` 下界独立审计并启用方向 2 连续语义主通路。
- **独立验证与早停判据**：KuaiRec 2.0 `seed=42` 先行门禁：`raw_collision_rate < 5%` 且 `Cold-30% WatchRatio@10` 95% CI 显著胜 `Random-ID` & `Text-kNN` 才扩跑 `seeds=[1024, 2025]`，否则单种子止损归档。

---

## 四、分阶段落地优先级与严格门禁路线（零 `eval_locked/` 触碰）

| 阶段 | 执行内容 | 依赖与算力 | 核心放行门禁（过闸才进下一阶段） |
| :---: | :--- | :---: | :--- |
| **Phase 0** | 补采缺失基线 **(M1)+(M2)+(M3)**（因果窗衰减、Dense 全目录上界、KuaiRec `v1.5.1` seed=42） | ~1h / ~2 CU | 拿到三组一手实测锚点，确认因果滚动窗与静态融合真实收益 |
| **Phase 1** | 落地 **方向 1（因果滚动+时间/逐品效用去偏 SFT）+ 方向 2（CF-LETTER + 混合全目录解码头）** | ~1.5h / ~3 CU | 零重排 SFT 底座 `Real NDCG@10 >= 0.044`（稳超 `RID 0.0380`）且 T4 峰值 `<6 GiB` |
| **Phase 2** | 落地 **方向 3（Backbone 神经残差 Critic + 全目录 DR-AWR 直接端到端对齐）** | ~1.5h / ~3.5 CU | P0 `delta_R2 >= 0.030`；零重排 E2E 达 **`item_dr >= 2.50, PermGain CI_low > 0, NDCG >= 0.044, strict_dm_free=True`** |
| **Phase 3** | 落地 **方向 4（Multi-Interest + DCG-Plackett-Luce）+ 方向 5（3-Seed 复验 & KuaiRec Cold-30%）** | ~2.5h / ~5 CU | `pos_dr >= item_dr`、`watch_ratio_snips >= 0.25`、KuaiRec Cold-30% 3-Seed 显著胜 `RID` |
