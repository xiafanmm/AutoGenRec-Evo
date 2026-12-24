# AutoGenRec-Evo v1.4 决策委员会备忘录（Gemini 4 Carbon High）

> **基线锚点**：`v1.3.0-unbiased-verified` (`40d7b73`) ｜ `eval_locked/` 零改动 ｜ 算力策略：**不设硬 CU 上限、高频过程监控、无收益果断早停**
> **全周期硬门禁（所有实验强制继承）**：(1) `git diff v0.1-p0 -- eval_locked/` 恒为 `0` 字节；(2) 主结论仅认严格因果 `rand_cal → rand_ope`（`rand_ope_touched=False, test_touched=False`，全量 `27,076` 用户，3 Seeds `[42,1024,2025]`）；(3) 必须通过 `strict_dm_free_gain_passed=True`（配对 95% CI `ΔDR>0` 且无 DM `ΔSNIPS>0, ΔIPS>0` 同向），严守 `AdRatio==0.200`、`ConsecAdViol==0`；(4) 新增 **Watch-Ratio DR（`play_time/duration`）与 `hate_dr` 上界门禁**，封堵“靠推长视频刷时长”的第二层 Goodhart。

---

## 一、v1.3 源码级瓶颈诊断（基于 `40d7b73` 代码与原始评测 JSON）

1. **主战 A 为何停在 `DR=2.2852` 且 `NDCG@10` 跌至 `0.0268`（`-18.9%`），以及 `CF-Margin-DPO` 为何崩至 `0.0097`**：
   - **可加主效应抵消退化**：`posttrain/unbiased_direct.py:139` 与 `eval_ope/unbiased_ope.py:322` 仅喂入可分离边际特征 `[user_6d, item_9d, user_eb, item_eb]`，**零序列/协同交叉项（$u\times i$）**（致 DM OOF $R^2$ 仅 `0.0546`）。树模型退化为 $\hat{r}(u,i)\approx g(b_u)+f(\mu_i)$，代入优势 $A(u,i)=\hat{r}(u,i)-\mathbb{E}_{\pi_0}[\hat{r}(u,\cdot)]=f(\mu_i)-c_u$ 后**用户项恒等抵消**，实质退化为非个性化全局爆款倾斜；叠加内层 1D 无约束 SNIPS 选参撞穿网格下界 $\beta=0.25$，压制个性化 `NDCG` 并使 `hate_dr` 升 `7.3×`（`0.00038→0.00275`）。
   - **离线成对 DPO 双重失配**：`unbiased_direct.py:580` 硬编码 `feedback_ids=0`（破坏 SFT `FEEDBACK_POS=1` 条件分布），且在 `π0≈0` 的随机曝光离轨对上全词表更新 6 步 token，摧毁浅层前缀校准。
2. **主战 B 为何 Cold-30% 显著负于 Random-ID（`ΔDR=-0.2906`，`seed=42` 16k 用户 `-0.5380 [-0.783,-0.257]`）**：
   - 弱特征至多令 SID 退化至随机（`ΔDR→0`），**显著负于随机证明存在源码级反向选择 Bug**：
     (a) **核心语义列漏读**：`KuaiRand-Pure` 的 `video_features_basic_pure.csv` 话题列名为多标签字符串 **`tag`**（非 `video_tag_id`），且含 **`author_id` / `music_id` / `upload_type`**；`preprocess.py:29` 与 `depollute_features.py:130` 将其 **100% 丢弃**（`v13_cold_sid_seed42_summary.json` 证实仅编码了 `['music_type','visible_status']` + 宽高时长），致原始碰撞率高达 **`27.72%`**；
     (b) **未重归一化 `log_softmax` 惩罚热簇冷兄弟（致命 Bug）**：`models/genrec/trie.py:194-196` 在 `masked_fill(~step_mask, -inf)` **之前**对全词表算 `log_softmax`！当冷物品 $c$ 与热门热物品 $w$ 共享粗前缀 $(c_0,c_1)$ 时，warm SFT 将 99% 概率集中于 $w$ 的细层 `(c2,c3,t_dedup=0)` 并负梯度压制 $c$ 的叶节点；评测 `cold_30` 掩掉 $w$ 后，$c$ 承受 `-6~-11 nat` 惩罚，**迫使 Beam Search 系统性逃离所有热活跃语义簇、坍缩至冷门死簇（`click_dr=0.1394` vs RID `0.2425`）**；
     (c) **冷热流形分裂**：`depollute_features.py:235` 热品用真 24D SVD、冷品用低秩 Ridge 投影，违背共享编码分布不变性。
   - **关于 `KuaiRand-1K/27K` 与外部多模态的硬裁决**：**严禁将 `rand_ope` 迁往 `1K/27K`**（三版本共用同一 `7,583` 随机池，池外数百万视频 `propensity≡0` OPE 无定义，且 `1K` 随机行缩水 `27×` 致 `MDE≈1.98`）；同时 KuaiRand 全脱敏无原始文本/视频帧。应先在 **KuaiRand-Pure 7.5K** 修齐上述 3 处硬伤完成无偏证伪，仅在需验证“真实文本多模态 × 50K+ 大词表”时单列 **MIND-Large / Amazon** 独立冷启动基准（不混用 OPE 叙事）。

---

## 二、v1.4 按 ROI 排序的三大实验方向（含数学规格、门禁与早停线）

### ROI #1（主战 A 冲刺 `DR 2.65~3.05+` & `NDCG@10 >= 0.034`）：个性化交互 `A_LCB(h_u,i)` + 在轨列表蒸馏策略迭代 + 拉格朗日 Pareto
- **假设**：注入用户序列隐状态与协同交叉特征可打破 $A(u,i)$ 主效应抵消（将 `rand_cal` OOF $R^2$ 从 `0.055` 抬至 `>0.11`）；在扩召回支撑域 $\mathcal{C}_{256}(u)$ 上做拉格朗日双目标约束的端到端列表软标签蒸馏（`π0→π1`）叠加闭式重排（`π2`），可同时推高 `item_dr` 与 `NDCG@10`。
- **数学与架构规格（修改 `posttrain/unbiased_direct.py`、`eval_ope/unbiased_ope.py`，新增 `scripts/run_v14_pareto_policy_iter.py`）**：
  1. **交叉拟合 `Dual-Tower × HistGBDT` 个性化优势与高检验力 DM**：仅用 `train_df` (`ts<=train_max_ts`) 与 `rand_cal` OOF 折构造 $u\times i$ 特征：① 冻结解码器末步向量 $z_u\in\mathbb{R}^{384}$ 与 `rand_cal` 双塔物品头内积 $\langle z_u, v_i\rangle$（多任务拟合 click/D2Q-watch/hate）；② `train_df` 64D PPMI-SVD / BPR 内积 $\langle e_u, e_i\rangle$ 及用户历史 `tag/author` 亲和度；③ `rand_cal` 后半窗存活指示 $\mathbb{I}[c_{\text{cal\_H2}}(i)>0]$（纯因果剔除过期零支撑品，挽回 `2.7%` ESS 流失）。在 `rand_cal` 上训练 $B=10$ 用户聚类 Bootstrap 集成输出 $A_{\text{LCB}}^{\text{pers}}(h_u,i)=\hat{\mu}(h_u,i)-\alpha\hat{\sigma}(h_u,i)-\mathbb{E}_{\pi_0}[\cdot]$，同步升级 `HistGBDTCrossFitDirectModel` 压窄 DR CI。
  2. **双目标拉格朗日 Pareto 选参（区分 `<ORG>/<AD>` 温度）**：由于全库仅 `~74` 个 `<AD>` 物品却占 20% 槽位且几乎不影响有机 `NDCG@10`，解耦 $(\beta_{\text{org}}, \beta_{\text{ad}})$，严格在 `(rand_cal_val, val_df)` 上求解带约束对偶问题：
     $$\max_{\beta_{\text{org}},\beta_{\text{ad}},\alpha,\lambda_{\text{rel}}} \widehat{\text{DR}}_{\text{cal\_val}}(\pi) \quad \text{s.t.}\quad \text{NDCG@10}_{\text{val}}(\pi) \ge \text{NDCG@10}_{\text{val}}(\pi_{\text{SFT}}) + 0.0005,\;\; \widehat{\text{Hate}}_{\text{cal\_val}}(\pi) \le 1.3\times \widehat{\text{Hate}}_{\text{SFT}}$$
  3. **端到端在轨列表蒸馏（`On-Support Listwise Policy Iteration`）**：修复 `feedback_ids`（严格保留 `FEEDBACK_POS/NEG`）；构造支撑集 $\mathcal{C}_{256}(u)=\text{Beam}_{192}(\pi_0)\cup\text{Top}_{64}(\text{SVD}_u \cap P_{\text{cal\_H2}})$ 及闭式目标分布 $\pi^*(i|h_u)\propto \pi_0(i|h_u)^\eta \exp\big((A_{\text{LCB}}^{\text{pers}}(h_u,i)+\lambda_{\text{rel}}\hat{s}_{\text{click}}(h_u,i))/\beta_{\text{type}(i)}\big)$；最小化列表交叉熵 $\mathbb{E}_u[\text{KL}(\pi^*(\cdot|h_u)\|\pi_\theta(\cdot|h_u))] + \gamma\mathcal{L}_{\text{CE}}$ 更新 Trie 浅层路由得 $\pi_1$，再重抽 `M=256` Beam 做二阶 Pareto-LCB 重排得 $\pi_2$（在 `Random-ID` 与去毒 `SID` 双底座验证）。
- **成功门禁**：`rand_ope` 3-Seed `item_dr >= 2.65`（冲击 `3.0`），配对超越 `kl_lcb_rerank_sft (2.2852)` 且 `strict_dm_free_gain_passed=True`；`Real NDCG@10 >= 0.0335`；Watch-Ratio DR 同向显著为正。
- **过程监控与早停止损**：
  - **Stop-1（0.3 CU，OOF 信号门）**：若加入 $u\times i$ 特征后 `rand_cal` 5-Fold OOF 效用 $R^2 < 0.090$（vs v1.3 `0.0546`）或 OOF click AUC `< 0.72`，立停端到端蒸馏，仅保留 $\mathcal{C}_{256}$ 双温度 Pareto 闭式重排。
  - **Stop-2（1.5 CU，蒸馏每 0.5 Epoch 监控）**：若 `val_df NDCG@10 < 0.98 × SFT` 或 `rand_cal_val DR <= 2.35` 连续 2 次检出，立即中断训练回退至闭式 $\pi^*(\mathcal{C}_{256})$。

### ROI #2（主战 B 冷启动硬核破局）：全图谱特征找回 (`tag`+`author`) + `LETTER` 对比量化 + 掩码重归一化粗到细路由
- **假设**：找回漏读的 `tag/author_id/music_id` + 用 `LETTER` 共享内容编码器消除冷热流形分裂 + 修复 `trie.py:194` 细层负梯度误杀后，`Cold-30%` SID 将从负于随机反转为统计显著超越 `Random-ID` 与线性内容基线。
- **数学与架构规格（修改 `models/rqvae/{depollute_features,model}.py`、`models/genrec/trie.py`）**：
  1. **零泄漏内容与创作者图谱恢复**：直接解析 `video_features_basic_pure.csv` 的多标签 `tag`（Multi-hot SVD 16D）、`upload_type`、对数时长/画幅比，并**仅在 `warm_train` 上**聚合 `author_id` / `music_id` 的平滑 EB 协同先验（冷视频若属已知创作者则零泄漏继承创作者受众画像，新创作者平滑回退至 `tag` 均值；`cold_interactions_leaked == 0`）。
  2. **`LETTER` 对比对齐 RQ-VAE（100% 冷热同分布输入）**：冷热物品**统一仅输入上述干净特征 $x_i$**（彻底废除 `depollute_features.py:235` 的热真 SVD / 冷 Ridge 拼接不对称！）；在 4L 全层余弦 Sinkhorn RQ-VAE 上，**仅对热物品**施加协同对比损失 $\mathcal{L}_{\text{LETTER}} = \mathcal{L}_{\text{recon}}(x_i,\hat{x}_i) + \mathcal{L}_{\text{VQ}} + \lambda_{\text{cf}}\mathcal{L}_{\text{InfoNCE}}(\bar{q}_i, e_{i,\text{warm}}^{\text{SVD}}/\tau) + \lambda_{\text{div}}\mathcal{L}_{\text{unif}}$，且碰撞去重 `t_dedup` 改为按残差范数随机打散（禁按 `item_id` 顺序）。
  3. **粗到细掩码重归一化冷路由（修复 `trie.py:194`）**：冷集解码打分拆为**粗层全词表语义继承**（$l\in\{1,2\}$ 保留热簇概率 $\log P_\theta(c_0,c_1|h_u)$）+ **细层有效子节点重归一化**（$l\ge 3$ 先对 `~step_mask` 置 `-inf` 再算高温 $\tau_{\text{fine}}=2.5$ `log_softmax` + 内容双线性先验 $\gamma\langle u_{\text{tag}}, x_i\rangle$）；`full_pool` 解码引入 $\epsilon$-UCB 冷探索槽位打破 `cold_share=0.0`。
- **成功门禁**：全量 `27,076` 用户 × 3 Seeds 上 `cold_30` `ΔDR(SID - Random-ID)` 与 `ΔDR(SID - Cold_Content_GBDT)` 均满足 `strict_dm_free_gain_passed=True`，且 `warm_70` 不退化。
- **过程监控与早停止损**：
  - **Stop-1（0.2 CU，训 SFT 前 RQ-VAE 体检）**：若 `raw_collision_rate >= 5.0%`（v1.3 为 `27.72%`），或冷品 Top-5 同前缀热近邻在 `warm_train` 的共现率 `< 2.5×` 随机水平，**当场停机不跑 SFT**。
  - **Stop-2（2.2 CU，Seed-42 全量先行门）**：先单跑 `seed=42`（27K 用户）；若 `cold_30 ΔDR <= 0`，立即砍掉剩余 2 个 Seed，正式定论脱敏静态特征不足以支撑 7.5K SID，仅在独立 **MIND-Large（真实文本 BGE 嵌入，50K+ 词表）** 上跑 1 组外部多模态对照结案。

### ROI #3（源码高杠杆基座升级）：2D 去混杂全日志负反馈对比 SFT + 因果滚动前缀刷新 (`Causal Context Refresh`)
- **源码新发现**：(1) **14~22 天上下文陈旧失配**：`v13_final_battle_report.md` §2.1 显示 `train_max_ts` 停在 **4 月 16 日**，而 `rand_ope` 在 **4 月 30 日~5 月 8 日**；`run_v13_direct_unbiased.py:165` 评测 `rand_ope` 时竟丢弃了严格先序（`ts < eval_min_ts`）的 `val_df`（21.5 万行）与 `rand_cal`（59.3 万行）近期交互！(2) **63% 曝光未点击真负例丢弃 + 1D 权重硬伤**：`train_sft.py:293` 用 1D 用户标量权重（`0.5s` 秒滑与 `90s` 完播同权 `1.0`）且丢弃同会话曝光未点击样本；`user_features.npy` 仍有 `9/16` 列全零。
- **可执行规格（修改 `models/genrec/{model,train_sft}.py`）**：
  1. **2D Token 级去混杂加权 + 曝光负例 BPR-Unlikelihood SFT**：将 `GenRecDecoder.forward` 升级为 `(B,T)` 逐物品权重 $w_{u,i}=\text{clip}(\tilde{u}_{\text{D2Q}}(u,i)/\hat{\mu}_{\text{train}}(i)^{0.35}, 0.25, 4.0)$；引入同会话真实曝光未点击（`click=0, play<1.5s`）对比排斥损失与 `FEEDBACK_SKIP=3` 反馈流，并用训练集用户动态兴趣统计替换 `user_features` 的 9 维零填充。
  2. **严格因果滚动上下文刷新**：评测 `rand_ope` 时推理历史纳入严格满足 `ts < eval_min_ts` 的正负反馈（评测 `test_df` 时严格限制 `ts < user_test_min_ts`，零未来穿越），将刷新后的高召回 $\pi_0^{\text{deconf}}$ 直接接入 ROI #1。
- **早停止损（1.0 CU，Epoch-4/6 探针）**：第 6 Epoch 若未在 `val_df NDCG@10`（`>= +3%` 相对增益）与 `rand_cal SNIPS`（`>= +0.15`）同时击败现役 SFT，立即早停并直接复用现役 `random_id_ablation` 底座执行 ROI #1。

---

## 三、v1.4 执行 DAG、过程监控探针与果断早停矩阵

| 阶段与优先级 | 核心脚本 / 模块改动 | 关键超参网格（仅在 `rand_cal_val` / `val_df` 选参） | 过程监控探针与果断早停线（触发即停机止损） | 终局放行硬指标（`rand_ope` 27K 用户 3-Seed） |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1 (ROI #3 → #1a)**：因果上下文刷新 + 个性化 `Dual-Tower×GBDT` 优势/DM | `eval_ope/unbiased_ope.py` `posttrain/unbiased_direct.py` | SVD $d=64$，双塔 $d=64$，$B=10$ 集成；$\beta_{\text{org}}\in[0.15,2.0]$，$\beta_{\text{ad}}\in[0.05,1.0]$，$\alpha\in\{0.25,0.5\}$ | `rand_cal` 5-Fold OOF $R^2 < 0.090$ 或 click AUC `< 0.72` → 砍掉端到端蒸馏，仅跑 $\mathcal{C}_{256}$ 闭式双温 Pareto 重排 | DM CI 宽度收窄 `>=10%`；闭式 `π*(C_256)` 达 `DR >= 2.55` 且 `NDCG@10 >= 0.0335` |
| **Stage 2 (ROI #1b)**：在轨列表蒸馏策略迭代 (`π0 → π1 → π2`) | `scripts/run_v14_pareto_policy_iter.py` | $|\mathcal{C}|=256$（`192 Beam + 64 SVD`），$\eta\in\{0.5,1.0\}$，LR `5e-5`，2 Epochs | 每 `0.5` Epoch 测内层：`val NDCG < 0.98×SFT` 或 `cal_val DR <= 2.35` 连续 2 次 → 立即杀进程回退 Stage 1 | **`item_dr >= 2.65~3.0+`**、`NDCG@10 >= 0.034`、`strict_dm_free_gain=True`、Watch-Ratio DR 同向正 |
| **Stage 3 (ROI #2)**：`tag/author` 找回 + `LETTER` RQ-VAE + 掩码重归一化冷路由 | `models/rqvae/depollute_features.py` `models/genrec/trie.py` | `tag` 16D + `warm` `author/music` EB，$\lambda_{\text{cf}}\in\{0.1,0.3\}$，$\tau_{\text{fine}}=2.5$ | ① 训前 `raw_collision >= 5%` 或热近邻共现 `< 2.5×` 随机 → 不跑 SFT；② `seed=42` `cold_30 ΔDR <= 0` → 砍 2 Seeds | 3-Seed `cold_30` `ΔDR > 0`（超越 `Random-ID` 与 `Cold_Content_GBDT`）且 `strict_dm_free_gain=True` |

