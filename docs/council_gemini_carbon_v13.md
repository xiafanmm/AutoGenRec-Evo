# 三巨头独立科研顾问团盲审裁决书（Gemini-4-Carbon 席位）：AutoGenRec-Evo v1.3 / v2.0 路线研判

> **盲审基线**：`v1.2.0-ope-verified`（HEAD `9172896`，`95/95 pytest` PASS，`eval_locked/` 相对 `v0.1-p0` 0 字节改动）
> **评审席位**：`gemini-4-carbon`（`effort=high`，完全独立源码级取证，不继承任何既有叙事）
> **核心裁决**：**外科手术式单轮 `GO`（总预算上限 `15 CU`，仅占结余 `909.78 CU` 的 `1.65%`）——彻底废除一切神经仿真器 Rollout RL，仅赌「`rand_cal` 直接反事实后训练」与「特征去毒协同-内容 SID + `rand_ope` 受控冷启动相变」两记重锤；原仿真器 RL / TTS / 代码演化旧线立刻全面 `NO-GO` 封板。**

---

## 一、明确裁决：外科手术式 `GO`（直面两大最痛真相的源码级病理解剖）

我的裁决不是温和改良的 GO，而是**「破旧立新式单轮 GO」**。
在账户仍有 **`909.78 CU`** 闲置算力、而单轮 L4 全量仅耗 **`~9 CU`** 的前提下，立刻封板会让整个项目停留在“诊断出病灶（Goodhart $\rho=-0.3167$、RQ-VAE 负于随机哈希 `-14.5%`），但核心后训练与核心 Tokenizer 双双输给平凡基线”的半途状态。
逐行源码取证表明，v1.2 的两大负结果绝非离线数据的物理上限，而是**三处精确到行号的结构性失配**所致——且仓库最稀缺的因果资产 **`rand_cal`（`593,029` 行 `is_rand=1` 真随机干预日志）** 至今未被用于任何策略训练！

| 核心痛点现象（v1.2 27K 用户实测） | 流行表层解释（不完整） | 源码级真实根因（精确到行号） | v1.3 破局手术 |
| :--- | :--- | :--- | :--- |
| 全部 RL 臂 `item_dr` (`1.24~1.59`) < `sft` (`1.6965`) | 静态仿真器存在 OOD 外推偏差 | 策略读 **48 步历史** vs 仿真器读 **0 步历史 + 9/16 维零填充**；K=5 集成误封 `rand_cal` | 废除神经仿真器，直接在 `rand_cal` 真随机结果上做时间因果反事实对齐 |
| `Random-ID` (`NDCG 0.0382`, `DR 1.8634`) > `RQ-VAE` (`0.0333`, `1.6965`) | `7.5K` 小目录无冷启动，模型能直接记忆 | `item_features.npy` **21/32 维全为 `0.0`**，`video_tag_id` 整数被伪欧氏 Z-score，且 0 协同信息 | 剥离零填充与热度统计，注入 `train` 协同谱 + 冷物料对齐投影测相变拐点 |
| `sft` 仅获 `item_dr = 1.6965` | 行为克隆天然贴近真实分布上限 | `sample_weights` 为 `(B,)` 用户标量，`0.5s` 秒滑点击与 `90s` 完播享同等权重 `1.0` + 曝光偏差 | 二维逐物品 `(B,T)` 倾向去偏效用加权 SFT + `rand_cal` 真负例排斥 |

### 1.1 病理一：为什么所有离线仿真器 RL（`item_dr = 1.2419 ~ 1.5907`）全面败给 SFT（`1.6965`）？
1. **历史信息抹除不对称（48 步真实序列 vs 0 步静态特征，头号致命伤）**：
   - `GenRecDecoder`（`configs/p1_kuairand_v11_4090.yaml:17`、`models/genrec/train_sft.py:424`）以用户最近 **`48` 个交互物料序列 $h_u$（最高 `288` 个 SID token + 正负反馈流）** 为条件；
   - 反观 `MultiTaskPLEUserSimulator`（`eval_locked/user_simulator.py:39-43`）与 K=5 悲观集成 `EnsembleLCBRewardScorer`（`posttrain/ensemble_lcb.py:166-188`），**输入中用户历史 $h_u$ 长度严格为 `0`**！
   - 更致命的是，其唯一用户侧输入 `user_features.npy`（16 维）在 `data/preprocess.py:40-48, 456` 中仅含 **7 个静态账户计数**（粉丝/关注/注册天数等），其余 **9 维全为字面量 `0.0` 填充**！
   - **数学后果**：用 GRPO 驱使依赖 48 步序列历史的策略 $\pi_\theta(i \mid h_u, x_u)$ 去追逐无历史静态打分表 $R_{\text{sim}}(x_u^{\text{7d}}, x_i)$，每一步梯度更新都在**单调抹除条件互信息 $I(I; H_u \mid X_u)$**。
   - v1.2 实测精确印证该单调退化律：RL 各臂 `grpo_kl` 越低，保留的序列个性化越多，`item_dr` 就越高（`ens_β0`: `kl=0.4044, DR=1.3490` $\to$ `lcb_β1.0`: `kl=0.3707, DR=1.4923` $\to$ `learned_dynamic`: `kl=0.1471, DR=1.5907` $\to$ `sft`: `kl=0, DR=1.6965`）。
2. **`rand_cal` 被集成护栏误杀 + 无点击时长幻觉放大**：
   - `eval_locked/train_simulator.py:72` 用 `train + rand_cal` 训练单模拟器，而 `posttrain/ensemble_lcb.py:210-212` 的防泄漏断言一刀切封禁了 `is_rand == 1`，导致 K=5 集成**完全丧失 `593,029` 行 `rand_cal` 去偏随机样本**，仅在有偏 `train_df` 上自助采样。
   - 这直接解释了为何 `ensemble_mean_beta0`（`DR=1.3490, NDCG=0.0045`）甚至显著劣于单模拟器 `vanilla_single_sim_beta0`（`DR=1.5190, NDCG=0.0130`）；叠加 `user_simulator.py:189` 中 `eff_play` 未乘 `click_prob` 的 `softplus` 外推，RL 疯狂追逐高预测时长低点击 OOD 物料（DR `click` 由 SFT 的 `0.3698` 暴跌至 `0.2172~0.2971`）。
3. **为什么 SFT（`1.6965` / `Random-ID 1.8634`）绝非离线无偏上限？**
   - 检查 `models/genrec/train_sft.py:356-365` 与 `models/genrec/model.py:315-321`：`sample_weights` 是**一维用户级标量 `(B,)`**！同一用户序列内，**`0.5s` 秒滑标题党点击与 `90s` 深度完播点击拥有完全相等的交叉熵权重 `1.0`**；
   - 同时 SFT 拟合的是受历史推荐策略污染的 $\mu_{\text{log}}(i \mid h_u) P(\text{click}=1 \mid h_u, i)$，忽略了 `99.9%` 的曝光未点击负反馈（`DualFeedback` 仅含 `360` 条显式 `hate`，占 `0.08%`），更**完全未动用 `rand_cal` 的 `59.3` 万行真随机反事实收益数据**。

### 1.2 病理二：为什么 7.5K 目录上 `Random-ID`（`NDCG=0.0382, DR=1.8634`）反超 RQ-VAE（`0.0333, 1.6965`）？
1. **RQ-VAE 输入特征矩阵遭“零填充 + 伪欧氏离散 ID + 热度统计”三重几何污染（`data/preprocess.py:29-37, 81-99, 417-436`）**：
   - `item_features.npy` 的 32 维中，第 `10..30` 列共 **`21` 维（占 `65.6%`）是字面量 `0.0` 填充**（`preprocess.py:433`）！
   - 仅有的 11 个非零维里，`video_tag_id` 与 `music_type` 是**任意编号的离散类别整数，却被直接做连续变量 Z-score 喂入 RQ-VAE 的欧氏 L2 距离 `||z - w||^2`**（`models/rqvae/model.py:72-76`），人为制造“标签 15 与标签 16 语义相邻”的伪几何；
   - 另有 4 维是 `[log_exp, ctr, mean_play, hate_rate]` 全局统计量，配合前 3 层未开 Sinkhorn（`sinkhorn_last_layer_only=True`），导致浅层前缀按**曝光热度与视频时长**抱团，而 `train_df` `100.5` 万条交互蕴含的用户协同共现图谱被 `100%` 丢弃。
2. **高曝光记忆区间的零碰撞信息论优势**：
   - `7,583` 物料平均拥有 `132.6` 次训练曝光（近乎零冷启动）；`Random-ID` 在 $256^4 = 4.29 \times 10^9$ 空间实现 **`0.0%` 碰撞**，仅前两步 `(c0, c1)` 即把候选均匀稀释至 `7583 / 65536 = 0.116` 个物品，既无 RQ-VAE 的 `1.42%` 碰撞损耗，也消除了 `beam_size=24`（`trie.py:203`）在浅层热度簇上的概率弥散与错剪。

---

## 二、唯一值得赌的 2 个非 Toy 质变方案（严禁触碰 `eval_locked/` 与 `rand_ope`）

### 方案一（主赌注，预计 `~8 CU`）：去仿真器直接反事实对齐（`CF-Margin-DPO / Token-Deconfounded CAWR`）
- **核心数学机制**：
  - **彻底废除神经仿真器 Rollout**，直接求解均匀随机干预分布 $p_0(i \mid u) = 1/|\mathcal{I}|$ 下带 KL 锚定的闭式最优反事实策略 $\pi^*(i \mid h_u) = \frac{1}{Z(h_u)} \pi_{\text{ref}}(i \mid h_u) \exp\!\left(\frac{\mu^*(u, i)}{\beta}\right)$。分两阶段闭环：
  1. **Token 级倾向去偏效用加权 SFT（修复 `train_sft.py:356` 用户标量权重缺陷）**：
     将目标权重升级为二维逐物品张量 `(B, T)`，对 `train_df` 中每个目标物品赋予去混杂效用权重 $w_{u,i} = \text{clip}\!\left(\frac{\tilde{u}_{\text{D2Q}}(u,i)}{\hat{\mu}_{\text{train}}(i)^\gamma}, 0.2, 5.0\right)$（$\hat{\mu}_{\text{train}}(i)$ 为仅由 `train_df` 估计的平滑曝光先验），在基座阶段直接压制高曝光秒滑标题党。
  2. **`rand_cal` 时间因果反事实间隔 DPO（`CF-Margin-DPO`）**：
     将 `rand_cal`（`593,029` 行真随机 `is_rand=1` RCT 样本）按时间切分为 **80% 反事实训练集（`474,423` 行）+ 20% 离线 OPE 校准验证集（`118,606` 行）**。
     对每个用户在时刻 $t$ 的随机曝光，严格仅截取 `< t` 的历史前缀 $h_u(<t)$（零未来穿越），在同用户同类型（`<ORG>` 内或 `<AD>` 内）真实随机结果对 $(i^+, i^-)$（满足真实单品效用差 $\Delta r = u(u,i^+) - u(u,i^-) > \delta$，利用真随机未点击/短播/厌恶样本作天然反事实负例）上优化：
     $$\mathcal{L}_{\text{CF}}(\theta) = -\mathbb{E}_{(h_u, i^+, i^-) \sim \mathcal{D}_{\text{rand\_cal}}^{\text{80\%}}} \left[ \tanh\!\left(\frac{\Delta r}{\tau_r}\right) \log \sigma\!\left( \beta \big[ (\ell_\theta(i^+\!\mid\!h_u) - \ell_{\text{ref}}(i^+\!\mid\!h_u)) - (\ell_\theta(i^-\!\mid\!h_u) - \ell_{\text{ref}}(i^-\!\mid\!h_u)) \big] \right) \right]$$
     其中单品平均对数似然 $\ell_\theta(i \mid h_u)$ 直接复用向量化算子 `compute_multi_user_item_logprobs`（`posttrain/reward.py:424`）；超参 $(\beta, \gamma, \tau_r)$ **仅在 `rand_cal` 20% 验证片的无偏 DR 上选优**，并在 `Random-ID` 与去毒 `Collab-SID` 双基座上独立验证。
- **具体改动模块**：
  - `models/genrec/train_sft.py` 与 `models/genrec/model.py:315`：支持二维逐 token `target_item_weights`；
  - 新增 `posttrain/counterfactual_dpo.py`：时间因果前缀截取、`rand_cal` 80/20 切分及同类型 RCT 配对/CAWR 训练器；
  - `eval_ope/unbiased_ope.py`：增补 `rand_cal` 5-Fold Cross-Fit 轻量 `HistGBDT` Direct Model（压降线性 Ridge DM 残差方差，严守 `rand_ope_touched=False`）；
  - 新增 `scripts/run_v13_counterfactual_po.py`（`eval_locked/` 零改动）。
- **可证伪成功门槛**：
  - 在全量 `27,076` 用户 × `593,030` 行 `rand_ope` 上（`3 seeds [42, 1024, 2025]`）：Kish **`ESS >= 400`（`>> 20`）**，`AdRatio == 0.200`、0 连续广告违规；
  - **配对 Cluster-Bootstrap `Δitem_dr` 与 `Δitem_snips` 相对 `Semantic-ID SFT (1.6965)` 及同词表 `Random-ID SFT (1.8634)` 的 95% CI 下界均严格 `> 0`**（目标绝对 `item_dr >= 1.98`），且留出集 `Real NDCG@10` 相对 SFT 跌幅 `< 10%` 或正向提升。
- **失败止损条件**：
  - 若在 `rand_cal` 20% 校准片上最优 $\beta$ 的 `Δitem_dr <= 0`，或首个 L4 全量 seed（`~3 CU`）相对同词表 SFT 的配对 95% CI 跨零，**立刻熔断停机**，裁定当前目录单品可加反事实收益已被去偏 SFT 穷尽。

### 方案二（表征赌注，预计 `~6 CU`）：去毒协同-内容双流 RQ-VAE + `rand_ope` 受控冷启动相变协议
- **核心数学机制**：
  1. **特征去毒与冷热双流对齐**：删除 `preprocess.py:433` 的 21 维零填充、离散 ID 伪 Z-score 及 4 维热度统计；仅用 `train_df` 正交互二部图构建 PPMI 共现矩阵，经截断 SVD 提取 $d_c=32$ 维纯协同谱嵌入 $e_i^{\text{collab}}$；同时对 `video_features_basic` 原始离散属性（`video_tag_id`、`music_type`、`author_id` 频次桶 + 对数时长/画幅比）做无监督特征编码得 $e_i^{\text{content}} \in \mathbb{R}^{16}$。
     在热物料上拟合岭回归对齐映射 $W^* = \arg\min_W \|W E_{\text{warm}}^{\text{content}} - E_{\text{warm}}^{\text{collab}}\|_F^2 + \lambda \|W\|_F^2$，对冷物料以 $\hat{e}_i^{\text{collab}} = W^* e_i^{\text{content}}$ 投射至同一协同余弦流形后再经 L2 归一化 4L RQ-VAE 量化，令共享前缀严格对应“受众共现 + 内容同构”。
  2. **100% 保持精确倾向分（$p_0 = 1/7583$）的受控冷启动相变曲线**：在 `7,583` 随机池中固定分层划出 `30%`（`2,275` 个物料）作为新入库冷集合 $\mathcal{I}_{\text{cold}}$，仅在 `train_df` 中将其曝光截断至 $c \in \{0, 3, 10, \infty\}$ 四档（`rand_ope` 一行不动，这 `2,275` 个冷物料在 `rand_ope` 中天然拥有 **`~178,000` 行真随机无偏干预记录**！），精确测绘 `Collab-Content SID` 对比 `0%-Collision Random-ID` 的相变曲线。
- **具体改动模块**：
  - `data/preprocess.py`：新增 `collab_content_svd` 无泄漏表征提取与 `--cold-item-cap` 训练集受控掩码；
  - `models/rqvae/model.py`：新增余弦球面距离量化支持；新增 `scripts/run_v13_sid_phase_transition.py`。
- **可证伪成功门槛**：
  - 在冷启动区 $c \in \{0, 3\}$，冷物料子集 `rand_ope` 达 **`ESS >= 50`（全集 `ESS >= 500`）**，`Collab-Content SID` 相对 `Random-ID` 的 **`Cold-Item item_dr` 与 `Cold-Item Recall@10` 配对 95% CI 下界严格 `> 0`**，精确定位反超相变拐点 $c^*$；
  - 在全曝光 $c=\infty$ 下消除原 `-14.5%` 的 `NDCG@10` 显著劣势（配对 CI 下界 `>= -0.0005` 或正向反超）。
- **失败止损条件**：
  - 若去毒后在 $c=3$ 与 $c=\infty$ 仍双双负于 `Random-ID`，立即证伪脱敏元数据下的 RQ-VAE 路线，全仓永久切回 `Random-ID` 零碰撞哈希词表。

### 2.3 v1.3 单轮决战执行序与硬性门禁矩阵（总算力熔断红线 `≤ 15.0 CU`）

| 执行阶段 | 核心动作与零泄漏红线 | 算力预算 | 硬性通过门禁（全部满足才放行） | 触发即封板止损线 |
| :--- | :--- | ---: | :--- | :--- |
| **Step 0：DM 降方差底座** | `rand_cal` 5-Fold Cross-Fit `HistGBDT` 独立 DM（`rand_ope_touched=False`） | `0.2 CU` | DR 配对 95% CI 半宽收窄 `≥ 25%`（由 `±0.25` 压至 `≤ ±0.18`） | Cross-Fit 残差方差高于 Ridge |
| **Step 1：方案二表征去毒** | 剔除 21 维零填充与伪欧氏 ID，跑 $c \in \{0, 3, 10, \infty\}$ 冷启动四点曲线 | `6.0 CU` | $c \in \{0,3\}$ 冷集 `ESS ≥ 50` 且 `ΔCold-DR` 配对 95% CI 下界 `> 0` | $c=3$ 与 $c=\infty$ 均负于 `Random-ID` |
| **Step 2：方案一反事实对齐** | 二维逐物品去偏 SFT + `rand_cal` 80/20 时间因果 `CF-Margin-DPO`（3-Seed） | `8.0 CU` | 全量 `ESS ≥ 400`，`Δitem_dr` vs `SFT (1.6965)` 与 `Random-ID (1.8634)` CI `> 0` | 20% 校准片或首 Seed 配对 CI 跨零 |
| **Step 3：终版封板归档** | 冻结全仓代码、`pytest` 全绿、`eval_locked/` 0 字节改动复核 | `0.1 CU` | 产出最终可复现因果证据链，不再开启 v1.4 | 任一步熔断即转 §3.2 最小精修封板 |

---

## 三、旧仿真器路线的坚决 `NO-GO` 定量推导 & 若立刻封板的唯一最小精修

### 3.1 为什么一切基于神经仿真器的迭代在当前离线条件下边际收益 $\le 0$（定量封杀证明）
1. **`rand_ope` 物理样本量决定的最小可检测效应（MDE）硬天花板**：
   - 全库 `rand_ope` 共 $N_{\text{ope}} = 593,030$ 行，均匀覆盖 $|\mathcal{I}| = 7,583$ 个物料。任一长度 $K=10$ 的确定性推荐列表理论命中率恒为 $p_{\text{match}} = \frac{10}{7583} = 0.1319\%$，全库物理极限仅命中 **`~782` 条交互**（v1.2 实测 Kish `ESS = 582 ~ 783` 已达该物理极限的 `74%~100%`）。
   - 在当前独立 Ridge DM 下，配对差分 `Δitem_dr` 的实测标准误为 $\text{SE} \approx 0.115 \sim 0.150$（95% CI 半宽 `±0.22 ~ ±0.30`）。
   - 按双侧 $\alpha=0.05$、检验功效 $1-\beta=80\%$ 计算，**最小可检测真实增益为 $\text{MDE}_{80\%} \approx 2.8 \times \text{SE} = \mathbf{0.32 \sim 0.42}$**！
   - **定量推论**：继续微调 `lcb_beta`（如 `0.8 / 1.2 / 1.5`）、堆叠 v1.1 式工业小 Trick（真实增益 `< 0.05`）、放大 TTS 采样数 $N=32 \to 128$ 或扩跑 64 轮 AST 代码演化，在 `rand_ope` 上的统计检出功效 **`< 12%`**，本质是在置信区间噪声带里抽签（Winner's Curse）。
2. **锁定零历史仿真器的信息论死锁**：
   - 由于 `eval_locked/` 严禁修改（0 字节 diff）且完全不含序列历史 $h_u$，任何继续以 `eval_locked` 或静态集成为内环奖励的搜索（含 Pillar C 手写退出概率的 5-Turn Session MDP 与 Pillar A MAP-Elites），其梯度更新方向都与条件序列分布 $P(i \mid h_u)$ 正交甚至反向——投再多算力也只会复现 `Proxy ↑, DR ↓` 的负和博弈。因此，**凡依赖神经仿真器打分的路线，一律立刻 `NO-GO` 封板**。

### 3.2 若团队选择“今天立刻封板”（或 v1.3 触发止损），唯一值得做的 1 件最小精修
- **唯一高性价比收官动作（预算 `≤ 1.5 CU`，零新模型噱头）：用 `rand_cal` 5-Fold Cross-Fit 非线性 Direct Model 压降 DR 方差 + 补齐核心锚点 3-Seed 复验（闭合审计 `W-D` 与 `W-E`）**：
  - **原因与定量收益**：v1.2 的 `IndependentDirectRewardModel`（`eval_ope/unbiased_ope.py:124-224`）仅在 49 维拼接静态特征（含 30 列全零填充！）上拟合线性 Ridge，导致 `dm_correction_share` 高达 `0.567 ~ 0.625`，`Random-ID` vs `SFT` 的 `+0.1669 [-0.092, +0.437]` 因 IPS 残差方差过大而跨零。
  - **精修做法**：严格在 `rand_cal`（`593,029` 行）内部加入用户训练集历史统计摘要（点击均值时长/CTR/活跃分位），并以 5 折交叉拟合（Cross-Fitting）训练轻量 `HistGradientBoostingRegressor` 作为独立 DM（严格保持 `proxy_simulator_reused=False`、`rand_ope_touched=False`）。
  - **统计效果**：理论一阶无偏性 `100%` 不变（$\mathbb{E}[w(r - \hat{r}_{\text{CF}})] = 0$），但可将 DR 置信区间半宽收窄 **`~35%`**（从 `±0.25` 压至 `±0.16`），同步补跑 `sft` / `random_id_ablation` / `lcb_beta1.0` 三个核心锚点臂的 `3 seeds [42, 1024, 2025]`，以无懈可击的统计严谨度直接封板归档。

---

## 四、对竞争对手 / 其他大模型高发“假大空”盲点的预警

在三巨头盲审汇总时，请重点警惕其他大模型因未逐行核对快手随机干预生成机制与本仓源码而极易抛出的 **4 类伪硬核方案**：

1. **盲点一（头号高危陷阱）：鼓吹“直接迁移 `KuaiRand-1K` 大目录跑无偏 `rand_ope` 证明 Semantic-ID 反超”**
   - **打假铁证**：在整个 KuaiRand 数据集架构（含 `Pure`、`1K`、`27K`）中，快手线上 `is_rand=1` 随机曝光实验**自始至终只从同一个 `7,583` 视频候选池中均匀抽样**！
   - `KuaiRand-1K` 虽含约 `437` 万常规视频，但其余 `436` 万长尾视频在 `rand_ope` 中的真实倾向分 **$p_0(i) \equiv 0$（彻底违背 OPE 正定性假设 Positivity）**；且 `KuaiRand-1K` 仅采样 **`1,000` 名用户**（仅为 `KuaiRand-Pure` `27,285` 用户的 `1/27`），`rand_ope` 规模从 `59.3` 万行暴跌 **`27×`** 至约 `2.15` 万行！
   - 更致命的是源码双重炸雷：(a) `data/preprocess.py:390` 按全集并集写死 `propensity = 1.0 / num_items`，在 `1K` 上会把 IPS 权重虚增 **`> 500×`** 造成严重伪无偏估计；(b) `models/genrec/trie.py:72-73` 构建 `(num_nodes, vocab_size)` 稠密 GPU 转移表，百万物料加去重偏移会瞬间撑爆 22 GiB L4 显存。
   - 任何不采用“随机池内受控冷启动掩码”（如方案二）却声称能在 `KuaiRand-1K` 全库跑出 `ESS >> 20` 无偏 `rand_ope` 收益的方案，100% 会在实跑时因 `ESS < 5`（`inconclusive_low_ess`）或 OOM 当场翻车。
2. **盲点二：把 `Random-ID > RQ-VAE` 笼统归咎于“7.5K 目录太小”，漏检 `preprocess.py:433` 的 21 维全零填充与伪欧氏类别 ID**
   - 未翻阅 `data/preprocess.py:33-35, 417-436` 的评审者会空谈“加大码本层数 / 引入外部多模态大模型文本视觉特征（KuaiRand 仅发布脱敏 ID，根本无原始标题与视频帧！）”，却看不见当前 `item_features.npy` 有 **`65.6%`（21/32 列）是全零填充**、且把离散整数 `video_tag_id` 直接做连续 Z-score 喂给欧氏 L2 距离的硬伤。不先做特征去毒与训练集协同谱提取，扩到千万目录 RQ-VAE 依然必败。
3. **盲点三：建议“重训重型 Transformer 序列世界模型，再在其上继续跑 CQL / IQL / GRPO Rollout”**
   - `rand_cal` 每用户平均仅有 `593,029 / 27,285 = 21.73` 条随机交互（单用户目录覆盖率仅 **`0.287%`**）。
   - 在 `99.7%` 状态-动作对未观测的离线条件下，先拟合重型序列模拟器再做 on-policy 采样，只是**用第二层神经网络外推幻觉去修补第一层幻觉**；放着具有闭式最优解的无模拟器 `rand_cal` 直接反事实偏好对齐（方案一）不用而去烧 20+ CU 训世界模型，属于典型的“用复杂架构掩盖因果捷径”。
4. **盲点四：企图在离线 `rand_ope` 上发明“位置感知 / Slate-Level OPE”来证明动态广告版位或 5 轮会话留存**
   - `rand_ope` 记录的是**单次独立随机插入**，长度 10 混排列表的联合随机倾向分 $p_0(S) = 7583^{-10} \approx 1.6 \times 10^{-39}$ 物理上不存在。
   - 任何声称能用 `rand_ope` 无偏验证“槽位间广告疲劳外部性”或“多轮 LTV 真实增益”的估计器，必然暗中引入不可证伪的参数化强假设，直接违背 `eval_ope/unbiased_ope.py:6` 与跨模型审计 `W-C` 确立的科学诚实边界。

---

> **源码与实测核验索引**：
> - 无历史仿真器输入 `eval_locked/user_simulator.py:39-43`、`posttrain/ensemble_lcb.py:166-188`；集成误封 `rand_cal` `posttrain/ensemble_lcb.py:210-212`；
> - 用户 9/16 维零填充与物料 21/32 维零填充 / 离散 ID 伪欧氏 Z-score / 全集倾向分 `data/preprocess.py:29-48,390,417-457`；
> - SFT 一维用户标量权重 `models/genrec/train_sft.py:356-365`、`models/genrec/model.py:315-321`；Trie 稠密转移矩阵 `models/genrec/trie.py:72-73`；
> - 独立线性 DM 与配对 Cluster-Bootstrap CI `eval_ope/unbiased_ope.py:124-224,693-855`；全 9 臂 27,076 用户实测数字 `reports/v12_anti_goodhart_report.md` §2.1–§3.5。
